"""Tests for helper utility functions.

This module tests various utility functions used throughout the SCGO package.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.optimize import FIRE

from scgo.constants import PENALTY_ENERGY
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.metadata.atoms import compute_final_id, ensure_final_id, get_tag, get_tags
from scgo.utils.helpers import (
    _assign_penalty_energy,
    adsorbate_primary_cell_shift,
    canonicalize_relaxed_for_storage,
    canonicalize_storage_frame,
    deep_merge_dicts,
    energy_bin_index,
    ensure_float64_forces,
    filter_unique_minima,
    get_cluster_formula,
    get_ordered_formula,
    get_system_path_key,
    perform_local_relaxation,
    prepare_atoms_for_xyz_export,
    validate_pair_id,
)
from scgo.utils.logging import (
    configure_logging,
    suppress_matching_stdout,
    validate_verbosity,
)
from scgo.utils.search_budget import auto_niter_local_relaxation, auto_niter_ts


class TestDeepMergeDicts:
    def test_empty_override_returns_independent_copy(self) -> None:
        base: dict[str, Any] = {"a": 1, "nested": {"b": 2}}
        merged = deep_merge_dicts(base, {})
        assert merged == base
        assert merged is not base
        assert merged["nested"] is not base["nested"]
        merged["nested"]["b"] = 99
        assert base["nested"]["b"] == 2

    def test_empty_override_copy_base_false_returns_same_object(self) -> None:
        base = {"a": 1}
        merged = deep_merge_dicts(base, {}, copy_base=False)
        assert merged is base

    def test_nested_override_wins(self) -> None:
        base: dict[str, Any] = {"a": 1, "nested": {"b": 2, "c": 3}}
        merged = deep_merge_dicts(base, {"nested": {"b": 20}})
        assert merged == {"a": 1, "nested": {"b": 20, "c": 3}}
        assert base["nested"]["b"] == 2


def test_get_tags_reads_key_value_pairs() -> None:
    atoms = Atoms("Pt", positions=[[0, 0, 0]])
    atoms.info = {"key_value_pairs": {"run_id": "run_test_abc"}}
    assert get_tags(atoms)["run_id"] == "run_test_abc"


@pytest.mark.parametrize(
    ("energy", "width", "expected"),
    [
        (1.4, 0.5, 2),
        (-0.1, 0.5, -1),
        (10.0, 0.0, 0),
    ],
)
def test_energy_bin_index(energy: float, width: float, expected: int) -> None:
    assert energy_bin_index(energy, width) == expected


class TestFilterUniqueMinima:
    """Tests for filter_unique_minima function."""

    def test_filter_unique_minima_empty_single_and_geometry(self) -> None:
        """Empty, single, and distinct multi-atom geometries are handled cleanly."""
        assert filter_unique_minima([], n_top=1) == []
        single = Atoms("Pt", positions=[[0, 0, 0]])
        single.info = {"key_value_pairs": {"raw_score": 1.0, "run_id": "run_test_1"}}
        assert len(filter_unique_minima([(1.0, single)], n_top=1)) == 1

        # Distinct geometries at the same energy stay distinct via distance fingerprint.
        a1 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.16, 0]])
        a2 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [5.0, 0, 0]])
        assert len(filter_unique_minima([(1.0, a1), (1.0, a2)], n_top=3)) == 2

    def test_filter_unique_minima_tags_only_returned_uniques(self) -> None:
        kept = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
        discarded = Atoms("Pt", positions=[[1e-4, 0.0, 0.0]])
        result = filter_unique_minima([(1.0, kept), (1.001, discarded)], n_top=1)
        assert result == [(1.0, kept)]
        assert get_tag(kept, "raw_score") == pytest.approx(-1.0)
        assert get_tag(discarded, "raw_score") is None

    def test_filter_unique_minima_n_top_trailing_only(self) -> None:
        """When n_top=1, only the trailing atom is compared (GA-style surface tail)."""
        tail = [0.6, 0.4, 1.8]
        base = Atoms(
            "Pt4",
            positions=[
                [0.0, 0.0, 0.0],
                [1.2, 0.0, 0.0],
                [0.6, 1.0, 0.0],
                tail,
            ],
        )
        shifted = Atoms(
            "Pt4",
            positions=[
                [0.0, 0.0, 0.5],
                [1.2, 0.0, 0.5],
                [0.6, 1.0, 0.5],
                tail,
            ],
        )
        out = filter_unique_minima([(0.0, base), (0.001, shifted)], n_top=1, mic=False)
        assert len(out) == 1

    def test_filter_unique_minima_mic_distinguishes_boundary_straddling_pair(
        self,
    ) -> None:
        """mic=True merges periodic-image equivalents that mic=False keeps distinct."""
        cell = [10.0, 10.0, 15.0]
        pbc = [True, True, False]
        a1 = Atoms(
            "Cu2", positions=[[1.0, 5.0, 5.0], [3.5, 5.0, 5.0]], cell=cell, pbc=pbc
        )
        a2 = Atoms(
            "Cu2", positions=[[9.0, 5.0, 5.0], [1.5, 5.0, 5.0]], cell=cell, pbc=pbc
        )
        assert (
            len(
                filter_unique_minima(
                    [(1.0, a1.copy()), (1.0001, a2.copy())], n_top=2, mic=False
                )
            )
            == 2
        )
        assert (
            len(
                filter_unique_minima(
                    [(1.0, a1.copy()), (1.0001, a2.copy())], n_top=2, mic=True
                )
            )
            == 1
        )

    def test_filter_unique_minima_preserves_energy_order(self) -> None:
        """Output is energy-ascending even when input order is non-monotonic.

        ``_find_unique_minima_with_binning`` appends in the order of the already
        energy-sorted input, so the result is energy-ascending by construction.
        """
        a0 = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
        a1 = Atoms("Pt", positions=[[1.0, 0.0, 0.0]])
        a2 = Atoms("Pt", positions=[[2.0, 0.0, 0.0]])
        out = filter_unique_minima([(2.0, a2), (-1.0, a0), (0.5, a1)], n_top=1)
        energies = [e for e, _ in out]
        assert energies == sorted(energies)
        assert energies == [-1.0, 0.5, 2.0]

    def test_filter_unique_minima_zero_energy_tolerance(self) -> None:
        """Comparator energy_tolerance=0.0 bins distinct energies separately and keeps them."""
        from scgo.utils.comparators import (
            EnergyAndStructureComparator,
            PureInteratomicDistanceComparator,
        )

        a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        comparer = EnergyAndStructureComparator(
            0.0, PureInteratomicDistanceComparator(n_top=2)
        )
        out = filter_unique_minima(
            [(1.0, a.copy()), (1.0, a.copy()), (1.0001, a.copy())],
            comparer=comparer,
        )
        assert [e for e, _ in out] == [1.0, 1.0001]


class TestEnsureFinalId:
    def test_ensure_final_id_is_idempotent(self) -> None:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        fid1 = ensure_final_id(atoms, -1.0)
        fid2 = ensure_final_id(atoms, -2.0)
        assert fid1 == fid2
        assert atoms.info["key_value_pairs"]["final_id"] == fid1

    def test_ensure_final_id_matches_compute(self) -> None:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
        energy = -0.42
        assert ensure_final_id(atoms, energy) == compute_final_id(atoms, energy)


class TestAutoNiterLocalRelaxation:
    """Tests for auto_niter_local_relaxation function."""

    @pytest.mark.parametrize(
        "composition,expected",
        [
            (["Pt"], 84),
            (["Pt", "Pt"], 104),
            (["Pt"] * 5, 139),
            (["Pt"] * 10, 169),
            (["Pt"] * 20, 202),
            (["Pt"] * 50, 246),
        ],
    )
    def test_auto_niter_local_relaxation_scaling(
        self, composition: list[str], expected: int
    ) -> None:
        """auto_niter_local_relaxation matches the pinned scaling values."""
        assert auto_niter_local_relaxation(composition) == expected

    def test_auto_niter_local_relaxation_monotonic_and_clipped(self) -> None:
        """Scaling is non-decreasing with cluster size and obeys min/max clamps."""
        vals = [auto_niter_local_relaxation(["Pt"] * k) for k in (1, 2, 5, 10, 20, 50)]
        assert vals == sorted(vals)
        assert auto_niter_local_relaxation(["Pt"], min_steps=120) == 120
        assert auto_niter_local_relaxation(["Pt"] * 10, max_steps=100) == 100


class TestAutoNiterTS:
    """Tests for `auto_niter_ts` (TS/NEB auto-scaling helper)."""

    @pytest.mark.parametrize(
        "composition,expected",
        [
            (["Pt"], 174),
            (["Pt", "Pt"], 247),
            (["Pt"] * 5, 372),
            (["Pt"] * 6, 400),
            (["Pt"] * 10, 481),
            (["Pt"] * 20, 598),
            (["Pt"] * 50, 757),
        ],
    )
    def test_auto_niter_ts_exact(self, composition: list[str], expected: int) -> None:
        """auto_niter_ts matches the pinned scaling values."""
        assert auto_niter_ts(composition) == expected

    def test_auto_niter_ts_monotonic_and_clipped(self) -> None:
        """Explicit min_steps/max_steps clamp the budget and size scaling increases."""
        results = [auto_niter_ts(["Pt"] * n) for n in (1, 6, 10, 20)]
        assert all(a < b for a, b in zip(results[:-1], results[1:], strict=True))
        assert auto_niter_ts(["Pt"], min_steps=200) == 200
        assert auto_niter_ts(["Pt"] * 10, max_steps=300) == 300


class TestGetClusterFormula:
    """Tests for get_cluster_formula function."""

    @pytest.mark.parametrize(
        "composition,expected",
        [
            ([], ""),
            (["Pt"], "Pt"),
            (["Pt", "Pt"], "Pt2"),
            (["Pt", "Au"], "AuPt"),
            (["Pt", "Pt", "Au"], "AuPt2"),
            (["Pt", "Au", "Pd"], "AuPdPt"),
            (["Pt"] * 50, "Pt50"),
        ],
    )
    def test_get_cluster_formula(self, composition: list[str], expected: str) -> None:
        """Test get_cluster_formula with various compositions."""
        assert get_cluster_formula(composition) == expected


class TestGetSystemPathKey:
    """Tests for component-aware path keys."""

    def test_ordered_formula_preserves_input_order(self) -> None:
        assert get_ordered_formula(["O", "H"]) == "OH"
        assert get_ordered_formula(["H", "O", "H"]) == "H2O"

    def test_gas_cluster_only(self) -> None:
        assert get_system_path_key(["Pt"] * 5) == "Pt5"

    def test_gas_with_adsorbates(self) -> None:
        ads_def: Any = {
            "core_symbols": ["Pt"] * 5,
            "adsorbate_symbols": ["O", "H", "O", "H"],
            "adsorbate_fragment_lengths": [2, 2],
        }
        assert (
            get_system_path_key(
                ["Pt"] * 5 + ["O", "H", "O", "H"],
                adsorbate_definition=ads_def,
            )
            == "Pt5_OH_OH"
        )

    def test_surface_with_adsorbates(self) -> None:
        ads_def: Any = {
            "core_symbols": ["Pt"] * 5,
            "adsorbate_symbols": ["O", "H", "O", "H"],
            "adsorbate_fragment_lengths": [2, 2],
        }
        assert (
            get_system_path_key(
                ["Pt"] * 5 + ["O", "H", "O", "H"],
                adsorbate_definition=ads_def,
                surface_name="graphite",
            )
            == "Pt5_OH_OH_graphite"
        )

    def test_surface_default_slab_name(self) -> None:
        assert get_system_path_key(["Pt"] * 5, surface_name="slab") == "Pt5_slab"

    def test_go_ts_alignment_matches_expected_keys(self) -> None:
        """GO resolve_run_path_key and TS get_system_path_key must agree."""
        from scgo.runner_params import resolve_run_path_key
        from scgo.surface.presets import make_graphite_surface_config

        ads_def: Any = {
            "core_symbols": ["Pt"] * 5,
            "adsorbate_symbols": ["O", "H", "O", "H"],
            "adsorbate_fragment_lengths": [2, 2],
        }
        cfg = make_graphite_surface_config(slab_layers=2, slab_repeat_xy=1)
        full = ["Pt"] * 5 + ["O", "H", "O", "H"]
        go = resolve_run_path_key(
            full,
            system_type="surface_cluster_adsorbate",
            adsorbate_definition=ads_def,
            surface_config=cfg,
        )
        ts = get_system_path_key(
            full,
            adsorbate_definition=ads_def,
            surface_name=cfg.name,
        )
        assert go == ts == "Pt5_OH_OH_graphite"


class TestEnsureFloat64Forces:
    """Tests for ensure_float64_forces utility function."""

    def test_converts_float32_updates_calc_results_and_preserves_values(self) -> None:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [1, 0, 0]])
        atoms.calc = EMT()
        original_forces = atoms.get_forces().copy()
        forces_f32 = original_forces.astype(np.float32)
        atoms.arrays["forces"] = forces_f32
        atoms.calc.results["forces"] = forces_f32

        ensure_float64_forces(atoms)
        assert atoms.arrays["forces"].dtype == np.float64
        assert atoms.calc.results["forces"].dtype == np.float64
        np.testing.assert_allclose(atoms.arrays["forces"], original_forces, rtol=1e-5)

    def test_raises_when_no_forces_available(self) -> None:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [1, 0, 0]])
        with pytest.raises(SCGORuntimeError, match="no calculator"):
            ensure_float64_forces(atoms)


class TestCanonicalizeStorageFrame:
    """Tests for translation-only canonicalization before persistence."""

    def test_non_pbc_recenter_to_cell_midpoint(self) -> None:
        atoms = Atoms(
            "Pt2",
            positions=[[1.0, 2.0, 3.0], [2.5, 2.0, 3.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        canonicalize_storage_frame(atoms)
        com = atoms.get_center_of_mass()
        np.testing.assert_allclose(com, [5.0, 5.0, 5.0], atol=1e-8)

    def test_pbc_wraps_before_centering(self) -> None:
        atoms = Atoms(
            "Pt2",
            positions=[[-0.2, 0.1, 0.1], [9.8, 0.1, 0.1]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        canonicalize_storage_frame(atoms)
        positions = atoms.get_positions()
        assert np.all(positions >= -1e-8)
        assert np.all(positions <= 10.0 + 1e-8)

    def test_can_skip_centering_for_surface_frames(self) -> None:
        atoms = Atoms(
            "Pt2",
            positions=[[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=False,
        )
        before = atoms.get_center_of_mass().copy()
        canonicalize_storage_frame(atoms, center=False)
        after = atoms.get_center_of_mass()
        np.testing.assert_allclose(after, before, atol=1e-8)


class TestCanonicalizeRelaxedForStorage:
    """Post-relaxation frame used by GA persistence and ASE local relaxation."""

    def test_gas_cluster_bbox_centered_in_cell(self) -> None:
        atoms = Atoms(
            "Pt3",
            positions=[[7.0, 7.2, 8.0], [8.5, 7.5, 7.3], [7.8, 8.1, 7.9]],
            cell=[15.58, 15.58, 15.58],
            pbc=False,
        )
        canonicalize_relaxed_for_storage(atoms)
        bbox_center = 0.5 * (
            atoms.get_positions().min(axis=0) + atoms.get_positions().max(axis=0)
        )
        np.testing.assert_allclose(
            bbox_center,
            np.diag(atoms.cell) / 2.0,
            atol=1e-8,
        )

    def test_slab_adsorbate_uses_primary_cell_shift_not_centering(self) -> None:
        cell = [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 15.0]]
        atoms = Atoms(
            ["Pt", "Pt"],
            positions=[[1.0, 5.0, 2.0], [12.0, 5.0, 3.0]],
            cell=cell,
            pbc=[True, True, False],
        )
        slab_z_before = atoms.positions[0, 2]
        canonicalize_relaxed_for_storage(atoms, surface_mode=True, n_slab=1)
        scaled = atoms.get_scaled_positions(wrap=False)[1:]
        ads_com = np.average(scaled, axis=0, weights=atoms.get_masses()[1:])
        assert 0 <= ads_com[0] < 1
        assert 0 <= ads_com[1] < 1
        assert atoms.positions[0, 2] == pytest.approx(slab_z_before)

    def test_slab_adsorbate_non_pbc_slab_preserves_positions(self) -> None:
        cell = [[5.5, 0, 0], [0, 4.8, 0], [0, 0, 14.0]]
        atoms = Atoms(
            ["Pt", "Pt", "Pt"],
            positions=[[0.0, 0.0, 8.0], [-0.7, 0.5, 12.0], [0.5, -0.5, 10.5]],
            cell=cell,
            pbc=[False, False, False],
        )
        before = atoms.positions.copy()
        canonicalize_relaxed_for_storage(atoms, surface_mode=True, n_slab=1)
        np.testing.assert_allclose(atoms.positions, before, atol=1e-12)


class TestCanonicalizeSlabAdsorbateFrame:
    """Rigid lattice shift for slab+adsorbate under in-plane PBC."""

    def test_adsorbate_com_fractional_in_unit_cell_after_canonicalize(self) -> None:
        cell = [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 15.0]]
        pbc = [True, True, False]
        atoms = Atoms(
            ["Pt", "Pt"],
            positions=[[1.0, 5.0, 2.0], [12.0, 5.0, 3.0]],
            cell=cell,
            pbc=pbc,
        )
        canonicalize_storage_frame(atoms, pbc_aware=True, center=False, n_slab=1)
        scaled = atoms.get_scaled_positions(wrap=False)[1:]
        com = np.average(scaled, axis=0, weights=atoms.get_masses()[1:])
        assert 0 <= com[0] < 1
        assert 0 <= com[1] < 1

    def test_lattice_translated_pairs_match_after_canonicalize(self) -> None:
        cell = [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 15.0]]
        pbc = [True, True, False]
        a = Atoms(
            ["Pt", "Pt"],
            positions=[[1.0, 5.0, 2.0], [12.0, 5.0, 3.0]],
            cell=cell,
            pbc=pbc,
        )
        b = a.copy()
        b.positions += np.array([-10.0, 0.0, 0.0])
        canonicalize_storage_frame(a, pbc_aware=True, center=False, n_slab=1)
        canonicalize_storage_frame(b, pbc_aware=True, center=False, n_slab=1)
        np.testing.assert_allclose(a.get_positions(), b.get_positions(), atol=1e-10)


def test_ensure_float64_forces_and_extract_energy_propagate_cuda_oom() -> None:
    """CUDA OOM from calculator must propagate instead of returning stale forces or None."""
    from scgo.utils.helpers import ensure_float64_forces, extract_energy_from_atoms

    class _OomCalc:
        def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

        def get_potential_energy(
            self, atoms: Atoms | None = None, force_consistent: bool = False
        ) -> float:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms.arrays["forces"] = np.ones((2, 3), dtype=np.float64)
    atoms.calc = _OomCalc()
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        ensure_float64_forces(atoms)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        extract_energy_from_atoms(atoms)


def test_perform_local_relaxation_surface_mode_skips_com_center() -> None:
    """Surface-mode post-relax canonicalize leaves slab COM unshifted."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max() + 1.5)
    atoms = slab.copy() + Atoms("Pt", positions=[[1.0, 1.0, z0]])
    slab_com_before = atoms.get_positions()[:n_slab].mean(axis=0).copy()

    class _NoOpOpt:
        def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
            self.atoms = atoms

        def run(self, fmax: float = 0.05, steps: int = 1) -> bool:
            return True

    opt_cls: Any = _NoOpOpt
    perform_local_relaxation(
        atoms,
        EMT(),
        opt_cls,
        fmax=1.0,
        steps=1,
        center_after_relax=False,
        surface_mode=True,
        n_slab=n_slab,
    )
    slab_com_after = atoms.get_positions()[:n_slab].mean(axis=0)
    np.testing.assert_allclose(slab_com_after, slab_com_before, atol=1e-8)


def test_assign_penalty_energy_attaches_single_point_calculator() -> None:
    """Penalty path must serve energy/forces via SPC without the old calc."""

    class _RaisingCalc:
        def get_potential_energy(
            self, atoms: Atoms | None = None, force_consistent: bool = False
        ) -> float:
            raise RuntimeError("broken calculator")

        def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
            raise RuntimeError("broken calculator")

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms.calc = _RaisingCalc()
    with pytest.raises(RuntimeError, match="broken calculator"):
        atoms.get_potential_energy()

    energy = _assign_penalty_energy(atoms)
    assert energy == PENALTY_ENERGY
    assert atoms.get_potential_energy() == PENALTY_ENERGY
    forces = atoms.get_forces()
    assert forces.shape == (2, 3)
    np.testing.assert_allclose(forces, 0.0)


def test_deep_merge_dicts_does_not_mutate_override() -> None:
    override: dict[str, Any] = {
        "nested": {"items": [1, 2], "tags": {"a"}},
        "new_dict": {"x": 1},
    }
    merged = deep_merge_dicts({"nested": {"k": 0}}, override)
    merged["nested"]["items"].append(3)
    merged["nested"]["tags"].add("b")
    merged["new_dict"]["x"] = 99
    assert override == {
        "nested": {"items": [1, 2], "tags": {"a"}},
        "new_dict": {"x": 1},
    }


def test_prepare_atoms_for_xyz_export_preserves_numpy_scalars() -> None:
    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    atoms.info["np_int"] = np.int64(5)
    atoms.info["np_float"] = np.float64(1.25)
    atoms.info["np_bool"] = np.bool_(True)
    atoms.info["bad"] = object()

    exported = prepare_atoms_for_xyz_export(atoms)
    assert exported.info["np_int"] == 5
    assert exported.info["np_float"] == pytest.approx(1.25)
    assert exported.info["np_bool"] is np.bool_(True)
    assert "bad" not in exported.info


def test_perform_local_relaxation_closes_optimizer_and_reraises_cuda_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = {"count": 0}
    released = {"count": 0}

    class _ClosingOpt:
        def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
            self.atoms = atoms

        def run(self, fmax: float = 0.05, steps: int = 1) -> bool:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")

        def close(self) -> None:
            closed["count"] += 1

    def _fake_release(logger: Any = None) -> str:
        released["count"] += 1
        return ""

    monkeypatch.setattr("scgo.utils.helpers.release_gpu_memory", _fake_release)

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    opt_cls: Any = _ClosingOpt
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        perform_local_relaxation(atoms, EMT(), opt_cls, fmax=0.05, steps=5)

    assert closed["count"] == 1
    assert released["count"] == 1


def test_adsorbate_primary_cell_shift_guards_and_straddling_adsorbate() -> None:
    # Non-PBC with zero cell must return zeros without LinAlgError.
    gas = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], pbc=False)
    np.testing.assert_array_equal(
        adsorbate_primary_cell_shift(gas, n_slab=1), [0, 0, 0]
    )
    np.testing.assert_array_equal(
        adsorbate_primary_cell_shift(gas, n_slab=-1), [0, 0, 0]
    )

    # Straddling 2-atom adsorbate must stay intact (not torn across periodic edge).
    cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 15.0]]
    atoms = Atoms(
        "Pt3",
        positions=[[1.0, 5.0, 2.0], [9.5, 5.0, 4.0], [10.8, 5.0, 4.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    canonicalize_storage_frame(atoms, pbc_aware=True, center=False, n_slab=1)
    # Slab wraps into [0, 10); adsorbate bond length stays 1.3 Å (unbroken).
    assert 0.0 <= atoms.positions[0, 0] < 10.0
    bond = float(np.linalg.norm(atoms.positions[2] - atoms.positions[1]))
    assert bond == pytest.approx(1.3, abs=1e-8)


@pytest.mark.parametrize("bad_surface", ["../escape", "a/b", r"a\b", "bad\x00name"])
def test_get_system_path_key_rejects_unsafe_surface_name(bad_surface: str) -> None:
    with pytest.raises(SCGOValidationError, match="Invalid surface_name"):
        get_system_path_key(["Pt", "Pt"], surface_name=bad_surface)


def test_validate_pair_id_ascii_digits_only() -> None:
    assert validate_pair_id("0_12") == (0, 12)
    with pytest.raises(SCGOValidationError, match="Invalid pair_id format"):
        validate_pair_id("\u0661_\u0662")


def test_logging_fixes_bool_verbosity_filelock_warnings_and_stdout_filter(
    capfd: pytest.CaptureFixture[str],
) -> None:
    for bad in (True, False):
        with pytest.raises(SCGOValidationError, match="Invalid verbosity level"):
            validate_verbosity(bad)

    configure_logging(1, hpc_mode=False)
    assert logging.getLogger("numpy").propagate is True

    # filelock WARNING must still propagate to root output.
    logging.getLogger("filelock").warning("real filelock warning")
    assert "real filelock warning" in capfd.readouterr().out

    # suppress_matching_stdout uses literal substring match (regex metachars safe).
    captured: list[str] = []
    with suppress_matching_stdout("[a.*b]", captured=captured):
        print("keep axxb")
        print("drop [a.*b] here")
    out = capfd.readouterr().out
    assert "keep axxb" in out
    assert "[a.*b]" not in out
    assert len(captured) == 1


def test_combine_atoms_tag_bag_isolation_deep_data_detach_and_stale_tag_strip() -> None:
    """detach_atoms_info deep-copies data; concatenate isolates bags and strips stale DB tags."""
    from scgo.metadata.atoms import set_tags
    from scgo.utils.combine_atoms import (
        concatenate_inherit_cell_pbc,
        detach_atoms_info,
    )

    base = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    set_tags(
        base,
        adsorbate_site_type="top",
        raw_score=5.0,
        potential_energy=-5.0,
        final_id="stale-fid",
        relaxed=True,
    )
    base.info["data"] = {"nested": [1, 2]}
    mob = Atoms("O", positions=[[0, 0, 2.0]])

    c1 = concatenate_inherit_cell_pbc(base, mob)
    c2 = concatenate_inherit_cell_pbc(base, mob)
    set_tags(c1, adsorbate_site_type="bridge")
    assert get_tag(base, "adsorbate_site_type") == "top"
    assert get_tag(c2, "adsorbate_site_type") == "top"

    for stale_key in ("raw_score", "potential_energy", "final_id", "relaxed"):
        assert get_tag(c1, stale_key) is None
        assert get_tag(base, stale_key) is not None

    copied = base.copy()
    detach_atoms_info(copied)
    copied.info["data"]["nested"].append(3)
    assert base.info["data"]["nested"] == [1, 2]


def test_perform_local_relaxation_guards_non_finite_energies(pt2_atoms: Atoms) -> None:
    class _NonFiniteCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, energy: float) -> None:
            super().__init__()
            self._energy = energy

        def calculate(
            self,
            atoms: Atoms | None = None,
            properties: list[str] | None = None,
            system_changes: list[str] | None = None,
        ) -> None:
            super().calculate(atoms, properties, system_changes)
            assert atoms is not None
            self.results = {
                "energy": self._energy,
                "forces": np.zeros((len(atoms), 3), dtype=float),
            }

    for bad_energy in (float("nan"), float("inf")):
        relaxed = pt2_atoms.copy()
        e_out = perform_local_relaxation(
            relaxed, _NonFiniteCalc(bad_energy), FIRE, 0.05, 0
        )
        assert e_out == pytest.approx(PENALTY_ENERGY)
        assert get_tag(relaxed, "relax_converged") is False


def test_canonicalize_relaxed_for_storage_surface_mode_zero_slab_no_recenter() -> None:
    from scgo.utils.helpers import canonicalize_relaxed_for_storage

    slab = Atoms(
        "Pt2",
        positions=[[0.5, 0.5, 1.0], [2.5, 0.5, 1.0]],
        cell=[10.0, 10.0, 20.0],
        pbc=[True, True, False],
    )
    canonicalize_relaxed_for_storage(slab, surface_mode=True, n_slab=0)
    np.testing.assert_allclose(slab.positions[:, 2], [1.0, 1.0])


def test_filter_unique_minima_energy_and_structure_comparator_untagged() -> None:
    from scgo.utils.comparators import (
        EnergyAndStructureComparator,
        PureInteratomicDistanceComparator,
    )
    from scgo.utils.helpers import filter_unique_minima

    a1 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.51, 0.0, 0.0]])
    comp = EnergyAndStructureComparator(0.2, PureInteratomicDistanceComparator())
    unique = filter_unique_minima([(-5.0, a1), (-4.95, a2)], comparer=comp)
    assert len(unique) == 1
    assert get_tag(unique[0][1], "raw_score") == pytest.approx(5.0)
    assert get_tag(a2, "raw_score") is None


def test_canonicalize_storage_frame_empty_atoms_noop() -> None:
    empty = Atoms()
    canonicalize_storage_frame(empty)
    assert len(empty) == 0


def test_geometric_prefilter_bare_surface_and_nonfinite_contacts() -> None:
    from scgo.utils.geometric_prefilter import (
        fails_fast_geometric_prefilter,
        min_close_contact_distance,
    )

    clashed = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    blmin = {(78, 78): 1.8}
    assert fails_fast_geometric_prefilter(clashed, blmin, n_slab=2) is True

    nan_atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    assert min_close_contact_distance(nan_atoms, max_warning_dist=1.0) == 0.0


def test_try_analytical_hessian_suppresses_type_error_not_config_error() -> None:
    from scgo.exceptions import SCGOConfigurationError
    from scgo.utils.helpers import _try_analytical_hessian

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    class _IncompatibleSignatureCalc(Calculator):
        def get_hessian(self, atoms: Atoms, required_kw: int) -> np.ndarray:
            raise AssertionError(f"unreachable: {required_kw}")

    assert _try_analytical_hessian(atoms, _IncompatibleSignatureCalc()) is None

    class _ConfigErrorCalc(Calculator):
        def get_hessian(self, atoms: Atoms) -> np.ndarray:
            raise SCGOConfigurationError("bad hessian config")

    with pytest.raises(SCGOConfigurationError, match="bad hessian config"):
        _try_analytical_hessian(atoms, _ConfigErrorCalc())


def test_filter_unique_minima_ignores_bool_comparer_energy_tolerance() -> None:
    from scgo.utils.comparators import PureInteratomicDistanceComparator
    from scgo.utils.helpers import filter_unique_minima

    class _BoolTolComparer(PureInteratomicDistanceComparator):
        energy_tolerance = True  # must not be treated as 1.0 eV

    a1 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    # 0.5 eV gap exceeds auto tolerance (~0.01 eV) but would be merged if True==1.0 eV.
    unique = filter_unique_minima([(-5.0, a1), (-4.5, a2)], comparer=_BoolTolComparer())
    assert len(unique) == 2


def test_ensure_float64_forces_preserves_raw_forces_and_zero_energy_tol() -> None:
    """Raw forces stay intact on calc.results under FixAtoms; resolve_energy_tolerance accepts 0.0."""
    from ase.calculators.emt import EMT

    from scgo.utils.helpers import ensure_float64_forces, resolve_energy_tolerance

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.calc = EMT()
    raw_before = np.asarray(
        atoms.get_forces(apply_constraint=False), dtype=float
    ).copy()
    assert np.linalg.norm(raw_before[0]) > 0.1

    constrained = ensure_float64_forces(atoms)
    np.testing.assert_allclose(constrained[0], [0.0, 0.0, 0.0], atol=1e-12)
    raw_after = np.asarray(atoms.calc.results["forces"], dtype=float)
    np.testing.assert_allclose(raw_after[0], raw_before[0], atol=1e-12)

    assert resolve_energy_tolerance(0.0) == 0.0


def test_canonicalize_storage_frame_wraps_bare_surface_slab() -> None:
    from scgo.utils.helpers import canonicalize_storage_frame

    slab = Atoms(
        "Pt2",
        positions=[[0.5, 0.5, 5.0], [11.2, -0.3, 7.0]],
        cell=[10.0, 10.0, 20.0],
        pbc=[True, True, False],
    )
    canonicalize_storage_frame(slab, pbc_aware=True, n_slab=2)
    np.testing.assert_allclose(slab.positions[1, :2], [1.2, 9.7], atol=1e-9)


def test_canonicalize_degenerate_pbc_and_nonfinite_hessian_guard() -> None:
    """Degenerate PBC cells preserve coordinates; non-finite analytical Hessian triggers FD fallback."""
    from typing import Any, cast

    from scgo.utils.helpers import (
        _try_analytical_hessian,
        apply_primary_cell_shift,
        canonicalize_storage_frame,
    )

    zero_z = Atoms(
        "Pt2",
        positions=[[1.0, 1.0, 5.0], [2.0, 2.0, 6.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=[True, True, True],
    )
    canonicalize_storage_frame(zero_z, center=False)
    np.testing.assert_allclose(zero_z.positions[:, 2], [5.0, 6.0])

    tiny_z = Atoms(
        "Pt2",
        positions=[[1.0, 1.0, 5.0], [2.0, 2.0, 6.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1e-12]],
        pbc=[True, True, True],
    )
    apply_primary_cell_shift(tiny_z, np.zeros(3))
    np.testing.assert_allclose(tiny_z.positions[:, 2], [5.0, 6.0])

    class _NanHessCalc:
        def get_hessian(self, atoms: Atoms) -> np.ndarray:
            arr = np.zeros((3 * len(atoms), 3 * len(atoms)), dtype=float)
            arr[0, 0] = float("nan")
            return arr

    assert (
        _try_analytical_hessian(
            Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
            cast(Any, _NanHessCalc()),
        )
        is None
    )


def test_perform_local_relaxation_non_finite_without_penalty_clears_tags_and_calc() -> (
    None
):
    """assign_penalty_on_non_finite=False strips stale energy/fmax tags and detaches live calc."""
    import math

    from ase.calculators.calculator import Calculator
    from ase.optimize import BFGS

    from scgo.metadata.atoms import get_tag, set_tags
    from scgo.utils.helpers import (
        extract_minima_from_database,
        perform_local_relaxation,
    )

    class _NanCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=()):
            self.results = {
                "energy": float("nan"),
                "forces": np.zeros((len(atoms), 3)),
            }

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    set_tags(atoms, potential_energy=-1.0, raw_score=1.0, final_fmax=0.01)
    calc = _NanCalc()
    atoms.calc = calc
    e = perform_local_relaxation(
        atoms, calc, BFGS, fmax=0.05, steps=0, assign_penalty_on_non_finite=False
    )
    assert math.isnan(e)
    assert atoms.calc is None
    assert get_tag(atoms, "potential_energy") is None
    assert get_tag(atoms, "raw_score") is None
    assert get_tag(atoms, "final_fmax") is None
    assert get_tag(atoms, "non_finite_energy") is True

    # extract_minima_from_database skips NaN/inf energies without corrupting sort order.
    a_hi = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    a_nan = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    a_lo = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    set_tags(a_hi, raw_score=-2.0)
    a_nan.info["key_value_pairs"] = {"raw_score": float("nan")}
    set_tags(a_lo, raw_score=-1.0)
    extracted = extract_minima_from_database([a_hi, a_nan, a_lo])
    assert [e_val for e_val, _ in extracted] == [1.0, 2.0]


def test_perform_local_relaxation_stamps_converged_true_and_steps() -> None:
    """Converged perform_local_relaxation stamps relax_converged=True and finite relaxation_steps."""
    from ase.calculators.emt import EMT
    from ase.optimize import BFGS

    from scgo.metadata.atoms import get_tag
    from scgo.utils.helpers import perform_local_relaxation

    atoms = Atoms(
        "Pt2", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]], cell=[12, 12, 12]
    )
    energy = perform_local_relaxation(atoms, EMT(), BFGS, fmax=0.05, steps=30)
    assert np.isfinite(energy)
    assert get_tag(atoms, "relax_converged") is True
    steps = get_tag(atoms, "relaxation_steps")
    assert isinstance(steps, int) and steps >= 0


def test_utils_gaps_site_counts_validation_cache_output_paths_and_dedup(
    tmp_path,
) -> None:
    """Cover site_counts non-canonical labels, Fraction overflow, cache/output_paths/validation/dedup helpers."""
    from fractions import Fraction

    from ase.constraints import FixBondLengths

    from scgo.exceptions import SCGOValidationError
    from scgo.initialization.candidate_discovery import deduplicate_seed_candidates
    from scgo.utils.cache import UnifiedCache, atoms_geometry_cache_key
    from scgo.utils.comparators import PureInteratomicDistanceComparator
    from scgo.utils.output_paths import (
        check_unique_campaign_keys,
        has_matching_xyz_files,
        prune_stale_xyz_files,
    )
    from scgo.utils.site_counts import record_site_type, record_site_types
    from scgo.utils.validation import (
        as_int_like,
        extract_fixbondlengths_pairs,
        format_symbols_preview,
        validate_element_symbol,
        validate_positive,
    )

    # Non-canonical site labels like directional_fallback are tallied.
    counts: dict[str, int] = {"vertex": 0, "edge": 0, "facet": 0}
    record_site_type(counts, "directional_fallback")
    record_site_types(counts, ["directional_fallback", "", None])
    assert counts["directional_fallback"] == 2

    # Fraction overflow raises SCGOValidationError, never OverflowError.
    with pytest.raises(SCGOValidationError, match="finite"):
        validate_positive("k", Fraction(10**400, 1), strict=True)  # type: ignore[arg-type]
    assert as_int_like("n", Fraction(10**400, 1)) == 10**400
    with pytest.raises(SCGOValidationError, match="int-like"):
        as_int_like("n", Fraction(10**400 + 1, 2))

    # Validation & comparator helpers.
    assert validate_element_symbol("Pt") == "Pt"
    with pytest.raises(SCGOValidationError, match="element"):
        validate_element_symbol("NotAnElement")
    assert format_symbols_preview(["Pt"] * 15, limit=3).endswith("...")
    a = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a.set_constraint(FixBondLengths([(0, 1)]))
    assert extract_fixbondlengths_pairs(a) == [(0, 1)]
    assert PureInteratomicDistanceComparator(n_top=0).active_atom_count(5) == 5

    # Cache helpers.
    assert atoms_geometry_cache_key(a) == atoms_geometry_cache_key(a.copy())
    uc = UnifiedCache(max_size=8)
    assert uc.get_or_compute("ns", "k", lambda: 42) == 42
    uc.clear_namespace("ns")
    assert uc.get("ns", "k") is None

    # Output path helpers.
    p1 = tmp_path / "Pt2_minimum_1.xyz"
    p2 = tmp_path / "Pt2_minimum_2.xyz"
    p1.write_text("x", encoding="utf-8")
    p2.write_text("y", encoding="utf-8")
    assert has_matching_xyz_files(str(tmp_path), "Pt2_minimum_", "*.xyz") is True
    prune_stale_xyz_files(str(tmp_path), "Pt2_minimum_", "*.xyz", keep={p1})
    assert p1.exists() and not p2.exists()
    with pytest.raises(SCGOValidationError, match="Duplicate"):
        check_unique_campaign_keys(["k1", "k1"], "unit_campaign")

    # Boundary-straddling identical structures deduplicate under energy_bin=0.01.
    deduped = deduplicate_seed_candidates(
        [(0.0049, a.copy()), (0.0051, a.copy())], energy_bin=0.01
    )
    assert len(deduped) == 1
