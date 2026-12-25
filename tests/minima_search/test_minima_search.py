"""Tests for scgo.minima_search core orchestration."""

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.io import read
from numpy.random import Generator

import scgo.minima_search.core as main_mod
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.minima_search import run_trials, scgo
from scgo.system_types import AdsorbateDefinition
from scgo.utils.helpers import is_true_minimum
from tests.helpers import (
    assert_minima_structurally_valid,
    create_test_atoms,
    setup_test_atoms,
)


class TestRequireCalculator:
    """Tests for _require_calculator function."""

    def test_require_calculator_with_none(self) -> None:
        """Test that None calculator raises SCGOValidationError."""
        with pytest.raises(
            SCGOValidationError, match="calculator_for_global_optimization is required"
        ):
            main_mod._require_calculator(None)

    def test_require_calculator_with_calculator(self) -> None:
        """Test that provided calculator is returned unchanged."""
        provided_calc = EMT()
        calc = main_mod._require_calculator(provided_calc)
        assert calc is provided_calc


class TestScgoFunction:
    """Tests for scgo() function - single GO run orchestration."""

    def test_scgo_with_bh_optimizer(self, tmp_path: Path, rng: Generator) -> None:
        """Test scgo() with basin hopping optimizer."""
        composition = ["Pt", "Pt", "Pt"]
        output_dir = str(tmp_path / "test_bh")
        optimizer_kwargs = {
            "niter": 2,
            "niter_local_relaxation": 3,
            "system_type": "gas_cluster",
        }

        results = scgo(
            composition=composition,
            global_optimizer="bh",
            global_optimizer_kwargs=optimizer_kwargs,
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )

        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))
        # Should create output directory
        assert os.path.exists(output_dir)

    def test_scgo_with_ga_optimizer(self, tmp_path: Path, rng: Generator) -> None:
        """Test scgo() with genetic algorithm optimizer."""
        composition = ["Pt", "Pt", "Pt"]
        output_dir = str(tmp_path / "test_ga")
        optimizer_kwargs = {
            "niter": 2,
            "population_size": 3,
            "niter_local_relaxation": 3,
            "system_type": "gas_cluster",
        }

        results = scgo(
            composition=composition,
            global_optimizer="ga",
            global_optimizer_kwargs=optimizer_kwargs,
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )

        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))
        assert os.path.exists(output_dir)

    def test_scgo_with_simple_optimizer(self, tmp_path: Path, rng: Generator) -> None:
        """Test scgo() with simple optimizer."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "test_simple")
        optimizer_kwargs = {"niter": 1, "system_type": "gas_cluster"}

        results = scgo(
            composition=composition,
            global_optimizer="simple",
            global_optimizer_kwargs=optimizer_kwargs,
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )

        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))

    def test_scgo_requires_system_type(self, tmp_path: Path, rng: Generator) -> None:
        with pytest.raises(SCGOValidationError, match="system_type must be set"):
            scgo(
                composition=["Pt", "Pt"],
                global_optimizer="simple",
                global_optimizer_kwargs={"niter": 1},
                output_dir=str(tmp_path / "missing_system_type"),
                rng=rng,
                calculator_for_global_optimization=EMT(),
                verbosity=0,
            )

    def test_scgo_surface_bh_is_supported(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
        surface_config = main_mod.SurfaceSystemConfig(
            slab=slab,
            adsorption_height_min=1.0,
            adsorption_height_max=2.5,
        )

        captured: dict[str, Any] = {}

        def _fake_bh_go(*, atoms: Atoms, **kwargs: Any) -> list[tuple[float, Atoms]]:
            captured["atoms"] = atoms
            captured["kwargs"] = kwargs
            return []

        monkeypatch.setattr(main_mod, "bh_go", _fake_bh_go)
        monkeypatch.setitem(main_mod._ALGORITHM_REGISTRY, "bh", _fake_bh_go)

        results = scgo(
            composition=["Pt", "O", "H"],
            global_optimizer="bh",
            global_optimizer_kwargs={
                "niter": 1,
                "niter_local_relaxation": 1,
                "system_type": "surface_cluster_adsorbate",
                "surface_config": surface_config,
                "adsorbate_definition": AdsorbateDefinition(
                    core_symbols=["Pt"],
                    adsorbate_symbols=["O", "H"],
                ),
                "adsorbate_fragment_template": Atoms(
                    symbols=["O", "H"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]
                ),
            },
            output_dir=str(tmp_path / "surface_bh"),
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )
        assert results == []
        assert len(captured["atoms"]) > len(slab)

    def test_scgo_gas_adsorbate_bh_strips_init_only_kwargs(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_bh_go(*, atoms: Atoms, **kwargs: Any) -> list[tuple[float, Atoms]]:
            captured["atoms"] = atoms
            captured["kwargs"] = kwargs
            return []

        monkeypatch.setattr(main_mod, "bh_go", _fake_bh_go)
        monkeypatch.setitem(main_mod._ALGORITHM_REGISTRY, "bh", _fake_bh_go)

        ads_def = AdsorbateDefinition(
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O"],
            adsorbate_fragment_lengths=[1],
        )
        frag = Atoms(symbols=["O"], positions=[[0.0, 0.0, 0.0]])

        results = scgo(
            composition=["Pt", "Pt", "O"],
            global_optimizer="bh",
            global_optimizer_kwargs={
                "niter": 1,
                "niter_local_relaxation": 1,
                "system_type": "gas_cluster_adsorbate",
                "adsorbate_definition": ads_def,
                "adsorbate_fragment_template": frag,
                "vacuum": 12.0,
                "init_mode": "smart",
                "max_hierarchical_attempts": 5,
                "previous_search_glob": "**/*.db",
            },
            output_dir=str(tmp_path / "gas_bh"),
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )
        assert results == []
        assert len(captured["atoms"]) == 3
        bh_kwargs = captured["kwargs"]
        assert bh_kwargs["adsorbate_definition"] == ads_def
        assert "adsorbate_fragment_template" in bh_kwargs
        assert "vacuum" not in bh_kwargs
        assert "init_mode" not in bh_kwargs
        assert "max_hierarchical_attempts" not in bh_kwargs
        assert "previous_search_glob" not in bh_kwargs

    def test_scgo_gas_adsorbate_empty_core_is_noop(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        results = scgo(
            composition=["O", "H"],
            global_optimizer="ga",
            global_optimizer_kwargs={
                "niter": 1,
                "population_size": 2,
                "system_type": "gas_cluster_adsorbate",
                "adsorbate_definition": AdsorbateDefinition(
                    core_symbols=[],
                    adsorbate_symbols=["O", "H"],
                    adsorbate_fragment_lengths=[2],
                ),
                "adsorbate_fragment_template": Atoms(
                    symbols=["O", "H"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]
                ),
            },
            output_dir=str(tmp_path / "gas_empty_core_noop"),
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )
        assert results == []

    def test_scgo_unknown_optimizer(self, tmp_path: Path, rng: Generator) -> None:
        """Test scgo() raises error for unknown optimizer."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "test_unknown")

        with pytest.raises(SCGOValidationError, match="Unknown global_optimizer"):
            scgo(
                composition=composition,
                global_optimizer="unknown",  # type: ignore[arg-type]
                global_optimizer_kwargs={"system_type": "gas_cluster"},
                output_dir=output_dir,
                rng=rng,
                calculator_for_global_optimization=EMT(),
                verbosity=0,
            )

    def test_scgo_creates_output_directory(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        """Test scgo() creates output directory if it doesn't exist."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "new_dir" / "subdir")

        scgo(
            composition=composition,
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )

        assert os.path.exists(output_dir)

    def test_scgo_adds_provenance(self, tmp_path: Path, rng: Generator) -> None:
        """Test scgo() adds provenance metadata to results."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "test_provenance")
        run_id = "test_run_123"

        results = scgo(
            composition=composition,
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=output_dir,
            rng=rng,
            run_id=run_id,
            calculator_for_global_optimization=EMT(),
            verbosity=0,
        )

        from scgo.metadata.atoms import get_tag

        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))
        for _, atoms in results:
            assert get_tag(atoms, "run_id") == run_id

    def test_scgo_empty_composition(self, tmp_path: Path, rng: Generator) -> None:
        """Test scgo() raises error for empty composition."""
        composition: list[str] = []
        output_dir = str(tmp_path / "test_empty")

        with pytest.raises(SCGOValidationError, match="Composition cannot be empty"):
            scgo(
                composition=composition,
                global_optimizer="simple",
                global_optimizer_kwargs={"niter": 1},
                output_dir=output_dir,
                rng=rng,
                verbosity=0,
            )


class TestRunTrials:
    """Tests for run_trials() function - single run orchestration."""

    def test_run_trials_single_run(self, tmp_path: Path, rng: Generator) -> None:
        """Test run_trials() with a single datetime-tagged run."""
        composition = ["Pt", "Pt", "Pt"]
        output_dir = str(tmp_path / "trials_test")

        results = run_trials(
            composition=composition,
            global_optimizer="bh",
            global_optimizer_kwargs={
                "niter": 2,
                "niter_local_relaxation": 3,
                "system_type": "gas_cluster",
            },
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            verbosity=0,
        )

        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))
        assert os.path.exists(output_dir)

    def test_run_trials_creates_db_at_run_root(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        """Test run_trials() places database directly under run_*/."""
        composition = ["Pt", "Pt", "Pt"]
        output_dir = str(tmp_path / "trials_multi")

        run_trials(
            composition=composition,
            global_optimizer="bh",
            global_optimizer_kwargs={
                "niter": 2,
                "niter_local_relaxation": 3,
                "system_type": "gas_cluster",
            },
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            verbosity=0,
        )

        run_dirs = [d for d in os.listdir(output_dir) if d.startswith("run_")]
        assert len(run_dirs) == 1
        run_dir = os.path.join(output_dir, run_dirs[0])
        assert os.path.exists(os.path.join(run_dir, "bh_go.db"))
        assert not os.path.exists(os.path.join(run_dir, "trial_1"))

    def test_run_trials_missing_system_type_raises(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        """Test run_trials() requires system_type in global_optimizer_kwargs."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "trials_missing_st")

        with pytest.raises(SCGOValidationError, match="system_type must be set"):
            run_trials(
                composition=composition,
                global_optimizer="bh",
                global_optimizer_kwargs={"niter": 1},
                output_dir=output_dir,
                rng=rng,
                verbosity=0,
            )

    def test_run_trials_creates_run_directory(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        """Test run_trials() creates run-specific directory."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "trials_run_dir")

        run_trials(
            composition=composition,
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            verbosity=0,
        )

        # Should create run_* directory
        run_dirs = [d for d in os.listdir(output_dir) if d.startswith("run_")]
        assert len(run_dirs) == 1

    def test_run_trials_with_run_id(self, tmp_path: Path, rng: Generator) -> None:
        """Test run_trials() uses provided run_id."""
        composition = ["Pt", "Pt"]
        output_dir = str(tmp_path / "trials_custom_id")
        custom_run_id = "custom_run_123"

        run_trials(
            composition=composition,
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=output_dir,
            rng=rng,
            run_id=custom_run_id,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            verbosity=0,
        )

        # Should create directory with custom run_id
        run_dir = os.path.join(output_dir, custom_run_id)
        assert os.path.exists(run_dir)

    def test_run_trials_with_ga(self, tmp_path: Path, rng: Generator) -> None:
        """Test run_trials() with genetic algorithm."""
        composition = ["Pt", "Pt", "Pt"]
        output_dir = str(tmp_path / "trials_ga")

        results = run_trials(
            composition=composition,
            global_optimizer="ga",
            global_optimizer_kwargs={
                "niter": 2,
                "population_size": 3,
                "niter_local_relaxation": 3,
                "n_jobs_population_init": 1,
                "system_type": "gas_cluster",
            },
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            verbosity=0,
        )

        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))

    def test_run_trials_no_minima_found(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test run_trials() returns empty list when no minima found."""
        composition = ["Pt"]
        output_dir = str(tmp_path / "trials_no_minima")
        monkeypatch.setattr(main_mod, "scgo", lambda **_kw: [])

        results = run_trials(
            composition=composition,
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            verbosity=0,
        )

        assert results == []


def _slab_pt_adsorbate_pair(
    *, mobile_xy: tuple[float, float] = (0.1, 0.1), wrap_x: bool = False
) -> tuple[Atoms, Atoms, int]:
    """Build reference and x-wrapped slab+Pt adsorbate minima with surface metadata."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 2.1
    ref = slab.copy() + Atoms("Pt", positions=[[mobile_xy[0], mobile_xy[1], z0]])
    x_mob = slab.cell[0, 0] - mobile_xy[0] if wrap_x else mobile_xy[0]
    wrapped = slab.copy() + Atoms("Pt", positions=[[x_mob, mobile_xy[1], z0]])
    for atoms in (ref, wrapped):
        atoms.pbc = slab.pbc
        set_tags(
            atoms,
            run_id="run_test",
            system_type="surface_cluster",
            n_slab_atoms=n_slab,
            raw_score=0.0,
        )
    return ref, wrapped, n_slab


class TestRunTrialsSurfaceAlignment:
    """Slab final minima are aligned to the lowest-energy minimum before write."""

    def test_resolve_surface_alignment_defaults(self) -> None:
        from scgo.system_types import get_system_policy

        kwargs = main_mod._resolve_surface_alignment_kwargs(
            get_system_policy("surface_cluster"),
            {"system_type": "surface_cluster", "surface_config": object()},
        )
        assert kwargs is not None
        assert kwargs["enable_cell_remap"] is True
        assert kwargs["max_lattice_shift"] == 1

    def test_resolve_surface_alignment_gas_returns_none(self) -> None:
        from scgo.system_types import get_system_policy

        assert (
            main_mod._resolve_surface_alignment_kwargs(
                get_system_policy("gas_cluster"), {"system_type": "gas_cluster"}
            )
            is None
        )

    def test_resolve_surface_alignment_reads_params(self) -> None:
        from scgo.surface.config import SurfaceSystemConfig
        from scgo.system_types import get_system_policy

        slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
        cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
        kwargs = main_mod._resolve_surface_alignment_kwargs(
            get_system_policy("surface_cluster"),
            {
                "system_type": "surface_cluster",
                "surface_config": cfg,
                "neb_surface_cell_remap": False,
                "neb_surface_max_lattice_shift": 3,
            },
        )
        assert kwargs is not None
        assert kwargs["enable_cell_remap"] is False
        assert kwargs["max_lattice_shift"] == 3

    def test_resolve_n_core_mobile_from_metadata_and_definition(self) -> None:
        atoms = Atoms("Pt2OH", positions=[[0, 0, 0], [2, 0, 0], [1, 0, 1], [1, 0, 2]])
        set_tags(atoms, n_core_atoms=2)
        assert main_mod._resolve_n_core_mobile_for_alignment(atoms, {}) == 2
        bare = Atoms("Pt2OH", positions=[[0, 0, 0], [2, 0, 0], [1, 0, 1], [1, 0, 2]])
        assert (
            main_mod._resolve_n_core_mobile_for_alignment(
                bare,
                {
                    "adsorbate_definition": AdsorbateDefinition(
                        core_symbols=["Pt", "Pt"],
                        adsorbate_symbols=["O", "H"],
                        adsorbate_fragment_lengths=[2],
                    )
                },
            )
            == 2
        )

    def test_align_slab_forwards_n_core_mobile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_align(
            _reactant: Atoms, product_positions: Any, **kwargs: Any
        ) -> tuple[np.ndarray, bool]:
            captured.update(kwargs)
            return np.asarray(product_positions, dtype=float), False

        monkeypatch.setattr(main_mod, "align_product_for_neb", _fake_align)
        ref = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]], cell=[5, 5, 10], pbc=True)
        cand = ref.copy()
        main_mod._align_slab_minimum_to_reference(
            ref,
            cand,
            n_slab=1,
            enable_cell_remap=True,
            max_lattice_shift=1,
            n_core_mobile=1,
        )
        assert captured.get("n_core_mobile") == 1
        assert captured.get("surface_cell_remap") is True
        assert captured.get("surface_max_lattice_shift") == 1
        assert captured.get("allow_symmetry_copies") is False
        assert np.allclose(cand.get_positions(), ref.get_positions())

    def test_align_slab_does_not_apply_symmetry_copies(self) -> None:
        """GO write-out must not apply discrete symmetry copies."""
        from scgo.ts_search.neb_surface import (
            apply_inplane_symmetry,
            inplane_symmetry_operations,
            symmetry_anchor_center,
        )

        slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=False)
        slab.pbc = [True, True, False]
        n_slab = len(slab)
        z0 = float(slab.get_positions()[:, 2].max()) + 2.1
        ref = slab.copy() + Atoms(
            "PtPt",
            positions=[[1.0, 1.0, z0], [2.5, 1.0, z0]],
        )
        mats = [
            rot
            for rot, tau in inplane_symmetry_operations(ref, n_slab=n_slab)
            if float(np.linalg.norm(tau)) <= 1e-6
        ]
        center = symmetry_anchor_center(ref, n_slab=n_slab)
        assert len(mats) > 1 and center is not None
        mobile_mask = np.zeros(len(ref), dtype=bool)
        mobile_mask[n_slab:] = True
        anchor_mask = np.zeros(len(ref), dtype=bool)
        anchor_mask[:n_slab] = True
        cand = ref.copy()
        cand.set_positions(
            apply_inplane_symmetry(
                ref.get_positions(),
                mats[1],
                center=center,
                mobile_mask=mobile_mask,
                anchor_mask=anchor_mask,
                ref_pos=ref.get_positions(),
            ),
            apply_constraint=False,
        )
        main_mod._align_slab_minimum_to_reference(
            ref,
            cand,
            n_slab=n_slab,
            enable_cell_remap=True,
            max_lattice_shift=1,
        )
        disp = np.linalg.norm(
            cand.get_positions()[n_slab:] - ref.get_positions()[n_slab:], axis=1
        )
        assert float(np.max(disp)) > 0.5

    def test_run_trials_aligns_slab_final_minima_to_best(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, wrapped, _n_slab = _slab_pt_adsorbate_pair(wrap_x=True)
        align_calls = 0

        def _fake_scgo(**_kwargs: Any) -> list[tuple[float, Atoms]]:
            return [(-1.0, ref), (-0.5, wrapped)]

        monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

        orig_align = main_mod._align_slab_minimum_to_reference

        def _spy_align(reference: Atoms, candidate: Atoms, **kwargs: Any) -> None:
            nonlocal align_calls
            align_calls += 1
            orig_align(reference, candidate, **kwargs)

        monkeypatch.setattr(main_mod, "_align_slab_minimum_to_reference", _spy_align)

        from scgo.surface.config import SurfaceSystemConfig

        slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
        cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
        output_dir = str(tmp_path / "slab_align")

        run_trials(
            composition=["Pt"],
            global_optimizer="simple",
            global_optimizer_kwargs={
                "niter": 1,
                "system_type": "surface_cluster",
                "surface_config": cfg,
            },
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            tag_final_minima=False,
            verbosity=0,
        )

        assert align_calls == 1
        xyz_dir = os.path.join(output_dir, "final_unique_minima")
        written = sorted(f for f in os.listdir(xyz_dir) if f.endswith(".xyz"))
        assert len(written) == 2
        best_written = read(os.path.join(xyz_dir, written[0]))
        second_written = read(os.path.join(xyz_dir, written[1]))
        assert isinstance(best_written, Atoms)
        assert isinstance(second_written, Atoms)
        disp = second_written.get_positions() - best_written.get_positions()
        assert abs(float(disp[-1, 0])) < 0.5

    def test_run_trials_forwards_alignment_knobs(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, wrapped, n_slab = _slab_pt_adsorbate_pair(wrap_x=True)
        captured: dict[str, int] = {}

        def _fake_scgo(**_kwargs: Any) -> list[tuple[float, Atoms]]:
            return [(-1.0, ref), (-0.5, wrapped)]

        monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

        from scgo.ts_search import neb_alignment as align_mod

        orig_pbc = align_mod._align_product_surface_pbc

        def _spy_pbc(reactant: Atoms, product_positions: Any, **kwargs: Any) -> Any:
            captured["max_lattice_shift"] = kwargs.get("max_lattice_shift", -1)
            return orig_pbc(reactant, product_positions, **kwargs)

        monkeypatch.setattr(align_mod, "_align_product_surface_pbc", _spy_pbc)

        from scgo.surface.config import SurfaceSystemConfig

        slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
        cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)

        run_trials(
            composition=["Pt"],
            global_optimizer="simple",
            global_optimizer_kwargs={
                "niter": 1,
                "system_type": "surface_cluster",
                "surface_config": cfg,
                "neb_surface_max_lattice_shift": 2,
            },
            output_dir=str(tmp_path / "slab_knobs"),
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            tag_final_minima=False,
            verbosity=0,
        )

        assert captured["max_lattice_shift"] == 2
        assert n_slab > 0

    def test_run_trials_gas_skips_slab_alignment(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atoms = create_test_atoms(["Pt", "Pt"])
        set_tags(atoms, run_id="run_test", system_type="gas_cluster")
        align_calls = 0

        def _fake_scgo(**_kwargs: Any) -> list[tuple[float, Atoms]]:
            return [(-1.0, atoms)]

        monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

        def _spy_align(*_args: Any, **_kwargs: Any) -> None:
            nonlocal align_calls
            align_calls += 1

        monkeypatch.setattr(main_mod, "_align_slab_minimum_to_reference", _spy_align)

        run_trials(
            composition=["Pt", "Pt"],
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=str(tmp_path / "gas_no_align"),
            rng=rng,
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            tag_final_minima=False,
            verbosity=0,
        )

        assert align_calls == 0


class TestWriteResultsSummary:
    """Tests for _write_results_summary function."""

    def test_write_results_summary_creates_file(self, tmp_path: Path) -> None:
        """Test _write_results_summary creates summary file."""
        output_dir = str(tmp_path / "summary_test")
        os.makedirs(output_dir, exist_ok=True)

        # Create some dummy results
        atoms1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        setup_test_atoms(atoms1)
        atoms2 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])
        setup_test_atoms(atoms2)

        results = [(-10.0, atoms1), (-15.0, atoms2)]

        sample_params = {"global_optimizer": "bh"}
        main_mod._write_results_summary(
            output_dir=output_dir,
            final_minima=results,
            composition_str="Pt5",
            run_id="test_run_123",
            params=sample_params,
        )

        summary_file = os.path.join(output_dir, "results_summary.json")
        assert os.path.exists(summary_file)

        # Verify content
        with open(summary_file) as f:
            summary = json.load(f)

        assert "composition" in summary
        assert summary["composition"] == "Pt5"
        assert "total_unique_minima" in summary
        assert summary["total_unique_minima"] == 2
        assert summary["params"] == sample_params
        assert summary["run_metadata_relpath"] == "test_run_123/metadata.json"
        assert summary["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
        assert isinstance(summary.get("scgo_version"), str) and summary["scgo_version"]
        assert isinstance(summary.get("python_version"), str)
        assert isinstance(summary.get("created_at"), str)

    def test_write_results_summary_empty_results(self, tmp_path: Path) -> None:
        """Test _write_results_summary handles empty results."""
        output_dir = str(tmp_path / "summary_empty")
        os.makedirs(output_dir, exist_ok=True)

        main_mod._write_results_summary(
            output_dir=output_dir,
            final_minima=[],
            composition_str="Pt2",
            run_id="test_run_empty",
            params=None,
        )

        summary_file = os.path.join(output_dir, "results_summary.json")
        assert os.path.exists(summary_file)

        with open(summary_file) as f:
            summary = json.load(f)

        assert summary["total_unique_minima"] == 0
        assert summary["params"] is None
        assert summary["run_metadata_relpath"] == "test_run_empty/metadata.json"
        assert summary["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
        assert isinstance(summary.get("scgo_version"), str) and summary["scgo_version"]


def test_scgo_ga_delegates_to_ga_go(
    monkeypatch: pytest.MonkeyPatch, rng: Generator, tmp_path: Path
) -> None:
    """Unified GA path in scgo() calls ga_go."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    called = {"ga": False}

    def fake_ga_go(**kwargs: Any) -> list[tuple[float, Atoms]]:
        _ = kwargs
        called["ga"] = True
        return [(-1.0, atoms.copy())]

    monkeypatch.setattr(main_mod, "ga_go", fake_ga_go)

    results = scgo(
        composition=["H", "H"],
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "population_size": 2,
            "system_type": "gas_cluster",
        },
        output_dir=str(tmp_path / "ga_delegate"),
        rng=rng,
        calculator_for_global_optimization=EMT(),
        verbosity=0,
    )

    assert called["ga"] is True
    assert len(results) == 1
    assert results[0][0] == pytest.approx(-1.0)
    assert results[0][1].get_chemical_symbols() == ["H", "H"]


def test_run_trials_backfills_run_id_before_xyz_filename(
    monkeypatch: pytest.MonkeyPatch, rng: Generator, tmp_path: Path
) -> None:
    """Exported XYZ filename must carry the run_id even when scgo returns untagged atoms."""
    untagged = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    monkeypatch.setattr(main_mod, "scgo", lambda **_kw: [(-2.0, untagged.copy())])

    output_dir = tmp_path / "Pt2_searches"
    run_id = "run_20260101_120000_000001"
    minima = run_trials(
        composition=["Pt", "Pt"],
        global_optimizer="bh",
        global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
        output_dir=str(output_dir),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        tag_final_minima=False,
        rng=rng,
        verbosity=0,
        run_id=run_id,
        clean=True,
    )
    assert len(minima) == 1
    xyz_files = list((output_dir / "final_unique_minima").glob("*.xyz"))
    assert len(xyz_files) == 1
    assert run_id in xyz_files[0].name
    assert "_unknown.xyz" not in xyz_files[0].name


def test_sanitize_global_optimizer_kwargs_for_metadata_surface_config() -> None:
    """surface_config must not embed ASE Atoms in JSON metadata."""
    from ase.build import fcc111

    from scgo.surface.config import SurfaceSystemConfig

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    cfg = SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=1.0,
        adsorption_height_max=2.0,
    )
    raw = {"niter": 1, "surface_config": cfg, "relaxer": object()}
    clean = main_mod._sanitize_global_optimizer_kwargs_for_metadata(raw)
    assert "relaxer" not in clean
    assert isinstance(clean["surface_config"], dict)
    assert clean["surface_config"]["present"] is True
    assert clean["surface_config"]["n_slab_atoms"] == len(slab)
    assert clean["surface_config"]["slab_chemical_symbols"] == list(
        slab.get_chemical_symbols()
    )
    assert clean["surface_config"]["surface_normal_axis"] == 2
    assert clean["surface_config"]["fix_all_slab_atoms"] is True
    assert clean["surface_config"]["n_fix_bottom_slab_layers"] is None
    assert clean["surface_config"]["n_relax_top_slab_layers"] is None
    assert clean["surface_config"]["adsorption_height_min"] == 1.0
    assert clean["surface_config"]["adsorption_height_max"] == 2.0
    assert clean["surface_config"]["comparator_use_mic"] is True
    assert clean["surface_config"]["cluster_init_vacuum"] == 8.0
    assert clean["surface_config"]["init_mode"] == "smart"
    assert clean["surface_config"]["max_placement_attempts"] == 200


def test_run_trials_passes_hessian_params_to_is_true_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """Preset Hessian knobs must reach is_true_minimum when validation is enabled."""
    captured: dict[str, object] = {}

    def _fake_is_true_minimum(*, atoms: Atoms, calculator: Any, **kwargs: Any) -> bool:
        _ = (atoms, calculator)
        captured.update(kwargs)
        return True

    monkeypatch.setattr(main_mod, "is_true_minimum", _fake_is_true_minimum)

    def _fake_scgo(*_args: Any, **_kwargs: Any) -> list[tuple[float, Atoms]]:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
        atoms.calc = EMT()
        energy = float(atoms.get_potential_energy())
        return [(energy, atoms)]

    monkeypatch.setattr(main_mod, "scgo", _fake_scgo)
    monkeypatch.setattr(
        main_mod, "filter_unique_minima", lambda candidates, *_args, **_kw: candidates
    )

    outdir = str(tmp_path / "searches")
    run_trials(
        composition=["Pt", "Pt"],
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 1,
            "system_type": "gas_cluster",
        },
        output_dir=outdir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=True,
        check_hessian=False,
        fmax_threshold=0.02,
        imag_freq_threshold=25.0,
        rng=rng,
        clean=True,
    )

    assert captured.get("check_hessian") is False
    assert captured.get("fmax_threshold") == 0.02
    assert captured.get("imag_freq_threshold") == 25.0


def test_run_trials_dedupe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    captured: dict[str, Any] = {}

    def _fake_scgo(*_args: Any, **_kwargs: Any) -> list[tuple[float, Atoms]]:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
        atoms.calc = EMT()
        return [(float(atoms.get_potential_energy()), atoms)]

    monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

    def _spy_filter(
        candidates: list[tuple[float, Atoms]],
        energy_tolerance: Any = None,
        *,
        n_top: int,
        comparator_tol: Any = None,
        comparator_pair_cor_max: Any = None,
        **kwargs: Any,
    ) -> list[tuple[float, Atoms]]:
        _ = kwargs
        captured["energy_tolerance"] = energy_tolerance
        captured["comparator_tol"] = comparator_tol
        captured["comparator_pair_cor_max"] = comparator_pair_cor_max
        captured["n_top"] = n_top
        return candidates

    monkeypatch.setattr(main_mod, "filter_unique_minima", _spy_filter)

    run_trials(
        composition=["Pt", "Pt"],
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "system_type": "gas_cluster",
            "energy_tolerance": 0.05,
            "comparator_tol": 0.02,
            "comparator_pair_cor_max": 0.4,
            "comparator_n_top": 1,
        },
        output_dir=str(tmp_path / "searches"),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        clean=True,
        search_mobile_count=2,
    )

    assert captured["energy_tolerance"] == pytest.approx(0.05)
    assert captured["comparator_tol"] == pytest.approx(0.02)
    assert captured["comparator_pair_cor_max"] == pytest.approx(0.4)
    assert captured["n_top"] == 1


@pytest.mark.parametrize(
    ("search_mobile_count", "expected_n_top"),
    [(5, 5), (None, 3)],
)
def test_run_trials_dedupe_n_top_override_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rng: Generator,
    search_mobile_count: int | None,
    expected_n_top: int,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_scgo(*_args: Any, **_kwargs: Any) -> list[tuple[float, Atoms]]:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
        atoms.calc = EMT()
        return [(float(atoms.get_potential_energy()), atoms)]

    monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

    def _spy_filter(
        candidates: list[tuple[float, Atoms]],
        _energy_tolerance: Any = None,
        *,
        n_top: int,
        **kwargs: Any,
    ) -> list[tuple[float, Atoms]]:
        _ = kwargs
        captured["n_top"] = n_top
        return candidates

    monkeypatch.setattr(main_mod, "filter_unique_minima", _spy_filter)

    extra_kw: dict[str, Any] = {}
    if search_mobile_count is not None:
        extra_kw["search_mobile_count"] = search_mobile_count

    run_trials(
        composition=["Pt", "Pt", "Pt"],
        global_optimizer="bh",
        global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
        output_dir=str(tmp_path / "searches"),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        clean=True,
        **extra_kw,
    )

    assert captured["n_top"] == expected_n_top


class TestValidateCandidatesParallel:
    """Tests for parallel candidate validation and sequential fallback."""

    def _payloads(
        self, n: int = 4
    ) -> list[tuple[float, Atoms, float, bool, float | str]]:
        return [(float(i), Atoms("Pt2"), 0.1, False, 0.0) for i in range(n)]

    def test_single_worker_skips_parallel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With <=1 worker the helper defers to the sequential caller path."""
        called = {"submit": False}

        class _Tracked:
            def __init__(self, *a: Any, **k: Any) -> None:
                _ = (a, k)
                called["submit"] = True

            def __enter__(self) -> "_Tracked":
                return self

            def __exit__(self, *a: Any) -> None:
                _ = a

        monkeypatch.setattr(main_mod, "ProcessPoolExecutor", _Tracked)
        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 1)
        assert ok is False
        assert minima == []
        assert called["submit"] is False

    def test_fallback_on_pickling_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-picklable calculator must fall back, not crash."""
        import pickle

        class _Boom:
            def __init__(self, *a: Any, **k: Any) -> None:
                _ = (a, k)
                raise pickle.PicklingError("calculator is not picklable")

            def __enter__(self) -> "_Boom":
                return self

            def __exit__(self, *a: Any) -> None:
                _ = a

        monkeypatch.setattr(main_mod, "ProcessPoolExecutor", _Boom)
        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 2)
        assert ok is False
        assert minima == []

    def test_fallback_on_broken_process_pool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A broken worker pool at startup must fall back, not crash."""

        class _Boom:
            def __init__(self, *a: Any, **k: Any) -> None:
                _ = (a, k)
                from concurrent.futures.process import BrokenProcessPool

                raise BrokenProcessPool("worker died")

            def __enter__(self) -> "_Boom":
                return self

            def __exit__(self, *a: Any) -> None:
                _ = a

        monkeypatch.setattr(main_mod, "ProcessPoolExecutor", _Boom)
        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 2)
        assert ok is False
        assert minima == []

    def test_parallel_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A working executor returns validated minima with parallel_ok=True."""

        class _FakeFuture:
            def __init__(self, value: Any) -> None:
                self._value = value

            def result(self) -> Any:
                return self._value

        class _SyncExecutor:
            def __init__(self, *a: Any, **k: Any) -> None:
                _ = (a, k)

            def __enter__(self) -> "_SyncExecutor":
                return self

            def __exit__(self, *a: Any) -> None:
                _ = a

            def submit(self, fn: Any, payload: Any) -> _FakeFuture:
                return _FakeFuture(fn(payload))

        monkeypatch.setattr(main_mod, "ProcessPoolExecutor", _SyncExecutor)
        monkeypatch.setattr(
            main_mod, "_validate_minimum_worker", lambda p: (p[0], p[1])
        )

        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 2)
        assert ok is True
        assert len(minima) == 4
        assert {e for e, _ in minima} == {0.0, 1.0, 2.0, 3.0}

    def test_parallel_validation_falls_back_on_scgo_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SCGORuntimeError or 100% worker failures must trigger sequential fallback."""
        a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        payloads: list[tuple[float, Atoms, float, bool, float | str]] = [
            (-1.0, a.copy(), 0.05, True, "auto") for _ in range(3)
        ]

        class _BoomFuture:
            def __init__(self, exc: Exception) -> None:
                self._exc = exc

            def result(self) -> Any:
                raise self._exc

        class _FakePool:
            def __init__(self, exc: Exception) -> None:
                self._exc = exc

            def __enter__(self) -> "_FakePool":
                return self

            def __exit__(self, *_a: Any) -> Literal[False]:
                return False

            def submit(self, *_a: Any, **_kw: Any) -> _BoomFuture:
                return _BoomFuture(self._exc)

        monkeypatch.setattr(
            main_mod,
            "ProcessPoolExecutor",
            lambda **_kw: _FakePool(SCGORuntimeError("worker calc uninitialized")),
        )
        ok, res = main_mod._validate_candidates_parallel(EMT(), payloads, n_workers=2)
        assert ok is False
        assert res == []

        monkeypatch.setattr(
            main_mod,
            "ProcessPoolExecutor",
            lambda **_kw: _FakePool(RuntimeError("CUDA in fork")),
        )
        ok2, res2 = main_mod._validate_candidates_parallel(EMT(), payloads, n_workers=2)
        assert ok2 is False
        assert res2 == []


def test_is_true_minimum_propagates_scgo_runtime_error() -> None:
    """SCGORuntimeError during Hessian check must propagate instead of returning False."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    class _AnalyticalBoomCalc(EMT):
        def get_forces(self, atoms: Atoms | None = None, **kwargs: Any) -> np.ndarray:
            n = len(atoms) if atoms is not None else 2
            return np.zeros((n, 3), dtype=float)

        def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
            raise SCGORuntimeError("worker calc uninitialized")

    with pytest.raises(SCGORuntimeError, match="worker calc uninitialized"):
        is_true_minimum(
            atoms,
            _AnalyticalBoomCalc(),
            fmax_threshold=0.05,
            check_hessian=True,
        )

    class _FdBoomCalc(EMT):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def get_forces(self, atoms: Atoms | None = None, **kwargs: Any) -> np.ndarray:
            self._calls += 1
            if self._calls == 1:
                n = len(atoms) if atoms is not None else 2
                return np.zeros((n, 3), dtype=float)
            raise SCGORuntimeError("fd worker failure")

    with pytest.raises(SCGORuntimeError, match="fd worker failure"):
        is_true_minimum(
            atoms,
            _FdBoomCalc(),
            fmax_threshold=0.05,
            check_hessian=True,
        )


def _prepared_slab_search_config() -> tuple[Any, int, int]:
    """Return a prepared slab-search config plus (n_fixed, n_full)."""
    from scgo.surface.partition import prepare_slab_search_surface_config

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
    cfg = main_mod.SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        comparator_use_mic=True,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    return cfg, int(part.n_fixed), len(cfg.slab)


def _slab_adsorbate_candidate(
    cfg: Any, n_fixed: int, n_full: int, *, migrate_sheet: bool
) -> Atoms:
    """Build a slab + OH candidate; optionally sink part of the mobile sheet."""
    atoms = cfg.slab.copy()
    pos = atoms.get_positions()
    if migrate_sheet:
        pos[n_fixed : n_fixed + 2, 2] -= 7.5
        atoms.set_positions(pos)
    anchor = pos[n_full - 1]
    atoms += Atoms(
        "OH",
        positions=[
            [anchor[0], anchor[1], anchor[2] + 1.6],
            [anchor[0], anchor[1], anchor[2] + 2.56],
        ],
    )
    return atoms


def test_final_structural_gate_honors_n_slab_deposit() -> None:
    """Backstop gate drops a migrated mobile top slab layer even when n_slab_deposit=None.

    For ``surface_adsorbate`` with mobile top slab layers
    (``fix_all_slab_atoms=False``), the gate infers the fixed prefix when
    ``n_slab_deposit=None`` so sheet atoms sinking below the fixed-stack top are
    still dropped. When ``fix_all_slab_atoms=True`` and ``n_slab_deposit=None``,
    all slab atoms belong to the unchecked frozen prefix and the candidate is kept.
    """
    from dataclasses import replace

    cfg, n_fixed, n_full = _prepared_slab_search_config()

    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    gate_kwargs = {
        "system_type": "surface_adsorbate",
        "adsorbate_definition": ads_def,
    }
    good = (-0.1, _slab_adsorbate_candidate(cfg, n_fixed, n_full, migrate_sheet=False))
    bad = (0.1, _slab_adsorbate_candidate(cfg, n_fixed, n_full, migrate_sheet=True))

    kept_with_deposit = main_mod._gate_structurally_valid_candidates(
        [good, bad],
        "surface_adsorbate",
        cfg,
        n_full,
        gate_kwargs,
        None,
        n_slab_deposit=n_fixed,
    )
    assert sorted(e for e, _ in kept_with_deposit) == [-0.1]

    # With mobile top slab layers (fix_all_slab_atoms=False), omitting
    # n_slab_deposit still validates the mobile slab prefix.
    kept_mobile_without_deposit = main_mod._gate_structurally_valid_candidates(
        [good, bad],
        "surface_adsorbate",
        cfg,
        n_full,
        gate_kwargs,
        None,
        n_slab_deposit=None,
    )
    assert sorted(e for e, _ in kept_mobile_without_deposit) == [-0.1]

    # With a fully fixed slab (fix_all_slab_atoms=True), the gate runs only
    # the full-slab adsorbate check.
    cfg_fixed = replace(cfg, fix_all_slab_atoms=True, n_relax_top_slab_layers=None)
    kept_fixed_without_deposit = main_mod._gate_structurally_valid_candidates(
        [good, bad],
        "surface_adsorbate",
        cfg_fixed,
        n_full,
        gate_kwargs,
        None,
        n_slab_deposit=None,
    )
    assert sorted(e for e, _ in kept_fixed_without_deposit) == [-0.1, 0.1]


def test_bh_surface_gates_accept_conforming_trials(
    tmp_path: Path, rng: Generator
) -> None:
    """BH smoke on a slab-search surface: conforming trials pass the gates."""
    from ase.calculators.emt import EMT

    from scgo.algorithms.basinhopping_go import bh_go

    cfg, n_fixed, _n_full = _prepared_slab_search_config()
    atoms = cfg.slab.copy()
    atoms.calc = EMT()

    minima = bh_go(
        atoms,
        output_dir=str(tmp_path / "bh_surface"),
        niter=1,
        temperature=0.0,
        dr=0.15,
        niter_local_relaxation=3,
        system_type="surface",
        surface_config=cfg,
        n_slab=n_fixed,
        verbosity=0,
        rng=rng,
    )
    assert len(minima) >= 1
    ref_fixed_pos = cfg.slab.get_positions()[:n_fixed]
    for energy, st in minima:
        assert np.isfinite(energy) and abs(energy) < 1e5
        assert len(st) == len(cfg.slab)
        assert np.allclose(st.get_positions()[:n_fixed], ref_fixed_pos, atol=1e-6)


@pytest.mark.parametrize(
    "bad_run_id",
    ["", "   ", ".", "..", "../escape", "a/b", r"a\b", "bad\x00id"],
)
def test_run_trials_rejects_traversal_run_id_without_creating_dirs(
    tmp_path: Path, rng: Generator, bad_run_id: str
) -> None:
    """run_trials rejects unsafe run_id values before creating any directory."""
    output_dir = tmp_path / "Pt2_searches"
    with pytest.raises(SCGOValidationError, match="Invalid run_id"):
        run_trials(
            composition=["Pt", "Pt"],
            global_optimizer="simple",
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=str(output_dir),
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            rng=rng,
            verbosity=0,
            run_id=bad_run_id,
            clean=True,
        )
    assert not output_dir.exists()


def test_run_trials_sanitizes_db_sourced_atoms_run_id(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DB-sourced provenance run_id with path traversal cannot escape final_unique_minima."""
    from scgo.metadata.atoms import set_tags

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    set_tags(atoms, raw_score=-1.0, run_id="../../escape")

    monkeypatch.setattr(main_mod, "scgo", lambda **kw: [(-1.0, atoms.copy())])

    output_dir = tmp_path / "Pt2_searches"
    run_trials(
        composition=["Pt", "Pt"],
        global_optimizer="simple",
        global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
        output_dir=str(output_dir),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        tag_final_minima=False,
        rng=rng,
        verbosity=0,
        run_id="run_safe",
        clean=True,
    )

    final_dir = output_dir / "final_unique_minima"
    xyz_files = list(final_dir.glob("*.xyz"))
    assert len(xyz_files) == 1
    assert xyz_files[0].resolve().is_relative_to(final_dir.resolve())
    assert ".." not in xyz_files[0].name
    assert not (tmp_path / "escape").exists()


def test_run_trials_invalid_global_optimizer_leaves_no_orphan_dir(
    tmp_path: Path, rng: Generator
) -> None:
    """Unknown global_optimizer fails before creating run_output_dir or metadata.json."""
    output_dir = tmp_path / "Pt2_searches"
    with pytest.raises(SCGOValidationError, match="Unknown global_optimizer"):
        run_trials(
            composition=["Pt", "Pt"],
            global_optimizer="not_an_optimizer",  # type: ignore[arg-type]
            global_optimizer_kwargs={"niter": 1, "system_type": "gas_cluster"},
            output_dir=str(output_dir),
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            rng=rng,
            verbosity=0,
            run_id="run_orphan_check",
            clean=True,
        )
    assert not output_dir.exists()


def test_run_trials_zero_minima_prunes_stale_xyz_and_uses_metadata_formula(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0-minima runs remove stale final_unique_minima/*.xyz and record non-empty formula."""
    import json

    from scgo.surface import make_defected_graphite_surface_config

    surface_config = make_defected_graphite_surface_config(
        slab_layers=2, slab_repeat_xy=1, n_vacancies=1, seed=0
    )
    output_dir = tmp_path / "defected_graphite_searches"
    final_dir = output_dir / "final_unique_minima"
    final_dir.mkdir(parents=True)
    stale = final_dir / "defected_graphite_minimum_01_run_old.xyz"
    stale.write_text("stale\n")

    monkeypatch.setattr(main_mod, "scgo", lambda **kw: [])

    result = run_trials(
        composition=[],
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "niter_local_relaxation": 1,
            "population_size": 2,
            "system_type": "surface",
            "surface_config": surface_config,
        },
        output_dir=str(output_dir),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_empty_slab",
        clean=True,
    )

    assert result == []
    assert not stale.exists()
    summary = json.loads((output_dir / "results_summary.json").read_text())
    assert summary["composition"] == "defected_graphite"


def test_create_surface_initialized_atoms_large_hopg_slab_over_118_atoms(
    rng: Generator,
) -> None:
    """_create_surface_initialized_atoms must use atomic numbers (not atom indices) for blmin."""
    from scgo.surface import make_hopg_5x5_graphite_surface_config

    surface_config = make_hopg_5x5_graphite_surface_config()
    n_slab = len(surface_config.slab)
    assert n_slab == 150  # n_slab + n_top = 152 >= len(covalent_radii) == 119

    atoms = main_mod._create_surface_initialized_atoms(
        composition=["Pt", "Pt"],
        surface_config=surface_config,
        rng=rng,
        system_type="surface_cluster",
    )
    assert len(atoms) == n_slab + 2
    assert atoms.get_chemical_symbols()[:n_slab] == ["C"] * n_slab
    assert atoms.get_chemical_symbols()[n_slab:] == ["Pt", "Pt"]
    assert np.all(np.isfinite(atoms.get_positions()))


def _disconnected_gas_cluster() -> Atoms:
    """Two isolated Pt atoms far apart — not a single connected component."""
    return Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def _connected_cu3() -> Atoms:
    """Cu3 triangle — stable and connected under EMT relaxation."""
    return Atoms(
        "Cu3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def test_run_trials_final_gate_drops_fragmented_candidate(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    connected = _connected_cu3()
    disconnected = _disconnected_gas_cluster()

    monkeypatch.setitem(
        main_mod._ALGORITHM_REGISTRY,
        "bh",
        lambda *_args, **_kwargs: [(0.0, connected.copy())],
    )

    injected = [(0.0, connected), (5.0, disconnected)]

    def _fake_filter(
        unfiltered: Any, *_args: Any, **kwargs: Any
    ) -> list[tuple[float, Atoms]]:
        _ = (unfiltered, kwargs)
        return list(injected)

    monkeypatch.setattr("scgo.minima_search.core.filter_unique_minima", _fake_filter)

    results = run_trials(
        composition=["Cu", "Cu", "Cu"],
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 1,
            "niter_local_relaxation": 3,
            "system_type": "gas_cluster",
        },
        output_dir=str(tmp_path / "trials_gate"),
        rng=rng,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        verbosity=0,
    )

    assert len(results) == 1
    surviving = results[0][1]
    assert len(surviving) == 3


def test_final_gate_honors_top_level_connectivity_factor() -> None:
    """``connectivity_factor`` applies at the dump-time structural gate."""
    from scgo.initialization.atomic_radii import get_covalent_radius
    from scgo.minima_search.core import _gate_structurally_valid_candidates

    r = get_covalent_radius("Pt")
    d = (r + r) * 1.7
    loose = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [d, 0.0, 0.0]],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    candidates = [(0.0, loose)]

    dropped = _gate_structurally_valid_candidates(
        candidates,
        "gas_cluster",
        None,
        None,
        {},
        None,
        verbosity=0,
    )
    assert dropped == []

    kept = _gate_structurally_valid_candidates(
        candidates,
        "gas_cluster",
        None,
        None,
        {"connectivity_factor": 2.0},
        None,
        verbosity=0,
    )
    assert len(kept) == 1

    kept_dict = _gate_structurally_valid_candidates(
        candidates,
        "gas_cluster",
        None,
        None,
        {"connectivity_factor": {"Pt": 2.0}},
        None,
        verbosity=0,
    )
    assert len(kept_dict) == 1
