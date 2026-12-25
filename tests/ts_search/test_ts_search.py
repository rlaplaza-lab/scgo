"""Tests for transition state search (NEB, TorchSim, MACE)."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, FixBondLengths

from scgo.cluster_adsorbate.constraints import attach_core_fixatoms
from scgo.constants import NEB_RIGID_FRAGMENT_TOLERANCE_A
from scgo.exceptions import SCGOValidationError
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.pair_selection_defaults import resolve_pair_selection_gates
from scgo.param_presets import get_ts_defaults
from scgo.system_types import SYSTEM_TYPE_POLICIES, SystemType
from scgo.ts_search import transition_state_run as ts_run_mod
from scgo.ts_search.neb_alignment import (
    _overlay_product_core,
    calculate_structure_similarity,
)
from scgo.ts_search.neb_checkpoint import (
    load_completed_neb_result,
    save_neb_result,
)
from scgo.ts_search.neb_finalize import neb_max_atom_force
from scgo.ts_search.neb_interpolation import (
    _select_fragment_anchor,
    interpolate_path,
)
from scgo.ts_search.transition_state import find_transition_state
from scgo.ts_search.transition_state_io import (
    _pair_overlay_metrics,
    resolve_ts_pair_select_cap,
    select_structure_pairs,
    ts_pair_select_cap,
)
from tests.ts_search.neb_fixtures import _gas_neb_cfg


def test_neb_max_atom_force_uses_per_atom_norm() -> None:
    """Component-wise abs max can falsely converge; ASE uses max atom ||f||."""
    # |f|_inf = 0.04 < 0.05, but ||f|| ≈ 0.069 > 0.05
    forces = np.array([[0.04, 0.04, 0.04], [0.01, 0.0, 0.0]])
    fmax = neb_max_atom_force(forces)
    assert fmax == pytest.approx(np.sqrt(3 * 0.04**2))
    assert fmax >= 0.05
    assert float(np.max(np.abs(forces))) < 0.05


def test_image_potential_energy_falls_back_to_metadata() -> None:
    """Finalize helper falls back to metadata only when detached, failing closed on stale calculators."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.exceptions import SCGORuntimeError
    from scgo.metadata.atoms import set_tags
    from scgo.ts_search.neb_interpolation import _image_potential_energy

    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    set_tags(atoms, potential_energy=-1.5, raw_score=1.5)
    assert _image_potential_energy(atoms) == pytest.approx(-1.5)

    atoms.calc = SinglePointCalculator(atoms, energy=-1.5, forces=np.zeros((1, 3)))
    assert _image_potential_energy(atoms) == pytest.approx(-1.5)
    atoms.positions += (
        0.2  # invalidate SinglePoint -> must NOT silently return stale metadata
    )
    with pytest.raises(SCGORuntimeError, match="stale"):
        _image_potential_energy(atoms)


def test_torchsim_neb_forces_match_ase_neb_with_same_pes(
    cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """Native TorchSim neb_forces match ASE improvedtangent CI-NEB on the same PES."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.mep import NEB
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.ts_search.neb_finalize import neb_max_atom_force

    images_ase = interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="idpp")
    images_ts = [img.copy() for img in images_ase]

    rng = np.random.default_rng(0)
    pes_energies = [0.0, 0.35, 0.85, 0.40, 0.10]
    pes_forces = [rng.normal(scale=0.05, size=(len(img), 3)) for img in images_ase]
    for img, e, forces in zip(images_ase, pes_energies, pes_forces, strict=True):
        img.calc = SinglePointCalculator(img, energy=e, forces=forces)

    class _ExactPesModel(ModelInterface):
        def __init__(self) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_forces = True
            self._compute_stress = False

        def forward(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            _ = state
            e_t = torch.tensor(pes_energies, dtype=torch.float64)
            f_t = torch.tensor(np.vstack(pes_forces), dtype=torch.float64)
            return {"energy": e_t, "forces": f_t}

    ase_neb = NEB(images_ase, k=0.1, climb=True, method="improvedtangent")
    ase_fmax = neb_max_atom_force(ase_neb.get_forces())

    relaxer = TorchSimBatchRelaxer(
        model=_ExactPesModel(), device="cpu", dtype=torch.float64
    )
    [out] = relaxer.relax_neb_bands(
        [images_ts], fmax=0.05, max_steps=0, spring_constant=0.1, climb=True
    )
    assert out.force_calls == 1
    assert out.steps_taken == 0
    assert out.final_fmax == pytest.approx(ase_fmax, abs=1e-12)


def test_interpolate_path_basic(h2_reactant: Atoms, h2_product: Atoms) -> None:
    """Test basic geodesic interpolation between two structures."""
    n_images = 5
    # Explicitly disable endpoint alignment for this test so endpoints remain
    # bitwise-identical to the provided Atoms objects (previous default).
    images = interpolate_path(
        h2_reactant,
        h2_product,
        n_images=n_images,
        method="linear",
        align_endpoints=False,
    )

    # Should return n_images + 2 (including endpoints)
    assert len(images) == n_images + 2
    assert images[0] == h2_reactant
    assert images[-1] == h2_product

    # Check that intermediate images are interpolated
    # Distance should increase monotonically
    for i in range(len(images) - 1):
        d1 = images[i].get_distance(0, 1)
        d2 = images[i + 1].get_distance(0, 1)
        assert d2 >= d1


def test_interpolate_path_idpp(li2_isomer1: Atoms, li2_isomer2: Atoms) -> None:
    """Test IDPP interpolation (default)."""
    n_images = 3
    images = interpolate_path(
        li2_isomer1, li2_isomer2, n_images=n_images, method="idpp"
    )

    assert len(images) == n_images + 2
    # IDPP should avoid atom overlaps better than linear
    # Check all images have reasonable distances
    for img in images:
        d = img.get_distance(0, 1)
        assert d > 1.0  # Atoms shouldn't overlap


def test_interpolate_path_align_reduces_max_displacement(
    pt4_tetrahedron: Atoms,
) -> None:
    """Endpoint alignment should reduce per-atom displacements for permuted endpoints."""
    a = pt4_tetrahedron.copy()
    b = a.copy()
    perm = [2, 3, 0, 1]
    b.set_positions(a.get_positions()[perm])
    b.rotate(0.7, "z", rotate_cell=False)

    imgs_no_align = interpolate_path(
        a, b, n_images=3, method="idpp", align_endpoints=False
    )
    max_disp_no_align = float(
        np.max(
            np.linalg.norm(
                imgs_no_align[0].get_positions() - imgs_no_align[-1].get_positions(),
                axis=1,
            )
        )
    )

    imgs_align = interpolate_path(a, b, n_images=3, method="idpp", align_endpoints=True)
    max_disp_align = float(
        np.max(
            np.linalg.norm(
                imgs_align[0].get_positions() - imgs_align[-1].get_positions(), axis=1
            )
        )
    )

    assert max_disp_align < max_disp_no_align


def test_interpolate_path_perturb_keeps_endpoints_changes_interior(
    h2_reactant: Atoms, h2_product: Atoms
) -> None:
    """Perturbation should not change endpoints but should perturb interior images."""
    rng = np.random.default_rng(12345)
    imgs_clean = interpolate_path(h2_reactant, h2_product, n_images=3, method="idpp")
    imgs_pert = interpolate_path(
        h2_reactant, h2_product, n_images=3, method="idpp", perturb_sigma=0.05, rng=rng
    )

    # endpoints unchanged
    assert np.allclose(imgs_clean[0].get_positions(), imgs_pert[0].get_positions())
    assert np.allclose(imgs_clean[-1].get_positions(), imgs_pert[-1].get_positions())

    # interior image changed
    assert not np.allclose(imgs_clean[1].get_positions(), imgs_pert[1].get_positions())


def test_interpolate_path_perturb_deterministic_with_rng(
    h2_reactant: Atoms, h2_product: Atoms
) -> None:
    """Seeded RNG should produce deterministic perturbations."""
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)

    imgs1 = interpolate_path(
        h2_reactant, h2_product, n_images=3, method="idpp", perturb_sigma=0.05, rng=rng1
    )
    imgs2 = interpolate_path(
        h2_reactant, h2_product, n_images=3, method="idpp", perturb_sigma=0.05, rng=rng2
    )

    assert np.allclose(imgs1[1].get_positions(), imgs2[1].get_positions())


@pytest.mark.slow
def test_find_transition_state_records_align_and_perturb(
    tmp_path: Path, h2_reactant: Atoms, h2_product: Atoms
) -> None:
    """`find_transition_state` should record `align_endpoints` and `perturb_sigma` in the result metadata."""
    result = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="meta_test",
        n_images=3,
        fmax=0.1,
        neb_steps=20,
        verbosity=0,
        align_endpoints=True,
        perturb_sigma=0.03,
        rng=np.random.default_rng(1),
    )

    assert result.get("align_endpoints") is True
    assert result.get("perturb_sigma") == pytest.approx(0.03)
    ts = result.get("transition_state")
    assert ts is not None
    assert ts.calc is None

    # The same metadata must be recorded when the flat kwargs arrive bundled in
    # a single NebRunConfig (the serial runner's call path).
    cfg = _gas_neb_cfg(
        neb_n_images=3,
        neb_fmax=0.1,
        neb_steps=20,
        neb_align_endpoints=True,
        neb_perturb_sigma=0.03,
    )
    result_cfg = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="meta_cfg_test",
        rng=np.random.default_rng(1),
        neb_cfg=cfg,
    )
    assert result_cfg.get("align_endpoints") is True
    assert result_cfg.get("perturb_sigma") == pytest.approx(0.03)
    ts_cfg = result_cfg.get("transition_state")
    assert ts_cfg is not None
    assert ts_cfg.calc is None


def test_find_ts_endpoint_marked_not_converged(
    tmp_path: Path, h2_reactant: Atoms
) -> None:
    """Identical endpoints raise a structured failure (no interior saddle)."""
    a = h2_reactant.copy()
    b = h2_reactant.copy()
    a.calc = EMT()
    b.calc = EMT()

    result = find_transition_state(
        a,
        b,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="endpoint_test",
        n_images=3,
        fmax=0.05,
        neb_steps=50,
        verbosity=0,
    )

    assert result["neb_converged"] is False
    assert result["status"] == "skipped"
    error = result.get("error")
    assert error is not None
    assert "endpoint" in error.lower() or "identical" in error.lower()


def test_interpolate_path_different_lengths_fails() -> None:
    """Test that interpolation fails with different atom counts."""
    atoms1 = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms2 = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    atoms1.center(vacuum=5.0)
    atoms2.center(vacuum=5.0)

    with pytest.raises((ValueError, SCGOValidationError), match="different lengths"):
        interpolate_path(atoms1, atoms2, n_images=3)


def test_calculate_similarity_basic() -> None:
    """Test similarity comparison wrapper (comparator logic tested elsewhere)."""
    # Identical structures
    atoms1 = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms1.center(vacuum=5.0)
    atoms2 = atoms1.copy()
    cum_diff, max_diff, are_similar = calculate_structure_similarity(atoms1, atoms2)
    assert cum_diff == pytest.approx(0.0, abs=1e-10)
    assert are_similar is True

    # Permuted (swapped atoms) - should still be identical
    atoms3 = Atoms("Cu2", positions=[[2.5, 0, 0], [0, 0, 0]])
    atoms3.center(vacuum=5.0)
    cum_diff, max_diff, are_similar = calculate_structure_similarity(atoms1, atoms3)
    assert cum_diff < 0.001
    assert are_similar is True

    # Different structures
    atoms4 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]])
    atoms4.center(vacuum=5.0)
    cum_diff, max_diff, are_similar = calculate_structure_similarity(atoms1, atoms4)
    assert cum_diff > 0.01
    # are_similar may be implementation-dependent; ensure the difference is large enough to indicate dissimilarity


def test_calculate_similarity_ignores_fixed_slab_atoms() -> None:
    """Fixed slab atoms should not affect similarity metrics."""
    slab_mobile = [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.6, 1.0, 0.0], [0.6, 0.4, 1.8]]
    atoms1 = Atoms("Pt4", positions=slab_mobile)
    atoms2 = atoms1.copy()
    atoms1.set_constraint(FixAtoms(indices=[0, 1, 2]))
    atoms2.set_constraint(FixAtoms(indices=[0, 1, 2]))
    # Move only frozen slab atoms in atoms2
    pos2 = atoms2.get_positions()
    pos2[:3, 0] += 0.4
    atoms2.set_positions(pos2)

    cum_diff, _max_diff, are_similar = calculate_structure_similarity(atoms1, atoms2)
    assert cum_diff == pytest.approx(0.0, abs=1e-10)
    assert are_similar is True


def test_calculate_similarity_uses_mic_for_periodic_surfaces() -> None:
    """MIC-aware similarity should treat periodic translations as equivalent.

    ``PureInteratomicDistanceComparator`` honors ``mic`` literally even when the
    cell has PBC, so ``use_mic=False`` must not fold images across the boundary.
    """
    cell = [8.0, 8.0, 12.0]
    a1 = Atoms(
        "Pt2",
        positions=[[0.10, 0.0, 0.0], [7.90, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    a2 = Atoms(
        "Pt2",
        positions=[[0.10, 0.0, 0.0], [-0.10, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    _, _, no_mic_flag_similar = calculate_structure_similarity(a1, a2, use_mic=False)
    _, _, mic_similar = calculate_structure_similarity(a1, a2, use_mic=True)
    assert bool(no_mic_flag_similar) is False
    assert bool(mic_similar) is True


def test_calculate_similarity_uses_adsorbate_slice_when_n_slab_from_surface_config() -> (
    None
):
    """Explicit n_slab (from SurfaceSystemConfig) scopes comparison without metadata."""
    atoms1 = Atoms(
        "Pt4OH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.6, 0.4, 2.0],
            [0.6, 0.4, 2.9],
        ],
    )
    atoms2 = atoms1.copy()
    pos2 = atoms2.get_positions()
    pos2[:4, 0] += 0.7  # slab-only displacement
    atoms2.set_positions(pos2)

    cum_diff, _, are_similar = calculate_structure_similarity(atoms1, atoms2, n_slab=4)
    assert cum_diff == pytest.approx(0.0, abs=1e-10)
    assert are_similar is True


def test_calculate_similarity_uses_adsorbate_slice_when_surface_metadata_present() -> (
    None
):
    """When slab constraints are absent, n_slab metadata should scope comparison."""
    atoms1 = Atoms(
        "Pt4OH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.6, 0.4, 2.0],
            [0.6, 0.4, 2.9],
        ],
    )
    atoms2 = atoms1.copy()
    atoms1.info.setdefault("key_value_pairs", {})["n_slab_atoms"] = 4
    atoms2.info.setdefault("key_value_pairs", {})["n_slab_atoms"] = 4
    pos2 = atoms2.get_positions()
    pos2[:4, 0] += 0.7  # slab-only displacement
    atoms2.set_positions(pos2)

    cum_diff, _, are_similar = calculate_structure_similarity(atoms1, atoms2)
    assert cum_diff == pytest.approx(0.0, abs=1e-10)
    assert are_similar is True


def test_select_structure_pairs_ignores_slab_when_n_slab_from_surface_config() -> None:
    """Pair selection uses n_slab from surface_config, not FixAtoms on loaded minima."""
    base = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [0.6, 1.0, 0.0],
            [0.6, 0.4, 1.8],
            [1.8, 0.4, 1.8],
        ],
    )
    slab_shifted = base.copy()
    shifted_pos = slab_shifted.get_positions()
    shifted_pos[:3, 1] += 0.35
    slab_shifted.set_positions(shifted_pos)
    mobile_changed = base.copy()
    mobile_pos = mobile_changed.get_positions()
    mobile_pos[4, 0] += 0.8
    mobile_changed.set_positions(mobile_pos)

    minima = [(-1.0, base), (-0.95, slab_shifted), (-0.90, mobile_changed)]
    pairs = select_structure_pairs(
        minima,
        max_pairs=None,
        similarity_tolerance=0.01,
        similarity_pair_cor_max=0.2,
        use_mic=False,
        n_slab=3,
    )

    assert (0, 1) not in pairs
    assert (0, 2) in pairs


def test_select_structure_pairs_ignores_fixed_slab_atom_differences() -> None:
    """Pair filtering should reject endpoint pairs that differ only in frozen slab atoms."""
    base = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [0.6, 1.0, 0.0],
            [0.6, 0.4, 1.8],
            [1.8, 0.4, 1.8],
        ],
    )
    base.set_constraint(FixAtoms(indices=[0, 1, 2]))
    slab_shifted = base.copy()
    slab_shifted.set_constraint(FixAtoms(indices=[0, 1, 2]))
    shifted_pos = slab_shifted.get_positions()
    shifted_pos[:3, 1] += 0.35
    slab_shifted.set_positions(shifted_pos)
    mobile_changed = base.copy()
    mobile_pos = mobile_changed.get_positions()
    mobile_pos[4, 0] += 0.8
    mobile_changed.set_positions(mobile_pos)

    minima = [(-1.0, base), (-0.95, slab_shifted), (-0.90, mobile_changed)]
    pairs = select_structure_pairs(
        minima,
        max_pairs=None,
        similarity_tolerance=0.01,
        similarity_pair_cor_max=0.2,
        use_mic=False,
    )

    assert (0, 1) not in pairs
    assert (0, 2) in pairs


@pytest.mark.slow
def test_find_ts_simple(
    tmp_path: Path, _cu111_adatom_hop_pair: tuple[Atoms, Atoms, int]
) -> None:
    """Test basic TS finding with EMT calculator on a genuine 1st-order saddle."""
    reactant, product, n_slab = _cu111_adatom_hop_pair
    result = find_transition_state(
        reactant,
        product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="test_cu111",
        n_images=3,
        n_slab=n_slab,
        spring_constant=0.05,
        climb=True,
        fmax=0.1,
        neb_steps=200,
        verbosity=0,
    )

    assert result["status"] == "success"
    assert result["neb_converged"] is True
    assert result["transition_state"] is not None
    assert result["ts_energy"] is not None
    assert result["barrier_height"] is not None and result["barrier_height"] > 0.0
    assert result["n_imaginary_modes"] == 1
    assert result["saddle_verified"] is True
    assert result["pair_id"] == "test_cu111"
    assert result["n_images"] == 3


@pytest.fixture(scope="module")
def _cu111_adatom_hop_pair_cached() -> tuple[Atoms, Atoms, int]:
    """Compute relaxed Cu/Cu(111) fcc -> hcp hollow endpoints once per module."""
    from ase.build import add_adsorbate, fcc111
    from ase.optimize import LBFGS

    endpoints: list[Atoms] = []
    for site in ("fcc", "hcp"):
        slab = fcc111("Cu", size=(2, 2, 3), vacuum=5.0)
        add_adsorbate(slab, "Cu", 2.0, site)
        slab.set_constraint(FixAtoms(indices=list(range(12))))
        slab.calc = EMT()
        LBFGS(slab, logfile=None).run(fmax=0.01, steps=50)  # type: ignore[arg-type]
        endpoints.append(slab)
    return endpoints[0], endpoints[1], 12


@pytest.fixture
def _cu111_adatom_hop_pair(
    _cu111_adatom_hop_pair_cached: tuple[Atoms, Atoms, int],
) -> tuple[Atoms, Atoms, int]:
    """Return fresh copies of the cached Cu/Cu(111) hop endpoints with EMT attached."""
    r, p, n_slab = _cu111_adatom_hop_pair_cached
    r_copy = r.copy()
    p_copy = p.copy()
    r_copy.calc = EMT()
    p_copy.calc = EMT()
    return r_copy, p_copy, n_slab


@pytest.mark.slow
def test_find_ts_with_climb(
    tmp_path: Path, _cu111_adatom_hop_pair: tuple[Atoms, Atoms, int]
) -> None:
    """Test TS finding with climbing image NEB on CPU EMT converges to a 1st-order saddle."""
    reactant, product, n_slab = _cu111_adatom_hop_pair
    result = find_transition_state(
        reactant,
        product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="cu111_climb",
        n_images=5,
        n_slab=n_slab,
        spring_constant=0.05,
        climb=True,
        fmax=0.1,
        neb_steps=200,
        verbosity=0,
    )

    assert result["use_torchsim"] is False
    assert result["n_images"] == 5
    assert result["climb"] is True
    assert result["status"] == "success"
    assert result["transition_state"] is not None
    assert result["neb_converged"] is True
    assert result["n_imaginary_modes"] == 1


def test_find_transition_state_endpoint_failure_h2(
    h2_reactant: Atoms, h2_product: Atoms, tmp_path: Path
) -> None:
    """Monotonic H2 stretch has its energy maximum at an endpoint and must fail cleanly."""
    result = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="h2_endpoint",
        n_images=3,
        spring_constant=0.1,
        fmax=0.05,
        neb_steps=50,
        verbosity=0,
        rng=np.random.default_rng(0),
    )

    assert result["status"] == "failed"
    assert result["neb_converged"] is False
    assert "endpoint" in str(result.get("error", "")).lower()


@pytest.mark.slow
def test_find_ts_linear_interpolation(
    tmp_path: Path, _cu111_adatom_hop_pair: tuple[Atoms, Atoms, int]
) -> None:
    """Test TS finding with linear interpolation instead of IDPP converges to an interior TS."""
    reactant, product, n_slab = _cu111_adatom_hop_pair
    result = find_transition_state(
        reactant,
        product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="linear_test",
        n_images=5,
        n_slab=n_slab,
        spring_constant=0.05,
        climb=True,
        interpolation_method="linear",
        fmax=0.1,
        neb_steps=200,
        verbosity=0,
    )

    assert result["status"] == "success"
    assert result["neb_converged"] is True
    assert result["transition_state"] is not None
    assert result["n_imaginary_modes"] == 1


@pytest.mark.slow
def test_find_ts_saves_trajectory(
    h2_reactant: Atoms, h2_product: Atoms, tmp_path: Path
) -> None:
    """Test that NEB trajectory is saved and readable even on endpoint-rejected runs."""
    from ase.io import read as ase_read

    traj_path = os.path.join(str(tmp_path), "custom_neb.traj")

    result = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="traj_test",
        n_images=3,
        trajectory=traj_path,
        fmax=0.05,
        neb_steps=50,
        verbosity=0,
    )

    assert result["status"] == "failed"
    assert "endpoint" in str(result.get("error", "")).lower()
    assert os.path.exists(traj_path)
    frames = ase_read(traj_path, index=":")
    assert isinstance(frames, list) and len(frames) >= 1


def test_find_transition_state_defaults_reflect_promoted_retry() -> None:
    """Function defaults align with tuned TS presets (spring k=0.1, climb False, etc.)."""
    import inspect

    sig = inspect.signature(find_transition_state)
    assert sig.parameters["spring_constant"].default == pytest.approx(0.1)
    assert sig.parameters["climb"].default is False
    assert sig.parameters["perturb_sigma"].default == pytest.approx(0.0)
    assert sig.parameters["require_first_order_saddle"].default is None


def test_find_ts_different_lengths_fails(tmp_path: Path) -> None:
    """Test TS finding fails with different atom counts."""
    atoms1 = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms2 = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    atoms1.center(vacuum=5.0)
    atoms2.center(vacuum=5.0)
    atoms1.calc = EMT()
    atoms2.calc = EMT()

    with pytest.raises(SCGOValidationError, match="different lengths"):
        find_transition_state(
            atoms1,
            atoms2,
            calculator=EMT(),
            output_dir=str(tmp_path),
            pair_id="fail_test",
        )


def test_find_ts_no_calculator_fails(
    h2_reactant: Atoms, h2_product: Atoms, tmp_path: Path
) -> None:
    """Test that TS finding fails without calculator when use_torchsim=False."""
    # Remove calculators
    h2_reactant.calc = None
    h2_product.calc = None

    with pytest.raises(
        SCGOValidationError, match="must have a calculator attached"
    ):  # Should fail validation without calculator
        find_transition_state(
            h2_reactant,
            h2_product,
            calculator=None,
            output_dir=str(tmp_path),
            pair_id="no_calc",
            use_torchsim=False,
        )


def test_save_neb_result_success(tmp_path: Path, default_rel_tol: float) -> None:
    """Test saving successful NEB result."""
    outdir = str(tmp_path)
    ts_atoms = Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])
    ts_atoms.center(vacuum=5.0)

    r_atoms = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
    r_atoms.center(vacuum=4.0)
    p_atoms = Atoms("H2", positions=[[0, 0, 0], [1.4, 0, 0]])
    p_atoms.center(vacuum=4.0)

    result = {
        "status": "success",
        "pair_id": "0_1",
        "neb_converged": True,
        "n_images": 5,
        "spring_constant": 0.1,
        "reactant_energy": -1.0,
        "product_energy": -0.8,
        "ts_energy": -0.5,
        "barrier_height": 0.5,
        "transition_state": ts_atoms,
        "ts_image_index": 3,
        "error": None,
        "reactant_structure": r_atoms,
        "product_structure": p_atoms,
        "use_torchsim": False,
        "fmax": 0.05,
        "neb_steps": 100,
        "interpolation_method": "idpp",
    }

    save_neb_result(result, outdir, "0_1")

    assert os.path.exists(os.path.join(outdir, "ts_0_1.xyz"))
    assert os.path.exists(os.path.join(outdir, "reactant_0_1.xyz"))
    assert os.path.exists(os.path.join(outdir, "product_0_1.xyz"))
    assert os.path.exists(os.path.join(outdir, "neb_0_1_metadata.json"))

    with open(os.path.join(outdir, "neb_0_1_metadata.json")) as f:
        metadata = json.load(f)

    assert metadata["status"] == "success"
    assert metadata["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert metadata["scgo_version"] != "unknown"
    assert "created_at" in metadata
    assert metadata["barrier_height"] == pytest.approx(0.5, rel=default_rel_tol)
    assert metadata["spring_constant"] == pytest.approx(0.1, rel=default_rel_tol)
    assert metadata["ts_image_index"] == 3
    assert "steps_taken" in metadata
    assert metadata.get("neb_backend") == "ase"
    loaded = load_completed_neb_result(outdir, "0_1")
    assert loaded is not None
    assert loaded["status"] == "success"
    assert loaded["resumed"] is True
    assert loaded["transition_state"] is not None
    assert not any(name.startswith(".tmp_neb_") for name in os.listdir(outdir))


def test_save_neb_result_failed(tmp_path: Path) -> None:
    """Test saving failed NEB result."""
    outdir = str(tmp_path)
    result = {
        "status": "failed",
        "pair_id": "1_2",
        "neb_converged": False,
        "n_images": 5,
        "spring_constant": 0.1,
        "reactant_energy": -1.0,
        "product_energy": -0.8,
        "ts_energy": None,
        "barrier_height": None,
        "transition_state": None,
        "error": "Test error",
    }

    save_neb_result(result, outdir, "1_2")

    meta_path = os.path.join(outdir, "neb_1_2_metadata.json")
    assert os.path.exists(meta_path)
    with open(meta_path) as f:
        failed_meta = json.load(f)
    assert failed_meta["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert "created_at" in failed_meta

    assert not os.path.exists(os.path.join(outdir, "ts_1_2.xyz"))
    assert load_completed_neb_result(outdir, "1_2") is None

    corrupt_path = os.path.join(outdir, "neb_3_4_metadata.json")
    with open(corrupt_path, "w") as f:
        f.write('{"status": "success", "pair_id": "3_4"')
    assert load_completed_neb_result(outdir, "3_4") is None


def test_load_completed_neb_result_requires_converged_and_ts_xyz(
    tmp_path: Path,
) -> None:
    """Resume rejects success-without-convergence or missing TS geometry."""
    outdir = str(tmp_path)
    ts_atoms = Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])
    ts_atoms.center(vacuum=5.0)
    base = {
        "status": "success",
        "pair_id": "0_1",
        "neb_converged": False,
        "n_images": 5,
        "spring_constant": 0.1,
        "reactant_energy": -1.0,
        "product_energy": -0.8,
        "ts_energy": -0.5,
        "barrier_height": 0.5,
        "transition_state": ts_atoms,
        "ts_image_index": 3,
        "error": None,
        "use_torchsim": False,
        "fmax": 0.05,
        "neb_steps": 100,
        "interpolation_method": "idpp",
    }
    save_neb_result(base, outdir, "0_1")
    assert load_completed_neb_result(outdir, "0_1") is None

    converged = dict(base)
    converged["neb_converged"] = True
    converged["pair_id"] = "2_3"
    save_neb_result(converged, outdir, "2_3")
    os.remove(os.path.join(outdir, "ts_2_3.xyz"))
    assert load_completed_neb_result(outdir, "2_3") is None

    converged["pair_id"] = "5_6"
    save_neb_result(converged, outdir, "5_6")
    meta_path = os.path.join(outdir, "neb_5_6_metadata.json")
    with open(meta_path) as f:
        meta = json.load(f)
    meta.pop("neb_converged", None)
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    assert load_completed_neb_result(outdir, "5_6") is None


def test_serial_resume_skips_completed_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed success metadata under run_dir skips find_transition_state."""
    atoms_a = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms_a.center(vacuum=5.0)
    atoms_b = atoms_a.copy()
    atoms_b.positions[1, 0] += 0.3
    minima = [(-1.0, atoms_a), (-0.9, atoms_b)]
    run_dir = tmp_path / "run_resume"
    pair_dir = run_dir / "pair_0_1"
    pair_dir.mkdir(parents=True)
    save_neb_result(
        {
            "status": "success",
            "pair_id": "0_1",
            "neb_converged": True,
            "n_images": 5,
            "spring_constant": 0.1,
            "reactant_energy": -1.0,
            "product_energy": -0.9,
            "ts_energy": -0.5,
            "barrier_height": 0.5,
            "n_imaginary_modes": 1,
            "transition_state": atoms_a.copy(),
            "ts_image_index": 2,
            "error": None,
            "use_torchsim": False,
            "fmax": 0.05,
            "neb_steps": 10,
            "interpolation_method": "idpp",
            "climb": False,
            "align_endpoints": True,
            "perturb_sigma": 0.0,
            "neb_interpolation_mic": False,
            "neb_tangent_method": "improvedtangent",
        },
        str(pair_dir),
        "0_1",
    )

    calls = {"n": 0}

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        calls["n"] += 1
        raise AssertionError("find_transition_state should not run on resume")

    monkeypatch.setattr(ts_run_mod, "find_transition_state", _boom)
    neb_cfg = _gas_neb_cfg(
        neb_n_images=5,
        neb_steps=10,
        neb_interpolation_method="idpp",
        neb_align_endpoints=True,
        neb_tangent_method="improvedtangent",
        neb_prescreen_clash_distance=1.0,
        layer_cluster_threshold_ang=0.8,
        neb_interpolation_bond_tolerance_a=0.0,
    )
    results = ts_run_mod._run_serial_neb_search(
        [(0, 1)],
        minima,
        neb_cfg=neb_cfg,
        run_dir=run_dir,
        calculator_class=EMT,
        calculator_kwargs={},
        rng=None,
        use_torchsim=False,
        verbosity=0,
    )
    assert len(results) == 1
    assert results[0]["status"] == "success"
    assert results[0].get("resumed") is True
    assert calls["n"] == 0

    # Strict first-order saddle gate rejects unverified n_imaginary_modes=None on resume.
    from scgo.ts_search.neb_checkpoint import resume_completed_pair

    meta_path = pair_dir / "neb_0_1_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["n_imaginary_modes"] = None
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert (
        resume_completed_pair(
            pair_dir,
            "0_1",
            minima,
            0,
            1,
            system_type="gas_cluster",
            require_first_order_saddle=True,
        )
        is None
    )


def test_ts_pair_select_cap_bounds_oversample() -> None:
    assert ts_pair_select_cap(3) == 30
    assert ts_pair_select_cap(10) == 50
    assert ts_pair_select_cap(60) == 60


@pytest.mark.parametrize("system_type", sorted(SYSTEM_TYPE_POLICIES))
def test_resolve_ts_pair_select_cap_for_all_system_types(
    system_type: SystemType,
) -> None:
    """Every system type with an endpoint-mismatch gate oversamples before screening."""
    mismatch = get_ts_defaults(system_type)["max_endpoint_mismatch"]
    max_pairs = 6
    cap = resolve_ts_pair_select_cap(
        max_pairs,
        max_endpoint_mismatch=mismatch,
    )
    expected = ts_pair_select_cap(max_pairs) if mismatch is not None else max_pairs
    assert cap == expected


def test_select_structure_pairs_basic() -> None:
    """Test basic pair selection."""
    # Create mock minima
    atoms1 = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms2 = Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]])  # Different geometry
    atoms3 = Atoms("H2", positions=[[0, 0, 0], [3, 0, 0]])

    minima = [
        (-1.0, atoms1),
        (-0.9, atoms2),
        (-0.7, atoms3),
    ]

    pairs = select_structure_pairs(
        minima, max_pairs=None, similarity_tolerance=0.1, use_mic=False
    )

    # Should get all unique pairs: (0,1), (0,2), (1,2)
    assert len(pairs) == 3
    assert (0, 1) in pairs
    assert (0, 2) in pairs
    assert (1, 2) in pairs


def test_select_structure_pairs_max_limit() -> None:
    """Test pair selection enforces exact max_pairs cap on distinct structures."""
    minima = [
        (float(-i) * 0.05, Atoms("H2", positions=[[0, 0, 0], [1.0 + 0.3 * i, 0, 0]]))
        for i in range(10)
    ]

    pairs = select_structure_pairs(
        minima, max_pairs=5, similarity_tolerance=0.01, use_mic=False
    )

    assert len(pairs) == 5


def test_select_structure_pairs_energy_gap() -> None:
    """Test pair selection with energy gap threshold."""
    atoms1 = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms2 = Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]])
    atoms3 = Atoms("H2", positions=[[0, 0, 0], [3, 0, 0]])

    minima = [
        (-1.0, atoms1),
        (-0.95, atoms2),  # Small gap
        (-0.2, atoms3),  # Large gap from first two
    ]

    # Only allow pairs within 0.1 eV
    pairs = select_structure_pairs(
        minima, energy_gap_threshold=0.1, similarity_tolerance=0.01, use_mic=False
    )

    # Should only get (0,1) since gap to 2 is too large
    assert (0, 1) in pairs
    assert (0, 2) not in pairs
    assert (1, 2) not in pairs


def test_select_structure_pairs_physics_ranking_when_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capped pair lists use physics-guided ranking (score + stable tie-break)."""
    atoms0 = Atoms("H2", positions=[[0.0, 0, 0], [1.0, 0, 0]])
    atoms1 = Atoms("H2", positions=[[1.0, 0, 0], [1.5, 0, 0]])
    atoms2 = Atoms("H2", positions=[[2.0, 0, 0], [2.5, 0, 0]])
    minima = [(-1.0, atoms0), (-0.95, atoms1), (-0.55, atoms2)]

    def _fake_similarity(
        a_i: Atoms,
        a_j: Atoms,
        **_kwargs: object,
    ) -> tuple[float, float, bool]:
        i0 = round(a_i.get_positions()[0, 0])
        j0 = round(a_j.get_positions()[0, 0])
        pair = (min(i0, j0), max(i0, j0))
        table = {
            (0, 1): (0.02, 0.10, False),
            (0, 2): (0.20, 0.20, False),
            (1, 2): (0.25, 0.15, False),
        }
        return table[pair]

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_io.calculate_structure_similarity",
        _fake_similarity,
    )

    ranked = select_structure_pairs(minima, max_pairs=2, use_mic=False)
    assert ranked == [(1, 2), (0, 2)]


def test_select_structure_pairs_adsorbate_prefers_site_hop_over_slide() -> None:
    """Identical cores: prefer a real OH site hop over a near-duplicate slide."""
    core = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
    atoms0 = Atoms(
        "Pt2OH",
        positions=[*core, [1.2, 0.0, 1.5], [1.2, 0.0, 2.5]],
    )
    atoms_slide = Atoms(
        "Pt2OH",
        positions=[*core, [1.25, 0.0, 1.5], [1.25, 0.0, 2.5]],
    )
    atoms_hop = Atoms(
        "Pt2OH",
        positions=[*core, [1.8, 0.0, 1.6], [1.9, 0.0, 2.5]],
    )
    minima = [(-1.0, atoms0), (-0.55, atoms_slide), (-0.50, atoms_hop)]

    ranked = select_structure_pairs(
        minima,
        max_pairs=1,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=2,
        max_endpoint_mismatch=1.25,
    )
    assert ranked == [(0, 2)]


def test_select_structure_pairs_max_endpoint_mismatch_hard_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairs with comparator max_diff above the gate are dropped."""
    atoms0 = Atoms("H2", positions=[[0.0, 0, 0], [1.0, 0, 0]])
    atoms1 = Atoms("H2", positions=[[0.2, 0, 0], [1.2, 0, 0]])
    atoms2 = Atoms("H2", positions=[[3.0, 0, 0], [4.0, 0, 0]])
    minima = [(-1.0, atoms0), (-0.95, atoms1), (-0.90, atoms2)]

    def _fake_similarity(
        a_i: Atoms,
        a_j: Atoms,
        **_kwargs: object,
    ) -> tuple[float, float, bool]:
        xi = float(a_i.get_positions()[0, 0])
        xj = float(a_j.get_positions()[0, 0])
        pair = (min(xi, xj), max(xi, xj))
        table = {
            (0.0, 0.2): (0.05, 0.4, False),
            (0.0, 3.0): (0.20, 2.5, False),
            (0.2, 3.0): (0.18, 2.2, False),
        }
        return table[pair]

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_io.calculate_structure_similarity",
        _fake_similarity,
    )
    pairs = select_structure_pairs(minima, max_endpoint_mismatch=1.25, use_mic=False)
    assert pairs == [(0, 1)]


def _cycle_axes_rotation() -> np.ndarray:
    """Proper rotation that cycles x→y→z (not a symmetry of the scalene Pt3)."""
    return np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )


def _asymmetric_pt3_core() -> Atoms:
    """Scalene Pt3 with an out-of-plane vertex (no rotational symmetry)."""
    core = Atoms(
        "Pt3",
        positions=[
            [0.0, 0.0, 0.0],
            [2.70, 0.0, 0.0],
            [0.85, 2.15, 0.45],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    core.positions -= core.positions.mean(axis=0)
    return core


def _pt5_tbp_core() -> Atoms:
    """Trigonal-bipyramid Pt5 with ~2.7 Å nearest-neighbor spacing."""
    r = 2.70
    z = r * np.sqrt(6.0) / 3.0
    core = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, z],
            [0.0, 0.0, -z],
            [r, 0.0, 0.0],
            [-r / 2.0, r * np.sqrt(3.0) / 2.0, 0.0],
            [-r / 2.0, -r * np.sqrt(3.0) / 2.0, 0.0],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    core.positions -= core.positions.mean(axis=0)
    return core


def _pt5_square_pyramid_core() -> Atoms:
    """Square-pyramid Pt5 isomer (distinct from the TBP core)."""
    r = 2.70
    core = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, 0.0],
            [r, 0.0, 0.0],
            [r, r, 0.0],
            [0.0, r, 0.0],
            [r / 2.0, r / 2.0, r * 0.85],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    core.positions -= core.positions.mean(axis=0)
    return core


def _attach_oh(core: Atoms, o_pos: np.ndarray, oh_bond: float = 0.96) -> Atoms:
    """Concatenate OH with H along +z from O onto a core copy."""
    h_pos = np.asarray(o_pos, dtype=float) + np.array([0.0, 0.0, oh_bond])
    oh = Atoms("OH", positions=[o_pos, h_pos], cell=core.cell, pbc=False)
    return core + oh


def test_core_rms_displacement_is_permutation_invariant() -> None:
    """Same-element core reorder must not inflate core RMS after matching."""
    atoms_i = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 0.0, 1.5], [1.2, 0.0, 2.5]],
    )
    atoms_j = Atoms(
        "Pt2OH",
        positions=[[2.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.3, 0.0, 1.5], [1.3, 0.0, 2.5]],
    )
    rms, _ = _pair_overlay_metrics(atoms_i, atoms_j, n_slab=0, n_core=2, use_mic=False)
    assert rms < 0.05


def test_core_rms_displacement_asymmetric_gas_core_is_rotation_invariant() -> None:
    """Low-symmetry cores overlay after fingerprint correspondence + Kabsch."""
    core = _asymmetric_pt3_core()
    atoms_i = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
    atoms_j = atoms_i.copy()
    atoms_j.positions = atoms_j.positions @ _cycle_axes_rotation().T
    rms, _ = _pair_overlay_metrics(atoms_i, atoms_j, n_slab=0, n_core=3, use_mic=False)
    assert rms < 0.05


def test_core_rms_and_hop_after_translated_gas_pt_oh() -> None:
    """One-atom gas core overlays by translation; hop is adsorbate travel about Pt."""
    atoms_i = Atoms(
        "PtOH",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 0.0, 2.76]],
    )
    atoms_j = atoms_i.copy()
    atoms_j.positions[1] = [1.8, 0.0, 0.0]
    atoms_j.positions[2] = [1.8, 0.0, 0.96]
    atoms_j.positions += np.array([3.0, 1.2, -0.5])
    rms, hop = _pair_overlay_metrics(
        atoms_i, atoms_j, n_slab=0, n_core=1, use_mic=False
    )
    assert rms < 0.05
    assert hop == pytest.approx(np.linalg.norm([1.8, 0.0, -1.8]), abs=0.05)


def _block_rms(a: Atoms, b: Atoms, *, n_slab: int, n_core: int) -> float:
    i0, i1 = n_slab, n_slab + n_core
    dlt = b.get_positions()[i0:i1] - a.get_positions()[i0:i1]
    return float(np.sqrt(np.mean(np.sum(dlt * dlt, axis=1))))


def _with_reflected_tbp_labels(atoms: Atoms) -> Atoms:
    """Swap TBP equatorials (indices 3, 4) and apply a proper rotation."""
    out = atoms.copy()
    pos = out.positions.copy()
    pos[3], pos[4] = pos[4].copy(), pos[3].copy()
    out.positions = pos @ _cycle_axes_rotation().T
    return out


def _slab_rotated_core_oh_pair() -> tuple[Atoms, Atoms]:
    slab = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    core = _asymmetric_pt3_core()
    core.positions += np.array([0.0, 0.0, 2.0])
    atoms_i = slab + _attach_oh(core, core.positions[0] + np.array([0.0, 0.0, 1.8]))
    rot_x90 = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    )
    atoms_j = atoms_i.copy()
    mobile = atoms_j.positions[2:]
    com = mobile[:3].mean(axis=0)
    atoms_j.positions[2:] = (mobile - com) @ rot_x90.T + com
    return atoms_i, atoms_j


def test_core_rms_displacement_slab_keeps_lab_frame_rotation() -> None:
    """Supported cores are not 3D-Kabsch'd; lab-frame rotation stays large."""
    atoms_i, atoms_j = _slab_rotated_core_oh_pair()
    rms, _ = _pair_overlay_metrics(atoms_i, atoms_j, n_slab=2, n_core=3, use_mic=False)
    assert rms > 1.0


def test_pair_overlay_two_cell_core_translation_follows_lattice_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shift 2 places a two-cell core on the reactant; shift 1 leaves one cell."""
    slab = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[20.0, 20.0, 15.0],
        pbc=[True, True, False],
    )
    core = np.array([[1.0, 2.0, 4.0], [13.0, 2.2, 4.0]])
    atoms_i = slab + Atoms("Pt2", positions=core)
    atoms_j = slab.copy() + Atoms(
        "Pt2", positions=(core + 2.0 * np.asarray(slab.cell[0]))[::-1]
    )
    n_slab = len(slab)
    ref = atoms_i.get_positions()[n_slab:]
    placed: dict[str, np.ndarray] = {}
    real = _overlay_product_core

    def _spy(
        atoms: Atoms, pos_j: np.ndarray, nums_j: np.ndarray, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        pos, nums = real(atoms, pos_j, nums_j, **kwargs)
        placed["core"] = np.asarray(pos[n_slab : n_slab + 2], dtype=float)
        return pos, nums

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_io._overlay_product_core", _spy
    )

    def _scores(shift: int) -> tuple[float, float]:
        periodic, _hop = _pair_overlay_metrics(
            atoms_i,
            atoms_j,
            n_slab=n_slab,
            n_core=2,
            use_mic=True,
            max_lattice_shift=shift,
        )
        delta = placed["core"] - ref
        cartesian = float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))
        return cartesian, periodic

    wide_cart, wide_periodic = _scores(2)
    narrow_cart, narrow_periodic = _scores(1)
    assert wide_cart < 0.05
    assert narrow_cart > 10.0
    # A leftover cell is the same registry under minimum image.
    assert wide_periodic < 0.05
    assert narrow_periodic < 0.05


def test_select_structure_pairs_keeps_rotated_asymmetric_core_oh_site_hop() -> None:
    """Rotated scalene cores with an OH site hop must remain pairable."""
    core = _asymmetric_pt3_core()
    site_a = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
    site_b = _attach_oh(core.copy(), core.positions[1] + np.array([1.8, 0.0, 0.0]))
    site_b = site_b.copy()
    site_b.positions = site_b.positions @ _cycle_axes_rotation().T
    pairs = select_structure_pairs(
        [(-10.0, site_a), (-9.7, site_b)],
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=3,
        max_endpoint_mismatch=1.25,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_keeps_permuted_core_adsorbate_hop() -> None:
    """Permuted identical cores should pass the core-RMS gate and remain selectable."""
    atoms0 = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 0.0, 1.5], [1.2, 0.0, 2.5]],
    )
    atoms1 = Atoms(
        "Pt2OH",
        positions=[[2.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.8, 0.0, 1.6], [1.9, 0.0, 2.5]],
    )
    minima = [(-1.0, atoms0), (-0.5, atoms1)]
    pairs = select_structure_pairs(
        minima,
        max_pairs=1,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=2,
        max_endpoint_mismatch=1.25,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_keeps_same_core_oh_site_hop() -> None:
    """Identical Pt5 core with OH on axial vs equatorial sites must remain pairable.

    Whole-structure fingerprinting treated these as identical (O/H add no pairs)
    and emptied the adsorbate NEB pool; core-only fingerprinting keeps them.
    """
    core = _pt5_tbp_core()
    axial = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
    equatorial = _attach_oh(core.copy(), core.positions[2] + np.array([1.8, 0.0, 0.0]))
    minima = [(-260.0, axial), (-259.7, equatorial)]
    pairs = select_structure_pairs(
        minima,
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        max_endpoint_mismatch=1.25,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_keeps_rotated_same_core_oh_site_hop() -> None:
    """Rotated identical Pt5 cores with an OH site hop must remain pairable.

    Without Kabsch on the core-RMS gate, a rigid rotation inflates Cartesian RMS
    past ``pair_core_rms_max`` and empties the gas-adsorbate NEB pool.
    """
    core = _pt5_tbp_core()
    axial = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
    equatorial = _attach_oh(core.copy(), core.positions[2] + np.array([1.8, 0.0, 0.0]))
    equatorial = equatorial.copy()
    equatorial.positions = equatorial.positions @ _cycle_axes_rotation().T
    minima = [(-260.0, axial), (-259.7, equatorial)]
    pairs = select_structure_pairs(
        minima,
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        max_endpoint_mismatch=1.25,
    )
    assert pairs == [(0, 1)]


def test_reflected_tbp_labels_pass_gas_pair_gate_and_match_neb_overlay() -> None:
    """Reflected TBP labels overlay below the gas RMS gate; pairing matches NEB.

    Fingerprint Hungarian can assign a reflected equatorial labeling; without
    spatial rematch, proper Kabsch leaves RMS ~2.8 Å and empties the pair pool.
    """
    core = _pt5_tbp_core()
    axial = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
    equatorial = _with_reflected_tbp_labels(
        _attach_oh(core.copy(), core.positions[2] + np.array([1.8, 0.0, 0.0]))
    )
    rms, _ = _pair_overlay_metrics(axial, equatorial, n_slab=0, n_core=5, use_mic=False)
    _, gas_core_rms_max, _, _ = resolve_pair_selection_gates(
        surface_aware=False,
        adsorbate_aware=True,
        core_symbols=["Pt"] * 5,
        adsorbate_symbols=["O", "H"],
        pair_core_rms_max="auto",
    )
    assert gas_core_rms_max is not None
    assert rms < 0.05
    assert rms < gas_core_rms_max
    pairs = select_structure_pairs(
        [(-260.0, axial), (-259.7, equatorial)],
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        max_endpoint_mismatch=1.25,
        pair_core_rms_max="auto",
    )
    assert pairs == [(0, 1)]

    images = interpolate_path(
        axial,
        equatorial,
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="gas_cluster_adsorbate",
        n_slab=0,
        n_core_mobile=5,
        n_adsorbate_mobile=2,
    )
    neb_rms = _block_rms(images[0], images[-1], n_slab=0, n_core=5)
    assert neb_rms < 0.05
    assert neb_rms == pytest.approx(rms, abs=1e-6)

    pos_overlay, _nums = _overlay_product_core(
        axial,
        equatorial.get_positions(),
        np.asarray(equatorial.numbers, dtype=int),
        n_slab=0,
        n_core=5,
        mic_cell=None,
        mic_pbc=None,
    )
    np.testing.assert_allclose(
        pos_overlay[:5], images[-1].get_positions()[:5], atol=1e-6
    )


def test_reflected_tbp_labels_overlay_for_bare_gas_cluster() -> None:
    """Bare gas_cluster NEB overlay rematches reflected TBP labels too."""
    react = _pt5_tbp_core()
    prod = _with_reflected_tbp_labels(react)
    images = interpolate_path(
        react,
        prod,
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="gas_cluster",
        n_slab=0,
        n_core_mobile=5,
    )
    assert _block_rms(images[0], images[-1], n_slab=0, n_core=5) < 0.05


def test_overlay_product_core_is_noop_without_core() -> None:
    """surface / surface_adsorbate (n_core=0) must not permute or Kabsch."""
    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]])
    shifted = atoms.get_positions() + np.array([1.5, -0.4, 0.2])
    pos, nums = _overlay_product_core(
        atoms,
        shifted,
        np.asarray(atoms.numbers, dtype=int),
        n_slab=0,
        n_core=0,
        mic_cell=None,
        mic_pbc=None,
    )
    np.testing.assert_allclose(pos, shifted)
    np.testing.assert_array_equal(nums, atoms.numbers)


@pytest.mark.parametrize(
    ("surface", "scale", "limit", "expect_pair"),
    [
        (False, 1.4, 1.5, True),
        (False, 1.8, 1.5, False),
        (True, 1.4, 2.0, True),
        (True, 1.8, 2.0, False),
    ],
)
def test_pair_core_rms_max_defaults_are_hard_gates(
    surface: bool, scale: float, limit: float, expect_pair: bool
) -> None:
    """Uniform core breathing is kept or dropped by the gas 1.5 / surface 2.0 gates."""
    core = _pt5_tbp_core()
    if surface:
        slab = Atoms(
            "C2",
            positions=[[0.0, 0.0, 0.0], [1.42, 0.0, 0.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=[True, True, False],
        )
        core = core.copy()
        core.positions += np.array([0.0, 0.0, 3.0])
        atoms_i = slab + _attach_oh(core, core.positions[0] + np.array([0.0, 0.0, 1.8]))
        n_slab, n_core = 2, 5
    else:
        atoms_i = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
        n_slab, n_core = 0, 5
    atoms_j = atoms_i.copy()
    i0, i1 = n_slab, n_slab + n_core
    com = atoms_j.positions[i0:i1].mean(axis=0)
    atoms_j.positions[i0:i1] = com + (atoms_j.positions[i0:i1] - com) * scale
    rms, _ = _pair_overlay_metrics(
        atoms_i, atoms_j, n_slab=n_slab, n_core=n_core, use_mic=False
    )
    if expect_pair:
        assert rms < limit
    else:
        assert rms > limit
    pairs = select_structure_pairs(
        [(-260.0, atoms_i), (-259.7, atoms_j)],
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=n_core,
        n_slab=n_slab if n_slab else None,
        max_endpoint_mismatch=10.0,
        pair_core_rms_max=limit,
        surface_aware=surface,
    )
    assert (pairs == [(0, 1)]) is expect_pair


def test_interpolate_path_surface_cluster_adsorbate_keeps_lab_frame_core() -> None:
    """NEB must not 3D-Kabsch a supported core the way gas overlay does."""
    atoms_i, atoms_j = _slab_rotated_core_oh_pair()
    images = interpolate_path(
        atoms_i,
        atoms_j,
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="surface_cluster_adsorbate",
        n_slab=2,
        n_core_mobile=3,
        n_adsorbate_mobile=2,
    )
    assert _block_rms(images[0], images[-1], n_slab=2, n_core=3) > 1.0


def test_select_structure_pairs_skips_distinct_core_isomers() -> None:
    """TBP vs square-pyramid cores still fail max_endpoint_mismatch and/or core RMS."""
    tbp = _attach_oh(
        _pt5_tbp_core(),
        _pt5_tbp_core().positions[0] + np.array([0.0, 0.0, 1.8]),
    )
    sq = _attach_oh(
        _pt5_square_pyramid_core(),
        _pt5_square_pyramid_core().positions[4] + np.array([0.0, 0.0, 1.8]),
    )
    minima = [(-260.0, tbp), (-259.8, sq)]
    pairs = select_structure_pairs(
        minima,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        max_endpoint_mismatch=1.25,
        pair_core_rms_max=1.5,
    )
    assert pairs == []


def test_select_structure_pairs_core_only_ignores_oo_fingerprint() -> None:
    """Two OH on the same core must not be rejected via O–O fingerprint max_diff."""
    core = _pt5_tbp_core()
    # Same Pt5; two OH fragments at different relative sites (layout: Pt5 + OHOH).
    oh_a = Atoms(
        "OHOH",
        positions=[
            core.positions[0] + [0.0, 0.0, 1.8],
            core.positions[0] + [0.0, 0.0, 2.76],
            core.positions[2] + [1.8, 0.0, 0.0],
            core.positions[2] + [2.76, 0.0, 0.0],
        ],
        cell=core.cell,
        pbc=False,
    )
    oh_b = Atoms(
        "OHOH",
        positions=[
            core.positions[1] + [0.0, 0.0, -1.8],
            core.positions[1] + [0.0, 0.0, -2.76],
            core.positions[3] + [-1.8, 0.0, 0.0],
            core.positions[3] + [-2.76, 0.0, 0.0],
        ],
        cell=core.cell,
        pbc=False,
    )
    atoms0 = core.copy() + oh_a
    atoms1 = core.copy() + oh_b
    # Whole-structure O–O max_diff would be large; core-only must still keep the pair.
    cum_full, max_full, _ = calculate_structure_similarity(
        atoms0, atoms1, use_mic=False
    )
    assert max_full > 1.25 or cum_full > 0.015
    pairs = select_structure_pairs(
        [(-260.0, atoms0), (-259.6, atoms1)],
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        max_endpoint_mismatch=1.25,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_adsorbate_empty_core_energy_only() -> None:
    """n_core_mobile=0: gate/rank on adsorbate Cartesian hop, not vacuous OH FP."""
    a = Atoms("OH", positions=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.96]])
    b = Atoms("OH", positions=[[1.0, 0.0, 1.0], [1.0, 0.0, 1.96]])
    pairs = select_structure_pairs(
        [(-1.0, a), (-0.5, b)],
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=0,
        max_endpoint_mismatch=1.25,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_surface_adsorbate_keeps_site_isomers() -> None:
    """surface_adsorbate: local OH site hop on a slab stays pairable."""
    slab = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]],
        cell=[10.0, 10.0, 20.0],
        pbc=[True, True, False],
    )
    oh_a = Atoms("OH", positions=[[1.25, 1.25, 2.0], [1.25, 1.25, 2.96]])
    oh_b = Atoms("OH", positions=[[2.45, 1.25, 2.0], [2.45, 1.25, 2.96]])
    atoms0 = slab + oh_a
    atoms1 = slab + oh_b
    pairs = select_structure_pairs(
        [(-10.0, atoms0), (-9.6, atoms1)],
        energy_gap_threshold=0.75,
        surface_aware=True,
        use_mic=True,
        n_slab=4,
        adsorbate_aware=True,
        n_core_mobile=0,
        max_endpoint_mismatch=1.5,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_surface_cluster_adsorbate_same_core_hop() -> None:
    """surface_cluster_adsorbate: same Pt core on slab, OH site hop is kept."""
    slab = Atoms(
        "C4",
        positions=[[0, 0, 0], [1.4, 0, 0], [0, 1.4, 0], [1.4, 1.4, 0]],
        cell=[12.0, 12.0, 20.0],
        pbc=[True, True, False],
    )
    core = Atoms(
        "Pt2",
        positions=[[3.0, 3.0, 2.0], [5.5, 3.0, 2.0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    oh_a = Atoms("OH", positions=[[4.25, 3.0, 3.5], [4.25, 3.0, 4.46]])
    oh_b = Atoms("OH", positions=[[5.5, 4.2, 3.5], [5.5, 4.2, 4.46]])
    atoms0 = slab + core + oh_a
    atoms1 = slab + core.copy() + oh_b
    pairs = select_structure_pairs(
        [(-50.0, atoms0), (-49.6, atoms1)],
        energy_gap_threshold=0.75,
        surface_aware=True,
        use_mic=True,
        n_slab=4,
        adsorbate_aware=True,
        n_core_mobile=2,
        max_endpoint_mismatch=1.5,
    )
    assert pairs == [(0, 1)]


def test_select_structure_pairs_surface_cluster_adsorbate_skips_core_isomer() -> None:
    """Different deposited cores on the same slab are gated out."""
    slab = Atoms(
        "C4",
        positions=[[0, 0, 0], [1.4, 0, 0], [0, 1.4, 0], [1.4, 1.4, 0]],
        cell=[12.0, 12.0, 20.0],
        pbc=[True, True, False],
    )
    core_a = Atoms("Pt2", positions=[[3.0, 3.0, 2.0], [5.5, 3.0, 2.0]])
    core_b = Atoms("Pt2", positions=[[3.0, 3.0, 2.0], [3.0, 5.8, 2.0]])
    oh = Atoms("OH", positions=[[4.25, 3.0, 3.5], [4.25, 3.0, 4.46]])
    atoms0 = slab + core_a + oh
    atoms1 = slab + core_b + oh.copy()
    pairs = select_structure_pairs(
        [(-50.0, atoms0), (-49.6, atoms1)],
        energy_gap_threshold=0.75,
        surface_aware=True,
        use_mic=True,
        n_slab=4,
        adsorbate_aware=True,
        n_core_mobile=2,
        max_endpoint_mismatch=1.5,
    )
    assert pairs == []


@pytest.mark.slow
@pytest.mark.requires_mace
def test_find_ts_mace_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test TS finding with MACE on CPU (no TorchSim) converges to a 1st-order saddle."""
    from ase.build import molecule
    from ase.optimize import LBFGS

    from scgo.calculators import mace_helpers
    from scgo.calculators.mace_helpers import MACE

    monkeypatch.setattr(
        mace_helpers, "ensure_mace_uma_not_both_installed", lambda: None
    )
    calc = MACE(model_name="small", device="cpu")
    nh3_up = molecule("NH3")
    nh3_up.center(vacuum=6.0)
    nh3_up.calc = calc
    LBFGS(nh3_up, logfile=None).run(fmax=0.02, steps=60)  # type: ignore[arg-type]

    nh3_dn = nh3_up.copy()
    z_h = float(nh3_dn.positions[1:, 2].mean())
    nh3_dn.positions[0, 2] = 2.0 * z_h - nh3_dn.positions[0, 2]
    nh3_dn.calc = calc
    LBFGS(nh3_dn, logfile=None).run(fmax=0.02, steps=60)  # type: ignore[arg-type]

    result = find_transition_state(
        nh3_up,
        nh3_dn,
        calculator=MACE(model_name="small", device="cpu"),
        output_dir=str(tmp_path),
        pair_id="mace_cpu_nh3_inv",
        n_images=5,
        spring_constant=0.1,
        climb=True,
        align_endpoints=False,
        fmax=0.1,
        neb_steps=40,
        use_torchsim=False,
        verbosity=0,
    )

    assert result["use_torchsim"] is False
    assert result["n_images"] == 5
    assert result["status"] == "success"
    assert result["transition_state"] is not None
    assert result["n_imaginary_modes"] == 1
    assert result["neb_converged"] is True


@pytest.mark.slow
@pytest.mark.requires_mace
@pytest.mark.requires_cuda
def test_find_ts_mace_gpu_torchsim(tmp_path: Path) -> None:
    """End-to-end chiral CuAgAuPt TS finding with MACE on GPU using TorchSim batching."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
        ]
    )
    react0 = Atoms("CuAgAuPt", positions=base)
    react0.center(vacuum=6.0)
    prod0 = react0.copy()
    pos_p = prod0.get_positions()
    pos_p[:, 2] = 2.0 * pos_p[:3, 2].mean() - pos_p[:, 2]
    prod0.set_positions(pos_p)

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        mace_model_name="mace_matpes_0",
        autobatcher=True,
        force_tol=0.05,
        max_steps=60,
    )
    (_, react), (_, prod) = relaxer.relax_batch([react0, prod0], steps=60)

    result = find_transition_state(
        react,
        prod,
        calculator=None,
        output_dir=str(tmp_path),
        pair_id="mace_gpu_cuagaupt",
        n_images=5,
        spring_constant=0.1,
        climb=True,
        fmax=0.2,
        neb_steps=100,
        use_torchsim=True,
        relaxer=relaxer,
        verbosity=0,
    )

    assert result["use_torchsim"] is True
    assert result["n_images"] == 5
    assert result["steps_taken"] is not None and result["steps_taken"] > 0
    assert result["status"] == "success"
    assert result["neb_converged"] is True
    assert result["transition_state"] is not None
    assert result["barrier_height"] is not None and np.isfinite(
        result["barrier_height"]
    )
    assert result.get("force_calls", 0) > 0


@pytest.mark.slow
@pytest.mark.requires_mace
class TestTorchSimNativeNEB:
    """TorchSim native batched NEB with MACE (small clusters for fast tests)."""

    def test_torchsim_relax_neb_bands_with_mace(
        self, cu3_triangle: Atoms, cu3_linear: Atoms
    ) -> None:
        """TorchSimBatchRelaxer.relax_neb_bands optimizes a Cu3 band with MACE."""
        torch = pytest.importorskip("torch")
        from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

        device = "cuda" if torch.cuda.is_available() else "cpu"

        relaxer = TorchSimBatchRelaxer(
            device=device,
            mace_model_name="mace_matpes_0",
            force_tol=0.05,
            max_steps=100,
        )

        images = interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="idpp")
        [out] = relaxer.relax_neb_bands(
            [images], fmax=0.5, max_steps=2, spring_constant=0.1, climb=False
        )

        assert len(out.images) == 5
        assert len(out.energies) == 5
        assert all(np.isfinite(e) for e in out.energies)
        assert out.steps_taken > 0
        assert out.force_calls >= 2
        assert not out.failed


def test_find_ts_allows_missing_endpoint_energies_when_use_torchsim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cu3_triangle: Atoms,
    cu3_linear: Atoms,
) -> None:
    """When `use_torchsim=True` missing endpoint energies on Atoms are allowed
    and the relaxer provides single-point endpoint energies instead.
    """
    from functools import partial

    from tests.ts_search.neb_fixtures import StubNebRelaxer

    react = cu3_triangle.copy()
    prod = cu3_linear.copy()
    react.calc = None
    prod.calc = None

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
        partial(
            StubNebRelaxer,
            sp_energy=-4.1234,
            endpoint_energy=-4.1234,
            interior_energy=-3.5,
            final_fmax=0.01,
            steps_taken=1,
            force_calls=2,
        ),
    )

    result = find_transition_state(
        react,
        prod,
        calculator=None,
        output_dir=str(tmp_path),
        pair_id="ts_torchsim_endpoint",
        n_images=3,
        fmax=1.0,
        neb_steps=1,
        use_torchsim=True,
        torchsim_params={},
        verbosity=0,
    )

    assert result.get("reactant_energy") == pytest.approx(-4.1234)
    assert result.get("product_energy") == pytest.approx(-4.1234)


@pytest.mark.slow
def test_find_ts_high_spring_constant(
    h2_reactant: Atoms,
    h2_product: Atoms,
    tmp_path: Path,
    default_rel_tol: float,
) -> None:
    """Test with very high spring constant."""
    result = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="high_spring",
        n_images=3,
        spring_constant=10.0,
        fmax=0.5,
        neb_steps=10,
        verbosity=0,
    )

    assert result["spring_constant"] == pytest.approx(10.0, rel=default_rel_tol)


def test_interpolate_path_many_images(h2_reactant: Atoms, h2_product: Atoms) -> None:
    """Test interpolation with many images."""
    n_images = 50
    images = interpolate_path(
        h2_reactant, h2_product, n_images=n_images, method="linear"
    )

    assert len(images) == n_images + 2


# ---------------------------------------------------------------------------
# Interior NEB images do not share the reactant's key_value_pairs dict
# ---------------------------------------------------------------------------


def test_interpolate_path_interior_images_have_isolated_key_value_pairs(
    cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """Each band image owns its ``info['key_value_pairs']`` dict.

    ``Atoms.copy()`` shallow-copies ``info``, so the nested ``key_value_pairs``
    dict was shared across interior images: ``set_tags`` on one image (e.g.
    ``potential_energy``/``raw_score``) overwrote every other image. The source
    minimum must also stay untouched.
    """
    from scgo.metadata.atoms import get_tag, set_tags

    reactant = cu3_triangle.copy()
    reactant.info["key_value_pairs"] = {"raw_score": 1.23}
    product = cu3_linear.copy()
    product.info["key_value_pairs"] = {"raw_score": 4.56}

    images = interpolate_path(
        reactant, product, n_images=3, method="idpp", align_endpoints=True
    )
    assert len(images) == 5

    for i, img in enumerate(images):
        set_tags(img, potential_energy=float(i))

    # Each image reports its own potential_energy (no cross-image clobbering).
    for i, img in enumerate(images):
        assert get_tag(img, "potential_energy") == pytest.approx(float(i))

    # Interior images must not alias each other's tag dict.
    interior = images[1:-1]
    for a, b in itertools.pairwise(interior):
        assert a.info["key_value_pairs"] is not b.info["key_value_pairs"]
    # ...nor the endpoint band image's dict.
    assert images[1].info["key_value_pairs"] is not images[0].info["key_value_pairs"]

    # The source minima are never mutated by band tag writes.
    assert "potential_energy" not in reactant.info["key_value_pairs"]
    assert "potential_energy" not in product.info["key_value_pairs"]
    assert reactant.info["key_value_pairs"]["raw_score"] == pytest.approx(1.23)
    assert product.info["key_value_pairs"]["raw_score"] == pytest.approx(4.56)


# ---------------------------------------------------------------------------
# Serial NEB fallback with a non-deepcopyable calculator
# ---------------------------------------------------------------------------


def test_serial_neb_shared_calculator_fallback_reaches_neb(
    cu3_triangle: Atoms, cu3_linear: Atoms, tmp_path: Path
) -> None:
    """A calculator that cannot be deep-copied falls back to a shared instance.

    ASE ``NEB.get_forces`` raises ``ValueError`` when images share one
    calculator unless ``allow_shared_calculator=True``. The serial fallback must
    set that flag so the run reaches (and steps) NEB construction instead of
    failing with the shared-calculator error.

    ``_finalize_neb_result`` deep-copies the TS image (including its calculator);
    it is patched here so the deliberately non-deep-copyable calculator does not
    trip that unrelated code path — the assertion is about NEB construction.
    """
    from unittest.mock import patch

    class _NoDeepcopyEMT(EMT):
        def __deepcopy__(self, _memo: Any) -> Any:
            raise TypeError("this calculator cannot be deep-copied")

    reactant = cu3_triangle.copy()
    product = cu3_linear.copy()
    reactant.calc = _NoDeepcopyEMT()
    product.calc = _NoDeepcopyEMT()

    with patch("scgo.ts_search.transition_state._finalize_neb_result") as finalize_mock:
        result = find_transition_state(
            reactant,
            product,
            calculator=_NoDeepcopyEMT(),
            output_dir=str(tmp_path),
            pair_id="shared_calc",
            n_images=3,
            fmax=0.5,
            neb_steps=1,
            use_torchsim=False,
            verbosity=0,
        )

    assert "status" in result
    err = str(result.get("error") or "").lower()
    # The specific shared-calculator ASE ValueError must not appear.
    assert "share the same calculator" not in err
    # NEB was constructed and stepped (finalize was reached).
    finalize_mock.assert_called_once()
    assert int(result.get("steps_taken") or 0) >= 1


def test_idpp_priority_screen_forwards_clash_distance(
    h2_reactant: Atoms, h2_product: Atoms, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The IDPP ranking must gate paths with the resolved ``neb_prescreen_clash_distance``
    (the value the real NEB prescreen uses), not fall back to the 0.7 default.
    """
    import logging

    from scgo.ts_search import transition_state_run as ts_run
    from tests.ts_search.neb_fixtures import _gas_neb_cfg

    captured: dict[str, object] = {}

    def _spy_validate(
        images: list[Atoms], *, clash_distance: float, **_unused: Any
    ) -> None:
        _ = images
        captured["clash_distance"] = clash_distance

    monkeypatch.setattr(
        ts_run, "prepare_neb_endpoints", lambda a, b, _cfg: (a.copy(), b.copy())
    )
    monkeypatch.setattr(ts_run, "validate_initial_neb_path", _spy_validate)
    monkeypatch.setattr(
        ts_run, "evaluate_bands_single_point", lambda *a, **k: [[0.0, 0.0, 0.0]]
    )
    monkeypatch.setattr(
        ts_run, "validate_initial_neb_energy_profile", lambda *a, **k: None
    )

    minima = [(0.0, h2_reactant.copy()), (0.1, h2_product.copy())]
    ts_run._prioritize_adsorbate_pairs_by_idpp(
        [(0, 1)],
        minima,
        max_pairs=1,
        relaxer=object(),
        neb_cfg=_gas_neb_cfg(
            neb_n_images=3,
            neb_interpolation_method="idpp",
            neb_align_endpoints=True,
            neb_surface_cell_remap=False,
            neb_surface_max_lattice_shift=0,
            max_endpoint_mismatch=float("inf"),
            neb_prescreen_clash_distance=1.0,
            min_saddle_prominence=0.40,
            neb_max_spurious_barrier=8.0,
            neb_interpolation_bond_tolerance_a=None,
        ),
        rng=np.random.default_rng(0),
        logger=logging.getLogger("test"),
    )

    assert captured["clash_distance"] == 1.0


def test_serial_ts_search_geometry_backfill_caps_pairs(
    tmp_path: Path,
    cu3_triangle: Atoms,
    cu3_linear: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-TorchSim TS runs with max_endpoint_mismatch backfill up to max_pairs valid IDPP bands."""
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        ts_run_mod,
        "load_minima_by_composition",
        lambda *_a, **_k: {
            "Cu3": [
                (0.0, cu3_triangle.copy()),
                (0.2, cu3_linear.copy()),
                (0.4, cu3_triangle.copy()),
            ]
        },
    )
    monkeypatch.setattr(
        ts_run_mod, "select_structure_pairs", lambda *_a, **_k: [(0, 1), (1, 2)]
    )

    def _fake_serial(
        pairs: list[tuple[int, int]],
        _minima: Any,
        *,
        prebuilt_bands: dict[tuple[int, int], list[Atoms]] | None = None,
        **_kw: Any,
    ) -> list[dict[str, Any]]:
        captured["pairs"] = list(pairs)
        captured["prebuilt"] = dict(prebuilt_bands or {})
        return []

    monkeypatch.setattr(ts_run_mod, "_run_serial_neb_search", _fake_serial)
    ts_run_mod.run_transition_state_search(
        composition=["Cu", "Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        use_torchsim=False,
        use_parallel_neb=False,
        max_endpoint_mismatch=5.0,
        max_pairs=1,
        dedupe_minima=False,
        verbosity=0,
    )
    assert captured["pairs"] == [(0, 1)]
    assert (0, 1) in captured["prebuilt"]  # type: ignore[operator]


def test_find_transition_state_skips_energy_profile_when_mismatch_unset(
    tmp_path: Path,
    h2_reactant: Atoms,
    h2_product: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serial ASE path skips the energy-profile screen only when all energy-profile gates are None."""
    import scgo.ts_search.neb_execution as ts_mod

    calls: list[object] = []

    def _spy(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(ts_mod, "validate_initial_neb_energy_profile", _spy)

    find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="energy_profile_skip",
        n_images=3,
        fmax=0.1,
        neb_steps=5,
        verbosity=0,
        use_torchsim=False,
        max_endpoint_mismatch=None,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
    )
    assert calls == []

    # With max_endpoint_mismatch=None (gas_cluster default) but prominence/barrier
    # configured, the energy-profile screen MUST run (H4 fix).
    find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="energy_profile_gas_default",
        n_images=3,
        fmax=0.1,
        neb_steps=5,
        verbosity=0,
        use_torchsim=False,
        max_endpoint_mismatch=None,
        min_saddle_prominence=0.05,
        neb_max_spurious_barrier=8.0,
    )
    assert len(calls) == 1
    calls.clear()

    find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="energy_profile_on",
        n_images=3,
        fmax=0.1,
        neb_steps=5,
        verbosity=0,
        use_torchsim=False,
        max_endpoint_mismatch=1.25,
    )
    assert len(calls) >= 1


def test_neb_run_config_carries_promoted_thresholds(pt_slab_small: Atoms) -> None:
    from scgo.param_presets import (
        HESSIAN_MAX_MOBILE,
        TS_DEFAULTS_BY_SYSTEM_TYPE,
        get_ts_search_params,
    )
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.system_types import uses_surface
    from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs

    surf_cfg = SurfaceSystemConfig(
        slab=pt_slab_small, fix_all_slab_atoms=False, n_fix_bottom_slab_layers=1
    )
    for system_type, expected in TS_DEFAULTS_BY_SYSTEM_TYPE.items():
        cfg_arg = surf_cfg if uses_surface(system_type) else None
        params = get_ts_search_params(
            calculator="EMT", system_type=system_type, surface_config=cfg_arg
        )
        params["use_torchsim"] = False
        params["use_parallel_neb"] = False
        kwargs = coerce_ts_params_to_runner_kwargs(
            params, system_type=system_type, surface_config=cfg_arg
        )
        assert (
            kwargs["layer_cluster_threshold_ang"]
            == expected["layer_cluster_threshold_ang"]
        )
        assert (
            kwargs["neb_interpolation_bond_tolerance_a"]
            == expected["neb_interpolation_bond_tolerance_a"]
        )
        assert kwargs["require_first_order_saddle"] is True
        assert kwargs["hessian_max_mobile"] == HESSIAN_MAX_MOBILE


def _bonded_dimer(positions: np.ndarray) -> Atoms:
    atoms = Atoms("CO", positions=positions.copy())
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    return atoms


def test_interpolate_path_bond_check_passes_when_preserved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    a1 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]]))
    a2 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]]))
    with caplog.at_level("WARNING", logger="scgo.ts_search.transition_state"):
        images = interpolate_path(
            a1,
            a2,
            n_images=3,
            method="linear",
            align_endpoints=False,
            neb_interpolation_bond_tolerance_a=0.5,
        )
    assert len(images) == 5
    assert not any("FixBondLengths" in r.message for r in caplog.records)


def test_interpolate_path_restores_rotated_fixbondlengths() -> None:
    """A 180 degree flip shortens the chord; frozen bonds are put back."""
    length = 1.1
    a1 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0]]))
    a2 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [-length, 0.0, 0.0]]))
    images = interpolate_path(
        a1,
        a2,
        n_images=3,
        method="linear",
        align_endpoints=False,
        neb_interpolation_bond_tolerance_a=0.5,
    )
    for img in images[1:-1]:
        assert img.get_distance(0, 1) == pytest.approx(length, abs=1e-6)


def test_interpolate_path_bond_check_warns_when_stretched(
    caplog: pytest.LogCaptureFixture,
) -> None:
    a1 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    a2 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]]))
    with caplog.at_level("WARNING", logger="scgo.ts_search.transition_state"):
        interpolate_path(
            a1,
            a2,
            n_images=3,
            method="linear",
            align_endpoints=False,
            neb_interpolation_bond_tolerance_a=0.1,
        )
    assert any("FixBondLengths" in r.message for r in caplog.records)


def _cluster_oh_pair(*, product_side: str = "side") -> tuple[Atoms, Atoms]:
    """Pt8 cube with OH on the top face (reactant) and a side/rotated product."""
    core = Atoms(
        "Pt8",
        positions=[
            [i, j, k] for i in (0.0, 2.5) for j in (0.0, 2.5) for k in (0.0, 2.5)
        ],
    )
    length = 0.97
    oh_r = Atoms(
        "OH",
        positions=[
            [1.25, 1.25, 2.5 + 1.8],
            [1.25, 1.25, 2.5 + 1.8 + length],
        ],
    )
    if product_side == "side":
        oh_p = Atoms(
            "OH",
            positions=[
                [2.5 + 1.8, 1.25, 1.25],
                [2.5 + 1.8 + length, 1.25, 1.25],
            ],
        )
    elif product_side == "rotated_90":
        oh_p = Atoms(
            "OH",
            positions=[
                [1.25, 1.25, 2.5 + 1.8],
                [1.25 + length, 1.25, 2.5 + 1.8],
            ],
        )
    else:
        raise ValueError(product_side)
    a1 = core.copy() + oh_r
    a2 = core.copy() + oh_p
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths([(8, 9)]))
    return a1, a2


def test_interpolate_path_rigid_pose_keeps_dimer_off_cluster_chord() -> None:
    """Anchor follows the binding site; bond length stays exact under IDPP."""
    a1, a2 = _cluster_oh_pair(product_side="side")
    images = interpolate_path(
        a1,
        a2,
        n_images=5,
        method="idpp",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    length = float(a1.get_distance(8, 9))
    cluster_com = a1.get_positions()[:8].mean(axis=0)
    o_r = a1.get_positions()[8]
    h_r = a1.get_positions()[9]
    o_p = a2.get_positions()[8]
    h_p = a2.get_positions()[9]
    com_chord_mid = 0.5 * (0.5 * (o_r + h_r) + 0.5 * (o_p + h_p))
    chord_d = float(np.linalg.norm(com_chord_mid - cluster_com))
    for img in images[1:-1]:
        assert img.get_distance(8, 9) == pytest.approx(length, abs=1e-6)
        anchor_d = float(np.linalg.norm(img.get_positions()[8] - cluster_com))
        # IDPP keeps the binding atom outside the cube; a COM chord cuts closer.
        assert anchor_d > chord_d


def test_interpolate_path_rigid_pose_90deg_dimer_halfway_direction() -> None:
    a1, a2 = _cluster_oh_pair(product_side="rotated_90")
    length = float(a1.get_distance(8, 9))
    images = interpolate_path(
        a1,
        a2,
        n_images=1,
        method="linear",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    mid = images[1]
    assert mid.get_distance(8, 9) == pytest.approx(length, abs=1e-6)
    bond = mid.get_positions()[9] - mid.get_positions()[8]
    bond = bond / np.linalg.norm(bond)
    # Halfway slerp of +z to +x is the normalized (1, 0, 1) direction.
    expected = np.array([1.0, 0.0, 1.0])
    expected = expected / np.linalg.norm(expected)
    assert float(np.dot(bond, expected)) == pytest.approx(1.0, abs=1e-6)


def test_interpolate_path_rigid_pose_bent_fragment_exact_pairs() -> None:
    """Water reorientation: all three pair distances stay at the reactant lengths."""
    core = Atoms(
        "Pt8",
        positions=[
            [i, j, k] for i in (0.0, 2.5) for j in (0.0, 2.5) for k in (0.0, 2.5)
        ],
    )
    water_r = Atoms(
        "OHH",
        positions=[
            [1.25, 1.25, 2.5 + 1.8],
            [1.25 + 0.76, 1.25, 2.5 + 1.8 + 0.59],
            [1.25 - 0.76, 1.25, 2.5 + 1.8 + 0.59],
        ],
    )
    # Rotate 90° about z through O, then place on the +x face (real Kabsch).
    water_p = water_r.copy()
    pos = water_p.get_positions()
    o = pos[0].copy()
    rel = pos - o
    rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pos = o + rel @ rot90.T
    shift = np.array([2.5 + 1.8, 1.25, 1.25]) - pos[0]
    pos = pos + shift
    water_p.set_positions(pos)
    a1 = core.copy() + water_r
    a2 = core.copy() + water_p
    pairs = [(8, 9), (8, 10), (9, 10)]
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths(pairs))
    images = interpolate_path(
        a1,
        a2,
        n_images=5,
        method="idpp",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=3,
        adsorbate_fragment_lengths=[3],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    refs = {pair: float(a1.get_distance(*pair)) for pair in pairs}
    cluster_com = a1.get_positions()[:8].mean(axis=0)
    com_r = a1.get_positions()[8:11].mean(axis=0)
    com_p = a2.get_positions()[8:11].mean(axis=0)
    chord_d = float(np.linalg.norm(0.5 * (com_r + com_p) - cluster_com))
    for img in images[1:-1]:
        for pair, ref in refs.items():
            assert img.get_distance(*pair) == pytest.approx(ref, abs=1e-6)
        assert float(np.linalg.norm(img.get_positions()[8] - cluster_com)) > chord_d


def test_interpolate_path_rigid_pose_bent_fragment_halfway_orientation() -> None:
    """A 90° water reorientation slerps +45°, not the transposed rotation."""
    core = Atoms(
        "Pt8",
        positions=[
            [i, j, k] for i in (0.0, 2.5) for j in (0.0, 2.5) for k in (0.0, 2.5)
        ],
    )
    water_r = Atoms(
        "OHH",
        positions=[
            [1.25, 1.25, 2.5 + 1.8],
            [1.25 + 0.76, 1.25, 2.5 + 1.8 + 0.59],
            [1.25 - 0.76, 1.25, 2.5 + 1.8 + 0.59],
        ],
    )
    water_p = water_r.copy()
    pos = water_p.get_positions()
    origin = pos[0].copy()
    rel = pos - origin
    rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pos = origin + rel @ rot90.T
    pos = pos + (np.array([2.5 + 1.8, 1.25, 1.25]) - pos[0])
    water_p.set_positions(pos)
    a1 = core.copy() + water_r
    a2 = core.copy() + water_p
    pairs = [(8, 9), (8, 10), (9, 10)]
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths(pairs))
    images = interpolate_path(
        a1,
        a2,
        n_images=1,
        method="linear",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=3,
        adsorbate_fragment_lengths=[3],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    mid = images[1]
    half = np.sqrt(0.5)
    # +45° about z on the reactant O–H vector (0.76, 0, 0.59). The inverse
    # rotation would put the hydrogen at (0.537, -0.537, 0.59).
    expected = np.array([0.76 * half, 0.76 * half, 0.59])
    hydrogen = mid.get_positions()[9] - mid.get_positions()[8]
    assert np.linalg.norm(hydrogen - expected) < 0.05


def test_interpolate_path_nonrigid_fragment_stays_cartesian_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    core = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a1 = core.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 2.97]])
    a2 = core.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 3.5]])
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths([(2, 3)]))
    with caplog.at_level("WARNING", logger="scgo.ts_search.transition_state"):
        images = interpolate_path(
            a1,
            a2,
            n_images=3,
            method="linear",
            align_endpoints=False,
            n_slab=0,
            n_core_mobile=2,
            n_adsorbate_mobile=2,
            adsorbate_fragment_lengths=[2],
            neb_interpolation_bond_tolerance_a=0.1,
        )
    assert any("FixBondLengths" in r.message for r in caplog.records)
    # Changing length stays on the Cartesian path (midpoint bond between endpoints).
    mid = images[len(images) // 2]
    d_mid = float(mid.get_distance(2, 3))
    assert d_mid == pytest.approx(0.5 * (0.97 + 1.5), abs=0.05)


def test_interpolate_path_fixatoms_still_free_during_pose_interpolation() -> None:
    """Slab FixAtoms must not freeze interpolation when the pose path is active."""
    slab = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
    )
    a1 = slab.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 2.97]])
    a2 = slab.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 2.97]])
    # Move a "fixed" slab atom between endpoints; interpolation must follow it.
    a2.positions[0, 0] += 0.4
    for atoms in (a1, a2):
        atoms.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    images = interpolate_path(
        a1,
        a2,
        n_images=1,
        method="linear",
        align_endpoints=False,
        n_slab=2,
        n_core_mobile=0,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    mid_x = float(images[1].get_positions()[0, 0])
    assert mid_x == pytest.approx(0.2, abs=1e-6)
    assert images[1].get_distance(2, 3) == pytest.approx(0.97, abs=1e-6)


def test_interpolate_path_sub_half_angstrom_bond_change_stays_cartesian() -> None:
    """Rigidity uses 0.05 Å; a 0.1 Å lengthening must not get a frozen pose."""
    core = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a1 = core.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 2.97]])
    a2 = core.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 3.07]])
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths([(2, 3)]))
    assert (
        abs(a1.get_distance(2, 3) - a2.get_distance(2, 3))
        > NEB_RIGID_FRAGMENT_TOLERANCE_A
    )
    images = interpolate_path(
        a1,
        a2,
        n_images=1,
        method="linear",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=2,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    mid = images[1]
    assert mid.get_distance(2, 3) == pytest.approx(
        0.5 * (a1.get_distance(2, 3) + a2.get_distance(2, 3)), abs=1e-6
    )


def test_select_fragment_anchor_uses_worse_endpoint_distance() -> None:
    """min(max) keeps O bound at both ends; sum-of-distances would pick the H flip."""
    reactant = Atoms(
        "PtOH",
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
    )
    product = Atoms(
        "PtOH",
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.5, 0.0, 0.0]],
    )
    assert _select_fragment_anchor(reactant, product, [1, 2], [0], mic=False) == 1


def test_fixbondlengths_restore_uses_anchor_pose_when_support_exists() -> None:
    """Changing H–H with fixed O–H must track the binding site, not a COM chord."""
    core = Atoms(
        "Pt8",
        positions=[
            [i, j, k] for i in (0.0, 2.5) for j in (0.0, 2.5) for k in (0.0, 2.5)
        ],
    )
    water_r = Atoms(
        "OHH",
        positions=[
            [1.25, 1.25, 2.5 + 1.8],
            [1.25 + 0.76, 1.25, 2.5 + 1.8 + 0.59],
            [1.25 - 0.76, 1.25, 2.5 + 1.8 + 0.59],
        ],
    )
    # Hop to +x and open H–H so all-pairs rigidity fails; then match O–H lengths.
    water_p = Atoms(
        "OHH",
        positions=[
            [2.5 + 1.8, 1.25, 1.25],
            [2.5 + 1.8 + 0.3, 1.25 + 1.1, 1.25],
            [2.5 + 1.8 + 0.3, 1.25 - 1.1, 1.25],
        ],
    )
    for hi in (1, 2):
        d_r = float(np.linalg.norm(water_r.positions[hi] - water_r.positions[0]))
        direction = water_p.positions[hi] - water_p.positions[0]
        direction /= np.linalg.norm(direction)
        water_p.positions[hi] = water_p.positions[0] + d_r * direction
    a1 = core.copy() + water_r
    a2 = core.copy() + water_p
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths([(8, 9), (8, 10)]))
    assert abs(a1.get_distance(9, 10) - a2.get_distance(9, 10)) > 0.05
    images = interpolate_path(
        a1,
        a2,
        n_images=5,
        method="idpp",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=3,
        adsorbate_fragment_lengths=[3],
        neb_interpolation_bond_tolerance_a=0.5,
    )
    cluster_com = a1.get_positions()[:8].mean(axis=0)
    com_r = a1.get_positions()[8:11].mean(axis=0)
    com_p = a2.get_positions()[8:11].mean(axis=0)
    chord_d = float(np.linalg.norm(0.5 * (com_r + com_p) - cluster_com))
    oh_refs = (float(a1.get_distance(8, 9)), float(a1.get_distance(8, 10)))
    for img in images[1:-1]:
        assert img.get_distance(8, 9) == pytest.approx(oh_refs[0], abs=1e-5)
        assert img.get_distance(8, 10) == pytest.approx(oh_refs[1], abs=1e-5)
        o_d = float(np.linalg.norm(img.get_positions()[8] - cluster_com))
        assert o_d > chord_d - 1e-6


def test_serial_torchsim_symmetry_copy_drift_veto_and_stale_tag_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serial TorchSim must evaluate a symmetry copy fresh and veto drifted energy."""
    from ase.build import fcc111

    from scgo.metadata.atoms import get_tag, set_tags
    from scgo.ts_search import transition_state as ts_mod

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=False)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.5, 0.5, z0]])
    shift_vec = np.asarray(slab.cell[0], dtype=float)
    b = slab.copy() + Atoms(
        "Pt",
        positions=[[1.4 + float(shift_vec[0]), 0.9 + float(shift_vec[1]), z0]],
    )
    set_tags(a, potential_energy=-10.0, raw_score=10.0)
    set_tags(b, potential_energy=-9.9, raw_score=9.9)

    orig_interp = ts_mod.interpolate_path

    def _spy_interp(*args: Any, **kwargs: Any) -> list[Atoms]:
        imgs = orig_interp(*args, **kwargs)
        imgs[-1].info["scgo_symmetry_copy"] = True
        return imgs

    sp_calls: list[int] = []

    class _DriftedRelaxer:
        def relax_batch(
            self, atoms_list: list[Atoms], steps: int = 0
        ) -> list[tuple[float, Atoms]]:
            _ = steps
            sp_calls.append(len(atoms_list))
            out = []
            for img in atoms_list:
                c = img.copy()
                c.arrays["forces"] = np.zeros((len(img), 3), dtype=float)
                # Return drifted energy (-9.0 vs GO product -9.9 -> 0.9 eV > 0.1 eV)
                out.append((-9.0, c))
            return out

    monkeypatch.setattr(ts_mod, "require_torchsim", lambda: None)
    monkeypatch.setattr(ts_mod, "interpolate_path", _spy_interp)

    # First verify interpolate_path itself clears stale tags when product transforms.
    transformed_imgs = orig_interp(
        a, b, n_images=1, method="linear", mic=True, align_endpoints=True, n_slab=n_slab
    )
    assert not np.allclose(transformed_imgs[-1].get_positions(), b.get_positions())
    assert get_tag(transformed_imgs[-1], "potential_energy") is None
    assert get_tag(transformed_imgs[-1], "raw_score") is None

    result = find_transition_state(
        a,
        b,
        calculator=None,
        output_dir=str(tmp_path),
        pair_id="0_1",
        n_images=1,
        fmax=1.0,
        neb_steps=2,
        use_torchsim=True,
        relaxer=_DriftedRelaxer(),
        n_slab=n_slab,
        neb_interpolation_mic=True,
        max_endpoint_mismatch=None,
        verbosity=0,
    )
    assert sp_calls, "Expected single-point evaluation of symmetry-copy endpoint"
    assert result["status"] == "skipped"
    assert "symmetry copy" in str(result.get("error", "")).lower()


def test_nan_barrier_and_nonfinite_fmax_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-finite band energies fail finalize; non-finite final_fmax skips finalize."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.ts_search.neb_finalize import _finalize_neb_result

    a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    imgs = [a.copy(), a.copy(), a.copy()]
    imgs[0].calc = SinglePointCalculator(imgs[0], energy=-1.0, forces=np.zeros((2, 3)))
    imgs[1].calc = SinglePointCalculator(
        imgs[1], energy=float("nan"), forces=np.zeros((2, 3))
    )
    imgs[2].calc = SinglePointCalculator(imgs[2], energy=-0.9, forces=np.zeros((2, 3)))
    res: dict[str, object] = {
        "pair_id": "0_1",
        "neb_converged": True,
        "reactant_energy": -1.0,
        "product_energy": -0.9,
    }
    _finalize_neb_result(res, imgs)
    assert res["status"] == "failed"
    assert res["neb_converged"] is False
    assert "non-finite" in str(res.get("error", "")).lower()

    # Non-finite final_fmax in find_transition_state must skip _finalize_neb_result.
    from scgo.calculators.torchsim_neb import NebBandRelaxOutput
    from scgo.ts_search import transition_state as ts_mod

    class _NanForceRelaxer:
        def relax_batch(
            self, atoms_list: list[Atoms], steps: int = 0
        ) -> list[tuple[float, Atoms]]:
            _ = steps
            out = []
            for img in atoms_list:
                c = img.copy()
                c.arrays["forces"] = np.zeros((len(img), 3), dtype=float)
                out.append((-1.0, c))
            return out

        def relax_neb_bands(self, bands: list[list[Atoms]], **_kw: Any) -> list[Any]:
            return [
                NebBandRelaxOutput(
                    images=[img.copy() for img in band],
                    energies=[-1.0] * len(band),
                    converged=False,
                    final_fmax=float("nan"),
                    steps_taken=1,
                    force_calls=2,
                    failed=True,
                    error="NEB forces are non-finite (fmax=nan)",
                )
                for band in bands
            ]

    r_atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]])
    p_atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.8]])
    finalize_called = {"n": 0}

    def _spy_finalize(*_a: Any, **_k: Any) -> None:
        finalize_called["n"] += 1

    monkeypatch.setattr(ts_mod, "require_torchsim", lambda: None)
    monkeypatch.setattr(ts_mod, "_finalize_neb_result", _spy_finalize)
    result = find_transition_state(
        r_atoms,
        p_atoms,
        calculator=None,
        output_dir=str(tmp_path),
        pair_id="0_1",
        n_images=1,
        neb_steps=1,
        use_torchsim=True,
        relaxer=_NanForceRelaxer(),
        align_endpoints=False,
        verbosity=0,
    )
    assert finalize_called["n"] == 0
    assert result["status"] == "failed"
    assert result["neb_converged"] is False


def test_save_and_load_neb_result_roundtrips_barriers_and_fidelity(
    tmp_path: Path,
) -> None:
    """save_neb_result and load_completed_neb_result preserve directional barriers & fidelity."""
    import json

    from scgo.ts_search.neb_checkpoint import (
        load_completed_neb_result,
        save_neb_result,
    )

    ts = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]])
    result = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "n_images": 3,
        "spring_constant": 0.2,
        "reactant_energy": -5.0,
        "product_energy": -4.7,
        "ts_energy": -4.2,
        "ts_image_index": 2,
        "barrier_height": 0.8,
        "barrier_forward": 0.8,
        "barrier_reverse": 0.5,
        "fidelity_single_step": True,
        "fidelity_energy_at_bond_change": True,
        "n_imaginary_modes": 1,
        "error": None,
        "transition_state": ts,
    }
    save_neb_result(result, str(tmp_path), "0_1", verbosity=0)
    loaded = load_completed_neb_result(tmp_path, "0_1")
    assert loaded is not None
    assert loaded["barrier_forward"] == pytest.approx(0.8)
    assert loaded["barrier_reverse"] == pytest.approx(0.5)
    assert loaded["fidelity_single_step"] is True
    assert loaded["fidelity_energy_at_bond_change"] is True
    assert loaded["n_imaginary_modes"] == 1

    # Legacy metadata lacking barrier_forward/barrier_reverse falls back to energies.
    meta_path = tmp_path / "neb_0_1_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("barrier_forward")
    meta.pop("barrier_reverse")
    meta_path.write_text(json.dumps(meta))
    legacy = load_completed_neb_result(tmp_path, "0_1")
    assert legacy is not None
    assert legacy["barrier_forward"] == pytest.approx(0.8)
    assert legacy["barrier_reverse"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bad_id",
    ["../escape", "a/b", "a\\b", "0_1\x00bad", "", "   ", "..", "a..b"],
)
def test_path_traversal_rejected_for_pair_id_path_key_and_run_id(
    tmp_path: Path, bad_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path traversal values must be rejected for pair_id, path_key, and run_id."""
    from scgo.ts_search.neb_checkpoint import (
        load_completed_neb_result,
        save_neb_result,
    )
    from scgo.ts_search.transition_state_io import write_final_unique_ts
    from scgo.ts_search.transition_state_run import run_transition_state_search

    a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]])
    b = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])

    out_root = tmp_path / "uncreated_out"

    with pytest.raises(SCGOValidationError, match=r"pair_id"):
        find_transition_state(a, b, EMT(), str(out_root), pair_id=bad_id)
    with pytest.raises(SCGOValidationError, match=r"pair_id"):
        save_neb_result({"pair_id": bad_id, "status": "failed"}, str(out_root), bad_id)
    with pytest.raises(SCGOValidationError, match=r"pair_id"):
        load_completed_neb_result(out_root, bad_id)
    with pytest.raises(SCGOValidationError, match=r"path_key"):
        write_final_unique_ts([], str(out_root), ["H", "H"], path_key=bad_id)

    if bad_id.strip():
        monkeypatch.setattr(
            "scgo.ts_search.transition_state_run.load_minima_by_composition",
            lambda *_a, **_k: {"H2": [(-1.0, a.copy()), (-0.9, b.copy())]},
        )
        monkeypatch.setattr(
            "scgo.ts_search.transition_state_run.select_structure_pairs",
            lambda *_a, **_k: [(0, 1)],
        )
        with pytest.raises(SCGOValidationError, match=r"run_id"):
            run_transition_state_search(
                ["H", "H"],
                system_type="gas_cluster",
                output_dir=str(out_root),
                params={"calculator": "EMT"},
                dedupe_minima=False,
                run_id=bad_id,
                verbosity=0,
            )

    assert not out_root.exists()
    assert list(tmp_path.iterdir()) == []


def test_select_structure_pairs_handles_unsorted_and_nonfinite_energies() -> None:
    """Unsorted minima must not early-break; non-finite energies must be skipped."""
    a0 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]])
    a1 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    a2 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [3.6, 0.0, 0.0]])
    a3 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [4.2, 0.0, 0.0]])
    # Index 1 has huge gap vs 0, but index 2 is close in energy to index 0!
    minima = [
        (0.0, a0),
        (10.0, a1),
        (0.2, a2),
        (float("nan"), a3),
    ]
    pairs = select_structure_pairs(
        minima,
        energy_gap_threshold=1.0,
        similarity_tolerance=1e-4,
        use_mic=False,
    )
    assert (0, 2) in pairs
    assert all(3 not in pair for pair in pairs)


def test_run_transition_state_campaign_isolates_per_composition_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure in one composition must not abort remaining compositions."""
    from scgo.ts_search.transition_state_run import run_transition_state_campaign

    calls: list[list[str]] = []

    def _fake_run(composition: list[str], **_kwargs: Any) -> list[dict[str, Any]]:
        calls.append(list(composition))
        if composition == ["Cu", "Cu"]:
            raise RuntimeError("boom on Cu2")
        return [{"pair_id": "0_1", "status": "success"}]

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.run_transition_state_search",
        _fake_run,
    )
    out = run_transition_state_campaign(
        [["Cu", "Cu"], ["Pt", "Pt"]],
        system_type="gas_cluster",
        output_dir=tmp_path,
        params={"calculator": "EMT"},
        verbosity=0,
    )
    assert calls == [["Cu", "Cu"], ["Pt", "Pt"]]
    assert out["Cu2"] == []
    assert len(out["Pt2"]) == 1


def test_serial_torchsim_reuses_shared_relaxer_without_double_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serial TorchSim with IDPP screen must reuse shared_relaxer (single load)."""
    from scgo.ts_search.transition_state_run import run_transition_state_search

    created: list[object] = []

    class _CountingRelaxer:
        def __init__(self, **_kwargs: Any) -> None:
            created.append(self)

        def relax_batch(
            self, atoms_list: list[Atoms], steps: int = 0
        ) -> list[tuple[float, Atoms]]:
            _ = steps
            return [(0.0, a.copy()) for a in atoms_list]

    a0 = Atoms(
        "Pt2OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 1.5, 0.0],
            [1.3, 2.48, 0.0],
        ],
    )
    a1 = Atoms(
        "Pt2OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [2.6, 1.5, 0.0],
            [2.6, 2.48, 0.0],
        ],
    )
    a2 = Atoms(
        "Pt2OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 2.48, 0.0],
        ],
    )

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", _CountingRelaxer
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.resolve_ts_torchsim_flags",
        lambda *_a, **_k: (True, False),
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.load_minima_by_composition",
        lambda *_a, **_k: {"HOPt2": [(0.0, a0), (0.1, a1), (0.2, a2)]},
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.select_structure_pairs",
        lambda *_a, **_k: [(0, 1), (0, 2)],
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run._prioritize_adsorbate_pairs_by_idpp",
        lambda pairs, *_a, **_k: [(pairs[0][0], pairs[0][1], [a0.copy(), a1.copy()])],
    )
    seen_relaxers: list[object] = []

    def _fake_find_ts(*_a: Any, **kwargs: Any) -> dict[str, Any]:
        seen_relaxers.append(kwargs.get("relaxer"))
        return {"pair_id": "0_1", "status": "failed", "neb_converged": False}

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state", _fake_find_ts
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_neb_result", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_transition_state_results",
        lambda *_a, **_k: None,
    )

    run_transition_state_search(
        ["Pt", "Pt", "O", "H"],
        system_type="gas_cluster_adsorbate",
        output_dir=str(tmp_path),
        params={"calculator": "EMT"},
        use_torchsim=True,
        use_parallel_neb=False,
        max_pairs=1,
        max_endpoint_mismatch=2.0,
        dedupe_minima=False,
        verbosity=0,
    )
    assert len(created) == 1
    assert seen_relaxers == [created[0]]


def test_interpolate_path_and_torchsim_neb_ignore_stale_arrays_forces_without_calc() -> (
    None
):
    """Endpoints carrying stale arrays['forces'] and calc=None must not poison cached-force checks."""
    from scgo.ts_search.neb_interpolation import (
        _image_has_cached_forces,
        evaluate_neb_image_energies,
    )

    a = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]], cell=[12, 12, 12])
    # Shifted + rotated so endpoint alignment transforms product coordinates.
    b = Atoms("Cu2", positions=[[3.0, 1.0, 0.0], [3.0, 3.8, 0.0]], cell=[12, 12, 12])
    a.arrays["forces"] = np.full((2, 3), 99.0, dtype=float)
    b.arrays["forces"] = np.full((2, 3), -99.0, dtype=float)
    a.calc = None
    b.calc = None

    assert _image_has_cached_forces(a) is False
    assert _image_has_cached_forces(b) is False

    images = interpolate_path(a, b, n_images=2, method="linear", align_endpoints=True)
    assert len(images) == 4
    # Interior images and transformed product must have stale arrays["forces"] popped.
    for interior in images[1:-1]:
        assert "forces" not in interior.arrays
    assert "forces" not in images[-1].arrays
    assert all(not _image_has_cached_forces(img) for img in images)

    class _FreshForceRelaxer:
        def __init__(self) -> None:
            self.calls = 0
            self.batch_sizes: list[int] = []

        def relax_batch(
            self, atoms_list: list[Atoms], steps: int = 0
        ) -> list[tuple[float, Atoms]]:
            _ = steps
            self.calls += 1
            self.batch_sizes.append(len(atoms_list))
            out = []
            for idx, img in enumerate(atoms_list):
                c = img.copy()
                c.arrays["forces"] = np.full((len(img), 3), -2.0, dtype=float)
                out.append((float(idx) * 0.5, c))
            return out

    relaxer = _FreshForceRelaxer()
    energies = evaluate_neb_image_energies(images, relaxer)
    assert relaxer.calls == 1
    assert relaxer.batch_sizes == [4]
    assert energies == [0.0, 0.5, 1.0, 1.5]
    for img in images:
        assert np.allclose(img.get_forces(), -2.0)


def test_write_final_unique_ts_prunes_stale_xyz_and_sanitizes_nonfinite_json(
    tmp_path: Path,
) -> None:
    """write_final_unique_ts prunes stale {formula}_ts_*.xyz and replaces NaN/Inf with null."""
    from scgo.ts_search.transition_state_io import write_final_unique_ts

    final_dir = tmp_path / "final_unique_ts"
    final_dir.mkdir(parents=True)
    stale_cu2 = final_dir / "Cu2_ts_99_pair_8_9.xyz"
    other_au2 = final_dir / "Au2_ts_01_pair_0_1.xyz"
    stale_cu2.write_text("stale\n", encoding="utf-8")
    other_au2.write_text("keep\n", encoding="utf-8")

    ts_atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    ts_atoms_unverified = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [3.3, 0.0, 0.0]])
    ts_results = [
        {
            "status": "success",
            "neb_converged": True,
            "pair_id": "0_1",
            "transition_state": ts_atoms,
            "ts_energy": -4.2,
            "barrier_height": float("inf"),
            "reactant_energy": -4.7,
            "product_energy": float("-inf"),
            "barrier_forward": float("nan"),
            "barrier_reverse": 0.4,
            "n_imaginary_modes": 1,
        },
        {
            "status": "success",
            "neb_converged": True,
            "pair_id": "1_2",
            "transition_state": ts_atoms.copy(),
            "ts_energy": float("nan"),
            "barrier_height": 0.5,
            "n_imaginary_modes": 1,
        },
        {
            "status": "success",
            "neb_converged": True,
            "pair_id": "2_3",
            "transition_state": ts_atoms_unverified,
            "ts_energy": -4.0,
            "barrier_height": 0.3,
            "n_imaginary_modes": None,
        },
    ]

    summary_items = write_final_unique_ts(
        ts_results, str(tmp_path), ["Cu", "Cu"], require_first_order_saddle=True
    )
    assert len(summary_items) == 1
    assert summary_items[0]["pair_id"] == "0_1"
    assert not stale_cu2.exists()
    assert other_au2.exists()
    assert (final_dir / "Cu2_ts_01_pair_0_1.xyz").exists()

    summary_path = final_dir / "final_unique_ts_summary.json"
    raw_json = summary_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    parsed = json.loads(raw_json)
    assert len(parsed["unique_ts"]) == 1
    entry = parsed["unique_ts"][0]
    assert entry["barrier_height"] is None
    edge = entry["connected_edges"][0]
    assert edge["barrier_height"] is None
    assert edge["product_energy"] is None
    assert edge["barrier_forward"] is None
    assert edge["barrier_reverse"] == pytest.approx(0.4)

    # Empty rerun must NOT delete previously written final TS geometries or summary.
    empty_items = write_final_unique_ts([], str(tmp_path), ["Cu", "Cu"])
    assert empty_items == []
    assert (final_dir / "Cu2_ts_01_pair_0_1.xyz").exists()
    assert other_au2.exists()


def test_cluster_adsorbate_targeting_validation_and_default_invariance() -> None:
    """Default 'any' TS presets stay 100% invariant; targeted modes validate and transition cleanly."""
    from ase.constraints import FixAtoms, FixBondLengths

    from scgo.cluster_adsorbate.constraints import (
        attach_core_fixatoms,
        resolve_reference_core_atoms,
    )
    from scgo.runner_params import _validate_go_ts_param_coherence
    from scgo.system_types import validate_cluster_adsorbate_targeting
    from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs

    kw_any = coerce_ts_params_to_runner_kwargs(
        {"calculator": "EMT"}, system_type="gas_cluster_adsorbate"
    )
    assert kw_any["ts_target_mode"] == "any"
    assert kw_any["freeze_core_geometry"] is False
    assert kw_any["max_endpoint_mismatch"] == "auto"
    assert kw_any.get("pair_core_rms_max") is None

    kw_rep = coerce_ts_params_to_runner_kwargs(
        {"calculator": "EMT", "ts_target_mode": "adsorbate_repositioning"},
        system_type="gas_cluster_adsorbate",
    )
    assert kw_rep["max_endpoint_mismatch"] == "auto"
    assert kw_rep["pair_core_rms_max"] == "auto"
    assert kw_rep["pair_ads_hop_min"] == "auto"

    kw_res = coerce_ts_params_to_runner_kwargs(
        {
            "calculator": "EMT",
            "ts_target_mode": "nanoparticle_restructuring",
            "pair_core_rms_min": 0.62,
        },
        system_type="gas_cluster_adsorbate",
    )
    assert kw_res["ts_target_mode"] == "nanoparticle_restructuring"
    assert kw_res["max_endpoint_mismatch"] == "auto"
    assert kw_res["pair_core_rms_min"] == pytest.approx(0.62)

    for bad_kwargs in (
        {"system_type": "gas_cluster", "target_mode": "adsorbate_repositioning"},
        {"system_type": "surface_adsorbate", "freeze_core_geometry": True},
        {"system_type": "gas_cluster_adsorbate", "target_mode": "bogus"},
        {"system_type": "gas_cluster_adsorbate", "target_mode": "core_restructuring"},
        {"system_type": "gas_cluster_adsorbate", "freeze_core_geometry": "yes"},
        {
            "system_type": "gas_cluster_adsorbate",
            "reference_core": Atoms("Pt2"),
            "freeze_core_geometry": False,
        },
        {
            "system_type": "gas_cluster_adsorbate",
            "freeze_core_geometry": True,
            "reference_core": "not_atoms",
        },
        {
            "system_type": "gas_cluster_adsorbate",
            "freeze_core_geometry": True,
            "target_mode": "nanoparticle_restructuring",
        },
    ):
        with pytest.raises(SCGOValidationError):
            validate_cluster_adsorbate_targeting(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(SCGOValidationError, match="coherence"):
        _validate_go_ts_param_coherence(
            go_prepared={"freeze_core_geometry": True},
            ts_params={"ts_target_mode": "nanoparticle_restructuring"},
            system_type="gas_cluster_adsorbate",
            surface_config=None,
        )

    slab_core_ads = Atoms("Pt4OH", positions=[[float(i), 0.0, 0.0] for i in range(6)])
    slab_core_ads.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(4, 5)])])
    attach_core_fixatoms(slab_core_ads, n_slab=2, n_core=2)
    fixed_idx = [
        sorted(int(i) for i in c.get_indices())
        for c in slab_core_ads.constraints
        if isinstance(c, FixAtoms)
    ]
    assert fixed_idx == [[0, 2, 3]]
    with pytest.raises(SCGOValidationError, match="exceeds"):
        attach_core_fixatoms(slab_core_ads, n_slab=5, n_core=3)

    slab = Atoms(
        "Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]], pbc=[True, True, False]
    )
    core = Atoms("Pd2", positions=[[1.0, 1.0, 2.2], [3.5, 1.0, 2.2]])
    assert (
        len(
            resolve_reference_core_atoms(
                slab + core, core_symbols=["Pd", "Pd"], slab_ref=slab
            )
        )
        == 2
    )
    assert (
        len(
            resolve_reference_core_atoms(core, core_symbols=["Pd", "Pd"], slab_ref=slab)
        )
        == 2
    )
    assert len(resolve_reference_core_atoms(core, core_symbols=["Pd", "Pd"])) == 2
    with pytest.raises(SCGOValidationError):
        resolve_reference_core_atoms(
            Atoms("Au2"), core_symbols=["Pd", "Pd"], slab_ref=slab
        )
    with pytest.raises(SCGOValidationError):
        resolve_reference_core_atoms(Atoms("Au2"), core_symbols=["Pd", "Pd"])


def test_select_structure_pairs_and_classify_mechanism_discriminate_hop_vs_restructure() -> (
    None
):
    """Mixed Pt5+OH pool separates adsorbate site hops from core restructuring and gates post-NEB."""
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.ts_search.neb_checkpoint import make_ts_result
    from scgo.ts_search.neb_finalize import (
        _finalize_neb_result,
        classify_cluster_adsorbate_ts_mechanism,
    )

    tbp = _pt5_tbp_core()
    sq = _pt5_square_pyramid_core()
    m0 = _attach_oh(tbp.copy(), tbp.positions[0] + np.array([0.0, 0.0, 1.8]))
    m1 = _attach_oh(tbp.copy(), tbp.positions[2] + np.array([1.8, 0.0, 0.0]))
    m2 = _attach_oh(sq.copy(), sq.positions[4] + np.array([0.0, 0.0, 1.8]))
    minima = [(-260.0, m0), (-259.8, m1), (-259.65, m2)]

    hop_pairs = select_structure_pairs(
        minima,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        n_adsorbate_mobile=2,
        ts_target_mode="adsorbate_repositioning",
        max_endpoint_mismatch=0.55,
    )
    assert hop_pairs == [(0, 1)]

    restruct_pairs = select_structure_pairs(
        minima,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        n_adsorbate_mobile=2,
        ts_target_mode="nanoparticle_restructuring",
        max_endpoint_mismatch=1.80,
    )
    assert (0, 1) not in restruct_pairs
    assert set(restruct_pairs).issubset({(0, 2), (1, 2)}) and len(restruct_pairs) >= 1

    hop_band = interpolate_path(
        m0,
        m1,
        n_images=3,
        method="linear",
        align_endpoints=True,
        system_type="gas_cluster_adsorbate",
        n_core_mobile=5,
        n_adsorbate_mobile=2,
    )
    for idx, (img, e_val) in enumerate(
        zip(hop_band, [-10.0, -9.6, -9.2, -9.5, -9.8], strict=True)
    ):
        img.calc = SinglePointCalculator(
            img, energy=e_val, forces=np.zeros((len(img), 3))
        )
        _ = idx

    ads_mode = np.zeros((len(m0), 3), dtype=float)
    ads_mode[5, 0] = 1.0
    mech_hop = classify_cluster_adsorbate_ts_mechanism(
        hop_band,
        ts_index=2,
        lowest_mode_cartesian=ads_mode,
        system_type="gas_cluster_adsorbate",
        n_core_mobile=5,
        n_adsorbate_mobile=2,
        ts_target_mode="adsorbate_repositioning",
    )
    assert mech_hop["ts_mechanism"] == "adsorbate_repositioning"
    assert mech_hop["target_ok"] is True
    assert mech_hop["ts_mode_adsorbate_weight"] == pytest.approx(1.0)

    # Mismatched target mode demotes a converged band in _finalize_neb_result.
    res = make_ts_result(
        pair_id="0_1",
        n_images=3,
        spring_constant=0.5,
        use_torchsim=True,
        fmax=0.05,
        neb_steps=100,
        interpolation_method="idpp",
        climb=True,
        align_endpoints=True,
        perturb_sigma=0.0,
        neb_interpolation_mic=False,
        neb_tangent_method="improvedtangent",
        reactant_energy=-10.0,
        product_energy=-9.8,
    )
    res["neb_converged"] = True
    _finalize_neb_result(
        res,
        hop_band,
        n_core_mobile=5,
        n_adsorbate_mobile=2,
        system_type="gas_cluster_adsorbate",
        ts_target_mode="nanoparticle_restructuring",
    )
    assert res["status"] == "failed"
    assert res["neb_converged"] is False
    assert res["ts_mechanism"] == "adsorbate_repositioning"
    assert "nanoparticle_restructuring" in str(res["error"])


def test_surface_frozen_core_deposition_and_targeted_mutation_weights(
    tmp_path: Path,
) -> None:
    """Focused CPU checks for surface frozen-core auto-seed, multi-site deposition, and targeted weights."""
    from types import SimpleNamespace
    from typing import cast

    from ase.build import fcc111
    from ase.calculators.emt import EMT

    from scgo.algorithms.geneticalgorithm_go_torchsim import ga_go
    from scgo.surface import SurfaceSystemConfig, normalize_slab_pbc
    from scgo.system_types import AdsorbateDefinition
    from scgo.ts_search.neb_alignment import align_and_polish_frozen_core_pair
    from scgo.utils.mutation_weights import get_adaptive_mutation_config
    from scgo.utils.ts_runner_kwargs import NebRunConfig

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    w_hop = get_adaptive_mutation_config(
        ["Pt", "Pt", "O", "H"],
        0,
        10,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads_def,
        go_target_mode="adsorbate_repositioning",
    )["operator_weights"]
    w_rest = get_adaptive_mutation_config(
        ["Pt", "Pt", "O", "H"],
        0,
        10,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads_def,
        go_target_mode="nanoparticle_restructuring",
    )["operator_weights"]
    assert w_hop["fragment_reposition"] > w_rest["fragment_reposition"]

    slab = fcc111("Pt", size=(3, 3, 2), vacuum=6.0, orthogonal=False)
    normalize_slab_pbc(slab)
    surf_cfg = SurfaceSystemConfig(slab=slab, name="pt111", fix_all_slab_atoms=True)
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])

    # 1. Surface GA with freeze_core_geometry=True and reference_core=None auto-deposits & pins core.
    rigid_min = ga_go(
        ["Pt", "Pt", "O", "H"],
        str(tmp_path / "surf_rigid"),
        np.random.default_rng(3),
        EMT(),
        population_size=2,
        niter=1,
        niter_local_relaxation=5,
        fmax=0.3,
        verbosity=0,
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh],
        freeze_adsorbate_internal_geometry=True,
        freeze_core_geometry=True,
        connectivity_factor=1.6,
    )
    assert rigid_min
    n_s = len(slab)
    ref_core_pos = rigid_min[0][1].get_positions()[n_s : n_s + 2]
    for _e, st in rigid_min:
        np.testing.assert_allclose(
            st.get_positions()[n_s : n_s + 2], ref_core_pos, atol=1e-7
        )

    # 2. Surface GA with go_target_mode="adsorbate_repositioning" exercises multi-site deposition.
    hop_min = ga_go(
        ["Pt", "Pt", "O", "H"],
        str(tmp_path / "surf_hop"),
        np.random.default_rng(4),
        EMT(),
        population_size=3,
        niter=1,
        niter_local_relaxation=4,
        fmax=0.3,
        verbosity=0,
        system_type="surface_cluster_adsorbate",
        surface_config=surf_cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh],
        freeze_adsorbate_internal_geometry=True,
        go_target_mode="adsorbate_repositioning",
        connectivity_factor=1.6,
    )
    assert hop_min

    # 3. ASE calculator fallback in align_and_polish_frozen_core_pair pins perturbed product core.
    r_ep = rigid_min[0][1].copy()
    p_ep = r_ep.copy()
    p_pos = p_ep.get_positions()
    p_pos[n_s, 0] += 0.05
    p_pos[n_s + 2 :, 0] += 0.25
    p_ep.set_positions(p_pos, apply_constraint=False)
    stub_cfg = cast(
        NebRunConfig,
        SimpleNamespace(
            freeze_core_geometry=True,
            n_core_mobile=2,
            n_slab=n_s,
            neb_surface_max_lattice_shift=1,
            neb_fmax=0.3,
        ),
    )
    r_pol, p_pol = align_and_polish_frozen_core_pair(
        r_ep,
        p_ep,
        stub_cfg,
        relaxer=None,
        calculator=EMT(),
    )
    np.testing.assert_allclose(
        p_pol.get_positions()[n_s : n_s + 2],
        r_pol.get_positions()[n_s : n_s + 2],
        atol=1e-8,
    )


def test_ts_resume_preserves_constraints_and_legacy_fallback(tmp_path: Path) -> None:
    """save_neb_result / load_completed_neb_result round-trips FixAtoms & FixBondLengths."""
    from scgo.ts_search.neb_checkpoint import resume_completed_pair
    from scgo.utils.helpers import extract_fixatoms_indices

    atoms = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 0.0, 2.0], [1.2, 0.0, 2.97]],
    )
    atoms.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    result: dict[str, Any] = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "n_images": 3,
        "spring_constant": 0.1,
        "error": None,
        "ts_energy": -10.5,
        "reactant_energy": -11.0,
        "product_energy": -11.0,
        "barrier_height": 0.5,
        "n_imaginary_modes": 1,
        "transition_state": atoms.copy(),
        "reactant_structure": atoms.copy(),
        "product_structure": atoms.copy(),
    }
    save_neb_result(result, str(tmp_path), "0_1")
    loaded = load_completed_neb_result(str(tmp_path), "0_1")
    assert loaded is not None
    ts_loaded = loaded["transition_state"]
    assert extract_fixatoms_indices(ts_loaded) == {0, 1}
    assert any(isinstance(c, FixBondLengths) for c in ts_loaded.constraints)

    # Simulate legacy metadata lacking fix_*_json keys -> resume_completed_pair falls back.
    meta_path = tmp_path / "neb_0_1_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for k in list(meta):
        if "fix_atoms" in k or "fix_bond_lengths" in k:
            del meta[k]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    resumed = resume_completed_pair(
        tmp_path,
        "0_1",
        [(-11.0, atoms.copy()), (-11.0, atoms.copy())],
        0,
        1,
        system_type="gas_cluster_adsorbate",
    )
    assert resumed is not None
    assert extract_fixatoms_indices(resumed["transition_state"]) == {0, 1}


def test_legacy_resume_constraint_restore_uses_min_i_not_unpermuted_min_j(
    tmp_path: Path,
) -> None:
    """Legacy fallback must apply min_i constraints to product_structure, never unpermuted min_j."""
    from scgo.ts_search.neb_checkpoint import resume_completed_pair
    from scgo.utils.helpers import extract_fixatoms_indices

    min_i = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [2.5, 2.5, 0.0]],
    )
    min_i.set_constraint(FixAtoms(indices=[0, 1]))
    min_j = min_i.copy()
    min_j.set_constraint(FixAtoms(indices=[2, 3]))

    result: dict[str, Any] = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "n_images": 3,
        "spring_constant": 0.1,
        "error": None,
        "ts_energy": -10.5,
        "reactant_energy": -11.0,
        "product_energy": -11.0,
        "barrier_height": 0.5,
        "n_imaginary_modes": 1,
        "transition_state": min_i.copy(),
        "reactant_structure": min_i.copy(),
        "product_structure": min_i.copy(),
    }
    save_neb_result(result, str(tmp_path), "0_1")
    meta_path = tmp_path / "neb_0_1_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for k in list(meta):
        if "fix_atoms" in k or "fix_bond_lengths" in k:
            del meta[k]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    resumed = resume_completed_pair(
        tmp_path,
        "0_1",
        [(-11.0, min_i), (-11.0, min_j)],
        0,
        1,
        system_type="gas_cluster",
    )
    assert resumed is not None
    assert extract_fixatoms_indices(resumed["reactant_structure"]) == {0, 1}
    assert extract_fixatoms_indices(resumed["transition_state"]) == {0, 1}
    assert extract_fixatoms_indices(resumed["product_structure"]) == {0, 1}


def test_serial_two_stage_climb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serial ASE NEB executes two-stage climb (Stage 1 non-climb -> Stage 2 climb)."""
    from ase.optimize import FIRE

    import scgo.ts_search.transition_state as ts_mod

    observed_climbs: list[bool] = []
    real_run = FIRE.run

    def _spy_run(self: Any, *args: Any, **kwargs: Any) -> bool:
        if hasattr(self.atoms, "climb"):
            observed_climbs.append(bool(self.atoms.climb))
        return real_run(self, *args, **kwargs)

    monkeypatch.setattr(FIRE, "run", _spy_run)
    monkeypatch.setattr(ts_mod, "FIRE", FIRE)

    r = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], cell=[10, 10, 10])
    p = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.35]], cell=[10, 10, 10])
    r.calc = EMT()
    p.calc = EMT()
    res = find_transition_state(
        r,
        p,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="two_stage",
        n_images=3,
        fmax=0.05,
        neb_steps=8,
        climb=True,
        use_torchsim=False,
        max_endpoint_mismatch=None,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
        verbosity=0,
    )
    assert res["pair_id"] == "two_stage"
    assert observed_climbs == [False, True]


def test_is_verified_first_order_saddle_strict_types() -> None:
    """is_verified_first_order_saddle accepts only integer 1 and rejects None, bool, and other counts."""
    from scgo.ts_search.neb_checkpoint import is_verified_first_order_saddle

    assert is_verified_first_order_saddle({"n_imaginary_modes": 1}) is True
    assert is_verified_first_order_saddle({"n_imaginary_modes": np.int64(1)}) is True
    assert is_verified_first_order_saddle({"n_imaginary_modes": None}) is False
    assert is_verified_first_order_saddle({}) is False
    assert is_verified_first_order_saddle({"n_imaginary_modes": True}) is False
    assert is_verified_first_order_saddle({"n_imaginary_modes": 0}) is False
    assert is_verified_first_order_saddle({"n_imaginary_modes": 2}) is False
    assert is_verified_first_order_saddle({"n_imaginary_modes": "1"}) is False


def test_is_torchsim_band_unusable_classifies_outcomes() -> None:
    """_is_torchsim_band_unusable distinguishes usable, non-finite forces, batch never ran, and hard failure."""
    from types import SimpleNamespace

    from scgo.ts_search.neb_finalize import _is_torchsim_band_unusable

    ok = SimpleNamespace(
        error=None, final_fmax=0.02, force_calls=10, steps_taken=5, failed=False
    )
    assert _is_torchsim_band_unusable(ok) == (False, None, False)

    nan_fmax = SimpleNamespace(
        error=None, final_fmax=float("nan"), force_calls=4, steps_taken=2, failed=True
    )
    assert _is_torchsim_band_unusable(nan_fmax) == (True, "non-finite forces", False)

    nan_err = SimpleNamespace(
        error="Non-finite forces detected",
        final_fmax=0.1,
        force_calls=4,
        steps_taken=2,
        failed=True,
    )
    assert _is_torchsim_band_unusable(nan_err) == (True, "non-finite forces", False)

    never_ran = SimpleNamespace(
        error="CUDA failure", final_fmax=None, force_calls=0, steps_taken=0, failed=True
    )
    assert _is_torchsim_band_unusable(never_ran) == (True, "no steps taken", True)

    hard_fail = SimpleNamespace(
        error="model error", final_fmax=0.5, force_calls=3, steps_taken=1, failed=True
    )
    assert _is_torchsim_band_unusable(hard_fail) == (True, "hard failure", True)


def test_overlay_product_core_frozen_core_gas_cluster_adsorbate() -> None:
    # Regular tetrahedral Pt4 core + O adsorbate on opposite +z vs -z sides.
    core_pos = (
        np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ],
            dtype=float,
        )
        * 1.3
    )
    react = Atoms(
        "Pt4O",
        positions=np.vstack([core_pos, [[0.0, 0.0, 3.0]]]),
        cell=[16.0, 16.0, 16.0],
    )
    attach_core_fixatoms(react, n_slab=0, n_core=4)
    prod_pos = np.vstack([core_pos, [[0.0, 0.0, -3.0]]])
    prod_nums = np.asarray(react.numbers, dtype=int)

    aligned_pos, _aligned_nums = _overlay_product_core(
        react,
        prod_pos,
        prod_nums,
        n_slab=0,
        n_core=4,
        mic_cell=None,
        mic_pbc=None,
    )
    # Adsorbate must stay on the opposite side (~6 Å away), NOT collapse onto reactant.
    assert float(np.linalg.norm(aligned_pos[4] - react.positions[4])) == pytest.approx(
        6.0, abs=1e-4
    )


def test_prepare_neb_endpoints_forwards_binding_penetration_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NebRunConfig.binding_penetration_tolerance_a reaches StructureValidationPolicy."""
    import scgo.ts_search.neb_endpoints as neb_ep
    from scgo.utils.ts_runner_kwargs import NebRunConfig

    captured: list[Any] = []
    monkeypatch.setattr(
        neb_ep,
        "validate_structure_for_system_type",
        lambda *_a, **kw: captured.append(kw["validation"]),
    )
    none_fields: dict[str, Any] = dict.fromkeys(
        (
            "n_core_mobile",
            "n_adsorbate_mobile",
            "adsorbate_fragment_lengths",
            "max_endpoint_mismatch",
            "min_saddle_prominence",
            "neb_max_spurious_barrier",
            "layer_cluster_threshold_ang",
            "neb_interpolation_bond_tolerance_a",
            "adsorbate_definition",
            "connectivity_factor",
            "surface_config",
            "torchsim_params",
        ),
        None,
    )
    cfg = NebRunConfig(
        **none_fields,
        neb_n_images=3,
        neb_spring_constant=0.1,
        neb_fmax=0.05,
        neb_steps=50,
        neb_climb=True,
        neb_interpolation_method="idpp",
        neb_align_endpoints=True,
        neb_perturb_sigma=0.0,
        neb_interpolation_mic=False,
        neb_tangent_method="improvedtangent",
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=1,
        n_slab=0,
        neb_prescreen_clash_distance=0.4,
        allow_cluster_fragmentation=False,
        allow_adsorbate_surface_detachment=False,
        enforce_adsorbate_subgraph_integrity=True,
        system_type="gas_cluster",
        binding_penetration_tolerance_a=0.42,
    )
    a1 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a2 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    neb_ep.prepare_neb_endpoints(a1, a2, cfg)
    assert len(captured) == 2
    assert all(
        p.binding_penetration_tolerance_a == pytest.approx(0.42) for p in captured
    )


def test_interpolate_path_merges_overlapping_rigid_mob_tags_and_caps_scaffold_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping posed fragments and agreed FixBondLengths merge into one mob_tag group."""
    from ase.constraints import FixBondLengths

    import scgo.ts_search.neb_interpolation as ts_mod

    pts6 = np.array(
        [
            [0, 0, 0],
            [1.4, 0, 0],
            [0.7, 1.2, 0],
            [0.7, 0.4, 1.1],
            [2, 1, 0.5],
            [-0.5, 1, 0.8],
        ],
        dtype=float,
    )
    assert len(ts_mod._minimally_rigid_scaffold_edges(list(range(6)), pts6)) == 12

    captured_tags: list[np.ndarray] = []

    def _spy_project(pos: np.ndarray, *_a: Any, **kw: Any) -> np.ndarray:
        captured_tags.append(np.asarray(kw["tags"], dtype=int).copy())
        return pos

    monkeypatch.setattr(ts_mod, "project_steric_and_connectivity", _spy_project)
    monkeypatch.setattr(
        ts_mod,
        "_mobile_pair_distances",
        lambda *_a, **_k: (np.array([0.1]), np.array([1.0]), np.array([1.0])),
    )
    r = Atoms("Pt2OH", positions=[[0, 0, 0], [2.6, 0, 0], [2.6, 0, 2], [2.6, 0, 3]])
    p = Atoms("Pt2OH", positions=[[0, 0, 0], [2.6, 0, 0], [2.6, 2, 0], [2.6, 3, 0]])
    for img in (r, p):
        img.set_constraint(FixBondLengths([(1, 2), (2, 3)]))

    ts_mod.interpolate_path(
        r,
        p,
        n_images=3,
        method="idpp",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=2,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        neb_interpolation_bond_tolerance_a=0.2,
    )
    assert (
        captured_tags
        and captured_tags[0][1] == captured_tags[0][2] == captured_tags[0][3] > 0
    )


def test_run_transition_state_campaign_fails_fast_when_params_none(
    tmp_path: Path,
) -> None:
    """run_transition_state_campaign rejects params=None upfront before the composition loop."""
    from scgo.ts_search.transition_state_run import run_transition_state_campaign

    with pytest.raises(SCGOValidationError, match="calculator"):
        run_transition_state_campaign(
            [["Cu", "Cu"]],
            system_type="gas_cluster",
            output_dir=str(tmp_path),
            params=None,
        )


def test_resume_fails_closed_on_corrupt_endpoint_xyz(tmp_path: Path) -> None:
    """Corrupt reactant_*.xyz / product_*.xyz returns None so resume cleanly re-runs the pair."""
    from scgo.ts_search.neb_checkpoint import load_completed_neb_result

    pair_dir = tmp_path / "pair_0_1"
    pair_dir.mkdir()
    ts_atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    save_neb_result(
        {
            "pair_id": "0_1",
            "status": "success",
            "neb_converged": True,
            "n_images": 3,
            "spring_constant": 0.1,
            "reactant_energy": -2.0,
            "product_energy": -1.9,
            "ts_energy": -1.5,
            "ts_image_index": 2,
            "barrier_height": 0.5,
            "n_imaginary_modes": 1,
            "transition_state": ts_atoms,
            "reactant_structure": ts_atoms.copy(),
            "product_structure": ts_atoms.copy(),
        },
        str(pair_dir),
        "0_1",
    )
    assert load_completed_neb_result(pair_dir, "0_1") is not None
    (pair_dir / "product_0_1.xyz").write_text(
        "not_an_integer\nbad xyz\n", encoding="utf-8"
    )
    assert load_completed_neb_result(pair_dir, "0_1") is None
