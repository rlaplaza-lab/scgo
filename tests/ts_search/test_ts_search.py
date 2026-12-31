"""Tests for transition state search (NEB, TorchSim, MACE)."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLengths

from scgo.cluster_adsorbate.constraints import (
    attach_core_fixatoms,
    compute_adsorbate_internal_bond_pairs,
    independent_distance_pairs_for_fragment,
)
from scgo.constants import NEB_RIGID_FRAGMENT_TOLERANCE_A
from scgo.exceptions import SCGOValidationError
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.pair_selection_defaults import resolve_pair_selection_gates
from scgo.param_presets import get_ts_defaults
from scgo.system_types import SYSTEM_TYPE_POLICIES
from scgo.ts_search import transition_state_run as ts_run_mod
from scgo.ts_search.neb_alignment import (
    _overlay_product_core,
    _pair_overlay_metrics,
    align_and_polish_frozen_core_pair,
    calculate_structure_similarity,
)
from scgo.ts_search.neb_checkpoint import (
    is_verified_first_order_saddle,
    load_completed_neb_result,
    make_ts_result,
    resume_completed_pair,
    save_neb_result,
)
from scgo.ts_search.neb_finalize import (
    _finalize_neb_result,
    _is_torchsim_band_unusable,
    classify_cluster_adsorbate_ts_mechanism,
    neb_max_atom_force,
)
from scgo.ts_search.neb_interpolation import (
    _image_has_cached_forces,
    _select_fragment_anchor,
    evaluate_neb_image_energies,
    interpolate_path,
)
from scgo.ts_search.transition_state import find_transition_state
from scgo.ts_search.transition_state_io import (
    resolve_ts_pair_select_cap,
    select_structure_pairs,
    write_final_unique_ts,
)
from scgo.utils.ts_runner_kwargs import NebRunConfig
from tests.ts_search.neb_fixtures import (
    StubNebRelaxer,
    _gas_neb_cfg,
    make_ts_result_stub,
    pt8_oh_pair,
    pt8_water_pair,
    pt_slab,
    stub_ts_search_run,
)


def _cycle_axes_rotation() -> np.ndarray:
    """Proper rotation that cycles x->y->z (not a symmetry of scalene Pt3)."""
    return np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _asymmetric_pt3_core() -> Atoms:
    core = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.70, 0.0, 0.0], [0.85, 2.15, 0.45]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    core.positions -= core.positions.mean(axis=0)
    return core


def _pt5_tbp_core() -> Atoms:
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
    h_pos = np.asarray(o_pos, dtype=float) + np.array([0.0, 0.0, oh_bond])
    return core + Atoms("OH", positions=[o_pos, h_pos], cell=core.cell, pbc=False)


def _block_rms(a: Atoms, b: Atoms, *, n_slab: int, n_core: int) -> float:
    dlt = (
        b.get_positions()[n_slab : n_slab + n_core]
        - a.get_positions()[n_slab : n_slab + n_core]
    )
    return float(np.sqrt(np.mean(np.sum(dlt * dlt, axis=1))))


def _with_reflected_tbp_labels(atoms: Atoms) -> Atoms:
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
    rot_x90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    atoms_j = atoms_i.copy()
    mobile = atoms_j.positions[2:]
    com = mobile[:3].mean(axis=0)
    atoms_j.positions[2:] = (mobile - com) @ rot_x90.T + com
    return atoms_i, atoms_j


def _bonded_dimer(positions: np.ndarray) -> Atoms:
    atoms = Atoms("CO", positions=positions.copy())
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    return atoms


def test_neb_max_atom_force_uses_per_atom_norm() -> None:
    """Component-wise abs max can falsely converge; ASE uses max atom ||f||."""
    forces = np.array([[0.04, 0.04, 0.04], [0.01, 0.0, 0.0]])
    fmax = neb_max_atom_force(forces)
    assert fmax == pytest.approx(np.sqrt(3 * 0.04**2))
    assert fmax >= 0.05
    assert float(np.max(np.abs(forces))) < 0.05


def test_image_potential_energy_falls_back_to_metadata() -> None:
    """Finalize helper falls back to metadata when detached, failing closed on stale calcs."""
    from scgo.exceptions import SCGORuntimeError
    from scgo.metadata.atoms import set_tags
    from scgo.ts_search.neb_interpolation import _image_potential_energy

    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    set_tags(atoms, potential_energy=-1.5, raw_score=1.5)
    assert _image_potential_energy(atoms) == pytest.approx(-1.5)

    atoms.calc = SinglePointCalculator(atoms, energy=-1.5, forces=np.zeros((1, 3)))
    assert _image_potential_energy(atoms) == pytest.approx(-1.5)
    atoms.positions += 0.2
    with pytest.raises(SCGORuntimeError, match="stale"):
        _image_potential_energy(atoms)


def test_torchsim_neb_forces_match_ase_neb_with_same_pes(
    cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """Native TorchSim neb_forces match ASE improvedtangent CI-NEB on the same PES."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    pytest.importorskip("torch_sim.workflows.neb")
    from ase.mep import NEB
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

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
            return {
                "energy": torch.tensor(pes_energies, dtype=torch.float64),
                "forces": torch.tensor(np.vstack(pes_forces), dtype=torch.float64),
            }

    ase_fmax = neb_max_atom_force(
        NEB(images_ase, k=0.1, climb=True, method="improvedtangent").get_forces()
    )
    relaxer = TorchSimBatchRelaxer(
        model=_ExactPesModel(), device="cpu", dtype=torch.float64
    )
    [out] = relaxer.relax_neb_bands(
        [images_ts], fmax=0.05, max_steps=0, spring_constant=0.1, climb=True
    )
    assert out.force_calls == 1
    assert out.steps_taken == 0
    assert out.final_fmax == pytest.approx(ase_fmax, abs=1e-12)


@pytest.mark.parametrize("n_images", [5, 50])
def test_interpolate_path_linear_monotonic(
    h2_reactant: Atoms, h2_product: Atoms, n_images: int
) -> None:
    """Linear interpolation preserves endpoints and increases bond length monotonically."""
    images = interpolate_path(
        h2_reactant,
        h2_product,
        n_images=n_images,
        method="linear",
        align_endpoints=False,
    )
    assert len(images) == n_images + 2
    assert images[0] == h2_reactant
    assert images[-1] == h2_product
    dists = np.array([float(img.get_distance(0, 1)) for img in images])
    assert bool(np.all(np.diff(dists) > 0.0))


def test_interpolate_path_idpp_align_and_perturb(
    li2_isomer1: Atoms,
    li2_isomer2: Atoms,
    pt4_tetrahedron: Atoms,
    h2_reactant: Atoms,
    h2_product: Atoms,
) -> None:
    """IDPP avoids overlap, alignment lowers displacement, and seeded perturb is deterministic."""
    images = interpolate_path(li2_isomer1, li2_isomer2, n_images=3, method="idpp")
    assert len(images) == 5
    assert all(img.get_distance(0, 1) > 1.0 for img in images)

    a = pt4_tetrahedron.copy()
    b = a.copy()
    b.set_positions(a.get_positions()[[2, 3, 0, 1]])
    b.rotate(0.7, "z", rotate_cell=False)
    no_align = interpolate_path(a, b, n_images=3, method="idpp", align_endpoints=False)
    aligned = interpolate_path(a, b, n_images=3, method="idpp", align_endpoints=True)

    def _max_d(imgs: list[Atoms]) -> float:
        return float(
            np.max(
                np.linalg.norm(
                    imgs[0].get_positions() - imgs[-1].get_positions(), axis=1
                )
            )
        )

    assert _max_d(aligned) < _max_d(no_align)

    clean = interpolate_path(h2_reactant, h2_product, n_images=3, method="idpp")
    p1 = interpolate_path(
        h2_reactant,
        h2_product,
        n_images=3,
        method="idpp",
        perturb_sigma=0.05,
        rng=np.random.default_rng(123),
    )
    p2 = interpolate_path(
        h2_reactant,
        h2_product,
        n_images=3,
        method="idpp",
        perturb_sigma=0.05,
        rng=np.random.default_rng(123),
    )
    np.testing.assert_allclose(clean[0].get_positions(), p1[0].get_positions())
    np.testing.assert_allclose(clean[-1].get_positions(), p1[-1].get_positions())
    assert not np.allclose(clean[1].get_positions(), p1[1].get_positions())
    np.testing.assert_allclose(p1[1].get_positions(), p2[1].get_positions())


@pytest.mark.slow
def test_find_transition_state_records_align_and_perturb(
    tmp_path: Path, h2_reactant: Atoms, h2_product: Atoms
) -> None:
    """`find_transition_state` records `align_endpoints` and `perturb_sigma` via kwargs or cfg."""
    res_flat = find_transition_state(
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
    res_cfg = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="meta_cfg_test",
        rng=np.random.default_rng(1),
        neb_cfg=_gas_neb_cfg(
            neb_n_images=3,
            neb_fmax=0.1,
            neb_steps=20,
            neb_align_endpoints=True,
            neb_perturb_sigma=0.03,
        ),
    )
    for res in (res_flat, res_cfg):
        assert res.get("align_endpoints") is True
        assert res.get("perturb_sigma") == pytest.approx(0.03)
        assert res.get("transition_state") is not None
        assert res["transition_state"].calc is None


def test_find_ts_validation_and_endpoint_failures(
    tmp_path: Path, h2_reactant: Atoms, h2_product: Atoms
) -> None:
    """Identical/monotonic endpoints fail cleanly; mismatched lengths or missing calc raise."""
    a, b = h2_reactant.copy(), h2_reactant.copy()
    a.calc = EMT()
    b.calc = EMT()
    ident = find_transition_state(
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
    assert ident["neb_converged"] is False
    assert ident["status"] == "skipped"
    assert (
        "endpoint" in str(ident.get("error", "")).lower()
        or "identical" in str(ident.get("error", "")).lower()
    )

    mono = find_transition_state(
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
    assert mono["status"] == "failed"
    assert mono["neb_converged"] is False
    assert "endpoint" in str(mono.get("error", "")).lower()

    atoms2 = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms3 = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    with pytest.raises(SCGOValidationError, match="different lengths"):
        interpolate_path(atoms2, atoms3, n_images=3)
    with pytest.raises(SCGOValidationError, match="different lengths"):
        find_transition_state(
            atoms2, atoms3, calculator=EMT(), output_dir=str(tmp_path), pair_id="len"
        )

    h2_r, h2_p = h2_reactant.copy(), h2_product.copy()
    h2_r.calc = None
    h2_p.calc = None
    with pytest.raises(SCGOValidationError, match="must have a calculator attached"):
        find_transition_state(
            h2_r,
            h2_p,
            calculator=None,
            output_dir=str(tmp_path),
            pair_id="no_calc",
            use_torchsim=False,
        )


def test_calculate_similarity_variants() -> None:
    """Similarity handles identity, permutation, fixed atoms, MIC, and n_slab slicing."""
    a1 = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a1.center(vacuum=5.0)
    assert calculate_structure_similarity(a1, a1.copy())[0] == pytest.approx(
        0.0, abs=1e-10
    )
    a_perm = Atoms("Cu2", positions=[[2.5, 0, 0], [0, 0, 0]])
    a_perm.center(vacuum=5.0)
    cum_p, _, sim_p = calculate_structure_similarity(a1, a_perm)
    assert cum_p < 0.001 and sim_p is True
    a_diff = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]])
    a_diff.center(vacuum=5.0)
    assert calculate_structure_similarity(a1, a_diff)[0] > 0.01

    # Fixed slab atoms ignored.
    pt4 = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [0.6, 1.0, 0.0],
            [0.6, 0.4, 1.8],
        ],
    )
    pt4.set_constraint(FixAtoms(indices=[0, 1, 2]))
    pt4_b = pt4.copy()
    pt4_b.positions[:3, 0] += 0.4
    assert calculate_structure_similarity(pt4, pt4_b)[2] is True

    # Periodic MIC honors use_mic literally.
    cell = [8.0, 8.0, 12.0]
    p1 = Atoms(
        "Pt2",
        positions=[[0.1, 0.0, 0.0], [7.9, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    p2 = Atoms(
        "Pt2",
        positions=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    assert bool(calculate_structure_similarity(p1, p2, use_mic=False)[2]) is False
    assert bool(calculate_structure_similarity(p1, p2, use_mic=True)[2]) is True


@pytest.mark.parametrize("source", ["n_slab_arg", "metadata"])
def test_calculate_similarity_uses_adsorbate_slice_for_slab(source: str) -> None:
    """Explicit n_slab or n_slab_atoms metadata scopes comparison to non-slab atoms."""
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
    atoms2.positions[:4, 0] += 0.7
    kwargs: dict[str, Any] = {}
    if source == "n_slab_arg":
        kwargs["n_slab"] = 4
    else:
        atoms1.info.setdefault("key_value_pairs", {})["n_slab_atoms"] = 4
        atoms2.info.setdefault("key_value_pairs", {})["n_slab_atoms"] = 4
    cum_diff, _, are_similar = calculate_structure_similarity(atoms1, atoms2, **kwargs)
    assert cum_diff == pytest.approx(0.0, abs=1e-10)
    assert are_similar is True


@pytest.mark.parametrize(
    "slab_mode", ["n_slab_arg", "fixatoms", "n_slab_zero_fixatoms"]
)
def test_select_structure_pairs_ignores_slab_or_fixed_differences(
    slab_mode: str,
) -> None:
    """Pair selection ignores slab/fixed-atom differences (including n_slab=0 + FixAtoms)."""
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
    if slab_mode in {"fixatoms", "n_slab_zero_fixatoms"}:
        base.set_constraint(FixAtoms(indices=[0, 1, 2]))
    slab_shifted = base.copy()
    slab_shifted.positions[:3, 1] += 0.35
    mobile_changed = base.copy()
    mobile_changed.positions[4, 0] += 0.8

    minima = [(-1.0, base), (-0.95, slab_shifted), (-0.90, mobile_changed)]
    kwargs: dict[str, Any] = {}
    if slab_mode == "n_slab_arg":
        kwargs["n_slab"] = 3
    elif slab_mode == "n_slab_zero_fixatoms":
        kwargs["n_slab"] = 0
        kwargs["adsorbate_aware"] = False
    pairs = select_structure_pairs(
        minima,
        max_pairs=None,
        similarity_tolerance=0.01,
        similarity_pair_cor_max=0.2,
        use_mic=False,
        **kwargs,
    )
    assert (0, 1) not in pairs
    assert (0, 2) in pairs


@pytest.fixture(scope="module")
def _cu111_adatom_hop_pair_cached() -> tuple[Atoms, Atoms, int]:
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
    r, p, n_slab = _cu111_adatom_hop_pair_cached
    r_copy, p_copy = r.copy(), p.copy()
    r_copy.calc = EMT()
    p_copy.calc = EMT()
    return r_copy, p_copy, n_slab


@pytest.mark.slow
@pytest.mark.parametrize(
    ("pair_id", "n_images", "interpolation_method"),
    [("test_cu111", 3, None), ("cu111_climb", 5, None), ("linear_test", 5, "linear")],
)
def test_find_ts_cu111_hop_variants(
    tmp_path: Path,
    _cu111_adatom_hop_pair: tuple[Atoms, Atoms, int],
    pair_id: str,
    n_images: int,
    interpolation_method: str | None,
) -> None:
    """EMT CI-NEB on Cu/Cu(111) converges to a verified 1st-order saddle."""
    reactant, product, n_slab = _cu111_adatom_hop_pair
    extra: dict[str, Any] = (
        {"interpolation_method": interpolation_method}
        if interpolation_method is not None
        else {}
    )
    result = find_transition_state(
        reactant,
        product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id=pair_id,
        n_images=n_images,
        n_slab=n_slab,
        spring_constant=0.05,
        climb=True,
        fmax=0.1,
        neb_steps=200,
        verbosity=0,
        **extra,
    )
    assert result["use_torchsim"] is False
    assert result["climb"] is True
    assert result["pair_id"] == pair_id
    assert result["n_images"] == n_images
    assert result["status"] == "success"
    assert result["neb_converged"] is True
    assert result["transition_state"] is not None
    assert result["barrier_height"] is not None and result["barrier_height"] > 0.0
    assert result["n_imaginary_modes"] == 1
    assert result["saddle_verified"] is True


@pytest.mark.slow
def test_find_ts_saves_trajectory_and_high_spring(
    h2_reactant: Atoms, h2_product: Atoms, tmp_path: Path, default_rel_tol: float
) -> None:
    """NEB trajectory is readable on endpoint-rejected runs and high spring works."""
    from ase.io import read as ase_read

    traj_path = os.path.join(str(tmp_path), "custom_neb.traj")
    res_traj = find_transition_state(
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
    assert res_traj["status"] == "failed"
    assert "endpoint" in str(res_traj.get("error", "")).lower()
    frames = ase_read(traj_path, index=":")
    assert isinstance(frames, list) and len(frames) >= 1

    res_k = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="high_spring",
        rng=np.random.default_rng(42),
        n_images=3,
        spring_constant=10.0,
        fmax=0.05,
        neb_steps=10,
        perturb_sigma=0.05,
        min_saddle_prominence=None,
        verbosity=0,
    )
    assert res_k["spring_constant"] == pytest.approx(10.0, rel=default_rel_tol)
    assert res_k["steps_taken"] is not None and res_k["steps_taken"] > 0
    assert res_k["ts_energy"] is not None and np.isfinite(res_k["ts_energy"])


def test_find_transition_state_defaults_reflect_promoted_retry() -> None:
    import inspect

    sig = inspect.signature(find_transition_state)
    assert sig.parameters["spring_constant"].default == pytest.approx(0.1)
    assert sig.parameters["climb"].default is False
    assert sig.parameters["perturb_sigma"].default == pytest.approx(0.0)
    assert sig.parameters["require_first_order_saddle"].default is None


def test_save_and_load_neb_result_roundtrip_and_stale_unlink(
    tmp_path: Path, default_rel_tol: float
) -> None:
    """Checkpoint roundtrip preserves barriers/fidelity and unlinks stale xyz on failure."""
    outdir = str(tmp_path)
    ts_atoms = Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]])
    r_atoms = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]])
    p_atoms = Atoms("H2", positions=[[0, 0, 0], [1.4, 0, 0]])
    result = make_ts_result_stub(
        "0_1",
        atoms=ts_atoms,
        n_images=5,
        reactant_energy=-5.0,
        product_energy=-4.7,
        ts_energy=-4.2,
        barrier_height=0.8,
        barrier_forward=0.8,
        barrier_reverse=0.5,
        ts_image_index=3,
        reactant_structure=r_atoms,
        product_structure=p_atoms,
        use_torchsim=False,
        fmax=0.05,
        neb_steps=100,
        interpolation_method="idpp",
        fidelity_single_step=True,
        fidelity_energy_at_bond_change=True,
    )
    save_neb_result(result, outdir, "0_1")

    for fname in (
        "ts_0_1.xyz",
        "reactant_0_1.xyz",
        "product_0_1.xyz",
        "neb_0_1_metadata.json",
    ):
        assert (tmp_path / fname).exists()
    metadata = json.loads((tmp_path / "neb_0_1_metadata.json").read_text())
    assert metadata["status"] == "success"
    assert metadata["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert metadata["scgo_version"] != "unknown"
    assert metadata["barrier_height"] == pytest.approx(0.8, rel=default_rel_tol)
    assert metadata.get("neb_backend") == "ase"

    loaded = load_completed_neb_result(outdir, "0_1")
    assert loaded is not None
    assert loaded["resumed"] is True
    assert loaded["barrier_forward"] == pytest.approx(0.8)
    assert loaded["barrier_reverse"] == pytest.approx(0.5)
    assert loaded["fidelity_single_step"] is True
    assert loaded["fidelity_energy_at_bond_change"] is True
    assert not any(name.startswith(".tmp_neb_") for name in os.listdir(outdir))

    # Overwriting a prior success with a failed result must unlink ALL stale xyz files.
    save_neb_result(
        {
            "status": "failed",
            "pair_id": "0_1",
            "neb_converged": False,
            "n_images": 5,
            "spring_constant": 0.1,
            "error": "retry failed",
        },
        outdir,
        "0_1",
    )
    for fname in ("ts_0_1.xyz", "reactant_0_1.xyz", "product_0_1.xyz"):
        assert not (tmp_path / fname).exists()
    assert load_completed_neb_result(outdir, "0_1") is None

    # Corrupt JSON returns None cleanly.
    (tmp_path / "neb_3_4_metadata.json").write_text('{"status": "success"')
    assert load_completed_neb_result(outdir, "3_4") is None


def test_serial_resume_skips_completed_pair_and_enforces_saddle_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed success metadata skips NEB; unverified n_imaginary_modes=None is rejected."""
    atoms_a = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms_a.center(vacuum=5.0)
    atoms_b = atoms_a.copy()
    atoms_b.positions[1, 0] += 0.3
    minima = [(-1.0, atoms_a), (-0.9, atoms_b)]
    run_dir = tmp_path / "run_resume"
    pair_dir = run_dir / "pair_0_1"
    pair_dir.mkdir(parents=True)
    save_neb_result(
        make_ts_result_stub(
            "0_1",
            atoms=atoms_a,
            system_type="gas_cluster",
            n_images=5,
            use_torchsim=False,
            fmax=0.05,
            neb_steps=10,
            interpolation_method="idpp",
            climb=False,
            align_endpoints=True,
            perturb_sigma=0.0,
            neb_interpolation_mic=False,
            neb_tangent_method="improvedtangent",
            minima_provenance=[{"energy": -1.0}, {"energy": -0.9}],
        ),
        str(pair_dir),
        "0_1",
    )

    monkeypatch.setattr(
        ts_run_mod,
        "find_transition_state",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("should not run on resume")
        ),
    )
    results = ts_run_mod._run_serial_neb_search(
        [(0, 1)],
        minima,
        neb_cfg=_gas_neb_cfg(
            neb_n_images=5,
            neb_steps=10,
            neb_interpolation_method="idpp",
            neb_align_endpoints=True,
            neb_prescreen_clash_distance=1.0,
            layer_cluster_threshold_ang=0.8,
            neb_interpolation_bond_tolerance_a=0.0,
        ),
        run_dir=run_dir,
        calculator_class=EMT,
        calculator_kwargs={},
        rng=None,
        use_torchsim=False,
        verbosity=0,
    )
    assert len(results) == 1 and results[0].get("resumed") is True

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


def test_ts_pair_select_cap_and_system_types() -> None:
    assert resolve_ts_pair_select_cap(3, max_endpoint_mismatch=1.0) == 30
    assert resolve_ts_pair_select_cap(10, max_endpoint_mismatch=1.0) == 50
    assert resolve_ts_pair_select_cap(50, max_endpoint_mismatch=1.0) == 100
    assert resolve_ts_pair_select_cap(60, max_endpoint_mismatch=1.0) == 120
    # Oversampling margin stays positive and monotonic for all positive max_pairs.
    caps = [
        resolve_ts_pair_select_cap(k, max_endpoint_mismatch=1.0) for k in range(1, 100)
    ]
    assert all(c is not None and c > k for k, c in enumerate(caps, start=1))
    assert caps == sorted(c for c in caps if c is not None)
    for system_type in sorted(SYSTEM_TYPE_POLICIES):
        mismatch = get_ts_defaults(system_type)["max_endpoint_mismatch"]
        cap = resolve_ts_pair_select_cap(6, max_endpoint_mismatch=mismatch)
        expected = (
            resolve_ts_pair_select_cap(6, max_endpoint_mismatch=1.0)
            if mismatch is not None
            else 6
        )
        assert cap == expected


def test_select_structure_pairs_caps_energy_gap_and_unsorted() -> None:
    """Basic selection, max_pairs cap, energy_gap_threshold, unsorted and NaN handling."""
    minima_3 = [
        (-1.0, Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])),
        (-0.95, Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]])),
        (-0.2, Atoms("H2", positions=[[0, 0, 0], [3, 0, 0]])),
    ]
    assert set(
        select_structure_pairs(
            minima_3, max_pairs=None, similarity_tolerance=0.1, use_mic=False
        )
    ) == {(0, 1), (0, 2), (1, 2)}
    assert select_structure_pairs(
        minima_3, energy_gap_threshold=0.1, similarity_tolerance=0.01, use_mic=False
    ) == [(0, 1)]

    minima_10 = [
        (float(-i) * 0.05, Atoms("H2", positions=[[0, 0, 0], [1.0 + 0.3 * i, 0, 0]]))
        for i in range(10)
    ]
    assert (
        len(
            select_structure_pairs(
                minima_10, max_pairs=5, similarity_tolerance=0.01, use_mic=False
            )
        )
        == 5
    )

    unsorted = [
        (0.0, Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])),
        (10.0, Atoms("Cu2", positions=[[0, 0, 0], [3.0, 0, 0]])),
        (0.2, Atoms("Cu2", positions=[[0, 0, 0], [3.6, 0, 0]])),
        (float("nan"), Atoms("Cu2", positions=[[0, 0, 0], [4.2, 0, 0]])),
    ]
    pairs = select_structure_pairs(
        unsorted, energy_gap_threshold=1.0, similarity_tolerance=1e-4, use_mic=False
    )
    assert (0, 2) in pairs and all(3 not in pair for pair in pairs)


def test_select_structure_pairs_physics_ranking_and_mismatch_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capped ranking uses physics score + tie-break; max_endpoint_mismatch hard-gates."""
    atoms0 = Atoms("H2", positions=[[0.0, 0, 0], [1.0, 0, 0]])
    atoms1 = Atoms("H2", positions=[[1.0, 0, 0], [1.5, 0, 0]])
    atoms2 = Atoms("H2", positions=[[2.0, 0, 0], [2.5, 0, 0]])
    minima = [(-1.0, atoms0), (-0.95, atoms1), (-0.55, atoms2)]
    table = {
        (0, 1): (0.02, 0.10, False),
        (0, 2): (0.20, 0.20, False),
        (1, 2): (0.25, 0.15, False),
    }

    def _fake_sim(a_i: Atoms, a_j: Atoms, **_kw: object) -> tuple[float, float, bool]:
        i0, j0 = round(a_i.get_positions()[0, 0]), round(a_j.get_positions()[0, 0])
        return table[(min(i0, j0), max(i0, j0))]

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_io.calculate_structure_similarity", _fake_sim
    )
    assert select_structure_pairs(minima, max_pairs=2, use_mic=False) == [
        (1, 2),
        (0, 2),
    ]

    table[(0, 2)] = (0.20, 2.5, False)
    table[(1, 2)] = (0.18, 2.2, False)
    assert select_structure_pairs(
        minima, max_endpoint_mismatch=1.25, use_mic=False
    ) == [(0, 1)]


def test_select_structure_pairs_adsorbate_prefers_site_hop_over_slide() -> None:
    core = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
    minima = [
        (-1.0, Atoms("Pt2OH", positions=[*core, [1.2, 0.0, 1.5], [1.2, 0.0, 2.5]])),
        (-0.55, Atoms("Pt2OH", positions=[*core, [1.25, 0.0, 1.5], [1.25, 0.0, 2.5]])),
        (-0.50, Atoms("Pt2OH", positions=[*core, [1.8, 0.0, 1.6], [1.9, 0.0, 2.5]])),
    ]
    ranked = select_structure_pairs(
        minima,
        max_pairs=1,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=2,
        max_endpoint_mismatch=1.25,
    )
    assert ranked == [(0, 2)]


def test_core_rms_invariances_and_slab_lab_frame() -> None:
    """Gas core overlay is permutation/rotation/translation invariant; slab stays lab-frame."""
    a_i = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 0.0, 1.5], [1.2, 0.0, 2.5]],
    )
    a_j = Atoms(
        "Pt2OH",
        positions=[[2.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.3, 0.0, 1.5], [1.3, 0.0, 2.5]],
    )
    assert _pair_overlay_metrics(a_i, a_j, n_slab=0, n_core=2, use_mic=False)[0] < 0.05

    core3 = _asymmetric_pt3_core()
    r3 = _attach_oh(core3.copy(), core3.positions[0] + np.array([0.0, 0.0, 1.8]))
    p3 = r3.copy()
    p3.positions = p3.positions @ _cycle_axes_rotation().T
    assert _pair_overlay_metrics(r3, p3, n_slab=0, n_core=3, use_mic=False)[0] < 0.05

    # One-atom gas core overlays by translation.
    pt1_i = Atoms("PtOH", positions=[[0, 0, 0], [0, 0, 1.8], [0, 0, 2.76]])
    pt1_j = pt1_i.copy()
    pt1_j.positions[1] = [1.8, 0.0, 0.0]
    pt1_j.positions[2] = [1.8, 0.0, 0.96]
    pt1_j.positions += np.array([3.0, 1.2, -0.5])
    rms1, hop1 = _pair_overlay_metrics(pt1_i, pt1_j, n_slab=0, n_core=1, use_mic=False)
    assert rms1 < 0.05 and hop1 == pytest.approx(
        np.linalg.norm([1.8, 0.0, -1.8]), abs=0.05
    )

    # Supported cores are NOT 3D-Kabsch'd (neither in overlay nor in NEB interpolation).
    s_i, s_j = _slab_rotated_core_oh_pair()
    assert _pair_overlay_metrics(s_i, s_j, n_slab=2, n_core=3, use_mic=False)[0] > 1.0
    imgs = interpolate_path(
        s_i,
        s_j,
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="surface_cluster_adsorbate",
        n_slab=2,
        n_core_mobile=3,
        n_adsorbate_mobile=2,
    )
    assert _block_rms(imgs[0], imgs[-1], n_slab=2, n_core=3) > 1.0

    # n_core=0 is a no-op.
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]])
    shifted = oh.get_positions() + np.array([1.5, -0.4, 0.2])
    pos, nums = _overlay_product_core(
        oh,
        shifted,
        np.asarray(oh.numbers, dtype=int),
        n_slab=0,
        n_core=0,
        mic_cell=None,
        mic_pbc=None,
    )
    np.testing.assert_allclose(pos, shifted)
    np.testing.assert_array_equal(nums, oh.numbers)


def test_pair_overlay_two_cell_core_translation_follows_lattice_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shift 2 places a two-cell core on reactant; shift 1 leaves one cell."""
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

    monkeypatch.setattr("scgo.ts_search.neb_alignment._overlay_product_core", _spy)

    def _scores(shift: int) -> tuple[float, float]:
        periodic, _ = _pair_overlay_metrics(
            atoms_i,
            atoms_j,
            n_slab=n_slab,
            n_core=2,
            use_mic=True,
            max_lattice_shift=shift,
        )
        d = placed["core"] - ref
        return float(np.sqrt(np.mean(np.sum(d * d, axis=1)))), periodic

    wide_cart, wide_p = _scores(2)
    narrow_cart, narrow_p = _scores(1)
    assert wide_cart < 0.05 and narrow_cart > 10.0
    assert wide_p < 0.05 and narrow_p < 0.05


@pytest.mark.parametrize(
    "case",
    ["rotated_asymmetric_core", "permuted_core", "same_core", "rotated_same_core"],
)
def test_select_structure_pairs_keeps_gas_core_oh_site_hops(case: str) -> None:
    if case == "rotated_asymmetric_core":
        core = _asymmetric_pt3_core()
        site_a = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
        site_b = _attach_oh(core.copy(), core.positions[1] + np.array([1.8, 0.0, 0.0]))
        site_b.positions = site_b.positions @ _cycle_axes_rotation().T
        minima, n_core = [(-10.0, site_a), (-9.7, site_b)], 3
    elif case == "permuted_core":
        a0 = Atoms(
            "Pt2OH",
            positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 0, 1.5], [1.2, 0, 2.5]],
        )
        a1 = Atoms(
            "Pt2OH",
            positions=[[2.5, 0, 0], [0, 0, 0], [1.8, 0, 1.6], [1.9, 0, 2.5]],
        )
        minima, n_core = [(-1.0, a0), (-0.5, a1)], 2
    else:
        core = _pt5_tbp_core()
        site_a = _attach_oh(core.copy(), core.positions[0] + np.array([0.0, 0.0, 1.8]))
        site_b = _attach_oh(core.copy(), core.positions[2] + np.array([1.8, 0.0, 0.0]))
        if case == "rotated_same_core":
            site_b.positions = site_b.positions @ _cycle_axes_rotation().T
        minima, n_core = [(-260.0, site_a), (-259.7, site_b)], 5

    assert select_structure_pairs(
        minima,
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=n_core,
        max_endpoint_mismatch=1.25,
    ) == [(0, 1)]


def test_reflected_tbp_labels_overlay_for_adsorbate_and_bare_cluster() -> None:
    """Reflected TBP labels overlay cleanly for both gas_cluster_adsorbate and gas_cluster."""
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
    assert gas_core_rms_max is not None and rms < 0.05 and rms < gas_core_rms_max
    assert select_structure_pairs(
        [(-260.0, axial), (-259.7, equatorial)],
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        max_endpoint_mismatch=1.25,
        pair_core_rms_max="auto",
    ) == [(0, 1)]

    imgs_ads = interpolate_path(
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
    assert _block_rms(imgs_ads[0], imgs_ads[-1], n_slab=0, n_core=5) == pytest.approx(
        rms, abs=1e-6
    )

    bare_imgs = interpolate_path(
        core,
        _with_reflected_tbp_labels(core),
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="gas_cluster",
        n_slab=0,
        n_core_mobile=5,
    )
    assert _block_rms(bare_imgs[0], bare_imgs[-1], n_slab=0, n_core=5) < 0.05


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
    core = _pt5_tbp_core()
    if surface:
        slab = Atoms(
            "C2",
            positions=[[0.0, 0.0, 0.0], [1.42, 0.0, 0.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=[True, True, False],
        )
        core.positions += np.array([0.0, 0.0, 3.0])
        atoms_i = slab + _attach_oh(core, core.positions[0] + np.array([0.0, 0.0, 1.8]))
        n_slab, n_core = 2, 5
    else:
        atoms_i = _attach_oh(core, core.positions[0] + np.array([0.0, 0.0, 1.8]))
        n_slab, n_core = 0, 5
    atoms_j = atoms_i.copy()
    i0, i1 = n_slab, n_slab + n_core
    com = atoms_j.positions[i0:i1].mean(axis=0)
    atoms_j.positions[i0:i1] = com + (atoms_j.positions[i0:i1] - com) * scale
    rms, _ = _pair_overlay_metrics(
        atoms_i, atoms_j, n_slab=n_slab, n_core=n_core, use_mic=False
    )
    assert (rms < limit) is expect_pair
    pairs = select_structure_pairs(
        [(-260.0, atoms_i), (-259.7, atoms_j)],
        max_pairs=1,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=n_core,
        n_slab=n_slab or None,
        max_endpoint_mismatch=10.0,
        pair_core_rms_max=limit,
        surface_aware=surface,
    )
    assert (pairs == [(0, 1)]) is expect_pair


@pytest.mark.parametrize(
    "case",
    [
        "distinct_gas_core",
        "two_oh_same_core",
        "empty_core",
        "surface_adsorbate_hop",
        "surface_cluster_same_core",
        "surface_cluster_diff_core",
    ],
)
def test_select_structure_pairs_adsorbate_matrix(case: str) -> None:
    """Adsorbate-aware pair selection covers gas/surface core matching and empty core."""
    kw: dict[str, Any] = {
        "energy_gap_threshold": 0.75,
        "adsorbate_aware": True,
        "max_endpoint_mismatch": 1.5,
    }
    if case == "distinct_gas_core":
        tbp, sq = _pt5_tbp_core(), _pt5_square_pyramid_core()
        a0 = _attach_oh(tbp, tbp.positions[0] + [0, 0, 1.8])
        a1 = _attach_oh(sq, sq.positions[4] + [0, 0, 1.8])
        kw.update(
            use_mic=False,
            n_core_mobile=5,
            max_endpoint_mismatch=1.25,
            pair_core_rms_max=1.5,
        )
        expected: list[tuple[int, int]] = []
    elif case == "two_oh_same_core":
        core = _pt5_tbp_core()
        oh_a = Atoms(
            "OHOH",
            positions=[
                core.positions[0] + [0, 0, 1.8],
                core.positions[0] + [0, 0, 2.76],
                core.positions[2] + [1.8, 0, 0],
                core.positions[2] + [2.76, 0, 0],
            ],
            cell=core.cell,
            pbc=False,
        )
        oh_b = Atoms(
            "OHOH",
            positions=[
                core.positions[1] + [0, 0, -1.8],
                core.positions[1] + [0, 0, -2.76],
                core.positions[3] + [-1.8, 0, 0],
                core.positions[3] + [-2.76, 0, 0],
            ],
            cell=core.cell,
            pbc=False,
        )
        a0, a1 = core.copy() + oh_a, core.copy() + oh_b
        cum_full, max_full, _ = calculate_structure_similarity(a0, a1, use_mic=False)
        assert max_full > 1.25 or cum_full > 0.015
        kw.update(use_mic=False, n_core_mobile=5, max_endpoint_mismatch=1.25)
        expected = [(0, 1)]
    elif case == "empty_core":
        a0 = Atoms("OH", positions=[[0, 0, 1.0], [0, 0, 1.96]])
        a1 = Atoms("OH", positions=[[1.0, 0, 1.0], [1.0, 0, 1.96]])
        kw.update(use_mic=False, n_core_mobile=0, max_endpoint_mismatch=1.25)
        expected = [(0, 1)]
    elif case == "surface_adsorbate_hop":
        slab = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]],
            cell=[10, 10, 20],
            pbc=[True, True, False],
        )
        a0 = slab + Atoms("OH", positions=[[1.25, 1.25, 2.0], [1.25, 1.25, 2.96]])
        a1 = slab + Atoms("OH", positions=[[2.45, 1.25, 2.0], [2.45, 1.25, 2.96]])
        kw.update(surface_aware=True, use_mic=True, n_slab=4, n_core_mobile=0)
        expected = [(0, 1)]
    else:
        slab = Atoms(
            "C4",
            positions=[[0, 0, 0], [1.4, 0, 0], [0, 1.4, 0], [1.4, 1.4, 0]],
            cell=[12, 12, 20],
            pbc=[True, True, False],
        )
        core_a = Atoms("Pt2", positions=[[3.0, 3.0, 2.0], [5.5, 3.0, 2.0]])
        oh_a = Atoms("OH", positions=[[4.25, 3.0, 3.5], [4.25, 3.0, 4.46]])
        if case == "surface_cluster_same_core":
            a0 = slab + core_a + oh_a
            a1 = (
                slab
                + core_a.copy()
                + Atoms("OH", positions=[[5.5, 4.2, 3.5], [5.5, 4.2, 4.46]])
            )
            expected = [(0, 1)]
        else:
            core_b = Atoms("Pt2", positions=[[3.0, 3.0, 2.0], [3.0, 5.8, 2.0]])
            a0, a1 = slab + core_a + oh_a, slab + core_b + oh_a.copy()
            expected = []
        kw.update(surface_aware=True, use_mic=True, n_slab=4, n_core_mobile=2)

    assert select_structure_pairs([(-50.0, a0), (-49.6, a1)], **kw) == expected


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
    from tests.constants import MLIP_BARRIER_EV
    from tests.helpers import assert_ts_result_valid

    assert result["use_torchsim"] is False
    assert_ts_result_valid(
        result,
        barrier_range=MLIP_BARRIER_EV,
        require_saddle_verified=True,
        expected_n_atoms=4,
        max_fmax=0.1,
    )


@pytest.mark.slow
@pytest.mark.requires_mace
@pytest.mark.requires_cuda
def test_find_ts_mace_gpu_torchsim(tmp_path: Path) -> None:
    """End-to-end chiral CuAgAuPt TS finding with MACE on GPU using TorchSim batching."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    base = np.array(
        [[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0], [1.3, 0.75, 2.1]]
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
    from tests.constants import MLIP_BARRIER_EV
    from tests.helpers import assert_ts_result_valid

    assert result["use_torchsim"] is True
    assert_ts_result_valid(
        result,
        barrier_range=MLIP_BARRIER_EV,
        require_saddle_verified=True,
        expected_n_atoms=4,
        max_fmax=0.2,
    )
    assert result.get("force_calls", 0) > 0


@pytest.mark.slow
@pytest.mark.requires_mace
class TestTorchSimNativeNEB:
    def test_torchsim_relax_neb_bands_with_mace(
        self, cu3_triangle: Atoms, cu3_linear: Atoms
    ) -> None:
        torch = pytest.importorskip("torch")
        from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

        relaxer = TorchSimBatchRelaxer(
            device="cuda" if torch.cuda.is_available() else "cpu",
            mace_model_name="mace_matpes_0",
            force_tol=0.05,
            max_steps=100,
        )
        images = interpolate_path(cu3_triangle, cu3_linear, n_images=3, method="idpp")
        [out] = relaxer.relax_neb_bands(
            [images], fmax=0.5, max_steps=2, spring_constant=0.1, climb=False
        )
        assert len(out.images) == 5 and all(np.isfinite(e) for e in out.energies)
        assert out.steps_taken > 0 and out.force_calls >= 2 and not out.failed


def test_find_ts_allows_missing_endpoint_energies_when_use_torchsim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cu3_triangle: Atoms,
    cu3_linear: Atoms,
) -> None:
    """TorchSim fills missing endpoint energies and computes TS energy & barrier."""
    from functools import partial

    react, prod = cu3_triangle.copy(), cu3_linear.copy()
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
        require_first_order_saddle=False,
        verbosity=0,
    )
    assert result["status"] == "success"
    assert result["reactant_energy"] == pytest.approx(-4.1234)
    assert result["product_energy"] == pytest.approx(-4.1234)
    assert result["ts_energy"] == pytest.approx(-3.5)
    assert result["barrier_height"] == pytest.approx(0.6234)


def test_interpolate_path_interior_images_have_isolated_key_value_pairs(
    cu3_triangle: Atoms, cu3_linear: Atoms
) -> None:
    """Each band image owns its ``info['key_value_pairs']`` dict."""
    from scgo.metadata.atoms import get_tag, set_tags

    reactant, product = cu3_triangle.copy(), cu3_linear.copy()
    reactant.info["key_value_pairs"] = {"raw_score": 1.23}
    product.info["key_value_pairs"] = {"raw_score": 4.56}
    images = interpolate_path(
        reactant, product, n_images=3, method="idpp", align_endpoints=True
    )
    for i, img in enumerate(images):
        set_tags(img, potential_energy=float(i))
    for i, img in enumerate(images):
        assert get_tag(img, "potential_energy") == pytest.approx(float(i))
    for a, b in itertools.pairwise(images[1:-1]):
        assert a.info["key_value_pairs"] is not b.info["key_value_pairs"]
    assert images[1].info["key_value_pairs"] is not images[0].info["key_value_pairs"]
    assert "potential_energy" not in reactant.info["key_value_pairs"]
    assert reactant.info["key_value_pairs"]["raw_score"] == pytest.approx(1.23)


def test_serial_neb_shared_calculator_fallback_reaches_neb(
    cu3_triangle: Atoms, cu3_linear: Atoms, tmp_path: Path
) -> None:
    """A non-deepcopyable calculator falls back to a shared instance and finalizes cleanly."""

    class _NoDeepcopyEMT(EMT):
        def __deepcopy__(self, _memo: Any) -> Any:
            raise TypeError("this calculator cannot be deep-copied")

    reactant, product = cu3_triangle.copy(), cu3_linear.copy()
    reactant.calc = _NoDeepcopyEMT()
    product.calc = _NoDeepcopyEMT()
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
    err = str(result.get("error") or "").lower()
    assert "share the same calculator" not in err and "cannot be deep-copied" not in err
    assert result["transition_state"] is not None
    assert result["transition_state"].calc is None
    assert int(result.get("steps_taken") or 0) >= 1


def test_idpp_priority_screen_forwards_clash_distance(
    h2_reactant: Atoms, h2_product: Atoms, monkeypatch: pytest.MonkeyPatch
) -> None:
    """IDPP ranking gates paths with resolved neb_prescreen_clash_distance."""
    import logging

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "scgo.ts_search.neb_interpolation.prepare_neb_endpoints",
        lambda a, b, _cfg: (a.copy(), b.copy()),
    )
    monkeypatch.setattr(
        ts_run_mod,
        "validate_initial_neb_path",
        lambda _imgs, *, clash_distance, **_u: captured.update(
            clash_distance=clash_distance
        ),
    )
    monkeypatch.setattr(
        ts_run_mod, "evaluate_bands_single_point", lambda *a, **k: [[0.0, 0.0, 0.0]]
    )
    monkeypatch.setattr(
        ts_run_mod, "validate_initial_neb_energy_profile", lambda *a, **k: None
    )

    ts_run_mod._prioritize_adsorbate_pairs_by_idpp(
        [(0, 1)],
        [(0.0, h2_reactant.copy()), (0.1, h2_product.copy())],
        max_pairs=1,
        relaxer=object(),
        neb_cfg=_gas_neb_cfg(
            neb_interpolation_method="idpp",
            neb_align_endpoints=True,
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
    """Non-TorchSim TS runs with max_endpoint_mismatch backfill up to max_pairs bands."""
    captured: dict[str, Any] = {}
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
    assert captured["pairs"] == [(0, 1)] and (0, 1) in captured["prebuilt"]


def test_find_transition_state_skips_energy_profile_when_mismatch_unset(
    tmp_path: Path,
    h2_reactant: Atoms,
    h2_product: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serial ASE path skips energy-profile screen only when all gates are None."""
    import scgo.ts_search.neb_execution as exec_mod

    calls: list[object] = []
    real_validate = exec_mod.validate_prescreened_band_energy
    monkeypatch.setattr(
        exec_mod,
        "validate_prescreened_band_energy",
        lambda band_e, **kw: real_validate(
            band_e, validate_profile_fn=lambda *a, **k: calls.append((a, k)), **kw
        ),
    )

    base_kw: dict[str, Any] = {
        "calculator": EMT(),
        "output_dir": str(tmp_path),
        "n_images": 3,
        "fmax": 0.1,
        "neb_steps": 5,
        "verbosity": 0,
        "use_torchsim": False,
    }
    find_transition_state(
        h2_reactant,
        h2_product,
        pair_id="skip",
        max_endpoint_mismatch=None,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
        **base_kw,
    )
    assert calls == []

    find_transition_state(
        h2_reactant,
        h2_product,
        pair_id="gas_def",
        max_endpoint_mismatch=None,
        min_saddle_prominence=0.05,
        neb_max_spurious_barrier=8.0,
        **base_kw,
    )
    assert len(calls) == 1
    calls.clear()

    find_transition_state(
        h2_reactant,
        h2_product,
        pair_id="on",
        max_endpoint_mismatch=1.25,
        **base_kw,
    )
    assert len(calls) >= 1


def test_neb_run_config_carries_promoted_thresholds(pt_slab_small: Atoms) -> None:
    from scgo.constants import HESSIAN_MAX_MOBILE
    from scgo.param_presets import (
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


@pytest.mark.parametrize(
    ("len1", "len2", "tol", "expect_warning"),
    [(1.2, 1.2, 0.5, False), (1.0, 1.5, 0.1, True)],
)
def test_interpolate_path_bond_check_warning(
    caplog: pytest.LogCaptureFixture,
    len1: float,
    len2: float,
    tol: float,
    expect_warning: bool,
) -> None:
    a1 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, len1]]))
    a2 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, len2]]))
    with caplog.at_level("WARNING", logger="scgo.ts_search.neb_interpolation"):
        images = interpolate_path(
            a1,
            a2,
            n_images=3,
            method="linear",
            align_endpoints=False,
            neb_interpolation_bond_tolerance_a=tol,
        )
    assert len(images) == 5
    assert any("FixBondLengths" in r.message for r in caplog.records) is expect_warning


@pytest.mark.parametrize("bond_tol", [0.5, None])
def test_interpolate_path_restores_rotated_fixbondlengths(
    bond_tol: float | None,
) -> None:
    """A 180 deg flip restores frozen bonds even when bond_tolerance_a is None."""
    length = 1.1
    a1 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0]]))
    a2 = _bonded_dimer(np.array([[0.0, 0.0, 0.0], [-length, 0.0, 0.0]]))
    images = interpolate_path(
        a1,
        a2,
        n_images=3,
        method="linear",
        align_endpoints=False,
        neb_interpolation_bond_tolerance_a=bond_tol,
    )
    for img in images[1:-1]:
        assert img.get_distance(0, 1) == pytest.approx(length, abs=1e-6)


@pytest.mark.parametrize(
    ("fragment", "bond_tol"),
    [("oh", 0.5), ("oh", None), ("water", 0.5), ("water_open_hh", 0.5)],
)
def test_interpolate_path_rigid_pose_keeps_fragment_off_cluster_chord(
    fragment: str, bond_tol: float | None
) -> None:
    """Rigid pose / anchor restore keeps binding atom outside cube chord (incl. tol=None)."""
    if fragment == "oh":
        a1, a2 = pt8_oh_pair(product_side="side")
        n_ads, pairs = 2, [(8, 9)]
    elif fragment == "water":
        a1, a2 = pt8_water_pair(open_hh=False)
        n_ads, pairs = 3, [(8, 9), (8, 10), (9, 10)]
    else:
        a1, a2 = pt8_water_pair(open_hh=True)
        n_ads, pairs = 3, [(8, 9), (8, 10)]
        assert abs(a1.get_distance(9, 10) - a2.get_distance(9, 10)) > 0.05

    images = interpolate_path(
        a1,
        a2,
        n_images=5,
        method="idpp",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=n_ads,
        adsorbate_fragment_lengths=[n_ads],
        neb_interpolation_bond_tolerance_a=bond_tol,
    )
    refs = {pair: float(a1.get_distance(*pair)) for pair in pairs}
    cluster_com = a1.get_positions()[:8].mean(axis=0)
    com_r = a1.get_positions()[8 : 8 + n_ads].mean(axis=0)
    com_p = a2.get_positions()[8 : 8 + n_ads].mean(axis=0)
    chord_d = float(np.linalg.norm(0.5 * (com_r + com_p) - cluster_com))
    for img in images[1:-1]:
        for pair, ref in refs.items():
            assert img.get_distance(*pair) == pytest.approx(ref, abs=1e-5)
        assert float(np.linalg.norm(img.get_positions()[8] - cluster_com)) > (
            chord_d - 1e-6
        )


@pytest.mark.parametrize("fragment", ["oh", "water"])
def test_interpolate_path_rigid_pose_90deg_halfway_orientation(fragment: str) -> None:
    """90 deg dimer and bent-water reorientations slerp +45 deg, not the inverse."""
    if fragment == "oh":
        a1, a2 = pt8_oh_pair(product_side="rotated_90")
        n_ads = 2
    else:
        a1, a2 = pt8_water_pair(open_hh=False)
        n_ads = 3
    mid = interpolate_path(
        a1,
        a2,
        n_images=1,
        method="linear",
        align_endpoints=False,
        n_slab=0,
        n_core_mobile=8,
        n_adsorbate_mobile=n_ads,
        adsorbate_fragment_lengths=[n_ads],
        neb_interpolation_bond_tolerance_a=0.5,
    )[1]
    if fragment == "oh":
        assert mid.get_distance(8, 9) == pytest.approx(a1.get_distance(8, 9), abs=1e-6)
        bond = mid.get_positions()[9] - mid.get_positions()[8]
        expected = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
        assert float(np.dot(bond / np.linalg.norm(bond), expected)) == pytest.approx(
            1.0, abs=1e-6
        )
    else:
        half = np.sqrt(0.5)
        expected = np.array([0.76 * half, 0.76 * half, 0.59])
        assert (
            np.linalg.norm((mid.get_positions()[9] - mid.get_positions()[8]) - expected)
            < 0.05
        )


def test_interpolate_path_nonrigid_fixatoms_and_anchor_selection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-rigid fragments stay Cartesian, FixAtoms still interpolate, anchor picks min(max)."""
    core = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    for target_z, tol, expect_warn in [(3.5, 0.1, True), (3.07, 0.5, False)]:
        caplog.clear()
        a1 = core.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 2.97]])
        a2 = core.copy() + Atoms(
            "OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, target_z]]
        )
        for atoms in (a1, a2):
            atoms.set_constraint(FixBondLengths([(2, 3)]))
        assert (
            abs(a1.get_distance(2, 3) - a2.get_distance(2, 3))
            > NEB_RIGID_FRAGMENT_TOLERANCE_A
        )
        with caplog.at_level("WARNING", logger="scgo.ts_search.neb_interpolation"):
            imgs = interpolate_path(
                a1,
                a2,
                n_images=1,
                method="linear",
                align_endpoints=False,
                n_slab=0,
                n_core_mobile=2,
                n_adsorbate_mobile=2,
                adsorbate_fragment_lengths=[2],
                neb_interpolation_bond_tolerance_a=tol,
            )
        assert any("FixBondLengths" in r.message for r in caplog.records) is expect_warn
        assert imgs[1].get_distance(2, 3) == pytest.approx(
            0.5 * (a1.get_distance(2, 3) + a2.get_distance(2, 3)), abs=1e-5
        )

    # Slab FixAtoms must not freeze interpolation when pose path is active.
    s1 = core.copy() + Atoms("OH", positions=[[1.25, 0.0, 2.0], [1.25, 0.0, 2.97]])
    s2 = s1.copy()
    s2.positions[0, 0] += 0.4
    for atoms in (s1, s2):
        atoms.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    mid = interpolate_path(
        s1,
        s2,
        n_images=1,
        method="linear",
        align_endpoints=False,
        n_slab=2,
        n_core_mobile=0,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        neb_interpolation_bond_tolerance_a=0.5,
    )[1]
    assert float(mid.get_positions()[0, 0]) == pytest.approx(0.2, abs=1e-6)
    assert mid.get_distance(2, 3) == pytest.approx(0.97, abs=1e-6)

    # _select_fragment_anchor uses min(max) across endpoints.
    r_anc = Atoms("PtOH", positions=[[0, 0, 0], [2.0, 0, 0], [0.1, 0, 0]])
    p_anc = Atoms("PtOH", positions=[[0, 0, 0], [2.0, 0, 0], [3.5, 0, 0]])
    assert _select_fragment_anchor(r_anc, p_anc, [1, 2], [0], mic=False) == 1


def test_serial_torchsim_symmetry_copy_drift_veto_and_stale_tag_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serial TorchSim evaluates symmetry copy fresh and vetoes drifted energy."""
    from scgo.metadata.atoms import get_tag, set_tags
    from scgo.ts_search import transition_state as ts_mod

    slab, n_slab, z_top = pt_slab(orthogonal=False)
    z0 = z_top + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.5, 0.5, z0]])
    shift_vec = np.asarray(slab.cell[0], dtype=float)
    b = slab.copy() + Atoms(
        "Pt", positions=[[1.4 + float(shift_vec[0]), 0.9 + float(shift_vec[1]), z0]]
    )
    set_tags(a, potential_energy=-10.0, raw_score=10.0)
    set_tags(b, potential_energy=-9.9, raw_score=9.9)

    orig_interp = ts_mod.interpolate_path
    transformed = orig_interp(
        a, b, n_images=1, method="linear", mic=True, align_endpoints=True, n_slab=n_slab
    )
    assert not np.allclose(transformed[-1].get_positions(), b.get_positions())
    assert get_tag(transformed[-1], "potential_energy") is None
    assert get_tag(transformed[-1], "raw_score") is None

    def _spy_interp(*args: Any, **kwargs: Any) -> list[Atoms]:
        imgs = orig_interp(*args, **kwargs)
        imgs[-1].info["scgo_symmetry_copy"] = True
        return imgs

    drifted_relaxer = StubNebRelaxer(sp_energy=-9.0)
    monkeypatch.setattr(ts_mod, "require_torchsim", lambda: None)
    monkeypatch.setattr(ts_mod, "interpolate_path", _spy_interp)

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
        relaxer=drifted_relaxer,
        n_slab=n_slab,
        neb_interpolation_mic=True,
        max_endpoint_mismatch=None,
        verbosity=0,
    )
    assert drifted_relaxer.sp_calls > 0
    assert result["status"] == "skipped"
    assert "symmetry copy" in str(result.get("error", "")).lower()


def test_nan_barrier_and_nonfinite_fmax_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-finite band energies fail finalize; non-finite final_fmax skips finalize."""
    from scgo.ts_search import transition_state as ts_mod

    a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    imgs = [a.copy(), a.copy(), a.copy()]
    for img, e in zip(imgs, (-1.0, float("nan"), -0.9), strict=True):
        img.calc = SinglePointCalculator(img, energy=e, forces=np.zeros((2, 3)))
    res: dict[str, object] = {
        "pair_id": "0_1",
        "neb_converged": True,
        "reactant_energy": -1.0,
        "product_energy": -0.9,
    }
    _finalize_neb_result(res, imgs)
    assert res["status"] == "failed" and res["neb_converged"] is False
    assert "non-finite" in str(res.get("error", "")).lower()

    nan_relaxer = StubNebRelaxer(
        sp_energy=-1.0,
        endpoint_energy=-1.0,
        interior_energy=-1.0,
        converged=False,
        final_fmax=float("nan"),
        failed=True,
        error="NEB forces are non-finite (fmax=nan)",
    )
    finalize_called = {"n": 0}
    monkeypatch.setattr(ts_mod, "require_torchsim", lambda: None)
    monkeypatch.setattr(
        "scgo.ts_search.neb_execution._finalize_neb_result",
        lambda *_a, **_k: finalize_called.__setitem__("n", finalize_called["n"] + 1),
    )
    result = find_transition_state(
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]]),
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.8]]),
        calculator=None,
        output_dir=str(tmp_path),
        pair_id="0_1",
        n_images=1,
        neb_steps=1,
        use_torchsim=True,
        relaxer=nan_relaxer,
        align_endpoints=False,
        verbosity=0,
    )
    assert finalize_called["n"] == 0 and result["status"] == "failed"


@pytest.mark.parametrize(
    "bad_id", ["../escape", "a/b", "a\\b", "0_1\x00bad", "", "   ", "..", "a..b"]
)
def test_path_traversal_rejected_for_pair_id_path_key_and_run_id(
    tmp_path: Path, bad_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]])
    b = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.5]])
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
        stub_ts_search_run(
            monkeypatch, {"H2": [(-1.0, a.copy()), (-0.9, b.copy())]}, stub_io=False
        )
        with pytest.raises(SCGOValidationError, match=r"run_id"):
            ts_run_mod.run_transition_state_search(
                ["H", "H"],
                system_type="gas_cluster",
                output_dir=str(out_root),
                params={"calculator": "EMT"},
                dedupe_minima=False,
                run_id=bad_id,
                verbosity=0,
            )
    assert not out_root.exists() and list(tmp_path.iterdir()) == []


def test_run_transition_state_campaign_isolates_failure_and_rejects_none_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SCGOValidationError, match="calculator"):
        ts_run_mod.run_transition_state_campaign(
            [["Cu", "Cu"]],
            system_type="gas_cluster",
            output_dir=str(tmp_path),
            params=None,
        )

    calls: list[list[str]] = []

    def _fake_run(composition: list[str], **_kw: Any) -> list[dict[str, Any]]:
        calls.append(list(composition))
        if composition == ["Cu", "Cu"]:
            raise RuntimeError("boom on Cu2")
        return [{"pair_id": "0_1", "status": "success"}]

    monkeypatch.setattr(ts_run_mod, "run_transition_state_search", _fake_run)
    out = ts_run_mod.run_transition_state_campaign(
        [["Cu", "Cu"], ["Pt", "Pt"]],
        system_type="gas_cluster",
        output_dir=tmp_path,
        params={"calculator": "EMT"},
        verbosity=0,
    )
    assert calls == [["Cu", "Cu"], ["Pt", "Pt"]]
    assert out["Cu2"] == [] and len(out["Pt2"]) == 1


def test_serial_torchsim_reuses_shared_relaxer_without_double_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serial TorchSim with IDPP screen reuses shared_relaxer (single load)."""
    created: list[object] = []

    class _CountingRelaxer(StubNebRelaxer):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            created.append(self)

    a0 = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.6, 0, 0], [1.3, 1.5, 0], [1.3, 2.48, 0]],
    )
    a1 = a0.copy()
    a1.positions[2:, 0] = 2.6
    a2 = a0.copy()
    a2.positions[2:, 0] = 0.0

    seen_relaxers: list[object] = []

    def _fake_find_ts(*_a: Any, **kw: Any) -> dict[str, Any]:
        seen_relaxers.append(kw.get("relaxer"))
        return {"pair_id": "0_1", "status": "failed", "neb_converged": False}

    stub_ts_search_run(
        monkeypatch,
        {"HOPt2": [(0.0, a0), (0.1, a1), (0.2, a2)]},
        pairs=[(0, 1), (0, 2)],
        find_ts=_fake_find_ts,
    )
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", _CountingRelaxer
    )
    monkeypatch.setattr(
        ts_run_mod, "resolve_ts_torchsim_flags", lambda *_a, **_k: (True, False)
    )
    monkeypatch.setattr(
        ts_run_mod,
        "_prioritize_adsorbate_pairs_by_idpp",
        lambda pairs, *_a, **_k: [(pairs[0][0], pairs[0][1], [a0.copy(), a1.copy()])],
    )

    ts_run_mod.run_transition_state_search(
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
    assert len(created) == 1 and seen_relaxers == [created[0]]


def test_cached_forces_checks_ignore_stale_arrays_and_never_call_live_calc() -> None:
    """_image_has_cached_forces ignores stale arrays, never invokes live calc, respects SPC."""
    a = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]], cell=[12, 12, 12])
    b = Atoms("Cu2", positions=[[3, 1, 0], [3, 3.8, 0]], cell=[12, 12, 12])
    a.arrays["forces"] = np.full((2, 3), 99.0)
    b.arrays["forces"] = np.full((2, 3), -99.0)
    assert not _image_has_cached_forces(a) and not _image_has_cached_forces(b)

    images = interpolate_path(a, b, n_images=2, method="linear", align_endpoints=True)
    assert all("forces" not in img.arrays for img in images[1:])
    assert all(not _image_has_cached_forces(img) for img in images)

    idx_iter = iter(range(4))
    relaxer = StubNebRelaxer(
        sp_energy=lambda _a: float(next(idx_iter)) * 0.5, force_value=-2.0
    )
    energies = evaluate_neb_image_energies(images, relaxer)
    assert (
        relaxer.sp_calls == 1
        and relaxer.sp_batch_sizes == [4]
        and energies == [0.0, 0.5, 1.0, 1.5]
    )
    assert all(np.allclose(img.get_forces(), -2.0) for img in images)

    class _CountingEMT(EMT):
        def __init__(self) -> None:
            super().__init__()
            self.force_calls = 0

        def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
            self.force_calls += 1
            return super().get_forces(atoms)

    live = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    calc = _CountingEMT()
    live.calc = calc
    assert _image_has_cached_forces(live) is False and calc.force_calls == 0
    live.get_forces()
    assert _image_has_cached_forces(live) is True and calc.force_calls == 1
    live.positions[1, 0] += 0.2
    assert _image_has_cached_forces(live) is False and calc.force_calls == 1

    sp = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    sp.calc = SinglePointCalculator(sp, energy=-1.0)
    assert _image_has_cached_forces(sp) is False
    sp.calc = SinglePointCalculator(sp, energy=-1.0, forces=np.zeros((2, 3)))
    assert _image_has_cached_forces(sp) is True


def test_write_final_unique_ts_prunes_stale_xyz_and_sanitizes_nonfinite_json(
    tmp_path: Path,
) -> None:
    final_dir = tmp_path / "final_unique_ts"
    final_dir.mkdir(parents=True)
    stale_cu2 = final_dir / "Cu2_ts_99_pair_8_9.xyz"
    other_au2 = final_dir / "Au2_ts_01_pair_0_1.xyz"
    stale_cu2.write_text("stale\n", encoding="utf-8")
    other_au2.write_text("keep\n", encoding="utf-8")

    ts_atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.6, 0, 0]])
    ts_results = [
        make_ts_result_stub(
            "0_1",
            atoms=ts_atoms,
            ts_energy=-4.2,
            barrier_height=float("inf"),
            reactant_energy=-4.7,
            product_energy=float("-inf"),
            barrier_forward=float("nan"),
            barrier_reverse=0.4,
        ),
        make_ts_result_stub("1_2", atoms=ts_atoms, ts_energy=float("nan")),
        make_ts_result_stub(
            "2_3",
            atoms=Atoms("Cu2", positions=[[0, 0, 0], [3.3, 0, 0]]),
            ts_energy=-4.0,
            n_imaginary_modes=None,
        ),
    ]
    summary_items = write_final_unique_ts(
        ts_results, str(tmp_path), ["Cu", "Cu"], require_first_order_saddle=True
    )
    assert len(summary_items) == 1 and summary_items[0]["pair_id"] == "0_1"
    assert not stale_cu2.exists() and other_au2.exists()
    assert (final_dir / "Cu2_ts_01_pair_0_1.xyz").exists()

    raw_json = (final_dir / "final_unique_ts_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    entry = json.loads(raw_json)["unique_ts"][0]
    edge = entry["connected_edges"][0]
    assert entry["barrier_height"] is None
    assert edge["product_energy"] is None and edge["barrier_forward"] is None
    assert edge["barrier_reverse"] == pytest.approx(0.4)

    assert write_final_unique_ts([], str(tmp_path), ["Cu", "Cu"]) == []
    assert not (final_dir / "Cu2_ts_01_pair_0_1.xyz").exists()
    assert not (final_dir / "final_unique_ts_summary.json").exists()
    assert other_au2.exists()


def test_cluster_adsorbate_targeting_validation_and_default_invariance() -> None:
    from scgo.cluster_adsorbate.constraints import resolve_reference_core_atoms
    from scgo.runner_params import _validate_go_ts_param_coherence
    from scgo.system_types import validate_cluster_adsorbate_targeting
    from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs

    kw_any = coerce_ts_params_to_runner_kwargs(
        {"calculator": "EMT"}, system_type="gas_cluster_adsorbate"
    )
    assert kw_any["ts_target_mode"] == "any" and kw_any["freeze_core_geometry"] is False
    assert (
        kw_any["max_endpoint_mismatch"] == "auto"
        and kw_any.get("pair_core_rms_max") is None
    )

    kw_rep = coerce_ts_params_to_runner_kwargs(
        {"calculator": "EMT", "ts_target_mode": "adsorbate_repositioning"},
        system_type="gas_cluster_adsorbate",
    )
    assert (
        kw_rep["pair_core_rms_max"] == "auto" and kw_rep["pair_ads_hop_min"] == "auto"
    )

    kw_res = coerce_ts_params_to_runner_kwargs(
        {
            "calculator": "EMT",
            "ts_target_mode": "nanoparticle_restructuring",
            "pair_core_rms_min": 0.62,
        },
        system_type="gas_cluster_adsorbate",
    )
    assert kw_res["pair_core_rms_min"] == pytest.approx(0.62)

    for bad_kw in (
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
        with pytest.raises(
            SCGOValidationError,
            match="ts_target_mode|freeze_core_geometry|reference_core|adsorbate",
        ):
            validate_cluster_adsorbate_targeting(**bad_kw)  # type: ignore[arg-type]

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
    assert [
        sorted(int(i) for i in c.get_indices())
        for c in slab_core_ads.constraints
        if isinstance(c, FixAtoms)
    ] == [[0, 2, 3]]
    with pytest.raises(SCGOValidationError, match="exceeds"):
        attach_core_fixatoms(slab_core_ads, n_slab=5, n_core=3)

    slab = Atoms("Pt2", positions=[[0, 0, 0], [2.7, 0, 0]], pbc=[True, True, False])
    core = Atoms("Pd2", positions=[[1.0, 1.0, 2.2], [3.5, 1.0, 2.2]])
    assert (
        len(
            resolve_reference_core_atoms(
                slab + core, core_symbols=["Pd", "Pd"], slab_ref=slab
            )
        )
        == 2
    )
    assert len(resolve_reference_core_atoms(core, core_symbols=["Pd", "Pd"])) == 2
    with pytest.raises(SCGOValidationError, match="core|symbols|match"):
        resolve_reference_core_atoms(Atoms("Au2"), core_symbols=["Pd", "Pd"])


def test_select_structure_pairs_and_classify_mechanism_discriminate_hop_vs_restructure() -> (
    None
):
    """Mixed Pt5+OH pool separates adsorbate site hops from core restructuring."""
    tbp, sq = _pt5_tbp_core(), _pt5_square_pyramid_core()
    m0 = _attach_oh(tbp.copy(), tbp.positions[0] + [0, 0, 1.8])
    m1 = _attach_oh(tbp.copy(), tbp.positions[2] + [1.8, 0, 0])
    m2 = _attach_oh(sq.copy(), sq.positions[4] + [0, 0, 1.8])
    minima = [(-260.0, m0), (-259.8, m1), (-259.65, m2)]

    assert select_structure_pairs(
        minima,
        energy_gap_threshold=0.75,
        use_mic=False,
        adsorbate_aware=True,
        n_core_mobile=5,
        n_adsorbate_mobile=2,
        ts_target_mode="adsorbate_repositioning",
        max_endpoint_mismatch=0.55,
    ) == [(0, 1)]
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
    assert (0, 1) not in restruct_pairs and set(restruct_pairs).issubset(
        {(0, 2), (1, 2)}
    )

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
    for img, e_val in zip(hop_band, [-10.0, -9.6, -9.2, -9.5, -9.8], strict=True):
        img.calc = SinglePointCalculator(
            img, energy=e_val, forces=np.zeros((len(img), 3))
        )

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
    from scgo.utils.ts_runner_kwargs import resolve_ts_neb_knobs

    _finalize_neb_result(
        res,
        hop_band,
        neb_cfg=NebRunConfig.from_resolved_knobs(
            resolve_ts_neb_knobs("gas_cluster_adsorbate", {}),
            system_type="gas_cluster_adsorbate",
            n_core_mobile=5,
            n_adsorbate_mobile=2,
            ts_target_mode="nanoparticle_restructuring",
        ),
        require_first_order_saddle=False,
    )
    assert res["status"] == "failed" and res["neb_converged"] is False
    assert res["ts_mechanism"] == "adsorbate_repositioning"
    assert "nanoparticle_restructuring" in str(res["error"])


def test_finalize_neb_result_reuses_cached_ts_forces_with_fixbondlengths() -> None:
    """_finalize_neb_result skips redundant force_fn([ts_atoms]) when TS forces are cached."""
    a = Atoms(
        "Pt2OH", positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 0, 2.0], [1.2, 0, 2.97]]
    )
    a.set_constraint(FixBondLengths([(2, 3)]))
    band = [a.copy(), a.copy(), a.copy()]
    for img, e in zip(band, (-10.0, -9.2, -9.8), strict=True):
        img.calc = SinglePointCalculator(img, energy=e, forces=np.zeros((len(a), 3)))

    force_calls: list[int] = []

    def _spy_force(imgs: list[Atoms]) -> list[np.ndarray]:
        force_calls.append(len(imgs))
        return [np.zeros((len(i), 3)) for i in imgs]

    def _hess(_img: Atoms) -> np.ndarray:
        n3 = 3 * len(a)
        h = np.eye(n3)
        h[6, 6] = -1.0  # single imaginary mode on O_x
        return h

    res = make_ts_result_stub(
        "0_1", atoms=a, reactant_energy=-10.0, product_energy=-9.8
    )
    _finalize_neb_result(
        res,
        band,
        hessian_fn=_hess,
        force_fn=_spy_force,
        require_first_order_saddle=True,
    )
    assert res["status"] == "success"
    assert res["n_imaginary_modes"] == 1
    assert force_calls == []


def test_align_and_polish_frozen_core_pair_ase_calculator_fallback() -> None:
    """ASE calculator fallback in align_and_polish_frozen_core_pair pins perturbed core."""
    slab, n_s, z_top = pt_slab(size=(2, 2, 1), vacuum=6.0, orthogonal=False)
    core = Atoms("Pt2", positions=[[0.8, 0.8, z_top + 2.0], [3.3, 0.8, z_top + 2.0]])
    oh = Atoms("OH", positions=[[2.0, 0.8, z_top + 3.8], [2.0, 0.8, z_top + 4.77]])
    r_ep = slab + core + oh
    r_ep.set_constraint(FixAtoms(indices=list(range(n_s + 2))))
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
            n_adsorbate_mobile=2,
            adsorbate_fragment_lengths=[2],
            n_slab=n_s,
            neb_surface_max_lattice_shift=1,
            neb_fmax=0.5,
        ),
    )
    r_pol, p_pol = align_and_polish_frozen_core_pair(
        r_ep, p_ep, stub_cfg, relaxer=None, calculator=EMT()
    )
    np.testing.assert_allclose(
        p_pol.get_positions()[n_s : n_s + 2],
        r_pol.get_positions()[n_s : n_s + 2],
        atol=1e-8,
    )


def test_ts_resume_preserves_constraints(tmp_path: Path) -> None:
    """save_neb_result / load_completed_neb_result round-trips FixAtoms & FixBondLengths."""
    from scgo.utils.validation import extract_fixatoms_indices

    atoms = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 0, 2.0], [1.2, 0, 2.97]],
    )
    atoms.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    save_neb_result(
        make_ts_result_stub(
            "0_1",
            atoms=atoms,
            system_type="gas_cluster_adsorbate",
            use_torchsim=False,
            n_images=3,
            spring_constant=0.1,
            reactant_structure=atoms.copy(),
            product_structure=atoms.copy(),
            minima_provenance=[{"energy": -11.0}, {"energy": -11.0}],
        ),
        str(tmp_path),
        "0_1",
    )
    loaded = load_completed_neb_result(str(tmp_path), "0_1")
    assert loaded is not None
    assert loaded["neb_backend"] == "ase"
    assert extract_fixatoms_indices(loaded["transition_state"]) == {0, 1}
    assert any(
        isinstance(c, FixBondLengths) for c in loaded["transition_state"].constraints
    )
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
    assert extract_fixatoms_indices(resumed["product_structure"]) == {0, 1}


def test_checkpoint_fails_closed_on_corrupt_n_images_missing_backend_or_system_type(
    tmp_path: Path,
) -> None:
    """TS B6: load_completed_neb_result rejects n_images=0 / missing neb_backend; resume rejects missing system_type."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    save_neb_result(
        make_ts_result_stub(
            "0_1",
            atoms=atoms,
            system_type="gas_cluster",
            use_torchsim=False,
            n_images=3,
            spring_constant=0.1,
            reactant_structure=atoms.copy(),
            product_structure=atoms.copy(),
            minima_provenance=[{"energy": -1.0}, {"energy": -0.9}],
        ),
        str(tmp_path),
        "0_1",
    )
    meta_path = tmp_path / "neb_0_1_metadata.json"
    valid_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert load_completed_neb_result(tmp_path, "0_1") is not None

    # Corrupt n_images=0 fails closed.
    bad_n = dict(valid_meta, n_images=0)
    meta_path.write_text(json.dumps(bad_n), encoding="utf-8")
    assert load_completed_neb_result(tmp_path, "0_1") is None

    # Missing neb_backend fails closed.
    no_backend = {k: v for k, v in valid_meta.items() if k != "neb_backend"}
    meta_path.write_text(json.dumps(no_backend), encoding="utf-8")
    assert load_completed_neb_result(tmp_path, "0_1") is None

    # Missing system_type fails closed on resume_completed_pair.
    no_sys = {k: v for k, v in valid_meta.items() if k != "system_type"}
    meta_path.write_text(json.dumps(no_sys), encoding="utf-8")
    assert load_completed_neb_result(tmp_path, "0_1") is not None
    assert (
        resume_completed_pair(
            tmp_path,
            "0_1",
            [(-1.0, atoms.copy()), (-0.9, atoms.copy())],
            0,
            1,
            system_type="gas_cluster",
        )
        is None
    )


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

    r = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[10, 10, 10])
    p = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.35]], cell=[10, 10, 10])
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
    assert res["pair_id"] == "two_stage" and observed_climbs == [False, True]


def test_is_verified_first_order_saddle_and_unusable_band_outcomes() -> None:
    for val, expected in [
        (1, True),
        (np.int64(1), True),
        (None, False),
        (True, False),
        (0, False),
        (2, False),
        ("1", False),
    ]:
        assert is_verified_first_order_saddle({"n_imaginary_modes": val}) is expected
    assert is_verified_first_order_saddle({}) is False

    cases = [
        (
            SimpleNamespace(
                error=None, final_fmax=0.02, force_calls=10, steps_taken=5, failed=False
            ),
            (False, None, False),
        ),
        (
            SimpleNamespace(
                error=None,
                final_fmax=float("nan"),
                force_calls=4,
                steps_taken=2,
                failed=True,
            ),
            (True, "non-finite forces", False),
        ),
        (
            SimpleNamespace(
                error="Non-finite forces detected",
                final_fmax=0.1,
                force_calls=4,
                steps_taken=2,
                failed=True,
            ),
            (True, "non-finite forces", False),
        ),
        (
            SimpleNamespace(
                error="CUDA failure",
                final_fmax=None,
                force_calls=0,
                steps_taken=0,
                failed=True,
            ),
            (True, "no steps taken", True),
        ),
        (
            SimpleNamespace(
                error="model error",
                final_fmax=0.5,
                force_calls=3,
                steps_taken=1,
                failed=True,
            ),
            (True, "hard failure", True),
        ),
    ]
    out: Any
    for out, expected_tuple in cases:
        assert _is_torchsim_band_unusable(out) == expected_tuple


def test_overlay_product_core_frozen_core_gas_cluster_adsorbate() -> None:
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
    aligned_pos, _ = _overlay_product_core(
        react,
        prod_pos,
        np.asarray(react.numbers, dtype=int),
        n_slab=0,
        n_core=4,
        mic_cell=None,
        mic_pbc=None,
    )
    assert float(np.linalg.norm(aligned_pos[4] - react.positions[4])) == pytest.approx(
        6.0, abs=1e-4
    )


def test_prepare_neb_endpoints_forwards_binding_penetration_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scgo.ts_search.neb_endpoints as neb_ep

    captured: list[Any] = []
    monkeypatch.setattr(
        neb_ep,
        "validate_structure_for_system_type",
        lambda *_a, **kw: captured.append(kw["validation"]),
    )
    cfg = _gas_neb_cfg(binding_penetration_tolerance_a=0.42)
    neb_ep.prepare_neb_endpoints(
        Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]]),
        Atoms("Cu2", positions=[[0, 0, 0], [2.6, 0, 0]]),
        cfg,
    )
    assert len(captured) == 2 and all(
        p.binding_penetration_tolerance_a == pytest.approx(0.42) for p in captured
    )


def test_interpolate_path_merges_overlapping_rigid_mob_tags_and_caps_scaffold_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scgo.ts_search.neb_interpolation as interp_mod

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
    assert len(independent_distance_pairs_for_fragment(pts6, 0)) == 12

    captured_tags: list[np.ndarray] = []

    def _capture_project(pos: np.ndarray, *_a: Any, **kw: Any) -> np.ndarray:
        captured_tags.append(np.asarray(kw["tags"], dtype=int).copy())
        return pos

    monkeypatch.setattr(
        interp_mod,
        "project_steric_and_connectivity",
        _capture_project,
    )
    monkeypatch.setattr(
        interp_mod,
        "_mobile_pair_distances_with_radii",
        lambda *_a, **_k: (np.array([0.1]), np.array([1.0]), np.array([1.0])),
    )
    r = Atoms("Pt2OH", positions=[[0, 0, 0], [2.6, 0, 0], [2.6, 0, 2], [2.6, 0, 3]])
    p = Atoms("Pt2OH", positions=[[0, 0, 0], [2.6, 0, 0], [2.6, 2, 0], [2.6, 3, 0]])
    for img in (r, p):
        img.set_constraint(FixBondLengths([(1, 2), (2, 3)]))

    interp_mod.interpolate_path(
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


def test_find_transition_state_torchsim_routes_through_build_torchsim_relaxer(
    tmp_path: Path,
    h2_reactant: Atoms,
    h2_product: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scgo.ts_search import transition_state as ts_mod

    stub_calc: Any = object()
    built_calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(ts_mod, "require_torchsim", lambda: None)

    def _capture_build_relaxer(calc: Any, **kw: Any) -> StubNebRelaxer:
        built_calls.append((calc, kw))
        return StubNebRelaxer()

    monkeypatch.setattr(
        ts_mod,
        "build_torchsim_relaxer",
        _capture_build_relaxer,
    )
    monkeypatch.setattr(
        ts_mod,
        "build_ts_torchsim_relaxer",
        lambda **_k: (_ for _ in ()).throw(
            AssertionError("must route through build_torchsim_relaxer")
        ),
    )
    find_transition_state(
        h2_reactant,
        h2_product,
        calculator=stub_calc,
        output_dir=str(tmp_path),
        pair_id="ts_route",
        n_images=3,
        fmax=0.1,
        neb_steps=5,
        verbosity=0,
        use_torchsim=True,
        relaxer=None,
        torchsim_params=None,
    )
    assert len(built_calls) == 1 and built_calls[0][0] is stub_calc
    assert built_calls[0][1]["fmax"] == pytest.approx(0.1)
    assert built_calls[0][1]["max_steps"] == 5


def test_independent_distance_pairs_collinear_and_planar_rigidity_in_idpp() -> None:
    """Collinear (CO2, C2H2) and planar (H2CO=5, C6=9) adsorbates stay rigid without SHAKE singularity."""
    from scgo.system_types import AdsorbateDefinition

    rng = np.random.default_rng(7)
    cases = [
        (
            "CO2",
            Atoms(
                "CO2", positions=[[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]]
            ),
            2,
        ),
        (
            "H2O",
            Atoms(
                "OH2",
                positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]],
            ),
            3,
        ),
        (
            "H2CO",
            Atoms(
                "COH2",
                positions=[
                    [0.0, 0.0, 0.0],
                    [1.21, 0.0, 0.0],
                    [-0.58, 0.94, 0.0],
                    [-0.58, -0.94, 0.0],
                ],
            ),
            5,
        ),
        (
            "C2H2",
            Atoms(
                "C2H2",
                positions=[
                    [0.0, 0.0, 0.0],
                    [1.20, 0.0, 0.0],
                    [-1.06, 0.0, 0.0],
                    [2.26, 0.0, 0.0],
                ],
            ),
            3,
        ),
        (
            "NH3",
            Atoms(
                "NH3",
                positions=[
                    [0.0, 0.0, 0.38],
                    [0.94, 0.0, 0.0],
                    [-0.47, 0.81, 0.0],
                    [-0.47, -0.81, 0.0],
                ],
            ),
            6,
        ),
    ]
    for _label, mol, expected_edges in cases:
        edges = independent_distance_pairs_for_fragment(mol.get_positions(), 0)
        assert len(edges) == expected_edges
        constrained = mol.copy()
        constrained.set_constraint(FixBondLengths(edges))
        perturbed = constrained.get_positions() + rng.normal(
            scale=0.05, size=constrained.get_positions().shape
        )
        # Must converge cleanly without raising RuntimeError("Did not converge").
        constrained.set_positions(perturbed)

    # Periodic wrapped CO2 unwraps cleanly via compute_adsorbate_internal_bond_pairs.
    co2_pbc = Atoms(
        "CO2",
        positions=[[0.2, 5.0, 5.0], [1.36, 5.0, 5.0], [9.04, 5.0, 5.0]],
        cell=[10.0, 10.0, 15.0],
        pbc=[True, True, False],
    )
    co2_pairs = compute_adsorbate_internal_bond_pairs(
        co2_pbc,
        n_slab=0,
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=["C", "O", "O"],
            adsorbate_fragment_lengths=[3],
        ),
    )
    assert len(co2_pairs) == 2

    # Planar C6 ring has 2*6 - 3 = 9 independent distance pairs with full Jacobian rank.
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring_pos = np.column_stack(
        [1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)]
    )
    ring_edges = independent_distance_pairs_for_fragment(ring_pos, 0)
    assert len(ring_edges) == 9
    jac = np.zeros((len(ring_edges), 18), dtype=float)
    for row_i, (u, v) in enumerate(ring_edges):
        d = ring_pos[v] - ring_pos[u]
        jac[row_i, 3 * u : 3 * u + 3] = -d
        jac[row_i, 3 * v : 3 * v + 3] = d
    assert np.linalg.matrix_rank(jac) == 9

    # IDPP interpolation of planar H2CO on Pt2 preserves all 5 independent pairs.
    h2co_pos = np.array(
        [
            [0.0, 0.0, 2.2],
            [1.21, 0.0, 2.2],
            [-0.58, 0.94, 2.2],
            [-0.58, -0.94, 2.2],
        ],
        dtype=float,
    )
    r_h2co = Atoms(
        "Pt2COH2",
        positions=np.vstack([[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]], h2co_pos]),
        cell=[15.0, 15.0, 15.0],
    )
    p_h2co = Atoms(
        "Pt2COH2",
        positions=np.vstack(
            [
                [[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]],
                h2co_pos + np.array([2.6, 0.0, 0.0]),
            ]
        ),
        cell=[15.0, 15.0, 15.0],
    )
    h2co_pairs = independent_distance_pairs_for_fragment(h2co_pos, 2)
    assert len(h2co_pairs) == 5
    band = interpolate_path(
        r_h2co,
        p_h2co,
        n_images=3,
        method="idpp",
        align_endpoints=False,
        n_core_mobile=2,
        n_adsorbate_mobile=4,
        adsorbate_fragment_lengths=[4],
    )
    for img in band[1:-1]:
        for u, v in h2co_pairs:
            assert img.get_distance(u, v) == pytest.approx(
                r_h2co.get_distance(u, v), abs=1e-3
            )


def test_interpolate_path_pin_core_fixes_small_core_drift() -> None:
    """TS B2: pin_core keeps core atoms fixed when core drift is 5e-5 A (1e-8 < diff <= 1e-4)."""
    r = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 1.9], [0.0, 0.0, 2.87]],
        cell=[15.0, 15.0, 15.0],
    )
    p = Atoms(
        "Pt2OH",
        positions=[
            [5e-5, 0.0, 0.0],
            [2.5 + 5e-5, 0.0, 0.0],
            [2.5, 0.0, 1.9],
            [2.5, 0.0, 2.87],
        ],
        cell=[15.0, 15.0, 15.0],
    )
    p.info["key_value_pairs"] = {"potential_energy": -10.0}
    band = interpolate_path(
        r,
        p,
        n_images=3,
        method="idpp",
        align_endpoints=False,
        n_core_mobile=2,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        freeze_core_geometry=True,
    )
    ref_core = r.get_positions()[:2]
    for img in band:
        np.testing.assert_allclose(img.get_positions()[:2], ref_core, atol=1e-12)
    # Drift <= FROZEN_CORE_SNAP_TOL_A (1e-4 A) preserves cached product energy tag.
    assert band[-1].info["key_value_pairs"]["potential_energy"] == pytest.approx(-10.0)


def test_interpolate_path_perturb_sigma_preserves_fixbondlengths() -> None:
    """Non-zero perturb_sigma shifts FixBondLengths components rigidly without stretching bonds."""
    r = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 0.0, 2.78]],
        cell=[15, 15, 15],
    )
    p = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 0.0, 1.8], [2.5, 0.0, 2.78]],
        cell=[15, 15, 15],
    )
    for ep in (r, p):
        ep.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    ref_dist = float(r.get_distance(2, 3))
    imgs = interpolate_path(
        r,
        p,
        n_images=3,
        method="linear",
        align_endpoints=False,
        perturb_sigma=0.2,
        rng=np.random.default_rng(123),
    )
    linear_mid = 0.5 * (r.positions[2:] + p.positions[2:])
    assert not np.allclose(imgs[2].positions[2:], linear_mid, atol=1e-4)
    for img in imgs[1:-1]:
        np.testing.assert_allclose(img.positions[:2], r.positions[:2], atol=1e-12)
        assert float(img.get_distance(2, 3)) == pytest.approx(ref_dist, abs=1e-12)


def test_find_transition_state_system_type_none_preserves_mechanism_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit system_type=None must not be overwritten with 'gas_cluster' in neb_execution."""
    from scgo.ts_search import neb_execution as exec_mod

    seen_system_types: list[Any] = []
    orig_finalize = exec_mod._finalize_neb_result

    def _spy_finalize(*args: Any, **kwargs: Any) -> Any:
        seen_system_types.append(kwargs.get("system_type"))
        return orig_finalize(*args, **kwargs)

    monkeypatch.setattr(exec_mod, "_finalize_neb_result", _spy_finalize)

    r = Atoms(
        "Pt2H",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [0.0, 0.0, 1.6]],
        cell=[15, 15, 15],
    )
    p = Atoms(
        "Pt2H",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [2.6, 0.0, 1.6]],
        cell=[15, 15, 15],
    )
    r.calc = EMT()
    p.calc = EMT()
    res = find_transition_state(
        r,
        p,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="none_sys_mech",
        n_images=3,
        neb_steps=5,
        fmax=1.0,
        verbosity=0,
        system_type=None,
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        ts_target_mode="adsorbate_repositioning",
        require_first_order_saddle=False,
        min_saddle_prominence=None,
        max_endpoint_mismatch=None,
        neb_max_spurious_barrier=None,
    )
    assert seen_system_types == [None]
    assert res["ts_mechanism"] == "adsorbate_repositioning"


def test_find_transition_state_direct_freeze_core_polishes_and_handles_force_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct find_transition_state polishes frozen-core product, detaches calcs, handles RuntimeError."""
    from scgo.ts_search import neb_interpolation as interp_mod
    from scgo.ts_search import transition_state as ts_mod
    from scgo.ts_search.neb_checkpoint import UnexpectedPairErrorTracker

    r = Atoms(
        "Pt2H",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 1.6]],
        cell=[15, 15, 15],
    )
    p = Atoms(
        "Pt2H",
        positions=[[0.0, 0.0, 0.0], [2.8, 0.0, 0.0], [2.8, 0.0, 1.6]],
        cell=[15, 15, 15],
    )
    r.calc = EMT()
    p.calc = EMT()

    polish_calls: list[bool] = []
    real_polish = interp_mod.align_and_polish_frozen_core_pair

    def _spy_polish(
        react_ep: Atoms, prod_ep: Atoms, cfg: Any, **kw: Any
    ) -> tuple[Atoms, Atoms]:
        polish_calls.append(True)
        return real_polish(react_ep, prod_ep, cfg, **kw)

    monkeypatch.setattr(interp_mod, "align_and_polish_frozen_core_pair", _spy_polish)

    res = find_transition_state(
        r,
        p,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="direct_freeze",
        n_images=3,
        neb_steps=3,
        fmax=1.0,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        freeze_core_geometry=True,
        require_first_order_saddle=False,
        min_saddle_prominence=None,
        max_endpoint_mismatch=None,
        neb_max_spurious_barrier=None,
    )
    assert polish_calls == [True]
    assert isinstance(res["product_energy"], float)
    assert np.isfinite(res["product_energy"])

    # RuntimeError during final neb.get_forces() preserves steps_taken and timings_s.
    from ase.optimize import FIRE

    orig_get_forces = ts_mod._ConstrainedNEB.get_forces
    orig_fire_run = FIRE.run
    state = {"after_opt": False}

    def _track_fire_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return orig_fire_run(self, *args, **kwargs)
        finally:
            if isinstance(self.atoms, ts_mod._ConstrainedNEB):
                state["after_opt"] = True

    def _fail_final_forces(self: Any, *args: Any, **kwargs: Any) -> Any:
        if state["after_opt"]:
            raise RuntimeError("FixBondLengths did not converge")
        return orig_get_forces(self, *args, **kwargs)

    monkeypatch.setattr(FIRE, "run", _track_fire_run)
    monkeypatch.setattr(ts_mod._ConstrainedNEB, "get_forces", _fail_final_forces)
    tracker = UnexpectedPairErrorTracker()
    err_res = find_transition_state(
        r,
        p,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="final_f_err",
        n_images=3,
        neb_steps=2,
        fmax=1e-6,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        require_first_order_saddle=False,
        min_saddle_prominence=None,
        max_endpoint_mismatch=None,
        neb_max_spurious_barrier=None,
        error_tracker=tracker,
    )
    assert err_res["status"] == "failed"
    assert "FixBondLengths did not converge" in str(err_res["error"])
    assert err_res["steps_taken"] >= 1
    assert "timings_s" in err_res
    assert tracker.count >= 1

    # Unexpected error in outer catch detaches calculators from result structures.
    def _explode_after_attach(result: dict[str, Any], *_a: Any, **_k: Any) -> None:
        ts_img = r.copy()
        ts_img.calc = EMT()
        result["transition_state"] = ts_img
        raise RuntimeError("unexpected outer boom")

    monkeypatch.setattr(FIRE, "run", orig_fire_run)
    monkeypatch.setattr(ts_mod, "finalize_neb_band_result", _explode_after_attach)
    monkeypatch.setattr(ts_mod._ConstrainedNEB, "get_forces", orig_get_forces)
    det_res = find_transition_state(
        r,
        p,
        calculator=EMT(),
        output_dir=str(tmp_path),
        pair_id="detach_err",
        n_images=3,
        neb_steps=2,
        fmax=1.0,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        require_first_order_saddle=False,
        min_saddle_prominence=None,
        max_endpoint_mismatch=None,
        neb_max_spurious_barrier=None,
    )
    assert det_res["status"] == "failed"
    assert det_res["transition_state"].calc is None
