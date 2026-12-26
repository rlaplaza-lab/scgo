"""Surface-NEB helpers: moiety unwrap, symmetry copies, fidelity."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.mep import NEB

from scgo.constants import DEFAULT_NEB_TANGENT_METHOD
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.ts_search import neb_surface as ns
from scgo.ts_search.neb_alignment import _align_product_surface_pbc
from scgo.ts_search.neb_finalize import _finalize_neb_result
from scgo.ts_search.neb_interpolation import (
    _forces_from_relaxer,
    interpolate_path,
)
from scgo.ts_search.neb_surface import (
    apply_inplane_symmetry,
    bond_set,
    classify_band,
    consistent_product_positions,
    constrained_vibrational_spectrum,
    displaced_mobile_images,
    finite_difference_hessian,
    inplane_symmetry_operations,
    symmetry_anchor_center,
)
from scgo.ts_search.transition_state import find_transition_state
from scgo.utils.geometry_math import rotation_matrix_axis_angle


def _oh_on_slab_split_by_mic():
    """O–H dimer where product H is shifted by 0.4 cell (MIC path stretches the bond)."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    n_slab = len(slab)
    ox = 0.5
    cellx = float(slab.cell[0, 0])
    a = slab.copy() + Atoms(
        "OH",
        positions=[[ox, 0.5, z0], [ox + 1.0, 0.5, z0]],
    )
    b = slab.copy() + Atoms(
        "OH",
        positions=[[ox, 0.5, z0], [ox + 1.0 + 0.4 * cellx, 0.5, z0]],
    )
    return a, b, n_slab


# --- Moieties -----------------------------------------------------------------


def test_consistent_product_positions_unwraps_split_dimer():
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    n_slab = len(slab)
    ox = 0.5
    a = slab.copy() + Atoms(
        "OH",
        positions=[[ox, 0.5, z0], [ox + 1.0, 0.5, z0]],
    )
    b = slab.copy() + Atoms(
        "OH",
        positions=[[ox, 0.5, z0], [ox + 1.0 + slab.cell[0, 0], 0.5, z0]],
    )
    unwrapped = consistent_product_positions(a, b.get_positions(), n_slab=n_slab)
    oh = float(np.linalg.norm(unwrapped[-1] - unwrapped[-2]))
    assert abs(oh - 1.0) < 0.05
    mid = 0.5 * (a.get_positions() + unwrapped)
    mid_oh = float(np.linalg.norm(mid[-1] - mid[-2]))
    assert abs(mid_oh - 1.0) < 0.05


def test_per_atom_mic_interpolate_splits_dimer_bond():
    a, b, _n_slab = _oh_on_slab_split_by_mic()
    images = [a.copy(), a.copy(), b.copy()]
    neb = NEB(images, method=DEFAULT_NEB_TANGENT_METHOD)
    neb.interpolate(method="linear", mic=True, apply_constraint=False)
    mid = neb.images[1]
    mid_oh = float(mid.get_distance(-2, -1, mic=False))
    assert mid_oh > 2.0


def test_interpolate_path_keeps_intact_oh_after_idpp():
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    n_slab = len(slab)
    ox = 0.5
    a = slab.copy() + Atoms(
        "OH",
        positions=[[ox, 0.5, z0], [ox + 1.0, 0.5, z0]],
    )
    b = slab.copy() + Atoms(
        "OH",
        positions=[[ox, 0.5, z0], [ox + 1.0 + slab.cell[0, 0], 0.5, z0]],
    )
    images = interpolate_path(
        a,
        b,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        system_type="surface_cluster_adsorbate",
    )
    for img in images:
        d = float(img.get_distance(-2, -1, mic=True))
        assert abs(d - 1.0) < 0.15
        assert np.isfinite(d)


def test_consistent_product_positions_noop_for_gas_h2():
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], pbc=False)
    prod = h2.get_positions().copy()
    prod[1, 0] += 0.1
    out = consistent_product_positions(h2, prod, n_slab=0)
    np.testing.assert_allclose(out, prod)


def test_integer_winding_distinguishes_finite_ring_from_periodic_sheet():
    """Integer fractional winding separates finite rings from percolating periodic networks."""
    from scgo.ts_search.neb_surface import _component_is_periodic

    cell = np.diag([4.0, 4.0, 12.0])
    pbc = np.array([True, True, False])
    # Finite 4-atom ring crossing x=4.0 boundary and returning -> net winding (0, 0, 0).
    ring_pos = np.array(
        [
            [3.6, 1.0, 6.0],
            [0.6, 1.0, 6.0],
            [0.6, 2.0, 6.0],
            [3.6, 2.0, 6.0],
        ],
        dtype=float,
    )
    ring_adj = {0: [1, 3], 1: [0, 2], 2: [1, 3], 3: [2, 0]}
    assert _component_is_periodic(ring_pos, [0, 1, 2, 3], ring_adj, cell, pbc) is False

    # 3-atom chain wrapping completely around x=[0, 4) -> net winding (+1, 0, 0).
    chain_pos = np.array(
        [
            [0.2, 1.0, 6.0],
            [1.5, 1.0, 6.0],
            [2.8, 1.0, 6.0],
        ],
        dtype=float,
    )
    chain_adj = {0: [1, 2], 1: [0, 2], 2: [1, 0]}
    assert _component_is_periodic(chain_pos, [0, 1, 2], chain_adj, cell, pbc) is True


def test_interpolate_path_keeps_mic_after_tiny_moiety_polish():
    """Tiny consistent_product polish must not flip interpolate_mic off."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    n_slab = len(slab)
    # Compact dimer that stays bonded under MIC (no half-cell jump).
    a = slab.copy() + Atoms(
        "OH",
        positions=[[0.5, 0.5, z0], [1.5, 0.5, z0]],
    )
    b = slab.copy() + Atoms(
        "OH",
        positions=[[1.2, 0.8, z0], [2.2, 0.8, z0]],
    )
    images = interpolate_path(
        a,
        b,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        system_type="surface_cluster",
    )
    # If mic were wrongly disabled, mid-image OH can still look fine for this
    # short hop; assert the band did not record a half-cell unwrap flag.
    assert images[-1].info.get("scgo_moiety_breaks_mic") is not True


# --- Symmetry -----------------------------------------------------------------


def _inplane_point_group_rotations(atoms: Atoms, *, n_slab: int) -> list[np.ndarray]:
    return [
        rot
        for rot, tau in inplane_symmetry_operations(atoms, n_slab=n_slab)
        if float(np.linalg.norm(tau)) <= 1e-6
    ]


def _rot_z(angle_deg: float) -> np.ndarray:
    return rotation_matrix_axis_angle(
        np.array([0.0, 0.0, 1.0], dtype=float), float(np.deg2rad(angle_deg))
    )


def test_hexagonal_symmetry_recovers_120_deg_dimer():
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=False)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    mats = _inplane_point_group_rotations(slab, n_slab=n_slab)
    assert len(mats) > 1

    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    a = slab.copy() + Atoms(
        "PtPt",
        positions=[[1.0, 1.0, z0], [2.5, 1.0, z0]],
    )
    center = symmetry_anchor_center(a, n_slab=n_slab)
    assert center is not None
    rot120 = mats[2] if len(mats) > 2 else mats[1]
    mobile_mask = np.zeros(len(a), dtype=bool)
    mobile_mask[n_slab:] = True
    anchor_mask = np.zeros(len(a), dtype=bool)
    anchor_mask[:n_slab] = True
    prod_pos = apply_inplane_symmetry(
        a.get_positions(),
        rot120,
        center=center,
        mobile_mask=mobile_mask,
        anchor_mask=anchor_mask,
        ref_pos=a.get_positions(),
    )
    aligned, used = _align_product_surface_pbc(
        a,
        prod_pos,
        n_slab=n_slab,
        allow_symmetry_copies=True,
    )
    disp = np.linalg.norm(aligned[n_slab:] - a.get_positions()[n_slab:], axis=1)
    assert float(np.max(disp)) < 0.05
    assert used is True

    aligned_off, used_off = _align_product_surface_pbc(
        a,
        prod_pos,
        n_slab=n_slab,
        allow_symmetry_copies=False,
    )
    disp_off = np.linalg.norm(aligned_off[n_slab:] - a.get_positions()[n_slab:], axis=1)
    assert float(np.max(disp_off)) > 0.5
    assert used_off is False


def test_square_monolayer_90_deg_symmetry():
    cell = 2.8
    slab = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [cell, 0.0, 0.0],
            [0.0, cell, 0.0],
            [cell, cell, 0.0],
        ],
        cell=[cell, cell, 12.0],
        pbc=[True, True, False],
    )
    n_slab = len(slab)
    mats = _inplane_point_group_rotations(slab, n_slab=n_slab)
    assert len(mats) > 1

    z0 = 2.0
    a = slab.copy() + Atoms(
        "PtPt",
        positions=[[0.7, 0.7, z0], [1.5, 0.7, z0]],
    )
    center = symmetry_anchor_center(a, n_slab=n_slab)
    assert center is not None
    rot90 = None
    for m in mats[1:]:
        if abs(float(m[0, 1]) + 1.0) < 0.1 and abs(float(m[1, 0]) - 1.0) < 0.1:
            rot90 = m
            break
    assert rot90 is not None
    mobile_mask = np.zeros(len(a), dtype=bool)
    mobile_mask[n_slab:] = True
    anchor_mask = np.zeros(len(a), dtype=bool)
    anchor_mask[:n_slab] = True
    prod_pos = apply_inplane_symmetry(
        a.get_positions(),
        rot90,
        center=center,
        mobile_mask=mobile_mask,
        anchor_mask=anchor_mask,
        ref_pos=a.get_positions(),
    )
    aligned, used = _align_product_surface_pbc(
        a,
        prod_pos,
        n_slab=n_slab,
        allow_symmetry_copies=True,
    )
    disp = np.linalg.norm(aligned[n_slab:] - a.get_positions()[n_slab:], axis=1)
    assert float(np.max(disp)) < 0.05
    assert used is True


def test_broken_slab_symmetry_falls_back_to_identity():
    # Asymmetric in-plane lattice: orthogonal angle but no C2 map.
    slab = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [3.0, 0, 0], [0.4, 4.5, 0], [2.2, 3.8, 0]],
        cell=[3.0, 4.5, 12.0],
        pbc=[True, True, False],
    )
    n_slab = len(slab)
    mats = _inplane_point_group_rotations(slab, n_slab=n_slab)
    assert len(mats) == 1
    z0 = 2.0
    a = slab.copy() + Atoms("Pt", positions=[[0.5, 0.5, z0]])
    b_pos = a.get_positions().copy()
    b_pos[-1, 0] += 0.3
    on, _ = _align_product_surface_pbc(
        a, b_pos, n_slab=n_slab, allow_symmetry_copies=True
    )
    off, _ = _align_product_surface_pbc(
        a, b_pos, n_slab=n_slab, allow_symmetry_copies=False
    )
    np.testing.assert_allclose(on, off, atol=1e-8)


def test_orthogonal_fcc111_proposes_c2():
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    mats = _inplane_point_group_rotations(slab, n_slab=n_slab)
    assert len(mats) == 2  # identity + C2

    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    a = slab.copy() + Atoms(
        "PtPt",
        positions=[[1.0, 1.0, z0], [2.5, 1.0, z0]],
    )
    center = symmetry_anchor_center(a, n_slab=n_slab)
    assert center is not None
    mobile_mask = np.zeros(len(a), dtype=bool)
    mobile_mask[n_slab:] = True
    anchor_mask = np.zeros(len(a), dtype=bool)
    anchor_mask[:n_slab] = True
    prod_pos = apply_inplane_symmetry(
        a.get_positions(),
        mats[1],
        center=center,
        mobile_mask=mobile_mask,
        anchor_mask=anchor_mask,
        ref_pos=a.get_positions(),
    )
    aligned, used = _align_product_surface_pbc(
        a,
        prod_pos,
        n_slab=n_slab,
        allow_symmetry_copies=True,
    )
    disp = np.linalg.norm(aligned[n_slab:] - a.get_positions()[n_slab:], axis=1)
    assert float(np.max(disp)) < 0.05
    assert used is True


def test_hex_symmetry_matrices_exclude_reflections():
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=False)
    slab.pbc = [True, True, False]
    mats = _inplane_point_group_rotations(slab, n_slab=len(slab))
    assert len(mats) > 1
    for m in mats:
        assert abs(float(np.linalg.det(m)) - 1.0) < 1e-8


def test_find_transition_state_symmetry_drift_skips(monkeypatch, tmp_path) -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=False)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.5, 0.5, z0]])
    a.calc = EMT()
    e_ref = float(a.get_potential_energy())
    b = slab.copy() + Atoms("Pt", positions=[[1.2, 0.8, z0]])
    b.calc = EMT()
    set_tags(a, potential_energy=e_ref)
    set_tags(b, potential_energy=float(b.get_potential_energy()))

    seen: list[bool] = []
    orig = interpolate_path

    def _spy(*args, **kwargs):
        imgs = orig(*args, **kwargs)
        seen.append(bool(kwargs.get("allow_symmetry_copies", True)))
        if kwargs.get("allow_symmetry_copies", True):
            imgs[-1].info["scgo_symmetry_copy"] = True
        return imgs

    def _reject(*_args, **_kwargs):
        raise SCGOValidationError("symmetry copy drifted")

    monkeypatch.setattr("scgo.ts_search.transition_state.interpolate_path", _spy)
    monkeypatch.setattr(
        "scgo.ts_search.neb_execution.ensure_symmetry_copy_energy",
        _reject,
    )

    result = find_transition_state(
        a,
        b,
        calculator=EMT(),
        output_dir=str(tmp_path / "sym"),
        pair_id="sym_retry",
        n_images=1,
        fmax=5.0,
        neb_steps=2,
        verbosity=0,
        n_slab=n_slab,
        neb_interpolation_mic=True,
        system_type="surface_cluster",
    )
    assert seen == [True]
    assert result["status"] == "skipped"


def test_parallel_neb_symmetry_veto_without_mismatch_screen(tmp_path):
    """Symmetry drift is rejected even when max_endpoint_mismatch is None."""
    from unittest.mock import patch

    from scgo.ts_search.parallel_neb import run_parallel_neb_search
    from tests.ts_search.neb_fixtures import StubNebRelaxer, _gas_neb_cfg

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=False)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.5, 0.5, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[1.2, 0.8, z0]])
    set_tags(a, potential_energy=0.0)
    set_tags(b, potential_energy=0.05)

    cfg = _gas_neb_cfg(
        system_type="surface_cluster",
        neb_n_images=1,
        neb_fmax=5.0,
        neb_align_endpoints=True,
        neb_interpolation_mic=True,
        n_slab=n_slab,
        allow_cluster_fragmentation=True,
        neb_prescreen_clash_distance=0.7,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
    )

    def _fake_interpolate(a1, a2, **_kwargs):
        imgs = [a1.copy(), a2.copy()]
        imgs[-1].info["scgo_symmetry_copy"] = True
        return imgs

    with (
        patch(
            "scgo.ts_search.neb_interpolation.prepare_neb_endpoints",
            side_effect=lambda x, y, _cfg: (x.copy(), y.copy()),
        ),
        patch(
            "scgo.ts_search.parallel_neb.interpolate_path",
            side_effect=_fake_interpolate,
        ),
        patch("scgo.ts_search.parallel_neb.validate_initial_neb_path"),
        patch("scgo.ts_search.neb_execution.save_neb_result"),
    ):
        results, _meta = run_parallel_neb_search(
            [(0, 1)],
            [(0.0, a), (0.05, b)],
            neb_cfg=cfg,
            run_dir=tmp_path / "par_sym",
            rng=None,
            verbosity=0,
            relaxer=StubNebRelaxer(sp_energy=0.5),  # drifted vs GO product 0.05 eV
        )

    assert len(results) == 1
    assert results[0]["status"] == "skipped"
    assert "symmetry copy" in str(results[0].get("error", "")).lower()


# --- Fidelity & Hessian -------------------------------------------------------


# --- Fidelity -----------------------------------------------------------------


def test_bond_set_mobile_only():
    dimer = Atoms("Pt2", positions=[[0, 0, 0], [2.4, 0, 0]], pbc=False)
    assert (0, 1) in bond_set(dimer, n_slab=0)
    far = Atoms("Pt2", positions=[[0, 0, 0], [5.0, 0, 0]], pbc=False)
    assert (0, 1) not in bond_set(far, n_slab=0)
    # Slab atom bonded to mobile is excluded.
    trio = Atoms(
        "Pt3",
        positions=[[0, 0, 0], [2.4, 0, 0], [4.8, 0, 0]],
        pbc=False,
    )
    bs = bond_set(trio, n_slab=1)
    assert all(i >= 1 and j >= 1 for i, j in bs)


def _synthetic_band_labels():
    """Seven images: R,R,T,T,T,P,P with distinct bond graphs via distances."""
    # Reactant: only (0,1) bonded. Product: only (1,2). Transition: none.
    positions = [
        [[0, 0, 0], [2.4, 0, 0], [10.0, 0, 0]],  # R
        [[0, 0, 0], [2.4, 0, 0], [10.0, 0, 0]],  # R
        [[0, 0, 0], [5.0, 0, 0], [10.0, 0, 0]],  # T
        [[0, 0, 0], [5.0, 0, 0], [10.0, 0, 0]],  # T
        [[0, 0, 0], [5.0, 0, 0], [10.0, 0, 0]],  # T
        [[0, 0, 0], [7.6, 0, 0], [10.0, 0, 0]],  # P (1-2 at 2.4)
        [[0, 0, 0], [7.6, 0, 0], [10.0, 0, 0]],  # P
    ]
    images = [Atoms("Pt3", positions=p, cell=[20, 20, 20], pbc=True) for p in positions]
    return images


def test_classify_band_unimodal_success():
    images = _synthetic_band_labels()
    energies = [0.0, 0.1, 0.5, 1.0, 0.6, 0.2, 0.0]
    single, at_bond = classify_band(images, energies, n_slab=0)
    assert single is True
    assert at_bond is True


def test_classify_band_local_min_fails_single_step():
    images = _synthetic_band_labels()
    energies = [0.0, 0.1, 0.8, 0.3, 0.9, 0.2, 0.0]
    single, at_bond = classify_band(images, energies, n_slab=0)
    assert single is False
    assert at_bond is True


def test_classify_band_max_on_reactant_like():
    images = _synthetic_band_labels()
    energies = [1.0, 0.9, 0.5, 0.4, 0.3, 0.2, 0.0]
    single, at_bond = classify_band(images, energies, n_slab=0)
    assert at_bond is False
    assert single is False


def test_classify_band_identical_endpoints():
    images = [Atoms("Pt2", positions=[[0, 0, 0], [2.4, 0, 0]]) for _ in range(4)]
    energies = [0.0, 0.5, 0.5, 0.0]
    assert classify_band(images, energies, n_slab=0) == (None, None)


def test_classify_band_no_transition_images():
    r = Atoms("Pt3", positions=[[0, 0, 0], [2.4, 0, 0], [10.0, 0, 0]])
    p = Atoms("Pt3", positions=[[0, 0, 0], [7.6, 0, 0], [10.0, 0, 0]])
    images = [r, r.copy(), p.copy(), p.copy()]
    energies = [0.0, 0.1, 0.2, 0.0]
    single, at_bond = classify_band(images, energies, n_slab=0)
    assert single is False
    assert at_bond is False


def test_finalize_writes_fidelity_without_clearing_status():
    images = [
        Atoms("Pt2", positions=[[0, 0, 0], [2.4, 0, 0]]),
        Atoms("Pt2", positions=[[0, 0, 0], [3.2, 0, 0]]),
        Atoms("Pt2", positions=[[0, 0, 0], [3.5, 0, 0]]),
        Atoms("Pt2", positions=[[0, 0, 0], [5.0, 0, 0]]),
    ]
    for e, img in zip([0.0, 0.5, 1.0, 0.1], images, strict=True):
        img.calc = SinglePointCalculator(img, energy=e, forces=np.zeros((2, 3)))
    result = {
        "pair_id": "fid",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.1,
        "status": "failed",
    }
    _finalize_neb_result(result, images, n_slab=0)
    assert "fidelity_single_step" in result
    assert "fidelity_energy_at_bond_change" in result
    assert result["status"] == "success"
    assert result["neb_converged"] is True


def test_signed_frequencies_cutoff_in_constrained_spectrum():
    from ase import units

    s = ns._HBAR_TO_ENERGY
    invcm = units.invcm
    e100 = 1j * 100.0 * invcm
    e10 = 1j * 10.0 * invcm
    o100 = complex(e100 / s) ** 2
    o10 = complex(e10 / s) ** 2
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    m = float(atoms.get_masses()[0])
    h = np.diag([o100.real * m, o10.real * m, 1.0 * m])
    spec = constrained_vibrational_spectrum(atoms, h, n_slab=0)
    assert spec["n_imaginary_modes"] == 1


def test_displaced_mobile_images_shape():
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.4, 0, 0]])
    imgs = displaced_mobile_images(atoms, n_slab=1, delta=0.01)
    assert len(imgs) == 6
    base = atoms.get_positions()
    for img in imgs:
        d = img.get_positions() - base
        assert np.allclose(d[0], 0.0)
        assert abs(float(np.linalg.norm(d[1])) - 0.01) < 1e-12


def test_imaginary_modes_from_negative_curvature_force_fn():
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    # F = +c * x  (negative curvature). All 3 Cartesian modes are imaginary.
    c = 50.0

    def force_fn(displaced: list[Atoms]) -> list[np.ndarray]:
        out = []
        for img in displaced:
            x = img.get_positions()
            out.append(c * x)
        return out

    h_im = finite_difference_hessian(atoms, force_fn, n_slab=0)
    n_im = constrained_vibrational_spectrum(atoms, h_im, n_slab=0)["n_imaginary_modes"]
    assert n_im == 3

    images = [atoms.copy() for _ in range(3)]
    for e, img in zip([0.0, 1.0, 0.0], images, strict=True):
        img.calc = SinglePointCalculator(img, energy=e, forces=np.zeros((1, 3)))
    result = {
        "pair_id": "im",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.0,
    }
    _finalize_neb_result(
        result,
        images,
        n_slab=0,
        force_fn=force_fn,
    )
    # 3 imaginary modes (higher-order saddle) must be rejected by default.
    assert result["status"] == "failed"
    assert result["neb_converged"] is False
    assert result["n_imaginary_modes"] == 3

    # Opting out of first-order saddle gating preserves success while recording count.
    result_opt_out = {
        "pair_id": "im_opt_out",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.0,
    }
    _finalize_neb_result(
        result_opt_out,
        images,
        n_slab=0,
        force_fn=force_fn,
        require_first_order_saddle=False,
    )
    assert result_opt_out["status"] == "success"
    assert result_opt_out["n_imaginary_modes"] == 3

    def boom(_imgs):
        raise RuntimeError("no hessian")

    result2 = {
        "pair_id": "im2",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.0,
    }
    _finalize_neb_result(result2, images, n_slab=0, force_fn=boom)
    assert result2["status"] == "failed"
    assert result2["n_imaginary_modes"] is None
    assert result2["saddle_verified"] is False
    assert "could not be verified" in (result2.get("error") or "")

    # Opting out of require_first_order_saddle allows unverified candidates through.
    result2_opt_out = {
        "pair_id": "im2_opt_out",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.0,
    }
    _finalize_neb_result(
        result2_opt_out,
        images,
        n_slab=0,
        force_fn=boom,
        require_first_order_saddle=False,
    )
    assert result2_opt_out["status"] == "success"
    assert result2_opt_out["n_imaginary_modes"] is None
    assert result2_opt_out["saddle_verified"] is False

    # Exceeding hessian_max_mobile without an analytical Hessian also rejects under strict gate.
    result_cap = {
        "pair_id": "im_cap",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.0,
    }
    _finalize_neb_result(
        result_cap, images, n_slab=0, force_fn=force_fn, hessian_max_mobile=0
    )
    assert result_cap["status"] == "failed"
    assert "hessian_max_mobile" in (result_cap.get("error") or "")


def test_interpolate_path_unwraps_full_cell_dimer_while_keeping_periodic_idpp():
    """Continuous R^3 seed + periodic IDPP keeps full-cell-wrapped O-H intact across all images."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 1.8
    a_vec = np.asarray(slab.cell[0], dtype=float)

    # Intact O-H dimer on slab; product wraps only the H atom across one full cell vector.
    o_pos = np.array([1.0, 1.0, z0])
    h_pos = np.array([1.0, 1.0, z0 + 0.98])
    react = slab.copy() + Atoms("OH", positions=[o_pos, h_pos])
    prod = slab.copy() + Atoms(
        "OH", positions=[o_pos + [0.4, 0.0, 0.0], h_pos + [0.4, 0.0, 0.0] + a_vec]
    )

    for interp_method in ("linear", "idpp"):
        images = interpolate_path(
            react,
            prod,
            n_images=3,
            method=interp_method,
            mic=True,
            align_endpoints=True,
            n_slab=n_slab,
            n_core_mobile=0,
            n_adsorbate_mobile=2,
            allow_symmetry_copies=False,
        )
        assert images[-1].info.get("scgo_moiety_unwrapped") is True
        for img in images[1:-1]:
            d_oh = float(
                np.linalg.norm(img.positions[n_slab + 1] - img.positions[n_slab])
            )
            assert d_oh == pytest.approx(0.98, abs=0.08)


def test_alloy_slab_maps_to_itself_rejects_species_swap():
    """An alloy slab must not accept rotations that map one element onto another."""
    from scgo.ts_search.neb_surface import _slab_maps_to_itself

    # 2x2 square grid with alternating Pt (78) and Au (79) along x vs y:
    # 90° rotation maps Pt onto Au, whereas 180° maps Pt->Pt and Au->Au.
    cell = np.diag([4.0, 4.0, 12.0])
    pbc = np.array([True, True, False])
    slab_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ],
        dtype=float,
    )
    # Row y=0 is Pt, row y=2 is Au -> 90° maps (2,0)[Pt] -> (0,2)[Au]!
    slab_nums = np.array([78, 78, 79, 79], dtype=int)
    rot90 = _rot_z(90.0)
    rot180 = _rot_z(180.0)
    center = slab_pos[0]

    assert (
        _slab_maps_to_itself(slab_pos, rot90, center, cell, pbc, slab_numbers=slab_nums)
        is False
    )
    assert (
        _slab_maps_to_itself(
            slab_pos, rot180, center, cell, pbc, slab_numbers=slab_nums
        )
        is True
    )

    alloy = Atoms(
        numbers=list(slab_nums) + [8],
        positions=np.vstack([slab_pos, [[0.1, 0.1, 2.0]]]),
        cell=cell,
        pbc=pbc,
    )
    mats = _inplane_point_group_rotations(alloy, n_slab=4)
    # 90° and 270° must be excluded; only identity and 180° remain.
    assert len(mats) == 2
    assert any(np.allclose(m, rot180, atol=1e-6) for m in mats)
    assert not any(np.allclose(m, rot90, atol=1e-6) for m in mats)


def test_hessian_symmetrization_and_mass_validation():
    """finite_difference_hessian symmetrizes H; constrained_vibrational_spectrum validates masses."""
    atoms = Atoms("O", positions=[[0.0, 0.0, 0.0]])
    # Deliberately asymmetric linear force field F = -A x with A != A^T.
    a_mat = np.array(
        [
            [2.0, 0.4, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
        ],
        dtype=float,
    )

    def asymmetric_force_fn(displaced: list[Atoms]) -> list[np.ndarray]:
        return [-(img.get_positions() @ a_mat.T) for img in displaced]

    h = finite_difference_hessian(atoms, asymmetric_force_fn, n_slab=0)
    np.testing.assert_allclose(h, h.T, atol=1e-12)
    np.testing.assert_allclose(h, 0.5 * (a_mat + a_mat.T), atol=1e-8)

    # Non-positive or non-finite masses must raise SCGOValidationError.
    zero_mass = atoms.copy()
    zero_mass.set_masses([0.0])
    with pytest.raises(SCGOValidationError, match="finite and positive"):
        constrained_vibrational_spectrum(zero_mass, h, n_slab=0)
    nan_mass = atoms.copy()
    nan_mass.set_masses([float("nan")])
    with pytest.raises(SCGOValidationError, match="finite and positive"):
        constrained_vibrational_spectrum(nan_mass, h, n_slab=0)


def test_consistent_product_positions_pins_slab_when_no_intact_bonds():
    """Even with no intact mobile bonds (lone adatom), pinned slab coords are reset."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 1.8
    react = slab.copy() + Atoms("O", positions=[[0.5, 0.5, z0]])
    prod_pos = react.get_positions().copy()
    prod_pos[0, 0] += 0.25  # drift on slab atom 0
    prod_pos[-1, 0] += 0.5

    out = consistent_product_positions(react, prod_pos, n_slab=n_slab)
    np.testing.assert_allclose(out[:n_slab], react.get_positions()[:n_slab], atol=1e-12)


def test_forces_from_relaxer_evaluates_displaced_in_single_batch() -> None:
    """_forces_from_relaxer delegates all displaced frames to relax_batch(..., steps=0)."""
    from tests.ts_search.neb_fixtures import StubNebRelaxer

    relaxer = StubNebRelaxer(force_value=1.0, assert_steps_zero=True)
    displaced = [Atoms("Pt4", positions=np.eye(4, 3)) for _ in range(5)]
    forces = _forces_from_relaxer(relaxer, displaced)
    assert len(forces) == 5
    assert relaxer.sp_batch_sizes == [5]


def test_finite_difference_hessian_and_imaginary_modes_exclude_fixatoms():
    """FixAtoms at indices >= n_slab must be excluded from FD Hessian and imaginary-mode count."""
    from ase.constraints import FixAtoms

    from scgo.ts_search.neb_surface import finite_difference_hessian

    # 3 atoms, n_slab=1: atom 1 is FixAtoms (with unstable -50 eV/A^2 curvature
    # if displaced!), atom 2 is mobile with x saddle (-10 eV/A^2) and y,z wells (+10 eV/A^2).
    atoms = Atoms(
        "COO",
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    pos0 = atoms.get_positions().copy()
    atoms.set_constraint(FixAtoms(indices=[0, 1]))

    def _force_fn(displaced_list: list[Atoms]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for img in displaced_list:
            dx = img.get_positions() - pos0
            f = np.zeros_like(dx)
            # If atom 1 were included, it would add 3 spurious imaginary modes!
            f[1] = +50.0 * dx[1]
            f[2, 0] = +10.0 * dx[2, 0]  # negative curvature along x (1 imaginary mode)
            f[2, 1:] = -10.0 * dx[2, 1:]  # positive curvature along y, z
            out.append(f)
        return out

    disp = displaced_mobile_images(atoms, n_slab=1)
    assert len(disp) == 6  # Only atom 2 (3 coords x +/-)
    h = finite_difference_hessian(atoms, _force_fn, n_slab=1)
    assert h.shape == (3, 3)
    np.testing.assert_allclose(np.diag(h), [-10.0, 10.0, 10.0], atol=1e-8)
    assert (
        constrained_vibrational_spectrum(atoms, h, n_slab=1)["n_imaginary_modes"] == 1
    )

    # When all atoms >= n_slab are fixed, return empty displaced list, (0, 0) Hessian, 0 modes.
    all_fixed = atoms.copy()
    all_fixed.set_constraint(FixAtoms(indices=[0, 1, 2]))
    assert displaced_mobile_images(all_fixed, n_slab=1) == []
    h_empty = finite_difference_hessian(
        all_fixed,
        lambda _imgs: (_ for _ in ()).throw(AssertionError("force_fn must not run")),
        n_slab=1,
    )
    assert h_empty.shape == (0, 0)
    assert (
        constrained_vibrational_spectrum(all_fixed, h_empty, n_slab=1)[
            "n_imaginary_modes"
        ]
        == 0
    )


@pytest.mark.parametrize(
    ("exc", "expect_fd_fallback"),
    [
        (NotImplementedError("analytical hessian unavailable"), True),
        (RuntimeError("CUDA out of memory"), True),
        (RuntimeError("unexpected kernel failure"), False),
        (ValueError("bad hessian shape"), False),
    ],
)
def test_finalize_neb_result_falls_back_to_fd_only_for_unavailable_or_oom(
    exc: Exception, expect_fd_fallback: bool
) -> None:
    """FD fallback runs for ``NotImplementedError`` / CUDA OOM, not arbitrary errors."""
    from typing import Any

    from scgo.ts_search.neb_surface import FD_DELTA_A

    assert pytest.approx(0.002) == FD_DELTA_A

    bands: list[Atoms] = []
    for x_val, e_val in [(-0.5, 0.0), (0.0, 0.8), (0.5, 0.1)]:
        img = Atoms("Pt", positions=[[x_val, 0.0, 0.0]])
        img.calc = SinglePointCalculator(img, energy=e_val, forces=np.zeros((1, 3)))
        bands.append(img)

    fd_calls = 0

    def _saddle_forces(imgs: list[Atoms]) -> list[np.ndarray]:
        nonlocal fd_calls
        fd_calls += 1
        return [
            np.array([[8.0 * p[0], -8.0 * p[1], -8.0 * p[2]]])
            for im in imgs
            for p in (im.get_positions()[0],)
        ]

    def _broken_hessian(_atoms: Atoms) -> np.ndarray | None:
        raise exc

    res: dict[str, Any] = {
        "pair_id": "0_1",
        "neb_converged": True,
        "reactant_energy": 0.0,
        "product_energy": 0.1,
    }
    _finalize_neb_result(
        res,
        bands,
        n_slab=0,
        force_fn=_saddle_forces,
        hessian_fn=_broken_hessian,
    )
    if expect_fd_fallback:
        assert fd_calls == 1
        assert res["status"] == "success"
        assert res["n_imaginary_modes"] == 1
        assert (
            res["ts_imaginary_freq_cm"] is not None
            and float(res["ts_imaginary_freq_cm"]) < -15.0
        )
        assert res["ts_mode_tangent_overlap"] == pytest.approx(1.0, abs=1e-6)
    else:
        assert fd_calls == 0
        assert res["status"] == "failed"
        assert res["n_imaginary_modes"] is None
        assert res["saddle_verified"] is False


def test_constrained_vibrational_spectrum_edge_and_validation_guards() -> None:
    """Exercise all-fixed, zero-DOF holonomic, mobile-force shape, and validation guards."""
    from ase.constraints import FixAtoms, FixBondLengths

    from scgo.exceptions import SCGOValidationError
    from scgo.ts_search.neb_surface import constrained_vibrational_spectrum

    all_fixed = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    all_fixed.set_constraint(FixAtoms(indices=[0]))
    spec_fixed = constrained_vibrational_spectrum(all_fixed, np.zeros((3, 3)))
    assert spec_fixed["n_imaginary_modes"] == 0
    assert spec_fixed["freqs_cm"].size == 0

    pt1 = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(SCGOValidationError, match="non-finite"):
        constrained_vibrational_spectrum(pt1, np.full((3, 3), np.nan))
    with pytest.raises(SCGOValidationError, match="shape"):
        constrained_vibrational_spectrum(pt1, np.eye(2))

    zero_mass = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    zero_mass.set_masses([0.0])
    with pytest.raises(SCGOValidationError, match="masses"):
        constrained_vibrational_spectrum(zero_mass, np.eye(3))

    # Mobile-only (n_mob, 3) forces array with FixBondLengths on slab+adsorbate.
    slab_oh = Atoms(
        "PtOH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 2.98]]
    )
    slab_oh.set_constraint(FixBondLengths([(1, 2)]))
    spec_mob_f = constrained_vibrational_spectrum(
        slab_oh,
        np.eye(6),
        n_slab=1,
        forces=np.array([[0.0, 0.0, -0.4], [0.0, 0.0, 0.4]]),
    )
    assert spec_mob_f["freqs_cm"].size == 5

    # Free gas-phase H2 with frozen bond has 0 internal vibrational DOFs (5 rigid + 1 bond = 6).
    h2_frozen = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    h2_frozen.set_constraint(FixBondLengths([(0, 1)]))
    spec_zero_dof = constrained_vibrational_spectrum(h2_frozen, np.zeros((6, 6)))
    assert spec_zero_dof["freqs_cm"].size == 0
    assert spec_zero_dof["n_imaginary_modes"] == 0

    # Heavy Pt2 dimer with an external space-fixed 120 cm^-1 mode: flat 250 cm^-1
    # would falsely project it out as rigid, whereas mass-scaled ~80 cm^-1 keeps it!
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.50]])
    m_pt = float(pt2.get_masses()[0])
    target_w = (120.0 * ns.units.invcm) / ns._HBAR_TO_ENERGY
    k_trap = float((target_w**2) * m_pt)
    spec_pt = constrained_vibrational_spectrum(pt2, np.eye(6) * k_trap)
    assert spec_pt["freqs_cm"].size == 6
    assert np.allclose(spec_pt["freqs_cm"], 120.0, atol=1.0)


def test_reflection_seeded_gas_alignment_and_2d_bravais_nonsymmorphic_shift() -> None:
    """Verify reflection-seeded gas core matching, exact integer BFS winding, and nonsymmorphic 2D slab shifts."""
    from scgo.ts_search.neb_alignment import _rematch_gas_core_and_kabsch
    from scgo.ts_search.neb_surface import (
        _slab_maps_to_itself,
        _unwrap_mic_component,
        apply_inplane_symmetry,
        inplane_symmetry_operations,
        symmetry_anchor_center,
    )
    from scgo.utils.geometry_math import rotation_matrix_axis_angle

    # 1. Near-planar scrambled gas cluster rotated by 155 deg around (1, 2, 1):
    # reflection-seeded Hungarian + SO(3) fixed point recovers the exact permutation.
    base_pos = np.array(
        [
            [0.0, 0.0, 0.05],
            [2.6, 0.0, -0.04],
            [1.3, 2.25, 0.06],
            [-1.3, 2.25, -0.05],
            [0.0, 4.45, 0.03],
        ],
        dtype=float,
    )
    react = Atoms("Pt5", positions=base_pos)
    rot = rotation_matrix_axis_angle(np.array([1.0, 2.0, 1.0]), np.deg2rad(155.0))
    perm = [3, 4, 0, 2, 1]
    prod_pos = (base_pos[perm] @ rot.T) + np.array([3.0, -2.0, 1.5])
    aligned_pos, aligned_nums = _rematch_gas_core_and_kabsch(
        react,
        prod_pos,
        np.asarray(react.numbers, dtype=int)[perm],
        n_core=5,
    )
    assert np.array_equal(aligned_nums, react.numbers)
    rc = base_pos - base_pos.mean(axis=0)
    ac = aligned_pos - aligned_pos.mean(axis=0)
    assert float(np.linalg.norm(ac - rc)) < 1e-10

    # 2. Exact integer lattice winding: finite triangle in a small cell has zero integer winding,
    # whereas a 3-atom periodic chain wrapping once around x has nonzero integer winding.
    cell = np.diag([4.5, 10.0, 10.0])
    pbc = np.array([True, False, False])
    adj = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
    finite_ring = np.array([[0.2, 0.0, 0.0], [1.8, 1.2, 0.0], [0.9, 2.0, 0.0]])
    assert (
        _unwrap_mic_component(finite_ring, [0, 1, 2], adj, cell, pbc, root=0)
        is not None
    )
    periodic_chain = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert (
        _unwrap_mic_component(periodic_chain, [0, 1, 2], adj, cell, pbc, root=0) is None
    )

    # 3. Centered 2-atom rectangular slab where a 180° rotation about an off-site
    # fractional origin requires a half-lattice translation shift tau to map slab->slab.
    ns_cell = np.diag([4.0, 6.0, 12.0])
    ns_pbc = np.array([True, True, False])
    ns_slab_pos = np.array([[0.3, 0.7, 0.0], [2.3, 3.7, 0.0]], dtype=float)
    ns_atoms = Atoms(
        "Pt2O",
        positions=np.vstack([ns_slab_pos, [[0.8, 1.2, 2.0]]]),
        cell=ns_cell,
        pbc=ns_pbc,
    )
    ops = inplane_symmetry_operations(ns_atoms, n_slab=2)
    center_ns = symmetry_anchor_center(ns_atoms, n_slab=2)
    assert center_ns is not None
    assert len(ops) >= 2
    mob_mask = np.array([False, False, True])
    anc_mask = np.array([True, True, False])
    for rot_m, tau_v in ops:
        assert _slab_maps_to_itself(
            ns_slab_pos,
            rot_m,
            center_ns,
            ns_cell,
            ns_pbc,
            slab_numbers=np.asarray(ns_atoms.numbers[:2], dtype=int),
            shift=tau_v,
        )
        mapped = apply_inplane_symmetry(
            ns_atoms.get_positions(),
            rot_m,
            center=center_ns,
            mobile_mask=mob_mask,
            anchor_mask=anc_mask,
            ref_pos=ns_atoms.get_positions(),
            shift=tau_v,
        )
        np.testing.assert_allclose(mapped[:2], ns_slab_pos, atol=1e-12)


def test_consistent_product_positions_unwraps_180_rotated_dimer_across_pbc() -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.positions[:, 2].max()) + 1.8
    a_vec = np.asarray(slab.cell[0], dtype=float)

    # Reactant OH points +x; product OH rotated 180 deg (-x) and H wraps across PBC.
    o_pos = np.array([0.4, 1.0, z0])
    react = slab.copy() + Atoms("OH", positions=[o_pos, o_pos + [0.98, 0.0, 0.0]])
    prod_pos = react.get_positions().copy()
    prod_pos[n_slab] = o_pos
    prod_pos[n_slab + 1] = o_pos + np.array([-0.98, 0.0, 0.0]) + a_vec

    unwrapped = consistent_product_positions(react, prod_pos, n_slab=n_slab)
    oh_bond = float(np.linalg.norm(unwrapped[n_slab + 1] - unwrapped[n_slab]))
    assert oh_bond == pytest.approx(0.98, abs=1e-6)


def test_consistent_product_positions_recovers_multi_cell_translation() -> None:
    """Product moiety shifted by +2 lattice cells snaps back to reactant's image."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.positions[:, 2].max()) + 1.8
    a_vec = np.asarray(slab.cell[0], dtype=float)

    o_pos = np.array([1.2, 1.0, z0])
    react = slab.copy() + Atoms("OH", positions=[o_pos, o_pos + [0.98, 0.0, 0.0]])
    prod_pos = react.get_positions().copy()
    prod_pos[n_slab:] += 2.0 * a_vec + np.array([0.2, 0.0, 0.0])

    unwrapped = consistent_product_positions(
        react, prod_pos, n_slab=n_slab, max_lattice_shift=1
    )
    disp = unwrapped[n_slab:] - react.get_positions()[n_slab:]
    np.testing.assert_allclose(disp, [[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]], atol=1e-6)


def test_surface_symmetry_alignment_transforms_unfixed_top_slab_layer() -> None:
    # 2-layer AA-stacked square slab has exact C4/C2 proper rotations fixing the
    # slab even when only the bottom layer is constrained by FixAtoms.
    a0 = 2.8
    slab = Atoms(
        "Pt8",
        positions=[
            [0.0, 0.0, 0.0],
            [a0, 0.0, 0.0],
            [0.0, a0, 0.0],
            [a0, a0, 0.0],
            [0.0, 0.0, 2.5],
            [a0, 0.0, 2.5],
            [0.0, a0, 2.5],
            [a0, a0, 2.5],
        ],
        cell=[2 * a0, 2 * a0, 12.0],
        pbc=[True, True, False],
    )
    bottom = slab.positions[:, 2] < 1.0
    slab.set_constraint(FixAtoms(mask=bottom))
    n_slab = len(slab)
    z0 = float(slab.positions[:, 2].max()) + 1.8
    react = slab.copy() + Atoms("Pt2", positions=[[1.0, 1.0, z0], [2.5, 1.0, z0]])

    rot_ops = [
        (r, t)
        for r, t in inplane_symmetry_operations(react, n_slab=n_slab)
        if not np.allclose(r, np.eye(3), atol=1e-6) and np.linalg.norm(t) <= 1e-6
    ]
    assert rot_ops
    rot, _ = rot_ops[0]
    center = symmetry_anchor_center(react, n_slab=n_slab)
    assert center is not None

    # Create a relaxed indentation on an unfixed top-slab atom beneath the deposit,
    # then rotate BOTH the deposit and the unfixed top-slab layer by C2.
    unfixed_top = np.flatnonzero(~bottom)
    indented = react.get_positions().copy()
    indented[unfixed_top[0], 2] -= 0.18
    transform_mask = np.zeros(len(react), dtype=bool)
    transform_mask[unfixed_top] = True
    transform_mask[n_slab:] = True
    anchor_mask = np.zeros(len(react), dtype=bool)
    anchor_mask[:n_slab] = bottom
    prod_pos = apply_inplane_symmetry(
        indented,
        rot,
        center=center,
        mobile_mask=transform_mask,
        anchor_mask=anchor_mask,
        ref_pos=react.get_positions(),
    )

    aligned, used_sym = _align_product_surface_pbc(
        react, prod_pos, n_slab=n_slab, allow_symmetry_copies=True
    )
    assert used_sym is True
    assert aligned[unfixed_top[0], 2] == pytest.approx(
        indented[unfixed_top[0], 2], abs=1e-4
    )


def test_3d_periodic_nonslab_mic_preserves_z_axis() -> None:
    """With ``n_slab=0`` and ``pbc=[True, True, True]``, MIC preserves z-axis wrapping."""
    from scgo.ts_search.neb_alignment import _pair_mic_context
    from scgo.ts_search.neb_surface import _central_band_tangent, _effective_mic_pbc

    bulk = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 0.2]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )
    assert _effective_mic_pbc(bulk, n_slab=0).tolist() == [True, True, True]
    assert _effective_mic_pbc(bulk, n_slab=1).tolist() == [True, True, False]

    _cell, mic_pbc = _pair_mic_context(bulk, use_mic=True, n_slab=0)
    assert mic_pbc is not None and mic_pbc.tolist() == [True, True, True]

    # Band hopping +0.4 A across the z=0/10 periodic boundary: MIC chord must be +0.4, not -9.6.
    prev_img = bulk.copy()
    prev_img.positions[0, 2] = 9.8
    curr_img = bulk.copy()
    curr_img.positions[0, 2] = 0.0
    next_img = bulk.copy()
    next_img.positions[0, 2] = 0.2
    tangent = _central_band_tangent(
        [prev_img, curr_img, next_img], ts_index=1, use_mic=True, n_slab=0
    )
    assert tangent[0, 2] == pytest.approx(0.4, abs=1e-8)
