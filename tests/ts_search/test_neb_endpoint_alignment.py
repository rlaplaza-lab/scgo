"""NEB endpoint alignment, MIC interpolation, and initial-path validation tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLengths

from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig, full_adsorbate_slab_composition
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.system_types import AdsorbateDefinition
from scgo.ts_search import neb_alignment as align_mod
from scgo.ts_search import neb_interpolation as interp_mod
from scgo.ts_search import transition_state_run as ts_run_mod
from scgo.ts_search.neb_alignment import (
    _align_product_kabsch_to_reactant,
    _align_product_surface_pbc,
    _match_adsorbate_block,
    _match_adsorbate_fragments_by_com,
    _pair_overlay_metrics,
    _permute_atoms_block_spatially,
    align_and_polish_frozen_core_pair,
    align_product_for_neb,
)
from scgo.ts_search.neb_endpoints import (
    apply_endpoint_constraints_to_band,
    prepare_neb_endpoints,
)
from scgo.ts_search.neb_interpolation import (
    _mobile_pair_distances,
    _slerp_rigid_fragment_about_com,
    idpp_band_optimization_priority,
    interpolate_path,
    neb_uses_two_stage_climb,
    validate_initial_neb_energy_profile,
    validate_initial_neb_path,
)
from scgo.ts_search.neb_surface import (
    _inplane_lattice_shifts,
    _requires_surface_pbc_alignment,
    consistent_product_positions,
)
from scgo.ts_search.transition_state import find_transition_state
from scgo.ts_search.transition_state_io import ts_pair_select_cap
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.helpers import extract_energy_from_atoms, get_cluster_formula
from tests.ts_search.neb_fixtures import _gas_neb_cfg, pt_slab, stub_ts_search_run


@pytest.mark.parametrize(
    ("axis_shift", "max_shift"),
    [
        ((1.0, 0.0), 1),
        ((0.0, 1.0), 1),
        ((1.0, 1.0), 2),
        ((3.0, 2.0), 1),
    ],
)
def test_surface_alignment_lattice_wraps_shorten_periodic_jump(
    axis_shift: tuple[float, float], max_shift: int
) -> None:
    """In-plane cell wraps (x, y, diagonal, multi-cell) snap lone adatoms to reactant."""
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.1, 0.1, z0]])
    shift = axis_shift[0] * slab.cell[0] + axis_shift[1] * slab.cell[1]
    b_pos = a.get_positions().copy()
    b_pos[-1] += shift - np.array([0.2 if axis_shift == (1.0, 0.0) else 0.0, 0.0, 0.0])
    aligned, _ = _align_product_surface_pbc(
        a,
        b_pos,
        n_slab=n_slab,
        enable_cell_remap=True,
        max_lattice_shift=max_shift,
        allow_symmetry_copies=False,
    )
    assert float(np.linalg.norm(aligned[-1] - a.get_positions()[-1])) < 0.5


def test_wrapped_island_lattice_image_follows_max_shift() -> None:
    """One shared cell image, then bond unwrap, restores a split island."""
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 2.0
    mobile = np.array([[0.4, 0.5, z0], [2.3, 0.6, z0], [0.9, 2.1, z0]])
    a = slab.copy() + Atoms("Pt3", positions=mobile)
    wrapped = mobile + np.asarray(slab.cell[0], dtype=float)
    wrapped[2] -= np.asarray(slab.cell[0], dtype=float)
    product = np.vstack([slab.get_positions(), wrapped])

    def _recover(max_shift: int) -> np.ndarray:
        aligned, _ = _align_product_surface_pbc(
            a,
            product,
            n_slab=n_slab,
            enable_cell_remap=True,
            max_lattice_shift=max_shift,
            allow_symmetry_copies=False,
        )
        return consistent_product_positions(
            a, aligned, n_slab=n_slab, max_lattice_shift=max_shift
        )

    ref = a.get_positions()[n_slab:]
    assert float(np.max(np.linalg.norm(_recover(0)[n_slab:] - ref, axis=1))) > 2.0
    assert float(np.max(np.linalg.norm(_recover(1)[n_slab:] - ref, axis=1))) < 0.2


def test_interpolate_path_wrapped_dimer_and_moiety_outside_mic_voronoi() -> None:
    """Wrapped/straddling dimers preserve bonds and flag ``scgo_moiety_breaks_mic`` when outside MIC Voronoi."""
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 2.0
    a_vec = np.asarray(slab.cell[0], dtype=float)
    reactant_xy = np.array([[1.1, 0.8, z0], [3.1, 0.95, z0]])
    bond = float(np.linalg.norm(reactant_xy[1] - reactant_xy[0]))
    a = slab.copy() + Atoms("Pt2", positions=reactant_xy)

    # Case 1: uniform +0.51*a shift with atom 1 wrapped -> consistent_product_positions
    # snaps both atoms cleanly onto -0.49*a (inside MIC Voronoi), preserving exact bond.
    product_wrapped = reactant_xy + 0.51 * a_vec
    product_wrapped[1] -= a_vec
    imgs_snap = interpolate_path(
        a,
        slab.copy() + Atoms("Pt2", positions=product_wrapped),
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        system_type="surface_cluster",
        allow_symmetry_copies=False,
    )
    for img in imgs_snap:
        assert float(img.get_distance(n_slab, n_slab + 1, mic=False)) == pytest.approx(
            bond, abs=0.05
        )
    disp = (
        imgs_snap[-1].get_positions()[n_slab:] - imgs_snap[0].get_positions()[n_slab:]
    )
    assert float(np.linalg.norm(disp[0] - disp[1])) < 0.05

    # Case 2 (straddling MIC Voronoi with cell remap ON) and Case 3 (already-contiguous
    # >0.5*a shift with max_lattice_shift=0): both leave an aligned mobile atom outside
    # reactant's MIC Voronoi cell, so scgo_moiety_breaks_mic must be True (even when
    # consistent_product_positions is a no-op) and linear seeding must not tear the bond.
    r_straddle = np.array([[1.1, 0.8, z0], [1.1, 0.8 + bond, z0]])
    p_straddle = np.array(
        [
            r_straddle[0] + 0.30 * a_vec,
            r_straddle[0] + 0.30 * a_vec + np.array([bond, 0.0, 0.0]),
        ]
    )
    p_straddle_wrapped = p_straddle.copy()
    p_straddle_wrapped[1] -= a_vec
    for b_pos in (p_straddle_wrapped, p_straddle):
        imgs_straddle = interpolate_path(
            slab.copy() + Atoms("Pt2", positions=r_straddle),
            slab.copy() + Atoms("Pt2", positions=b_pos),
            n_images=3,
            method="linear",
            mic=True,
            align_endpoints=True,
            n_slab=n_slab,
            system_type="surface_cluster",
            neb_surface_cell_remap=True,
            allow_symmetry_copies=False,
        )
        assert imgs_straddle[-1].info.get("scgo_moiety_breaks_mic") is True
        for img in imgs_straddle:
            assert (
                abs(float(img.get_distance(n_slab, n_slab + 1, mic=False)) - bond)
                < 0.65
            )


def test_interpolate_path_three_cell_adsorbate_rides_the_core_image() -> None:
    slab, n_slab, z_top = pt_slab()
    z0 = z_top + 2.2
    core = np.array([[1.0, 1.2, z0], [3.4, 1.3, z0], [2.1, 3.2, z0 + 0.4]])
    reactant = slab.copy() + Atoms(
        "Pt3O", positions=np.vstack([core, core[0] + [0.2, 0.1, 2.0]])
    )
    product = reactant.copy()
    product.positions[n_slab:] += 3.0 * np.asarray(slab.cell[0], dtype=float)
    images = interpolate_path(
        reactant,
        product,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        n_core_mobile=3,
        n_adsorbate_mobile=1,
        adsorbate_fragment_lengths=[1],
        system_type="surface_cluster_adsorbate",
        allow_symmetry_copies=False,
    )
    bonded = (n_slab, n_slab + 3)
    bond = float(reactant.get_distance(*bonded, mic=False))
    for img in images:
        assert float(img.get_distance(*bonded, mic=False)) == pytest.approx(
            bond, abs=0.05
        )


def test_alignment_keeps_relaxable_top_layer_and_remap_false_no_unfixed_slab_wrap() -> (
    None
):
    """FixAtoms stay pinned; unfixed slab keeps displacements and is not wrapped when remap=False."""
    slab, n_slab, z_top = pt_slab(size=(2, 2, 2))
    z = slab.positions[:, 2]
    bottom = z <= float(np.median(z))
    slab.set_constraint(FixAtoms(mask=bottom))
    top_idx, bottom_idx = (
        int(np.flatnonzero(~bottom)[0]),
        int(np.flatnonzero(bottom)[0]),
    )
    z0 = z_top + 2.2
    core = np.array([[1.0, 1.2, z0], [3.4, 1.3, z0], [2.1, 3.2, z0 + 0.4]])
    reactant = slab.copy() + Atoms("Pt3", positions=core)
    product = reactant.get_positions().copy()
    product[top_idx, 0] += 0.4
    aligned, _ = _align_product_surface_pbc(
        reactant,
        product,
        n_slab=n_slab,
        enable_cell_remap=True,
        allow_symmetry_copies=False,
    )
    assert aligned[top_idx, 0] == pytest.approx(product[top_idx, 0], abs=1e-6)
    assert aligned[bottom_idx] == pytest.approx(reactant.positions[bottom_idx])

    # Regression: enable_cell_remap=False must not wrap unfixed slab atoms under discrete symmetry.
    a0 = 2.8
    sq_slab = Atoms(
        "Pt8",
        positions=[
            [ix * a0, iy * a0, iz * 2.5]
            for iz in (0, 1)
            for ix in (0, 1)
            for iy in (0, 1)
        ],
        cell=[2 * a0, 2 * a0, 12.0],
        pbc=[True, True, False],
    )
    sq_bottom = sq_slab.positions[:, 2] < 1.0
    sq_slab.set_constraint(FixAtoms(mask=sq_bottom))
    sq_react = sq_slab.copy() + Atoms(
        "Pt2", positions=[[0.6, 0.6, 4.3], [2.0, 0.6, 4.3]]
    )
    sq_prod = sq_react.get_positions().copy()
    # Shift unfixed slab atom by +1 cell; with remap=False it must not be MIC-wrapped back.
    unfixed_idx = int(np.flatnonzero(~sq_bottom)[0])
    sq_prod[unfixed_idx, 0] += 2 * a0
    sq_prod[-2:, 0] += 0.2
    aligned_noremap, _ = _align_product_surface_pbc(
        sq_react,
        sq_prod,
        n_slab=len(sq_slab),
        enable_cell_remap=False,
        allow_symmetry_copies=True,
    )
    assert aligned_noremap[unfixed_idx, 0] == pytest.approx(
        sq_prod[unfixed_idx, 0], abs=1e-6
    )


def test_surface_entrypoints_cell_unification_and_ase_endpoint_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slab alignment routes through align_product_for_neb, unifies cell, rejects Kabsch, preserves endpoints."""
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.1, 0.1, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[slab.cell[0, 0] - 0.1, 0.1, z0]])
    b.cell[0, 0] += 0.01

    with pytest.raises(SCGORuntimeError, match="Slab NEB endpoints must use"):
        _align_product_kabsch_to_reactant(a, a.get_positions(), n_slab=n_slab)

    via_for_neb, _ = align_product_for_neb(a, b.get_positions(), n_slab=n_slab)
    via_surface, _ = _align_product_surface_pbc(a, b.get_positions(), n_slab=n_slab)
    np.testing.assert_allclose(via_for_neb, via_surface, atol=1e-8)

    called = {"for_neb": 0}
    orig_for_neb = interp_mod.align_product_for_neb

    def _count_for_neb(*args: Any, **kw: Any) -> Any:
        called["for_neb"] += 1
        return orig_for_neb(*args, **kw)

    monkeypatch.setattr(interp_mod, "align_product_for_neb", _count_for_neb)
    from ase.mep import NEB as AseNEB

    captured: dict[str, np.ndarray] = {}
    orig_interp = AseNEB.interpolate

    def _record(self: Any, *args: Any, **kw: Any) -> Any:
        captured["reactant"] = self.images[0].get_positions().copy()
        captured["product"] = self.images[-1].get_positions().copy()
        return orig_interp(self, *args, **kw)

    monkeypatch.setattr(AseNEB, "interpolate", _record)
    images = interpolate_path(
        a,
        b,
        n_images=2,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        system_type="surface_cluster",
    )
    assert called["for_neb"] == 1
    assert np.allclose(images[-1].cell, images[0].cell)
    assert list(images[-1].pbc) == list(images[0].pbc)
    np.testing.assert_allclose(captured["reactant"], images[0].get_positions())
    np.testing.assert_allclose(captured["product"], images[-1].get_positions())


@pytest.mark.parametrize("empty_core", [False, True])
def test_run_transition_state_search_forwards_alignment_and_block_dims(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, empty_core: bool
) -> None:
    """Runner forwards slab/block dims, max lattice shift, and oversample cap."""
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 2.2
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    max_pairs = 6
    if empty_core:
        comp = ["O", "H"]
        sys_type = "surface_cluster_adsorbate"
        ads_def: AdsorbateDefinition | None = AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        )
        react = slab.copy() + Atoms(
            "OH", positions=[[0.1, 0.1, z0], [0.1, 0.1, z0 + 1.0]]
        )
        prod = slab.copy() + Atoms(
            "OH", positions=[[slab.cell[0, 0] - 0.1, 0.1, z0], [0.2, 0.1, z0 + 1.0]]
        )
        pairs_stub = [(0, 1)]
    else:
        comp = ["Pt"]
        sys_type = "surface_cluster"
        ads_def = None
        react = slab.copy() + Atoms("Pt", positions=[[0.0, 0.0, z0]])
        prod = slab.copy() + Atoms("Pt", positions=[[slab.cell[0, 0] + 0.70, 0.40, z0]])
        pairs_stub = [(0, 1)] * ts_pair_select_cap(max_pairs)

    formula = get_cluster_formula(full_adsorbate_slab_composition(comp, cfg))
    captured = stub_ts_search_run(
        monkeypatch, {formula: [(0.0, react), (0.1, prod)]}, pairs=pairs_stub
    )
    monkeypatch.setattr("scgo.ts_search.neb_interpolation.auto_niter_ts", lambda _c: 10)

    results = ts_run_mod.run_transition_state_search(
        composition=comp,
        system_type=sys_type,  # type: ignore[arg-type]
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        surface_config=cfg,
        adsorbate_definition=ads_def,
        verbosity=0,
        neb_surface_max_lattice_shift=3,
        max_pairs=max_pairs,
        max_endpoint_mismatch=1.25,
        use_torchsim=False,
        use_parallel_neb=False,
        dedupe_minima=False,
    )
    neb_cfg = captured["find_kwargs"]["neb_cfg"]
    assert neb_cfg.n_slab == n_slab
    assert captured["pair_kwargs"]["max_pairs"] == ts_pair_select_cap(max_pairs)
    if empty_core:
        assert captured["pair_kwargs"]["adsorbate_aware"] is True
        assert captured["pair_kwargs"]["n_core_mobile"] == 0
        assert (neb_cfg.n_core_mobile, neb_cfg.n_adsorbate_mobile) == (0, 2)
    else:
        assert neb_cfg.neb_surface_max_lattice_shift == 3
        assert len(results) == max_pairs


def test_match_adsorbate_fragments_by_com_pbc_unwrap_and_infeasible_fallback() -> None:
    """Multi-atom fragments split across PBC unwrap before COM matching; infeasible cost falls back."""
    cell = np.diag([10.0, 10.0, 15.0])
    pbc = np.array([True, True, False])
    a1 = Atoms(
        "OHOH",
        positions=[[0.2, 1.0, 3.0], [9.8, 1.0, 3.8], [5.0, 1.0, 3.0], [5.0, 1.0, 4.0]],
        cell=cell,
        pbc=pbc,
    )
    a2 = Atoms(
        "OHOH",
        positions=[[5.1, 1.0, 3.0], [5.1, 1.0, 4.0], [0.1, 1.0, 3.0], [0.1, 1.0, 4.0]],
        cell=cell,
        pbc=pbc,
    )
    out_pos, _ = _match_adsorbate_fragments_by_com(
        a1, a2, [2, 2], mic_cell=cell, mic_pbc=pbc
    )
    assert out_pos[0, 0] == pytest.approx(0.1, abs=1e-6)
    assert out_pos[2, 0] == pytest.approx(5.1, abs=1e-6)

    # Partially infeasible fragment composition matrix falls back cleanly.
    r = Atoms(
        "OHCOH", positions=[[0, 0, 0], [0, 0, 1], [3, 0, 0], [3, 0, 1.1], [6, 0, 0]]
    )
    p = Atoms(
        "OHOHC",
        positions=[[0.1, 0, 0], [0.1, 0, 1], [3.1, 0, 0], [3.1, 0, 1], [6.1, 0, 0]],
    )
    fb_pos, fb_num = _match_adsorbate_fragments_by_com(r, p, fragment_lengths=[2, 2, 1])
    assert fb_pos.shape == (5, 3) and sorted(fb_num.tolist()) == sorted(
        r.numbers.tolist()
    )


def test_get_ts_search_params_surface_defaults_and_inplane_shifts() -> None:
    from scgo.param_presets import get_ts_search_params

    slab, _n_slab, _z = pt_slab(vacuum=6.0)
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    ts = get_ts_search_params(system_type="surface_cluster", surface_config=cfg)
    assert ts["neb_align_endpoints"] is True and ts["neb_interpolation_mic"] is True
    assert (
        ts["neb_surface_cell_remap"] is True
        and ts["neb_surface_max_lattice_shift"] == 1
    )

    cell = np.asarray(slab.cell.array, dtype=float)
    assert len(_inplane_lattice_shifts(cell, 0, 1, max_shift=1)) == 9
    assert len(_inplane_lattice_shifts(cell, 0, 1, max_shift=2)) == 25


def test_surface_alignment_split_images_remap_disabled_and_max_shift_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-atom split periodic images align; remap=False keeps misalignment; max_shift forwards."""
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 1.8
    mobile = np.array([[0.0, 0.0, z0], [1.2, 0.0, z0], [0.6, 1.0, z0 + 0.3]])
    a = slab.copy() + Atoms("Pt3", positions=mobile)
    mobile_split = mobile.copy()
    mobile_split[1, 0] += slab.cell[0, 0]
    mobile_split[2, 1] += slab.cell[1, 1]
    b = slab.copy() + Atoms("Pt3", positions=mobile_split)

    aligned, _ = _align_product_surface_pbc(a, b.get_positions(), n_slab=n_slab)
    unwrapped = consistent_product_positions(a, aligned, n_slab=n_slab)
    assert (
        float(np.sqrt(np.mean((unwrapped[n_slab:] - a.positions[n_slab:]) ** 2))) < 0.2
    )

    images = interpolate_path(
        a, b, n_images=2, method="linear", mic=True, align_endpoints=True, n_slab=n_slab
    )
    assert (
        float(
            np.sqrt(
                np.mean(
                    (images[-1].positions[n_slab:] - images[0].positions[n_slab:]) ** 2
                )
            )
        )
        < 0.2
    )

    # Remap disabled leaves rotated+shifted cluster misaligned.
    theta = np.deg2rad(35.0)
    rot2 = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    mobile_rot = mobile.copy()
    c_xy = mobile[:, :2].mean(axis=0)
    mobile_rot[:, :2] = (mobile[:, :2] - c_xy) @ rot2.T + c_xy
    mobile_rot[:, 0] += slab.cell[0, 0]
    al_off, _ = _align_product_surface_pbc(
        a,
        (slab.copy() + Atoms("Pt3", positions=mobile_rot)).get_positions(),
        n_slab=n_slab,
        enable_cell_remap=False,
    )
    assert float(np.sqrt(np.mean((al_off[n_slab:] - a.positions[n_slab:]) ** 2))) > 0.15

    # Forward neb_surface_max_lattice_shift through interpolate_path.
    captured: dict[str, int] = {}
    orig_align = align_mod._align_product_surface_pbc

    def _capture_align(r: Atoms, p: np.ndarray, **kw: Any) -> Any:
        captured["max_shift"] = kw.get("max_lattice_shift", -1)
        return orig_align(r, p, **kw)

    monkeypatch.setattr(align_mod, "_align_product_surface_pbc", _capture_align)
    interpolate_path(
        a,
        b,
        n_images=2,
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        system_type="surface_cluster",
        neb_surface_max_lattice_shift=2,
    )
    assert captured["max_shift"] == 2


def test_blockwise_and_fragment_matching_gas_and_surface() -> None:
    """Blockwise adsorbate matching works for gas, periodic surface, and crossed/rotated OH fragments."""
    pos = np.array([[0, 0, 0], [1.0, 0.2, 0], [2.0, 0, 0.1], [1.2, 0.7, 0.3]])
    react = Atoms(["Pt", "Pt", "O", "H"], positions=pos, pbc=False)
    prod = Atoms(
        ["Pt", "Pt", "H", "O"],
        positions=np.vstack([pos[:2], pos[3:4], pos[2:3]]),
        pbc=False,
    )
    _match_adsorbate_block(react, prod, n_slab=1, n_core=1, n_ads=2)
    np.testing.assert_array_almost_equal(prod.positions[2:4], react.positions[2:4])

    # Gas cluster + adsorbate: core-anchored Kabsch preserves H hop.
    pos1 = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 1.6, 0.0]])
    rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pos2 = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 1.6, 0.0]]) @ rot90.T + [
        3.0,
        -1.5,
        2.0,
    ]
    out = interpolate_path(
        Atoms(["Pt", "Pt", "H"], positions=pos1, cell=[20, 20, 20]),
        Atoms(["Pt", "Pt", "H"], positions=pos2, cell=[20, 20, 20]),
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="gas_cluster_adsorbate",
        n_slab=0,
        n_core_mobile=2,
        n_adsorbate_mobile=1,
    )
    np.testing.assert_allclose(out[-1].positions[:2], pos1[:2], atol=1e-6)
    assert [float(img.positions[2, 0]) for img in out] == pytest.approx(
        [0.0, 2.5 / 3.0, 5.0 / 3.0, 2.5], abs=1e-5
    )

    # Periodic surface blockwise matching.
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    z0 = z_top + 1.5
    core_pos = np.array([[0.5, 0.5, z0], [1.5, 0.6, z0]])
    ads_pos = np.array([[1.0, 1.2, z0 + 0.2], [1.1, 1.3, z0 + 0.9]])
    s_react = slab.copy() + Atoms(
        ["Pt", "Pt", "O", "H"], positions=np.vstack([core_pos, ads_pos])
    )
    s_prod = slab.copy() + Atoms(
        ["Pt", "Pt", "H", "O"],
        positions=np.vstack(
            [core_pos + [slab.cell[0, 0] - 0.1, 0.0, 0.0], ads_pos[[1, 0]]]
        ),
    )
    s_imgs = interpolate_path(
        s_react,
        s_prod,
        n_images=2,
        method="linear",
        mic=True,
        align_endpoints=True,
        system_type="surface_cluster_adsorbate",
        n_slab=n_slab,
        n_core_mobile=2,
        n_adsorbate_mobile=2,
    )
    disp = s_imgs[-1].positions - s_imgs[0].positions
    assert float(np.max(np.linalg.norm(disp[:n_slab], axis=1))) < 1e-2
    assert float(np.max(np.linalg.norm(disp[n_slab:], axis=1))) < 0.25

    # Crossed + rotated OH fragments on gas cluster (with 3D vacuum pbc=True).
    core = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.7, 0.0]])
    oh1 = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 2.46]])
    oh2 = np.array([[2.0, 0.0, 1.5], [2.0, 0.0, 2.46]])
    rot_cyc = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    g_react = Atoms(
        "Pt3OHOH", positions=np.vstack([core, oh1, oh2]), cell=[20, 20, 20], pbc=True
    )
    center = core.mean(axis=0)
    g_prod_pos = (
        np.vstack([core, oh2[[1, 0]], oh1[[1, 0]]]) - center
    ) @ rot_cyc.T + center
    g_prod = Atoms("Pt3HOHO", positions=g_prod_pos, cell=g_react.cell, pbc=True)
    g_imgs = interpolate_path(
        g_react,
        g_prod,
        n_images=2,
        method="linear",
        mic=False,
        align_endpoints=True,
        system_type="gas_cluster_adsorbate",
        n_slab=0,
        n_core_mobile=3,
        n_adsorbate_mobile=4,
        adsorbate_fragment_lengths=[2, 2],
    )
    np.testing.assert_allclose(g_imgs[-1].positions, g_imgs[0].positions, atol=1e-6)
    assert list(g_imgs[-1].numbers) == list(g_react.numbers)


def test_gas_vacuum_pbc_kabsch_and_core_anchored_drag() -> None:
    """3D vacuum pbc gas clusters use 3D Kabsch; core-anchored Kabsch ignores adsorbate drag."""
    gas = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]], cell=[20, 20, 20], pbc=True)
    assert _requires_surface_pbc_alignment(gas, n_slab=0) is False
    assert _requires_surface_pbc_alignment(gas, n_slab=1) is True
    slab_like = gas.copy()
    slab_like.pbc = [True, True, False]
    assert _requires_surface_pbc_alignment(slab_like, n_slab=0) is True

    react = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2, 0, 0], [1, 1, 1], [1, 1, 1.96]],
        cell=[20, 20, 20],
        pbc=True,
    )
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    core_com = react.positions[:2].mean(axis=0)
    al_rot, _ = align_product_for_neb(
        react,
        (react.positions - core_com) @ rot.T + core_com,
        n_slab=0,
        n_core_mobile=2,
    )
    assert (
        float(np.sqrt(np.mean(np.sum((al_rot[:2] - react.positions[:2]) ** 2, axis=1))))
        < 0.05
    )

    hop_pos = np.array(
        [[0.1, 0.05, 0], [2.05, -0.05, 0], [4.5, 3.0, 2.0], [4.5, 3.0, 2.96]]
    )
    al_full = _align_product_kabsch_to_reactant(
        react, hop_pos, n_slab=0, n_core_mobile=None
    )
    al_core = _align_product_kabsch_to_reactant(
        react, hop_pos, n_slab=0, n_core_mobile=2
    )
    rms_full = float(
        np.sqrt(np.mean(np.sum((al_full[:2] - react.positions[:2]) ** 2, axis=1)))
    )
    rms_core = float(
        np.sqrt(np.mean(np.sum((al_core[:2] - react.positions[:2]) ** 2, axis=1)))
    )
    assert rms_core <= rms_full + 1e-9 and rms_core < 0.15


@pytest.mark.parametrize(
    ("imgs", "kwargs", "err_match"),
    [
        (
            [
                Atoms("H2", positions=[[0.0, 0, 0], [1.0, 0, 0]]),
                Atoms("H2", positions=[[0.60, 0, 0], [0.80, 0, 0]]),
                Atoms("H2", positions=[[3.0, 0, 0], [4.0, 0, 0]]),
            ],
            {"max_endpoint_mismatch": 1.25, "clash_distance": 0.4},
            "clashing/discontinuous",
        ),
        (
            [
                Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]]),
                Atoms("Pt2", positions=[[8, 0, 0], [10, 0, 0]]),
            ],
            {"max_endpoint_mismatch": 1.25},
            "clashing/discontinuous",
        ),
        (
            [
                Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]),
                Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]),
            ],
            {"max_endpoint_mismatch": None},
            "degenerate",
        ),
        (
            [
                Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]]),
                Atoms("Pt2", positions=[[0, 0, 0], [float("nan"), 0, 0]]),
            ],
            {},
            "non-finite",
        ),
        (
            [
                Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]),
                Atoms("H2", positions=[[0.5, 0, 0], [1.5, 0, 0]]),
            ],
            {"max_endpoint_mismatch": None},
            None,
        ),
    ],
)
def test_validate_initial_neb_path_cases(
    imgs: list[Atoms], kwargs: dict[str, Any], err_match: str | None
) -> None:
    """Validate path clash, huge residual, degenerate, NaN, and valid short-motion cases."""
    if err_match is not None:
        with pytest.raises(SCGOValidationError, match=err_match):
            validate_initial_neb_path(imgs, **kwargs)
    else:
        validate_initial_neb_path(imgs, **kwargs)
        disp = float(
            np.linalg.norm(imgs[-1].positions - imgs[0].positions, axis=1).max()
        )
        assert disp == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("energies", "kwargs", "err_match"),
    [
        ([0.0, 10.0, 20.0, 0.2], {"max_spurious_barrier": 8.0}, "discontinuous"),
        (
            [0.0, 0.5, 1.0, 0.2],
            {
                "reference_reactant_energy": 0.0,
                "reference_product_energy": -6.0,
                "max_endpoint_energy_drift": 0.5,
            },
            "product energy drifted",
        ),
        (
            [0.0, 0.3, 0.5, 0.4],
            {
                "reference_reactant_energy": 0.0,
                "reference_product_energy": 0.4,
                "min_saddle_prominence": 0.40,
            },
            "prominence",
        ),
        ([0.0, 0.2, 0.5, 1.0], {"max_spurious_barrier": 8.0}, None),
        ([0.0, 0.5, 1.1, 0.2], {"max_spurious_barrier": 8.0}, None),
    ],
)
def test_validate_initial_neb_energy_profile_cases(
    energies: list[float], kwargs: dict[str, Any], err_match: str | None
) -> None:
    """Validate energy-profile barrier, drift, prominence, endpoint-max, and modest-barrier cases."""
    if err_match is not None:
        with pytest.raises(SCGOValidationError, match=err_match):
            validate_initial_neb_energy_profile(energies, **kwargs)
    else:
        validate_initial_neb_energy_profile(energies, **kwargs)
        assert idpp_band_optimization_priority(energies)[0] >= 1


def test_idpp_priority_and_two_stage_climb_heuristics() -> None:
    robust = idpp_band_optimization_priority([0.0, 0.5, 1.2, 0.2])
    tall = idpp_band_optimization_priority([0.0, 0.8, 2.0, 0.1])
    short = idpp_band_optimization_priority([0.0, 0.5, 1.0, 0.2])
    endpoint = idpp_band_optimization_priority([0.0, 0.2, 0.5, 1.0])
    soft = idpp_band_optimization_priority([0.0, 0.35, 0.45, 0.4])
    assert (robust[0], endpoint[0], soft[0]) == (3, 1, 0)
    assert sorted([tall, short], key=lambda p: (-p[0], p[1], p[2])) == [short, tall]
    assert (
        neb_uses_two_stage_climb(True, 100, initial_energies=[0.0, 0.2, 0.5, 1.0])
        is False
    )
    assert (
        neb_uses_two_stage_climb(True, 100, initial_energies=[0.0, 0.4, 0.9, 0.2])
        is False
    )
    assert (
        neb_uses_two_stage_climb(True, 100, initial_energies=[0.0, 0.5, 1.2, 0.2])
        is True
    )


def test_copy_atoms_isolates_info_and_prepare_neb_slab_search_prefix() -> None:
    src = Atoms("H", positions=[[0, 0, 0]])
    src.info["key_value_pairs"] = {"raw_score": 1.0}
    clone = copy_atoms(src)
    assert clone.info is not src.info
    set_tags(clone, raw_score=-9.0, potential_energy=9.0)
    assert extract_energy_from_atoms(src) == pytest.approx(-1.0)
    assert extract_energy_from_atoms(clone) == pytest.approx(9.0)

    slab, _n_s, _z = pt_slab(size=(2, 2, 3))
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        adsorption_height_min=1.0,
        adsorption_height_max=3.0,
        comparator_use_mic=True,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    n_fixed, n_full = int(part.n_fixed), len(cfg.slab)
    z_top = float(np.max(cfg.slab.positions[:, 2]))
    xy = np.mean(cfg.slab.positions[n_fixed:, :2], axis=0)

    def _comb(dx: float) -> Atoms:
        c = cfg.slab.copy() + Atoms(
            "OH",
            positions=[
                [xy[0] + dx, xy[1], z_top + 1.8],
                [xy[0] + dx, xy[1], z_top + 2.76],
            ],
            cell=cfg.slab.cell,
            pbc=cfg.slab.pbc,
        )
        tags = np.zeros(len(c), dtype=int)
        tags[n_full:] = 1
        c.set_tags(tags)
        return c

    neb_cfg = _gas_neb_cfg(
        system_type="surface_adsorbate",
        neb_n_images=5,
        neb_fmax=0.5,
        neb_steps=10,
        neb_align_endpoints=True,
        neb_interpolation_mic=True,
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=0,
        n_slab=n_fixed,
        n_core_mobile=n_full - n_fixed,
        n_adsorbate_mobile=2,
        adsorbate_fragment_lengths=[2],
        max_endpoint_mismatch=3.0,
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        connectivity_factor=1.4,
        allow_cluster_fragmentation=True,
        allow_adsorbate_surface_detachment=True,
        surface_config=cfg,
        torchsim_params=None,
    )
    react, prod = prepare_neb_endpoints(_comb(0.0), _comb(1.2), neb_cfg)
    for ep in (react, prod):
        assert len(ep) == n_full + 2
        fix_c = [c for c in ep.constraints if isinstance(c, FixAtoms)]
        assert len(fix_c) == 1 and sorted(
            int(i) for i in fix_c[0].get_indices()
        ) == list(range(n_fixed))


def test_bare_slab_spatial_matching_and_shifted_lattice_recovery() -> None:
    """Bare-slab spatial matching avoids label scramble and undoes 1-cell shifts."""
    slab, _, _ = pt_slab(size=(4, 4, 3))
    n_slab = len(slab) - 16
    rng = np.random.default_rng(11)
    prod = slab.copy()
    prod.set_positions(
        slab.positions + rng.normal(scale=0.02, size=slab.positions.shape)
    )
    images = interpolate_path(
        slab.copy(),
        prod,
        n_images=5,
        method="linear",
        mic=True,
        align_endpoints=True,
        system_type="surface",
        n_slab=n_slab,
    )
    assert (
        float(
            np.linalg.norm(
                images[-1].positions[n_slab:] - images[0].positions[n_slab:], axis=1
            ).max()
        )
        < 0.2
    )
    for img in images[1:-1]:
        assert (
            float(np.min(_mobile_pair_distances(img, n_slab=n_slab, mic=True)[0])) > 1.5
        )

    slab2, _, _ = pt_slab(size=(2, 2, 3))
    n_s2 = len(slab2) - 4
    prod2 = slab2.copy()
    prod2.positions[n_s2:] += np.asarray(slab2.cell[0])
    imgs2 = interpolate_path(
        slab2.copy(),
        prod2,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        system_type="surface",
        n_slab=n_s2,
    )
    assert (
        float(
            np.linalg.norm(
                imgs2[-1].positions[n_s2:] - imgs2[0].positions[n_s2:], axis=1
            ).max()
        )
        < 0.25
    )


def test_surface_zero_core_swapped_oh_perturb_and_constraint_realignment() -> None:
    """Zero-core swapped OH aligns; perturb_sigma preserves slab; constraints deepcopy/realign."""
    slab, n_slab, z_top = pt_slab(size=(3, 4, 1))
    z0 = z_top + 1.8
    oh1 = np.array([[1.0, 1.0, z0], [1.0, 1.0, z0 + 0.98]])
    oh2 = np.array([[4.0, 3.0, z0], [4.0, 3.0, z0 + 0.98]])
    react = slab.copy() + Atoms("OHOH", positions=np.vstack([oh1, oh2]))
    oh2_hop = oh2 + [0.3, 0.0, 0.0]
    prod = slab.copy() + Atoms(
        "HOHO", positions=np.vstack([oh2_hop[[1, 0]], oh1[[1, 0]]])
    )
    imgs = interpolate_path(
        react,
        prod,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        system_type="surface_adsorbate",
        n_slab=n_slab,
        n_core_mobile=0,
        n_adsorbate_mobile=4,
        adsorbate_fragment_lengths=[2, 2],
        allow_symmetry_copies=False,
    )
    assert list(imgs[-1].numbers) == list(imgs[0].numbers)
    assert (
        float(
            np.linalg.norm(
                imgs[-1].positions[n_slab:] - imgs[0].positions[n_slab:], axis=1
            ).max()
        )
        < 0.4
    )

    # perturb_sigma keeps fixed/slab atoms stationary while perturbing mobile atoms.
    s2, ns2, zt2 = pt_slab(size=(2, 2, 2))
    r2 = s2.copy() + Atoms(
        "OH", positions=[[1.0, 1.0, zt2 + 1.8], [1.0, 1.0, zt2 + 2.78]]
    )
    p2 = s2.copy() + Atoms(
        "OH", positions=[[2.0, 1.0, zt2 + 1.8], [2.0, 1.0, zt2 + 2.78]]
    )
    for ep in (r2, p2):
        ep.set_constraint(FixAtoms(indices=list(range(ns2))))
    p_imgs = interpolate_path(
        r2,
        p2,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        perturb_sigma=0.15,
        rng=np.random.default_rng(42),
        n_slab=ns2,
    )
    for img in p_imgs[1:-1]:
        np.testing.assert_allclose(img.positions[:ns2], r2.positions[:ns2], atol=1e-12)
    linear_mid = 0.5 * (p_imgs[0].positions[ns2:] + p_imgs[-1].positions[ns2:])
    assert not np.allclose(p_imgs[2].positions[ns2:], linear_mid, atol=1e-4)

    # Permuted product realigns and deepcopies FixBondLengths.
    oh = np.array([[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    h2o = np.array([[4.0, 0.0, 0.0], [4.96, 0.0, 0.0], [4.0, 0.96, 0.0]])
    r_f = Atoms("OHH2O", positions=np.vstack([oh, h2o]), cell=[15, 15, 15])
    r_f.set_constraint(FixBondLengths([(0, 1), (2, 3), (2, 4)]))
    p_f = Atoms(
        "H2OOH", positions=np.vstack([h2o + [0.2, 0, 0], oh]), cell=[15, 15, 15]
    )
    p_f.set_constraint(FixBondLengths([(0, 1), (0, 2), (3, 4)]))
    f_imgs = interpolate_path(
        r_f, p_f, n_images=2, method="linear", mic=False, align_endpoints=True
    )
    apply_endpoint_constraints_to_band(f_imgs, r_f, p_f)
    assert f_imgs[0].constraints[0] is not f_imgs[1].constraints[0]
    assert f_imgs[-1].constraints[0] is not p_f.constraints[0]
    assert [
        tuple(int(x) for x in pair) for pair in f_imgs[-1].constraints[0].pairs
    ] == [
        (0, 1),
        (2, 3),
        (2, 4),
    ]


def test_align_and_polish_frozen_core_pair_clears_forces_and_preserves_cached_energy() -> (
    None
):
    """Snapping ``prod_ep`` within FROZEN_CORE_SNAP_TOL_A clears forces/calc but preserves cached energy."""
    react = Atoms(
        "Pt2H", positions=[[0, 0, 0], [2.5, 0, 0], [0, 1.5, 0]], cell=[15, 15, 15]
    )
    prod = Atoms(
        "Pt2H", positions=[[0, 0, 0], [2.5, 0, 0], [2.5, 1.5, 0]], cell=[15, 15, 15]
    )
    prod.arrays["forces"] = np.ones((3, 3), dtype=float)
    prod.calc = SinglePointCalculator(prod, energy=-1.23, forces=np.ones((3, 3)))
    cfg = _gas_neb_cfg(
        system_type="gas_cluster_adsorbate",
        n_slab=0,
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        freeze_core_geometry=True,
    )
    _r, p_out = align_and_polish_frozen_core_pair(react, prod, cfg)
    assert p_out.calc is None
    assert "forces" not in p_out.arrays
    assert extract_energy_from_atoms(p_out) == pytest.approx(-1.23)


def test_split_reactant_pbc_alignment_preserves_order_and_bond() -> None:
    slab, n_slab, z_top = pt_slab(size=(4, 2, 1))
    lx, z0 = float(slab.cell[0, 0]), z_top + 1.8
    react_d = Atoms(
        "Pt2",
        positions=[[1.2, 1.5, z0], [lx - 1.2, 1.5, z0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    prod_d = Atoms(
        "Pt2",
        positions=[[1.8, 1.5, z0], [lx - 0.6, 1.5, z0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    m_pos, m_nums, _ = _permute_atoms_block_spatially(
        react_d,
        prod_d,
        mic_cell=np.asarray(slab.cell.array, dtype=float),
        mic_pbc=np.array([True, True, False]),
    )
    assert m_nums.tolist() == [78, 78]
    assert float(m_pos[0, 0]) == pytest.approx(1.8, abs=1e-6)
    assert float(np.linalg.norm(m_pos[1] - m_pos[0])) == pytest.approx(2.4, abs=1e-6)
    for img in interpolate_path(
        slab.copy() + react_d,
        slab.copy() + prod_d,
        n_images=3,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        allow_symmetry_copies=False,
    ):
        assert float(
            np.linalg.norm(img.positions[n_slab + 1] - img.positions[n_slab])
        ) == pytest.approx(2.4, abs=1e-5)


# --- Folded from test_ts_interpolation_mic.py ---------------------------------


def test_neb_interpolation_mic_boundary_wrap_and_recording(
    h2_reactant: Atoms, h2_product: Atoms, tmp_path: Path
) -> None:
    """MIC wraps across periodic boundaries and find_transition_state records the flag."""
    out = str(tmp_path / "neb_mic")
    assert (
        find_transition_state(
            h2_reactant,
            h2_product,
            calculator=EMT(),
            output_dir=out,
            pair_id="mic_default",
            n_images=3,
            fmax=0.5,
            neb_steps=5,
            verbosity=0,
        ).get("neb_interpolation_mic")
        is False
    )
    assert (
        find_transition_state(
            h2_reactant,
            h2_product,
            calculator=EMT(),
            output_dir=out,
            pair_id="mic_true",
            n_images=3,
            fmax=0.5,
            neb_steps=5,
            verbosity=0,
            neb_interpolation_mic=True,
        ).get("neb_interpolation_mic")
        is True
    )

    a_pbc = Atoms(
        "Cu2",
        positions=[[5, 5, 0], [0.2, 5, 3]],
        cell=[10, 10, 10],
        pbc=(True, True, False),
    )
    b_pbc = Atoms(
        "Cu2",
        positions=[[5, 5, 0], [9.8, 5, 3]],
        cell=[10, 10, 10],
        pbc=(True, True, False),
    )
    mid_mic_x = (
        float(
            interpolate_path(
                a_pbc,
                b_pbc,
                n_images=3,
                method="linear",
                mic=True,
                align_endpoints=False,
            )[2].positions[1, 0]
        )
        % 10.0
    )
    assert min(mid_mic_x, 10.0 - mid_mic_x) < 0.25
    a_open, b_open = a_pbc.copy(), b_pbc.copy()
    a_open.pbc = b_open.pbc = (False, False, False)
    assert (
        abs(
            float(
                interpolate_path(
                    a_open,
                    b_open,
                    n_images=3,
                    method="linear",
                    mic=False,
                    align_endpoints=False,
                )[2].positions[1, 0]
            )
            - 5.0
        )
        < 0.25
    )


@pytest.mark.slow
def test_find_transition_state_slab_emt_runs_with_mic(tmp_path: Path) -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = True
    z0 = slab.positions[:, 2].max() + 2.3
    a = slab.copy() + Atoms("Pt", positions=[[1.0, 1.0, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[2.0, 2.0, z0]])
    a.calc, b.calc = EMT(), EMT()
    out = tmp_path / "neb_slab"
    out.mkdir(parents=True, exist_ok=True)
    res = find_transition_state(
        a,
        b,
        calculator=EMT(),
        output_dir=str(out),
        pair_id="slab_pt",
        n_images=3,
        fmax=0.3,
        neb_steps=30,
        verbosity=0,
        neb_interpolation_mic=True,
        n_slab=len(slab),
        min_saddle_prominence=None,
        climb=False,
    )
    assert res["neb_interpolation_mic"] is True and res["n_images"] == 3
    assert res["steps_taken"] and np.isfinite(res["final_fmax"])
    assert res["barrier_height"] is not None and res["barrier_height"] >= -1e-8
    assert (res["status"] == "success") == bool(res["neb_converged"])


@pytest.mark.parametrize(
    ("method", "attach_fix", "pbc", "system_type"),
    [
        ("idpp", False, (True, True, True), "surface_cluster"),
        ("idpp", True, (True, True, True), "surface_cluster"),
        ("linear", False, (True, True, False), None),
    ],
)
def test_interpolate_path_mic_alignment_wraps_adsorbate_and_anchors_slab(
    method: str, attach_fix: bool, pbc: tuple[bool, bool, bool], system_type: str | None
) -> None:
    slab, n_slab, z_top = pt_slab(vacuum=6.0)
    slab.pbc = list(pbc)
    z0 = z_top + 1.5
    a = slab.copy() + Atoms("Pt", positions=[[0.2, 0.2, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[slab.cell[0, 0] - 0.2, 0.2, z0]])
    if attach_fix:
        for ep in (a, b):
            ep.set_constraint(FixAtoms(indices=list(range(n_slab))))
    images = interpolate_path(
        a,
        b,
        n_images=3,
        method=method,
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
        system_type=system_type,  # type: ignore[arg-type]
    )
    disp = images[-1].positions - images[0].positions
    assert float(np.max(np.linalg.norm(disp[:n_slab], axis=1))) < 1e-2
    assert abs(float(disp[-1, 0])) < 0.5


def test_core_rms_skewed_cell_find_mic_and_slerp_com_mic_wrap() -> None:
    from ase.geometry import find_mic

    cell = np.array([[4.0, 0.0, 0.0], [3.6, 1.6, 0.0], [0.0, 0.0, 20.0]])
    pbc = [True, True, False]
    pos_i, pos_j = np.array([[0.0, 0.0, 10.0]]), np.array([[3.7, 0.8, 10.0]])
    a_i = Atoms(
        numbers=[78, 29], positions=np.vstack([[[0, 0, 0]], pos_i]), cell=cell, pbc=pbc
    )
    a_j = Atoms(
        numbers=[78, 29], positions=np.vstack([[[0, 0, 0]], pos_j]), cell=cell, pbc=pbc
    )
    rms, _ = _pair_overlay_metrics(a_i, a_j, n_slab=1, n_core=1, use_mic=True)
    dlt_mic, _ = find_mic(pos_j - pos_i, cell, pbc)
    expected = float(np.sqrt(np.mean(np.sum(dlt_mic**2, axis=1))))
    assert rms == pytest.approx(expected, abs=1e-9)

    react = Atoms(
        "CO",
        positions=[[0.2, 5.0, 5.0], [0.2, 5.0, 6.15]],
        cell=[10, 10, 10],
        pbc=[True, True, False],
    )
    prod = Atoms(
        "CO",
        positions=[[9.8, 5.0, 5.0], [9.8, 5.0, 6.15]],
        cell=[10, 10, 10],
        pbc=[True, True, False],
    )
    images = [react, react.copy(), prod]
    _slerp_rigid_fragment_about_com(
        images,
        np.array([0, 1], dtype=int),
        reactant_pos=react.positions,
        product_pos=prod.positions,
        mic=True,
    )
    assert float(images[1].positions[:, 0].mean()) == pytest.approx(0.0, abs=1e-6)
