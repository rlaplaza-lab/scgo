"""Placement heuristics: ranked candidates, site diversity, and progressive relaxation."""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from numpy.random import default_rng

from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.placement import (
    _infer_fragment_orientation,
    _intersect_height_window,
    _pair_height_bounds,
    _pythagorean_site_height_bounds,
    _select_site_type,
    place_fragment_on_cluster,
    place_fragments_on_core,
)
from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
from scgo.cluster_adsorbate.sites import SurfaceSiteCandidate
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.system_types import AdsorbateDefinition, normalize_connectivity_factor
from tests.helpers import oh_template, pt3_triangle


def test_pair_height_bounds_positive() -> None:
    r_o = get_covalent_radius("O")
    r_pt = get_covalent_radius("Pt")
    h_min, h_max = _pair_height_bounds(
        "O", r_o, "Pt", normalize_connectivity_factor(1.2)
    )
    assert h_min == pytest.approx(0.7 * (r_o + r_pt), abs=1e-12)
    assert h_max == pytest.approx(1.2 * (r_o + r_pt), abs=1e-12)


def test_multi_fragment_placement_with_relaxation() -> None:
    core = pt3_triangle()
    oh1 = oh_template()
    oh2 = oh_template()
    cfg = ClusterAdsorbateConfig(max_placement_attempts=120)
    rng = default_rng(7)
    first = place_fragment_on_cluster(
        core, oh1, rng, cfg, bond_axis=(0, 1), anchor_index=0
    )
    assert first is not None
    assert first.get_distance(0, 1) == pytest.approx(0.96, abs=1e-6)
    combined = core + first
    second = place_fragment_on_cluster(
        core,
        oh2,
        rng,
        cfg,
        bond_axis=(0, 1),
        anchor_index=0,
        site_core=core,
        clash_atoms=combined,
    )
    assert second is not None
    assert second.get_distance(0, 1) == pytest.approx(0.96, abs=1e-6)
    ok, err = validate_cluster_structure(
        combined + second, BLMIN_RATIO_DEFAULT, CONNECTIVITY_FACTOR
    )
    assert ok, err


def _ooh_template() -> Atoms:
    # Binding O, distal O along x, H on the distal O only.
    return Atoms(
        "OOH",
        positions=[[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [1.45, 0.96, 0.0]],
        pbc=False,
    )


def _hydrogen_points_outward(core: Atoms, placed: Atoms) -> bool:
    com = np.mean(core.get_positions(), axis=0)
    oxygen = placed.positions[0]
    hydrogen = placed.positions[1]
    return float(np.dot(hydrogen - oxygen, oxygen - com)) > 0.0


def test_infer_bond_axis_for_single_neighbor_anchors() -> None:
    assert _infer_fragment_orientation(oh_template(), 0) == ((0, 1), None)
    assert _infer_fragment_orientation(_ooh_template(), 0) == ((0, 1), None)
    assert _infer_fragment_orientation(Atoms("O", positions=[[0.0, 0.0, 0.0]]), 0) == (
        None,
        None,
    )
    h2o_axis, h2o_vec = _infer_fragment_orientation(molecule("H2O"), 0)
    assert h2o_axis is None
    assert h2o_vec is not None


def test_omitted_bond_axis_points_oh_hydrogen_outward() -> None:
    core = pt3_triangle()
    placed = place_fragment_on_cluster(
        core,
        oh_template(),
        default_rng(3),
        ClusterAdsorbateConfig(max_placement_attempts=20),
    )
    assert placed is not None
    assert _hydrogen_points_outward(core, placed)


def test_explicit_bond_axis_is_not_replaced() -> None:
    core = pt3_triangle()
    placed = place_fragment_on_cluster(
        core,
        oh_template(),
        default_rng(4),
        ClusterAdsorbateConfig(max_placement_attempts=30),
        bond_axis=(1, 0),
    )
    assert placed is not None
    assert not _hydrogen_points_outward(core, placed)


def test_exhausted_placement_logs_only_at_debug(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "scgo.cluster_adsorbate.placement._generate_placement_trials",
        lambda *_args, **_kwargs: [],
    )
    logger_name = "scgo.cluster_adsorbate.placement"
    with caplog.at_level(logging.INFO, logger=logger_name):
        placed = place_fragment_on_cluster(
            pt3_triangle(),
            oh_template(),
            default_rng(5),
            ClusterAdsorbateConfig(max_placement_attempts=2),
        )
    assert placed is None
    assert "max_placement_attempts" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=logger_name):
        place_fragment_on_cluster(
            pt3_triangle(),
            oh_template(),
            default_rng(5),
            ClusterAdsorbateConfig(max_placement_attempts=2),
        )
    assert "max_placement_attempts=2" in caplog.text
    assert "bond_axis=(0, 1)" in caplog.text


def test_height_window_and_bond_axis_validation() -> None:
    oh = oh_template()
    with pytest.raises(SCGOValidationError, match="anchor_index"):
        _infer_fragment_orientation(oh, anchor_index=-1)
    assert _intersect_height_window(1.5, 2.5, 3.5, None) is None
    assert _intersect_height_window(1.5, 2.5, None, 1.0) is None


def test_place_fragments_on_core_mixed_lengths_with_bond_axis() -> None:
    """Monatomic fragments ignore multi-atom bond_axis in mixed fragment lists."""
    core = pt3_triangle()
    oh = oh_template()
    h_atom = Atoms("H", positions=[[0.0, 0.0, 0.0]], pbc=False)
    out = place_fragments_on_core(
        core,
        [oh, h_atom],
        default_rng(7),
        ClusterAdsorbateConfig(max_placement_attempts=100),
        anchor_index=0,
        bond_axis=(0, 1),
        site_candidates=None,
        clash_atoms_for=lambda m: m,
        initial_mobile=core,
        combine_mobile=lambda a, b: a + b,
    )
    assert out is not None
    combined, site_types = out
    assert combined.get_chemical_symbols() == ["Pt", "Pt", "Pt", "O", "H", "H"]
    assert combined.get_distance(3, 4) == pytest.approx(0.96, abs=1e-6)
    ok, err = validate_cluster_structure(
        combined, BLMIN_RATIO_DEFAULT, CONNECTIVITY_FACTOR
    )
    assert ok, err
    assert len(site_types) == 2
    assert set(site_types).issubset({"vertex", "edge", "facet", "directional_fallback"})


def _pt_tetrahedron() -> Atoms:
    return Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.3, 0.0, 0.0],
            [1.15, 1.98, 0.0],
            [1.15, 0.66, 1.86],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def test_site_type_selector_prefers_underrepresented_types() -> None:
    rng = default_rng(12)
    local_counts = {"vertex": 4, "edge": 0, "facet": 1}
    batch_counts = {"vertex": 15, "edge": 0, "facet": 3}
    picks = [
        _select_site_type(["vertex", "edge", "facet"], rng, local_counts, batch_counts)
        for _ in range(200)
    ]
    counts = Counter(picks)
    assert counts["edge"] > 140
    assert counts["edge"] > counts["facet"] > counts["vertex"]


def test_fragment_placement_spans_vertex_edge_and_facet_sites() -> None:
    core = _pt_tetrahedron()
    o_tmpl = Atoms("O", positions=[[0.0, 0.0, 0.0]], cell=core.get_cell(), pbc=False)
    cfg = ClusterAdsorbateConfig(max_placement_attempts=400)
    rng = default_rng(2026)
    batch_counts: dict[str, int] = {"vertex": 0, "edge": 0, "facet": 0}
    observed: set[str] = set()
    for _ in range(40):
        metadata: dict[str, str] = {}
        frag = place_fragment_on_cluster(
            core,
            o_tmpl,
            rng,
            cfg,
            anchor_index=0,
            within_structure_site_counts={},
            batch_site_counts=batch_counts,
            placement_metadata=metadata,
        )
        assert frag is not None
        ok, err = validate_cluster_structure(
            core + frag, BLMIN_RATIO_DEFAULT, CONNECTIVITY_FACTOR
        )
        assert ok, err
        site_type = metadata.get("site_type")
        assert site_type in batch_counts
        batch_counts[site_type] += 1
        observed.add(site_type)
    assert sum(batch_counts.values()) == 40
    assert observed == {"vertex", "edge", "facet"}
    arr = np.array(
        [batch_counts["vertex"], batch_counts["edge"], batch_counts["facet"]]
    )
    assert int(arr.max() - arr.min()) <= 8


def test_balanced_site_sampling_on_fcc111_fcc110_fcc211_and_alloy_slab() -> None:
    """Site-type-first placement balances top/bridge/hollow across facets and alloy sites."""
    from ase.build import fcc110, fcc111, fcc211

    from scgo.cluster_adsorbate.sites import (
        planar_layer_site_candidates,
        slab_surface_layer,
    )
    from scgo.utils.geometry_math import pairwise_distances
    from scgo.utils.site_counts import record_site_type

    cfg = ClusterAdsorbateConfig(max_placement_attempts=300)

    def _sample(slab: Atoms, frag: Atoms, n: int, seed: int, bond_axis=None):
        layer = slab_surface_layer(slab, axis=2)
        sites = planar_layer_site_candidates(layer, surface_normal_axis=2)
        rng = default_rng(seed)
        counts: dict[str, int] = {}
        placed_list: list[tuple[str | None, Atoms]] = []
        for _ in range(n):
            meta: dict[str, str] = {}
            placed = place_fragment_on_cluster(
                slab,
                frag,
                rng,
                cfg,
                anchor_index=0,
                bond_axis=bond_axis,
                site_core=layer,
                site_candidates=sites,
                clash_atoms=slab,
                uses_surface=True,
                within_structure_site_counts={},
                batch_site_counts=counts,
                placement_metadata=meta,
            )
            assert placed is not None
            st = meta.get("site_type")
            record_site_type(counts, st)
            placed_list.append((st, placed))
        return layer, counts, placed_list

    # 1) Cu(110) + H2O / OOH: previously 0/40 hollows; now balanced across all 3 site types
    cu110 = fcc110("Cu", size=(4, 4, 4), vacuum=10.0)
    ooh = Atoms("OOH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.35], [0.85, 0.0, 1.85]])
    for frag, seed in ((molecule("H2O"), 101), (ooh, 202)):
        _, counts, _ = _sample(cu110, frag, 30, seed)
        assert set(counts) == {"vertex", "edge", "facet"}
        assert min(counts.values()) >= 6

    # 2) Cu(111) + CO: samples vertex, bridge, AND both fcc & hcp 3-fold hollows
    cu111 = fcc111("Cu", size=(4, 4, 3), vacuum=10.0)
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    layer111, counts111, placed111 = _sample(cu111, co, 36, 303, bond_axis=(0, 1))
    assert min(counts111.values()) >= 8
    top_min_z = float(layer111.positions[:, 2].min())
    sub_xy = cu111.positions[
        (cu111.positions[:, 2] < top_min_z - 0.5)
        & (cu111.positions[:, 2] > top_min_z - 3.0)
    ].copy()
    sub_xy[:, 2] = 0.0
    hollow_subtypes: set[str] = set()
    for st, placed in placed111:
        if st == "facet":
            a_xy = placed.positions[0:1].copy()
            a_xy[0, 2] = 0.0
            d_sub = float(
                np.min(
                    pairwise_distances(
                        a_xy, sub_xy, cell=cu111.cell, pbc=cu111.pbc, use_mic=True
                    )
                )
            )
            hollow_subtypes.add("hcp" if d_sub < 0.6 else "fcc")
    assert hollow_subtypes == {"fcc", "hcp"}

    # 3) Cu(211) stepped surface + OH: samples all 3 site types
    _, counts211, _ = _sample(
        fcc211("Cu", size=(3, 3, 4), vacuum=10.0),
        oh_template(),
        30,
        404,
        bond_axis=(0, 1),
    )
    assert min(counts211.values()) >= 6

    # 4) Pd1Cu15(111) alloy surface: chemical-environment stratification elevates minority Pd
    alloy = cu111.copy()
    top_idx = np.flatnonzero(
        alloy.positions[:, 2] >= float(alloy.positions[:, 2].max()) - 0.5
    )
    syms = list(alloy.get_chemical_symbols())
    syms[int(top_idx[0])] = "Pd"
    alloy.set_chemical_symbols(syms)
    alloy_layer, _, placed_alloy = _sample(alloy, co, 60, 505, bond_axis=(0, 1))
    pd_pos = alloy_layer.positions[
        alloy_layer.get_chemical_symbols().index(
            "Pd"
        ) : alloy_layer.get_chemical_symbols().index("Pd") + 1
    ]
    vertex_placed = [p for st, p in placed_alloy if st == "vertex"]
    pd_hits = sum(
        1
        for p in vertex_placed
        if float(
            pairwise_distances(
                p.positions[0:1], pd_pos, cell=alloy.cell, pbc=alloy.pbc, use_mic=True
            )[0, 0]
        )
        < 2.6
    )
    assert len(vertex_placed) >= 15
    assert pd_hits >= 5


def test_heteronuclear_bridge_height_window_order_invariant() -> None:
    cand = SurfaceSiteCandidate(
        anchor=np.array([0.0, 0.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="edge",
    )
    pos_ce_o = np.array([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]])
    bounds_ce_o = [(1.8, 3.0), (1.0, 2.2)]

    w1 = _pythagorean_site_height_bounds(cand, pos_ce_o, bounds_ce_o, 0, None, None)
    w2 = _pythagorean_site_height_bounds(
        cand, pos_ce_o[::-1], bounds_ce_o[::-1], 0, None, None
    )
    assert w1 is not None and w2 is not None
    assert w1[0] == pytest.approx(w2[0], abs=1e-12)
    assert w1[1] == pytest.approx(w2[1], abs=1e-12)


def test_place_fragment_inherits_pbc_from_clash_atoms_when_core_non_periodic() -> None:
    """When core is non-periodic but clash_atoms is periodic, placement uses clash_atoms cell/pbc."""
    core_non_pbc = Atoms("Pt", positions=[[0.2, 0.2, 5.0]], pbc=False)
    # Periodic slab has a clash obstacle near x=5.8 (within 0.4 A of x=0.2 across Lx=6.0).
    clash_periodic = Atoms(
        "Pt2",
        positions=[[0.2, 0.2, 5.0], [5.8, 0.2, 6.8]],
        cell=[6.0, 6.0, 15.0],
        pbc=[True, True, False],
    )
    frag = Atoms("O", positions=[[0.0, 0.0, 0.0]], pbc=False)
    placed = place_fragment_on_cluster(
        core_non_pbc,
        frag,
        default_rng(0),
        ClusterAdsorbateConfig(max_placement_attempts=40),
        clash_atoms=clash_periodic,
        uses_surface=True,
    )
    assert placed is not None
    assert list(placed.get_pbc()) == [True, True, False]
    np.testing.assert_allclose(placed.cell.array, clash_periodic.cell.array)


def test_linear_central_anchor_co2_outward_vector_is_side_on() -> None:
    """Linear central-anchor CO2 returns a unit vector perpendicular to the O-C-O axis."""
    co2 = Atoms(
        "CO2",
        positions=[[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]],
        pbc=False,
    )
    axis, vec = _infer_fragment_orientation(co2, anchor_index=0)
    assert axis is None
    assert vec is not None
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-9)
    assert abs(float(np.dot(vec, np.array([1.0, 0.0, 0.0])))) < 1e-6


def test_fragment_reposition_placement_config_propagates_connectivity_factor() -> None:
    """FragmentRepositionMutation._placement_config propagates op.connectivity_factor."""
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    op = FragmentRepositionMutation(
        blmin={},
        n_top=5,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        rng=default_rng(0),
    )
    from typing import Any, cast

    from scgo.system_types.connectivity_factor import normalize_connectivity_factor

    cast(Any, op).connectivity_factor = 1.55
    cfg = op._placement_config()
    cf = normalize_connectivity_factor(cfg.structure_connectivity_factor)
    assert cf.global_factor == pytest.approx(1.55)


def test_pythagorean_bounds_mic_z_and_wide_hollow_window() -> None:
    """MIC preserves z_j across PBC boundaries and wide hollows (0.95*d_max <= r_perp < d_max) are kept."""
    cell = np.diag([10.0, 10.0, 20.0])
    pbc = np.array([True, True, False])
    # Anchor at x=0.2, z=5.5; coordinating atom wrapped at x=9.2, z=5.0 -> MIC delta=(+1.0, 0, +0.5).
    cand_pbc = SurfaceSiteCandidate(
        anchor=np.array([0.2, 0.0, 5.5]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="edge",
    )
    site_pos_pbc = np.array([[9.2, 0.0, 5.0], [1.2, 0.0, 5.0]])
    dists_mic = np.array([np.hypot(1.0, 0.5), np.hypot(1.0, 0.5)])
    w_mic = _pythagorean_site_height_bounds(
        cand_pbc,
        site_pos_pbc,
        [(1.4, 2.5), (1.4, 2.5)],
        0,
        None,
        None,
        site_dists=dists_mic,
        cell=cell,
        pbc=pbc,
        use_mic=True,
    )
    # Without PBC wrapping (same local geometry at x=1.2 with atoms at 0.2 and 2.2), bounds must match.
    cand_local = SurfaceSiteCandidate(
        anchor=np.array([1.2, 0.0, 5.5]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="edge",
    )
    w_local = _pythagorean_site_height_bounds(
        cand_local,
        np.array([[0.2, 0.0, 5.0], [2.2, 0.0, 5.0]]),
        [(1.4, 2.5), (1.4, 2.5)],
        0,
        None,
        None,
    )
    assert w_mic is not None and w_local is not None
    assert w_mic == pytest.approx(w_local, abs=1e-12)

    # Wide hollow: r_perp = 1.94 lies in [0.95*2.0=1.90, 2.0) -> must NOT be rejected.
    cand_wide = SurfaceSiteCandidate(
        anchor=np.array([0.0, 0.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_type="facet",
    )
    w_wide = _pythagorean_site_height_bounds(
        cand_wide,
        np.array([[1.94, 0.0, 0.0], [-1.94, 0.0, 0.0]]),
        [(1.1, 2.0), (1.1, 2.0)],
        0,
        None,
        None,
    )
    assert w_wide is not None and w_wide[0] <= w_wide[1]


def test_place_fragment_uses_surface_periodic_planar_and_no_3d_fallback() -> None:
    """uses_surface=True with site_candidates=None uses planar sites on PBC slabs and never falls back to 3D sphere."""
    from ase.build import graphene

    sheet = graphene(size=(2, 2, 1), vacuum=10.0)
    z_sheet = float(sheet.positions[0, 2])
    placed = place_fragment_on_cluster(
        sheet,
        oh_template(),
        default_rng(5),
        ClusterAdsorbateConfig(max_placement_attempts=30),
        uses_surface=True,
    )
    assert placed is not None
    assert float(placed.positions[0, 2]) > z_sheet

    # Impossible height window must return None instead of isotropic 3D sphere fallback.
    impossible = place_fragment_on_cluster(
        sheet,
        oh_template(),
        default_rng(5),
        ClusterAdsorbateConfig(height_min=10.0, height_max=12.0),
        uses_surface=True,
    )
    assert impossible is None

    for bad in (0, True, 1.5):
        with pytest.raises(SCGOValidationError, match="max_placement_attempts"):
            ClusterAdsorbateConfig(max_placement_attempts=bad)  # type: ignore[arg-type]


def test_place_fragment_forwards_surface_normal_axis_and_gates_mic_on_uses_surface() -> (
    None
):
    """surface_normal_axis=0 builds x-normal planar sites; uses_surface=False disables MIC."""
    from ase.build import graphene

    sheet_z = graphene(size=(2, 2, 1), vacuum=10.0)
    # Rotate (x, y, z) -> (z, x, y) so the surface normal is axis 0.
    pos_x = sheet_z.get_positions()[:, [2, 0, 1]]
    cell_x = sheet_z.cell.array[[2, 0, 1]][:, [2, 0, 1]]
    sheet_x = Atoms(
        sheet_z.get_chemical_symbols(),
        positions=pos_x,
        cell=cell_x,
        pbc=(False, True, True),
    )
    x_sheet = float(sheet_x.positions[0, 0])
    placed_x = place_fragment_on_cluster(
        sheet_x,
        oh_template(),
        default_rng(7),
        ClusterAdsorbateConfig(max_placement_attempts=30),
        uses_surface=True,
        surface_normal_axis=0,
    )
    assert placed_x is not None
    assert float(placed_x.positions[0, 0]) > x_sheet

    # uses_surface=False with a periodic box must NOT treat periodic-boundary wraps as clashes.
    # Connected Pt2 at x=0.1 and x=2.6 in an L=4.2 box: placing H along -x at height=1.6 puts H
    # at x=-1.5, which under MIC wraps to x=2.7 (0.1 A from atom 1 -> clash!), whereas without
    # MIC it is 4.1 A from atom 1 and bonded to atom 0 at 1.6 A.
    core_pbc = Atoms(
        "Pt2",
        positions=[[0.1, 4.0, 4.0], [2.6, 4.0, 4.0]],
        cell=[4.2, 8.0, 8.0],
        pbc=(True, True, True),
    )
    h_frag = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    placed_gas = place_fragment_on_cluster(
        core_pbc,
        h_frag,
        default_rng(3),
        ClusterAdsorbateConfig(height_min=1.6, height_max=1.6),
        site_candidates={
            "vertex": [
                SurfaceSiteCandidate(
                    site_type="vertex",
                    anchor=np.array([0.1, 4.0, 4.0]),
                    normal=np.array([-1.0, 0.0, 0.0]),
                    site_index=0,
                )
            ],
            "edge": [],
            "facet": [],
        },
        uses_surface=False,
    )
    assert placed_gas is not None


def test_precompute_site_sampling_probs_self_image_alloy_edge_bridge() -> None:
    """Periodic 1xN alloy self-image edge bridge gets (sym, sym) signature instead of mixing neighbors."""
    from scgo.cluster_adsorbate.placement import _precompute_site_sampling_probs

    # 1x2 periodic cell: Pt at (0,0), Au at (0,3.0) with Lx=2.8, Ly=6.0.
    # Bridge at (1.4, 0.0) is equidistant from Pt and its x-image (dist 1.4 A),
    # whereas Au is ~3.3 A away -> len(coord) == 1 -> ("Pt", "Pt").
    # Two ("Pt", "Pt") bridges + one ("Au", "Au") bridge -> Au-Au gets 2x weight of each Pt-Pt.
    slab = Atoms(
        "PtAu",
        positions=[[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
        cell=[2.8, 6.0, 10.0],
        pbc=(True, True, False),
    )
    e_pt1 = SurfaceSiteCandidate(
        "edge", np.array([1.4, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    e_pt2 = SurfaceSiteCandidate(
        "edge", np.array([1.4, 0.01, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    e_au = SurfaceSiteCandidate(
        "edge", np.array([1.4, 3.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    probs = _precompute_site_sampling_probs(
        {"edge": [(e_pt1, (1.0, 2.0)), (e_pt2, (1.0, 2.0)), (e_au, (1.0, 2.0))]},
        occupied_anchors=None,
        site_atoms=slab,
        cell=slab.cell,
        pbc=slab.pbc,
        use_mic=True,
    )
    p = probs["edge"]
    assert p is not None
    # Stratified 50% ("Pt","Pt") split across 2 sites (0.25 each) vs 50% ("Au","Au") (0.50).
    assert p[0] == pytest.approx(0.25, abs=1e-6)
    assert p[1] == pytest.approx(0.25, abs=1e-6)
    assert p[2] == pytest.approx(0.50, abs=1e-6)


def test_prepare_site_candidates_gates_mic_and_masks_vacuum_axis() -> None:
    """uses_surface=False disables site MIC; uses_surface=True masks the vacuum axis."""
    from scgo.cluster_adsorbate.placement import _prepare_site_candidates_for_fragment
    from scgo.system_types.connectivity_factor import normalize_connectivity_factor

    cf = normalize_connectivity_factor(1.2)
    # 1) Gas periodic box: anchor x=0.0 is 3.8 A from x=3.8 in Cartesian (unreachable),
    #    even though MIC distance is 0.4 A.
    gas_box = Atoms(
        "Pt2",
        positions=[[3.8, 0.0, 0.0], [3.8, 2.5, 0.0]],
        cell=[4.2, 10.0, 10.0],
        pbc=(True, True, True),
    )
    edge = SurfaceSiteCandidate(
        "edge", np.array([0.0, 1.25, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    prep_gas, _, _ = _prepare_site_candidates_for_fragment(
        gas_box,
        {"vertex": [], "edge": [edge], "facet": []},
        "O",
        0.66,
        cf,
        None,
        None,
        uses_surface=False,
    )
    assert "edge" not in prep_gas

    # 2) 3D-PBC slab: anchor at z=7.9 must NOT wrap across z-vacuum (L_z=8.0) to z=0.0.
    slab3d = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[5.0, 5.0, 8.0],
        pbc=(True, True, True),
    )
    vac_edge = SurfaceSiteCandidate(
        "edge", np.array([1.25, 0.0, 7.9]), np.array([0.0, 0.0, 1.0])
    )
    prep_surf, _, _ = _prepare_site_candidates_for_fragment(
        slab3d,
        {"vertex": [], "edge": [vac_edge], "facet": []},
        "O",
        0.66,
        cf,
        None,
        None,
        uses_surface=True,
        surface_normal_axis=2,
    )
    assert "edge" not in prep_surf


def test_fragment_integrity_and_stamp_site_metadata_clears_stale_list() -> None:
    """Fragment integrity catches dissociation/fusion; stamp_site_metadata clears stale list tags."""
    from scgo.cluster_adsorbate.validation import validate_adsorbate_fragment_integrity
    from scgo.utils.site_counts import record_atoms_site_types, stamp_site_metadata

    ok_atoms = Atoms(
        "PtOHOH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 2.97],
            [3.0, 0.0, 2.0],
            [3.0, 0.0, 2.97],
        ],
    )
    ok, _ = validate_adsorbate_fragment_integrity(
        ok_atoms, n_slab=0, n_core_mobile=1, adsorbate_fragment_lengths=[2, 2]
    )
    assert ok

    diss = ok_atoms.copy()
    diss.positions[2, 2] = 6.0
    ok_d, msg_d = validate_adsorbate_fragment_integrity(
        diss, n_slab=0, n_core_mobile=1, adsorbate_fragment_lengths=[2, 2]
    )
    assert not ok_d and msg_d

    fused = ok_atoms.copy()
    fused.positions[3] = [1.3, 0.0, 2.0]
    fused.positions[4] = [1.3, 0.0, 2.97]
    assert not validate_adsorbate_fragment_integrity(
        fused,
        n_slab=0,
        n_core_mobile=1,
        adsorbate_fragment_lengths=[2, 2],
        forbid_inter_fragment_bonds=True,
    )[0]
    assert validate_adsorbate_fragment_integrity(
        fused,
        n_slab=0,
        n_core_mobile=1,
        adsorbate_fragment_lengths=[2, 2],
        forbid_inter_fragment_bonds=False,
    )[0]

    meta: dict[str, str] = {}
    stamp_site_metadata(
        ok_atoms, site_types=["vertex", "edge"], placement_metadata=meta
    )
    stamp_site_metadata(ok_atoms, site_type="facet", placement_metadata=meta)
    counts: dict[str, int] = {}
    record_atoms_site_types(counts, ok_atoms)
    assert counts == {"facet": 1}
    assert "site_types" not in meta


def test_placement_pythagorean_floor_reposition_bounds_and_relax_regressions() -> None:
    """Unreachable coordinator floor, FragmentRepositionMutation bounds, and cluster-adsorbate relax options."""
    from ase.build import fcc111
    from ase.calculators.emt import EMT
    from ase.constraints import FixBondLengths

    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.cluster_adsorbate.placement import _pythagorean_site_height_bounds
    from scgo.cluster_adsorbate.relax import relax_metal_cluster_with_adsorbate
    from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
    from scgo.cluster_adsorbate.sites import SurfaceSiteCandidate
    from scgo.exceptions import SCGOValidationError
    from scgo.initialization.atomic_radii import build_blmin_from_zs
    from scgo.system_types import AdsorbateDefinition

    cand = SurfaceSiteCandidate(
        site_type="edge",
        anchor=np.array([0.0, 0.0, 0.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        site_index=0,
    )
    win = _pythagorean_site_height_bounds(
        cand,
        np.array([[-1.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        raw_pair_bounds=[(0.5, 1.10), (1.35, 1.38)],
        sidx=0,
        cfg_min=None,
        cfg_max=None,
    )
    assert win is not None and win[0] <= win[1]

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    with pytest.raises(SCGOValidationError, match="height_max"):
        FragmentRepositionMutation(
            blmin=build_blmin_from_zs([1, 8, 78], ratio=0.6),
            n_top=5,
            system_type="surface_cluster_adsorbate",
            adsorbate_definition=ads_def,
            adsorption_height_min=3.0,
            adsorption_height_max=2.0,
            rng=np.random.default_rng(0),
        )

    core = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    oh = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]])
    pre = Atoms("OH", positions=[[1.25, 0, 2.0], [1.25, 0, 2.97]])
    relaxed, info = relax_metal_cluster_with_adsorbate(
        core,
        EMT(),
        oh,
        config=ClusterAdsorbateConfig(validate_combined_structure=False),
        freeze_fragment_internal_geometry=True,
        steps=2,
        preplaced=pre,
    )
    assert info["structure_ok_initial"] is None and info["structure_ok_final"] is None
    assert any(isinstance(c, FixBondLengths) for c in relaxed.constraints)

    slab2d = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    relaxed_slab, _ = relax_metal_cluster_with_adsorbate(
        slab2d,
        EMT(),
        oh,
        config=ClusterAdsorbateConfig(validate_combined_structure=False),
        steps=1,
        rng=np.random.default_rng(0),
    )
    assert len(relaxed_slab) == len(slab2d) + 2
