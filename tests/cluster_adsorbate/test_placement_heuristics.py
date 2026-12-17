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
    _intersect_height_window,
    _select_site_type,
    infer_fragment_bond_axis,
    place_fragment_on_cluster,
    place_fragments_on_core,
    radii_derived_height_bounds,
)
from scgo.cluster_adsorbate.validation import validate_combined_cluster_structure
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from tests.helpers import oh_template


def _pt3_triangle() -> Atoms:
    return Atoms(
        "Pt3",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.165, 0.0],
        ],
        pbc=False,
    )


def test_radii_derived_height_bounds_positive() -> None:
    core = _pt3_triangle()
    frag = oh_template()
    h_min, h_max = radii_derived_height_bounds(frag, core, anchor_index=0)
    r_o = get_covalent_radius("O")
    r_pt = get_covalent_radius("Pt")
    assert h_min == pytest.approx(0.7 * (r_o + r_pt), abs=1e-12)
    assert h_max == pytest.approx(1.2 * (r_o + r_pt), abs=1e-12)


def test_ranked_placement_succeeds_with_few_attempts() -> None:
    core = _pt3_triangle()
    frag = oh_template()
    cfg = ClusterAdsorbateConfig(max_placement_attempts=20)
    rng = default_rng(42)
    placed = place_fragment_on_cluster(core, frag, rng, cfg, bond_axis=(0, 1))
    assert placed is not None
    assert len(placed) == 2
    assert placed.get_distance(0, 1) == pytest.approx(0.96, abs=1e-6)
    ok, err = validate_combined_cluster_structure(core + placed)
    assert ok, err


def test_multi_fragment_placement_with_relaxation() -> None:
    core = _pt3_triangle()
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
    ok, err = validate_combined_cluster_structure(combined + second)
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
    assert infer_fragment_bond_axis(oh_template(), 0) == (0, 1)
    assert infer_fragment_bond_axis(_ooh_template(), 0) == (0, 1)
    assert infer_fragment_bond_axis(Atoms("O", positions=[[0.0, 0.0, 0.0]]), 0) is None
    assert infer_fragment_bond_axis(molecule("H2O"), 0) is None


def test_omitted_bond_axis_points_oh_hydrogen_outward() -> None:
    core = _pt3_triangle()
    placed = place_fragment_on_cluster(
        core,
        oh_template(),
        default_rng(3),
        ClusterAdsorbateConfig(max_placement_attempts=20),
    )
    assert placed is not None
    assert _hydrogen_points_outward(core, placed)


def test_explicit_bond_axis_is_not_replaced() -> None:
    core = _pt3_triangle()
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
            _pt3_triangle(),
            oh_template(),
            default_rng(5),
            ClusterAdsorbateConfig(max_placement_attempts=2),
        )
    assert placed is None
    assert "max_placement_attempts" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=logger_name):
        place_fragment_on_cluster(
            _pt3_triangle(),
            oh_template(),
            default_rng(5),
            ClusterAdsorbateConfig(max_placement_attempts=2),
        )
    assert "max_placement_attempts=2" in caplog.text
    assert "bond_axis=(0, 1)" in caplog.text


def test_surface_site_cache_reuses_hull_for_identical_core() -> None:
    from unittest.mock import patch

    from scgo.cluster_adsorbate import sites as sites_mod

    core = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.165, 0.0],
            [1.25, 0.722, 2.0],
        ],
        pbc=False,
    )
    with patch.object(
        sites_mod,
        "compute_surface_site_candidates",
        wraps=sites_mod.compute_surface_site_candidates,
    ) as mocked:
        first = sites_mod.get_or_compute_surface_site_candidates(core)
        second = sites_mod.get_or_compute_surface_site_candidates(core)
        assert first is second
        assert mocked.call_count == 1


def test_radii_bounds_and_height_window_validation() -> None:
    core = _pt3_triangle()
    oh = oh_template()
    with pytest.raises(SCGOValidationError, match="anchor_index"):
        radii_derived_height_bounds(oh, core, anchor_index=5)
    with pytest.raises(SCGOValidationError, match="site_index"):
        radii_derived_height_bounds(oh, core, anchor_index=0, site_index=5)
    with pytest.raises(SCGOValidationError, match="anchor_index"):
        infer_fragment_bond_axis(oh, anchor_index=-1)
    assert _intersect_height_window(1.5, 2.5, 3.5, None) == (2.5, 2.5)
    assert _intersect_height_window(1.5, 2.5, None, 1.0) == (1.5, 1.5)


def test_place_fragments_on_core_mixed_lengths_with_bond_axis() -> None:
    """Monatomic fragments ignore multi-atom bond_axis in mixed fragment lists."""
    core = _pt3_triangle()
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
    ok, err = validate_combined_cluster_structure(combined)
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
        ok, err = validate_combined_cluster_structure(core + frag)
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
