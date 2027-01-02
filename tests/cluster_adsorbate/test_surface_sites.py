"""Tests for convex-hull, planar-layer, and orbit-deduped adsorption site discovery."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, graphene
from ase.cluster import Octahedron
from numpy.random import Generator

from scgo.cluster_adsorbate.sites import (
    SurfaceSiteCandidate,
    clear_surface_site_cache,
    compute_surface_site_candidates,
    count_site_candidates,
    dedupe_sites_by_point_group_orbits,
    filter_sites_to_outward,
    get_or_compute_planar_layer_site_candidates,
    get_or_compute_surface_site_candidates,
    planar_layer_site_candidates,
)
from tests.helpers import planar_co4_square, water_c2v_atoms


def test_planar_layer_site_candidates_for_graphene() -> None:
    layer = graphene(size=(2, 2, 1), vacuum=8.0)
    sites = planar_layer_site_candidates(layer, surface_normal_axis=2)
    assert count_site_candidates(sites) > 0
    assert len(sites["vertex"]) == len(layer)
    assert [s.site_index for s in sites["vertex"]] == list(range(len(layer)))
    assert all(np.allclose(s.normal, [0.0, 0.0, 1.0]) for s in sites["vertex"])
    assert all(np.allclose(s.normal, [0.0, 0.0, 1.0]) for s in sites["edge"])

    # A 2x2 periodic graphene supercell has 8 atoms x 3 bonds / 2 = 12 unique
    # C-C bridge sites, including bonds crossing the periodic cell boundaries.
    assert len(sites["edge"]) == 12
    anchors = [tuple(np.round(s.anchor, 6)) for s in sites["edge"]]
    assert len(set(anchors)) == 12

    # Hollow (facet) sites: a 2x2 graphene supercell has 4 hexagon-centre
    # hollow sites at 1.42 A from each of their 3 nearest C atoms.
    assert len(sites["facet"]) == 4
    pos = layer.get_positions()
    for facet in sites["facet"]:
        assert np.allclose(facet.normal, [0.0, 0.0, 1.0])
        in_plane = pos[:, :2]
        min_d = float(np.min(np.linalg.norm(in_plane - facet.anchor[:2], axis=1)))
        assert min_d == pytest.approx(1.42, abs=1e-2)
    facet_anchors = [tuple(np.round(f.anchor, 6)) for f in sites["facet"]]
    assert len(set(facet_anchors)) == len(facet_anchors)


def test_planar_and_empty_site_edge_cases() -> None:
    """Collinear/empty layers yield no hollows; periodic planar layers return empty 3D hull."""
    collinear = Atoms("C2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    col_sites = planar_layer_site_candidates(collinear, surface_normal_axis=2)
    assert len(col_sites["facet"]) == 0
    assert len(col_sites["vertex"]) == 2

    assert count_site_candidates(planar_layer_site_candidates(Atoms())) == 0

    layer = graphene(size=(2, 2, 1), vacuum=8.0)
    assert count_site_candidates(compute_surface_site_candidates(layer)) == 0


def test_get_or_compute_planar_layer_site_candidates_caches() -> None:
    """The cached getter reuses frozen candidates while returning a fresh outer dict."""
    layer = graphene(size=(2, 2, 1), vacuum=8.0)
    a = get_or_compute_planar_layer_site_candidates(layer, surface_normal_axis=2)
    b = get_or_compute_planar_layer_site_candidates(layer, surface_normal_axis=2)
    assert a is not b
    assert len(a["facet"]) == 4
    assert all(
        x is y for st, cands in a.items() for x, y in zip(cands, b[st], strict=True)
    )

    # Clearing the surface-site cache also clears the planar-layer cache.
    clear_surface_site_cache()
    c = get_or_compute_planar_layer_site_candidates(layer, surface_normal_axis=2)
    assert c["facet"][0] is not a["facet"][0]


def test_filter_sites_to_outward_drops_downward_normals() -> None:
    """A slab-slice hull yields downward normals; the filter must remove them."""
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=6.0, orthogonal=True)
    pos = slab.get_positions()
    z_top = float(np.max(pos[:, 2]))
    slice_indices = [i for i, p in enumerate(pos) if p[2] >= z_top - 2.5]
    top_slice = slab[slice_indices].copy()

    unfiltered = compute_surface_site_candidates(top_slice)
    assert count_site_candidates(unfiltered) > 0
    all_unfiltered = [c for entries in unfiltered.values() for c in entries]
    assert any(float(c.normal[2]) <= 0.0 for c in all_unfiltered)

    top_layer_z_min = float(np.min(top_slice.get_positions()[:, 2]))
    filtered = filter_sites_to_outward(
        unfiltered, axis=2, top_layer_z_min=top_layer_z_min
    )
    assert count_site_candidates(filtered) > 0
    all_filtered = [c for entries in filtered.values() for c in entries]
    assert all(float(c.normal[2]) > 0.0 for c in all_filtered)
    assert all(float(c.anchor[2]) >= top_layer_z_min for c in all_filtered)

    # The cached input dict must never be mutated in place.
    assert count_site_candidates(unfiltered) > count_site_candidates(filtered)


def test_linear_cluster_edge_normal_is_perpendicular_to_chain_axis() -> None:
    """Linear clusters must emit an edge normal perpendicular to the chain axis."""
    for axis_vec in ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]):
        axis = np.asarray(axis_vec, dtype=float)
        chain = Atoms(
            "Pt4",
            positions=[k * 2.5 * axis for k in range(4)],
            pbc=False,
        )
        sites = compute_surface_site_candidates(chain)
        # Linear N=4 core emits 2 axial endpoint vertices + 2*(N-2) +/-perp interior vertices = 6.
        assert len(sites["vertex"]) == 6
        assert {v.site_index for v in sites["vertex"]} == {0, 1, 2, 3}
        # Linear N=4 core emits 2*(N-1) = 6 adjacent-atom bridge sites with +/- normals.
        assert len(sites["edge"]) == 6
        for edge in sites["edge"]:
            assert np.linalg.norm(edge.normal) == pytest.approx(1.0, abs=1e-10)
            assert abs(float(np.dot(edge.normal, axis))) < 1e-10
        for idx in range(0, len(sites["edge"]), 2):
            assert np.allclose(sites["edge"][idx].anchor, sites["edge"][idx + 1].anchor)
            assert np.allclose(
                sites["edge"][idx].normal, -sites["edge"][idx + 1].normal
            )


def test_non_periodic_planar_cluster_emits_both_facet_normals() -> None:
    """Free-standing planar clusters (xy square and yz Co4) expose both +/- facet normals."""
    square = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 2.5, 0.0], [0.0, 2.5, 0.0]],
        pbc=False,
    )
    sites = compute_surface_site_candidates(square)
    assert len(sites["facet"]) == 2
    assert np.allclose(sites["facet"][0].normal, -sites["facet"][1].normal)

    planar_sites = compute_surface_site_candidates(planar_co4_square())
    assert len(planar_sites["facet"]) == 2
    normals = [site.normal for site in planar_sites["facet"]]
    assert all(
        abs(float(np.dot(n, [1.0, 0.0, 0.0]))) == pytest.approx(1.0, abs=1e-6)
        for n in normals
    )
    assert np.allclose(normals[0], -normals[1], atol=1e-6)


def test_surface_site_cache_distinguishes_pbc() -> None:
    """Identical planar positions with different PBC must not collide in cache."""
    pos = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 2.5, 0.0], [0.0, 2.5, 0.0]]
    gas_square = Atoms("Pt4", positions=pos, cell=[10.0, 10.0, 10.0], pbc=False)
    slab_square = Atoms(
        "Pt4", positions=pos, cell=[10.0, 10.0, 10.0], pbc=[True, True, False]
    )
    gas_sites = get_or_compute_surface_site_candidates(gas_square)
    slab_sites = get_or_compute_surface_site_candidates(slab_square)
    assert count_site_candidates(gas_sites) > 0
    assert count_site_candidates(slab_sites) == 0


def test_planar_hollow_sites_on_buckled_shifted_periodic_slab() -> None:
    """Shifting atoms outside [0, 1) and buckling z preserves all periodic hollows."""
    from ase.geometry import get_distances

    # 1) Shifted graphene still yields all 12 periodic bridges and 4 hollows.
    graphene_layer = graphene(size=(2, 2, 1), vacuum=8.0)
    gpos = graphene_layer.get_positions().copy()
    gpos[:, 0] += 7.3
    gpos[:, 1] -= 5.1
    graphene_layer.set_positions(gpos)
    gsites = planar_layer_site_candidates(graphene_layer, surface_normal_axis=2)
    assert len(gsites["edge"]) == 12
    assert len(gsites["facet"]) == 4

    # 2) On a shifted, buckled triangular fcc(111) monolayer (unique 3-fold hollows),
    # each hollow's z equals the mean z of its 3 true MIC nearest neighbors.
    layer = fcc111("Pt", size=(2, 2, 1), vacuum=8.0)
    pos = layer.get_positions().copy()
    pos[:, 0] += 7.3
    pos[:, 1] -= 5.1
    pos[:, 2] += np.linspace(0.0, 0.4, len(pos))
    layer.set_positions(pos)

    sites = planar_layer_site_candidates(layer, surface_normal_axis=2)
    assert len(sites["facet"]) == 8

    cell = layer.cell.array
    pbc = layer.get_pbc()
    flat_atoms = pos.copy()
    flat_atoms[:, 2] = 0.0
    for facet in sites["facet"]:
        q = np.array([[facet.anchor[0], facet.anchor[1], 0.0]], dtype=float)
        _, dists = get_distances(q, flat_atoms, cell=cell, pbc=pbc)
        nearest3 = np.argsort(dists[0])[:3]
        expected_z = float(np.mean(pos[nearest3, 2]))
        assert facet.anchor[2] == pytest.approx(expected_z, abs=1e-6)


def test_surface_site_candidate_counts_for_tetrahedron() -> None:
    core = Atoms(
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
    candidates = compute_surface_site_candidates(core)
    assert len(candidates["vertex"]) == 4
    assert len(candidates["edge"]) == 6
    assert len(candidates["facet"]) == 4


def test_octahedron_site_orbit_dedupe_and_opt_in_cache() -> None:
    atoms = Octahedron("Pt", 2)
    atoms.center()
    raw = compute_surface_site_candidates(atoms)
    raw_n = count_site_candidates(raw)
    assert raw_n > 0 and len(raw["vertex"]) == 6
    assert count_site_candidates(get_or_compute_surface_site_candidates(atoms)) == raw_n

    deduped = dedupe_sites_by_point_group_orbits(raw, atoms, tol=1e-2)
    assert len(deduped["vertex"]) == 1
    assert count_site_candidates(deduped) < raw_n
    cached_deduped = get_or_compute_surface_site_candidates(
        atoms, dedupe_symmetry_orbits=True, symmetry_tol=1e-2
    )
    assert count_site_candidates(cached_deduped) == count_site_candidates(deduped)


def test_site_cache_distinguishes_heterometallic_species_when_deduping() -> None:
    """Identical positions with different species must not collide in orbit cache."""
    homo = Octahedron("Pt", 2)
    homo.center()
    hetero = homo.copy()
    hetero.symbols[0] = "Au"

    homo_sites = get_or_compute_surface_site_candidates(
        homo, dedupe_symmetry_orbits=True, symmetry_tol=1e-2
    )
    hetero_sites = get_or_compute_surface_site_candidates(
        hetero, dedupe_symmetry_orbits=True, symmetry_tol=1e-2
    )
    assert len(homo_sites["vertex"]) == 1
    assert len(hetero_sites["vertex"]) > len(homo_sites["vertex"])


def test_dedupe_sites_by_point_group_orbits_compares_normals() -> None:
    """Inequivalent normals at the same anchor are preserved; equivalent ones collapse."""
    water = water_c2v_atoms()  # C2v keeps z invariant, maps +x <-> -x
    origin = np.zeros(3, dtype=float)
    from typing import Literal

    raw: dict[Literal["vertex", "edge", "facet"], list[SurfaceSiteCandidate]] = {
        "vertex": [
            SurfaceSiteCandidate("vertex", origin, np.array([0.0, 0.0, 1.0])),
            SurfaceSiteCandidate("vertex", origin, np.array([0.0, 0.0, -1.0])),
            SurfaceSiteCandidate("vertex", origin, np.array([1.0, 0.0, 0.0])),
            SurfaceSiteCandidate("vertex", origin, np.array([-1.0, 0.0, 0.0])),
        ],
        "edge": [],
        "facet": [],
    }
    deduped = dedupe_sites_by_point_group_orbits(raw, water, tol=1e-2)
    # +z and -z stay distinct; +x and -x collapse to 1 -> 3 total candidates.
    assert len(deduped["vertex"]) == 3


def test_asymmetric_core_keeps_all_sites(rng: Generator) -> None:
    atoms = Atoms("Cu6", positions=rng.normal(size=(6, 3)))
    raw = compute_surface_site_candidates(atoms)
    deduped = dedupe_sites_by_point_group_orbits(raw, atoms, tol=1e-3)
    assert count_site_candidates(deduped) == count_site_candidates(raw)


def test_fcc111_fcc100_fcc110_and_fcc211_surface_site_discovery() -> None:
    """Surface site discovery exposes expected top/bridge/hollow sites across Miller facets."""
    from ase.build import fcc100, fcc110, fcc211

    from scgo.cluster_adsorbate.sites import slab_surface_layer

    # 1) Cu(111): 16 vertices, 48 bridges, 32 3-fold hollows (16 fcc + 16 hcp)
    cu111 = fcc111("Cu", size=(4, 4, 3), vacuum=10.0)
    layer111 = slab_surface_layer(cu111, axis=2)
    sites111 = planar_layer_site_candidates(layer111, surface_normal_axis=2)
    assert len(sites111["vertex"]) == 16
    assert len(sites111["edge"]) == 48
    assert len(sites111["facet"]) == 32

    # 2) Cu(100): 16 vertices, 32 NN bridges (no diagonal bridges!), 16 4-fold hollows
    cu100 = fcc100("Cu", size=(4, 4, 3), vacuum=10.0)
    layer100 = slab_surface_layer(cu100, axis=2)
    sites100 = planar_layer_site_candidates(layer100, surface_normal_axis=2)
    assert len(sites100["vertex"]) == 16
    assert len(sites100["edge"]) == 32
    assert len(sites100["facet"]) == 16

    # 3) Cu(110): 16 vertices, 32 bridges (16 short ~2.55 A + 16 long ~3.61 A), 16 4-fold hollows
    cu110 = fcc110("Cu", size=(4, 4, 4), vacuum=10.0)
    layer110 = slab_surface_layer(cu110, axis=2)
    sites110 = planar_layer_site_candidates(layer110, surface_normal_axis=2)
    assert len(sites110["vertex"]) == 16
    assert len(sites110["edge"]) == 32
    assert len(sites110["facet"]) == 16

    # 4) Cu(211) stepped surface: single and doubled supercells expose step + terrace atoms
    for nx_step, expected_exposed in ((3, 9), (6, 18)):
        cu211 = fcc211("Cu", size=(nx_step, 3, 4), vacuum=10.0)
        layer211 = slab_surface_layer(cu211, axis=2)
        assert len(layer211) == expected_exposed
        sites211 = planar_layer_site_candidates(layer211, surface_normal_axis=2)
        assert len(sites211["vertex"]) == expected_exposed
        assert len(sites211["edge"]) > nx_step
        assert len(sites211["facet"]) > 0


def test_cached_surface_sites_are_immutable_and_isolated() -> None:
    """Mutating returned site dicts/lists or arrays must not poison cached site entries."""
    from unittest.mock import patch

    from scgo.cluster_adsorbate import sites as sites_mod

    clear_surface_site_cache()
    core = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
        ],
        pbc=False,
    )
    with patch.object(
        sites_mod,
        "compute_surface_site_candidates",
        wraps=sites_mod.compute_surface_site_candidates,
    ) as mocked:
        first = get_or_compute_surface_site_candidates(core)
        n_verts = len(first["vertex"])
        assert n_verts == 4
        with pytest.raises(ValueError, match="read-only"):
            first["vertex"][0].anchor[0] = 999.0
        with pytest.raises(ValueError, match="read-only"):
            first["vertex"][0].normal[0] = 999.0
        first["vertex"].clear()
        second = get_or_compute_surface_site_candidates(core)
        assert first is not second and len(second["vertex"]) == n_verts
        assert mocked.call_count == 1

    # Species-aware cache key: same-coordinate planar H4 and Ba4 must not collide.
    sq_pos = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 2.5, 0.0], [0.0, 2.5, 0.0]]
    h4_sites = get_or_compute_surface_site_candidates(Atoms("H4", positions=sq_pos))
    ba4_sites = get_or_compute_surface_site_candidates(Atoms("Ba4", positions=sq_pos))
    assert len(ba4_sites["edge"]) > len(h4_sites["edge"])


def test_planar_pt7_center_atom_is_vertex_and_hollows_are_facets() -> None:
    """Planar Pt7 marks center+perimeter atoms as vertices and 6 triangles as facets."""
    r = 2.75
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    coords = [[0.0, 0.0, 0.0]] + [
        [r * float(np.cos(a)), r * float(np.sin(a)), 0.0] for a in angles
    ]
    pt7 = Atoms("Pt7", positions=coords, pbc=False)
    sites = compute_surface_site_candidates(pt7)
    vertex_indices = {c.site_index for c in sites["vertex"]}
    assert vertex_indices == set(range(7))
    # 6 Delaunay triangles x 2 sides (+/-z) = 12 true 3-fold hollow facet sites.
    assert len(sites["facet"]) == 12
    for facet in sites["facet"]:
        assert float(np.linalg.norm(facet.anchor - pt7.positions[0])) > 1.0


def test_linear_pt3_interior_vertices_and_convex_planar_rhombus_delaunay() -> None:
    """Linear Pt3 emits +/-perp vertices on interior atom; planar Pt4 rhombus discovers diagonal & 3-fold hollows."""
    chain3 = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        pbc=False,
    )
    lin_sites = compute_surface_site_candidates(chain3)
    assert len(lin_sites["vertex"]) == 4
    interior_verts = [v for v in lin_sites["vertex"] if v.site_index == 1]
    assert len(interior_verts) == 2
    assert np.allclose(interior_verts[0].normal, -interior_verts[1].normal)
    assert abs(float(np.dot(interior_verts[0].normal, [1.0, 0.0, 0.0]))) < 1e-10

    # Planar Pt4 rhombus (60 deg interior angle, side=2.5 A, short diagonal=2.5 A).
    a = 2.5
    rhombus = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [a, 0.0, 0.0],
            [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [1.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
        ],
        pbc=False,
    )
    rh_sites = compute_surface_site_candidates(rhombus)
    # 2 equilateral 3-fold triangles x (+/-z) = 4 facets (not 1 centroid).
    assert len(rh_sites["facet"]) == 4
    # 4 perimeter radial edges + 1 bonded short diagonal x (+/-z) = 6 edges.
    assert len(rh_sites["edge"]) == 6
    # Perimeter atoms also receive +/-z on-top vertex sites (4 radial + 4*2 bilateral = 12).
    assert len(rh_sites["vertex"]) == 12
    z_verts = [v for v in rh_sites["vertex"] if abs(float(v.normal[2])) > 0.99]
    assert len(z_verts) == 8


def test_periodic_wrap_boundary_tolerance_1d_and_2d() -> None:
    """Fractional values within WRAP_EPS of 0/1 wrap to 0.0 in both 1D and 2D."""
    from scgo.cluster_adsorbate.sites import _planar_periodic_setup
    from scgo.utils.geometry_math import wrap_fractional_coords

    frac = np.array([[-1e-9, 1.0 - 1e-9], [1e-9, 0.5], [-0.25, 1.25]], dtype=float)
    wrapped = wrap_fractional_coords(frac)
    np.testing.assert_allclose(
        wrapped, [[0.0, 0.0], [0.0, 0.5], [0.75, 0.25]], atol=1e-12
    )

    # 1D periodic ribbon with an atom at x = -1e-9 wraps consistently with wrap_2d.
    ribbon = Atoms(
        "Pt2",
        positions=[[-1e-9, 0.0, 5.0], [2.5, 0.0, 5.0]],
        cell=[5.0, 12.0, 12.0],
        pbc=(True, False, False),
    )
    setup = _planar_periodic_setup(ribbon, ribbon.get_positions(), axis=2)
    assert setup.periodic_dim == 1
    np.testing.assert_allclose(
        setup.wrapped_proj[0], setup.wrap_2d(ribbon.get_positions()[0, :2]), atol=1e-12
    )
    assert setup.wrapped_proj[0, 0] == pytest.approx(0.0, abs=1e-8)
