"""Tests for geometry helper functions in scgo.initialization.geometry_helpers."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.cluster import Octahedron
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii
from numpy.random import Generator
from scipy.spatial import ConvexHull

from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.geometry_helpers import (
    _check_composition_feasibility,
    _classify_seed_geometry,
    _compute_composition_delta,
    _compute_facet_properties,
    _generate_batch_positions_on_convex_hull,
    _sort_atoms_by_element,
    analyze_disconnection,
    compute_bond_distance_params,
    get_largest_facets,
    place_multi_atom_seed_on_facet,
    reorder_cluster_to_composition,
    resolve_cluster_extent,
    try_convex_hull,
)
from scgo.initialization.initialization_config import (
    CONNECTIVITY_FACTOR,
    CONNECTIVITY_SUGGESTION_BUFFER,
)
from scgo.initialization.initializers import compute_cell_side
from scgo.utils.geometry_math import rotation_matrix_axis_angle
from tests.helpers import create_paired_rngs


class TestComputeBondDistanceParams:
    """Unit tests for compute_bond_distance_params."""

    def test_basic_output(self) -> None:
        """Known inputs produce expected bond_distance and connectivity bounds."""
        max_existing = 1.3
        avg_new = 1.2
        cf = 1.4
        mdf = 0.5
        prs = 1.2
        bond_distance, min_dist, max_conn = compute_bond_distance_params(
            max_existing, avg_new, cf, mdf, prs
        )
        base = max_existing + avg_new
        expected_max_conn = base * cf
        expected_min_dist = base * mdf
        expected_target = base * min(prs, cf)
        expected_bond = max(expected_min_dist, min(expected_target, expected_max_conn))
        assert max_conn == pytest.approx(expected_max_conn)
        assert min_dist == pytest.approx(expected_min_dist)
        assert bond_distance == pytest.approx(expected_bond)

    def test_effective_overrides(self) -> None:
        """effective_min_distance and effective_scaling override defaults."""
        bond, min_d, max_c = compute_bond_distance_params(
            1.0,
            1.0,
            1.4,
            0.5,
            1.2,
            effective_min_distance=0.4,
            effective_scaling=1.0,
        )
        base = 2.0
        assert max_c == pytest.approx(base * 1.4)
        assert min_d == pytest.approx(base * 0.4)
        target = base * min(1.0, 1.4)
        assert bond == pytest.approx(max(0.8, min(target, 2.8)))

    def test_clip_to_bounds(self) -> None:
        """bond_distance is clipped between min_dist and max_conn."""
        # placement_radius_scaling > connectivity_factor -> target > max_conn
        bond, min_d, max_c = compute_bond_distance_params(1.0, 1.0, 1.4, 0.5, 2.0)
        assert min_d <= bond <= max_c


class TestAnalyzeDisconnection:
    """Tests for analyze_disconnection function."""

    def test_empty_cluster(self) -> None:
        """Test analyze_disconnection with empty cluster."""
        atoms = Atoms()
        factor, msg = analyze_disconnection(atoms)
        assert factor == pytest.approx(CONNECTIVITY_FACTOR)
        assert msg == "Single atom or empty cluster"

    def test_single_atom(self) -> None:
        """Test analyze_disconnection with single atom."""
        atoms = Atoms("Pt", positions=[[0, 0, 0]])
        factor, msg = analyze_disconnection(atoms)
        assert factor == pytest.approx(CONNECTIVITY_FACTOR)
        assert msg == "Single atom or empty cluster"

    def test_connected_cluster(self) -> None:
        """Test analyze_disconnection with connected cluster."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        factor, msg = analyze_disconnection(atoms)
        assert factor == pytest.approx(CONNECTIVITY_FACTOR)
        assert msg == "Cluster is connected"

    def test_disconnected_cluster_two_components(self) -> None:
        """Test analyze_disconnection with disconnected cluster (2 components)."""
        atoms = Atoms(
            "Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [10, 0, 0], [12.5, 0, 0]]
        )
        factor, msg = analyze_disconnection(atoms)
        expected = (7.5 / (2.0 * get_covalent_radius("Pt"))) * (
            CONNECTIVITY_SUGGESTION_BUFFER
        )
        assert factor == pytest.approx(expected)
        assert "2 disconnected components" in msg
        assert "at distance 7.500Å" in msg

    def test_disconnected_cluster_multiple_components(self) -> None:
        """Test analyze_disconnection with multiple disconnected components."""
        positions = [
            [0, 0, 0],
            [2.5, 0, 0],  # Cluster 1
            [10, 0, 0],
            [12.5, 0, 0],  # Cluster 2
            [20, 0, 0],  # Cluster 3 (single atom)
        ]
        atoms = Atoms("Pt5", positions=positions)
        factor, msg = analyze_disconnection(atoms)
        expected = (7.5 / (2.0 * get_covalent_radius("Pt"))) * (
            CONNECTIVITY_SUGGESTION_BUFFER
        )
        assert factor == pytest.approx(expected)
        assert "3 disconnected components" in msg
        assert "at distance 7.500Å" in msg

    def test_exactly_at_threshold(self) -> None:
        """Test analyze_disconnection at connectivity threshold."""
        r_pt = get_covalent_radius("Pt")
        TEST_FACTOR = 2.5
        threshold = 2 * r_pt * TEST_FACTOR
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [threshold, 0, 0]])
        factor, msg = analyze_disconnection(atoms, connectivity_factor=TEST_FACTOR)
        assert factor == pytest.approx(TEST_FACTOR)
        assert msg == "Cluster is connected"

    def test_very_large_connectivity_factor(self) -> None:
        """Test analyze_disconnection with very large connectivity factor."""
        VERY_LARGE_FACTOR = 10.0
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [10, 0, 0]])
        factor, msg = analyze_disconnection(
            atoms, connectivity_factor=VERY_LARGE_FACTOR
        )
        assert factor == pytest.approx(VERY_LARGE_FACTOR)
        assert msg == "Cluster is connected"

    def test_mixed_elements(self) -> None:
        """Test analyze_disconnection with mixed element types."""
        atoms = Atoms("PtAu", positions=[[0, 0, 0], [10, 0, 0]])
        factor, msg = analyze_disconnection(atoms)
        expected = (
            10.0 / (get_covalent_radius("Pt") + get_covalent_radius("Au"))
        ) * CONNECTIVITY_SUGGESTION_BUFFER
        assert factor == pytest.approx(expected)
        assert "2 disconnected components" in msg
        assert "Pt(0) and Au(1) at distance 10.000Å" in msg

    def test_mic_gap_uses_closest_image(self) -> None:
        """The closest inter-component pair follows ``use_mic``, not bare Cartesian distance."""
        atoms = Atoms(
            "Pt4",
            positions=[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [14.0, 0.0, 0.0],
            ],
            cell=[20.0, 20.0, 20.0],
            pbc=True,
        )
        _, cartesian = analyze_disconnection(atoms, use_mic=False)
        _, mic = analyze_disconnection(atoms, use_mic=True)
        assert "distance 10.000Å" in cartesian
        assert "distance 6.000Å" in mic

    def test_suggested_factor_includes_buffer(self) -> None:
        """Test that suggested factor includes 5% buffer."""
        TEST_FACTOR = 1.5
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [5.0, 0, 0]])
        factor, msg = analyze_disconnection(atoms, connectivity_factor=TEST_FACTOR)
        assert "disconnected" in msg
        assert factor > TEST_FACTOR


class TestGetLargestFacets:
    """Tests for get_largest_facets function."""

    def test_small_cluster_fallback(self) -> None:
        """Test get_largest_facets with small clusters (<4 atoms)."""
        # Single atom
        atoms1 = Atoms("Pt", positions=[[0, 0, 0]])
        facets1 = get_largest_facets(atoms1, n_facets=3)
        assert len(facets1) == 1
        assert len(facets1[0]) == 3  # (centroid, normal, area)
        assert facets1[0][2] == pytest.approx(
            1.0, rel=1e-6
        )  # Area is ~= 1.0 for fallback

        # Two atoms
        atoms2 = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])
        facets2 = get_largest_facets(atoms2, n_facets=3)
        assert len(facets2) == 1
        assert facets2[0][2] == pytest.approx(1.0, rel=1e-6)

        # Three atoms
        atoms3 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0]])
        facets3 = get_largest_facets(atoms3, n_facets=3)
        assert len(facets3) == 1
        assert facets3[0][2] == pytest.approx(1.0, rel=1e-6)

    def test_normal_3d_cluster(self) -> None:
        """Test get_largest_facets with normal 3D cluster."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        facets = get_largest_facets(atoms, n_facets=3)
        assert len(facets) == 3
        for facet in facets:
            assert len(facet) == 3  # (centroid, normal, area)
            assert facet[2] > 0  # Area should be positive
            assert np.linalg.norm(facet[1]) > 0  # Normal should be non-zero

    def test_n_facets_parameter(self) -> None:
        """Test get_largest_facets with different n_facets values."""
        atoms = Atoms(
            "Pt6",
            positions=[
                [1, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
                [0, 0, 1],
                [0, 0, -1],
            ],
        )

        # Request fewer facets than available
        facets1 = get_largest_facets(atoms, n_facets=1)
        assert len(facets1) == 1

        # Request more facets than available (should return all available)
        facets_many = get_largest_facets(atoms, n_facets=100)
        # Should return all available facets (number depends on convex hull)
        assert facets_many
        assert len(facets_many) <= 100  # Should not exceed requested number

    def test_degenerate_geometry_fallback(self) -> None:
        """Test get_largest_facets with degenerate geometries."""
        # Collinear atoms
        atoms_linear = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2], [0, 0, 4]])
        facets = get_largest_facets(atoms_linear, n_facets=3)
        # Should handle gracefully, may return fallback facet
        assert facets

    def test_facets_sorted_by_area(self) -> None:
        """Test that facets are sorted by area (largest first)."""
        atoms = Atoms(
            "Pt8",
            positions=[
                [0, 0, 0],
                [2, 0, 0],
                [0, 2, 0],
                [2, 2, 0],  # Square base
                [0, 0, 2],
                [2, 0, 2],
                [0, 2, 2],
                [2, 2, 2],  # Square top
            ],
        )
        facets = get_largest_facets(atoms, n_facets=5)
        # Areas should be in descending order
        areas = [f[2] for f in facets]
        assert all(areas[i] >= areas[i + 1] for i in range(len(areas) - 1))
        assert facets

    def test_exception_handling(self) -> None:
        """Test get_largest_facets exception handling for ConvexHull failures."""
        # Try with degenerate case that might cause ConvexHull to fail
        # The function should catch exceptions and return fallback
        atoms = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 1e-10], [0, 1e-10, 0]])
        # Should not raise exception, should return fallback facet
        facets = get_largest_facets(atoms, n_facets=3)
        assert facets


class TestPlaceMultiAtomSeedOnFacet:
    """Tests for place_multi_atom_seed_on_facet function."""

    def test_single_atom_seed(self, rng: Generator) -> None:
        """Test placing single atom seed."""
        seed = Atoms("Pt", positions=[[0, 0, 0]])
        target_centroid = np.array([5, 0, 0])
        target_normal = np.array([1, 0, 0])

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=2.5
        )
        assert isinstance(placed, Atoms)
        assert len(placed) == 1
        assert placed.get_chemical_symbols() == ["Pt"]

    def test_multi_atom_seed(self, rng: Generator) -> None:
        """Test placing multi-atom seed."""
        seed = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        target_centroid = np.array([5, 0, 0])
        target_normal = np.array([1, 0, 0])

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=2.5
        )
        assert isinstance(placed, Atoms)
        assert len(placed) == 2
        # Seed should be translated/rotated, so positions should change
        assert not np.allclose(placed.get_positions(), seed.get_positions())

    def test_parallel_normals_edge_case(self) -> None:
        """Multi-atom seed whose outward normal parallels target_normal rotates 180°."""
        # Asymmetric Pt4 pyramid whose largest facet lies at x=0 with outward normal [1, 0, 0]
        seed = Atoms(
            "Pt4",
            positions=[
                [0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 1.5, 2.6],
                [-1.0, 1.5, 0.87],
            ],
        )
        _, seed_normal, _ = get_largest_facets(seed, n_facets=1)[0]
        assert np.allclose(seed_normal, [1.0, 0.0, 0.0], atol=1e-6)

        target_centroid = np.array([5.0, 0.0, 0.0])
        target_normal = np.array([1.0, 0.0, 0.0])
        bond_distance = 2.5

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=bond_distance
        )
        assert isinstance(placed, Atoms)
        assert len(placed) == 4
        placed_pos = placed.get_positions()
        assert np.all(np.isfinite(placed_pos))

        # Rigid transformation preserves internal bond lengths while placing facet at bond_distance
        seed_d01 = float(np.linalg.norm(seed.positions[1] - seed.positions[0]))
        placed_d01 = float(np.linalg.norm(placed_pos[1] - placed_pos[0]))
        assert placed_d01 == pytest.approx(seed_d01, abs=1e-6)

        new_centroid, new_normal, _ = get_largest_facets(placed, n_facets=1)[0]
        assert float(np.dot(new_normal, target_normal)) == pytest.approx(-1.0, abs=1e-6)
        assert float(np.linalg.norm(new_centroid - target_centroid)) == pytest.approx(
            bond_distance, abs=1e-6
        )

    def test_very_large_bond_distance(self, rng: Generator) -> None:
        """Test placement with very large bond distance."""
        seed = Atoms("Pt", positions=[[0, 0, 0]])
        target_centroid = np.array([0, 0, 0])
        target_normal = np.array([1, 0, 0])

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=100.0
        )
        assert isinstance(placed, Atoms)
        # Position should be far from target centroid
        pos = placed.get_positions()[0]
        distance = np.linalg.norm(pos - target_centroid)
        assert distance > 50.0

    def test_empty_seed_handling(self, rng: Generator) -> None:
        """Test handling of empty seed returns an empty copy."""
        seed = Atoms()
        target_centroid = np.array([0, 0, 0])
        target_normal = np.array([1, 0, 0])

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=2.5
        )
        assert len(placed) == 0

    def test_antiparallel_180_degree_rotation(self) -> None:
        """When seed normal equals target normal (180° to -target), seed must rotate 180°."""
        # Asymmetric pyramid whose largest facet is its base at z=0 with normal [0, 0, -1]
        seed = Atoms(
            "Pt4",
            positions=[
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [1.5, 2.6, 0.0],
                [1.5, 0.87, 1.0],
            ],
        )
        _, seed_normal, _ = get_largest_facets(seed, n_facets=1)[0]
        # Target normal equals seed_normal, so -target_normal is 180° opposite to seed_normal
        target_centroid = np.array([10.0, 0.0, 0.0])
        target_normal = seed_normal.copy()
        bond_distance = 2.5

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=bond_distance
        )
        new_centroid, new_normal, _ = get_largest_facets(placed, n_facets=1)[0]

        # Largest facet normal must now point opposite to target_normal (dot == -1)
        assert float(np.dot(new_normal, target_normal)) == pytest.approx(-1.0, abs=1e-6)
        # Rotated facet centroid must sit at target_centroid + target_normal * bond_distance
        expected_centroid = target_centroid + target_normal * bond_distance
        assert np.allclose(new_centroid, expected_centroid, atol=1e-6)

        # Unnormalized target_normal must produce the exact same placement
        placed_unnorm = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal * 4.0, bond_distance=bond_distance
        )
        assert np.allclose(
            placed.get_positions(), placed_unnorm.get_positions(), atol=1e-6
        )

    def test_rotation_and_translation(self, rng: Generator) -> None:
        """Test that seed is properly rotated and translated."""
        # Create a seed with clear orientation
        seed = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 0]])

        target_centroid = np.array([10, 10, 10])
        target_normal = np.array([0, 0, 1])

        placed = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=3.0
        )

        # Check that structure changed
        assert not np.allclose(placed.get_positions(), seed.get_positions())
        # Check that all atoms are still present
        assert len(placed) == 3
        assert placed.get_chemical_symbols() == seed.get_chemical_symbols()

    @pytest.mark.reproducibility
    def test_reproducibility(self, rng: Generator) -> None:
        """Test that same RNG produces same placement."""
        seed = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        target_centroid = np.array([5, 0, 0])
        target_normal = np.array([1, 0, 0])

        placed1 = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=2.5
        )
        placed2 = place_multi_atom_seed_on_facet(
            seed, target_centroid, target_normal, bond_distance=2.5
        )

        # Positions should be identical
        assert np.allclose(placed1.get_positions(), placed2.get_positions())


class TestGenerateBatchPositionsOnConvexHull:
    """Tests for _generate_batch_positions_on_convex_hull function."""

    def test_small_cluster_returns_empty(self, rng: Generator) -> None:
        """Test that clusters with <4 atoms return empty list."""
        # Test with 1 atom
        atoms1 = Atoms("Pt", positions=[[0, 0, 0]])
        result1 = _generate_batch_positions_on_convex_hull(
            atoms1, n_candidates=5, bond_distance=2.0, rng=rng
        )
        assert result1 == []

        # Test with 2 atoms
        atoms2 = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])
        result2 = _generate_batch_positions_on_convex_hull(
            atoms2, n_candidates=5, bond_distance=2.0, rng=rng
        )
        assert result2 == []

        # Test with 3 atoms
        atoms3 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0]])
        result3 = _generate_batch_positions_on_convex_hull(
            atoms3, n_candidates=5, bond_distance=2.0, rng=rng
        )
        assert result3 == []

    def test_tetrahedral_cluster_generates_candidates(self, rng: Generator) -> None:
        """Test that a tetrahedral cluster (4 atoms) generates candidates."""
        # Create a tetrahedral cluster
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )

        candidates = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=10, bond_distance=2.0, rng=rng
        )

        # Should generate some candidates (tetrahedron has 4 facets)
        assert len(candidates) > 0
        assert len(candidates) <= 10  # Should not exceed n_candidates
        assert len(candidates) <= 4  # Tetrahedron has 4 facets

        # All candidates should be 3D positions
        for candidate in candidates:
            assert isinstance(candidate, np.ndarray)
            assert candidate.shape == (3,)

    def test_batch_size_limited_by_facets(self, rng: Generator) -> None:
        """Test that batch size is limited by number of facets."""
        # Create a larger cluster (octahedron-like, 6 atoms)
        atoms = Atoms(
            "Pt6",
            positions=[
                [0, 0, 2],
                [2, 0, 0],
                [0, 2, 0],
                [-2, 0, 0],
                [0, -2, 0],
                [0, 0, -2],
            ],
        )

        # Request more candidates than facets
        candidates = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=100, bond_distance=2.0, rng=rng
        )

        # Should not exceed actual number of facets
        # Octahedron has 8 facets, but we might get fewer due to selection
        assert len(candidates) <= 100
        assert len(candidates) > 0

    def test_batch_size_limited_by_request(self, rng: Generator) -> None:
        """Test that batch size is limited by n_candidates parameter."""
        # Create a larger cluster with many facets
        atoms = Atoms(
            "Pt10",
            positions=[
                [0, 0, 0],
                [2, 0, 0],
                [0, 2, 0],
                [-2, 0, 0],
                [0, -2, 0],
                [1, 1, 1],
                [-1, -1, -1],
                [1, -1, 1],
                [-1, 1, -1],
                [0, 0, 2],
            ],
        )

        # Request fewer candidates than facets
        candidates = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=3, bond_distance=2.0, rng=rng
        )

        # Should not exceed n_candidates
        assert len(candidates) <= 3
        assert len(candidates) > 0

    def test_candidates_are_reasonable_distances(self, rng: Generator) -> None:
        """Test that generated candidates are at reasonable distances."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )

        bond_distance = 2.5
        candidates = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=10, bond_distance=bond_distance, rng=rng
        )

        center = atoms.get_center_of_mass()

        for candidate in candidates:
            # Distance from center should be reasonable
            dist = np.linalg.norm(candidate - center)
            # Should be roughly around bond_distance (with some variation)
            assert dist > 0.5  # Not too close
            assert dist < 10.0  # Not too far

    @pytest.mark.reproducibility
    def test_reproducibility(self, rng: Generator) -> None:
        """Test that same RNG produces same batch of candidates."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )

        rng1, rng2 = create_paired_rngs(42)

        candidates1 = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=5, bond_distance=2.0, rng=rng1
        )
        candidates2 = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=5, bond_distance=2.0, rng=rng2
        )

        # Should generate same number of candidates
        assert len(candidates1) == len(candidates2)

        # Positions should be identical (within numerical precision)
        for c1, c2 in zip(candidates1, candidates2, strict=True):
            assert np.allclose(c1, c2)

    def test_connectivity_constraints(self, rng: Generator) -> None:
        """Test that connectivity constraints are respected."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )

        min_connectivity_dist = 1.0
        max_connectivity_dist = 5.0

        candidates = _generate_batch_positions_on_convex_hull(
            atoms,
            n_candidates=5,
            bond_distance=3.0,
            rng=rng,
            min_connectivity_dist=min_connectivity_dist,
            max_connectivity_dist=max_connectivity_dist,
        )

        # All candidates should be generated (constraints should be handled internally)
        assert len(candidates) > 0

        # Verify candidates are reasonable
        for candidate in candidates:
            assert isinstance(candidate, np.ndarray)
            assert candidate.shape == (3,)


class TestResolveClusterExtentVertices:
    """Tests for resolve_cluster_extent(...).vertices."""

    def test_single_atom_is_insufficient(self) -> None:
        """Single atom has kind 'insufficient' and vertex [0]."""
        atoms = Atoms("Pt", positions=[[0, 0, 0]])
        extent = resolve_cluster_extent(atoms.get_positions())
        assert extent.kind == "insufficient"
        assert extent.vertices.dtype == np.intp
        assert list(extent.vertices) == [0]

    def test_dimer_returns_both_endpoints(self) -> None:
        """Linear dimers expose both atom indices as extent vertices."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2, 0, 0]])
        extent = resolve_cluster_extent(atoms.get_positions())
        assert extent.kind == "linear"
        assert set(extent.vertices) == {0, 1}

    def test_tetrahedron_returns_four_vertices(self) -> None:
        """Tetrahedron has 4 hull vertices (all atoms)."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        extent = resolve_cluster_extent(atoms.get_positions())
        assert extent.kind == "3d"
        assert extent.vertices.dtype == np.intp
        assert len(extent.vertices) == 4
        assert set(extent.vertices) == {0, 1, 2, 3}

    def test_vertices_are_valid_atom_indices(self) -> None:
        """Vertex indices are in [0, len(atoms))."""
        atoms = Atoms(
            "Pt6",
            positions=[
                [0, 0, 2],
                [2, 0, 0],
                [0, 2, 0],
                [-2, 0, 0],
                [0, -2, 0],
                [0, 0, -2],
            ],
        )
        idx = resolve_cluster_extent(atoms.get_positions()).vertices
        assert len(idx) <= 6
        assert np.all((idx >= 0) & (idx < 6))


class TestGeneratePositionsAllFacets:
    """Tests for _generate_positions_all_facets (all-facets mode)."""

    def test_small_cluster_returns_empty(self, rng: Generator) -> None:
        """Clusters with <4 atoms return empty list."""
        for n in (1, 2, 3):
            atoms = Atoms("Pt" + str(n), positions=[[i, 0, 0] for i in range(n)])
            result = _generate_batch_positions_on_convex_hull(
                atoms, n_candidates=0, bond_distance=2.0, rng=rng, use_all_facets=True
            )
            assert result == []

    def test_one_per_facet_deterministic(self, rng: Generator) -> None:
        """All-facets returns one position per facet; tetrahedron has 4."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        result = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=0, bond_distance=2.0, rng=rng, use_all_facets=True
        )
        assert len(result) == 4
        for pos in result:
            assert isinstance(pos, np.ndarray)
            assert pos.shape == (3,)

    @pytest.mark.reproducibility
    def test_reproducibility_same_rng(self, rng: Generator) -> None:
        """Same RNG yields identical all-facets positions."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        rng1, rng2 = create_paired_rngs(42)
        a = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=0, bond_distance=2.0, rng=rng1, use_all_facets=True
        )
        b = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=0, bond_distance=2.0, rng=rng2, use_all_facets=True
        )
        assert len(a) == len(b)
        for p, q in zip(a, b, strict=True):
            assert np.allclose(p, q)


class TestZeroAreaFacetsAndGuards:
    """Tests for zero-area hull simplices and n_candidates <= 0."""

    def test_compute_facet_properties_handles_zero_area_simplex(self) -> None:
        """Collinear simplex produces finite unit normal and zero area, never NaN."""
        atoms = Atoms(
            "Pt5",
            positions=[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [1.0, 0.5, 2.0],
            ],
        )
        fake_hull = SimpleNamespace(
            simplices=np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]),
            equations=np.array(
                [
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [-0.8, 0.4, 0.4, 0.0],
                ]
            ),
        )
        props = _compute_facet_properties(cast(ConvexHull, fake_hull), atoms)
        assert len(props) == 3
        _centroid0, normal0, area0, _dists0 = props[0]
        assert area0 == 0.0
        assert np.all(np.isfinite(normal0))
        assert np.linalg.norm(normal0) == pytest.approx(1.0)
        assert props[1][2] > 0.0

    def test_batch_positions_non_positive_n_candidates_returns_empty(
        self, rng: Generator
    ) -> None:
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        assert (
            _generate_batch_positions_on_convex_hull(
                atoms, n_candidates=0, bond_distance=2.0, rng=rng, use_all_facets=False
            )
            == []
        )
        assert (
            _generate_batch_positions_on_convex_hull(
                atoms, n_candidates=-2, bond_distance=2.0, rng=rng, use_all_facets=False
            )
            == []
        )

    def test_batch_positions_with_zero_area_facets_does_not_crash(
        self, monkeypatch: pytest.MonkeyPatch, rng: Generator
    ) -> None:
        """rng.choice must not fail when fewer facets have non-zero area than requested."""
        from scgo.initialization import geometry_helpers as gh

        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        orig_compute = gh._compute_facet_properties

        def _with_zero_areas(hull: Any, a: Atoms) -> list[Any]:
            props = orig_compute(hull, a)
            # Zero out all but one facet area
            return [
                (c, n, area if i == 0 else 0.0, d)
                for i, (c, n, area, d) in enumerate(props)
            ]

        monkeypatch.setattr(gh, "_compute_facet_properties", _with_zero_areas)
        candidates = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=4, bond_distance=2.0, rng=rng, use_all_facets=False
        )
        assert len(candidates) == 1
        assert np.all(np.isfinite(candidates[0]))


class TestReorderAndSortAtoms:
    """Tests for reorder_cluster_to_composition and _sort_atoms_by_element."""

    def test_reorder_length_mismatch_raises(self) -> None:
        """Short composition list must raise instead of silently truncating atoms."""
        cluster = Atoms("Pt3Au", positions=[[i * 2.5, 0.0, 0.0] for i in range(4)])
        with pytest.raises(SCGOValidationError, match="expected 2"):
            reorder_cluster_to_composition(cluster, ["Pt", "Au"])
        with pytest.raises(SCGOValidationError, match="expected 5"):
            reorder_cluster_to_composition(cluster, ["Pt", "Pt", "Pt", "Au", "Au"])

    def test_reorder_octahedron_returns_plain_atoms_and_copies_cleanly(self) -> None:
        """ASE Octahedron subclass must be converted to plain Atoms so .copy() works."""
        oct_cluster = Octahedron("Pt", length=2, cutoff=0)  # 6 atoms
        assert type(oct_cluster) is not Atoms
        assert len(oct_cluster) == 6

        same_order = reorder_cluster_to_composition(
            oct_cluster, ["Pt"] * len(oct_cluster)
        )
        assert type(same_order) is Atoms
        assert len(same_order.copy()) == 6

        oct_alloy = Octahedron("Pt", length=2, cutoff=0)
        oct_alloy.set_chemical_symbols(["Pt", "Au", "Pt", "Au", "Pt", "Au"])
        reordered = reorder_cluster_to_composition(
            oct_alloy, ["Au", "Au", "Au", "Pt", "Pt", "Pt"]
        )
        assert type(reordered) is Atoms
        assert reordered.get_chemical_symbols() == ["Au", "Au", "Au", "Pt", "Pt", "Pt"]
        assert len(reordered.copy()) == 6

    def test_sort_atoms_by_element_preserves_tags_and_constraints(self) -> None:
        """_sort_atoms_by_element preserves tags, remapped constraints, and info."""
        atoms = Atoms(
            "PtAuPt",
            positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
            cell=[15.0, 15.0, 15.0],
            pbc=False,
        )
        atoms.set_tags([10, 20, 30])
        atoms.set_constraint(FixAtoms(indices=[0]))
        atoms.info["marker"] = "keep"

        sorted_atoms = _sort_atoms_by_element(atoms)
        assert type(sorted_atoms) is Atoms
        assert sorted_atoms.get_chemical_symbols() == ["Au", "Pt", "Pt"]
        assert list(sorted_atoms.get_tags()) == [20, 10, 30]
        assert len(sorted_atoms.constraints) == 1
        assert list(sorted_atoms.constraints[0].get_indices()) == [1]
        assert sorted_atoms.info["marker"] == "keep"


class TestCompositionDelta:
    """Unit tests for shared composition delta helpers."""

    def test_identity_delta(self) -> None:
        add, remove = _compute_composition_delta({"Pt": 3}, {"Pt": 3})
        assert add == []
        assert remove == {}

    def test_add_only(self) -> None:
        add, remove = _compute_composition_delta({"Pt": 2}, {"Pt": 3, "O": 1})
        assert sorted(add) == ["O", "Pt"]
        assert remove == {}

    def test_remove_only(self) -> None:
        add, remove = _compute_composition_delta({"Pt": 3, "O": 1}, {"Pt": 2})
        assert add == []
        assert remove == {"Pt": 1, "O": 1}

    def test_grow_feasible(self) -> None:
        ok, msg = _check_composition_feasibility(
            ["Pt", "Pt"], ["Pt", "Pt", "O"], "grow"
        )
        assert ok is True
        assert msg == ""

    def test_grow_rejects_excess_base(self) -> None:
        ok, msg = _check_composition_feasibility(
            ["Pt", "Pt", "O"], ["Pt", "Pt"], "grow"
        )
        assert ok is False
        assert "excess" in msg

    def test_reduce_feasible(self) -> None:
        ok, msg = _check_composition_feasibility(
            ["Pt", "Pt", "O"], ["Pt", "Pt"], "reduce"
        )
        assert ok is True
        assert msg == ""

    def test_reduce_rejects_larger_target(self) -> None:
        ok, msg = _check_composition_feasibility(
            ["Pt", "Pt"], ["Pt", "Pt", "O"], "reduce"
        )
        assert ok is False
        assert "more atoms" in msg

    def test_reduce_rejects_missing_elements(self) -> None:
        """Reduction cannot succeed when target needs elements absent from base."""
        ok, msg = _check_composition_feasibility(
            ["Pt", "Pt", "Pt"], ["Pt", "Au"], "reduce"
        )
        assert ok is False
        assert "Au" in msg
        assert "missing" in msg


PLANAR_POSITIONS = np.array(
    [
        [0.0, 0.0, 0.0],
        [2.7, 0.0, 0.0],
        [1.35, 2.34, 0.0],
        [4.05, 2.34, 0.0],
        [1.35, -2.34, 0.0],
    ]
)


def _covariance_eigen(atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(eigenvalues, eigenvectors)`` of the centered position covariance."""
    positions = atoms.get_positions()
    centered = positions - atoms.get_center_of_mass()
    return np.linalg.eigh(np.cov(centered.T))


class TestPlanarFacetNormal:
    """Planar degenerate-hull fallback returns the out-of-plane normal direction."""

    def test_planar_cluster_normal_is_out_of_plane(self) -> None:
        """A cluster in the z = 0 plane gets a normal along z."""
        atoms = Atoms("Pt5", positions=PLANAR_POSITIONS)
        assert _classify_seed_geometry(atoms) == "planar"

        facets = get_largest_facets(atoms)
        assert len(facets) == 1
        _center, normal, _area = facets[0]

        assert np.linalg.norm(normal) == pytest.approx(1.0)
        assert abs(float(np.dot(normal, [0.0, 0.0, 1.0]))) == pytest.approx(
            1.0, abs=1e-8
        )

        positions = atoms.get_positions()
        for other in positions[1:]:
            in_plane = other - positions[0]
            assert float(np.dot(normal, in_plane)) == pytest.approx(0.0, abs=1e-8)

    def test_normal_is_smallest_eigenvalue_eigenvector(self) -> None:
        """The normal is the eigenvector of the smallest covariance eigenvalue."""
        atoms = Atoms("Pt5", positions=PLANAR_POSITIONS)
        eigenvalues, eigenvectors = _covariance_eigen(atoms)

        assert eigenvalues[0] <= eigenvalues[1] <= eigenvalues[2]

        expected = eigenvectors[:, 0] / np.linalg.norm(eigenvectors[:, 0])
        largest = eigenvectors[:, -1] / np.linalg.norm(eigenvectors[:, -1])

        _center, normal, _area = get_largest_facets(atoms)[0]

        assert abs(float(np.dot(normal, expected))) == pytest.approx(1.0, abs=1e-8)
        assert abs(float(np.dot(normal, largest))) == pytest.approx(0.0, abs=1e-8)

    def test_tilted_planar_cluster_normal_follows_plane(self) -> None:
        """Rotating the planar cluster rotates the computed normal with it."""
        rotation = rotation_matrix_axis_angle(np.array([1.0, 1.0, 0.0]), np.pi / 5.0)
        atoms = Atoms("Pt5", positions=PLANAR_POSITIONS @ rotation.T)
        assert _classify_seed_geometry(atoms) == "planar"

        expected_normal = rotation @ np.array([0.0, 0.0, 1.0])

        _center, normal, _area = get_largest_facets(atoms)[0]
        assert abs(float(np.dot(normal, expected_normal))) == pytest.approx(
            1.0, abs=1e-8
        )


def _co_bond() -> float:
    return 2.0 * float(covalent_radii[atomic_numbers["Co"]])


def _linear_co4() -> Atoms:
    a = _co_bond()
    return Atoms("Co4", positions=[[0.0, 0.0, i * a] for i in range(4)], pbc=False)


def _planar_co4_square() -> Atoms:
    a = _co_bond()
    s = a / np.sqrt(2.0)
    return Atoms(
        "Co4",
        positions=[
            [0.0, -s, 0.0],
            [0.0, 0.0, -s],
            [0.0, s, 0.0],
            [0.0, 0.0, s],
        ],
        pbc=False,
    )


def _center_in_vacuum(atoms: Atoms) -> Atoms:
    out = atoms.copy()
    side = compute_cell_side(["Co"] * len(out), vacuum=8.0)
    out.set_cell([side, side, side])
    out.center()
    return out


@pytest.mark.requires_cache_isolation
def test_linear_and_planar_extent() -> None:
    """Linear and planar clusters resolve 1D/2D extent classifications and vertices."""
    linear = _linear_co4()
    planar = _planar_co4_square()
    linear_extent = resolve_cluster_extent(linear.get_positions())
    assert linear_extent.kind == "linear"
    assert _classify_seed_geometry(linear) == "linear"
    assert set(linear_extent.vertices) == {0, 3}

    planar_extent = resolve_cluster_extent(planar.get_positions())
    assert planar_extent.kind == "planar"
    assert _classify_seed_geometry(planar) == "planar"
    assert set(planar_extent.vertices) == {0, 1, 2, 3}


@pytest.mark.requires_cache_isolation
def test_no_qhull_dump_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    """Collinear inputs return None from try_convex_hull without emitting qhull dumps."""
    atoms = _center_in_vacuum(_linear_co4())
    with caplog.at_level(logging.DEBUG, logger="scgo.initialization.geometry_helpers"):
        assert try_convex_hull(atoms.get_positions()) is None
    assert "QH6154" not in caplog.text
    assert "While executing" not in caplog.text


@pytest.mark.requires_cache_isolation
def test_growth_places_off_linear_axis(rng: Generator) -> None:
    """Degenerate linear clusters place hull growth candidates off the chain axis."""
    atoms = _linear_co4()
    candidates = _generate_batch_positions_on_convex_hull(
        atoms, n_candidates=4, bond_distance=_co_bond(), rng=rng
    )
    assert candidates
    center = atoms.get_center_of_mass()
    axis = np.array([0.0, 0.0, 1.0])
    for cand in candidates:
        radial = cand - center
        off_axis = radial - float(np.dot(radial, axis)) * axis
        assert float(np.linalg.norm(off_axis)) > 0.5
