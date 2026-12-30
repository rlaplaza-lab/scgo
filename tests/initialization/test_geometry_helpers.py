"""Tests for geometry helper functions in scgo.initialization.geometry_helpers."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.cluster import Octahedron
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii
from numpy.random import Generator
from scipy.spatial import ConvexHull

from scgo.exceptions import SCGOValidationError
from scgo.initialization.geometry_helpers import (
    _check_composition_feasibility,
    _classify_seed_geometry,
    _clean_seed_atoms,
    _compute_composition_delta,
    _compute_facet_properties,
    _generate_batch_positions_on_convex_hull,
    _sort_atoms_by_element,
    compute_bond_distance_params,
    get_largest_facets,
    reorder_cluster_to_composition,
    resolve_cluster_extent,
    try_convex_hull,
    validate_cluster,
)
from scgo.initialization.initializers import compute_cell_side
from scgo.metadata.atoms import get_tag, set_tags
from scgo.utils.geometry_math import rotation_matrix_axis_angle
from tests.helpers import create_paired_rngs, planar_co4_square

_PT4_TET = [[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]]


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
        """bond_distance clips to both upper (max_conn) and lower (min_dist) bounds."""
        # placement_radius_scaling > connectivity_factor -> clipped to max_conn
        bond_hi, min_hi, max_hi = compute_bond_distance_params(1.0, 1.0, 1.4, 0.5, 2.0)
        assert bond_hi == pytest.approx(max_hi)
        assert min_hi < bond_hi
        # placement_radius_scaling < min_distance_factor -> clipped to min_dist
        bond_lo, min_lo, max_lo = compute_bond_distance_params(1.0, 1.0, 1.4, 0.9, 0.3)
        assert bond_lo == pytest.approx(min_lo)
        assert bond_lo < max_lo


class TestGetLargestFacets:
    """Tests for get_largest_facets function."""

    @pytest.mark.parametrize(
        ("symbols", "positions"),
        [
            ("Pt", [[0, 0, 0]]),
            ("Pt2", [[0, 0, 0], [2, 0, 0]]),
            ("Pt3", [[0, 0, 0], [2, 0, 0], [1, 1.732, 0]]),
        ],
    )
    def test_small_cluster_fallback(
        self, symbols: str, positions: list[list[float]]
    ) -> None:
        """Small clusters (<4 atoms) return a single unit-area synthetic facet."""
        facets = get_largest_facets(Atoms(symbols, positions=positions), n_facets=3)
        assert len(facets) == 1
        assert len(facets[0]) == 3
        assert facets[0][2] == pytest.approx(1.0, rel=1e-6)

    def test_normal_3d_cluster(self) -> None:
        """Test get_largest_facets with normal 3D cluster."""
        facets = get_largest_facets(Atoms("Pt4", positions=_PT4_TET), n_facets=3)
        assert len(facets) == 3
        for facet in facets:
            assert len(facet) == 3 and facet[2] > 0 and np.linalg.norm(facet[1]) > 0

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
        atoms_linear = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2], [0, 0, 4]])
        facets = get_largest_facets(atoms_linear, n_facets=3)
        assert len(facets) >= 1
        for vertices, normal, area in facets:
            assert len(vertices) >= 3
            assert np.isfinite(area) and area >= 0.0
            assert np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6)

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
        """Degenerate >=4-atom coplanar geometry falls back cleanly and returns copied normal."""
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]],
        )
        facets = get_largest_facets(atoms, n_facets=3)
        assert len(facets) == 1
        orig_normal = facets[0][1].copy()
        facets[0][1][:] = 999.0  # mutating returned normal must not poison cache
        facets_again = get_largest_facets(atoms, n_facets=3)
        assert np.allclose(facets_again[0][1], orig_normal)


class TestGenerateBatchPositionsOnConvexHull:
    """Tests for _generate_batch_positions_on_convex_hull function."""

    @pytest.mark.parametrize(
        ("symbols", "positions"),
        [
            ("Pt", [[0, 0, 0]]),
            ("Pt2", [[0, 0, 0], [2, 0, 0]]),
            ("Pt3", [[0, 0, 0], [2, 0, 0], [1, 1.732, 0]]),
        ],
    )
    def test_small_cluster_returns_empty(
        self, symbols: str, positions: list[list[float]], rng: Generator
    ) -> None:
        """Clusters with <4 atoms return an empty candidate list."""
        assert (
            _generate_batch_positions_on_convex_hull(
                Atoms(symbols, positions=positions),
                n_candidates=5,
                bond_distance=2.0,
                rng=rng,
            )
            == []
        )

    @pytest.mark.parametrize(
        ("symbols", "positions", "n_req", "max_expected"),
        [
            ("Pt4", _PT4_TET, 10, 4),
            (
                "Pt6",
                [[0, 0, 2], [2, 0, 0], [0, 2, 0], [-2, 0, 0], [0, -2, 0], [0, 0, -2]],
                100,
                8,
            ),
            (
                "Pt10",
                [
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
                3,
                3,
            ),
        ],
        ids=["tetrahedron", "octahedron_facet_cap", "pt10_request_cap"],
    )
    def test_batch_size_and_shape_limits(
        self,
        symbols: str,
        positions: list[list[float]],
        n_req: int,
        max_expected: int,
        rng: Generator,
    ) -> None:
        """Batch size respects both facet count and n_candidates, returning 3D vectors."""
        candidates = _generate_batch_positions_on_convex_hull(
            Atoms(symbols, positions=positions),
            n_candidates=n_req,
            bond_distance=2.0,
            rng=rng,
        )
        assert 0 < len(candidates) <= min(n_req, max_expected)
        assert all(isinstance(c, np.ndarray) and c.shape == (3,) for c in candidates)

    def test_candidates_are_reasonable_distances(self, rng: Generator) -> None:
        """Test that generated candidates are at reasonable distances."""
        atoms = Atoms("Pt4", positions=_PT4_TET)
        bond_distance = 2.5
        candidates = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=10, bond_distance=bond_distance, rng=rng
        )
        assert candidates
        pos = atoms.get_positions()
        for candidate in candidates:
            min_dist = float(np.min(np.linalg.norm(pos - candidate, axis=1)))
            assert 0.5 * bond_distance <= min_dist <= 2.0 * bond_distance

    @pytest.mark.reproducibility
    def test_reproducibility(self, rng: Generator) -> None:
        """Test that same RNG produces same batch of candidates."""
        atoms = Atoms("Pt4", positions=_PT4_TET)
        rng1, rng2 = create_paired_rngs(42)
        candidates1 = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=5, bond_distance=2.0, rng=rng1
        )
        candidates2 = _generate_batch_positions_on_convex_hull(
            atoms, n_candidates=5, bond_distance=2.0, rng=rng2
        )
        assert len(candidates1) == len(candidates2)
        for c1, c2 in zip(candidates1, candidates2, strict=True):
            assert np.allclose(c1, c2)

    def test_connectivity_constraints(self, rng: Generator) -> None:
        """Test that connectivity constraints are respected."""
        atoms = Atoms("Pt4", positions=_PT4_TET)
        candidates = _generate_batch_positions_on_convex_hull(
            atoms,
            n_candidates=5,
            bond_distance=3.0,
            rng=rng,
            min_connectivity_dist=1.0,
            max_connectivity_dist=5.0,
        )
        assert candidates
        positions = atoms.get_positions()
        for candidate in candidates:
            assert isinstance(candidate, np.ndarray) and candidate.shape == (3,)
            min_d = float(np.min(np.linalg.norm(positions - candidate, axis=1)))
            assert 1.0 <= min_d <= 5.0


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
        extent = resolve_cluster_extent(
            Atoms("Pt4", positions=_PT4_TET).get_positions()
        )
        assert extent.kind == "3d" and extent.vertices.dtype == np.intp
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
        _centroid0, normal0, area0 = props[0]
        assert area0 == 0.0
        assert np.all(np.isfinite(normal0))
        assert np.linalg.norm(normal0) == pytest.approx(1.0)
        assert props[1][2] > 0.0

    def test_batch_positions_non_positive_n_candidates_returns_empty(
        self, rng: Generator
    ) -> None:
        atoms = Atoms("Pt4", positions=_PT4_TET)
        for n_cand in (0, -2):
            assert (
                _generate_batch_positions_on_convex_hull(
                    atoms,
                    n_candidates=n_cand,
                    bond_distance=2.0,
                    rng=rng,
                    use_all_facets=False,
                )
                == []
            )

    @pytest.mark.requires_cache_isolation
    def test_batch_positions_with_zero_area_facets_does_not_crash(
        self, monkeypatch: pytest.MonkeyPatch, rng: Generator
    ) -> None:
        """rng.choice must not fail when fewer facets have non-zero area than requested."""
        from scgo.initialization import geometry_helpers as gh

        atoms = Atoms("Pt4", positions=_PT4_TET)
        orig_compute = gh._compute_facet_properties

        def _with_zero_areas(hull: Any, a: Atoms) -> list[Any]:
            props = orig_compute(hull, a)
            # Zero out all but one facet area
            return [
                (c, n, area if i == 0 else 0.0) for i, (c, n, area) in enumerate(props)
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

    @pytest.mark.parametrize(
        ("symbols", "expected"),
        [
            ([], []),
            (["Pt"], ["Pt"]),
            (["Pt", "Au", "Pd"], ["Au", "Pd", "Pt"]),
        ],
    )
    def test_sort_atoms_by_element_cases(
        self, symbols: list[str], expected: list[str]
    ) -> None:
        atoms = Atoms(
            symbols, positions=[[float(i), 0.0, 0.0] for i in range(len(symbols))]
        )
        assert _sort_atoms_by_element(atoms).get_chemical_symbols() == expected

    def test_validate_cluster_canonicalizes_to_composition(self) -> None:
        atoms = Atoms("PtAuPt", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        validated, ok, err = validate_cluster(
            atoms,
            composition=["Au", "Pt", "Pt"],
            sort_atoms=True,
            check_clashes=False,
            check_connectivity=False,
        )
        assert ok and err == ""
        assert validated.get_chemical_symbols() == ["Au", "Pt", "Pt"]


class TestCompositionDelta:
    """Unit tests for shared composition delta helpers."""

    @pytest.mark.parametrize(
        ("base", "target", "exp_add", "exp_rem"),
        [
            ({"Pt": 3}, {"Pt": 3}, [], {}),
            ({"Pt": 2}, {"Pt": 3, "O": 1}, ["O", "Pt"], {}),
            ({"Pt": 3, "O": 1}, {"Pt": 2}, [], {"Pt": 1, "O": 1}),
        ],
    )
    def test_composition_delta(
        self,
        base: dict[str, int],
        target: dict[str, int],
        exp_add: list[str],
        exp_rem: dict[str, int],
    ) -> None:
        add, remove = _compute_composition_delta(base, target)
        assert sorted(add) == exp_add
        assert remove == exp_rem

    @pytest.mark.parametrize(
        ("base", "target", "op", "exp_ok", "msg_sub"),
        [
            (["Pt", "Pt"], ["Pt", "Pt", "O"], "grow", True, ""),
            (["Pt", "Pt", "O"], ["Pt", "Pt"], "grow", False, "excess"),
            (["Pt", "Pt", "O"], ["Pt", "Pt"], "reduce", True, ""),
            (["Pt", "Pt"], ["Pt", "Pt", "O"], "reduce", False, "more atoms"),
            (["Pt", "Pt", "Pt"], ["Pt", "Au"], "reduce", False, "missing"),
        ],
    )
    def test_composition_feasibility(
        self,
        base: list[str],
        target: list[str],
        op: str,
        exp_ok: bool,
        msg_sub: str,
    ) -> None:
        ok, msg = _check_composition_feasibility(base, target, op)
        assert ok is exp_ok
        if msg_sub:
            assert msg_sub in msg
        else:
            assert msg == ""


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


def _center_in_vacuum(atoms: Atoms) -> Atoms:
    out = atoms.copy()
    side = compute_cell_side(["Co"] * len(out), vacuum=8.0)
    out.set_cell([side, side, side])
    out.center()
    return out


@pytest.mark.requires_cache_isolation
def test_coincident_points_resolve_as_insufficient() -> None:
    """Coincident >=3-atom coordinates classify as 'insufficient' with all indices."""
    coincident = np.tile(np.array([[1.25, -0.5, 2.0]]), (4, 1))
    extent = resolve_cluster_extent(coincident)
    assert extent.kind == "insufficient"
    assert extent.axis is None
    assert np.array_equal(extent.vertices, np.arange(4, dtype=np.intp))
    assert _classify_seed_geometry(Atoms("Pt4", positions=coincident)) == "single"


@pytest.mark.requires_cache_isolation
def test_linear_and_planar_extent() -> None:
    """Linear and planar clusters resolve 1D/2D extent classifications and vertices."""
    linear = _linear_co4()
    planar = planar_co4_square()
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


def test_clean_seed_atoms_strips_stale_db_metadata(pt2_atoms: Atoms) -> None:
    raw = pt2_atoms.copy()
    raw.pbc = True
    raw.set_tags([1, 2])
    raw.set_constraint(FixAtoms(indices=[0]))
    raw.calc = EMT()
    raw.info["confid"] = 77
    set_tags(
        raw,
        raw_score=-5.0,
        final_unique_minimum=True,
        scgo_source_db="prev.db",
        scgo_source_run_id="run_1",
    )
    cleaned = _clean_seed_atoms(raw)
    assert cleaned.calc is None
    assert cleaned.constraints == []
    assert not any(cleaned.pbc)
    assert list(cleaned.get_tags()) == [0, 0]
    assert "confid" not in cleaned.info
    assert get_tag(cleaned, "raw_score") is None
    assert get_tag(cleaned, "final_unique_minimum") is None
    assert get_tag(cleaned, "scgo_source_db") == "prev.db"
    assert get_tag(cleaned, "scgo_source_run_id") == "run_1"


def test_rotate_atoms_randomly_returns_defensive_copy(pt3_atoms: Atoms) -> None:
    """rotate_atoms_randomly isolates positions, symbols, and nested info tags."""
    from scgo.initialization.geometry_helpers import rotate_atoms_randomly

    base = pt3_atoms.copy()
    base.info["template_type"] = "icosahedron"
    set_tags(base, point_group="Ih", tag_a=1)

    first = rotate_atoms_randomly(base, np.random.default_rng(0))
    expected_pos = first.get_positions().copy()
    first.positions += 100.0
    first.symbols[0] = "Au"
    first.info["template_type"] = "mutated"
    first.info["key_value_pairs"]["tag_a"] = 999

    second = rotate_atoms_randomly(base, np.random.default_rng(0))
    assert np.allclose(second.get_positions(), expected_pos)
    assert second.get_chemical_symbols() == ["Pt", "Pt", "Pt"]
    assert second.info["template_type"] == "icosahedron"
    assert get_tag(second, "point_group") == "Ih"
    assert get_tag(second, "tag_a") == 1


def test_reorder_cluster_to_composition_remaps_json_representatives_without_mutating() -> (
    None
):
    """reorder_cluster_to_composition decodes and remaps JSON-encoded TAG_REPRESENTATIVES."""
    from scgo.initialization.geometry_helpers import reorder_cluster_to_composition
    from scgo.symmetry.metadata import TAG_REPRESENTATIVES

    atoms = Atoms(
        "AuPt2",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0]],
    )
    set_tags(atoms, **{TAG_REPRESENTATIVES: [0, 2]})
    # Stored under key_value_pairs as JSON-encoded string "j:[0, 2]".
    assert isinstance(atoms.info["key_value_pairs"][TAG_REPRESENTATIVES], str)

    reordered = reorder_cluster_to_composition(atoms, ["Pt", "Pt", "Au"])
    assert reordered.get_chemical_symbols() == ["Pt", "Pt", "Au"]
    # Old index 0 (Au) -> new index 2; old index 2 (Pt) -> new index 1.
    assert get_tag(reordered, TAG_REPRESENTATIVES) == [2, 1]
    # Original cluster metadata must not be mutated.
    assert get_tag(atoms, TAG_REPRESENTATIVES) == [0, 2]
