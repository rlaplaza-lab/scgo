"""Tests for distance, rotation, degenerate-axis, and geometric prefilter helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import get_rotation_matrix

from scgo.ase_ga_patches.mutations._projection import lift_positions_clear_of_slab
from scgo.utils import geometry_math
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc,
)
from scgo.utils.geometric_prefilter import (
    _BLMIN_THRESH_CACHE,
    fails_fast_geometric_prefilter,
)
from scgo.utils.geometry_math import (
    DEGENERATE_AXIS,
    ROTATION_AXIS_TOLERANCE,
    append_unique_unit_vector,
    dense_mst_from_condensed,
    dense_mst_from_weights,
    find_mic_fast,
    in_plane_mic_distance_sq,
    normalize_or,
    pairwise_distances,
    pbc_neighbour_ranges,
    random_rotation_matrix,
    random_unit_vector,
    rotation_matrix_a_to_b,
    rotation_matrix_axis_angle,
    triu_indices_cached,
    wrap_periodic_positions,
)


class _Zeros:
    def standard_normal(self, _n: int) -> np.ndarray:
        return np.zeros(3)


class _Fixed:
    def __init__(self, value: Any) -> None:
        self._value = np.asarray(value, dtype=float)

    def standard_normal(self, _n: int) -> np.ndarray:
        return self._value.copy()


def test_normalize_or_degenerate_axis_and_unit_vector_band() -> None:
    assert np.allclose(normalize_or(np.zeros(3)), DEGENERATE_AXIS)
    # Between the default 1e-12 floor and the initialization 1e-10 floor.
    small = np.array([5e-11, 0.0, 0.0])
    assert np.allclose(normalize_or(small), [1.0, 0.0, 0.0])
    assert np.allclose(
        normalize_or(small, tol=ROTATION_AXIS_TOLERANCE), DEGENERATE_AXIS
    )
    assert pytest.approx(1e-10) == ROTATION_AXIS_TOLERANCE


def test_random_unit_vector_and_append_unique_unit_vector() -> None:
    zeros: Any = _Zeros()
    assert np.allclose(random_unit_vector(zeros), DEGENERATE_AXIS)
    direction = np.array([3.0, 0.0, 0.0])
    fixed_rng: Any = _Fixed(direction)
    assert np.allclose(random_unit_vector(fixed_rng), [1.0, 0.0, 0.0])

    candidates: list[np.ndarray] = []
    append_unique_unit_vector(candidates, np.zeros(3))
    assert candidates == []
    append_unique_unit_vector(candidates, [2.0, 0.0, 0.0])
    assert len(candidates) == 1
    np.testing.assert_allclose(candidates[0], [1.0, 0.0, 0.0])
    # Nearly parallel vector is skipped; orthogonal vector is appended.
    append_unique_unit_vector(candidates, [1.0, 1e-4, 0.0])
    assert len(candidates) == 1
    append_unique_unit_vector(candidates, [0.0, 5.0, 0.0])
    assert len(candidates) == 2
    np.testing.assert_allclose(candidates[1], [0.0, 1.0, 0.0])


def test_rotation_matches_ase_and_identity_below_tolerance() -> None:
    axis = np.array([0.0, 0.0, 2.0])
    angle = 0.4
    got = rotation_matrix_axis_angle(axis, angle)
    expected = get_rotation_matrix(axis / np.linalg.norm(axis), angle)
    assert np.allclose(got, expected)
    assert np.allclose(
        rotation_matrix_axis_angle(np.array([1e-11, 0.0, 0.0]), angle), np.eye(3)
    )


def test_pairwise_distances_mic_policy() -> None:
    left = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    cell = np.eye(3) * 10.0
    pbc = np.array([True, True, True])
    mic = pairwise_distances(left, cell=cell, pbc=pbc, use_mic=True)
    atoms = Atoms("H2", positions=left, cell=cell, pbc=pbc)
    assert np.allclose(mic, atoms.get_all_distances(mic=True))

    no_pbc = np.array([False, False, False])
    cartesian = pairwise_distances(
        left, cell=cell, pbc=no_pbc, use_mic=True, require_any_pbc=True
    )
    assert np.allclose(cartesian[0, 1], 9.0)
    # Even without require_any_pbc, pbc=False returns Euclidean distances.
    forced = pairwise_distances(left, cell=cell, pbc=no_pbc, use_mic=True)
    assert np.allclose(forced, cartesian)
    assert forced[0, 1] == pytest.approx(9.0)


def test_in_plane_mic_distance_sq_exact_on_skewed_2d_cells() -> None:
    """Skewed 2D periodic cells find the true Voronoi image across oblique lattice vectors."""
    a_len = 5.0
    pbc = np.array([True, True, False])
    cell_120 = np.array(
        [
            [a_len, 0.0, 0.0],
            [-0.5 * a_len, 0.5 * np.sqrt(3.0) * a_len, 0.0],
            [0.0, 0.0, 20.0],
        ],
        dtype=float,
    )
    cell_acute = np.array(
        [
            [5.0, 0.0, 0.0],
            [4.0, 3.0, 0.0],
            [0.0, 0.0, 20.0],
        ],
        dtype=float,
    )
    pos_origin = np.array([[0.0, 0.0, 5.0]])
    # Fractional (3.45, -0.55): naive round folds to (0.45, -0.55) -> (0.45, 0.45) -> cart (4.05, 1.35), norm^2 = 18.225.
    # True 2D Voronoi MIC shifts by (-1, 0) -> fractional (-0.55, 0.45) -> cart (-0.95, 1.35), norm^2 = 2.725.
    frac_pt = np.array([3.45, -0.55, 0.0])
    pos_query = np.array([[frac_pt[0] * 5.0 + frac_pt[1] * 4.0, frac_pt[1] * 3.0, 5.1]])
    d_sq = in_plane_mic_distance_sq(
        pos_query, pos_origin, cell_acute, pbc, surface_normal_axis=2
    )
    assert float(d_sq[0, 0]) == pytest.approx((-0.95) ** 2 + 1.35**2, rel=1e-12)

    # Verify lift_positions_clear_of_slab detects the slab clash across that diagonal image.
    slab = Atoms("Pt", positions=pos_origin, cell=cell_acute, pbc=pbc)
    lifted = lift_positions_clear_of_slab(
        pos_query,
        np.array([78]),
        slab,
        {(78, 78): 2.2},
        surface_normal_axis=2,
    )
    assert float(lifted[0, 2]) > float(pos_query[0, 2]) + 1.2

    # Also verify 120-deg cell invariance under multi-cell lattice translations.
    p_120 = np.array([[1.1, 0.9, 4.0]])
    p_120_shifted = p_120 + 4.0 * cell_120[0] - 3.0 * cell_120[1]
    assert float(
        in_plane_mic_distance_sq(p_120_shifted, p_120, cell_120, pbc)[0, 0]
    ) == pytest.approx(0.0, abs=1e-12)


def test_rotation_matrix_a_to_b_general_parallel_antiparallel_and_zero() -> None:
    # General pair
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([-2.0, 1.0, 0.5])
    r = rotation_matrix_a_to_b(a, b)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert pytest.approx(1.0) == float(np.linalg.det(r))
    assert np.allclose(r @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-12)

    # Parallel -> identity
    assert np.allclose(rotation_matrix_a_to_b(a, 5.0 * a), np.eye(3), atol=1e-12)

    # Antiparallel (180 degrees) including along x/z/diagonal + random pairs
    rng = np.random.default_rng(314)
    pairs = [
        (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])),
        (np.array([0.6, 0.8, 0.0]), np.array([-0.6, -0.8, 0.0])),
    ] + [(rng.standard_normal(3), rng.standard_normal(3)) for _ in range(10)]
    for u, v in pairs:
        rot = rotation_matrix_a_to_b(u, v)
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        assert float(np.linalg.det(rot)) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(
            rot @ (u / np.linalg.norm(u)), v / np.linalg.norm(v), atol=1e-12
        )

    # Zero vector -> identity
    assert np.allclose(rotation_matrix_a_to_b(np.zeros(3), b), np.eye(3))


def test_random_rotation_matrix_is_proper_orthogonal() -> None:
    rng = np.random.default_rng(42)
    for _ in range(10):
        r = random_rotation_matrix(rng)
        assert r.shape == (3, 3)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert pytest.approx(1.0, abs=1e-12) == float(np.linalg.det(r))


def test_combine_atoms_concatenate_inherit_cell_pbc() -> None:
    base = Atoms(
        "Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=[True, True, False]
    )
    mobile = Atoms("O", positions=[[1, 1, 2]], cell=[4, 4, 4], pbc=False)
    combined = concatenate_inherit_cell_pbc(base, mobile)
    assert len(combined) == 2
    assert np.allclose(combined.cell.array, base.cell.array)
    assert list(combined.pbc) == [True, True, False]
    # Mutating combined does not mutate base or mobile.
    combined.positions[1, 0] = 99.0
    assert mobile.positions[0, 0] == pytest.approx(1.0)


@pytest.mark.requires_cache_isolation
def test_blmin_mutation_does_not_return_stale_cache_result() -> None:
    saved = _BLMIN_THRESH_CACHE.snapshot()
    _BLMIN_THRESH_CACHE.clear()
    try:
        clashing = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        blmin: dict[tuple[int, int], float] = {(78, 78): 2.0}

        assert fails_fast_geometric_prefilter(clashing, blmin) is True

        # Mutate the same dict in-place so (78, 78) is no longer constrained.
        blmin.pop((78, 78))
        blmin[(79, 79)] = 2.0
        assert fails_fast_geometric_prefilter(clashing, blmin) is False

        # Re-add (78, 78) -> clash must be detected again.
        blmin[(78, 78)] = 2.0
        assert fails_fast_geometric_prefilter(clashing, blmin) is True
    finally:
        _BLMIN_THRESH_CACHE.clear()
        for k, v in saved.items():
            _BLMIN_THRESH_CACHE.put(k, v)


@pytest.mark.requires_cache_isolation
def test_triu_cache_is_lazy_on_cache_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    saved = geometry_math._TRIU_CACHE.snapshot()
    geometry_math._TRIU_CACHE.clear()
    try:
        calls = {"n": 0}
        real_triu = np.triu_indices

        def _counting_triu(n: int, k: int = 0) -> tuple[np.ndarray, np.ndarray]:
            calls["n"] += 1
            return real_triu(n, k=k)

        monkeypatch.setattr(geometry_math.np, "triu_indices", _counting_triu)

        first = triu_indices_cached(5)
        second = triu_indices_cached(5)
        assert calls["n"] == 1
        assert first is second
    finally:
        geometry_math._TRIU_CACHE.clear()
        for k, v in saved.items():
            geometry_math._TRIU_CACHE.put(k, v)


def test_get_reduced_2d_cell_validates_shape_before_cache_lookup() -> None:
    """Malformed shapes sharing identical tobytes() must raise instead of hitting cache."""
    from scgo.exceptions import SCGOValidationError

    base = np.array([[6.0, 0.0], [3.0, 5.0]], dtype=np.float64)
    _ = geometry_math.get_reduced_2d_cell(base)
    for bad in (base.reshape(4), base.reshape(1, 2, 2), base.reshape(4, 1)):
        with pytest.raises(SCGOValidationError, match="expects shape \\(2, 2\\)"):
            geometry_math.get_reduced_2d_cell(bad)


def test_find_mic_fast_and_pairwise_distances_match_ase_across_cell_types() -> None:
    """Cached-cell MIC matches ASE across 1D/2D/3D orthogonal, hexagonal, and triclinic cells."""
    from ase.build import fcc111
    from ase.geometry import find_mic, get_distances

    rng = np.random.default_rng(12345)
    slab_hex = fcc111("Cu", size=(4, 4, 3), vacuum=10.0)
    cases = [
        # Non-periodic
        (np.diag([10.0, 12.0, 14.0]), (False, False, False)),
        # 1D periodic
        (np.diag([8.0, 15.0, 15.0]), (True, False, False)),
        # 2D orthogonal slab
        (np.diag([9.5, 11.2, 20.0]), (True, True, False)),
        # 2D hexagonal fcc(111) slab
        (slab_hex.cell.array.copy(), (True, True, False)),
        # 2D strongly skewed acute cell
        (
            np.array([[5.0, 0.0, 0.0], [4.0, 3.0, 0.0], [0.0, 0.0, 20.0]]),
            (True, True, False),
        ),
        # 2D strongly skewed obtuse cell (150 deg)
        (
            np.array([[6.0, 0.0, 0.0], [-5.2, 3.0, 0.0], [0.0, 0.0, 18.0]]),
            (True, True, False),
        ),
        # 3D orthogonal
        (np.diag([7.5, 9.0, 11.5]), (True, True, True)),
        # 3D skewed triclinic
        (
            np.array([[6.0, 0.0, 0.0], [2.5, 5.5, 0.0], [1.8, -2.1, 6.2]]),
            (True, True, True),
        ),
        # 3D heavily skewed triclinic
        (
            np.array([[5.0, 0.0, 0.0], [3.5, 3.0, 0.0], [2.2, 2.7, 3.4]]),
            (True, True, True),
        ),
        # Degenerate zero cell with pbc=True
        (np.zeros((3, 3)), (True, True, False)),
    ]

    for cell, pbc in cases:
        vecs = rng.uniform(-18.0, 18.0, size=(60, 3))
        got_v, got_d = find_mic_fast(vecs, cell, pbc)
        if np.all(cell == 0.0):
            np.testing.assert_allclose(got_d, np.linalg.norm(vecs, axis=1), atol=1e-12)
            continue
        ref_v, ref_d = find_mic(vecs, cell, pbc)
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-11, atol=1e-11)
        # Check vector lengths agree with got_d and difference from ref_v is a lattice shift.
        np.testing.assert_allclose(np.linalg.norm(got_v, axis=1), got_d, atol=1e-12)
        if not any(pbc):
            np.testing.assert_allclose(got_v, ref_v, atol=1e-12)
        else:
            pbc_axes = [k for k in range(3) if pbc[k]]
            basis = cell[pbc_axes]
            delta_v = got_v - ref_v
            coeffs, *_ = np.linalg.lstsq(basis.T, delta_v.T, rcond=None)
            reconstructed = coeffs.T @ basis
            np.testing.assert_allclose(reconstructed, delta_v, atol=1e-10)
            np.testing.assert_allclose(coeffs, np.round(coeffs), atol=1e-10)

        pts_a = rng.uniform(-10.0, 15.0, size=(12, 3))
        pts_b = rng.uniform(-10.0, 15.0, size=(9, 3))
        d_self = pairwise_distances(pts_a, cell=cell, pbc=pbc, use_mic=True)
        _, ref_self = get_distances(pts_a, cell=cell, pbc=pbc)
        np.testing.assert_allclose(d_self, ref_self, rtol=1e-11, atol=1e-11)

        d_cross = pairwise_distances(pts_a, pts_b, cell=cell, pbc=pbc, use_mic=True)
        _, ref_cross = get_distances(pts_a, pts_b, cell=cell, pbc=pbc)
        np.testing.assert_allclose(d_cross, ref_cross, rtol=1e-11, atol=1e-11)


def test_triangle_inequality_mic_early_exit_matches_ase_for_small_and_large_vectors() -> (
    None
):
    """Short vectors inside safe_radius_sq and mixed batches match ASE exactly."""
    from ase.build import fcc111
    from ase.geometry import find_mic

    rng = np.random.default_rng(77)
    cells = [
        (np.diag([10.0, 12.0, 15.0]), (True, True, False)),
        (
            fcc111("Cu", size=(4, 4, 3), vacuum=10.0).cell.array.copy(),
            (True, True, False),
        ),
        (
            np.array([[6.0, 0.0, 0.0], [3.5, 4.5, 0.0], [0.0, 0.0, 18.0]]),
            (True, True, False),
        ),
        (
            np.array([[7.0, 0.0, 0.0], [2.5, 6.2, 0.0], [1.8, -1.5, 6.8]]),
            (True, True, True),
        ),
    ]
    for cell, pbc in cells:
        short_vecs = rng.uniform(-1.0, 1.0, size=(30, 3))
        mixed_vecs = np.vstack(
            [short_vecs[:10], rng.uniform(-15.0, 15.0, size=(20, 3))]
        )
        for vecs in (short_vecs, mixed_vecs):
            got_v, got_d = find_mic_fast(vecs, cell, pbc)
            _, ref_d = find_mic(vecs, cell, pbc)
            np.testing.assert_allclose(got_d, ref_d, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(np.linalg.norm(got_v, axis=1), got_d, atol=1e-12)

        if pbc == (True, True, False):
            pts_a = rng.uniform(-4.0, 12.0, size=(12, 3))
            pts_b = rng.uniform(-4.0, 12.0, size=(10, 3))
            d2 = in_plane_mic_distance_sq(
                pts_a, pts_b, cell, pbc, surface_normal_axis=2
            )
            diff_3d = pts_a[:, None, :] - pts_b[None, :, :]
            diff_3d[:, :, 2] = 0.0
            _, ref_d = find_mic(diff_3d.reshape(-1, 3), cell, pbc)
            np.testing.assert_allclose(
                d2, (ref_d**2).reshape(len(pts_a), len(pts_b)), rtol=1e-10, atol=1e-10
            )


def test_wrap_periodic_positions_matches_ase_across_pbc_combinations() -> None:
    """Fast inverse-cell wrapping matches ASE wrap_positions across 1D/2D/3D cells."""
    from ase.build import fcc111
    from ase.geometry import wrap_positions

    rng = np.random.default_rng(99)
    cases = [
        (np.diag([8.0, 10.0, 14.0]), (True, False, False)),
        (
            fcc111("Cu", size=(3, 3, 3), vacuum=10.0).cell.array.copy(),
            (True, True, False),
        ),
        (
            np.array([[6.5, 0.0, 0.0], [2.2, 5.8, 0.0], [1.1, -1.7, 7.2]]),
            (True, True, True),
        ),
    ]
    for cell, pbc in cases:
        pos = rng.uniform(-25.0, 35.0, size=(40, 3))
        got = wrap_periodic_positions(pos, cell, np.asarray(pbc, dtype=bool), True)
        ref = wrap_positions(pos, cell=cell, pbc=pbc, eps=0.0)
        # Wrapped coordinates agree modulo lattice vectors (exact except at 0/1 boundary).
        _, mic_d = find_mic_fast(got - ref, cell, pbc)
        np.testing.assert_allclose(mic_d, 0.0, atol=1e-11)
        # Non-periodic axes are preserved identically.
        for ax, flag in enumerate(pbc):
            if not flag:
                np.testing.assert_allclose(got[:, ax], pos[:, ax], atol=1e-12)


def test_hybrid_prim_mst_matches_scipy_for_small_and_large_graphs() -> None:
    """Both n<=40 (Python) and n>40 (NumPy) Prim branches match SciPy MST."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import pdist, squareform

    rng = np.random.default_rng(2026)
    assert dense_mst_from_weights(np.zeros((0, 0))) == (0.0, [])
    assert dense_mst_from_weights(np.zeros((1, 1))) == (0.0, [])
    assert dense_mst_from_condensed(np.zeros(0), 1) == (0.0, [])

    for n in (2, 13, 40, 41, 65):
        pts = rng.uniform(0.0, 10.0, size=(n, 3))
        condensed = pdist(pts)
        mat = squareform(condensed)
        ref = minimum_spanning_tree(mat).toarray()
        ref_edges = ref[ref > 0.0]
        ref_total = float(ref_edges.sum())
        ref_bottleneck = float(ref_edges.max())

        b_mat, edges_mat = dense_mst_from_weights(mat)
        b_cond, edges_cond = dense_mst_from_condensed(condensed, n)
        assert len(edges_mat) == n - 1
        assert len(edges_cond) == n - 1
        assert b_mat == pytest.approx(ref_bottleneck, rel=1e-11, abs=1e-11)
        assert b_cond == pytest.approx(ref_bottleneck, rel=1e-11, abs=1e-11)
        assert sum(w for _, _, w in edges_mat) == pytest.approx(ref_total, rel=1e-11)
        assert sum(w for _, _, w in edges_cond) == pytest.approx(ref_total, rel=1e-11)


def test_geometry_math_scalar_pbc_and_triclinic_2d_altitude() -> None:
    cell = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [10.0, 0.0, 12.0]])
    # Scalar bool pbc must broadcast cleanly without TypeError.
    d2 = in_plane_mic_distance_sq(
        np.array([[0.1, 0.1, 0.0]]), np.array([[4.9, 0.1, 0.0]]), cell, True
    )
    assert float(d2[0, 0]) == pytest.approx(0.04, abs=1e-9)

    # For 2D PBC with a strongly tilted non-periodic vacuum vector, altitudes
    # must come from the 2D periodic sub-basis (5 Å each), not the 3D cell.
    ranges = pbc_neighbour_ranges(np.array([True, True, False]), cell, max_cutoff=4.0)
    assert ranges == [[-1, 0, 1], [-1, 0, 1], [0]]
    assert pbc_neighbour_ranges(True, np.diag([5.0, 5.0, 5.0]), max_cutoff=4.0) == [
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1],
    ]


def test_bounded_lru_cache_eviction_and_len() -> None:
    cache: BoundedLRUCache[str, int] = BoundedLRUCache(maxsize=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert len(cache) == 2
    assert cache.get("a") == 1  # refresh "a"
    cache.put("c", 3)  # evicts "b"
    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    cache.clear()
    assert len(cache) == 0


def test_prefilter_rejects_nan_and_large_disconnected_mst() -> None:
    bad_atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    assert fails_fast_geometric_prefilter(bad_atoms, {(78, 78): 1.5}) is True

    # Disconnected n > 40 graph returns inf bottleneck and zero self-loops.
    n = 45
    weights = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(weights, 0.0)
    for idx in range(1, 20):
        weights[0, idx] = weights[idx, 0] = 1.0
    bottleneck, edges = dense_mst_from_weights(weights)
    assert math.isinf(bottleneck) and bottleneck > 0
    assert len(edges) == 19
    assert all(u != v for u, v, _w in edges)


def test_unwrap_connected_pbc_masks_invalid_short_edges_before_mst() -> None:
    """Short non-bonded H-H contact must not disconnect heteronuclear Pt-H bonds."""
    from scgo.utils.geometry_math import unwrap_connected_pbc

    cell = np.diag([10.0, 10.0, 10.0])
    pbc = np.array([True, True, True])
    # Pt at x=0.2, H1 at x=9.0 (MIC Pt-H1 = 1.2 A), H2 at x=8.2 (MIC H1-H2 = 0.8 A,
    # MIC Pt-H2 = 2.0 A). H1-H2 is shorter than Pt-H2, but exceeds max_edge[H, H]=0.7 A.
    # Both Pt-H1 (1.2 A) and Pt-H2 (2.0 A) are valid (<= 2.2 A).
    pos = np.array(
        [
            [0.2, 5.0, 5.0],  # Pt (index 0)
            [9.0, 5.0, 5.0],  # H1 (index 1, wrapped across x=0)
            [8.2, 5.0, 5.0],  # H2 (index 2, wrapped across x=0)
        ],
        dtype=float,
    )
    max_edge = np.array(
        [
            [3.0, 2.2, 2.2],
            [2.2, 0.7, 0.7],
            [2.2, 0.7, 0.7],
        ],
        dtype=float,
    )

    unwrapped = unwrap_connected_pbc(
        pos, cell, pbc, anchor_index=0, max_edge_matrix=max_edge
    )
    # All atoms should be unwrapped into one contiguous frame near Pt (x=0.2):
    # H1 -> x=-1.0, H2 -> x=-1.8.
    assert np.linalg.norm(unwrapped[0] - unwrapped[1]) == pytest.approx(1.2, abs=1e-9)
    assert np.linalg.norm(unwrapped[0] - unwrapped[2]) == pytest.approx(2.0, abs=1e-9)

    # Unit mode with a 2-atom unit containing [Pt, H1] and unit [H2]:
    # H1-H2 (0.8) is invalid (>0.7), so Pt-H2 (2.0 <= 2.2) must still link the units.
    pos_units = np.array(
        [
            [0.2, 5.0, 5.0],  # Pt (unit 0)
            [-1.0, 5.0, 5.0],  # H1 (unit 0, already unwrapped relative to Pt)
            [8.2, 5.0, 5.0],  # H2 (unit 1, wrapped)
        ],
        dtype=float,
    )
    unwrapped_units = unwrap_connected_pbc(
        pos_units,
        cell,
        pbc,
        anchor_index=0,
        max_edge_matrix=max_edge,
        units=[np.array([0, 1]), np.array([2])],
    )
    assert np.linalg.norm(unwrapped_units[0] - unwrapped_units[2]) == pytest.approx(
        2.0, abs=1e-9
    )


def test_cached_geometry_and_prefilter_arrays_are_read_only() -> None:
    """Cached NumPy arrays in geometry_math and geometric_prefilter must be read-only."""
    from scgo.utils.geometric_prefilter import _blmin_threshold_matrix
    from scgo.utils.geometry_math import _get_reduced_mic_cell, get_reduced_2d_cell

    mic_cell = _get_reduced_mic_cell(
        np.diag([8.0, 8.0, 8.0]), np.array([True, True, True])
    )
    assert mic_cell.basis.flags.writeable is False
    assert mic_cell.proj_inv.flags.writeable is False
    assert mic_cell.shifts_cart.flags.writeable is False

    cell_red, inv_red, _ortho, shifts, _safe = get_reduced_2d_cell(
        np.array([[6.0, 0.0], [3.0, 5.0]])
    )
    assert cell_red.flags.writeable is False
    assert inv_red.flags.writeable is False
    assert shifts.flags.writeable is False

    thresh, unique_z = _blmin_threshold_matrix(
        np.array([78, 8, 1]), {(78, 8): 1.5, (8, 1): 0.7}
    )
    assert thresh.flags.writeable is False
    assert unique_z.flags.writeable is False


def test_unified_cache_invalidation_epoch_reentrancy_and_lru_validation() -> None:
    """UnifiedCache prevents stale resurrection and re-entrant deadlock; BoundedLRUCache validates maxsize."""
    import threading

    from scgo.exceptions import SCGOValidationError
    from scgo.utils.cache import UnifiedCache

    for bad_size in (0, -5, True, False):
        with pytest.raises(SCGOValidationError, match="maxsize"):
            BoundedLRUCache(maxsize=bad_size)  # type: ignore[arg-type]

    # delete_matching runs predicate without holding self._lock (allows nested read).
    lru: BoundedLRUCache[str, int] = BoundedLRUCache(maxsize=4)
    lru.put("keep", 1)
    lru.put("drop", 2)
    lru.delete_matching(lambda k: (len(lru) > 0) and k == "drop")
    assert lru.snapshot() == {"keep": 1}

    # Re-entrant get_or_compute on the same key raises RuntimeError instead of deadlocking.
    cache = UnifiedCache(max_size=16)
    with pytest.raises(RuntimeError, match="Re-entrant"):
        cache.get_or_compute(
            "ns", "k", lambda: cache.get_or_compute("ns", "k", lambda: 1)
        )

    # Concurrent clear_namespace during compute prevents stale resurrection.
    entered = threading.Event()
    proceed = threading.Event()

    def _slow_compute() -> str:
        entered.set()
        assert proceed.wait(timeout=5.0)
        return "stale"

    result_box: list[str] = []
    worker = threading.Thread(
        target=lambda: result_box.append(
            cache.get_or_compute("ns", "k1", _slow_compute)
        )
    )
    worker.start()
    assert entered.wait(timeout=5.0)
    cache.clear_namespace("ns")
    proceed.set()
    worker.join(timeout=5.0)
    assert result_box == ["stale"]
    assert cache.get("ns", "k1") is None

    # Concurrent set() during compute is not overwritten by stale compute output.
    entered2 = threading.Event()
    proceed2 = threading.Event()

    def _slow_compute2() -> str:
        entered2.set()
        assert proceed2.wait(timeout=5.0)
        return "old_val"

    result_box2: list[str] = []
    worker2 = threading.Thread(
        target=lambda: result_box2.append(
            cache.get_or_compute("ns", "k2", _slow_compute2)
        )
    )
    worker2.start()
    assert entered2.wait(timeout=5.0)
    cache.set("ns", "k2", "fresh_val")
    proceed2.set()
    worker2.join(timeout=5.0)
    assert result_box2 == ["old_val"]
    assert cache.get("ns", "k2") == "fresh_val"


def test_unwrap_connected_pbc_spanning_forest_and_in_plane_mask() -> None:
    from scgo.utils.geometry_math import in_plane_pbc_mask, unwrap_connected_pbc

    # Atom 0 is isolated; atoms (1, 2) form a bonded dimer straddling x=10.
    cell = np.diag([10.0, 10.0, 10.0])
    pbc = np.array([True, True, True])
    pos = np.array([[5.0, 5.0, 5.0], [9.6, 5.0, 5.0], [0.5, 5.0, 5.0]])
    max_edge = np.full((3, 3), 2.0)
    unwrapped = unwrap_connected_pbc(pos, cell, pbc, max_edge_matrix=max_edge)
    assert np.linalg.norm(unwrapped[2] - unwrapped[1]) == pytest.approx(0.9, abs=1e-9)
    # Disconnected component (1, 2) must stay anchored at atom 1 (not pulled to atom 0).
    np.testing.assert_allclose(unwrapped[0], pos[0], atol=1e-9)
    np.testing.assert_allclose(unwrapped[1], pos[1], atol=1e-9)

    mask = in_plane_pbc_mask(cell, pbc, surface_normal_axis=2)
    np.testing.assert_array_equal(mask, [True, True, False])


def test_geometry_math_degenerate_tilted_and_collinear_cells() -> None:
    """in_plane_mic_distance_sq & find_mic_fast handle 1D, tilted, collinear, and coplanar cells."""
    from scgo.utils import geometry_math as gm

    assert {"kabsch_proper_and_improper", "WRAP_EPS", "wrap_fractional_coords"} <= set(
        gm.__all__
    )

    a = np.array([[0.2, 0.0, 0.0]])
    b = np.array([[9.8, 0.0, 0.0]])
    cell_1d = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    assert gm.in_plane_mic_distance_sq(a, b, cell_1d, (True, True, False))[
        0, 0
    ] == pytest.approx(0.4**2, abs=1e-9)
    cell_col = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    assert gm.in_plane_mic_distance_sq(a, b, cell_col, (True, True, False))[
        0, 0
    ] == pytest.approx(0.4**2, abs=1e-9)

    theta = np.deg2rad(30.0)
    rot_y = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    cell0 = np.diag([10.0, 10.0, 20.0])
    pos0 = np.array([[1.0, 2.0, 5.0], [3.0, 2.0, 5.0]])
    d_sq = gm.in_plane_mic_distance_sq(
        pos0 @ rot_y.T, pos0 @ rot_y.T, cell=cell0 @ rot_y.T, pbc=[True, True, False]
    )
    assert d_sq[0, 1] == pytest.approx(4.0, abs=1e-9)

    collinear = np.array([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    _, d2 = gm.find_mic_fast(
        np.array([[6.0, 0.0, 0.0]]), collinear, [True, True, False]
    )
    assert d2[0] == pytest.approx(1.0)
    coplanar = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [5.0, 5.0, 0.0]])
    _, d3 = gm.find_mic_fast(np.array([[6.0, 6.0, 0.0]]), coplanar, [True, True, True])
    assert d3[0] == pytest.approx(np.sqrt(2.0))
    tilted = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [4.0, 3.0, 10.0]])
    _, df = gm.find_mic_fast(np.array([[4.5, 0.0, 5.0]]), tilted, [True, True, False])
    assert df[0] == pytest.approx(np.hypot(0.5, 5.0))
