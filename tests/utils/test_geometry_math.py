"""Tests for distance, rotation, degenerate-axis, and geometric prefilter helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import get_rotation_matrix

from scgo.ase_ga_patches.mutations._common import lift_positions_clear_of_slab
from scgo.exceptions import SCGOValidationError
from scgo.initialization.geometry_helpers import _unit_vector
from scgo.utils import geometric_prefilter
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc,
    top_layer_indices,
)
from scgo.utils.geometric_prefilter import (
    _BLMIN_THRESH_CACHE,
    _triu_cache,
    fails_fast_geometric_prefilter,
)
from scgo.utils.geometry_math import (
    DEGENERATE_AXIS,
    ROTATION_AXIS_TOLERANCE,
    BoundedLRUCache,
    append_unique_unit_vector,
    dense_mst_from_condensed,
    dense_mst_from_weights,
    find_mic_fast,
    in_plane_mic_distance_sq,
    kabsch_rotation_in_plane,
    normalize_or,
    pairwise_distances,
    pbc_neighbour_ranges,
    random_rotation_matrix,
    random_unit_vector,
    rotation_matrix_a_to_b,
    rotation_matrix_axis_angle,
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
    assert np.allclose(_unit_vector(small), DEGENERATE_AXIS)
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
    # Without the prefilter guard, use_mic still calls ASE even if pbc is false.
    forced = pairwise_distances(left, cell=cell, pbc=no_pbc, use_mic=True)
    assert forced.shape == (2, 2)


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

    # Antiparallel (180 degrees) including along x-axis
    for vec in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        r180 = rotation_matrix_a_to_b(vec, -vec)
        assert np.allclose(r180.T @ r180, np.eye(3), atol=1e-12)
        assert pytest.approx(1.0) == float(np.linalg.det(r180))
        assert np.allclose(r180 @ vec, -vec, atol=1e-12)

    # Zero vector -> identity
    assert np.allclose(rotation_matrix_a_to_b(np.zeros(3), b), np.eye(3))


def test_random_rotation_matrix_is_proper_orthogonal() -> None:
    rng = np.random.default_rng(42)
    for _ in range(10):
        r = random_rotation_matrix(rng)
        assert r.shape == (3, 3)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert pytest.approx(1.0, abs=1e-12) == float(np.linalg.det(r))


def test_kabsch_rotation_in_plane_aligns_and_fixes_normal_axis() -> None:
    ref = np.array([[1.0, 0.0, 2.0], [0.0, 2.0, 5.0], [-1.0, 1.0, -3.0]])
    angle = 0.7
    c, s = np.cos(angle), np.sin(angle)
    r_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    moving = ref @ r_z.T
    recovered = kabsch_rotation_in_plane(ref, moving, surface_normal_axis=2)
    assert np.allclose(moving @ recovered.T, ref, atol=1e-10)
    assert np.allclose(recovered[:, 2], [0.0, 0.0, 1.0])
    assert np.allclose(recovered[2, :], [0.0, 0.0, 1.0])

    with pytest.raises(
        SCGOValidationError, match="surface_normal_axis must be 0, 1, or 2"
    ):
        kabsch_rotation_in_plane(ref, moving, surface_normal_axis=3)


def test_combine_atoms_top_layer_indices_and_concatenate() -> None:
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 3.0], [0.0, 0.0, 4.0]])
    assert top_layer_indices(pos, 2, thickness=1.5) == [1, 3]
    assert top_layer_indices(pos, 2, thickness=0.0) == [1]
    assert top_layer_indices(pos, 2, thickness=-1.0) == []
    assert top_layer_indices(pos, 2, thickness=float("nan")) == []
    assert top_layer_indices(np.empty((0, 3)), 2, thickness=2.0) == []

    pos_nan = pos.copy()
    pos_nan[0, 2] = float("nan")
    assert top_layer_indices(pos_nan, 2, thickness=2.0) == []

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


def test_blmin_mutation_does_not_return_stale_cache_result() -> None:
    _BLMIN_THRESH_CACHE.clear()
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


def test_triu_cache_is_lazy_on_cache_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    geometric_prefilter._TRIU_CACHE.clear()
    calls = {"n": 0}
    real_triu = np.triu_indices

    def _counting_triu(n: int, k: int = 0) -> tuple[np.ndarray, np.ndarray]:
        calls["n"] += 1
        return real_triu(n, k=k)

    monkeypatch.setattr(geometric_prefilter.np, "triu_indices", _counting_triu)

    first = _triu_cache(5)
    second = _triu_cache(5)
    assert calls["n"] == 1
    assert first is second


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


def test_scalar_rotation_matrix_a_to_b_edge_cases() -> None:
    """Scalar rotation_matrix_a_to_b handles general, parallel, and 180-deg vectors."""
    rng = np.random.default_rng(314)
    pairs = [
        (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])),
        (np.array([0.6, 0.8, 0.0]), np.array([-0.6, -0.8, 0.0])),
    ]
    for _ in range(15):
        a = rng.standard_normal(3)
        b = rng.standard_normal(3)
        pairs.append((a, b))
    for a, b in pairs:
        rot = rotation_matrix_a_to_b(a, b)
        assert rot.shape == (3, 3)
        np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
        assert float(np.linalg.det(rot)) == pytest.approx(1.0, abs=1e-12)
        ua = a / np.linalg.norm(a)
        ub = b / np.linalg.norm(b)
        np.testing.assert_allclose(rot @ ua, ub, atol=1e-12)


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
