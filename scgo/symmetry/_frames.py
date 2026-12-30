"""Pure-NumPy frame, orbit-matching, free-axis, and pair-radii primitives.

This module deliberately has **no** ``molsymm`` imports so lightweight modules
such as :mod:`scgo.symmetry.operators` and :mod:`scgo.symmetry.child_geometry`
can import from it without triggering eager native-library loading.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.random import Generator
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.symmetry.policy import normalize_point_group
from scgo.utils.geometry_math import (
    rotation_matrix_a_to_b,
    triu_indices_cached,
)


def pair_radii_and_sums(
    zs: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(radii, iu, ju, radii[iu] + radii[ju])`` for upper-triangle pairs."""
    radii = np.asarray([get_covalent_radius_by_z(int(z)) for z in zs], dtype=np.float64)
    iu, ju = triu_indices_cached(len(radii))
    return radii, iu, ju, radii[iu] + radii[ju]


def fit_world_frame(
    frame_xyz: np.ndarray,
    sym_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``sym_pos = frame_xyz @ Q.T + center`` for ``Q in SO(3)``."""
    if len(sym_pos) <= 1:
        ctr = (
            sym_pos.mean(axis=0) if len(sym_pos) == 1 else np.zeros(3, dtype=np.float64)
        )
        return np.eye(3, dtype=np.float64), ctr
    f_mean = frame_xyz.mean(axis=0)
    s_mean = sym_pos.mean(axis=0)
    fc = frame_xyz - f_mean
    sc = sym_pos - s_mean
    left, s_vals, right = np.linalg.svd(sc.T @ fc)
    rank = int(np.sum(s_vals > 1e-10 * max(float(s_vals[0]), 1.0)))
    if rank >= 2:
        signs = np.ones(3, dtype=np.float64)
        signs[-1] = float(np.sign(np.linalg.det(left @ right)) or 1.0)
        q_mat = np.asarray((left * signs) @ right, dtype=np.float64)
    elif rank == 1:
        pivot = int(np.argmax(np.linalg.norm(fc, axis=1)))
        ef = fc[pivot] / max(float(np.linalg.norm(fc[pivot])), 1e-15)
        es = sc[pivot] / max(float(np.linalg.norm(sc[pivot])), 1e-15)
        q_mat = np.asarray(rotation_matrix_a_to_b(ef, es), dtype=np.float64)
    else:
        q_mat = np.eye(3, dtype=np.float64)
    center = s_mean - f_mean @ q_mat.T
    return q_mat, center


def world_group_ops_and_center(
    analysis: Any, pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return world-frame symmetry operations ``(G, 3, 3)`` and symmetry origin."""
    pos_arr = np.asarray(pos, dtype=np.float64)
    f_xyz = np.asarray(analysis.frame_xyz, dtype=np.float64)
    q_mat, center = fit_world_frame(f_xyz, pos_arr)
    raw_ops = np.asarray(analysis.operations, dtype=np.float64)
    if raw_ops.ndim == 3 and len(raw_ops) > 0:
        ops_world = np.einsum("ij,njk,lk->nil", q_mat, raw_ops, q_mat)
    else:
        ops_world = np.eye(3, dtype=np.float64)[None, :, :]
    return ops_world, center


def match_operation_atoms(
    zs: Sequence[int],
    rel_pos: np.ndarray,
    r_world: np.ndarray,
    tol: float,
    *,
    require_bijection: bool = True,
) -> np.ndarray | None:
    """Match ``rel_pos[j] @ r_world.T`` to same-Z atoms in ``rel_pos`` within ``tol``.

    When ``require_bijection`` is True, returns permutation ``pi(i) = j`` such
    that ``rel_pos[j] @ r_world.T == rel_pos[i]`` and rejects non-bijections.
    When False, checks only that every mapped atom lies within ``tol`` of a
    same-Z atom in ``rel_pos``.
    """
    n = len(zs)
    mapped = rel_pos @ r_world.T
    z_arr = np.asarray(zs, dtype=np.int64)
    same_z = z_arr[:, None] == z_arr[None, :]
    dist = cdist(rel_pos, mapped) if require_bijection else cdist(mapped, rel_pos)
    dist = np.where(same_z, dist, np.inf)
    perm = np.argmin(dist, axis=1).astype(np.int64)
    min_d = dist[np.arange(n), perm]
    if not np.all(min_d <= tol):
        return None
    if require_bijection and len(set(perm.tolist())) != n:
        return None
    return perm


def verify_positions_invariant_under_ops(
    zs: Sequence[int],
    positions: np.ndarray,
    ops: np.ndarray,
    *,
    tol: float = 1e-2,
) -> bool:
    """True when every operation in ``ops`` maps ``positions`` onto same-Z atoms."""
    for op in ops:
        if (
            match_operation_atoms(zs, positions, op, tol, require_bijection=False)
            is None
        ):
            return False
    return True


def _bucket_closure_ok(sub_comp: np.ndarray, b_ops: np.ndarray, atol: float) -> bool:
    """True when every row in ``sub_comp`` matches some row in ``b_ops`` within L-inf ``atol``."""
    return (
        float(np.max(np.min(cdist(sub_comp, b_ops, metric="chebyshev"), axis=1)))
        <= atol
    )


def verify_group_representation(
    ops: np.ndarray,
    perms: np.ndarray,
    *,
    atol: float = 1e-5,
) -> bool:
    """Verify ``{(R_g, pi_g)}`` is a closed finite orthogonal group (ensures ``P_G^2 = P_G``)."""
    ops_a = np.asarray(ops, dtype=np.float64)
    perms_a = np.asarray(perms, dtype=np.int64)
    if (
        ops_a.ndim != 3
        or ops_a.shape[1:] != (3, 3)
        or perms_a.ndim != 2
        or ops_a.shape[0] != perms_a.shape[0]
        or ops_a.shape[0] == 0
        or not np.all(np.isfinite(ops_a))
    ):
        return False
    order, n_atoms = int(ops_a.shape[0]), int(perms_a.shape[1])
    eye3 = np.eye(3, dtype=np.float64)
    if float(np.max(np.abs(np.einsum("gik,gjk->gij", ops_a, ops_a) - eye3))) > atol:
        return False

    ops_flat = ops_a.reshape(order, 9)
    if n_atoms == 0:
        n_buckets = 1
        id_ops = ops_a
        buckets: list[np.ndarray] = [np.arange(order, dtype=np.intp)]
    else:
        ident_perm = np.arange(n_atoms, dtype=np.int64)
        if not np.array_equal(
            np.sort(perms_a, axis=1), np.broadcast_to(ident_perm, (order, n_atoms))
        ):
            return False
        row_dtype = np.dtype((np.void, perms_a.dtype.itemsize * n_atoms))
        perm_keys = (
            np.ascontiguousarray(perms_a, dtype=np.int64).view(row_dtype).ravel()
        )
        u_perms, inv = np.unique(perm_keys, return_inverse=True)
        n_buckets = len(u_perms)
        ident_key = np.ascontiguousarray(ident_perm, dtype=np.int64).view(row_dtype)[0]
        id_pos = int(np.searchsorted(u_perms, ident_key))
        if id_pos >= n_buckets or u_perms[id_pos] != ident_key:
            return False
        id_ops = ops_a[inv == id_pos]
        if n_buckets < order:
            order_by_bucket = np.argsort(inv, kind="mergesort")
            counts = np.bincount(inv, minlength=n_buckets)
            buckets = list(np.split(order_by_bucket, np.cumsum(counts[:-1])))
        else:
            buckets = []

    if not bool(np.any(np.max(np.abs(id_ops - eye3), axis=(1, 2)) <= atol)):
        return False

    for b_idx in buckets:
        if len(b_idx) > 1:
            b_ops = ops_flat[b_idx]
            d_mat = cdist(b_ops, b_ops, metric="chebyshev")
            np.fill_diagonal(d_mat, np.inf)
            if float(np.min(d_mat)) <= atol:
                return False

    comp_flat = (ops_a[None, :, :, :] @ ops_a[:, None, :, :]).reshape(order * order, 9)
    if n_buckets == 1:
        return _bucket_closure_ok(comp_flat, ops_flat, atol)

    comp_perms = perms_a[np.arange(order)[:, None, None], perms_a[None, :, :]].reshape(
        order * order, n_atoms
    )
    comp_keys = np.ascontiguousarray(comp_perms, dtype=np.int64).view(row_dtype).ravel()
    pos = np.searchsorted(u_perms, comp_keys)
    if bool(np.any(pos >= n_buckets)) or not bool(np.all(u_perms[pos] == comp_keys)):
        return False

    if n_buckets == order:
        bucket_to_op = np.empty(order, dtype=np.intp)
        bucket_to_op[inv] = np.arange(order)
        return float(np.max(np.abs(comp_flat - ops_flat[bucket_to_op[pos]]))) <= atol

    comp_order = np.argsort(pos, kind="mergesort")
    u_pos, start_idx = np.unique(pos[comp_order], return_index=True)
    for bid, chunk in zip(
        u_pos.tolist(), np.split(comp_order, start_idx[1:]), strict=True
    ):
        if not _bucket_closure_ok(comp_flat[chunk], ops_flat[buckets[bid]], atol):
            return False
    return True


def orthonormal_free_basis(raw_axes: Sequence[Sequence[float]]) -> np.ndarray:
    """Gram-Schmidt orthonormal rows ``(d, 3)`` spanning a site's Wyckoff tangent space."""
    basis: list[np.ndarray] = []
    for ax in raw_axes:
        vec = np.asarray(ax, dtype=np.float64).copy()
        for prev in basis:
            vec = vec - float(np.dot(vec, prev)) * prev
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-10:
            basis.append(vec / nrm)
    if not basis:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(basis)


def project_onto_basis(delta: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Orthogonal projection of ``delta`` onto orthonormal row-basis ``basis``."""
    if len(basis) == 0:
        return np.zeros(3, dtype=np.float64)
    return (delta @ basis.T) @ basis


def project_orthogonal_to_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove components of ``vec`` along orthonormal row-basis ``basis``."""
    if len(basis) == 0:
        return np.asarray(vec, dtype=np.float64)
    return np.asarray(vec, dtype=np.float64) - (vec @ basis.T) @ basis


def signed_step(rng: Generator, strength: float, *, min_frac: float = 0.5) -> float:
    """Signed step with magnitude in ``[min_frac, 1] * |strength|`` (no near-zeros)."""
    s = abs(float(strength))
    if s < 1e-12:
        return 0.0
    lo = max(0.0, float(min_frac)) * s
    mag = float(rng.uniform(lo, s)) if lo < s else s
    return mag if rng.random() < 0.5 else -mag


def kick_along_free_axes(
    position: np.ndarray,
    axes: Sequence[Sequence[float]],
    rng: Generator,
    strength: float,
) -> np.ndarray:
    """Kick a 3D point along the orthonormalized free-axis basis."""
    out = np.asarray(position, dtype=np.float64).copy()
    for axis in orthonormal_free_basis(axes):
        out = out + signed_step(rng, strength) * axis
    return out


def principal_axis(positions: np.ndarray) -> np.ndarray | None:
    """Return the unit principal axis of ``positions``, or ``None`` if undefined."""
    pos = np.asarray(positions, dtype=np.float64)
    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or pos.shape[0] < 2
        or not np.all(np.isfinite(pos))
    ):
        return None
    centered = pos - pos.mean(axis=0)
    try:
        _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s.size == 0 or float(s[0]) < 1e-12:
        return None
    axis = np.asarray(vt[0], dtype=np.float64)
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-12:
        return None
    return axis / nrm


def _match_nonbipartite_component(
    nodes: list[int],
    sub: np.ndarray,
    pair_tol: float,
) -> list[tuple[int, int]] | None:
    """Exact minimum-weight perfect matching for a small non-bipartite component."""
    k = len(nodes)
    adj: list[list[tuple[int, float]]] = [
        sorted(
            (
                (b, float(sub[a, b]))
                for b in range(k)
                if b != a and sub[a, b] <= pair_tol
            ),
            key=lambda item: item[1],
        )
        for a in range(k)
    ]
    used = [False] * k
    cur_pairs: list[tuple[int, int]] = []
    best_pairs: list[tuple[int, int]] | None = None
    best_cost = float("inf")

    def _dfs(matched_count: int, cur_cost: float) -> None:
        nonlocal best_pairs, best_cost
        if cur_cost >= best_cost:
            return
        if matched_count == k:
            best_cost = cur_cost
            best_pairs = list(cur_pairs)
            return
        pivot = -1
        pivot_cands: list[tuple[int, float]] = []
        min_deg = k + 1
        for u in range(k):
            if used[u]:
                continue
            cands = [(v, w) for v, w in adj[u] if not used[v]]
            if not cands:
                return
            if len(cands) < min_deg:
                min_deg, pivot, pivot_cands = len(cands), u, cands
                if min_deg == 1:
                    break
        used[pivot] = True
        for v, w in pivot_cands:
            used[v] = True
            na, nb = nodes[pivot], nodes[v]
            cur_pairs.append((na, nb) if na < nb else (nb, na))
            _dfs(matched_count + 2, cur_cost + w)
            cur_pairs.pop()
            used[v] = False
        used[pivot] = False

    _dfs(0, 0.0)
    return best_pairs


def _match_inversion_component(
    nodes: list[int],
    dists: np.ndarray,
    pair_tol: float,
) -> list[tuple[int, int]] | None:
    """Find a minimum-weight perfect matching within ``pair_tol`` on one component."""
    k = len(nodes)
    if k % 2 != 0:
        return None
    if k == 2:
        u, v = nodes[0], nodes[1]
        if float(dists[u, v]) > pair_tol:
            return None
        return [(u, v) if u < v else (v, u)]

    sub = dists[np.ix_(nodes, nodes)]
    adj_mask = sub <= pair_tol
    # Attempt 2-coloring (bipartite covers all physically separated linear cores).
    color = [-1] * k
    color[0] = 0
    stack = [0]
    is_bipartite = True
    while stack and is_bipartite:
        u = stack.pop()
        cu = color[u]
        for vi in np.flatnonzero(adj_mask[u]).tolist():
            if color[vi] == -1:
                color[vi] = 1 - cu
                stack.append(vi)
            elif color[vi] == cu:
                is_bipartite = False
                break

    if is_bipartite:
        left = [i for i, c in enumerate(color) if c == 0]
        right = [i for i, c in enumerate(color) if c == 1]
        if len(left) != len(right):
            return None
        bipartite_sub = sub[np.ix_(left, right)]
        cost = np.where(
            bipartite_sub <= pair_tol, bipartite_sub, 1e9 * (1.0 + pair_tol)
        )
        row_ind, col_ind = linear_sum_assignment(cost)
        out: list[tuple[int, int]] = []
        for r, c in zip(row_ind, col_ind, strict=True):
            if float(bipartite_sub[r, c]) > pair_tol:
                return None
            u, v = nodes[left[int(r)]], nodes[right[int(c)]]
            out.append((u, v) if u < v else (v, u))
        return out

    return _match_nonbipartite_component(nodes, sub, pair_tol)


def dinfh_inversion_pairs(
    positions: np.ndarray,
    atomic_numbers: Sequence[int] | None,
    *,
    tol: float,
) -> list[tuple[int, int]] | None:
    """Return inversion-through-COM pairs for ``Dinfh``, matched by element.

    Near-miss partners within ``tol`` are matched via exact minimum-weight
    perfect matching (bipartite Hungarian matching on separated shells, with
    exact backtracking fallback for non-bipartite clusters near the origin).
    Returns ``None`` when any off-center atom lacks an opposite partner of the
    same atomic number.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    zs: np.ndarray | None = None
    if atomic_numbers is not None:
        zs = np.asarray(atomic_numbers, dtype=np.int64)
        if len(zs) != n:
            return None
    pair_tol = float(tol)
    if not np.isfinite(pair_tol) or pair_tol <= 0.0:
        return None
    if n == 0:
        return []
    rel = pos - pos.mean(axis=0)
    # Self-inversion distance is ||r - (-r)|| = 2 * ||r|| <= pair_tol.
    is_center = np.linalg.norm(rel, axis=1) <= (0.5 * pair_tol)
    if int(np.count_nonzero(is_center)) > 1:
        return None
    dists = cdist(rel, -rel)
    np.fill_diagonal(dists, np.inf)
    if zs is not None:
        same_z = zs[:, None] == zs[None, :]
        dists = np.where(same_z, dists, np.inf)
    if np.any(is_center):
        dists[is_center, :] = np.inf
        dists[:, is_center] = np.inf

    off_center = [i for i in range(n) if not bool(is_center[i])]
    if len(off_center) % 2 != 0:
        return None
    if not off_center:
        return []
    n_comp, labels = connected_components(
        dists[np.ix_(off_center, off_center)] <= pair_tol, directed=False
    )
    pairs: list[tuple[int, int]] = []
    for cid in range(n_comp):
        comp = [off_center[idx] for idx in np.flatnonzero(labels == cid).tolist()]
        matched = _match_inversion_component(comp, dists, pair_tol)
        if matched is None:
            return None
        pairs.extend(matched)
    pairs.sort()
    return pairs


def validated_linear_axis(
    pos: np.ndarray,
    *,
    point_group: str,
    tol: float,
    atomic_numbers: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate finite collinearity (and ``Dinfh`` inversion) and return ``(com, axis)``."""
    pg = normalize_point_group(point_group)
    if pg not in {"Cinfv", "Dinfh"}:
        return None
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        return None
    arr = np.asarray(pos, dtype=np.float64)
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) == 0
        or not np.all(np.isfinite(arr))
    ):
        return None
    com = arr.mean(axis=0)
    centered = arr - com
    if len(arr) <= 1 or float(np.max(np.linalg.norm(centered, axis=1))) <= tol_f:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        pa = principal_axis(arr)
        if pa is None:
            return None
        axis = pa
    if len(arr) > 1:
        radial_err = float(
            np.max(np.linalg.norm(centered - (centered @ axis)[:, None] * axis, axis=1))
        )
        if radial_err > tol_f:
            return None
    if pg == "Dinfh" and dinfh_inversion_pairs(arr, atomic_numbers, tol=tol_f) is None:
        return None
    return com, axis
