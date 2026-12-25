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

from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.symmetry.policy import normalize_point_group
from scgo.utils.geometry_math import (
    kabsch_rotation,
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
    s_vals = np.linalg.svd(fc.T @ sc, compute_uv=False)
    rank = int(np.sum(s_vals > 1e-10 * max(float(s_vals[0]), 1.0)))
    if rank >= 2:
        q_mat = np.asarray(kabsch_rotation(sc, fc), dtype=np.float64)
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
    if require_bijection:
        dist = np.linalg.norm(rel_pos[:, None, :] - mapped[None, :, :], axis=2)
    else:
        dist = np.linalg.norm(mapped[:, None, :] - rel_pos[None, :, :], axis=2)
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


def dinfh_inversion_pairs(
    positions: np.ndarray,
    atomic_numbers: Sequence[int] | None,
    *,
    tol: float,
) -> list[tuple[int, int]] | None:
    """Return inversion-through-COM pairs for ``Dinfh``, matched by element.

    Near-miss partners within ``tol`` are accepted. Returns ``None`` when any
    off-center atom lacks an opposite partner of the same atomic number.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    zs: list[int] | None = None
    if atomic_numbers is not None:
        zs = [int(z) for z in atomic_numbers]
        if len(zs) != n:
            return None
    com = pos.mean(axis=0)
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    pair_tol = float(tol)
    if not np.isfinite(pair_tol) or pair_tol <= 0.0:
        return None
    center_tol = 0.5 * pair_tol
    center_seen = False
    for i in range(n):
        if i in used:
            continue
        ri = pos[i] - com
        if float(np.linalg.norm(ri)) < center_tol:
            if center_seen:
                return None
            center_seen = True
            used.add(i)
            continue
        target = 2.0 * com - pos[i]
        best_j: int | None = None
        best_d = float("inf")
        for j in range(n):
            if j == i or j in used:
                continue
            if zs is not None and zs[j] != zs[i]:
                continue
            d = float(np.linalg.norm(pos[j] - target))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is None or best_d > pair_tol:
            return None
        pairs.append((i, best_j))
        used.add(i)
        used.add(best_j)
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
