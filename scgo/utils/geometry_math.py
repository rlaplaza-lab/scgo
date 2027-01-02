"""Shared distance, rotation, and unit-vector helpers."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase.geometry import minkowski_reduce, wrap_positions
from numpy.random import Generator
from scipy.spatial.distance import cdist

from scgo.exceptions import SCGOValidationError
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.logging import get_logger
from scgo.utils.validation import validate_surface_normal_axis

logger = get_logger(__name__)

ROTATION_AXIS_TOLERANCE: float = 1e-10
ZERO_VECTOR_TOL: float = 1e-12
_ZERO_VEC_TOL_SQ: float = ZERO_VECTOR_TOL * ZERO_VECTOR_TOL
_CELL_DET_TOL: float = 1e-10
_DET_G_TOL: float = 1e-16
_SHIFT_TOL_SQ: float = 1e-16
_ORTHO_REL_TOL: float = 1e-10
WRAP_EPS: float = 1e-7
_PRIM_PY_MAX_N: int = 40

DEGENERATE_AXIS: np.ndarray = np.array([0.0, 0.0, 1.0])

_MIC_CACHE_MAX = 64
_TRIU_CACHE_MAX = 128

_TRIU_CACHE: BoundedLRUCache[int, tuple[np.ndarray, np.ndarray]] = BoundedLRUCache(
    _TRIU_CACHE_MAX
)


def triu_indices_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached upper-triangle ``(iu, ju)`` indices for an ``(n, n)`` matrix."""
    n_i = int(n)
    cached = _TRIU_CACHE.get(n_i)
    if cached is None:
        iu, ju = np.triu_indices(n_i, k=1)
        iu.setflags(write=False)
        ju.setflags(write=False)
        cached = _TRIU_CACHE.put(n_i, (iu, ju))
    return cached


def effective_pbc_mask(cell: Any, pbc: Any) -> np.ndarray:
    """Return 3-element bool mask of periodic axes with non-degenerate cell vectors."""
    cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
    if cell_arr.shape != (3, 3) or pbc_arr.shape != (3,):
        return np.zeros(3, dtype=bool)
    return pbc_arr & (np.linalg.norm(cell_arr, axis=1) > ZERO_VECTOR_TOL)


def in_plane_pbc_mask(cell: Any, pbc: Any, surface_normal_axis: int = 2) -> np.ndarray:
    """Return effective periodic mask with *surface_normal_axis* forced non-periodic."""
    eff = effective_pbc_mask(cell, pbc).copy()
    eff[int(surface_normal_axis)] = False
    return eff


def mask_in_plane_pbc_copy(
    atoms: Any, surface_normal_axis: int = 2, *, use_mic: bool = True
) -> tuple[Any, bool]:
    """Return ``(atoms_or_copy, eff_use_mic)`` with the surface-normal PBC axis blanked."""
    if not use_mic:
        return atoms, False
    pbc_eff = in_plane_pbc_mask(atoms.get_cell(), atoms.get_pbc(), surface_normal_axis)
    if not bool(np.any(pbc_eff)):
        return atoms, False
    if bool(atoms.pbc[int(surface_normal_axis)]):
        masked = atoms.copy()
        masked.set_pbc(pbc_eff)
        return masked, True
    return atoms, True


def atoms_has_periodic_cell(atoms: Any) -> bool:
    """Return True if *atoms* has any periodic axis with a non-zero cell vector."""
    return bool(np.any(effective_pbc_mask(atoms.get_cell(), atoms.get_pbc())))


def effective_mic_pbc(atoms: Any, *, n_slab: int = 0) -> np.ndarray:
    """Return 3-element PBC mask blanking the surface-normal axis for slab systems."""
    pbc_arr = effective_pbc_mask(atoms.get_cell(), atoms.get_pbc()).copy()
    if int(n_slab) > 0 and int(np.count_nonzero(pbc_arr)) != 2:
        pbc_arr[2] = False
    return pbc_arr


def perpendicular_unit(vec: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector orthogonal to *vec*."""
    v = np.asarray(vec, dtype=float)
    n = float(np.linalg.norm(v))
    if n <= ZERO_VECTOR_TOL:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    u = v / n
    ref = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(u, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=float)
    perp = np.cross(u, ref)
    return perp / float(np.linalg.norm(perp))


@dataclass(frozen=True)
class _ReducedMicCell:
    """Precomputed reduced basis and shift stencil for fast exact MIC queries."""

    has_pbc: bool
    n_pbc: int
    is_orthogonal: bool
    basis: np.ndarray  # (n_pbc, 3) for 1D/2D/3D reduced periodic basis
    proj_inv: np.ndarray  # (3, n_pbc) mapping Cartesian deltas -> fractional coords
    shifts_cart: (
        np.ndarray
    )  # (S, 3) nonzero Voronoi shift vectors (empty if orthogonal)
    min_shift_len: (
        float  # shortest nonzero periodic lattice vector length (inf if no PBC)
    )
    safe_radius_sq: (
        float  # (0.5 * min_shift_len)^2: vectors within this need no shift loop
    )


_MIC_CELL_CACHE: BoundedLRUCache[
    tuple[bytes, tuple[bool, bool, bool]], _ReducedMicCell
] = BoundedLRUCache(_MIC_CACHE_MAX)
_REDUCED_2D_CACHE: BoundedLRUCache[
    bytes, tuple[np.ndarray, np.ndarray, bool, np.ndarray, float]
] = BoundedLRUCache(_MIC_CACHE_MAX)
_PREPARED_PBC_CACHE: BoundedLRUCache[
    tuple[bytes, tuple[bool, bool, bool]], tuple[np.ndarray, np.ndarray, bool]
] = BoundedLRUCache(_MIC_CACHE_MAX)


_WRAP_INV_CACHE: BoundedLRUCache[bytes, np.ndarray | None] = BoundedLRUCache(
    _MIC_CACHE_MAX
)


def _build_2d_reduced_stencil(
    basis_2d: np.ndarray,
) -> tuple[np.ndarray, bool, np.ndarray, float]:
    """Return ``(reduced_basis, is_ortho, nonzero_shifts, min_shift_sq)`` for 2 vectors."""
    b_red, _ = gauss_reduce_2d_vectors(basis_2d)
    n0_sq = float(np.dot(b_red[0], b_red[0]))
    n1_sq = float(np.dot(b_red[1], b_red[1]))
    is_ortho = abs(float(np.dot(b_red[0], b_red[1]))) <= _ORTHO_REL_TOL * math.sqrt(
        max(n0_sq * n1_sq, _ZERO_VEC_TOL_SQ)
    )
    if is_ortho:
        return (
            b_red,
            True,
            np.zeros((0, b_red.shape[1]), dtype=np.float64),
            min(n0_sq, n1_sq),
        )
    shifts = np.array(
        [
            s0 * b_red[0] + s1 * b_red[1]
            for s0 in (-1, 0, 1)
            for s1 in (-1, 0, 1)
            if s0 != 0 or s1 != 0
        ],
        dtype=np.float64,
    )
    min_s_sq = float(np.min(np.einsum("ij,ij->i", shifts, shifts)))
    return b_red, False, shifts, min_s_sq


def _normalize_cell_pbc(cell: Any, pbc: Any) -> tuple[np.ndarray, np.ndarray]:
    cell_arr = np.ascontiguousarray(cell, dtype=np.float64)
    pbc_arr = np.asarray(pbc, dtype=bool)
    if pbc_arr.ndim == 0:
        pbc_arr = np.full(3, bool(pbc_arr), dtype=bool)
    return cell_arr, pbc_arr


def _make_1d_mic_cell(vec: np.ndarray, empty: np.ndarray) -> _ReducedMicCell:
    l_sq = float(np.dot(vec, vec))
    if l_sq <= _ZERO_VEC_TOL_SQ:
        return _ReducedMicCell(
            False, 0, True, empty, empty.T, empty, float("inf"), float("inf")
        )
    l_min = math.sqrt(l_sq)
    basis = vec.reshape(1, 3).copy()
    proj_inv = (vec / l_sq).reshape(3, 1).copy()
    return _ReducedMicCell(True, 1, True, basis, proj_inv, empty, l_min, 0.25 * l_sq)


def _make_2d_mic_cell(vecs_2d: np.ndarray, empty: np.ndarray) -> _ReducedMicCell:
    b_red, is_ortho, shifts, min_s_sq = _build_2d_reduced_stencil(vecs_2d)
    gram = b_red @ b_red.T
    det_g = float(gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0])
    if det_g <= _DET_G_TOL:
        # Collinear periodic basis: reduce to the shortest non-zero generator.
        norms_sq = np.einsum("ij,ij->i", b_red, b_red)
        nonzero = [i for i in range(2) if float(norms_sq[i]) > _ZERO_VEC_TOL_SQ]
        if not nonzero:
            return _ReducedMicCell(
                False, 0, True, empty, empty.T, empty, float("inf"), float("inf")
            )
        best_i = min(nonzero, key=lambda i: float(norms_sq[i]))
        return _make_1d_mic_cell(b_red[best_i], empty)
    proj_inv = b_red.T @ np.linalg.inv(gram)
    return _ReducedMicCell(
        True,
        2,
        is_ortho,
        b_red.copy(),
        proj_inv,
        shifts,
        math.sqrt(min_s_sq),
        0.25 * min_s_sq,
    )


def _make_degenerate_3d_mic_cell(
    cell_arr: np.ndarray, empty: np.ndarray
) -> _ReducedMicCell:
    """Reduce a rank-deficient 3D periodic cell to its linearly independent sub-basis."""
    best_pair: tuple[int, int] | None = None
    best_area_sq = _DET_G_TOL
    for i, j in ((0, 1), (0, 2), (1, 2)):
        cross = np.cross(cell_arr[i], cell_arr[j])
        area_sq = float(np.dot(cross, cross))
        if area_sq > best_area_sq:
            best_area_sq = area_sq
            best_pair = (i, j)
    if best_pair is not None:
        return _make_2d_mic_cell(cell_arr[list(best_pair)], empty)
    norms_sq = np.einsum("ij,ij->i", cell_arr, cell_arr)
    nonzero = [i for i in range(3) if float(norms_sq[i]) > _ZERO_VEC_TOL_SQ]
    if not nonzero:
        return _ReducedMicCell(
            False, 0, True, empty, empty.T, empty, float("inf"), float("inf")
        )
    best_i = min(nonzero, key=lambda i: float(norms_sq[i]))
    return _make_1d_mic_cell(cell_arr[best_i], empty)


def _get_reduced_mic_cell(cell_arr: np.ndarray, pbc_arr: np.ndarray) -> _ReducedMicCell:
    """Return cached reduced periodic basis for exact minimum-image evaluation."""
    if cell_arr.shape != (3, 3) or pbc_arr.size != 3:
        empty = np.zeros((0, 3), dtype=np.float64)
        return _ReducedMicCell(
            False, 0, True, empty, empty.T, empty, float("inf"), float("inf")
        )

    pbc_tuple = (bool(pbc_arr[0]), bool(pbc_arr[1]), bool(pbc_arr[2]))
    key = (cell_arr.tobytes(), pbc_tuple)
    cached = _MIC_CELL_CACHE.get(key)
    if cached is not None:
        return cached

    empty = np.zeros((0, 3), dtype=np.float64)
    eff_pbc = pbc_arr & (np.linalg.norm(cell_arr, axis=1) > ZERO_VECTOR_TOL)
    pbc_axes = [k for k in range(3) if eff_pbc[k]]
    n_pbc = len(pbc_axes)

    if n_pbc == 0:
        entry = _ReducedMicCell(
            False, 0, True, empty, empty.T, empty, float("inf"), float("inf")
        )
    elif n_pbc == 1:
        entry = _make_1d_mic_cell(cell_arr[pbc_axes[0]], empty)
    elif n_pbc == 2:
        entry = _make_2d_mic_cell(cell_arr[pbc_axes], empty)
    else:
        if abs(float(np.linalg.det(cell_arr))) <= _CELL_DET_TOL:
            entry = _make_degenerate_3d_mic_cell(cell_arr, empty)
        else:
            try:
                rcell, _ = minkowski_reduce(cell_arr, eff_pbc)
                rcell = np.asarray(rcell, dtype=np.float64)
                rcell_inv = np.linalg.inv(rcell)
            except (np.linalg.LinAlgError, ValueError, RuntimeError):
                entry = _make_degenerate_3d_mic_cell(cell_arr, empty)
            else:
                gram = rcell @ rcell.T
                diag = np.sqrt(np.maximum(np.diag(gram), _ZERO_VEC_TOL_SQ))
                off_tol = _ORTHO_REL_TOL
                is_ortho = (
                    abs(float(gram[0, 1])) <= off_tol * float(diag[0] * diag[1])
                    and abs(float(gram[0, 2])) <= off_tol * float(diag[0] * diag[2])
                    and abs(float(gram[1, 2])) <= off_tol * float(diag[1] * diag[2])
                )
                if is_ortho:
                    shifts = empty
                    min_s_sq = float(min(gram[0, 0], gram[1, 1], gram[2, 2]))
                else:
                    shifts = np.array(
                        [
                            s0 * rcell[0] + s1 * rcell[1] + s2 * rcell[2]
                            for s0 in (-1, 0, 1)
                            for s1 in (-1, 0, 1)
                            for s2 in (-1, 0, 1)
                            if s0 != 0 or s1 != 0 or s2 != 0
                        ],
                        dtype=np.float64,
                    )
                    min_s_sq = float(np.min(np.einsum("ij,ij->i", shifts, shifts)))
                entry = _ReducedMicCell(
                    True,
                    3,
                    is_ortho,
                    rcell,
                    rcell_inv,
                    shifts,
                    math.sqrt(min_s_sq),
                    0.25 * min_s_sq,
                )

    entry.basis.flags.writeable = False
    entry.proj_inv.flags.writeable = False
    entry.shifts_cart.flags.writeable = False
    return _MIC_CELL_CACHE.put(key, entry)


def get_reduced_2d_cell(
    cell_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray, float]:
    """Cached 2D Gauss-reduced cell, inverse, orthogonality flag, nonzero shifts, and safe_radius_sq."""
    arr = np.ascontiguousarray(cell_2d, dtype=np.float64)
    if arr.shape != (2, 2):
        raise SCGOValidationError(
            f"get_reduced_2d_cell expects shape (2, 2), got {arr.shape}"
        )
    key = arr.tobytes()
    cached = _REDUCED_2D_CACHE.get(key)
    if cached is not None:
        return cached
    cell_red, is_ortho, shifts, min_s_sq = _build_2d_reduced_stencil(arr)
    inv_red = np.linalg.inv(cell_red)
    cell_red.flags.writeable = False
    inv_red.flags.writeable = False
    shifts.flags.writeable = False
    entry = (cell_red, inv_red, is_ortho, shifts, 0.25 * min_s_sq)
    return _REDUCED_2D_CACHE.put(key, entry)


def _refine_mic_sq(
    base: np.ndarray,
    best_sq: np.ndarray,
    shifts: np.ndarray,
    safe_radius_sq: float,
    *,
    need_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Refine squared Euclidean lengths over Voronoi shifts for vectors outside the safe ball."""
    need = best_sq > safe_radius_sq if need_mask is None else need_mask
    all_need = bool(np.all(need))
    sub_base = base if all_need else base[need]
    sub_sq = best_sq if all_need else best_sq[need].copy()
    ein = "ijk,ijk->ij" if sub_base.ndim == 3 else "ij,ij->i"
    for shift in shifts:
        cand = sub_base + shift
        np.minimum(sub_sq, np.einsum(ein, cand, cand), out=sub_sq)
    if not all_need:
        best_sq[need] = sub_sq
    return best_sq


def _eval_mic_base(
    vectors: np.ndarray,
    mic_cell: _ReducedMicCell,
    *,
    return_vectors: bool,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Evaluate exact MIC lengths (and optionally vectors) using a reduced cell."""
    frac = vectors @ mic_cell.proj_inv
    round_frac = np.round(frac)
    base = vectors - round_frac @ mic_cell.basis
    best_sq = np.einsum("ij,ij->i", base, base)
    if mic_cell.is_orthogonal:
        return (base if return_vectors else None), np.sqrt(best_sq)
    if mic_cell.n_pbc < 3:
        base_pbc = (frac - round_frac) @ mic_cell.basis
        check_sq = np.einsum("ij,ij->i", base_pbc, base_pbc)
    else:
        check_sq = best_sq
    if float(check_sq.max()) <= mic_cell.safe_radius_sq:
        return (base if return_vectors else None), np.sqrt(best_sq)

    need = check_sq > mic_cell.safe_radius_sq
    if not return_vectors:
        return None, np.sqrt(
            _refine_mic_sq(
                base,
                best_sq,
                mic_cell.shifts_cart,
                mic_cell.safe_radius_sq,
                need_mask=need,
            )
        )

    all_need = bool(np.all(need))
    sub_base = base if all_need else base[need]
    sub_sq = best_sq if all_need else best_sq[need].copy()
    best_vec = base.copy()
    sub_vec = best_vec if all_need else sub_base.copy()
    for shift in mic_cell.shifts_cart:
        cand = sub_base + shift
        cand_sq = np.einsum("ij,ij->i", cand, cand)
        better = cand_sq < sub_sq
        if np.any(better):
            sub_sq[better] = cand_sq[better]
            sub_vec[better] = cand[better]
    if not all_need:
        best_sq[need] = sub_sq
        best_vec[need] = sub_vec
    return best_vec, np.sqrt(best_sq)


def find_mic_fast(
    vectors: np.ndarray,
    cell: Any,
    pbc: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-image vectors and lengths using a cached reduced periodic basis.

    Accepts a ``(N, 3)`` array (or single ``(3,)`` vector, returned as ``(1, 3)``
    and ``(1,)``) and computes the exact orthogonal-projection minimum image on
    the periodic sub-basis. Matches ``ase.geometry.find_mic`` when non-periodic
    cell vectors are orthogonal to periodic axes, and yields strictly shorter
    exact periodic images when a non-periodic vector is tilted.
    """
    vecs = np.asarray(vectors, dtype=np.float64)
    if vecs.ndim == 1:
        vecs = vecs.reshape(1, 3)
    if len(vecs) == 0:
        return vecs.copy(), np.zeros(0, dtype=np.float64)
    if cell is None or pbc is None:
        return vecs.copy(), np.linalg.norm(vecs, axis=1)

    cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
    mic_cell = _get_reduced_mic_cell(cell_arr, pbc_arr)
    if not mic_cell.has_pbc:
        return vecs.copy(), np.linalg.norm(vecs, axis=1)

    best_vec, dists = _eval_mic_base(vecs, mic_cell, return_vectors=True)
    if best_vec is None:
        raise RuntimeError("_eval_mic_base(return_vectors=True) returned None")
    return best_vec, dists


def _mic_lengths_fast(
    vectors: np.ndarray,
    cell_arr: np.ndarray,
    pbc_arr: np.ndarray,
) -> np.ndarray:
    """Fast minimum-image lengths for ``(M, 3)`` vectors without tracking best vectors."""
    if len(vectors) == 0:
        return np.zeros(0, dtype=np.float64)
    mic_cell = _get_reduced_mic_cell(cell_arr, pbc_arr)
    if not mic_cell.has_pbc:
        return np.linalg.norm(vectors, axis=1)

    _, dists = _eval_mic_base(vectors, mic_cell, return_vectors=False)
    return dists


def normalize_or(
    v: np.ndarray,
    *,
    tol: float = ZERO_VECTOR_TOL,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``v / ||v||``, or ``fallback`` (default ``[0, 0, 1]``) when ``||v|| < tol``."""
    arr = np.asarray(v, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < tol:
        if fallback is not None:
            return np.array(fallback, dtype=float, copy=True)
        return DEGENERATE_AXIS.copy()
    return arr / norm


def random_unit_vector(rng: Any) -> np.ndarray:
    """Unit vector from ``rng.standard_normal``. A near-zero draw becomes ``[0, 0, 1]``."""
    return normalize_or(rng.standard_normal(3))


def append_unique_unit_vector(
    candidates: list[np.ndarray],
    vector: Any,
    tol: float = 0.995,
) -> None:
    """Normalize ``vector`` and append to ``candidates`` unless nearly parallel to an existing entry."""
    unit = np.array(vector, dtype=float, copy=True)
    norm = float(np.linalg.norm(unit))
    if norm <= ZERO_VECTOR_TOL:
        return
    unit /= norm
    for existing in candidates:
        if float(np.dot(unit, existing)) > tol:
            return
    candidates.append(unit)


def pairwise_distances(
    left: np.ndarray,
    right: np.ndarray | None = None,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
    require_any_pbc: bool = False,
) -> np.ndarray:
    """Pairwise distances. MIC requires ``use_mic`` and, if requested, some PBC."""
    left_arr = np.asarray(left, dtype=np.float64)
    apply_mic = bool(use_mic) and cell is not None and pbc is not None
    if require_any_pbc:
        apply_mic = apply_mic and bool(np.any(pbc))
    if apply_mic:
        cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
        if right is None:
            n = len(left_arr)
            if n <= 1:
                return np.zeros((n, n), dtype=np.float64)
            iu, ju = triu_indices_cached(n)
            dists_u = _mic_lengths_fast(left_arr[ju] - left_arr[iu], cell_arr, pbc_arr)
            out = np.zeros((n, n), dtype=np.float64)
            out[iu, ju] = dists_u
            out[ju, iu] = dists_u
            return out
        right_arr = np.asarray(right, dtype=np.float64)
        n_l, n_r = len(left_arr), len(right_arr)
        if n_l == 0 or n_r == 0:
            return np.zeros((n_l, n_r), dtype=np.float64)
        diffs = (right_arr[None, :, :] - left_arr[:, None, :]).reshape(-1, 3)
        return _mic_lengths_fast(diffs, cell_arr, pbc_arr).reshape(n_l, n_r)
    if right is None:
        return cdist(left_arr, left_arr)
    return cdist(left_arr, np.asarray(right, dtype=np.float64))


def rotation_matrix_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Right-handed rotation. Row vectors use ``p @ R.T``. Near-zero axis is ``I``."""
    u = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(u))
    if norm < ROTATION_AXIS_TOLERANCE:
        return np.eye(3)
    x, y, z = u / norm
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    one_minus_c = 1.0 - c
    return np.array(
        [
            [
                c + x * x * one_minus_c,
                x * y * one_minus_c - z * s,
                x * z * one_minus_c + y * s,
            ],
            [
                y * x * one_minus_c + z * s,
                c + y * y * one_minus_c,
                y * z * one_minus_c - x * s,
            ],
            [
                z * x * one_minus_c - y * s,
                z * y * one_minus_c + x * s,
                c + z * z * one_minus_c,
            ],
        ]
    )


def kabsch_proper_and_improper(
    reference: np.ndarray, moving: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R_proper, R_improper)`` in O(d) from one SVD so ``moving @ R.T`` fits ``reference``."""
    dim = int(reference.shape[1])
    left, _, right = np.linalg.svd(reference.T @ moving)
    det_sign = float(np.sign(np.linalg.det(left @ right)) or 1.0)
    signs_prop = np.ones(dim, dtype=float)
    signs_prop[-1] = det_sign
    signs_imp = np.ones(dim, dtype=float)
    signs_imp[-1] = -det_sign
    return (left * signs_prop) @ right, (left * signs_imp) @ right


def kabsch_rotation(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Proper rotation ``R`` so ``moving @ R.T`` fits centered ``reference`` (no reflection)."""
    dim = int(reference.shape[1])
    left, _, right = np.linalg.svd(reference.T @ moving)
    signs = np.ones(dim, dtype=float)
    signs[-1] = float(np.sign(np.linalg.det(left @ right)) or 1.0)
    return (left * signs) @ right


def rotation_matrix_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return rotation ``R`` with ``R @ a_hat == b_hat`` (3x3, unit vectors)."""
    a_arr = np.asarray(a, dtype=float).reshape(3)
    b_arr = np.asarray(b, dtype=float).reshape(3)
    ax, ay, az = float(a_arr[0]), float(a_arr[1]), float(a_arr[2])
    bx, by, bz = float(b_arr[0]), float(b_arr[1]), float(b_arr[2])
    na = math.sqrt(ax * ax + ay * ay + az * az)
    nb = math.sqrt(bx * bx + by * by + bz * bz)
    if na < 1e-14 or nb < 1e-14:
        return np.eye(3)
    ax /= na
    ay /= na
    az /= na
    bx /= nb
    by /= nb
    bz /= nb
    vx = ay * bz - az * by
    vy = az * bx - ax * bz
    vz = ax * by - ay * bx
    s2 = vx * vx + vy * vy + vz * vz
    s = math.sqrt(s2)
    c = ax * bx + ay * by + az * bz
    if s < ROTATION_AXIS_TOLERANCE:
        if c > 0.0:
            return np.eye(3)
        # 180°: rotate around any axis perpendicular to a -> R = 2 u u^T - I
        if abs(ax) > 0.9:
            ox, oy, oz = -ay * ax, 1.0 - ay * ay, -ay * az
        else:
            ox, oy, oz = 1.0 - ax * ax, -ax * ay, -ax * az
        on = math.sqrt(ox * ox + oy * oy + oz * oz)
        ox /= on
        oy /= on
        oz /= on
        return np.array(
            [
                [2.0 * ox * ox - 1.0, 2.0 * ox * oy, 2.0 * ox * oz],
                [2.0 * oy * ox, 2.0 * oy * oy - 1.0, 2.0 * oy * oz],
                [2.0 * oz * ox, 2.0 * oz * oy, 2.0 * oz * oz - 1.0],
            ],
            dtype=float,
        )
    k = (1.0 - c) / s2
    kxx = k * vx * vx
    kyy = k * vy * vy
    kzz = k * vz * vz
    kxy = k * vx * vy
    kxz = k * vx * vz
    kyz = k * vy * vz
    return np.array(
        [
            [1.0 - kyy - kzz, -vz + kxy, vy + kxz],
            [vz + kxy, 1.0 - kxx - kzz, -vx + kyz],
            [-vy + kxz, vx + kyz, 1.0 - kxx - kyy],
        ],
        dtype=float,
    )


def random_rotation_matrix(rng: Generator) -> np.ndarray:
    """Uniform random rotation (Haar on SO(3)) via random quaternion."""
    u1, u2, u3 = rng.random(3)
    q1 = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
    q2 = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2.0 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2.0 * np.pi * u3)
    return np.array(
        [
            [
                1.0 - 2.0 * (q3 * q3 + q4 * q4),
                2.0 * (q2 * q3 - q1 * q4),
                2.0 * (q2 * q4 + q1 * q3),
            ],
            [
                2.0 * (q2 * q3 + q1 * q4),
                1.0 - 2.0 * (q2 * q2 + q4 * q4),
                2.0 * (q3 * q4 - q1 * q2),
            ],
            [
                2.0 * (q2 * q4 - q1 * q3),
                2.0 * (q3 * q4 + q1 * q2),
                1.0 - 2.0 * (q2 * q2 + q3 * q3),
            ],
        ]
    )


def rotate_positions_about_point(
    positions: np.ndarray,
    center: np.ndarray,
    rotation: np.ndarray,
) -> np.ndarray:
    """Rotate row-vector ``positions`` about ``center`` with ``p @ R.T``."""
    pos = np.asarray(positions, dtype=float)
    c = np.asarray(center, dtype=float)
    r = np.asarray(rotation, dtype=float)
    return c + (pos - c) @ r.T


def mic_displacement(
    origin: np.ndarray,
    target: np.ndarray,
    cell: Any,
    pbc: Any,
    *,
    use_mic: bool = True,
) -> np.ndarray:
    """Displacement from ``origin`` to ``target``, optionally through the MIC."""
    delta = np.asarray(target, dtype=float) - np.asarray(origin, dtype=float)
    if not use_mic or pbc is None or cell is None or not np.any(pbc):
        return delta
    mic, _dist = find_mic_fast(delta.reshape(1, 3), cell, pbc)
    return np.asarray(mic[0], dtype=float)


def unwrap_fragment_positions(
    positions: np.ndarray,
    cell: Any,
    pbc: Any,
    *,
    use_mic: bool = True,
    anchor_row: int = 0,
) -> np.ndarray:
    """Unwrap ``positions`` around ``positions[anchor_row]`` via minimum-image displacements."""
    arr = np.asarray(positions, dtype=float)
    if len(arr) <= 1 or not use_mic or pbc is None or cell is None or not np.any(pbc):
        return arr.copy()
    idx = int(anchor_row)
    origin = arr[idx]
    mic_deltas, _ = find_mic_fast(arr - origin, cell, pbc)
    unwrapped = origin + mic_deltas
    unwrapped[idx] = origin
    return unwrapped


def gauss_reduce_2d_vectors(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D Lagrange/Gauss lattice reduction in ``SL_2(Z)``.

    Given ``vectors`` of shape ``(2, D)`` (``D in {2, 3}``), returns
    ``(reduced, u_mat)`` with ``reduced = u_mat @ vectors``, ``det(u_mat) == +1``,
    ``||reduced[0]|| <= ||reduced[1]||``, and
    ``|dot(reduced[0], reduced[1])| <= 0.5 * ||reduced[0]||^2`` so the 9-image
    ``{-1, 0, 1}^2`` stencil always contains the exact 2D Voronoi minimum image.
    """
    b = np.array(vectors, dtype=float, copy=True)
    if b.ndim != 2 or b.shape[0] != 2:
        raise SCGOValidationError(
            f"gauss_reduce_2d_vectors expects shape (2, D), got {b.shape}"
        )
    u_mat = np.eye(2, dtype=int)
    for _ in range(64):
        n0 = float(np.dot(b[0], b[0]))
        n1 = float(np.dot(b[1], b[1]))
        if n1 < n0:
            b[[0, 1]] = b[[1, 0]]
            u_mat[[0, 1]] = u_mat[[1, 0]]
            n0 = n1
        if n0 <= _ZERO_VEC_TOL_SQ:
            break
        mu = int(np.round(float(np.dot(b[0], b[1])) / n0))
        if mu != 0:
            b[1] = b[1] - mu * b[0]
            u_mat[1] = u_mat[1] - mu * u_mat[0]
        if (
            float(np.dot(b[1], b[1])) >= n0 * (1.0 - ZERO_VECTOR_TOL)
            and int(np.round(float(np.dot(b[0], b[1])) / n0)) == 0
        ):
            break
    if int(u_mat[0, 0] * u_mat[1, 1] - u_mat[0, 1] * u_mat[1, 0]) < 0:
        b[1] = -b[1]
        u_mat[1] = -u_mat[1]
    return b, u_mat


def in_plane_mic_distance_sq(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    cell: Any = None,
    pbc: Any = None,
    *,
    surface_normal_axis: int = 2,
) -> np.ndarray:
    """Pairwise squared in-plane distances ``(len(pos_a), len(pos_b))`` honoring 1D/2D PBC MIC.

    Handles 1D periodic cells analytically in Cartesian space (even when the
    non-periodic lattice vector is non-orthogonal or zero) and applies 2D
    Lagrange/Gauss basis reduction for 2D periodic cells so the ``{-1, 0, 1}^2``
    Voronoi stencil is exact for arbitrarily skewed cells.
    """
    validate_surface_normal_axis(surface_normal_axis)
    axis = int(surface_normal_axis)
    in_plane = [ax for ax in range(3) if ax != axis]
    a_arr = np.asarray(pos_a, dtype=float)
    b_arr = np.asarray(pos_b, dtype=float)
    if (
        a_arr.ndim != 2
        or b_arr.ndim != 2
        or a_arr.shape[1] not in (2, 3)
        or b_arr.shape[1] not in (2, 3)
    ):
        raise SCGOValidationError(
            "in_plane_mic_distance_sq expects 2D coordinate arrays of shape (N, 2) or (N, 3), "
            f"got {a_arr.shape} and {b_arr.shape}."
        )
    a_2d = a_arr[:, in_plane] if a_arr.shape[1] == 3 else a_arr
    b_2d = b_arr[:, in_plane] if b_arr.shape[1] == 3 else b_arr
    if len(a_2d) == 0 or len(b_2d) == 0:
        return np.zeros((len(a_2d), len(b_2d)), dtype=float)

    if cell is not None and pbc is not None:
        cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
        pbc_2d = pbc_arr[in_plane] if pbc_arr.size == 3 else pbc_arr
        if (
            cell_arr.shape == (3, 3)
            and a_arr.shape[1] == 3
            and b_arr.shape[1] == 3
            and np.any(np.abs(cell_arr[in_plane, axis]) > ZERO_VECTOR_TOL)
        ):
            # Tilted slab plane: project 3D coordinates and periodic lattice
            # vectors onto an orthonormal 2D basis spanning cell[in_plane].
            v0, v1 = cell_arr[in_plane[0]], cell_arr[in_plane[1]]
            n0 = float(np.linalg.norm(v0))
            if n0 > ZERO_VECTOR_TOL:
                e0 = v0 / n0
                u1 = v1 - float(np.dot(v1, e0)) * e0
                n1 = float(np.linalg.norm(u1))
                e1 = u1 / n1 if n1 > ZERO_VECTOR_TOL else perpendicular_unit(e0)
                q_mat = np.vstack([e0, e1])
                a_2d = a_arr @ q_mat.T
                b_2d = b_arr @ q_mat.T
                cell_2d = cell_arr[in_plane] @ q_mat.T
            else:
                cell_2d = cell_arr[np.ix_(in_plane, in_plane)]
        else:
            cell_2d = (
                cell_arr[np.ix_(in_plane, in_plane)]
                if cell_arr.shape == (3, 3)
                else cell_arr
            )
        if cell_2d.shape == (2, 2) and pbc_2d.size == 2:
            eff_pbc = pbc_2d & (np.linalg.norm(cell_2d, axis=1) > ZERO_VECTOR_TOL)
            n_pbc = int(np.count_nonzero(eff_pbc))

            def _mic_1d_sq(vec: np.ndarray) -> np.ndarray:
                raw = a_2d[:, None, :] - b_2d[None, :, :]
                n_shift = np.round((raw @ vec) / float(np.dot(vec, vec)))
                diff = raw - n_shift[..., None] * vec
                return np.sum(diff * diff, axis=2)

            if n_pbc == 1:
                return _mic_1d_sq(cell_2d[0 if bool(eff_pbc[0]) else 1])
            if n_pbc == 2:
                if abs(float(np.linalg.det(cell_2d))) > _CELL_DET_TOL:
                    cell_red, inv_red, is_ortho, shifts_2d, safe_r_sq = (
                        get_reduced_2d_cell(cell_2d)
                    )
                    df_red = (a_2d @ inv_red)[:, None, :] - (b_2d @ inv_red)[None, :, :]
                    df_red -= np.round(df_red)
                    base_cart = df_red @ cell_red
                    best_sq = np.einsum("ijk,ijk->ij", base_cart, base_cart)
                    if is_ortho or float(best_sq.max()) <= safe_r_sq:
                        return best_sq
                    return _refine_mic_sq(base_cart, best_sq, shifts_2d, safe_r_sq)
                # Collinear non-zero 2D lattice vectors span a 1D periodic lattice;
                # project along the shorter vector (avoids singular minkowski_reduce).
                shorter = (
                    cell_2d[0]
                    if float(np.dot(cell_2d[0], cell_2d[0]))
                    <= float(np.dot(cell_2d[1], cell_2d[1]))
                    else cell_2d[1]
                )
                return _mic_1d_sq(shorter)

    diff_xy = a_2d[:, None, :] - b_2d[None, :, :]
    return np.sum(diff_xy * diff_xy, axis=2)


def pbc_neighbour_ranges(
    pbc: Any,
    cell: np.ndarray | None = None,
    max_cutoff: float | None = None,
    *,
    max_images: int = 4,
) -> list[list[int]]:
    """Periodic image stencil per axis derived from perpendicular periodic altitudes.

    Uses the Gram matrix of the periodic sub-basis ``cell[pbc_axes]`` so both
    2D slabs with zero non-periodic vector and slabs with tilted vacuum vectors
    yield exact in-plane perpendicular altitudes.
    """
    pbc_arr = np.asarray(pbc, dtype=bool)
    if pbc_arr.ndim == 0:
        pbc_arr = np.full(3, bool(pbc_arr), dtype=bool)
    pbc_axes = [i for i in range(3) if bool(pbc_arr[i])]

    altitudes = np.full(3, np.inf, dtype=float)
    if (
        pbc_axes
        and cell is not None
        and max_cutoff is not None
        and float(max_cutoff) > 0.0
    ):
        cell_arr = np.asarray(cell, dtype=float)
        if cell_arr.shape == (3, 3):
            basis = cell_arr[pbc_axes]
            gram = basis @ basis.T
            if abs(float(np.linalg.det(gram))) > _CELL_DET_TOL * _CELL_DET_TOL:
                inv_diag = np.diag(np.linalg.inv(gram))
                for k, ax in enumerate(pbc_axes):
                    if inv_diag[k] > _ZERO_VEC_TOL_SQ:
                        altitudes[ax] = 1.0 / math.sqrt(float(inv_diag[k]))
            else:
                vec_norms = np.linalg.norm(basis, axis=1)
                for k, ax in enumerate(pbc_axes):
                    if vec_norms[k] > ZERO_VECTOR_TOL:
                        altitudes[ax] = float(vec_norms[k])

    ranges: list[list[int]] = []
    for i in range(3):
        if not bool(pbc_arr[i]):
            ranges.append([0])
            continue
        n_img = 1
        if max_cutoff is not None and np.isfinite(altitudes[i]) and altitudes[i] > 1e-8:
            needed = int(np.ceil(float(max_cutoff) / float(altitudes[i])))
            if needed > max_images:
                logger.warning(
                    "pbc_neighbour_ranges clamped axis %d periodic stencil from "
                    "±%d to ±%d (max_cutoff=%.3f Å, altitude=%.3f Å); periodic "
                    "contacts beyond ±%d images may be missed.",
                    i,
                    needed,
                    max_images,
                    float(max_cutoff),
                    float(altitudes[i]),
                    max_images,
                )
            n_img = max(1, min(max_images, needed))
        ranges.append(list(range(-n_img, n_img + 1)))
    return ranges


def quadratic_pair_clash_roots(
    dx: np.ndarray, dv: np.ndarray, d_min_sq: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``||dx_k + t * dv_k||^2 = d_min_sq_k`` for pair clash intervals.

    Returns ``(a, b, c, disc)`` arrays where ``a t^2 + 2 b t + c = 0`` and
    ``disc = b^2 - a c``.
    """
    a = np.einsum("ij,ij->i", dv, dv)
    b = np.einsum("ij,ij->i", dx, dv)
    c = np.einsum("ij,ij->i", dx, dx) - d_min_sq
    return a, b, c, b * b - a * c


def prepare_reduced_pbc_cell(
    cell: Any, pbc: Any
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(reduced_cell, effective_pbc, has_pbc)`` with 2D Gauss-reduced periodic axes."""
    cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
    if cell_arr.shape != (3, 3) or pbc_arr.size != 3:
        return cell_arr, pbc_arr, False
    pbc_tuple = (bool(pbc_arr[0]), bool(pbc_arr[1]), bool(pbc_arr[2]))
    key = (cell_arr.tobytes(), pbc_tuple)
    cached = _PREPARED_PBC_CACHE.get(key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy(), cached[2]

    eff_pbc = pbc_arr & (np.linalg.norm(cell_arr, axis=1) > ZERO_VECTOR_TOL)
    has_pbc = bool(np.any(eff_pbc))
    work_cell = cell_arr.copy()
    if has_pbc:
        pbc_axes = [k for k in range(3) if eff_pbc[k]]
        if len(pbc_axes) == 2:
            red_vecs, _ = gauss_reduce_2d_vectors(work_cell[pbc_axes])
            work_cell[pbc_axes[0]] = red_vecs[0]
            work_cell[pbc_axes[1]] = red_vecs[1]

    work_cell.setflags(write=False)
    eff_pbc.setflags(write=False)
    _PREPARED_PBC_CACHE.put(key, (work_cell, eff_pbc, has_pbc))
    return work_cell.copy(), eff_pbc.copy(), has_pbc


def _cached_wrap_inv(cell_bytes: bytes) -> np.ndarray | None:
    sentinel = object()
    cached = _WRAP_INV_CACHE.get(cell_bytes, sentinel)
    if cached is not sentinel:
        return cached
    arr = np.frombuffer(cell_bytes, dtype=np.float64).reshape(3, 3)
    inv: np.ndarray | None = None
    if abs(float(np.linalg.det(arr))) > _CELL_DET_TOL:
        try:
            inv = np.linalg.inv(arr)
            inv.setflags(write=False)
        except np.linalg.LinAlgError:
            inv = None
    return _WRAP_INV_CACHE.put(cell_bytes, inv)


def wrap_fractional_coords(frac: np.ndarray, *, tol: float = WRAP_EPS) -> np.ndarray:
    """Fold fractional coordinates into ``[0, 1)``, snapping values within ``tol`` of 0."""
    wrapped = frac - np.floor(frac + tol)
    wrapped[np.abs(wrapped) <= tol] = 0.0
    return wrapped


def wrap_periodic_positions(
    positions: np.ndarray,
    cell_arr: np.ndarray,
    eff_pbc: np.ndarray,
    has_pbc: bool,
    *,
    tags: np.ndarray | None = None,
    split_tag_zero: bool = True,
) -> np.ndarray:
    """Fold periodic coordinates into ``[0, 1)`` while keeping rigid tag groups intact.

    When *split_tag_zero* is True (default), ``tag == 0`` atoms wrap
    individually and ``tag != 0`` moieties wrap rigidly by their first atom.
    When *split_tag_zero* is False, ``tag == 0`` also wraps rigidly as a unit.
    """
    pos = np.asarray(positions, dtype=float)
    if not has_pbc or len(pos) == 0:
        return pos
    c_arr = np.ascontiguousarray(cell_arr, dtype=np.float64)
    cell_inv = _cached_wrap_inv(c_arr.tobytes()) if c_arr.shape == (3, 3) else None
    pbc_mask = np.asarray(eff_pbc, dtype=bool)

    def _wrap_block(pts: np.ndarray) -> np.ndarray:
        if cell_inv is None:
            return np.asarray(wrap_positions(pts, c_arr, pbc=pbc_mask), dtype=float)
        shifts = np.floor(pts @ cell_inv + WRAP_EPS)
        shifts[:, ~pbc_mask] = 0.0
        return pts - shifts @ c_arr

    if tags is None:
        return _wrap_block(pos)
    out = pos.copy()
    tag_arr = np.asarray(tags, dtype=int)
    if split_tag_zero:
        zero_mask = tag_arr == 0
        if bool(np.any(zero_mask)):
            out[zero_mask] = _wrap_block(out[zero_mask])
        rigid_tags = np.unique(tag_arr[~zero_mask])
    else:
        rigid_tags = np.unique(tag_arr)
    for t_val in rigid_tags:
        grp = np.flatnonzero(tag_arr == int(t_val))
        if len(grp) == 0:
            continue
        delta = _wrap_block(out[grp[0] : grp[0] + 1])[0] - out[grp[0]]
        if np.any(delta != 0.0):
            out[grp] += delta
    return out


def unwrap_connected_pbc(
    positions: np.ndarray,
    cell: Any,
    pbc: Any,
    *,
    anchor_index: int = 0,
    max_edge_matrix: np.ndarray | None = None,
    units: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Unwrap a periodic cluster along its minimum-image Prim's MST.

    Walking the MIC MST preserves intact clusters whose total span exceeds
    ``L / 2`` (provided individual bonds are shorter than ``L / 2``). When
    *max_edge_matrix* is provided, edges exceeding the threshold are skipped so
    disconnected components remain independent. When *units* is provided, each
    atom index group is translated rigidly along the unit-level MIC MST so
    multi-atom moieties are never split.
    """
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    if n <= 1:
        return pos.copy()
    cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
    if cell_arr.shape != (3, 3) or not bool(np.any(pbc_arr)):
        return pos.copy()
    mic_cell = _get_reduced_mic_cell(cell_arr, pbc_arr)
    if not mic_cell.has_pbc:
        return pos.copy()

    if mic_cell.safe_radius_sq > 0.0:
        proj_pos = (
            pos if mic_cell.n_pbc == 3 else (pos @ mic_cell.proj_inv) @ mic_cell.basis
        )
        span = proj_pos.max(axis=0) - proj_pos.min(axis=0)
        if float(np.dot(span, span)) <= mic_cell.safe_radius_sq:
            return pos.copy()

    unit_list: list[np.ndarray] | None = None
    if units is not None:
        raw_units = [np.asarray(u, dtype=int) for u in units if len(u) > 0]
        if len(raw_units) <= 1:
            return pos.copy()
        if not (len(raw_units) == n and all(len(u) == 1 for u in raw_units)):
            unit_list = raw_units

    d_mat = pairwise_distances(
        pos, cell=cell_arr, pbc=pbc_arr, use_mic=True, require_any_pbc=True
    )
    np.fill_diagonal(d_mat, np.inf)
    max_edge_arr = (
        np.asarray(max_edge_matrix, dtype=np.float64)
        if max_edge_matrix is not None
        else None
    )
    d_eff = (
        np.where(d_mat <= max_edge_arr, d_mat, np.inf)
        if max_edge_arr is not None
        else d_mat
    )

    best_pair: dict[tuple[int, int], tuple[int, int]] | None = None
    if unit_list is None:
        n_nodes = n
        mst_weights = d_eff
        start_node = int(anchor_index) % n
    else:
        n_nodes = len(unit_list)
        mst_weights = np.full((n_nodes, n_nodes), np.inf, dtype=np.float64)
        best_pair = {}
        for u_idx, src in enumerate(unit_list):
            for v_idx in range(u_idx + 1, n_nodes):
                dst = unit_list[v_idx]
                sub = d_eff[np.ix_(src, dst)]
                flat_best = int(np.argmin(sub))
                si, di = divmod(flat_best, len(dst))
                mst_weights[u_idx, v_idx] = mst_weights[v_idx, u_idx] = float(
                    sub.reshape(-1)[flat_best]
                )
                best_pair[(u_idx, v_idx)] = (int(src[si]), int(dst[di]))
                best_pair[(v_idx, u_idx)] = (int(dst[di]), int(src[si]))
        anchor_atom = int(anchor_index) % n
        start_node = next(
            (k for k, grp in enumerate(unit_list) if anchor_atom in grp), 0
        )

    _bn, edges = dense_mst_from_weights(mst_weights, spanning_forest=True)
    if not edges:
        return pos.copy()

    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v, _w in edges:
        adj[u].append(v)
        adj[v].append(u)

    unwrapped = pos.copy()
    visited = np.zeros(n_nodes, dtype=bool)
    node_shifts = np.zeros((n_nodes, 3), dtype=np.float64)
    order = [start_node] + [i for i in range(n_nodes) if i != start_node]
    for root in order:
        if visited[root]:
            continue
        visited[root] = True
        stack = [root]
        while stack:
            u = stack.pop()
            nbrs = [v for v in adj[u] if not visited[v]]
            if not nbrs:
                continue
            if best_pair is None:
                raw_deltas = pos[nbrs] - pos[u]
            else:
                src_atoms = [best_pair[(u, v)][0] for v in nbrs]
                dst_atoms = [best_pair[(u, v)][1] for v in nbrs]
                raw_deltas = pos[dst_atoms] - pos[src_atoms]
            mic_vecs, _ = find_mic_fast(raw_deltas, cell_arr, pbc_arr)
            for idx_k, v in enumerate(nbrs):
                total_shift = node_shifts[u] + (mic_vecs[idx_k] - raw_deltas[idx_k])
                node_shifts[v] = total_shift
                if float(np.dot(total_shift, total_shift)) > _SHIFT_TOL_SQ:
                    if unit_list is None:
                        unwrapped[v] += total_shift
                    else:
                        unwrapped[unit_list[v]] += total_shift
                visited[v] = True
                stack.append(v)
    return unwrapped


def expand_periodic_images(
    positions: np.ndarray,
    cell: Any,
    pbc: Any,
    *,
    max_cutoff: float | None = None,
    max_images: int = 4,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, bool]:
    """Wrap *positions* and expand across the altitude-aware periodic stencil.

    Returns ``(expanded_positions, n_images, reduced_cell, eff_pbc, has_pbc)``.
    """
    pos_raw = np.asarray(positions, dtype=float)
    work_cell, eff_pbc, has_pbc = prepare_reduced_pbc_cell(cell, pbc)
    wrapped = wrap_periodic_positions(pos_raw, work_cell, eff_pbc, has_pbc)
    if not has_pbc or len(wrapped) == 0:
        return wrapped, 1, work_cell, eff_pbc, has_pbc
    ranges = pbc_neighbour_ranges(eff_pbc, work_cell, max_cutoff, max_images=max_images)
    shifts = np.array(list(itertools.product(*ranges)), dtype=float)
    displacements = shifts @ work_cell
    expanded = (wrapped[None, :, :] + displacements[:, None, :]).reshape(-1, 3)
    return expanded, int(len(shifts)), work_cell, eff_pbc, True


def _prim_mst_py_rows(
    rows: list[list[float]], n: int, *, spanning_forest: bool = False
) -> tuple[float, list[tuple[int, int, float]]]:
    """Pure-Python list-backed Prim's MST (4-6x faster than NumPy for n <= 40)."""
    inf = float("inf")
    has_nan = False
    clean_rows: list[list[float]] = rows
    for row in rows:
        if any(math.isnan(w) for w in row):
            has_nan = True
            break
    if has_nan:
        clean_rows = [[inf if math.isnan(w) else w for w in row] for row in rows]
    in_tree = [False] * n
    in_tree[0] = True
    min_w = list(clean_rows[0])
    min_w[0] = inf
    parent = [0] * n
    edges: list[tuple[int, int, float]] = []
    bottleneck = 0.0
    for _ in range(n - 1):
        best_w = inf
        nxt = -1
        for j in range(n):
            wj = min_w[j]
            if wj < best_w:
                best_w = wj
                nxt = j
        if nxt < 0 or not math.isfinite(best_w):
            if not spanning_forest:
                break
            nxt = next((j for j in range(n) if not in_tree[j]), -1)
            if nxt < 0:
                break
        else:
            if best_w > bottleneck:
                bottleneck = best_w
            edges.append((parent[nxt], nxt, best_w))
        in_tree[nxt] = True
        min_w[nxt] = inf
        row = clean_rows[nxt]
        for j in range(n):
            if not in_tree[j] and row[j] < min_w[j]:
                min_w[j] = row[j]
                parent[j] = nxt
    if len(edges) < n - 1:
        return (float("nan") if has_nan else inf), edges
    return bottleneck, edges


def dense_mst_from_weights(
    weight_matrix: np.ndarray,
    *,
    spanning_forest: bool = False,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Dense Prim's MST over a symmetric ``(n, n)`` weight matrix.

    Returns ``(bottleneck_weight, edges)`` where ``edges`` is a list of
    ``(u, v, weight)`` tuples. For ``n <= 1``, returns ``(0.0, [])``.
    Disconnected graphs return ``(inf, partial_edges)``; graphs with unreachable
    ``NaN`` weights return ``(nan, partial_edges)``. When ``spanning_forest=True``,
    every connected component is spanned instead of stopping after component 0.
    """
    n = int(weight_matrix.shape[0])
    if n <= 1:
        return 0.0, []
    if n <= _PRIM_PY_MAX_N:
        return _prim_mst_py_rows(
            weight_matrix.tolist(), n, spanning_forest=spanning_forest
        )
    w_mat = np.asarray(weight_matrix, dtype=float)
    has_nan = bool(np.isnan(w_mat).any())
    if has_nan:
        w_mat = np.where(np.isnan(w_mat), np.inf, w_mat)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    min_w = w_mat[0].copy()
    parent = np.zeros(n, dtype=int)
    min_w[0] = np.inf
    edges: list[tuple[int, int, float]] = []
    bottleneck = 0.0
    for _ in range(n - 1):
        nxt = int(min_w.argmin())
        w = float(min_w[nxt])
        if in_tree[nxt] or not math.isfinite(w):
            if not spanning_forest:
                break
            rem = np.flatnonzero(~in_tree)
            if rem.size == 0:
                break
            nxt = int(rem[0])
        else:
            if w > bottleneck:
                bottleneck = w
            edges.append((int(parent[nxt]), nxt, w))
        in_tree[nxt] = True
        min_w[nxt] = np.inf
        row = w_mat[nxt]
        better = (~in_tree) & (row < min_w)
        min_w[better] = row[better]
        parent[better] = nxt
    if len(edges) < n - 1:
        return (float("nan") if has_nan else float("inf")), edges
    return bottleneck, edges


def dense_mst_from_condensed(
    weights_1d: np.ndarray,
    n: int,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Prim's MST directly from condensed upper-triangle weights (no ``squareform``).

    Returns ``(bottleneck_weight, edges)`` where ``edges`` are ``(u, v, weight)``
    with ``0 <= u, v < n``.
    """
    n_int = int(n)
    if n_int <= 1:
        return 0.0, []
    if n_int <= _PRIM_PY_MAX_N:
        inf = float("inf")
        w_list = weights_1d.tolist()
        rows: list[list[float]] = [[inf] * n_int for _ in range(n_int)]
        pos = 0
        for i in range(n_int - 1):
            row_i = rows[i]
            for j in range(i + 1, n_int):
                val = w_list[pos]
                row_i[j] = val
                rows[j][i] = val
                pos += 1
        return _prim_mst_py_rows(rows, n_int)
    iu, ju = triu_indices_cached(n_int)
    mat = np.full((n_int, n_int), np.inf, dtype=np.float64)
    mat[iu, ju] = weights_1d
    mat[ju, iu] = weights_1d
    return dense_mst_from_weights(mat)


__all__ = [
    "DEGENERATE_AXIS",
    "ROTATION_AXIS_TOLERANCE",
    "WRAP_EPS",
    "ZERO_VECTOR_TOL",
    "append_unique_unit_vector",
    "atoms_has_periodic_cell",
    "dense_mst_from_condensed",
    "dense_mst_from_weights",
    "effective_mic_pbc",
    "effective_pbc_mask",
    "expand_periodic_images",
    "find_mic_fast",
    "gauss_reduce_2d_vectors",
    "get_reduced_2d_cell",
    "in_plane_mic_distance_sq",
    "in_plane_pbc_mask",
    "kabsch_proper_and_improper",
    "kabsch_rotation",
    "mic_displacement",
    "normalize_or",
    "pairwise_distances",
    "pbc_neighbour_ranges",
    "perpendicular_unit",
    "prepare_reduced_pbc_cell",
    "quadratic_pair_clash_roots",
    "random_rotation_matrix",
    "random_unit_vector",
    "rotate_positions_about_point",
    "rotation_matrix_a_to_b",
    "rotation_matrix_axis_angle",
    "triu_indices_cached",
    "unwrap_connected_pbc",
    "unwrap_fragment_positions",
    "wrap_fractional_coords",
    "wrap_periodic_positions",
]
