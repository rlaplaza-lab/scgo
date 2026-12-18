"""Shared distance, rotation, and unit-vector helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase.geometry import find_mic, get_distances
from numpy.random import Generator
from scipy.spatial.distance import cdist

from scgo.exceptions import SCGOValidationError
from scgo.utils.validation import validate_surface_normal_axis

ROTATION_AXIS_TOLERANCE: float = 1e-10

DEGENERATE_AXIS: np.ndarray = np.array([0.0, 0.0, 1.0])


def normalize_or(
    v: np.ndarray,
    *,
    tol: float = 1e-12,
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
    if norm <= 1e-12:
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
    apply_mic = bool(use_mic) and cell is not None and pbc is not None
    if require_any_pbc:
        apply_mic = apply_mic and bool(np.any(pbc))
    if apply_mic:
        if right is None:
            _, dist = get_distances(left, cell=cell, pbc=pbc)
        else:
            _, dist = get_distances(left, right, cell=cell, pbc=pbc)
        return dist
    if right is None:
        return cdist(left, left)
    return cdist(left, right)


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


def kabsch_rotation(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Proper rotation ``R`` so ``moving @ R.T`` fits centered ``reference`` (no reflection)."""
    dim = int(reference.shape[1])
    left, _, right = np.linalg.svd(reference.T @ moving)
    signs = np.ones(dim, dtype=float)
    signs[-1] = float(np.sign(np.linalg.det(left @ right)) or 1.0)
    return left @ np.diag(signs) @ right


def kabsch_rotation_in_plane(
    reference: np.ndarray,
    moving: np.ndarray,
    surface_normal_axis: int = 2,
) -> np.ndarray:
    """3x3 rotation that aligns ``moving`` to ``reference`` in the surface plane."""
    validate_surface_normal_axis(surface_normal_axis)
    plane_axes = [i for i in range(3) if i != surface_normal_axis]
    planar = kabsch_rotation(reference[:, plane_axes], moving[:, plane_axes])
    rotation = np.eye(3)
    for row, row_axis in enumerate(plane_axes):
        for col, col_axis in enumerate(plane_axes):
            rotation[row_axis, col_axis] = planar[row, col]
    return rotation


def rotation_matrix_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return rotation ``R`` with ``R @ a_hat == b_hat`` (3x3, unit vectors)."""
    a = np.asarray(a, dtype=float).reshape(3)
    b = np.asarray(b, dtype=float).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-14 or nb < 1e-14:
        return np.eye(3)
    a = a / na
    b = b / nb
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < ROTATION_AXIS_TOLERANCE:
        if c > 0.0:
            return np.eye(3)
        # 180°: rotate around any axis perpendicular to a
        ortho = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(np.dot(ortho, a))) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=float)
        ortho = ortho - np.dot(ortho, a) * a
        ortho = ortho / np.linalg.norm(ortho)
        kx = np.array(
            [
                [0.0, -ortho[2], ortho[1]],
                [ortho[2], 0.0, -ortho[0]],
                [-ortho[1], ortho[0], 0.0],
            ]
        )
        return np.eye(3) + 2.0 * (kx @ kx)
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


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
    mic, _dist = find_mic(delta.reshape(1, 3), cell, pbc)
    return np.asarray(mic[0], dtype=float)


def unwrap_fragment_positions(
    positions: np.ndarray,
    cell: Any,
    pbc: Any,
    *,
    use_mic: bool = True,
) -> np.ndarray:
    """Unwrap ``positions`` around ``positions[0]`` via minimum-image displacements."""
    arr = np.asarray(positions, dtype=float)
    if len(arr) <= 1 or not use_mic or pbc is None or cell is None or not np.any(pbc):
        return arr.copy()
    unwrapped = arr.copy()
    origin = arr[0]
    mic_deltas, _ = find_mic(arr[1:] - origin, cell, pbc)
    unwrapped[1:] = origin + np.asarray(mic_deltas, dtype=float)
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
        if n0 <= 1e-24:
            break
        mu = int(np.round(float(np.dot(b[0], b[1])) / n0))
        if mu != 0:
            b[1] = b[1] - mu * b[0]
            u_mat[1] = u_mat[1] - mu * u_mat[0]
        if (
            float(np.dot(b[1], b[1])) >= n0 - 1e-12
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
        cell_arr = np.asarray(cell, dtype=float)
        pbc_arr = np.asarray(pbc, dtype=bool)
        cell_2d = (
            cell_arr[np.ix_(in_plane, in_plane)]
            if cell_arr.shape == (3, 3)
            else cell_arr
        )
        pbc_2d = pbc_arr[in_plane] if pbc_arr.size == 3 else pbc_arr
        if cell_2d.shape == (2, 2) and pbc_2d.size == 2:
            n_pbc = int(np.count_nonzero(pbc_2d))
            if n_pbc == 1:
                k_ax = 0 if bool(pbc_2d[0]) else 1
                v = cell_2d[k_ax]
                l_sq = float(np.dot(v, v))
                if l_sq > 1e-16:
                    raw = a_2d[:, None, :] - b_2d[None, :, :]
                    n_shift = np.round((raw @ v) / l_sq)
                    diff = raw - n_shift[..., None] * v
                    return np.sum(diff * diff, axis=2)
            elif n_pbc == 2 and abs(float(np.linalg.det(cell_2d))) > 1e-8:
                cell_red, _ = gauss_reduce_2d_vectors(cell_2d)
                inv_red = np.linalg.inv(cell_red)
                df_red = (a_2d @ inv_red)[:, None, :] - (b_2d @ inv_red)[None, :, :]
                df_red -= np.round(df_red)
                base_cart = df_red @ cell_red
                best_sq = np.sum(base_cart * base_cart, axis=2)
                if abs(float(np.dot(cell_red[0], cell_red[1]))) <= 1e-8:
                    return best_sq
                for s0 in (-1, 0, 1):
                    for s1 in (-1, 0, 1):
                        if s0 == 0 and s1 == 0:
                            continue
                        shift_cart = s0 * cell_red[0] + s1 * cell_red[1]
                        cand = base_cart + shift_cart
                        best_sq = np.minimum(best_sq, np.sum(cand * cand, axis=2))
                return best_sq

    diff_xy = a_2d[:, None, :] - b_2d[None, :, :]
    return np.sum(diff_xy * diff_xy, axis=2)


__all__ = [
    "DEGENERATE_AXIS",
    "ROTATION_AXIS_TOLERANCE",
    "append_unique_unit_vector",
    "gauss_reduce_2d_vectors",
    "in_plane_mic_distance_sq",
    "kabsch_rotation",
    "kabsch_rotation_in_plane",
    "mic_displacement",
    "normalize_or",
    "pairwise_distances",
    "random_rotation_matrix",
    "random_unit_vector",
    "rotate_positions_about_point",
    "rotation_matrix_a_to_b",
    "rotation_matrix_axis_angle",
    "unwrap_fragment_positions",
]
