"""Shared distance, rotation, and unit-vector helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase.geometry import find_mic, get_distances
from numpy.random import Generator
from scipy.spatial.distance import cdist

from scgo.utils.validation import validate_surface_normal_axis

ROTATION_AXIS_TOLERANCE: float = 1e-10

DEGENERATE_AXIS: np.ndarray = np.array([0.0, 0.0, 1.0])


def normalize_or(v: np.ndarray, *, tol: float = 1e-12) -> np.ndarray:
    """Return ``v / ||v||``, or ``[0, 0, 1]`` when ``||v|| < tol``."""
    arr = np.asarray(v, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < tol:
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


__all__ = [
    "DEGENERATE_AXIS",
    "ROTATION_AXIS_TOLERANCE",
    "append_unique_unit_vector",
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
