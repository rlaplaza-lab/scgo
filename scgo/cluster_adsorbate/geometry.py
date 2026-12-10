"""Geometry helpers for outward adsorbate placement on clusters."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator

from scgo.utils.geometry_math import (
    random_rotation_matrix,
    rotation_matrix_a_to_b,
    rotation_matrix_axis_angle,
)

__all__ = [
    "outermost_point_along_normal",
    "random_rotation_matrix",
    "random_spin_about_normal",
    "rotation_matrix_a_to_b",
]


def outermost_point_along_normal(
    pos: np.ndarray, relative_pos: np.ndarray, n: np.ndarray
) -> np.ndarray:
    """Return the core atom position with largest projection along ``n`` from center."""
    dots = relative_pos @ n
    i = int(np.argmax(dots))
    return pos[i].copy()


def random_spin_about_normal(rng: Generator, n: np.ndarray) -> np.ndarray:
    """Random rotation about unit vector ``n`` (surface normal)."""
    nn = np.linalg.norm(n)
    if nn < 1e-14:
        return np.eye(3)
    n = n / nn
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    return rotation_matrix_axis_angle(n, angle)
