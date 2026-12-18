"""Steric deficit scoring and blmin distance lookups for placement and GA."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist

from scgo.utils.geometry_math import pairwise_distances

_STERIC_BLMIN_CACHE_MAX = 64
_STERIC_BLMIN_LOCK = threading.Lock()
_STERIC_BLMIN_CACHE: OrderedDict[
    tuple[tuple[int, int, float], ...],
    tuple[dict[int, int], dict[int, int], np.ndarray],
] = OrderedDict()


def clear_steric_blmin_cache() -> None:
    """Drop cached dense blmin tables used by steric deficit scoring."""
    with _STERIC_BLMIN_LOCK:
        _STERIC_BLMIN_CACHE.clear()


def get_blmin_distance(
    blmin: Mapping[tuple[int, int], float], atomic_number_a: int, atomic_number_b: int
) -> float:
    """Minimum allowed distance for an element pair from an ASE-style blmin table."""
    key = (int(atomic_number_a), int(atomic_number_b))
    if key in blmin:
        return float(blmin[key])
    return float(blmin[(int(atomic_number_b), int(atomic_number_a))])


def _blmin_lookup(
    unique_a: tuple[int, ...],
    unique_b: tuple[int, ...],
    blmin: Mapping[tuple[int, int], float],
    *,
    symmetric: bool,
) -> tuple[dict[int, int], dict[int, int], np.ndarray]:
    """Return ``(row_map, col_map, dense_table)`` cached by immutable pair thresholds."""
    n_a = len(unique_a)
    n_b = len(unique_b)
    if symmetric:
        cache_key = tuple(
            (
                unique_a[i],
                unique_a[j],
                get_blmin_distance(blmin, unique_a[i], unique_a[j]),
            )
            for i in range(n_a)
            for j in range(i, n_a)
        )
    else:
        cache_key = tuple(
            (zi, zj, get_blmin_distance(blmin, zi, zj))
            for zi in unique_a
            for zj in unique_b
        )

    with _STERIC_BLMIN_LOCK:
        cached = _STERIC_BLMIN_CACHE.get(cache_key)
        if cached is not None:
            _STERIC_BLMIN_CACHE.move_to_end(cache_key)
            return cached

    row_map = {z: i for i, z in enumerate(unique_a)}
    if symmetric:
        col_map = row_map
        table = np.empty((n_a, n_a), dtype=float)
        pos = 0
        for i in range(n_a):
            for j in range(i, n_a):
                dist = cache_key[pos][2]
                table[i, j] = dist
                table[j, i] = dist
                pos += 1
    else:
        col_map = {z: j for j, z in enumerate(unique_b)}
        table = np.empty((n_a, n_b), dtype=float)
        pos = 0
        for i in range(n_a):
            for j in range(n_b):
                table[i, j] = cache_key[pos][2]
                pos += 1

    entry = (row_map, col_map, table)
    with _STERIC_BLMIN_LOCK:
        _STERIC_BLMIN_CACHE[cache_key] = entry
        _STERIC_BLMIN_CACHE.move_to_end(cache_key)
        if len(_STERIC_BLMIN_CACHE) > _STERIC_BLMIN_CACHE_MAX:
            _STERIC_BLMIN_CACHE.popitem(last=False)
    return entry


def _blmin_matrix(
    atomic_numbers: Any,
    blmin: Mapping[tuple[int, int], float],
    other: Any = None,
) -> np.ndarray:
    """Dense ``(n_a × n_b)`` blmin threshold matrix for element-number arrays.

    ``atomic_numbers`` gives the row elements; ``other`` (defaults to the same
    array) gives the column elements. Each entry is the minimum allowed distance
    between that element pair from ``blmin``. The matrix is symmetric when
    ``other`` is ``None``.
    """
    a = np.asarray(atomic_numbers, dtype=int)
    b = a if other is None else np.asarray(other, dtype=int)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.size, b.size), dtype=float)

    unique_a = tuple(sorted({int(z) for z in a}))
    if other is None:
        row_map, _, table = _blmin_lookup(unique_a, unique_a, blmin, symmetric=True)
        row_index = np.fromiter((row_map[int(z)] for z in a), dtype=int, count=a.size)
        return table[row_index[:, None], row_index[None, :]]

    unique_b = tuple(sorted({int(z) for z in b}))
    row_map, col_map, table = _blmin_lookup(unique_a, unique_b, blmin, symmetric=False)
    row_index = np.fromiter((row_map[int(z)] for z in a), dtype=int, count=a.size)
    col_index = np.fromiter((col_map[int(z)] for z in b), dtype=int, count=b.size)
    return table[row_index[:, None], col_index[None, :]]


def steric_deficit(
    positions: Any,
    atomic_numbers: Any,
    blmin: Mapping[tuple[int, int], float],
    *,
    cell: Any = None,
    pbc: Any = None,
) -> float:
    """Sum of blmin violations within a single structure (lower is better)."""
    n_atoms = len(positions)
    if n_atoms <= 1:
        return 0.0

    if cell is not None and pbc is not None and bool(np.any(pbc)):
        d_mat = pairwise_distances(
            np.asarray(positions, dtype=float),
            cell=cell,
            pbc=pbc,
            use_mic=True,
            require_any_pbc=True,
        )
        distances = d_mat[np.triu_indices(n_atoms, k=1)]
    else:
        distances = pdist(positions)
    numbers = np.asarray(atomic_numbers, dtype=int)
    unique = tuple(sorted({int(z) for z in numbers}))
    z_to_i, _, table = _blmin_lookup(unique, unique, blmin, symmetric=True)
    if len(unique) == 1:
        required_u: float | np.ndarray = float(table[0, 0])
    else:
        idx = np.fromiter((z_to_i[int(z)] for z in numbers), dtype=int, count=n_atoms)
        iu, ju = np.triu_indices(n_atoms, k=1)
        required_u = table[idx[iu], idx[ju]]
    return float(np.maximum(required_u - distances, 0.0).sum())


def steric_deficit_two_sets(
    left_positions: Any,
    left_numbers: Any,
    right_positions: Any,
    right_numbers: Any,
    blmin: Mapping[tuple[int, int], float],
    *,
    cell: Any = None,
    pbc: Any = None,
) -> tuple[float, bool]:
    """Return ``(deficit, hard_clash)`` between two disjoint atom sets.

    Distances use the minimum-image convention when any ``pbc`` flag is set.
    """
    if len(left_positions) == 0 or len(right_positions) == 0:
        return 0.0, False

    left = np.asarray(left_positions, dtype=float)
    right = np.asarray(right_positions, dtype=float)
    distances = pairwise_distances(
        left,
        right,
        cell=cell,
        pbc=pbc,
        use_mic=True,
        require_any_pbc=True,
    )
    required = _blmin_matrix(left_numbers, blmin, right_numbers)
    deficit = float(np.maximum(required - distances, 0.0).sum())
    is_hard_clash = bool(np.any(distances < required))
    return deficit, is_hard_clash
