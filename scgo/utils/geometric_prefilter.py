"""Fast geometric clash prefilter used before expensive local relaxations."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
from scgo.initialization.steric_scoring import clear_steric_blmin_cache
from scgo.utils.geometry_math import pairwise_distances

# Severe-clash screen: ``(r_i + r_j) * CLASH_HARD_CAP_FACTOR``, independent of
# the 0.7 blmin table the operators enforce afterward.

# Value-based cache keyed by (unique Z, sorted present Z-pairs in blmin) so
# mutated or garbage-collected blmin dicts can never return stale thresholds.
_BLMIN_THRESH_CACHE: dict[
    tuple[tuple[int, ...], tuple[tuple[int, int], ...]],
    tuple[np.ndarray, dict[int, int]],
] = {}

# Cache of upper-triangle index pairs for the mobile–mobile clash prefilter,
# avoiding a fresh O(n²) boolean mask allocation on every offspring.
_TRIU_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def clear_blmin_threshold_cache() -> None:
    """Drop cached Z-pair threshold tables (call once per GA generation)."""
    _BLMIN_THRESH_CACHE.clear()
    clear_steric_blmin_cache()


def _triu_cache(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _TRIU_CACHE.get(n)
    if cached is None:
        cached = np.triu_indices(n, k=1)
        _TRIU_CACHE[n] = cached
    return cached


def _blmin_threshold_matrix(
    atomic_numbers: np.ndarray, blmin: dict
) -> tuple[np.ndarray, dict[int, int]]:
    """Map atomic numbers to a dense Z-pair clash-threshold matrix and Z→index."""
    unique_z = tuple(sorted(int(z) for z in np.unique(atomic_numbers)))
    present_pairs = tuple(
        (zi, zj)
        for i, zi in enumerate(unique_z)
        for zj in unique_z[i:]
        if (zi, zj) in blmin or (zj, zi) in blmin
    )
    cache_key = (unique_z, present_pairs)
    cached = _BLMIN_THRESH_CACHE.get(cache_key)
    if cached is None:
        z_to_i = {z: i for i, z in enumerate(unique_z)}
        n_u = len(unique_z)
        radii = {z: get_covalent_radius_by_z(z) for z in unique_z}
        thresh = np.zeros((n_u, n_u), dtype=float)
        for zi, zj in present_pairs:
            i = z_to_i[zi]
            j = z_to_i[zj]
            val = (radii[zi] + radii[zj]) * CLASH_HARD_CAP_FACTOR
            thresh[i, j] = val
            thresh[j, i] = val
        _BLMIN_THRESH_CACHE[cache_key] = (thresh, z_to_i)
    else:
        thresh, z_to_i = cached
    return thresh, z_to_i


def fails_fast_geometric_prefilter(
    atoms: Atoms,
    blmin: dict,
    *,
    n_slab: int = 0,
    use_mic: bool = False,
) -> bool:
    """Return True when a severe clash is detected quickly.

    Only mobile atoms (indices ``n_slab:``) participate: mobile–mobile and
    mobile–slab pairs are checked; slab–slab pairs are skipped. Thresholds are
    ``(r_i + r_j) * CLASH_HARD_CAP_FACTOR`` for pairs present in ``blmin``.
    When ``use_mic`` is True and the structure has any periodic flag, distances
    use the minimum-image convention.
    """
    n_atoms = len(atoms)
    if n_atoms < 2:
        return False
    n_slab_i = max(0, min(int(n_slab), n_atoms))
    n_mobile = n_atoms - n_slab_i
    if n_mobile < 1:
        return False
    if not blmin:
        return False

    numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions()
    thresh, z_to_i = _blmin_threshold_matrix(numbers, blmin)
    z_index = np.array([z_to_i[int(z)] for z in numbers], dtype=int)
    mobile_pos = positions[n_slab_i:]
    mobile_idx = z_index[n_slab_i:]
    cell = atoms.cell.array if use_mic else None
    pbc = atoms.pbc if use_mic else None

    # Mobile–mobile pairs (upper triangle, cached index pass).
    if n_mobile >= 2:
        mm = pairwise_distances(
            mobile_pos, cell=cell, pbc=pbc, use_mic=use_mic, require_any_pbc=True
        )
        pair_thresh = thresh[np.ix_(mobile_idx, mobile_idx)]
        iu, ju = _triu_cache(n_mobile)
        mm_u = mm[iu, ju]
        pt_u = pair_thresh[iu, ju]
        if np.any((pt_u > 0.0) & (mm_u < pt_u)):
            return True

    # Mobile–slab pairs.
    if n_slab_i > 0:
        slab_pos = positions[:n_slab_i]
        slab_idx = z_index[:n_slab_i]
        ms = pairwise_distances(
            mobile_pos,
            slab_pos,
            cell=cell,
            pbc=pbc,
            use_mic=use_mic,
            require_any_pbc=True,
        )
        pair_thresh = thresh[np.ix_(mobile_idx, slab_idx)]
        if np.any((pair_thresh > 0.0) & (ms < pair_thresh)):
            return True

    return False
