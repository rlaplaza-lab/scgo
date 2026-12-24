"""Fast geometric clash prefilter used before expensive local relaxations."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.initialization.atomic_radii import (
    covalent_radii_array,
    get_covalent_radius_by_z,
)
from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
from scgo.utils.geometry_math import (
    BoundedLRUCache,
    atoms_has_periodic_cell,
    pairwise_distances,
)

# Severe-clash screen: ``(r_i + r_j) * CLASH_HARD_CAP_FACTOR``, independent of
# the 0.7 blmin table the operators enforce afterward.

# Value-based bounded cache keyed by (unique Z, sorted present Z-pairs in blmin) so
# mutated or garbage-collected blmin dicts can never return stale thresholds.
_BLMIN_THRESH_CACHE: BoundedLRUCache[
    tuple[tuple[int, ...], tuple[tuple[int, int], ...]],
    tuple[np.ndarray, np.ndarray],
] = BoundedLRUCache(maxsize=128)

# Bounded cache of upper-triangle index pairs for the mobile–mobile clash prefilter,
# avoiding a fresh O(n²) boolean mask allocation on every offspring.
_TRIU_CACHE: BoundedLRUCache[int, tuple[np.ndarray, np.ndarray]] = BoundedLRUCache(
    maxsize=128
)


def _triu_cache(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _TRIU_CACHE.get(n)
    if cached is None:
        cached = _TRIU_CACHE.put(n, np.triu_indices(n, k=1))
    return cached


def _blmin_threshold_matrix(
    atomic_numbers: np.ndarray, blmin: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Map atomic numbers to a dense Z-pair clash-threshold matrix and sorted Z array."""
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
        unique_z_arr = np.asarray(unique_z, dtype=int)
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
        _BLMIN_THRESH_CACHE.put(cache_key, (thresh, unique_z_arr))
    else:
        thresh, unique_z_arr = cached
    return thresh, unique_z_arr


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
    if not np.all(np.isfinite(positions)):
        return True
    thresh, unique_z_arr = _blmin_threshold_matrix(numbers, blmin)
    z_index = np.searchsorted(unique_z_arr, numbers)
    mobile_pos = positions[n_slab_i:]
    mobile_idx = z_index[n_slab_i:]
    cell = atoms.cell.array if use_mic else None
    pbc = atoms.pbc if use_mic else None

    # Mobile–mobile pairs (upper triangle, direct index pass without full N×N thresh copy).
    if n_mobile >= 2:
        mm = pairwise_distances(
            mobile_pos, cell=cell, pbc=pbc, use_mic=use_mic, require_any_pbc=True
        )
        iu, ju = _triu_cache(n_mobile)
        mm_u = mm[iu, ju]
        pt_u = thresh[mobile_idx[iu], mobile_idx[ju]]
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


def min_close_contact_distance(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    max_warning_dist: float,
    radius_scale: float = 0.5,
) -> float | None:
    """Return shortest pair distance below ``min(max_warning_dist, radius_scale * (r_i + r_j))``.

    Checks mobile–mobile and mobile–slab pairs when ``0 < n_slab < len(atoms)``
    (skipping slab–slab pairs), or all pairs otherwise. Returns ``None`` if no
    pair falls below threshold.
    """
    positions = atoms.get_positions()
    n_atoms = len(positions)
    if n_atoms < 2 or not np.all(np.isfinite(positions)):
        return None
    use_mic = atoms_has_periodic_cell(atoms)
    cell = atoms.get_cell() if use_mic else None
    pbc = atoms.get_pbc() if use_mic else None
    radii = covalent_radii_array(atoms.get_chemical_symbols())
    n_slab_chk = max(0, int(n_slab))
    if n_slab_chk >= n_atoms:
        n_slab_chk = 0
    mob_pos = positions[n_slab_chk:]
    mob_r = radii[n_slab_chk:]
    min_bad: float | None = None

    if len(mob_pos) >= 2:
        mm_d = pairwise_distances(mob_pos, cell=cell, pbc=pbc, use_mic=use_mic)
        iu, ju = _triu_cache(len(mob_pos))
        mm_vals = mm_d[iu, ju]
        mm_thresh = np.minimum(max_warning_dist, radius_scale * (mob_r[iu] + mob_r[ju]))
        bad_mm = mm_vals < mm_thresh
        if bool(np.any(bad_mm)):
            min_bad = float(np.min(mm_vals[bad_mm]))
    if n_slab_chk > 0:
        ms_d = pairwise_distances(
            mob_pos, positions[:n_slab_chk], cell=cell, pbc=pbc, use_mic=use_mic
        )
        ms_thresh = np.minimum(
            max_warning_dist,
            radius_scale * (mob_r[:, None] + radii[:n_slab_chk][None, :]),
        )
        bad_ms = ms_d < ms_thresh
        if bool(np.any(bad_ms)):
            ms_min = float(np.min(ms_d[bad_ms]))
            min_bad = ms_min if min_bad is None else min(min_bad, ms_min)
    return min_bad
