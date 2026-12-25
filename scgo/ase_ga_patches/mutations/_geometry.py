"""Geometry, tag-grouping, steric, and connectivity helpers for GA mutations."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from scgo.ase_ga_patches._slab_clash import SlabClashChecker, build_mobile_units
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    get_covalent_radius,
    get_covalent_radius_by_z,
)
from scgo.initialization.geometry_helpers import (
    find_connected_components,
    is_cluster_connected,
)
from scgo.initialization.initialization_config import (
    BOND_REPAIR_INSET,
    CONNECTIVITY_FACTOR,
)
from scgo.initialization.steric_scoring import (
    blmin_matrix,
    steric_deficit as _steric_deficit,
    steric_deficit_two_sets as _steric_deficit_two_sets,
)
from scgo.surface.layers import slab_exposed_top_layer_indices
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    bond_threshold_matrix,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
    mic_displacement,
    random_unit_vector as _random_unit_vector,
)

IDENTITY_ATOL = 1e-8
_NORM_EPS: float = 1e-12
_CLEARANCE_MARGIN_A: float = 1e-3
MAX_PROJECTABLE_BLMIN_COV_MULTIPLE: float = 1.5

_SLAB_CACHE_MAX = 32
_SLAB_CLASH_CHECKER_CACHE: BoundedLRUCache[tuple[Any, ...], SlabClashChecker] = (
    BoundedLRUCache(_SLAB_CACHE_MAX)
)


def bond_threshold_for_zs(
    numbers: Sequence[int] | np.ndarray,
    cf: ConnectivityFactorInput | NormalizedConnectivityFactor,
    *,
    other_radii: np.ndarray | None = None,
    other_symbols: Sequence[str] | None = None,
) -> np.ndarray:
    """Build covalent bond threshold matrix (self or cross) from atomic numbers."""
    spec = normalize_connectivity_factor(cf)
    z_list = [int(z) for z in numbers]
    radii = np.array([get_covalent_radius_by_z(z) for z in z_list], dtype=float)
    syms = [chemical_symbols[z] for z in z_list]
    if other_radii is not None and other_symbols is not None:
        return bond_threshold_cross_matrix(
            radii, syms, other_radii, other_symbols, spec
        )
    return bond_threshold_matrix(radii, syms, spec)


def moved_past_identity(
    parent_pos: np.ndarray,
    mutant_pos: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    atol: float = IDENTITY_ATOL,
) -> bool:
    """Return True iff *mutant_pos* is finite and differs from *parent_pos* past *atol* (MIC-aware)."""
    p = np.asarray(parent_pos, dtype=float)
    m = np.asarray(mutant_pos, dtype=float)
    if p.shape != m.shape:
        return bool(np.all(np.isfinite(m)))
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(m))):
        return False
    if p.size == 0:
        return False
    delta = m - p
    if cell is not None and pbc is not None and bool(np.any(pbc)):
        _, disp = find_mic_fast(delta, cell, pbc)
        return bool(disp.size > 0 and float(np.max(disp)) > atol)
    return bool(float(np.max(np.linalg.norm(delta, axis=1))) > atol)


def center_positions_in_cell(positions: np.ndarray, cell: Any) -> np.ndarray:
    """Shift ``positions`` so their bounding-box midpoint sits at the cell center."""
    if len(positions) == 0:
        return positions
    cell_arr = np.asarray(cell, dtype=float)
    p0 = positions.min(axis=0)
    p1 = positions.max(axis=0)
    return positions + 0.5 * (np.sum(cell_arr, axis=0) - p0 - p1)


def _expand_atomic_tag_zero(tags: np.ndarray) -> np.ndarray:
    """Expand ``tag == 0`` atoms into distinct negative group IDs while keeping ``tag != 0`` moieties grouped."""
    arr = np.asarray(tags, dtype=int)
    return np.where(arr == 0, -np.arange(1, len(arr) + 1, dtype=int), arr)


def _get_cached_slab_clash_checker(slab: Atoms, blmin: dict) -> SlabClashChecker:
    pos = np.ascontiguousarray(slab.get_positions(), dtype=np.float64)
    nums = np.ascontiguousarray(slab.get_atomic_numbers(), dtype=np.int32)
    cell = np.ascontiguousarray(slab.cell.array, dtype=np.float64)
    pbc = tuple(bool(x) for x in slab.get_pbc())
    blmin_sig = tuple(sorted((tuple(k), float(v)) for k, v in blmin.items()))
    key = (pos.shape, pos.tobytes(), nums.tobytes(), cell.tobytes(), pbc, blmin_sig)
    cached = _SLAB_CLASH_CHECKER_CACHE.get(key)
    if cached is not None:
        return cached
    checker = SlabClashChecker(
        slab.get_atomic_numbers(),
        slab.get_positions(),
        slab.get_cell(),
        slab.get_pbc(),
        blmin,
    )
    return _SLAB_CLASH_CHECKER_CACHE.put(key, checker)


def _get_slab_top_layer(
    slab: Atoms, axis: int
) -> tuple[np.ndarray, list[str], np.ndarray] | None:
    top_idx = slab_exposed_top_layer_indices(slab, axis)
    if not top_idx:
        return None
    pos = slab.get_positions()
    slab_syms = slab.get_chemical_symbols()
    top_pos = pos[top_idx]
    top_syms = [slab_syms[j] for j in top_idx]
    r_top = np.array([get_covalent_radius(s) for s in top_syms], dtype=float)
    return top_pos, top_syms, r_top


def is_blmin_projectable(
    numbers: Sequence[int] | np.ndarray,
    blmin: dict | None,
    *,
    slab_numbers: Sequence[int] | np.ndarray | None = None,
    check_connectivity: bool = False,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> bool:
    """Return True when ``blmin`` is physically projectable for the active species."""
    if not blmin:
        return False
    num_arr = np.asarray(numbers, dtype=int)
    if num_arr.size == 0:
        return False

    counts: dict[int, int] = {}
    for raw_z in num_arr:
        z_int = int(raw_z)
        counts[z_int] = counts.get(z_int, 0) + 1
    unique_mob = sorted(counts)

    for i, zi in enumerate(unique_mob):
        ri = get_covalent_radius_by_z(zi)
        for zj in unique_mob[i:]:
            cov_sum = ri + get_covalent_radius_by_z(zj)
            limit = MAX_PROJECTABLE_BLMIN_COV_MULTIPLE * cov_sum
            for key in ((zi, zj), (zj, zi)):
                if key in blmin and float(blmin[key]) > limit:
                    return False

    if slab_numbers is not None:
        unique_slab = sorted({int(z) for z in np.asarray(slab_numbers, dtype=int)})
        for zi in unique_mob:
            ri = get_covalent_radius_by_z(zi)
            for zj in unique_slab:
                cov_sum = ri + get_covalent_radius_by_z(zj)
                limit = MAX_PROJECTABLE_BLMIN_COV_MULTIPLE * cov_sum
                for key in ((zi, zj), (zj, zi)):
                    if key in blmin and float(blmin[key]) > limit:
                        return False

    if check_connectivity and num_arr.size >= 2:
        spec = normalize_connectivity_factor(connectivity_factor)
        has_feasible_bond = False
        for i, zi in enumerate(unique_mob):
            ri = get_covalent_radius_by_z(zi)
            sym_i = chemical_symbols[zi]
            for zj in unique_mob[i:]:
                if zi == zj and counts[zi] < 2:
                    continue
                rj = get_covalent_radius_by_z(zj)
                sym_j = chemical_symbols[zj]
                threshold = pair_bond_threshold(ri, rj, sym_i, sym_j, spec)
                if (zi, zj) in blmin:
                    req = float(blmin[(zi, zj)])
                elif (zj, zi) in blmin:
                    req = float(blmin[(zj, zi)])
                else:
                    req = 0.0
                if req <= threshold:
                    has_feasible_bond = True
                    break
            if has_feasible_bond:
                break
        if not has_feasible_bond:
            return False

    return True


def split_slab_and_mobile(
    atoms: Atoms,
    n_top: int | None,
) -> tuple[Atoms, Atoms, int]:
    """Split combined slab+mobile ``Atoms`` into fixed slab and mobile region."""
    n_mobile = len(atoms) if n_top is None else int(n_top)
    if n_mobile < 0 or n_mobile > len(atoms):
        raise SCGOValidationError(
            f"n_top={n_top} is out of bounds for atoms of length {len(atoms)}"
        )
    split = len(atoms) - n_mobile
    return atoms[:split], atoms[split:], n_mobile


def swap_tag_group_centroids(
    pos: np.ndarray,
    tags: np.ndarray,
    unique_tags: np.ndarray,
    i: int,
    j: int,
) -> tuple:
    """Exchange tag-group centroids in ``pos``.

    Returns ``(ind1, ind2, shift1, shift2)`` so callers can revert on clash.
    """
    ind1 = np.where(tags == unique_tags[i])
    ind2 = np.where(tags == unique_tags[j])
    cop1 = np.mean(pos[ind1], axis=0)
    cop2 = np.mean(pos[ind2], axis=0)
    shift1 = cop2 - cop1
    shift2 = cop1 - cop2
    pos[ind1] += shift1
    pos[ind2] += shift2
    return ind1, ind2, shift1, shift2


def _filter_unique_tags(
    unique_tags: np.ndarray,
    target_tags: Sequence[int] | set[int] | np.ndarray | None,
) -> np.ndarray | None:
    """Return tags to mutate, or ``None`` when none remain."""
    if target_tags is not None:
        target_tags_set = set(target_tags)
        unique_tags = np.array([t for t in unique_tags if t in target_tags_set])
    if len(unique_tags) == 0:
        return None
    return unique_tags


def _select_target_group_tags(
    orig_tags: np.ndarray,
    *,
    use_tags: bool,
    target_tags: Sequence[int] | set[int] | np.ndarray | None,
    split_core_tag: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(group_tags, unique_target_groups)`` keeping ``orig_tags`` intact."""
    n = len(orig_tags)
    if n == 0:
        return np.arange(0, dtype=int), None
    orig_arr = np.asarray(orig_tags, dtype=int)
    if use_tags:
        if split_core_tag:
            group_tags = _expand_atomic_tag_zero(orig_arr)
            if target_tags is None:
                eligible_mask = np.ones(n, dtype=bool)
            else:
                eligible_mask = np.isin(orig_arr, list(target_tags))
            if not bool(np.any(eligible_mask)):
                return group_tags, None
            return group_tags, np.unique(group_tags[eligible_mask])
        unique_groups = _filter_unique_tags(np.unique(orig_arr), target_tags)
        return orig_arr, unique_groups
    group_tags = np.arange(n, dtype=int)
    if target_tags is None:
        return group_tags, group_tags
    target_set = set(target_tags)
    selected = np.array(
        [idx for idx in range(n) if int(orig_arr[idx]) in target_set],
        dtype=int,
    )
    if len(selected) == 0:
        return group_tags, None
    return group_tags, selected


def _pca_sorted_eigenvectors(
    centered: np.ndarray, *, descending: bool = False
) -> list[np.ndarray]:
    """Return PCA eigenvectors of *centered* coords, sorted by eigenvalue."""
    dim = centered.shape[1] if centered.ndim == 2 else 3
    covariance = np.dot(centered.T, centered)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError:
        eye = np.eye(dim, dtype=float)
        return [eye[:, i] for i in range(dim)]
    order = np.argsort(eigenvalues)
    if descending:
        order = order[::-1]
    return [eigenvectors[:, index] for index in order]


def iter_budgeted_candidates[T](
    seed_candidates: Iterable[T],
    random_factory: Callable[[], T] | None,
    max_attempts: int,
) -> Iterator[T]:
    """Yield deterministic seed candidates first, then lazy random draws up to ``max_attempts``."""
    budget = max(1, int(max_attempts))
    emitted = 0
    for item in seed_candidates:
        if emitted >= budget:
            return
        emitted += 1
        yield item
    if random_factory is None:
        return
    while emitted < budget:
        emitted += 1
        yield random_factory()


def _geometry_candidate_directions(
    positions: np.ndarray,
    center_of_mass: np.ndarray,
    slab: Atoms,
    rng: Any,
    max_candidates: int,
    *,
    fill_random: bool = True,
) -> list[np.ndarray]:
    """Ranked unit directions from slab normal, PCA axes, and optional random fill."""
    centered = positions - center_of_mass
    candidates: list[np.ndarray] = []
    outward: np.ndarray | None = None

    if len(slab) > 0:
        outward = center_of_mass - np.mean(slab.get_positions(), axis=0)
        _append_unique_unit_vector(candidates, outward)

    if len(centered) > 1:
        axes = _pca_sorted_eigenvectors(centered)

        for axis in axes:
            oriented_axis = axis
            if outward is not None and np.dot(oriented_axis, outward) < 0.0:
                oriented_axis = -oriented_axis
            _append_unique_unit_vector(candidates, oriented_axis)

        if len(axes) >= 2:
            blends = [axes[0] + axes[-1]]
            if len(axes) >= 3:
                blends.append(axes[1] + axes[-1])
            else:
                blends.append(axes[0] + axes[1])
            for axis in blends:
                oriented_axis = axis
                if outward is not None and np.dot(oriented_axis, outward) < 0.0:
                    oriented_axis = -oriented_axis
                _append_unique_unit_vector(candidates, oriented_axis)

        radial_norms = np.linalg.norm(centered, axis=1)
        if len(radial_norms) > 0:
            radial_axis = centered[int(np.argmax(radial_norms))]
            if outward is not None and np.dot(radial_axis, outward) < 0.0:
                radial_axis = -radial_axis
            _append_unique_unit_vector(candidates, radial_axis)
    else:
        _append_unique_unit_vector(candidates, np.array([0.0, 0.0, 1.0]))

    if fill_random:
        attempts = 0
        max_random_draws = max(100, 4 * min(max_candidates, 64))
        while len(candidates) < max_candidates and attempts < max_random_draws:
            axis = _random_unit_vector(rng)
            if outward is not None and np.dot(axis, outward) < 0.0:
                axis = -axis
            _append_unique_unit_vector(candidates, axis)
            attempts += 1

    return candidates[:max_candidates]


def _closest_atom_pair_with_dist(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> tuple[int, int, float]:
    """Return ``(idx_a, idx_b, distance)`` of the closest atom pair between ``pos_a`` and ``pos_b``."""
    delta = pos_a[:, None, :] - pos_b[None, :, :]
    if use_mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        _, dist_flat = find_mic_fast(delta.reshape(-1, 3), cell, pbc)
        flat_idx = int(np.argmin(dist_flat))
        idx_a, idx_b = divmod(flat_idx, len(pos_b))
        return int(idx_a), int(idx_b), float(dist_flat[flat_idx])
    dist2 = np.einsum("ijk,ijk->ij", delta, delta)
    flat_idx = int(np.argmin(dist2))
    idx_a, idx_b = divmod(flat_idx, len(pos_b))
    return int(idx_a), int(idx_b), float(np.sqrt(dist2[idx_a, idx_b]))


def _closest_atom_pair(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> tuple[int, int]:
    """Return ``(idx_a, idx_b)`` of the closest atom pair between ``pos_a`` and ``pos_b``."""
    idx_a, idx_b, _dist = _closest_atom_pair_with_dist(
        pos_a, pos_b, cell=cell, pbc=pbc, use_mic=use_mic
    )
    return idx_a, idx_b


def _pin_subset_contact_atom(
    parent_positions: np.ndarray,
    new_positions: np.ndarray,
    subset_mask: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> np.ndarray:
    """Translate the mutated subset so its parent contact atom stays put."""
    subset_mask = np.asarray(subset_mask, dtype=bool)
    leftover_mask = ~subset_mask
    if not np.any(subset_mask) or not np.any(leftover_mask):
        return new_positions
    parent_positions = np.asarray(parent_positions, dtype=float)
    new_positions = np.asarray(new_positions, dtype=float).copy()
    parent_sub = parent_positions[subset_mask]
    leftover = parent_positions[leftover_mask]
    bind_local, _ = _closest_atom_pair(
        parent_sub, leftover, cell=cell, pbc=pbc, use_mic=use_mic
    )
    bind_idx = int(np.flatnonzero(subset_mask)[bind_local])
    new_positions[subset_mask] += parent_positions[bind_idx] - new_positions[bind_idx]
    return new_positions


def drag_attached_adsorbate_fragments(
    orig_positions: np.ndarray,
    new_positions: np.ndarray,
    tags: np.ndarray | None,
    core_mask: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
    fragment_mask: np.ndarray | None = None,
    require_all_positive: bool = False,
) -> np.ndarray:
    """Translate positive-tag adsorbate fragments alongside their nearest core anchor atom.

    Mutates ``new_positions`` in place and returns a boolean mask of dragged atoms.
    """
    dragged_mask = np.zeros(len(new_positions), dtype=bool)
    if tags is None:
        return dragged_mask
    tag_arr = np.asarray(tags, dtype=int)
    core_idx = np.flatnonzero(np.asarray(core_mask, dtype=bool))
    if core_idx.size == 0:
        return dragged_mask
    cand_mask = (
        ~np.asarray(core_mask, dtype=bool)
        if fragment_mask is None
        else np.asarray(fragment_mask, dtype=bool)
    )
    cand_tags = tag_arr[cand_mask]
    if cand_tags.size == 0:
        return dragged_mask
    if require_all_positive and not bool(np.all(cand_tags > 0)):
        return dragged_mask
    pos_tags = np.unique(cand_tags[cand_tags > 0])
    for frag_tag in pos_tags:
        frag_idx = np.flatnonzero(cand_mask & (tag_arr == int(frag_tag)))
        if frag_idx.size == 0:
            continue
        anchor_local, _ = _closest_atom_pair(
            orig_positions[core_idx],
            orig_positions[frag_idx],
            cell=cell,
            pbc=pbc,
            use_mic=use_mic,
        )
        anchor = int(core_idx[anchor_local])
        new_positions[frag_idx] += new_positions[anchor] - orig_positions[anchor]
        dragged_mask[frag_idx] = True
    return dragged_mask


def _reanchor_positions_to_slab(
    parent_positions: np.ndarray,
    candidate_positions: np.ndarray,
    slab: Atoms,
    surface_normal_axis: int,
    *,
    movable_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Snap ``candidate_positions`` back to the parent's height along the normal."""
    positions = np.array(candidate_positions, dtype=float, copy=True)
    if len(slab) == 0 or len(positions) == 0 or len(parent_positions) == 0:
        return positions

    axis = int(surface_normal_axis)
    if movable_mask is not None:
        mask = np.asarray(movable_mask, dtype=bool)
        if not np.any(mask):
            return positions
        if not np.all(mask):
            parent_low = float(np.min(parent_positions[mask, axis]))
            candidate_low = float(np.min(positions[mask, axis]))
            positions[mask, axis] += parent_low - candidate_low
            return positions
    parent_low = float(np.min(parent_positions[:, axis]))
    candidate_low = float(np.min(positions[:, axis]))
    positions[:, axis] += parent_low - candidate_low
    return positions


def _analytical_axis_clearance_shift(
    moving_pos: np.ndarray,
    moving_nums: np.ndarray,
    stationary_pos: np.ndarray,
    stationary_nums: np.ndarray,
    axis: np.ndarray,
    blmin: dict | None,
    *,
    margin: float = _CLEARANCE_MARGIN_A,
    req_matrix: np.ndarray | None = None,
    is_projectable: bool | None = None,
) -> float:
    """Minimum forward shift along unit ``axis`` so ``moving`` clears ``stationary``."""
    if (
        len(moving_pos) == 0
        or len(stationary_pos) == 0
        or (req_matrix is None and not blmin)
    ):
        return 0.0
    if is_projectable is None and req_matrix is None:
        is_projectable = is_blmin_projectable(
            moving_nums, blmin, slab_numbers=stationary_nums
        )
    if is_projectable is False:
        return 0.0
    req = (
        blmin_matrix(moving_nums, blmin or {}, stationary_nums)
        if req_matrix is None
        else req_matrix
    )
    diff = moving_pos[:, None, :] - stationary_pos[None, :, :]
    axial = np.einsum("ijk,k->ij", diff, axis)
    perp_vec = diff - axial[:, :, None] * axis[None, None, :]
    perp_sq = np.einsum("ijk,ijk->ij", perp_vec, perp_vec)
    if not np.any(perp_sq + axial * axial < req * req):
        return 0.0
    target = req + float(margin)
    target_sq = target * target
    overlap = perp_sq < target_sq
    if not np.any(overlap):
        return 0.0
    ax_ov = axial[overlap]
    h = np.sqrt(np.maximum(0.0, target_sq[overlap] - perp_sq[overlap]))
    hi = h - ax_ov
    pos_mask = hi > 0.0
    if not np.any(pos_mask):
        return 0.0
    lo = -ax_ov[pos_mask] - h[pos_mask]
    hi = hi[pos_mask]
    order = np.argsort(lo)
    t = 0.0
    for lo_val, hi_val in zip(lo[order], hi[order], strict=True):
        if float(lo_val) >= t:
            break
        if float(hi_val) > t:
            t = float(hi_val)
    return t


def _rigid_moiety_unit_groups(
    tags: np.ndarray,
    mask: np.ndarray,
    *,
    use_tags: bool,
    split_core_tag: bool,
) -> list[np.ndarray] | None:
    """Return rigid translation groups when ``use_tags=True`` protects ``tag != 0`` moieties."""
    if not use_tags:
        return None
    masked_idx = np.flatnonzero(mask)
    if masked_idx.size == 0:
        return []
    if not bool(np.any(tags[masked_idx] != 0)):
        return None
    groups = build_mobile_units(
        tags, masked_idx, use_tags=True, split_core_tag=split_core_tag
    )
    return groups if len(groups) >= 2 else []


def extract_rigid_moiety_targets(
    pos: np.ndarray,
    numbers: np.ndarray,
    tags: np.ndarray,
    mask: np.ndarray,
    *,
    use_tags: bool,
    split_core_tag: bool,
) -> tuple[list[np.ndarray] | None, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract target positions, atomic numbers, and CoM for free or rigid-moiety moves.

    Returns ``None`` when rigid-moiety mode has fewer than two movable units.
    """
    groups = _rigid_moiety_unit_groups(
        tags, mask, use_tags=use_tags, split_core_tag=split_core_tag
    )
    if groups is not None:
        if len(groups) < 2:
            return None
        target_pos = np.array([np.mean(pos[g], axis=0) for g in groups], dtype=float)
        target_num = np.array([int(numbers[g[0]]) for g in groups], dtype=int)
    else:
        target_pos = pos[mask]
        target_num = numbers[mask]
    return groups, target_pos, target_num, np.average(target_pos, axis=0)


def mobile_is_connected(
    mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> bool:
    """Return True when ``mobile`` is a single connected component (or has <2 atoms)."""
    if len(mobile) < 2:
        return True
    return bool(is_cluster_connected(mobile, connectivity_factor, use_mic=use_mic))


def preserves_mobile_connectivity(
    parent_mobile: Atoms,
    mutant_mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    parent_is_connected: bool | None = None,
) -> bool:
    """True when the mutant is connected, or the parent was already disconnected."""
    if mobile_is_connected(
        mutant_mobile, use_mic=use_mic, connectivity_factor=connectivity_factor
    ):
        return True
    if parent_is_connected is not None:
        return not parent_is_connected
    return not mobile_is_connected(
        parent_mobile, use_mic=use_mic, connectivity_factor=connectivity_factor
    )


def _component_groups(
    mobile: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
) -> list[np.ndarray]:
    components = find_connected_components(mobile, connectivity_factor, use_mic)
    return sorted(
        (np.asarray(idxs, dtype=int) for idxs in components.values() if idxs),
        key=len,
        reverse=True,
    )


def _closest_pair_gap(
    positions: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    atoms: Atoms,
    use_mic: bool,
) -> tuple[float, int, int]:
    """Shortest gap between two index groups, and the atom indices of that pair."""
    index_a, index_b, dist = _closest_atom_pair_with_dist(
        positions[group_a],
        positions[group_b],
        cell=atoms.cell,
        pbc=atoms.pbc,
        use_mic=bool(use_mic),
    )
    return dist, int(group_a[index_a]), int(group_b[index_b])


def _clamp_repair_step(atoms: Atoms, step: float, use_mic: bool) -> float:
    """Keep one repair step from crossing the periodic cell."""
    step = float(step)
    if step <= 0.0 or not use_mic or not np.any(atoms.pbc):
        return max(0.0, step)
    lengths = np.asarray(atoms.cell.lengths(), dtype=float)
    periodic = lengths[np.asarray(atoms.pbc, dtype=bool)]
    periodic = periodic[periodic > 1e-8]
    if len(periodic) == 0:
        return step
    return min(step, 0.45 * float(np.min(periodic)))


def _disconnection_gap(
    mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> float:
    """Shortest gap between the largest component and any other fragment."""
    if len(mobile) < 2:
        return 0.0
    groups = _component_groups(mobile, connectivity_factor, use_mic)
    if len(groups) <= 1:
        return 0.0
    positions = mobile.get_positions()
    largest = groups[0]
    gap = float("inf")
    for smaller in groups[1:]:
        pair_gap, _small, _large = _closest_pair_gap(
            positions, smaller, largest, mobile, use_mic
        )
        gap = min(gap, pair_gap)
    return gap


def _reconnect_mobile_components(
    mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    movable_mask: np.ndarray | None = None,
) -> Atoms:
    """Pull the nearest fragment onto the largest component in one step."""
    work = mobile.copy()
    work.set_constraint()
    groups = _component_groups(work, connectivity_factor, use_mic)
    if len(groups) < 2:
        return work
    positions = work.get_positions()
    symbols = work.get_chemical_symbols()
    spec = normalize_connectivity_factor(connectivity_factor)
    mask = None if movable_mask is None else np.asarray(movable_mask, dtype=bool)
    largest = groups[0]
    largest_movable = True if mask is None else bool(np.all(mask[largest]))
    best: tuple[float, int, int, np.ndarray, float] | None = None
    for smaller in groups[1:]:
        smaller_movable = True if mask is None else bool(np.all(mask[smaller]))
        if smaller_movable:
            moving = smaller
            sign = 1.0
        elif largest_movable:
            moving = largest
            sign = -1.0
        else:
            continue
        gap, small_idx, large_idx = _closest_pair_gap(
            positions, smaller, largest, work, use_mic
        )
        if best is None or gap < best[0]:
            best = (gap, small_idx, large_idx, moving, sign)
    if best is None:
        return work
    gap, small_idx, large_idx, moving, sign = best
    if gap <= 1e-8:
        return work
    threshold = pair_bond_threshold(
        get_covalent_radius(symbols[small_idx]),
        get_covalent_radius(symbols[large_idx]),
        symbols[small_idx],
        symbols[large_idx],
        spec,
    )
    needed = _clamp_repair_step(work, gap - BOND_REPAIR_INSET * threshold, use_mic)
    if needed <= 1e-8:
        return work
    direction = mic_displacement(
        positions[small_idx],
        positions[large_idx],
        work.cell,
        work.pbc,
        use_mic=bool(use_mic),
    )
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-8:
        return work
    updated = positions.copy()
    updated[moving] += sign * (needed / norm) * direction
    work.set_positions(updated, apply_constraint=False)
    return work


def _mutation_steric_score(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict,
    *,
    cell: Any = None,
    pbc: Any = None,
) -> float:
    """Self steric deficit plus optional slab-mobile deficit for ranking trials."""
    eff_cell = (
        cell if cell is not None else (slab.get_cell() if len(slab) > 0 else None)
    )
    eff_pbc = pbc if pbc is not None else (slab.get_pbc() if len(slab) > 0 else None)
    score = float(
        _steric_deficit(positions, numbers, blmin, cell=eff_cell, pbc=eff_pbc)
    )
    if len(slab) > 0:
        score += float(
            _steric_deficit_two_sets(
                positions,
                numbers,
                slab.get_positions(),
                slab.numbers,
                blmin,
                cell=slab.get_cell(),
                pbc=slab.get_pbc(),
            )[0]
        )
    return score


def _pair_separation_vectors(
    vectors: np.ndarray,
    cell: Any,
    pbc: Any,
    use_mic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise displacement vectors and distances (MIC when ``use_mic``)."""
    shape = vectors.shape
    flat = np.reshape(np.asarray(vectors, dtype=float), (-1, 3))
    if flat.size == 0:
        return flat.reshape(shape), np.zeros(shape[:-1], dtype=float)
    if use_mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        mic, distances = find_mic_fast(flat, cell, pbc)
        return mic.reshape(shape), distances.reshape(shape[:-1])
    return flat.reshape(shape), np.linalg.norm(flat, axis=1).reshape(shape[:-1])
