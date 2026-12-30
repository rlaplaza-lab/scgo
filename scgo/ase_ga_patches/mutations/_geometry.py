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
    blmin_matrix,
    covalent_radii_array,
    get_covalent_radius_by_z,
)
from scgo.initialization.initialization_config import (
    BOND_REPAIR_INSET,
    CONNECTIVITY_FACTOR,
)
from scgo.surface.layers import slab_exposed_top_layer_indices
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    bond_threshold_matrix,
    normalize_connectivity_factor,
)
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
    mic_displacement,
    pairwise_distances as _geom_pairwise_distances,
    random_unit_vector as _random_unit_vector,
    triu_indices_cached,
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
    r_top = covalent_radii_array(top_syms)
    return top_pos, top_syms, r_top


def _connected_components_dense(adj: np.ndarray) -> tuple[int, np.ndarray]:
    """Fast BFS connected components on a dense boolean adjacency matrix."""
    n = adj.shape[0]
    if n <= 1:
        return n, np.zeros(n, dtype=int)
    labels = np.full(n, -1, dtype=int)
    comp = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        labels[start] = comp
        queue = [start]
        for cur in queue:
            for nb in np.flatnonzero(adj[cur] & (labels < 0)):
                nb_i = int(nb)
                labels[nb_i] = comp
                queue.append(nb_i)
        comp += 1
    return comp, labels


def _is_connected_dense(adj: np.ndarray) -> bool:
    """Fast single-component BFS check on a dense boolean adjacency matrix."""
    n = adj.shape[0]
    if n < 2:
        return True
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    queue = [0]
    for cur in queue:
        for nb in np.flatnonzero(adj[cur] & ~visited):
            visited[int(nb)] = True
            queue.append(int(nb))
    return len(queue) == n


def _first_clear_shift_from_intervals(lo: np.ndarray, hi: np.ndarray) -> float:
    """Smallest non-negative shift outside all forbidden ``(lo_k, hi_k)`` intervals."""
    keep = hi > 0.0
    if not bool(np.any(keep)):
        return 0.0
    lo_k, hi_k = lo[keep], hi[keep]
    order = np.argsort(lo_k)
    t = 0.0
    for a, b in zip(lo_k[order], hi_k[order], strict=True):
        if float(a) > t:
            break
        if float(b) > t:
            t = float(b)
    return t


def _max_clash_free_ray_scale(
    pos_ref: np.ndarray,
    delta: np.ndarray,
    req_matrix: np.ndarray,
    *,
    skip_mask: np.ndarray | None = None,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
    min_scale: float = 0.15,
) -> float | None:
    """Largest ``t in [min_scale, 1)`` keeping ``pos_ref + t * delta`` self-clash-free."""
    n = len(pos_ref)
    if n < 2:
        return None
    iu, ju = triu_indices_cached(n)
    if skip_mask is not None:
        keep = ~skip_mask[iu, ju]
        iu, ju = iu[keep], ju[keep]
    if iu.size == 0:
        return None
    dx, _ = _pair_separation_vectors(pos_ref[ju] - pos_ref[iu], cell, pbc, use_mic)
    req = req_matrix[iu, ju]
    dv = delta[ju] - delta[iu]
    from scgo.utils.geometry_math import quadratic_pair_clash_roots

    a, b, c, disc = quadratic_pair_clash_roots(dx, dv, req * req)
    if bool(np.any(c < -1e-12)):
        return None
    if bool(np.any(c < 0.0)):
        disc = np.where(c < 0.0, b * b, disc)
    entering = (a > 1e-14) & (b < 0.0) & (disc > 0.0)
    if not bool(np.any(entering)):
        return None
    r1 = (-b[entering] - np.sqrt(disc[entering])) / a[entering]
    t_first = float(np.min(r1))
    if t_first >= 1.0 - 1e-6:
        return None
    t_safe = 0.98 * t_first
    return t_safe if t_safe >= float(min_scale) else None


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

    unique_mob, counts_arr = np.unique(num_arr, return_counts=True)
    r_mob = np.array([get_covalent_radius_by_z(int(z)) for z in unique_mob])
    req_mob = blmin_matrix(unique_mob, blmin)
    if bool(
        np.any(
            req_mob
            > MAX_PROJECTABLE_BLMIN_COV_MULTIPLE * (r_mob[:, None] + r_mob[None, :])
        )
    ):
        return False

    if slab_numbers is not None:
        unique_slab = np.unique(np.asarray(slab_numbers, dtype=int))
        if unique_slab.size > 0:
            r_slab = np.array([get_covalent_radius_by_z(int(z)) for z in unique_slab])
            req_slab = blmin_matrix(unique_mob, blmin, unique_slab)
            if bool(
                np.any(
                    req_slab
                    > MAX_PROJECTABLE_BLMIN_COV_MULTIPLE
                    * (r_mob[:, None] + r_slab[None, :])
                )
            ):
                return False

    if check_connectivity and num_arr.size >= 2:
        spec = normalize_connectivity_factor(connectivity_factor)
        syms_mob = [chemical_symbols[int(z)] for z in unique_mob]
        thresh = bond_threshold_cross_matrix(r_mob, syms_mob, r_mob, syms_mob, spec)
        feasible = req_mob <= thresh
        np.fill_diagonal(feasible, feasible.diagonal() & (counts_arr >= 2))
        return bool(np.any(feasible))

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
    idx_i: np.ndarray,
    idx_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exchange centroids of precomputed index groups ``idx_i`` and ``idx_j`` in ``pos``.

    Returns ``(shift1, shift2)`` applied to ``idx_i`` and ``idx_j`` respectively.
    """
    cop1 = np.mean(pos[idx_i], axis=0)
    cop2 = np.mean(pos[idx_j], axis=0)
    shift1 = cop2 - cop1
    shift2 = cop1 - cop2
    pos[idx_i] += shift1
    pos[idx_j] += shift2
    return shift1, shift2


def _filter_unique_tags(
    unique_tags: np.ndarray,
    target_tags: Sequence[int] | set[int] | np.ndarray | None,
) -> np.ndarray | None:
    """Return tags to mutate, or ``None`` when none remain."""
    if target_tags is not None:
        unique_tags = unique_tags[np.isin(unique_tags, list(target_tags))]
    return unique_tags if len(unique_tags) else None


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
    if not use_tags:
        group_tags = np.arange(n, dtype=int)
        if target_tags is None:
            return group_tags, group_tags
        selected = np.flatnonzero(np.isin(orig_arr, list(target_tags)))
        return group_tags, (selected if len(selected) else None)
    if not split_core_tag:
        return orig_arr, _filter_unique_tags(np.unique(orig_arr), target_tags)
    group_tags = _expand_atomic_tag_zero(orig_arr)
    mask = (
        np.ones(n, dtype=bool)
        if target_tags is None
        else np.isin(orig_arr, list(target_tags))
    )
    return group_tags, (np.unique(group_tags[mask]) if bool(np.any(mask)) else None)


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
    outward: np.ndarray | None = (
        center_of_mass - np.mean(slab.get_positions(), axis=0)
        if len(slab) > 0
        else None
    )

    def _add(vec: np.ndarray) -> None:
        v = -vec if (outward is not None and float(np.dot(vec, outward)) < 0.0) else vec
        _append_unique_unit_vector(candidates, v)

    if outward is not None:
        _append_unique_unit_vector(candidates, outward)

    if len(centered) > 1:
        axes = _pca_sorted_eigenvectors(centered)
        for axis in axes:
            _add(axis)
        if len(axes) >= 2:
            _add(axes[0] + axes[-1])
            _add(axes[1] + axes[-1] if len(axes) >= 3 else axes[0] + axes[1])
        radial_norms = np.linalg.norm(centered, axis=1)
        if len(radial_norms) > 0:
            _add(centered[int(np.argmax(radial_norms))])
    else:
        _append_unique_unit_vector(candidates, np.array([0.0, 0.0, 1.0]))

    if fill_random:
        for _ in range(max(100, 4 * min(max_candidates, 64))):
            if len(candidates) >= max_candidates:
                break
            _add(_random_unit_vector(rng))

    return candidates[:max_candidates]


def _closest_atom_pair(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> tuple[int, int]:
    """Return ``(idx_a, idx_b)`` of the closest atom pair between ``pos_a`` and ``pos_b``."""
    delta = pos_a[:, None, :] - pos_b[None, :, :]
    if use_mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        _, dist_flat = find_mic_fast(delta.reshape(-1, 3), cell, pbc)
        flat_idx = int(np.argmin(dist_flat))
    else:
        flat_idx = int(np.argmin(np.einsum("ijk,ijk->ij", delta, delta)))
    idx_a, idx_b = divmod(flat_idx, len(pos_b))
    return int(idx_a), int(idx_b)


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
    """Snap ``candidate_positions`` back to the parent's height along the normal.

    When ``movable_mask`` is a proper subset (e.g. adsorbate moieties on a
    stationary core), avoid pinning the subset's own minimum to its parent
    height — only prevent it from dropping below the parent's overall mobile
    floor.
    """
    positions = np.array(candidate_positions, dtype=float, copy=True)
    if len(slab) == 0 or len(positions) == 0 or len(parent_positions) == 0:
        return positions

    axis = int(surface_normal_axis)
    parent_low = float(np.min(parent_positions[:, axis]))
    if movable_mask is not None:
        mask = np.asarray(movable_mask, dtype=bool)
        if not np.any(mask):
            return positions
        if not np.all(mask):
            candidate_low = float(np.min(positions[mask, axis]))
            if candidate_low < parent_low:
                positions[mask, axis] += parent_low - candidate_low
            return positions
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
    is_projectable: bool | None = None,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> float:
    """Minimum forward shift along unit ``axis`` so ``moving`` clears ``stationary``."""
    if len(moving_pos) == 0 or len(stationary_pos) == 0 or not blmin:
        return 0.0
    if is_projectable is None:
        is_projectable = is_blmin_projectable(
            moving_nums, blmin, slab_numbers=stationary_nums
        )
    if is_projectable is False:
        return 0.0
    req = blmin_matrix(moving_nums, blmin, stationary_nums)
    diff, _ = _pair_separation_vectors(
        moving_pos[:, None, :] - stationary_pos[None, :, :],
        cell,
        pbc,
        use_mic,
    )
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
    return _first_clear_shift_from_intervals(-ax_ov - h, h - ax_ov)


def extract_rigid_moiety_targets(
    pos: np.ndarray,
    numbers: np.ndarray,
    tags: np.ndarray,
    mask: np.ndarray,
    *,
    use_tags: bool,
    split_core_tag: bool,
) -> tuple[list[np.ndarray] | None, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract target positions, atomic numbers, and CoM for free or rigid-moiety moves."""
    groups: list[np.ndarray] | None = None
    if use_tags:
        masked_idx = np.flatnonzero(mask)
        if masked_idx.size == 0:
            return None
        if bool(np.any(tags[masked_idx] != 0)):
            groups = build_mobile_units(
                tags, masked_idx, use_tags=True, split_core_tag=split_core_tag
            )
            if len(groups) < 2:
                return None
    if groups is not None:
        target_pos = np.array([np.mean(pos[g], axis=0) for g in groups], dtype=float)
        target_num = np.array([int(numbers[g[0]]) for g in groups], dtype=int)
    else:
        target_pos = pos[mask]
        target_num = numbers[mask]
    return groups, target_pos, target_num, np.average(target_pos, axis=0)


def positions_are_connected(
    positions: np.ndarray,
    bond_thresh: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
    same_moiety_mask: np.ndarray | None = None,
) -> bool:
    """Return True when ``positions`` form a single connected component."""
    if len(positions) < 2:
        return True
    adj = (
        _geom_pairwise_distances(positions, cell=cell, pbc=pbc, use_mic=use_mic)
        <= bond_thresh
    )
    if same_moiety_mask is not None:
        adj = adj | same_moiety_mask
    return _is_connected_dense(adj)


def mobile_is_connected(
    mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    same_moiety_mask: np.ndarray | None = None,
) -> bool:
    """Return True when ``mobile`` is a single connected component (or has <2 atoms)."""
    if len(mobile) < 2:
        return True
    return positions_are_connected(
        mobile.get_positions(),
        bond_threshold_for_zs(mobile.get_atomic_numbers(), connectivity_factor),
        cell=mobile.cell,
        pbc=mobile.pbc,
        use_mic=use_mic,
        same_moiety_mask=same_moiety_mask,
    )


def preserves_mobile_connectivity(
    parent_mobile: Atoms,
    mutant_mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    parent_is_connected: bool | None = None,
    same_moiety_mask: np.ndarray | None = None,
) -> bool:
    """True when the mutant is connected, or the parent was already disconnected."""
    if mobile_is_connected(
        mutant_mobile,
        use_mic=use_mic,
        connectivity_factor=connectivity_factor,
        same_moiety_mask=same_moiety_mask,
    ):
        return True
    if parent_is_connected is not None:
        return not parent_is_connected
    return not mobile_is_connected(
        parent_mobile,
        use_mic=use_mic,
        connectivity_factor=connectivity_factor,
        same_moiety_mask=same_moiety_mask,
    )


def _reconnect_positions(
    positions: np.ndarray,
    bond_thresh: np.ndarray,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
    movable_mask: np.ndarray | None = None,
    tags: np.ndarray | None = None,
    use_tags: bool = False,
) -> np.ndarray:
    """Iteratively pull disconnected fragments onto the largest component on raw arrays.

    When ``use_tags=True``, intra-tag edges are preserved so rigid moieties are
    never split during reconnection.
    """
    pos = np.array(positions, dtype=float, copy=True)
    n = len(pos)
    if n < 2:
        return pos

    mask = None if movable_mask is None else np.asarray(movable_mask, dtype=bool)
    same_tag = (
        (np.asarray(tags, dtype=int)[:, None] == np.asarray(tags, dtype=int)[None, :])
        if (use_tags and tags is not None)
        else None
    )
    eff_mic = (
        bool(use_mic) and cell is not None and pbc is not None and bool(np.any(pbc))
    )
    max_step: float | None = None
    if eff_mic:
        lengths = np.linalg.norm(np.asarray(cell, dtype=float), axis=1)
        periodic = lengths[np.asarray(pbc, dtype=bool)]
        periodic = periodic[periodic > 1e-8]
        if len(periodic) > 0:
            max_step = 0.45 * float(np.min(periodic))

    prev_state: tuple[int, float] | None = None
    for _ in range(max(n, 1)):
        d_mat = _geom_pairwise_distances(pos, cell=cell, pbc=pbc, use_mic=eff_mic)
        adj = d_mat <= bond_thresh
        if same_tag is not None:
            adj = adj | same_tag
        n_comp, labels = _connected_components_dense(adj)
        if int(n_comp) <= 1:
            break

        groups = sorted(
            (np.flatnonzero(labels == c) for c in range(int(n_comp))),
            key=len,
            reverse=True,
        )
        largest = groups[0]
        largest_movable = True if mask is None else bool(np.all(mask[largest]))
        best: tuple[float, int, int, np.ndarray, float] | None = None
        for smaller in groups[1:]:
            smaller_movable = True if mask is None else bool(np.all(mask[smaller]))
            if smaller_movable:
                moving, sign = smaller, 1.0
            elif largest_movable:
                moving, sign = largest, -1.0
            else:
                continue
            sub_d = d_mat[np.ix_(smaller, largest)]
            si, li = divmod(int(np.argmin(sub_d)), len(largest))
            gap = float(sub_d[si, li])
            if best is None or gap < best[0]:
                best = (gap, int(smaller[si]), int(largest[li]), moving, sign)
        if best is None:
            break

        gap, small_idx, large_idx, moving, sign = best
        cur_state = (int(n_comp), gap)
        if gap <= 1e-8 or (
            prev_state is not None
            and cur_state[0] >= prev_state[0]
            and cur_state[1] >= prev_state[1] - 1e-7
        ):
            break
        prev_state = cur_state

        needed = max(
            0.0, gap - BOND_REPAIR_INSET * float(bond_thresh[small_idx, large_idx])
        )
        if max_step is not None:
            needed = min(needed, max_step)
        if needed <= 1e-8:
            break
        direction = mic_displacement(
            pos[small_idx], pos[large_idx], cell, pbc, use_mic=eff_mic
        )
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-8:
            break
        pos[moving] += sign * (needed / norm) * direction

    return pos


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
