"""Shared helpers used by more than one mutation operator."""

from __future__ import annotations


from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ase import Atoms
from ase.data import chemical_symbols
from ase.geometry import find_mic
from ase_ga.offspring_creator import OffspringCreator

from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    mobile_too_close_no_copy,
    mobile_too_close_tagged,
)
from scgo.initialization.atomic_radii import (
    get_covalent_radius,
    get_covalent_radius_by_z,
    mean_covalent_bond_length_from_zs,
)
from scgo.initialization.geometry_helpers import (
    _find_connected_components,
    validate_cluster_structure,
)
from scgo.initialization.initialization_config import (
    BOND_REPAIR_INSET,
    CONNECTIVITY_FACTOR,
    MIN_DISTANCE_FACTOR_DEFAULT,
)
from scgo.initialization.steric_scoring import (
    _blmin_matrix,
    steric_deficit as _steric_deficit,
    steric_deficit_two_sets as _steric_deficit_two_sets,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.system_types.policy import SystemPolicy, SystemType, get_system_policy
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    in_plane_mic_distance_sq,
    mic_displacement,
    random_unit_vector as _random_unit_vector,
)
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng

__all__ = [
    "MAX_PROJECTABLE_BLMIN_COV_MULTIPLE",
    "_IDENTITY_ATOL",
    "MutationOperator",
    "_accept_connected_candidate",
    "_accept_connected_kwargs",
    "_append_unique_unit_vector",
    "_classify_connected_candidate",
    "_disconnection_gap",
    "_ensure_rng",
    "_expand_atomic_tag_zero",
    "_filter_unique_tags",
    "_geometry_candidate_directions",
    "_mobile_clashes",
    "_mobile_is_connected",
    "_mobile_self_clashes",
    "_mutation_steric_score",
    "_pca_sorted_eigenvectors",
    "_pin_subset_contact_atom",
    "_preserves_mobile_connectivity",
    "_random_unit_vector",
    "_reanchor_positions_to_slab",
    "_reconnect_mobile_components",
    "_resolve_op_connectivity_factor",
    "_select_target_group_tags",
    "is_blmin_projectable",
    "lift_positions_clear_of_slab",
    "project_steric_and_connectivity",
    "seat_positions_onto_slab",
    "split_slab_and_mobile",
    "swap_tag_group_centroids",
]


_IDENTITY_ATOL = 1e-8
MAX_PROJECTABLE_BLMIN_COV_MULTIPLE: float = 1.5

_SLAB_CLASH_CHECKER_CACHE: dict[tuple[Any, ...], SlabClashChecker] = {}
_SLAB_TOP_LAYER_CACHE: dict[
    tuple[Any, ...], tuple[np.ndarray, list[str], np.ndarray]
] = {}
_SLAB_CACHE_MAX = 32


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
    if len(_SLAB_CLASH_CHECKER_CACHE) >= _SLAB_CACHE_MAX:
        _SLAB_CLASH_CHECKER_CACHE.pop(next(iter(_SLAB_CLASH_CHECKER_CACHE)))
    _SLAB_CLASH_CHECKER_CACHE[key] = checker
    return checker


def _get_cached_slab_top_layer(
    slab: Atoms, axis: int
) -> tuple[np.ndarray, list[str], np.ndarray] | None:
    from scgo.utils.combine_atoms import top_layer_indices

    pos = np.ascontiguousarray(slab.get_positions(), dtype=np.float64)
    nums = np.ascontiguousarray(slab.get_atomic_numbers(), dtype=np.int32)
    key = (pos.shape, pos.tobytes(), nums.tobytes(), int(axis))
    cached = _SLAB_TOP_LAYER_CACHE.get(key)
    if cached is not None:
        return cached
    top_idx = top_layer_indices(slab, axis)
    if not top_idx:
        return None
    slab_syms = slab.get_chemical_symbols()
    top_pos = pos[top_idx].copy()
    top_syms = [slab_syms[j] for j in top_idx]
    r_top = np.array([get_covalent_radius(s) for s in top_syms], dtype=float)
    entry = (top_pos, top_syms, r_top)
    if len(_SLAB_TOP_LAYER_CACHE) >= _SLAB_CACHE_MAX:
        _SLAB_TOP_LAYER_CACHE.pop(next(iter(_SLAB_TOP_LAYER_CACHE)))
    _SLAB_TOP_LAYER_CACHE[key] = entry
    return entry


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


def _mutation_description(descriptor: str) -> str:
    """``RattleMutation`` -> ``mutation: rattle``."""
    name = descriptor.removesuffix("Mutation")
    parts: list[str] = []
    for char in name:
        if char.isupper() and parts:
            parts.append("_")
        parts.append(char.lower())
    return "mutation: " + "".join(parts)


class MutationOperator(OffspringCreator):
    """Shared creator setup and ``get_new_individual`` for SCGO mutations.

    Subclasses set ``descriptor`` to the class name. The GA description is
    ``mutation:`` plus that name in snake_case with the ``Mutation`` suffix
    removed. A subclass that does not override ``descriptor`` keeps its
    parent's label (``CustomPermutationMutation`` stays ``permutation``).
    """

    descriptor: str
    blmin: Any
    n_top: Any
    system_type: SystemType
    _policy: SystemPolicy
    test_dist_to_slab: bool
    use_tags: bool
    split_core_tag: bool
    target_tags: Any
    surface_normal_axis: int
    rng: np.random.Generator

    def _init_operator(
        self,
        verbose: bool,
        rng: Any,
        system_type: SystemType,
        *,
        n_top: int | None,
        blmin: Any,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        surface_normal_axis: int | None = None,
    ) -> None:
        rng = _ensure_rng(rng)
        OffspringCreator.__init__(self, verbose, rng=rng)
        self.blmin = blmin
        self.n_top = n_top
        self.system_type = system_type
        self._policy = get_system_policy(system_type)
        self.test_dist_to_slab = test_dist_to_slab
        self.use_tags = use_tags
        self.split_core_tag = bool(split_core_tag)
        self.target_tags = target_tags
        if surface_normal_axis is not None:
            self.surface_normal_axis = surface_normal_axis
        self.descriptor = type(self).descriptor
        self.min_inputs = 1

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Return a mutated copy of ``atoms``, or ``None`` if no move succeeded."""
        raise NotImplementedError

    def get_new_individual(self, parents: Sequence[Atoms]) -> tuple[Atoms | None, str]:
        # _finalize imports helpers from this module, so the import stays local.
        from scgo.ase_ga_patches.mutations._finalize import _finalize_mutant

        parent = parents[0]
        mutant = self.mutate(parent)
        return _finalize_mutant(
            self,
            parent,
            mutant,
            _mutation_description(self.descriptor),
        )


def split_slab_and_mobile(
    atoms: Atoms,
    n_top: int | None,
) -> tuple[Atoms, Atoms, int]:
    """Split combined slab+mobile ``Atoms`` into fixed slab and mobile region."""
    n_mobile = len(atoms) if n_top is None else n_top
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
    """Return ``(group_tags, unique_target_groups)`` keeping ``orig_tags`` intact.

    When ``use_tags`` and ``split_core_tag`` are both True, ``tag == 0``
    core/mobile-slab atoms are expanded into distinct negative singleton IDs so
    local mutations perturb individual core atoms while displacing ``tag != 0``
    adsorbate moieties rigidly.
    """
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


def _resolve_op_connectivity_factor(
    creator: Any,
) -> ConnectivityFactorInput | NormalizedConnectivityFactor:
    """Connectivity factor stamped on a mutation operator, else the module default."""
    return getattr(creator, "connectivity_factor", CONNECTIVITY_FACTOR)


def _pca_sorted_eigenvectors(
    centered: np.ndarray, *, descending: bool = False
) -> list[np.ndarray]:
    """Return PCA eigenvectors of *centered* coords, sorted by eigenvalue."""
    covariance = np.dot(centered.T, centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)
    if descending:
        order = order[::-1]
    return [eigenvectors[:, index] for index in order]


def _geometry_candidate_directions(
    positions: np.ndarray,
    center_of_mass: np.ndarray,
    slab: Atoms,
    rng: Any,
    max_candidates: int,
) -> list[np.ndarray]:
    """Ranked unit directions from slab normal, PCA axes, and random fill."""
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

    attempts = 0
    while len(candidates) < max_candidates and attempts < 100:
        axis = _random_unit_vector(rng)
        if outward is not None and np.dot(axis, outward) < 0.0:
            axis = -axis
        _append_unique_unit_vector(candidates, axis)
        attempts += 1

    return candidates[:max_candidates]


def _pin_subset_contact_atom(
    parent_positions,
    new_positions,
    subset_mask,
    *,
    cell=None,
    pbc=None,
    use_mic: bool = False,
):
    """Translate the mutated subset so its parent contact atom stays put."""
    subset_mask = np.asarray(subset_mask, dtype=bool)
    leftover_mask = ~subset_mask
    if not np.any(subset_mask) or not np.any(leftover_mask):
        return new_positions
    parent_positions = np.asarray(parent_positions, dtype=float)
    new_positions = np.asarray(new_positions, dtype=float).copy()
    parent_sub = parent_positions[subset_mask]
    leftover = parent_positions[leftover_mask]
    delta = parent_sub[:, None, :] - leftover[None, :, :]
    if use_mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        _, dist_flat = find_mic(delta.reshape(-1, 3), cell, pbc)
        dist2 = np.square(
            np.asarray(dist_flat, dtype=float).reshape(len(parent_sub), len(leftover))
        )
    else:
        dist2 = np.einsum("ijk,ijk->ij", delta, delta)
    bind_local = int(np.argmin(np.min(dist2, axis=1)))
    bind_idx = int(np.flatnonzero(subset_mask)[bind_local])
    new_positions[subset_mask] += parent_positions[bind_idx] - new_positions[bind_idx]
    return new_positions


def _reanchor_positions_to_slab(
    parent_positions: np.ndarray,
    candidate_positions: np.ndarray,
    slab: Atoms,
    surface_normal_axis: int,
) -> np.ndarray:
    """Snap ``candidate_positions`` back to the parent's height along the normal.

    Translates ``candidate_positions`` only along ``surface_normal_axis`` so
    that the lowest-atom coordinate matches ``parent_positions``. When
    ``len(slab) == 0`` (gas phase) the helper returns a copy unchanged.
    """
    positions = np.array(candidate_positions, dtype=float, copy=True)
    if len(slab) == 0 or len(positions) == 0 or len(parent_positions) == 0:
        return positions

    axis = int(surface_normal_axis)
    parent_low = float(np.min(parent_positions[:, axis]))
    candidate_low = float(np.min(positions[:, axis]))
    positions[:, axis] += parent_low - candidate_low
    return positions


def _mobile_is_connected(
    mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> bool:
    """Return True when ``mobile`` is a single connected component (or has <2 atoms)."""
    if len(mobile) < 2:
        return True
    ok, _msg = validate_cluster_structure(
        mobile,
        MIN_DISTANCE_FACTOR_DEFAULT,
        connectivity_factor,
        check_clashes=False,
        check_connectivity=True,
        use_mic=use_mic,
    )
    return bool(ok)


def _preserves_mobile_connectivity(
    parent_mobile: Atoms,
    mutant_mobile: Atoms,
    *,
    use_mic: bool,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> bool:
    """True when the mutant is connected, or the parent was already disconnected."""
    if _mobile_is_connected(
        mutant_mobile, use_mic=use_mic, connectivity_factor=connectivity_factor
    ):
        return True
    return not _mobile_is_connected(
        parent_mobile, use_mic=use_mic, connectivity_factor=connectivity_factor
    )


def _prepare_mobile_target(operator, atoms):
    """Return slab, mobile arrays, and tag mask, or ``None`` if nothing matches."""
    slab, top, n_mobile = split_slab_and_mobile(atoms, operator.n_top)
    if n_mobile == 0:
        return None
    tags = top.get_tags()
    unique_tags = _filter_unique_tags(np.unique(tags), operator.target_tags)
    if unique_tags is None:
        return None
    mask = np.isin(tags, unique_tags)
    if not np.any(mask):
        return None
    return (
        slab,
        top,
        top.get_positions(),
        top.get_atomic_numbers(),
        top.get_cell(),
        top.get_pbc(),
        tags,
        mask,
    )


def _mobile_self_clashes(
    mobile: Atoms,
    *,
    blmin,
    use_tags: bool,
    system_type: SystemType = "gas_cluster",
    split_tag_zero: bool = True,
) -> bool:
    """True when ``mobile`` violates ``blmin`` internally."""
    if use_tags:
        return mobile_too_close_tagged(
            mobile,
            blmin,
            system_type=system_type,
            split_tag_zero=split_tag_zero,
        )
    return mobile_too_close_no_copy(
        mobile.get_atomic_numbers(),
        mobile.get_positions(),
        mobile.get_pbc(),
        mobile.get_cell(),
        blmin,
    )


def _mobile_clashes(
    mobile: Atoms,
    *,
    blmin: Any,
    slab: Atoms,
    test_dist_to_slab: bool,
    use_tags: bool,
    system_type: SystemType = "gas_cluster",
    split_tag_zero: bool = True,
) -> bool:
    """True when ``mobile`` violates blmin with itself or with ``slab``."""
    if _mobile_self_clashes(
        mobile,
        blmin=blmin,
        use_tags=use_tags,
        system_type=system_type,
        split_tag_zero=split_tag_zero,
    ):
        return True
    return bool(
        blmin
        and test_dist_to_slab
        and len(slab) > 0
        and _get_cached_slab_clash_checker(slab, blmin).is_too_close(
            mobile.get_atomic_numbers(), mobile.get_positions()
        )
    )


def _component_groups(mobile, connectivity_factor, use_mic):
    components = _find_connected_components(mobile, connectivity_factor, use_mic)
    return sorted(
        (np.asarray(idxs, dtype=int) for idxs in components.values() if idxs),
        key=len,
        reverse=True,
    )


def _closest_pair_gap(positions, group_a, group_b, atoms, use_mic):
    """Shortest gap between two index groups, and the atom indices of that pair."""
    delta = positions[group_a][:, None, :] - positions[group_b][None, :, :]
    flat = np.ascontiguousarray(delta.reshape(-1, 3))
    if use_mic:
        _mic, dist = find_mic(flat, atoms.cell, atoms.pbc)
        distances = np.asarray(dist, dtype=float)
    else:
        distances = np.linalg.norm(flat, axis=1)
    flat_index = int(np.argmin(distances))
    index_a, index_b = np.unravel_index(flat_index, (len(group_a), len(group_b)))
    return (
        float(distances[flat_index]),
        int(group_a[index_a]),
        int(group_b[index_b]),
    )


def _clamp_repair_step(atoms, step, use_mic):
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
    """Shortest gap between the largest component and any other fragment.

    ``0`` when ``mobile`` is already a single component.
    """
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
    """Pull the nearest fragment onto the largest component in one step.

    The step follows the minimum-image gap and stops just inside the bond
    cutoff. It is clamped so the fragment cannot tunnel across the cell. When
    ``movable_mask`` is provided, only components fully contained in the mask
    are translated so non-target atoms remain untouched.
    """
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


def _classify_connected_candidate(
    parent_mobile: Atoms,
    candidate_mobile: Atoms,
    *,
    blmin: Any,
    slab: Atoms,
    test_dist_to_slab: bool,
    use_tags: bool,
    use_mic: bool,
    check_connectivity: bool = True,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    system_type: SystemType = "gas_cluster",
    split_tag_zero: bool = True,
) -> Literal["accepted", "slab_clash", "rejected"]:
    """Classify candidate once without repeating clash or connectivity checks."""
    if _mobile_self_clashes(
        candidate_mobile,
        blmin=blmin,
        use_tags=use_tags,
        system_type=system_type,
        split_tag_zero=split_tag_zero,
    ):
        return "rejected"
    if check_connectivity and not _preserves_mobile_connectivity(
        parent_mobile,
        candidate_mobile,
        use_mic=use_mic,
        connectivity_factor=connectivity_factor,
    ):
        return "rejected"
    if (
        blmin
        and test_dist_to_slab
        and len(slab) > 0
        and _get_cached_slab_clash_checker(slab, blmin).is_too_close(
            candidate_mobile.get_atomic_numbers(), candidate_mobile.get_positions()
        )
    ):
        return "slab_clash"
    return "accepted"


def _mutation_steric_score(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict,
    *,
    cell: Any = None,
    pbc: Any = None,
) -> float:
    """Self steric deficit plus optional slab–mobile deficit for ranking trials."""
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


def _accept_connected_kwargs(operator: Any, slab: Atoms) -> dict[str, Any]:
    """Clash and connectivity arguments shared by the local operators."""
    target_tags = getattr(operator, "target_tags", None)
    split_zero = bool(getattr(operator, "split_core_tag", False)) and (
        target_tags is None or 0 in {int(t) for t in target_tags}
    )
    return {
        "blmin": operator.blmin,
        "slab": slab,
        "test_dist_to_slab": operator.test_dist_to_slab,
        "use_tags": operator.use_tags,
        "use_mic": bool(operator._policy.uses_surface),
        "check_connectivity": not bool(
            getattr(operator, "allow_disconnected_mobile", False)
        ),
        "connectivity_factor": _resolve_op_connectivity_factor(operator),
        "system_type": operator.system_type,
        "split_tag_zero": split_zero,
    }


def _accept_connected_candidate(
    parent_mobile: Atoms,
    candidate_mobile: Atoms,
    *,
    blmin: Any,
    slab: Atoms,
    test_dist_to_slab: bool,
    use_tags: bool,
    use_mic: bool,
    check_connectivity: bool = True,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    system_type: SystemType = "gas_cluster",
    split_tag_zero: bool = True,
) -> Atoms | None:
    """Accept ``candidate_mobile`` when it is clash-free and stays connected.

    A disconnected candidate is declined. Callers that want a repair do that
    once, outside this check, so a fragment pull cannot silently undo the move.
    """
    if _mobile_clashes(
        candidate_mobile,
        blmin=blmin,
        slab=slab,
        test_dist_to_slab=test_dist_to_slab,
        use_tags=use_tags,
        system_type=system_type,
        split_tag_zero=split_tag_zero,
    ):
        return None
    if not check_connectivity or _preserves_mobile_connectivity(
        parent_mobile,
        candidate_mobile,
        use_mic=use_mic,
        connectivity_factor=connectivity_factor,
    ):
        return candidate_mobile
    return None


def _pair_separation_vectors(
    vectors: np.ndarray,
    cell,
    pbc,
    use_mic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise displacement vectors and distances (MIC when ``use_mic``)."""
    shape = vectors.shape
    flat = np.reshape(np.asarray(vectors, dtype=float), (-1, 3))
    if flat.size == 0:
        return flat.reshape(shape), np.zeros(shape[:-1], dtype=float)
    if use_mic and cell is not None and pbc is not None and bool(np.any(pbc)):
        mic, distances = find_mic(flat, cell, pbc)
        return (
            np.asarray(mic, dtype=float).reshape(shape),
            np.asarray(distances, dtype=float).reshape(shape[:-1]),
        )
    return flat.reshape(shape), np.linalg.norm(flat, axis=1).reshape(shape[:-1])


def lift_positions_clear_of_slab(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict | None,
    *,
    surface_normal_axis: int = 2,
    movable_mask: np.ndarray | None = None,
    margin: float = 1e-3,
) -> np.ndarray:
    """Analytically lift ``positions`` along ``surface_normal_axis`` to clear ``slab`` ``blmin``."""
    out = np.array(positions, dtype=float, copy=True)
    if not blmin or len(slab) == 0 or len(out) == 0:
        return out

    axis = int(surface_normal_axis)
    mask = (
        np.ones(len(out), dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mask)):
        return out

    mob_pos = out[mask]
    mob_num = np.asarray(numbers, dtype=int)[mask]
    slab_pos = slab.get_positions()
    slab_num = slab.get_atomic_numbers()
    if not is_blmin_projectable(mob_num, blmin, slab_numbers=slab_num):
        return out

    req = _blmin_matrix(mob_num, blmin, slab_num) + float(margin)
    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc_arr = np.asarray(slab.get_pbc(), dtype=bool)
    d_xy_sq = in_plane_mic_distance_sq(
        mob_pos, slab_pos, cell_arr, pbc_arr, surface_normal_axis=axis
    )

    req_sq = req * req
    hit = d_xy_sq < req_sq
    if not bool(np.any(hit)):
        return out
    dz = mob_pos[:, None, axis] - slab_pos[None, :, axis]
    needed = np.sqrt(np.maximum(0.0, req_sq[hit] - d_xy_sq[hit])) - dz[hit]
    lift = float(np.max(needed))
    if lift > 0.0:
        if not pbc_arr[axis]:
            cell_len_axis = float(np.linalg.norm(cell_arr[axis]))
            if (
                cell_len_axis > 1e-6
                and float(np.max(out[mask, axis])) + lift > cell_len_axis
            ):
                return out
        out[mask, axis] += lift
    return out


def seat_positions_onto_slab(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict | None,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    surface_normal_axis: int = 2,
    movable_mask: np.ndarray | None = None,
    margin: float = 1e-3,
) -> np.ndarray:
    """Seat mobile ``positions`` into contact with top slab layer while clearing ``blmin``."""
    out = np.array(positions, dtype=float, copy=True)
    if len(slab) == 0 or len(out) == 0:
        return out

    from scgo.system_types.connectivity_factor import bond_threshold_cross_matrix

    axis = int(surface_normal_axis)
    mask = (
        np.ones(len(out), dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mask)):
        return out

    top_layer_info = _get_cached_slab_top_layer(slab, axis)
    if top_layer_info is not None:
        top_pos, top_syms, r_top = top_layer_info
        z_all = [int(z) for z in np.asarray(numbers, dtype=int)]
        r_all = np.array([get_covalent_radius_by_z(z) for z in z_all], dtype=float)
        all_syms = [chemical_symbols[z] for z in z_all]
        cf = normalize_connectivity_factor(connectivity_factor)
        b_all = bond_threshold_cross_matrix(r_all, all_syms, r_top, top_syms, cf)

        d_xy_sq = in_plane_mic_distance_sq(
            out,
            top_pos,
            slab.get_cell(),
            slab.get_pbc(),
            surface_normal_axis=axis,
        )

        dz_all = out[:, None, axis] - top_pos[None, :, axis]
        d_3d_sq_all = d_xy_sq + dz_all * dz_all
        dropped = False
        if not bool(np.any(d_3d_sq_all <= b_all * b_all)):
            b_sub = b_all[mask]
            d_xy_sub = d_xy_sq[mask]
            dz_sub = dz_all[mask]
            target_sq = (BOND_REPAIR_INSET * b_sub) ** 2
            reach = (d_xy_sub < target_sq) & (dz_sub > 0.0)
            if bool(np.any(reach)):
                drops = dz_sub[reach] - np.sqrt(
                    np.maximum(0.0, target_sq[reach] - d_xy_sub[reach])
                )
                pos_drops = drops[drops > 0.0]
                if pos_drops.size > 0:
                    out[:, axis] -= float(np.min(pos_drops))
                    dropped = True
    else:
        dropped = False

    return lift_positions_clear_of_slab(
        out,
        numbers,
        slab,
        blmin,
        surface_normal_axis=axis,
        movable_mask=None if dropped else mask,
        margin=margin,
    )


def project_steric_and_connectivity(
    positions: np.ndarray,
    numbers: np.ndarray,
    blmin: dict | None,
    *,
    cell=None,
    pbc=None,
    tags: np.ndarray | None = None,
    use_tags: bool = False,
    split_tag_zero: bool = True,
    movable_mask: np.ndarray | None = None,
    slab: Atoms | None = None,
    test_dist_to_slab: bool = True,
    use_mic: bool = False,
    check_connectivity: bool = False,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    surface_normal_axis: int = 2,
    max_steps: int = 12,
    margin: float = 0.02,
    max_displacement: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Fast vectorized soft-sphere + connectivity projector honoring rigid tags and slab."""
    pos = np.array(positions, dtype=float, copy=True)
    n_mobile = len(pos)
    if n_mobile == 0:
        return pos

    num_arr = np.asarray(numbers, dtype=int)
    raw_tag_arr = (
        np.arange(n_mobile, dtype=int) if tags is None else np.asarray(tags, dtype=int)
    )
    tag_arr = (
        _expand_atomic_tag_zero(raw_tag_arr)
        if (use_tags and split_tag_zero)
        else raw_tag_arr
    )
    mov_mask = (
        np.ones(n_mobile, dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mov_mask)):
        return pos

    if max_displacement is not None:
        disp_cap = float(max_displacement)
    else:
        disp_cap = 2.5 * mean_covalent_bond_length_from_zs(num_arr)

    eff_mic = bool(use_mic) and pbc is not None and bool(np.any(pbc))
    has_blmin = bool(blmin)
    req_matrix = (
        _blmin_matrix(num_arr, blmin)
        if has_blmin and blmin is not None
        else np.zeros((n_mobile, n_mobile), dtype=float)
    )
    check_slab = bool(
        has_blmin
        and blmin is not None
        and test_dist_to_slab
        and slab is not None
        and len(slab) > 0
    )
    if check_slab and slab is not None and blmin is not None:
        slab_pos = slab.get_positions()
        req_cross = _blmin_matrix(num_arr, blmin, slab.get_atomic_numbers())
    else:
        slab_pos = np.zeros((0, 3), dtype=float)
        req_cross = np.zeros((n_mobile, 0), dtype=float)

    outward_normal = np.zeros(3, dtype=float)
    outward_normal[int(surface_normal_axis)] = 1.0
    local_rng = _ensure_rng(rng)

    def _unit_dirs(
        vecs: np.ndarray, dists: np.ndarray, use_outward: bool
    ) -> np.ndarray:
        dirs = np.zeros_like(vecs)
        nz = dists > 1e-12
        if np.any(nz):
            dirs[nz] = vecs[nz] / dists[nz, None]
        missing = np.flatnonzero(~nz)
        for idx_m in missing:
            dirs[idx_m] = (
                outward_normal if use_outward else _random_unit_vector(local_rng)
            )
        return dirs

    iu_all, ju_all = np.triu_indices(n_mobile, k=1)
    if use_tags:
        keep_pairs = tag_arr[iu_all] != tag_arr[ju_all]
        iu_all = iu_all[keep_pairs]
        ju_all = ju_all[keep_pairs]

    pos_origin = pos.copy()
    steps = max(1, int(max_steps))

    def _clamp_to_origin(pos_arr: np.ndarray) -> None:
        if disp_cap <= 0.0:
            return
        total_delta = pos_arr - pos_origin
        norms = np.linalg.norm(total_delta, axis=1)
        over = norms > disp_cap
        if np.any(over):
            pos_arr[over] = (
                pos_origin[over] + total_delta[over] * (disp_cap / norms[over])[:, None]
            )

    for step_idx in range(steps):
        displacements = np.zeros_like(pos)
        moved = False

        if has_blmin and iu_all.size > 0:
            vecs, dists = _pair_separation_vectors(
                pos[ju_all] - pos[iu_all], cell, pbc, eff_mic
            )
            req = req_matrix[iu_all, ju_all]
            clash = (dists + 1e-12 < req) & (mov_mask[iu_all] | mov_mask[ju_all])
            if np.any(clash):
                moved = True
                ci = iu_all[clash]
                cj = ju_all[clash]
                cd = dists[clash]
                creq = req[clash]
                dirs = _unit_dirs(vecs[clash], cd, False)
                mag = creq - cd + float(margin)
                mi = mov_mask[ci]
                mj = mov_mask[cj]
                wi = np.where(mi & mj, 0.5, np.where(mi, 1.0, 0.0))
                wj = np.where(mi & mj, 0.5, np.where(mj, 1.0, 0.0))
                if use_tags:
                    for ai, aj, d_vec, m_val, w_i, w_j in zip(
                        ci, cj, dirs, mag, wi, wj, strict=True
                    ):
                        if w_i > 0.0:
                            grp_i = (tag_arr == tag_arr[ai]) & mov_mask
                            displacements[grp_i] -= (w_i * m_val) * d_vec
                        if w_j > 0.0:
                            grp_j = (tag_arr == tag_arr[aj]) & mov_mask
                            displacements[grp_j] += (w_j * m_val) * d_vec
                else:
                    np.add.at(displacements, ci, -(wi * mag)[:, None] * dirs)
                    np.add.at(displacements, cj, (wj * mag)[:, None] * dirs)

        if check_slab:
            vecs_s, dists_s = _pair_separation_vectors(
                pos[:, None, :] - slab_pos[None, :, :], cell, pbc, eff_mic
            )
            clash_s = (dists_s + 1e-12 < req_cross) & mov_mask[:, None]
            if np.any(clash_s):
                moved = True
                ii, jj = np.nonzero(clash_s)
                cd_s = dists_s[ii, jj]
                creq_s = req_cross[ii, jj]
                dirs_s = _unit_dirs(vecs_s[ii, jj], cd_s, True)
                shifts_s = (creq_s - cd_s + float(margin))[:, None] * dirs_s
                if use_tags:
                    for ai, s_vec in zip(ii, shifts_s, strict=True):
                        grp = (tag_arr == tag_arr[ai]) & mov_mask
                        displacements[grp] += s_vec
                else:
                    np.add.at(displacements, ii, shifts_s)

        if moved:
            pos += displacements
            _clamp_to_origin(pos)
        elif not check_connectivity:
            break

        if (
            check_connectivity
            and n_mobile >= 2
            and (not moved or step_idx == steps - 2)
        ):
            work = Atoms(
                num_arr,
                positions=pos,
                cell=cell if cell is not None else np.zeros((3, 3)),
                pbc=pbc if pbc is not None else False,
                tags=tag_arr,
            )
            reconnected = _reconnect_mobile_components(
                work,
                use_mic=eff_mic,
                connectivity_factor=connectivity_factor,
                movable_mask=mov_mask,
            )
            rec_pos = reconnected.get_positions()
            if not np.allclose(rec_pos, pos, rtol=0.0, atol=1e-10):
                pos = rec_pos
                _clamp_to_origin(pos)
                continue
            if not moved:
                break

    return pos
