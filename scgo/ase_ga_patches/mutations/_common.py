"""Shared helpers used by more than one mutation operator."""

from __future__ import annotations


from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ase import Atoms
from ase.data import chemical_symbols
from ase_ga.offspring_creator import OffspringCreator

from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    build_same_moiety_mask,
    mobile_self_clash_arrays,
    mobile_too_close_no_copy,
    mobile_too_close_tagged,
    unwrap_ga_mobile_pbc,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    get_covalent_radius,
    get_covalent_radius_by_z,
    mean_covalent_bond_length_from_zs,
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
from scgo.symmetry.operators import preserve_mutant_symmetry
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    bond_threshold_matrix,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.system_types.policy import SystemPolicy, SystemType, get_system_policy
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
    in_plane_mic_distance_sq,
    mic_displacement,
    pairwise_distances as _geom_pairwise_distances,
    random_unit_vector as _random_unit_vector,
    triu_indices_cached,
)
from scgo.utils.helpers import copy_atoms, get_composition_counts
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng

_CONNECTIVITY_CHECKED_KEY = "_scgo_connectivity_checked"

_PARENT_DB_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "raw_score",
        "potential_energy",
        "fitness",
        "fitness_strategy",
        "final_id",
        "relaxed",
        "queued",
        "gaid",
        "final_unique_minimum",
        "final_rank",
        "final_written",
        "systems_row_id",
        "origin",
        "generation",
        "ga_eligible",
        "ga_ineligible_reason",
        "non_finite_energy",
        "relaxation_steps",
        "final_fmax",
        "relax_converged",
        "mutation_operator",
        "extinct",
    }
)

_EPHEMERAL_PARENT_INFO_KEYS: tuple[str, ...] = (
    "confid",
    "relax_id",
    "looks_like",
    "n_paired",
    "scgo_validation_complete",
    "_scgo_cached_diversity_fitness",
    "_scgo_entered_unique",
    _CONNECTIVITY_CHECKED_KEY,
)

__all__ = [
    "DEFAULT_LOCAL_RELIEF_MARGIN",
    "DEFAULT_LOCAL_RELIEF_MAX_STEPS",
    "DEFAULT_PROJECTION_MARGIN",
    "DEFAULT_PROJECTION_MAX_STEPS",
    "DEFAULT_RESCUE_MAX_STEPS",
    "DEFAULT_SOFT_RELIEF_MAX_STEPS",
    "MAX_PROJECTABLE_BLMIN_COV_MULTIPLE",
    "IDENTITY_ATOL",
    "MutationOperator",
    "_CONNECTIVITY_CHECKED_KEY",
    "_EPHEMERAL_PARENT_INFO_KEYS",
    "_MutationContext",
    "_accept_connected_kwargs",
    "_analytical_axis_clearance_shift",
    "_append_unique_unit_vector",
    "_closest_atom_pair",
    "_disconnection_gap",
    "_ensure_rng",
    "_expand_atomic_tag_zero",
    "_filter_unique_tags",
    "_finalize_mutant",
    "_geometry_candidate_directions",
    "_get_cached_slab_clash_checker",
    "_get_slab_top_layer",
    "_mobile_clashes",
    "mobile_is_connected",
    "_mobile_self_clashes",
    "_mutation_steric_score",
    "_pca_sorted_eigenvectors",
    "_pin_subset_contact_atom",
    "_prepare_unwrapped_mobile",
    "preserves_mobile_connectivity",
    "_random_unit_vector",
    "_reanchor_positions_to_slab",
    "_reconnect_mobile_components",
    "_rescue_best_candidate",
    "_rigid_moiety_unit_groups",
    "resolve_op_connectivity_factor",
    "_select_target_group_tags",
    "_try_swap_with_local_relief",
    "is_blmin_projectable",
    "iter_budgeted_candidates",
    "lift_positions_clear_of_slab",
    "moved_past_identity",
    "project_steric_and_connectivity",
    "seat_positions_onto_slab",
    "split_slab_and_mobile",
    "strip_parent_db_tags",
    "swap_tag_group_centroids",
]


IDENTITY_ATOL = 1e-8
MAX_PROJECTABLE_BLMIN_COV_MULTIPLE: float = 1.5
DEFAULT_PROJECTION_MAX_STEPS: int = 12
DEFAULT_RESCUE_MAX_STEPS: int = 10
DEFAULT_SOFT_RELIEF_MAX_STEPS: int = 8
DEFAULT_LOCAL_RELIEF_MAX_STEPS: int = 6
DEFAULT_PROJECTION_MARGIN: float = 0.02
DEFAULT_LOCAL_RELIEF_MARGIN: float = 0.015

_SLAB_CACHE_MAX = 32
_SLAB_CLASH_CHECKER_CACHE: BoundedLRUCache[tuple[Any, ...], SlabClashChecker] = (
    BoundedLRUCache(_SLAB_CACHE_MAX)
)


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


def strip_parent_db_tags(atoms: Atoms, *, parent_confid: object | None = None) -> None:
    """Remove stale parent DB/score/ephemeral cache tags from a newly proposed child or trial."""
    atoms.calc = None
    for key in _EPHEMERAL_PARENT_INFO_KEYS:
        atoms.info.pop(key, None)
    kvp = atoms.info.get("key_value_pairs")
    if isinstance(kvp, dict):
        for key in _PARENT_DB_SCORE_KEYS:
            kvp.pop(key, None)
    data = atoms.info.get("data")
    if isinstance(data, dict):
        data.pop("parents", None)
    if parent_confid is not None:
        if not isinstance(data, dict):
            data = {}
            atoms.info["data"] = data
        data["parents"] = [parent_confid]


def _finalize_mutant(
    creator: Any,
    parent: Atoms,
    mutant: Any,
    description: str,
) -> tuple[Atoms | None, str]:
    """Finalize a mutated ``Atoms`` object into a new individual.

    Enforces atom-count + stoichiometry integrity, declines non-finite,
    identity, or newly disconnected mobile geometries, applies symmetry
    preservation, and stamps fresh GA metadata without aliasing parent dicts.
    """
    if mutant is None:
        return mutant, description

    if not isinstance(mutant, Atoms):
        raise SCGOValidationError(
            f"{getattr(creator, 'descriptor', type(creator).__name__)} produced a "
            f"non-Atoms mutant ({type(mutant).__name__})."
        )
    if len(mutant) != len(parent):
        raise SCGOValidationError(
            f"{getattr(creator, 'descriptor', type(creator).__name__)} changed atom "
            f"count: {len(mutant)} vs {len(parent)}."
        )
    mutant_counts = get_composition_counts(mutant.get_chemical_symbols())
    parent_counts = get_composition_counts(parent.get_chemical_symbols())
    if mutant_counts != parent_counts:
        raise SCGOValidationError(
            f"{getattr(creator, 'descriptor', type(creator).__name__)} changed "
            f"stoichiometry: {dict(mutant_counts)} vs {dict(parent_counts)}."
        )
    if not np.all(np.isfinite(mutant.get_positions())):
        return None, description
    connectivity_prechecked = bool(mutant.info.pop(_CONNECTIVITY_CHECKED_KEY, False))
    detached = copy_atoms(mutant)
    strip_parent_db_tags(detached)
    raw_kvp = detached.info.get("key_value_pairs")
    cleaned_kvp: dict[str, Any] = dict(raw_kvp) if isinstance(raw_kvp, dict) else {}
    cleaned_kvp["extinct"] = 0
    detached.info["key_value_pairs"] = cleaned_kvp
    detached.info["data"] = {}
    pre_sym_pos = detached.get_positions()
    mutant = preserve_mutant_symmetry(detached, creator=creator)
    if mutant is None:
        return None, description

    mutant_pos = mutant.get_positions()
    if not moved_past_identity(
        parent.get_positions(),
        mutant_pos,
        cell=mutant.get_cell(),
        pbc=mutant.get_pbc(),
    ):
        return None, description

    symmetry_modified_pos = not np.array_equal(mutant_pos, pre_sym_pos)
    n_top = getattr(creator, "n_top", None)
    n_mobile = len(mutant) if n_top is None else int(n_top)
    if (
        n_mobile > 0
        and not getattr(creator, "allow_disconnected_mobile", False)
        and (not connectivity_prechecked or symmetry_modified_pos)
    ):
        mobile = mutant[len(mutant) - n_mobile :]
        policy = getattr(creator, "_policy", None)
        use_mic = bool(getattr(policy, "uses_surface", False))
        if not preserves_mobile_connectivity(
            parent[len(parent) - n_mobile :],
            mobile,
            use_mic=use_mic,
            connectivity_factor=resolve_op_connectivity_factor(creator),
        ):
            return None, description

    preserved_kvp = dict(mutant.info.get("key_value_pairs") or {})
    indi = creator.initialize_individual(parent, mutant)
    if preserved_kvp:
        indi.info.setdefault("key_value_pairs", {}).update(preserved_kvp)
    indi.info["key_value_pairs"]["extinct"] = 0
    indi.info["data"]["parents"] = [parent.info.get("confid")]

    return creator.finalize_individual(indi), description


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
    parent's label.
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
    last_attempt_count: int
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
        self.surface_normal_axis = (
            2 if surface_normal_axis is None else int(surface_normal_axis)
        )
        self.last_attempt_count = 0
        self.descriptor = type(self).descriptor
        self.min_inputs = 1

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Return a mutated copy of ``atoms``, or ``None`` if no move succeeded."""
        raise NotImplementedError

    def get_new_individual(self, parents: Sequence[Atoms]) -> tuple[Atoms | None, str]:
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


def resolve_op_connectivity_factor(
    creator: Any,
) -> ConnectivityFactorInput | NormalizedConnectivityFactor:
    """Connectivity factor stamped on a mutation operator, else the module default."""
    return getattr(creator, "connectivity_factor", CONNECTIVITY_FACTOR)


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
    cell=None,
    pbc=None,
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
    cell=None,
    pbc=None,
    use_mic: bool = False,
) -> tuple[int, int]:
    """Return ``(idx_a, idx_b)`` of the closest atom pair between ``pos_a`` and ``pos_b``."""
    idx_a, idx_b, _dist = _closest_atom_pair_with_dist(
        pos_a, pos_b, cell=cell, pbc=pbc, use_mic=use_mic
    )
    return idx_a, idx_b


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
    bind_local, _ = _closest_atom_pair(
        parent_sub, leftover, cell=cell, pbc=pbc, use_mic=use_mic
    )
    bind_idx = int(np.flatnonzero(subset_mask)[bind_local])
    new_positions[subset_mask] += parent_positions[bind_idx] - new_positions[bind_idx]
    return new_positions


def _reanchor_positions_to_slab(
    parent_positions: np.ndarray,
    candidate_positions: np.ndarray,
    slab: Atoms,
    surface_normal_axis: int,
    *,
    movable_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Snap ``candidate_positions`` back to the parent's height along the normal.

    Translates only ``movable_mask`` atoms (or all mobile atoms when
    ``movable_mask is None``) along ``surface_normal_axis`` so that the
    lowest-atom coordinate matches ``parent_positions``. When ``len(slab) == 0``
    (gas phase) the helper returns a copy unchanged.
    """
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
    margin: float = 1e-3,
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
    target = req + float(margin)
    target_sq = target * target
    overlap = perp_sq < target_sq
    if not np.any(overlap):
        return 0.0
    needed = (
        np.sqrt(np.maximum(0.0, target_sq[overlap] - perp_sq[overlap])) - axial[overlap]
    )
    shift = float(np.max(needed))
    return shift if shift > 0.0 else 0.0


def _rigid_moiety_unit_groups(
    tags: np.ndarray,
    mask: np.ndarray,
    *,
    use_tags: bool,
    split_core_tag: bool,
) -> list[np.ndarray] | None:
    """Return rigid translation groups when ``use_tags=True`` protects ``tag != 0`` moieties.

    Returns ``None`` when not in rigid-moiety mode (``use_tags=False`` or no
    masked atom carries ``tag != 0``), allowing free per-atom deformation.
    When ``use_tags=True`` and any masked atom carries ``tag != 0``, returns
    the rigid translation groups (or ``[]`` when fewer than two rigid units
    exist, signalling callers to decline the mutation instead of breaking
    intramolecular bonds).
    """
    if not use_tags:
        return None
    masked_idx = np.flatnonzero(mask)
    if masked_idx.size == 0:
        return []
    masked_tags = tags[masked_idx]
    if not bool(np.any(masked_tags != 0)):
        return None
    groups: list[np.ndarray] = []
    for t_val in np.unique(masked_tags):
        t_int = int(t_val)
        members = masked_idx[masked_tags == t_int]
        if t_int == 0 and split_core_tag:
            for idx in members:
                groups.append(np.array([int(idx)], dtype=int))
        else:
            groups.append(members)
    return groups if len(groups) >= 2 else []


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


def _prepare_mobile_target(operator, atoms, *, unwrap: bool = False):
    """Return slab, mobile arrays, and tag mask, or ``None`` if nothing matches."""
    if unwrap:
        slab, top, n_mobile = _prepare_unwrapped_mobile(operator, atoms)
    else:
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
    already_gathered: bool = False,
) -> bool:
    """True when ``mobile`` violates ``blmin`` internally."""
    if not blmin or len(mobile) < 2:
        return False
    if use_tags:
        return mobile_too_close_tagged(
            mobile,
            blmin,
            system_type=system_type,
            split_tag_zero=split_tag_zero,
            already_gathered=already_gathered,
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
    slab_checker: SlabClashChecker | None = None,
    already_gathered: bool = False,
) -> bool:
    """True when ``mobile`` violates blmin with itself or with ``slab``."""
    if _mobile_self_clashes(
        mobile,
        blmin=blmin,
        use_tags=use_tags,
        system_type=system_type,
        split_tag_zero=split_tag_zero,
        already_gathered=already_gathered,
    ):
        return True
    if not (blmin and test_dist_to_slab and len(slab) > 0):
        return False
    checker = (
        slab_checker
        if slab_checker is not None
        else _get_cached_slab_clash_checker(slab, blmin)
    )
    return bool(
        checker.is_too_close(mobile.get_atomic_numbers(), mobile.get_positions())
    )


def _component_groups(mobile, connectivity_factor, use_mic):
    components = find_connected_components(mobile, connectivity_factor, use_mic)
    return sorted(
        (np.asarray(idxs, dtype=int) for idxs in components.values() if idxs),
        key=len,
        reverse=True,
    )


def _closest_pair_gap(positions, group_a, group_b, atoms, use_mic):
    """Shortest gap between two index groups, and the atom indices of that pair."""
    index_a, index_b, dist = _closest_atom_pair_with_dist(
        positions[group_a],
        positions[group_b],
        cell=atoms.cell,
        pbc=atoms.pbc,
        use_mic=bool(use_mic),
    )
    return dist, int(group_a[index_a]), int(group_b[index_b])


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
        "connectivity_factor": resolve_op_connectivity_factor(operator),
        "system_type": operator.system_type,
        "split_tag_zero": split_zero,
    }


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
        mic, distances = find_mic_fast(flat, cell, pbc)
        return (
            mic.reshape(shape),
            distances.reshape(shape[:-1]),
        )
    return flat.reshape(shape), np.linalg.norm(flat, axis=1).reshape(shape[:-1])


def _prepare_unwrapped_mobile(
    operator: MutationOperator,
    atoms: Atoms,
    *,
    unwrap_pbc: bool = True,
    gather_tags: bool = True,
    only_when_pbc: bool = True,
) -> tuple[Atoms, Atoms, int]:
    """Split slab/mobile and return a constraint-free, PBC-unwrapped mobile copy."""
    slab, top, n_mobile = split_slab_and_mobile(atoms, operator.n_top)
    if n_mobile == 0:
        return slab, top, 0
    has_pbc = bool(np.any(top.pbc))
    if not only_when_pbc or has_pbc:
        work = top.copy()
        work.set_constraint()
        unwrap_ga_mobile_pbc(
            work,
            operator.system_type,
            gather_tags=gather_tags and (operator.use_tags or has_pbc),
            unwrap_cluster=unwrap_pbc,
        )
        return slab, work, n_mobile
    return slab, top, n_mobile


@dataclass
class _MutationContext:
    """Per-``mutate()`` validation cache avoiding repeated slab/connectivity/Atoms setup."""

    operator: MutationOperator
    slab: Atoms
    parent_mobile: Atoms
    blmin: Any
    test_dist_to_slab: bool
    use_tags: bool
    use_mic: bool
    check_connectivity: bool
    cf: NormalizedConnectivityFactor
    system_type: SystemType
    split_tag_zero: bool
    slab_checker: SlabClashChecker | None
    num: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    tags: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    cell: Any = None
    pbc: Any = None
    parent_pos: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=float)
    )
    _parent_connected: bool | None = None
    _projectable_cache: dict[bool, bool] = field(default_factory=dict)
    _req_matrix_cache: np.ndarray | None = None
    _same_moiety_cache: np.ndarray | None = None
    _bond_thresh_cache: np.ndarray | None = None
    _slab_req_cache: np.ndarray | None = None
    _top_slab_bond_cache: np.ndarray | None = None
    _top_slab_bond_axis: int | None = None

    @classmethod
    def from_operator(
        cls,
        operator: MutationOperator,
        slab: Atoms,
        parent_mobile: Atoms,
        *,
        use_mic_override: bool | None = None,
    ) -> _MutationContext:
        kw = _accept_connected_kwargs(operator, slab)
        cf = normalize_connectivity_factor(kw["connectivity_factor"])
        blmin = kw["blmin"]
        test_slab = bool(kw["test_dist_to_slab"])
        slab_checker = (
            _get_cached_slab_clash_checker(slab, blmin)
            if (blmin and test_slab and len(slab) > 0)
            else None
        )
        return cls(
            operator=operator,
            slab=slab,
            parent_mobile=parent_mobile,
            blmin=blmin,
            test_dist_to_slab=test_slab,
            use_tags=bool(kw["use_tags"]),
            use_mic=bool(kw["use_mic"])
            if use_mic_override is None
            else bool(use_mic_override),
            check_connectivity=bool(kw["check_connectivity"]),
            cf=cf,
            system_type=kw["system_type"],
            split_tag_zero=bool(kw["split_tag_zero"]),
            slab_checker=slab_checker,
            num=np.asarray(parent_mobile.get_atomic_numbers(), dtype=int),
            tags=np.asarray(parent_mobile.get_tags(), dtype=int),
            cell=parent_mobile.get_cell(),
            pbc=parent_mobile.get_pbc(),
            parent_pos=parent_mobile.get_positions(),
        )

    def req_matrix(self) -> np.ndarray:
        if self._req_matrix_cache is None:
            self._req_matrix_cache = blmin_matrix(self.num, self.blmin)
        return self._req_matrix_cache

    def same_moiety_mask(self) -> np.ndarray:
        if self._same_moiety_cache is None:
            self._same_moiety_cache = build_same_moiety_mask(
                self.tags, split_tag_zero=self.split_tag_zero
            )
        return self._same_moiety_cache

    def bond_thresh_matrix(self) -> np.ndarray:
        if self._bond_thresh_cache is None:
            z_list = [int(z) for z in self.num]
            radii = np.array([get_covalent_radius_by_z(z) for z in z_list], dtype=float)
            syms = [chemical_symbols[z] for z in z_list]
            self._bond_thresh_cache = bond_threshold_matrix(radii, syms, self.cf)
        return self._bond_thresh_cache

    def slab_req_matrix(self) -> np.ndarray | None:
        if not self.blmin or len(self.slab) == 0:
            return None
        if self._slab_req_cache is None:
            self._slab_req_cache = blmin_matrix(
                self.num, self.blmin, self.slab.get_atomic_numbers()
            )
        return self._slab_req_cache

    def top_slab_bond_thresh(self, axis: int) -> np.ndarray | None:
        if len(self.slab) == 0:
            return None
        if self._top_slab_bond_cache is not None and self._top_slab_bond_axis == axis:
            return self._top_slab_bond_cache
        top_layer_info = _get_slab_top_layer(self.slab, axis)
        if top_layer_info is None:
            return None
        _top_pos, top_syms, r_top = top_layer_info
        z_all = [int(z) for z in self.num]
        r_all = np.array([get_covalent_radius_by_z(z) for z in z_all], dtype=float)
        all_syms = [chemical_symbols[z] for z in z_all]
        self._top_slab_bond_cache = bond_threshold_cross_matrix(
            r_all, all_syms, r_top, top_syms, self.cf
        )
        self._top_slab_bond_axis = axis
        return self._top_slab_bond_cache

    def is_connected_pos(self, pos: np.ndarray) -> bool:
        """Fast array-first connectivity check using cached covalent bond matrix."""
        n = len(pos)
        if n < 2:
            return True
        d_mat = _geom_pairwise_distances(
            pos, cell=self.cell, pbc=self.pbc, use_mic=self.use_mic
        )
        adj = d_mat <= self.bond_thresh_matrix()
        visited = [False] * n
        visited[0] = True
        stack = [0]
        count = 1
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]).tolist():
                if not visited[v]:
                    visited[v] = True
                    count += 1
                    if count == n:
                        return True
                    stack.append(v)
        return count == n

    def parent_is_connected(self) -> bool:
        if self._parent_connected is None:
            self._parent_connected = self.is_connected_pos(self.parent_pos)
        return self._parent_connected

    def preserves_connectivity_pos(self, pos: np.ndarray) -> bool:
        if not self.check_connectivity:
            return True
        return self.is_connected_pos(pos) or not self.parent_is_connected()

    def self_clashes_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> bool:
        if not self.blmin or len(pos) < 2:
            return False
        if self.use_tags and not already_gathered and bool(np.any(self.pbc)):
            cand = Atoms(
                self.num, positions=pos, cell=self.cell, pbc=self.pbc, tags=self.tags
            )
            return mobile_too_close_tagged(
                cand,
                self.blmin,
                system_type=self.system_type,
                split_tag_zero=self.split_tag_zero,
                already_gathered=False,
                req_matrix=self.req_matrix(),
                same_moiety_mask=self.same_moiety_mask(),
            )
        return mobile_self_clash_arrays(
            self.num,
            pos,
            self.pbc,
            self.cell,
            self.blmin,
            req_matrix=self.req_matrix(),
            skip_mask=self.same_moiety_mask() if self.use_tags else None,
            tags=self.tags if self.use_tags else None,
            split_tag_zero=self.split_tag_zero,
        )

    def slab_clashes_pos(self, pos: np.ndarray) -> bool:
        return bool(
            self.slab_checker is not None
            and self.slab_checker.is_too_close(self.num, pos)
        )

    def mobile_clashes_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> bool:
        return self.self_clashes_pos(
            pos, already_gathered=already_gathered
        ) or self.slab_clashes_pos(pos)

    def classify_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> Literal["accepted", "slab_clash", "rejected"]:
        if self.self_clashes_pos(
            pos, already_gathered=already_gathered
        ) or not self.preserves_connectivity_pos(pos):
            return "rejected"
        return "slab_clash" if self.slab_clashes_pos(pos) else "accepted"

    def accept_pos(
        self, pos: np.ndarray, *, already_gathered: bool = False
    ) -> Atoms | None:
        if self.mobile_clashes_pos(
            pos, already_gathered=already_gathered
        ) or not self.preserves_connectivity_pos(pos):
            return None
        return Atoms(
            self.num, positions=pos, cell=self.cell, pbc=self.pbc, tags=self.tags
        )

    def apply_surface_placement(
        self,
        new_pos: np.ndarray,
        *,
        parent_pos: np.ndarray | None = None,
        movable_mask: np.ndarray | None = None,
        mode: Literal["seat", "lift", "reanchor"] = "seat",
    ) -> np.ndarray:
        """Re-anchor and seat/lift using cached projectability and blmin/bond tables."""
        if not self.operator._policy.uses_surface:
            return new_pos
        ref_pos = self.parent_pos if parent_pos is None else parent_pos
        axis = int(self.operator.surface_normal_axis)
        out = _reanchor_positions_to_slab(
            ref_pos, new_pos, self.slab, axis, movable_mask=movable_mask
        )
        if mode == "reanchor" or not (self.test_dist_to_slab and len(self.slab) > 0):
            return out
        proj = self.is_projectable(check_connectivity=False) if self.blmin else False
        slab_req = self.slab_req_matrix()
        if mode == "seat":
            return seat_positions_onto_slab(
                out,
                self.num,
                self.slab,
                self.blmin,
                connectivity_factor=self.cf,
                surface_normal_axis=axis,
                movable_mask=movable_mask,
                top_bond_thresh=self.top_slab_bond_thresh(axis),
                slab_req_matrix=slab_req,
                is_projectable=proj,
            )
        return lift_positions_clear_of_slab(
            out,
            self.num,
            self.slab,
            self.blmin,
            surface_normal_axis=axis,
            movable_mask=movable_mask,
            req_matrix=slab_req,
            is_projectable=proj,
        )

    def assemble_offspring(
        self,
        accepted_mobile: Atoms,
        *,
        center_gas: bool = False,
    ) -> Atoms:
        mutant = self.slab + accepted_mobile
        if center_gas and not self.operator._policy.uses_surface:
            mutant.center()
        if self.check_connectivity:
            mutant.info[_CONNECTIVITY_CHECKED_KEY] = True
        return mutant

    def is_projectable(self, *, check_connectivity: bool = False) -> bool:
        cached = self._projectable_cache.get(check_connectivity)
        if cached is not None:
            return cached
        res = is_blmin_projectable(
            self.num,
            self.blmin,
            slab_numbers=self.slab.get_atomic_numbers()
            if (self.test_dist_to_slab and len(self.slab) > 0)
            else None,
            check_connectivity=check_connectivity,
            connectivity_factor=self.cf,
        )
        self._projectable_cache[check_connectivity] = res
        return res


def _rescue_best_candidate(
    ctx: _MutationContext,
    failed_candidates: Sequence[tuple[bool, np.ndarray]],
    *,
    movable_mask: np.ndarray | None = None,
    max_steps: int = DEFAULT_RESCUE_MAX_STEPS,
    margin: float = DEFAULT_PROJECTION_MARGIN,
    surface_mode: Literal["seat", "lift", "none"] = "seat",
    try_fast_reconnect: bool = True,
    check_connectivity_proj: bool = True,
    already_gathered: bool = False,
    reconnect_fn: Any = None,
    project_fn: Any = None,
) -> Atoms | None:
    """Lazily rank failed trial positions and run one bounded steric/connectivity rescue."""
    if not failed_candidates:
        return None
    parent = ctx.parent_mobile
    parent_pos = parent.get_positions()
    num = parent.get_atomic_numbers()
    cell = parent.get_cell()
    pbc = parent.get_pbc()
    tags = parent.get_tags()
    slab = ctx.slab
    slab_for_score = slab if ctx.test_dist_to_slab else slab[:0]
    eff_cell = cell if ctx.use_mic else None
    eff_pbc = pbc if ctx.use_mic else None

    best_rank: tuple[int, float] | None = None
    best_pos: np.ndarray | None = None
    best_has_clash = True
    for has_clash, trial_pos in failed_candidates:
        steric = (
            _mutation_steric_score(
                trial_pos,
                num,
                slab_for_score,
                ctx.blmin,
                cell=eff_cell,
                pbc=eff_pbc,
            )
            if ctx.blmin
            else 0.0
        )
        cand = Atoms(num, positions=trial_pos, cell=cell, pbc=pbc, tags=tags)
        gap = _disconnection_gap(cand, use_mic=ctx.use_mic, connectivity_factor=ctx.cf)
        rank = (1 if has_clash else 0, float(steric + gap))
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_pos = trial_pos
            best_has_clash = bool(has_clash)

    if best_pos is None:
        return None

    axis = int(getattr(ctx.operator, "surface_normal_axis", 2))
    do_reconnect = (
        reconnect_fn if reconnect_fn is not None else _reconnect_mobile_components
    )
    do_project = (
        project_fn if project_fn is not None else project_steric_and_connectivity
    )

    if try_fast_reconnect and not best_has_clash:
        cand = Atoms(num, positions=best_pos, cell=cell, pbc=pbc, tags=tags)
        reconnected = do_reconnect(
            cand,
            use_mic=ctx.use_mic,
            connectivity_factor=ctx.cf,
            movable_mask=movable_mask,
        )
        if surface_mode == "seat" and ctx.test_dist_to_slab and len(slab) > 0:
            reconnected.set_positions(
                seat_positions_onto_slab(
                    reconnected.get_positions(),
                    num,
                    slab,
                    ctx.blmin,
                    connectivity_factor=ctx.cf,
                    surface_normal_axis=axis,
                    movable_mask=movable_mask,
                    top_bond_thresh=ctx.top_slab_bond_thresh(axis),
                    slab_req_matrix=ctx.slab_req_matrix(),
                    is_projectable=ctx.is_projectable(check_connectivity=False)
                    if ctx.blmin
                    else False,
                ),
                apply_constraint=False,
            )
        accepted = ctx.accept_pos(
            reconnected.get_positions(), already_gathered=already_gathered
        )
        if accepted is not None:
            return accepted

    if ctx.blmin and not ctx.is_projectable(check_connectivity=check_connectivity_proj):
        return None

    repaired_pos = do_project(
        best_pos,
        num,
        ctx.blmin,
        cell=cell,
        pbc=pbc,
        tags=tags,
        use_tags=ctx.use_tags,
        split_tag_zero=ctx.split_tag_zero,
        movable_mask=movable_mask,
        slab=slab if (ctx.test_dist_to_slab and len(slab) > 0) else None,
        test_dist_to_slab=ctx.test_dist_to_slab,
        use_mic=ctx.use_mic,
        check_connectivity=check_connectivity_proj,
        connectivity_factor=ctx.cf,
        surface_normal_axis=axis,
        max_steps=max_steps,
        margin=margin,
        rng=ctx.operator.rng,
    )
    if surface_mode == "seat" and ctx.test_dist_to_slab and len(slab) > 0:
        repaired_pos = seat_positions_onto_slab(
            repaired_pos,
            num,
            slab,
            ctx.blmin,
            connectivity_factor=ctx.cf,
            surface_normal_axis=axis,
            movable_mask=movable_mask,
            top_bond_thresh=ctx.top_slab_bond_thresh(axis),
            slab_req_matrix=ctx.slab_req_matrix(),
            is_projectable=ctx.is_projectable(check_connectivity=False)
            if ctx.blmin
            else False,
        )
    elif surface_mode == "lift" and ctx.operator._policy.uses_surface:
        repaired_pos = ctx.apply_surface_placement(
            repaired_pos,
            parent_pos=parent_pos,
            movable_mask=movable_mask,
            mode="lift",
        )
    if not moved_past_identity(parent_pos, repaired_pos, cell=cell, pbc=pbc):
        return None
    return ctx.accept_pos(repaired_pos, already_gathered=already_gathered)


def _try_swap_with_local_relief(
    ctx: _MutationContext,
    pos: np.ndarray,
    num: np.ndarray,
    cell: Any,
    pbc: Any,
    orig_tags: np.ndarray,
    left_indices: np.ndarray | tuple[np.ndarray, ...],
    right_indices: np.ndarray | tuple[np.ndarray, ...],
    *,
    can_local_relax: bool,
    surface_normal_axis: int = 2,
    already_gathered: bool = False,
) -> Atoms | None:
    """Accept a swapped geometry, running one bounded local relief pass on clash."""
    accepted = ctx.accept_pos(pos, already_gathered=already_gathered)
    if accepted is not None:
        return accepted
    if not (
        can_local_relax
        and ctx.mobile_clashes_pos(pos, already_gathered=already_gathered)
    ):
        return None
    swap_mask = np.zeros(len(pos), dtype=bool)
    swap_mask[left_indices] = True
    swap_mask[right_indices] = True
    relaxed_pos = project_steric_and_connectivity(
        pos,
        num,
        ctx.blmin,
        cell=cell,
        pbc=pbc,
        tags=orig_tags,
        use_tags=ctx.use_tags,
        split_tag_zero=ctx.split_tag_zero,
        movable_mask=swap_mask,
        slab=ctx.slab if (ctx.test_dist_to_slab and len(ctx.slab) > 0) else None,
        test_dist_to_slab=ctx.test_dist_to_slab,
        use_mic=ctx.use_mic,
        check_connectivity=False,
        connectivity_factor=ctx.cf,
        surface_normal_axis=surface_normal_axis,
        max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
        margin=DEFAULT_LOCAL_RELIEF_MARGIN,
        rng=ctx.operator.rng,
    )
    return ctx.accept_pos(relaxed_pos, already_gathered=already_gathered)


def lift_positions_clear_of_slab(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict | None,
    *,
    surface_normal_axis: int = 2,
    movable_mask: np.ndarray | None = None,
    margin: float = 1e-3,
    req_matrix: np.ndarray | None = None,
    is_projectable: bool | None = None,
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
    if is_projectable is None:
        is_projectable = is_blmin_projectable(mob_num, blmin, slab_numbers=slab_num)
    if not is_projectable:
        return out

    req_full = (
        req_matrix[mask]
        if req_matrix is not None
        else blmin_matrix(mob_num, blmin, slab_num)
    )
    req = req_full + float(margin)

    # Exact normal-coordinate pre-filter: slab atoms with slab_z <= min(mob_z) - max(req)
    # always have dz >= req so sqrt(req^2 - d_xy^2) - dz <= 0 and cannot induce a positive lift.
    max_req = float(np.max(req)) if req.size else 0.0
    min_mob_z = float(np.min(mob_pos[:, axis]))
    near_slab = slab_pos[:, axis] > min_mob_z - max_req
    if not bool(np.any(near_slab)):
        return out
    slab_sub = slab_pos[near_slab]
    req_sub = req[:, near_slab]

    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc_arr = np.asarray(slab.get_pbc(), dtype=bool)
    d_xy_sq = in_plane_mic_distance_sq(
        mob_pos, slab_sub, cell_arr, pbc_arr, surface_normal_axis=axis
    )

    req_sq = req_sub * req_sub
    hit = d_xy_sq < req_sq
    if not bool(np.any(hit)):
        return out
    dz = mob_pos[:, None, axis] - slab_sub[None, :, axis]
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
    top_bond_thresh: np.ndarray | None = None,
    slab_req_matrix: np.ndarray | None = None,
    is_projectable: bool | None = None,
) -> np.ndarray:
    """Seat mobile ``positions`` into contact with top slab layer while clearing ``blmin``."""
    out = np.array(positions, dtype=float, copy=True)
    if len(slab) == 0 or len(out) == 0:
        return out

    axis = int(surface_normal_axis)
    mask = (
        np.ones(len(out), dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mask)):
        return out

    top_layer_info = _get_slab_top_layer(slab, axis)
    if top_layer_info is not None:
        top_pos, top_syms, r_top = top_layer_info
        if top_bond_thresh is not None:
            b_all = top_bond_thresh
        else:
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
                    out[mask, axis] -= float(np.min(pos_drops))

    return lift_positions_clear_of_slab(
        out,
        numbers,
        slab,
        blmin,
        surface_normal_axis=axis,
        movable_mask=mask,
        margin=margin,
        req_matrix=slab_req_matrix,
        is_projectable=is_projectable,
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
    max_steps: int = DEFAULT_PROJECTION_MAX_STEPS,
    margin: float = DEFAULT_PROJECTION_MARGIN,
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

    disp_cap = (
        float(max_displacement)
        if max_displacement is not None
        else 2.5 * mean_covalent_bond_length_from_zs(num_arr)
    )
    eff_mic = bool(use_mic) and pbc is not None and bool(np.any(pbc))
    has_blmin = bool(blmin)
    req_matrix = (
        blmin_matrix(num_arr, blmin)
        if has_blmin and blmin is not None
        else np.zeros((n_mobile, n_mobile), dtype=float)
    )
    mov_idx = np.flatnonzero(mov_mask)
    axis = int(surface_normal_axis)
    pos_origin = pos.copy()
    check_slab = bool(
        has_blmin
        and blmin is not None
        and test_dist_to_slab
        and slab is not None
        and len(slab) > 0
    )
    if check_slab and slab is not None and blmin is not None:
        slab_pos = slab.get_positions()
        req_cross_mov = blmin_matrix(num_arr[mov_idx], blmin, slab.get_atomic_numbers())
        slab_pbc_axis = bool(pbc[axis]) if pbc is not None else False
        if not slab_pbc_axis and disp_cap > 0.0 and req_cross_mov.size > 0:
            max_req_cross = float(np.max(req_cross_mov))
            mob_z = pos_origin[mov_idx, axis]
            z_lo = float(np.min(mob_z)) - disp_cap - max_req_cross - 1e-6
            z_hi = float(np.max(mob_z)) + disp_cap + max_req_cross + 1e-6
            near_slab = (slab_pos[:, axis] >= z_lo) & (slab_pos[:, axis] <= z_hi)
            if bool(np.any(near_slab)):
                slab_pos = slab_pos[near_slab]
                req_cross_mov = req_cross_mov[:, near_slab]
            else:
                check_slab = False
                slab_pos = np.zeros((0, 3), dtype=float)
                req_cross_mov = np.zeros((len(mov_idx), 0), dtype=float)
    else:
        slab_pos = np.zeros((0, 3), dtype=float)
        req_cross_mov = np.zeros((len(mov_idx), 0), dtype=float)

    outward_normal = np.zeros(3, dtype=float)
    outward_normal[axis] = 1.0
    local_rng = _ensure_rng(rng)

    iu_all, ju_all = triu_indices_cached(n_mobile)
    keep_pairs = mov_mask[iu_all] | mov_mask[ju_all]
    if use_tags:
        keep_pairs = keep_pairs & (tag_arr[iu_all] != tag_arr[ju_all])
    iu_all = iu_all[keep_pairs]
    ju_all = ju_all[keep_pairs]

    steps = max(1, int(max_steps))

    def _unit_dirs(
        vecs: np.ndarray, dists: np.ndarray, *, use_outward: bool
    ) -> np.ndarray:
        dirs = np.zeros_like(vecs)
        nz = dists > 1e-12
        if np.any(nz):
            dirs[nz] = vecs[nz] / dists[nz, None]
        for idx_m in np.flatnonzero(~nz):
            dirs[idx_m] = (
                outward_normal if use_outward else _random_unit_vector(local_rng)
            )
        return dirs

    def _add_shifts(
        displacements: np.ndarray, indices: np.ndarray, shifts: np.ndarray
    ) -> None:
        if use_tags:
            for ai, s_vec in zip(indices, shifts, strict=True):
                displacements[(tag_arr == tag_arr[ai]) & mov_mask] += s_vec
        else:
            np.add.at(displacements, indices, shifts)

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
            clash = dists + 1e-12 < req
            if np.any(clash):
                moved = True
                ci, cj, cd = iu_all[clash], ju_all[clash], dists[clash]
                dirs = _unit_dirs(vecs[clash], cd, use_outward=False)
                mag = req[clash] - cd + float(margin)
                mi, mj = mov_mask[ci], mov_mask[cj]
                wi = np.where(mi & mj, 0.5, np.where(mi, 1.0, 0.0))
                wj = np.where(mi & mj, 0.5, np.where(mj, 1.0, 0.0))
                nz_i = wi > 0.0
                if np.any(nz_i):
                    _add_shifts(
                        displacements,
                        ci[nz_i],
                        -(wi[nz_i] * mag[nz_i])[:, None] * dirs[nz_i],
                    )
                nz_j = wj > 0.0
                if np.any(nz_j):
                    _add_shifts(
                        displacements,
                        cj[nz_j],
                        (wj[nz_j] * mag[nz_j])[:, None] * dirs[nz_j],
                    )

        if check_slab:
            vecs_s, dists_s = _pair_separation_vectors(
                pos[mov_idx, None, :] - slab_pos[None, :, :], cell, pbc, eff_mic
            )
            clash_s = dists_s + 1e-12 < req_cross_mov
            if np.any(clash_s):
                moved = True
                ii, jj = np.nonzero(clash_s)
                cd_s = dists_s[ii, jj]
                dirs_s = _unit_dirs(vecs_s[ii, jj], cd_s, use_outward=True)
                _add_shifts(
                    displacements,
                    mov_idx[ii],
                    (req_cross_mov[ii, jj] - cd_s + float(margin))[:, None] * dirs_s,
                )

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
            rec_pos = _reconnect_mobile_components(
                work,
                use_mic=eff_mic,
                connectivity_factor=connectivity_factor,
                movable_mask=mov_mask,
            ).get_positions()
            if not np.allclose(rec_pos, pos, rtol=0.0, atol=1e-10):
                pos = rec_pos
                _clamp_to_origin(pos)
                continue
            if not moved:
                break

    return pos
