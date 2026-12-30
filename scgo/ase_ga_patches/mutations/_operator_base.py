"""Base mutation operator, DB tag stripping, and mutant finalization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypedDict, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._slab_clash import (
    build_same_moiety_mask,
    resolve_split_tag_zero,
    unwrap_ga_mobile_pbc,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _filter_unique_tags,
    _select_target_group_tags,
    moved_past_identity,
    preserves_mobile_connectivity,
    split_slab_and_mobile,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.symmetry.operators import exact_operator_child_ok, preserve_mutant_symmetry
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.system_types.policy import (
    SystemPolicy,
    SystemType,
    get_system_policy,
    uses_surface,
)
from scgo.utils.helpers import get_composition_counts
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
    "scgo_validation_params",
    "_scgo_cached_diversity_fitness",
    "_scgo_entered_unique",
    _CONNECTIVITY_CHECKED_KEY,
)


def assert_offspring_integrity(
    child: Atoms, parent: Atoms, *, label: str = "CutAndSplicePairing"
) -> None:
    """Validate that an offspring preserves parent atom count and stoichiometry."""
    if len(child) != len(parent):
        raise SCGOValidationError(
            f"{label} produced {len(child)} atoms; expected {len(parent)} (changed atom count)."
        )
    child_counts = get_composition_counts(child.get_chemical_symbols())
    parent_counts = get_composition_counts(parent.get_chemical_symbols())
    if child_counts != parent_counts:
        raise SCGOValidationError(
            f"{label} changed stoichiometry: {dict(child_counts)} vs {dict(parent_counts)}."
        )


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


def resolve_op_connectivity_factor(
    creator: Any,
) -> ConnectivityFactorInput | NormalizedConnectivityFactor:
    """Connectivity factor stamped on a mutation operator, else the module default."""
    return getattr(creator, "connectivity_factor", CONNECTIVITY_FACTOR)


def validate_mutant_symmetry_and_connectivity(
    creator: Any,
    parent: Atoms,
    mutant: Atoms | None,
    *,
    connectivity_prechecked: bool,
    require_exact_symmetry: bool = False,
) -> Atoms | None:
    """Apply symmetry preservation, identity check, and mobile connectivity guard."""
    if mutant is None:
        return None
    pre_sym_pos = mutant.get_positions()
    mutant = preserve_mutant_symmetry(mutant, creator=creator)
    if mutant is None:
        return None
    if require_exact_symmetry and not exact_operator_child_ok(creator, mutant):
        return None

    mutant_pos = mutant.get_positions()
    if not moved_past_identity(
        parent.get_positions(),
        mutant_pos,
        cell=mutant.get_cell(),
        pbc=mutant.get_pbc(),
    ):
        return None

    symmetry_modified_pos = not np.array_equal(mutant_pos, pre_sym_pos)
    n_top = getattr(creator, "n_top", None)
    n_mobile = len(mutant) if n_top is None else int(n_top)
    if (
        n_mobile > 0
        and len(parent) == len(mutant)
        and not getattr(creator, "allow_disconnected_mobile", False)
        and (not connectivity_prechecked or symmetry_modified_pos)
    ):
        policy = getattr(creator, "_policy", None)
        if policy is not None:
            use_mic = bool(getattr(policy, "uses_surface", False))
        elif (st := getattr(creator, "system_type", None)) is not None:
            use_mic = uses_surface(st)
        else:
            use_mic = False
        parent_mob = parent[len(parent) - n_mobile :]
        mutant_mob = mutant[len(mutant) - n_mobile :]
        same_moiety: np.ndarray | None = None
        if getattr(creator, "use_tags", False):
            st_for_split = getattr(creator, "system_type", None)
            split_zero = resolve_split_tag_zero(
                bool(getattr(creator, "split_core_tag", False)),
                "gas_cluster" if st_for_split is None else st_for_split,
                getattr(creator, "target_tags", None),
            )
            same_moiety = build_same_moiety_mask(
                mutant_mob.get_tags(), split_tag_zero=split_zero
            )
        if not preserves_mobile_connectivity(
            parent_mob,
            mutant_mob,
            use_mic=use_mic,
            connectivity_factor=resolve_op_connectivity_factor(creator),
            same_moiety_mask=same_moiety,
        ):
            return None
    return mutant


class _MutationOperatorKwargs(TypedDict, total=False):
    test_dist_to_slab: bool
    use_tags: bool
    split_core_tag: bool
    target_tags: Any
    rng: Any
    verbose: bool
    surface_normal_axis: int


_ALLOWED_OPERATOR_KWARGS: frozenset[str] = frozenset(
    _MutationOperatorKwargs.__annotations__
)


class MutationOperator:
    """Shared creator setup for SCGO mutations."""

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
    verbose: bool
    rng: np.random.Generator
    allow_disconnected_mobile: bool = False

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
        self.verbose = bool(verbose)
        self.rng = _ensure_rng(rng)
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

    def _init_common(
        self,
        system_type: SystemType,
        *,
        n_top: int | None,
        blmin: Any,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        """Initialize shared operator attributes from common keyword arguments."""
        unknown = set(kwargs) - _ALLOWED_OPERATOR_KWARGS
        if unknown:
            bad = ", ".join(sorted(unknown))
            raise TypeError(
                f"{type(self).__name__}.__init__() got unexpected keyword argument(s): {bad}"
            )
        self._init_operator(
            kwargs.get("verbose", False),
            kwargs.get("rng"),
            system_type,
            n_top=n_top,
            blmin=blmin,
            test_dist_to_slab=kwargs.get("test_dist_to_slab", True),
            use_tags=kwargs.get("use_tags", False),
            split_core_tag=kwargs.get("split_core_tag", False),
            target_tags=kwargs.get("target_tags"),
            surface_normal_axis=kwargs.get("surface_normal_axis", 2),
        )

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Return a mutated copy of ``atoms``, or ``None`` if no move succeeded."""
        raise NotImplementedError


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


def _prepare_mobile_target(
    operator: MutationOperator, atoms: Atoms, *, unwrap: bool = False
) -> (
    tuple[
        Atoms,
        Atoms,
        np.ndarray,
        np.ndarray,
        Any,
        Any,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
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


def _prepare_swap_groups(
    operator: MutationOperator,
    atoms: Atoms,
    *,
    unwrap_pbc: bool,
) -> (
    tuple[
        Atoms,
        Atoms,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[np.ndarray],
        list[str],
    ]
    | None
):
    """Prepare unwrapped mobile region and chemically distinct swap groups."""
    slab, top, n_mobile = _prepare_unwrapped_mobile(
        operator,
        atoms,
        unwrap_pbc=unwrap_pbc,
        gather_tags=operator.use_tags,
        only_when_pbc=False,
    )
    if n_mobile == 0:
        return None
    orig_tags = top.get_tags()
    group_tags, unique_tags = _select_target_group_tags(
        orig_tags,
        use_tags=operator.use_tags,
        target_tags=operator.target_tags,
        split_core_tag=operator.split_core_tag,
    )
    if unique_tags is None:
        return None
    symbols = top.get_chemical_symbols()
    group_indices = [np.where(group_tags == tag)[0] for tag in unique_tags]
    group_symbols = [
        "".join(symbols[idx] for idx in indices) for indices in group_indices
    ]
    if len(np.unique(group_symbols)) <= 1:
        return None
    return slab, top, orig_tags, group_tags, unique_tags, group_indices, group_symbols


def _valid_swap_pairs(
    operator: MutationOperator,
    orig_tags: np.ndarray,
    group_indices: list[np.ndarray],
    group_symbols: list[str],
    left_pool: Sequence[int] | np.ndarray | None = None,
    right_pool: Sequence[int] | np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Return chemically distinct swap-group index pairs respecting core/ads partitions."""
    prevent_cross = bool(operator.use_tags and operator.split_core_tag)
    group_is_core = [int(orig_tags[idxs[0]]) == 0 for idxs in group_indices]
    n = len(group_indices)
    if left_pool is None or right_pool is None:
        return [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if group_symbols[i] != group_symbols[j]
            and (not prevent_cross or group_is_core[i] == group_is_core[j])
        ]
    return [
        (int(i), int(j))
        for i in left_pool
        for j in right_pool
        if int(i) != int(j)
        and group_symbols[int(i)] != group_symbols[int(j)]
        and (not prevent_cross or group_is_core[int(i)] == group_is_core[int(j)])
    ]
