"""Shared components for Genetic Algorithm implementations.

This module contains code shared by the TorchSim Genetic Algorithm and the other
SCGO drivers that reuse its building blocks (Basin Hopping, transition-state
search) to reduce duplication.
"""

from __future__ import annotations

import contextlib
import math
import typing
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths
from ase_ga.offspring_creator import OperationSelector
from ase_ga.startgenerator import StartGenerator
from ase_ga.utilities import get_all_atom_types
from numpy.random import Generator

from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    mobile_too_close_no_copy,
)
from scgo.ase_ga_patches.cutandsplicepairing import (
    CutAndSplicePairing,
    DualCutAndSplicePairing,
)
from scgo.ase_ga_patches.mutations import (
    AnisotropicRattleMutation,
    BreathingMutation,
    FlatteningMutation,
    InPlaneRotateMutation,
    InPlaneSlideMutation,
    MirrorMutation,
    PermutationMutation,
    RattleMutation,
    RotationalMutation,
    ShellSwapMutation,
)
from scgo.ase_ga_patches.mutations._common import (
    _CONNECTIVITY_CHECKED_KEY,
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_SOFT_RELIEF_MAX_STEPS,
    mobile_is_connected,
    moved_past_identity,
    preserves_mobile_connectivity,
    project_steric_and_connectivity,
    resolve_op_connectivity_factor,
)
from scgo.ase_ga_patches.population import FitnessStrategyPopulation, Population
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.detach import FragmentDetachMutation
from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths
from scgo.cluster_adsorbate.hierarchical import (
    build_hierarchical_core_fragment_cluster,
    build_hierarchical_core_fragment_cluster_batch,
)
from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
from scgo.constants import (
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
    DEFAULT_SLAB_RATTLE_STRENGTH_A,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    is_auto_sentinel,
)
from scgo.database import (
    SCGODatabaseManager,
    database_retry,
)
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.database.sync import PRESET_HPC
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization import create_initial_cluster, create_initial_cluster_batch
from scgo.initialization.atomic_radii import (
    build_blmin_from_zs,
    mean_covalent_bond_length,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import filter_by_tags, get_tag, set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import (
    create_deposited_cluster,
    create_deposited_cluster_batch,
)
from scgo.surface.partition import resolve_slab_search_partition
from scgo.symmetry.child_geometry import exact_operator_child_ok
from scgo.symmetry.operators import (
    DualSymmetricPairing,
    FragmentThenStructuralPairing,
    SymmetricCoreMutation,
    SymmetricCorePairing,
    SymmetryFragmentMutation,
    SymmetryFragmentPairing,
    SymmetryOperatorMutation,
    preserve_mutant_symmetry,
    stamp_operator_symmetry,
    stamp_pairing_symmetry,
)
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemPolicy,
    SystemType,
    get_system_policy,
    resolve_connectivity_factor,
    uses_surface,
    validate_composition_against_adsorbate,
    validate_minimum_structure,
    validate_system_type_settings,
)
from scgo.system_types.dedup_geometry import resolve_uniqueness_geometry
from scgo.utils.comparators import (
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    UniquenessSettings,
    create_geometry_comparator,
)
from scgo.utils.diversity_scorer import DiversityScorer
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    get_fitness_from_atoms,
    resolve_fitness_strategy,
)
from scgo.utils.helpers import (
    canonicalize_relaxed_for_storage,
    copy_atoms,
    extract_minima_from_database,
    normalize_atom_index,
)
from scgo.utils.logging import get_logger, log_info_v
from scgo.utils.mutation_weights import scale_weights_by_operator_credit
from scgo.utils.parallel_workers import resolve_n_jobs, validate_n_jobs
from scgo.utils.phase_logging import (
    log_phase_header,
)
from scgo.utils.rng_helpers import (
    create_child_rng,
    ensure_rng_or_create,
    get_child_rng_or_none,
)
from scgo.utils.site_counts import record_site_type
from scgo.utils.validation import (
    extract_fixatoms_indices,
    validate_in_range,
    validate_integer,
    validate_positive,
)

logger = get_logger(__name__)

_SLAB_RATTLE_MIN_SIGMA_A: float = 1e-4


@dataclass(frozen=True)
class ResolvedRunContext:
    """Shared fields resolved once at the start of a BH/GA run."""

    system_type: SystemType
    policy: SystemPolicy
    connectivity_factor: NormalizedConnectivityFactor
    fitness_strategy: FitnessStrategy


def validate_and_resolve_run_context(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    fitness_strategy: str | FitnessStrategy | None = None,
) -> ResolvedRunContext:
    """Validate system settings and resolve policy, connectivity, and fitness."""
    validate_system_type_settings(
        system_type=system_type, surface_config=surface_config
    )
    resolved_cf = resolve_connectivity_factor(
        connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        surface_config=surface_config,
    )
    policy = get_system_policy(system_type)
    strategy_arg = str(fitness_strategy) if fitness_strategy is not None else None
    resolved_fitness = FitnessStrategy(
        resolve_fitness_strategy(strategy_arg, allow_none=False)
    )
    return ResolvedRunContext(
        system_type=system_type,
        policy=policy,
        connectivity_factor=resolved_cf,
        fitness_strategy=resolved_fitness,
    )


def collect_run_minima(
    da: typing.Any,
    *,
    run_id: str | None = None,
    ga_eligible_default: bool = True,
    operation_name: str | None = None,
) -> list[tuple[float, Atoms]]:
    """Load relaxed candidates, filter by ``run_id`` / ``ga_eligible``, return minima.

    GA uses ``ga_eligible_default=False``; BH/simple use ``True`` for legacy rows.
    """
    kwargs: dict[str, typing.Any] = {"config": PRESET_HPC}
    if operation_name is not None:
        kwargs["operation_name"] = operation_name

    candidates = database_retry(da.get_all_relaxed_candidates, **kwargs)
    if run_id is not None:
        candidates = filter_by_tags(candidates, run_id=run_id)
    candidates = [
        c
        for c in candidates
        if bool(get_tag(c, "ga_eligible", default=ga_eligible_default))
    ]
    return extract_minima_from_database(candidates)


def _restore_frozen_core_frame(
    atoms: Atoms,
    *,
    n_slab: int,
    reference_core_positions: np.ndarray | None,
    surface_mode: bool,
) -> None:
    """Restore bit-identical frozen nanoparticle core positions (undoing gas centering or crossover drift)."""
    if reference_core_positions is None or len(reference_core_positions) == 0:
        return
    n_core = len(reference_core_positions)
    i0, i1 = int(n_slab), int(n_slab) + n_core
    if i1 > len(atoms):
        return
    pos = atoms.get_positions().copy()
    if not surface_mode:
        shift = np.mean(reference_core_positions, axis=0) - np.mean(pos[i0:i1], axis=0)
        pos += shift
    pos[i0:i1] = reference_core_positions
    atoms.set_positions(pos)


def _extract_cached_forces(atoms: Atoms) -> np.ndarray | None:
    """Return cached forces from ``atoms.calc.results`` or ``atoms.arrays`` if present."""
    if atoms.calc is not None:
        calc_results = getattr(atoms.calc, "results", None)
        if isinstance(calc_results, dict) and "forces" in calc_results:
            val = calc_results["forces"]
            if val is not None:
                return np.asarray(val, dtype=float).copy()
    if "forces" in atoms.arrays:
        return np.asarray(atoms.arrays["forces"], dtype=float).copy()
    return None


def bootstrap_unrelaxed_seed_candidate(
    da: typing.Any,
    atoms: Atoms,
    *,
    db_preexisted: bool,
    run_id: str | None = None,
) -> Atoms:
    """Load or insert the initial unrelaxed seed candidate for single-trajectory GO."""
    candidate: Atoms | None = None
    if not db_preexisted:
        with contextlib.suppress(ValueError):
            candidate = database_retry(
                da.get_an_unrelaxed_candidate,
                config=PRESET_HPC,
            )
    if candidate is None:
        seed = copy_atoms(atoms)
        seed.calc = None
        seed.info.setdefault("key_value_pairs", {})
        seed.info.setdefault("data", {})
        if run_id is not None:
            set_tags(seed, run_id=run_id)
        database_retry(
            lambda: da.add_unrelaxed_candidate(seed, description="initial: seed"),
            config=PRESET_HPC,
        )
        seed_confid = int(seed.info["confid"])
        candidate = database_retry(
            lambda: da.get_atoms(seed_confid),
            config=PRESET_HPC,
        )
        candidate.info["confid"] = seed_confid
        candidate.info.setdefault("data", {})
    return candidate


def resolve_run_uniqueness_comparator(
    *,
    system_type: SystemType,
    n_atoms: int,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: AdsorbateDefinition | None,
    comparator_tol: float,
    comparator_pair_cor_max: float | str | None,
    comparator_component_weights: dict[str, float] | None,
    comparator_cross_weight: float,
    comparator_n_top: int | None,
    effective_n_top: int,
    mic: bool,
    symbols: Sequence[str] | None = None,
) -> tuple[
    PureInteratomicDistanceComparator, UniquenessSettings, ComparatorBlocks | None
]:
    """Build the uniqueness comparator shared by BH and GA.

    ``comparator_n_top`` selects the legacy trailing-window path; otherwise
    type-aware role blocks come from ``resolve_uniqueness_geometry``.
    """
    user_geometry = UniquenessSettings(
        comparator_tol=comparator_tol,
        comparator_pair_cor_max=comparator_pair_cor_max,
        component_weights=comparator_component_weights,
        cross_weight=comparator_cross_weight,
    )
    if comparator_n_top is None:
        resolved_geo = resolve_uniqueness_geometry(
            system_type=system_type,
            n_atoms=n_atoms,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
            settings=user_geometry,
            symbols=symbols,
        )
        return (
            resolved_geo.build_comparator(n_top=effective_n_top, mic=mic),
            resolved_geo.settings,
            resolved_geo.blocks,
        )
    comparator = create_geometry_comparator(
        n_top=effective_n_top,
        mic=mic,
        settings=user_geometry,
        symbols=symbols,
    )
    resolved_legacy = UniquenessSettings(
        comparator_tol=user_geometry.comparator_tol,
        comparator_pair_cor_max=comparator.pair_cor_max,
        component_weights=user_geometry.component_weights,
        cross_weight=user_geometry.cross_weight,
    )
    return comparator, resolved_legacy, None


def _copy_adsorbate_fragment_template(
    fragment_template: AdsorbateFragmentInput | None,
) -> AdsorbateFragmentInput | None:
    """Clone an adsorbate fragment template without duplicating the caller state."""
    if isinstance(fragment_template, (list, tuple)):
        return [copy_atoms(frag) for frag in fragment_template]
    if fragment_template is not None:
        return copy_atoms(fragment_template)
    return None


def _require_fragment_lengths(
    adsorbate_definition: AdsorbateDefinition, n_ads: int
) -> list[int]:
    """Parse fragment lengths and require they sum to ``n_ads`` when adsorbate atoms exist."""
    if n_ads == 0:
        return []
    fragment_lengths = parse_positive_fragment_lengths(
        adsorbate_definition.effective_fragment_lengths
    )
    if sum(fragment_lengths) != n_ads:
        raise SCGOValidationError(
            "adsorbate_fragment_lengths sum "
            f"({sum(fragment_lengths)}) does not match adsorbate atom count "
            f"({n_ads})"
        )
    return fragment_lengths


def slab_ga_metadata_extras(
    surface_config: SurfaceSystemConfig | None, n_slab: int, system_type: SystemType
) -> dict[str, int | str | list[str]]:
    """Extra tags for slab+adsorbate GA (atom order: slab indices 0..n_slab-1)."""
    metadata: dict[str, int | str | list[str]] = {"system_type": system_type}
    if uses_surface(system_type) and surface_config is not None and n_slab > 0:
        metadata["n_slab_atoms"] = n_slab
        metadata["slab_chemical_symbols_json"] = list(
            surface_config.slab.get_chemical_symbols()
        )
        if get_system_policy(system_type).slab_is_search_target:
            part = resolve_slab_search_partition(surface_config)
            metadata["n_fixed_slab_atoms"] = part.n_fixed
            metadata["n_mobile_slab_atoms"] = part.n_mobile_slab
    return metadata


def adsorbate_partition_metadata(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
) -> dict[str, int | str | list[str] | list[int]]:
    """Store core vs adsorbate mobile prefix for has_adsorbate system types (GA DB round-trip)."""
    if not get_system_policy(system_type).has_adsorbate:
        return {}
    if adsorbate_definition is None:
        return {}
    core_list, ads_list = validate_composition_against_adsorbate(
        composition, adsorbate_definition, context="adsorbate_partition_metadata"
    )
    n_core = len(core_list)
    n_ads = len(ads_list)
    fragment_lengths = _require_fragment_lengths(adsorbate_definition, n_ads)
    return {
        "n_core_atoms": n_core,
        "n_adsorbate_fragment_atoms": n_ads,
        "n_adsorbate_fragments": len(fragment_lengths),
        "core_chemical_symbols_json": list(core_list),
        "adsorbate_fragment_chemical_symbols_json": list(ads_list),
        "adsorbate_fragment_lengths_json": list(fragment_lengths),
    }


def ga_run_metadata_extras(
    surface_config: SurfaceSystemConfig | None,
    n_slab: int,
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None = None,
    fix_atoms_indices: list[int] | None = None,
    fix_bond_lengths_pairs: list[list[int]] | None = None,
) -> dict[str, int | str | list[str] | list[int] | list[list[int]]]:
    """Slab + optional core/adsorbate mobile partition for GA written structures.

    When ``fix_atoms_indices`` / ``fix_bond_lengths_pairs`` are provided (the
    relaxation-time constraint index lists), they are persisted as JSON-encoded
    tags so the constraint state can be rebuilt on load even when a consumer
    relies on the metadata backstop rather than the native DB constraint
    round-trip.
    """
    out: dict[str, int | str | list[str] | list[int] | list[list[int]]] = {
        **slab_ga_metadata_extras(surface_config, n_slab, system_type),
        **adsorbate_partition_metadata(system_type, composition, adsorbate_definition),
    }
    if fix_atoms_indices is not None:
        out["fix_atoms_indices_json"] = [int(i) for i in fix_atoms_indices]
    if fix_bond_lengths_pairs is not None:
        out["fix_bond_lengths_pairs_json"] = [
            [int(a), int(b)] for a, b in fix_bond_lengths_pairs
        ]
    return out


def extract_constraint_index_lists(atoms: Atoms) -> dict[str, typing.Any]:
    """Extract FixAtoms indices and FixBondLengths pairs for DB round-trip.

    Covers both constraint families (similar to
    ``collect_ase_fixatoms_indices`` in ``torchsim_helpers``).

    Returns a JSON-serializable dict with:
      - ``fix_atoms_indices``: sorted unique positive indices fixed by any
        ``FixAtoms`` constraint (negative indices normalized via
        ``normalize_atom_index``; out-of-range indices raise
        :exc:`~scgo.exceptions.SCGOValidationError`).
      - ``fix_bond_lengths_pairs``: list of ``[i, j]`` pairs (each sorted,
        negatives normalized) from every ``FixBondLengths`` constraint.

    Empty lists are returned when ``atoms`` carries no matching constraints.
    """
    n = len(atoms)
    if n == 0:
        return {"fix_atoms_indices": [], "fix_bond_lengths_pairs": []}
    fix_atoms = extract_fixatoms_indices(atoms)
    seen_pairs: set[tuple[int, int]] = set()
    bond_pairs: list[list[int]] = []
    for c in atoms.constraints:
        if isinstance(c, ASEFixBondLengths):
            for a, b in c.pairs:
                aa = normalize_atom_index(int(a), n, context="FixBondLengths")
                bb = normalize_atom_index(int(b), n, context="FixBondLengths")
                pair = (min(aa, bb), max(aa, bb))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    bond_pairs.append([pair[0], pair[1]])
    return {
        "fix_atoms_indices": sorted(fix_atoms),
        "fix_bond_lengths_pairs": bond_pairs,
    }


def _ordered_ase_constraints(constraints: list) -> list:
    """Order FixAtoms before FixBondLengths (ASE extxyz move_mask-safe)."""
    fix_atoms = [c for c in constraints if isinstance(c, ASEFixAtoms)]
    fix_bonds = [c for c in constraints if isinstance(c, ASEFixBondLengths)]
    others = [
        c for c in constraints if not isinstance(c, (ASEFixAtoms, ASEFixBondLengths))
    ]
    return [*fix_atoms, *fix_bonds, *others]


def reconstruct_constraints_from_index_lists(
    atoms: Atoms,
    *,
    fix_atoms_indices: list[int] | None = None,
    fix_bond_lengths_pairs: list[list[int]] | None = None,
) -> bool:
    """Reattach FixAtoms / FixBondLengths on *atoms* when missing (additive).

    Rebuilds each constraint type only if the loaded ``Atoms`` does not already
    carry one of that type, so an existing (e.g. native round-tripped)
    constraint is never overwritten or duplicated.

    ``FixBondLengths`` is rebuilt from the stored pairs; ASE recomputes the
    target bond lengths from the loaded (relaxed) positions, which is correct
    for downstream reuse (e.g. TS NEB setups). Resulting constraints are
    ordered FixAtoms then FixBondLengths. Returns ``True`` when any constraint
    was (re)built or reordered.
    """
    existing = list(atoms.constraints)
    has_fix_atoms = any(isinstance(c, ASEFixAtoms) for c in existing)
    has_fix_bonds = any(isinstance(c, ASEFixBondLengths) for c in existing)
    new: list = list(existing)
    added = False
    if fix_atoms_indices and not has_fix_atoms:
        new.append(ASEFixAtoms(indices=list(fix_atoms_indices)))
        added = True
    if fix_bond_lengths_pairs and not has_fix_bonds:
        pairs = [tuple(int(x) for x in p) for p in fix_bond_lengths_pairs]
        new.append(ASEFixBondLengths(pairs))
        added = True
    ordered = _ordered_ase_constraints(new)
    order_changed = [type(c) for c in ordered] != [type(c) for c in existing]
    if added or order_changed:
        atoms.set_constraint(ordered)
        return True
    return False


def validate_structure_for_ga_storage(
    atoms: Atoms,
    *,
    surface_mode: bool,
    n_slab: int,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy | None = None,
    preserve_frame: bool = False,
) -> str | None:
    """Validate ``atoms`` in the GA database storage frame.

    Applies :func:`~scgo.utils.helpers.canonicalize_relaxed_for_storage` and then
    :func:`~scgo.system_types.validate_minimum_structure` with
    ``rewrite_point_group=False`` so stored energy stays consistent with
    coordinates. Returns ``None`` when the structure is eligible for GA
    evolution; otherwise the validation error message.

    ``n_slab`` is the full slab prefix used for canonicalization, symbol
    matching, and adsorbate tag partition. For slab-as-search-target systems
    set ``validation.n_slab_deposit`` to the frozen prefix so
    deposit/connectivity sees the search-mobile region (top layers + adsorbate).

    All TorchSim GA code paths that assign ``ga_eligible`` after relaxation
    (or before initial unrelaxed insert) must use this helper so pre- and
    post-relax checks see the same canonical frame.
    """
    try:
        canonicalize_relaxed_for_storage(
            atoms,
            surface_mode=surface_mode,
            n_slab=n_slab,
            preserve_frame=preserve_frame,
        )
        validate_minimum_structure(
            atoms,
            system_type=system_type,
            surface_config=surface_config,
            n_slab=n_slab if surface_mode else None,
            adsorbate_definition=adsorbate_definition,
            validation=validation,
            rewrite_point_group=False,
        )
    except (ValueError, SCGOValidationError) as exc:
        return str(exc)
    return None


def core_adsorbate_partition_counts(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    allow_empty_core: bool = False,
) -> tuple[int, int] | None:
    """(n_core, n_ads) for the mobile region, or None if not a two-block adsorbate run.

    When ``allow_empty_core`` is True (TS empty-core adsorbates), only the
    adsorbate block must be nonempty.
    """
    if not get_system_policy(system_type).has_adsorbate or adsorbate_definition is None:
        return None
    core_list, ads_list = validate_composition_against_adsorbate(
        composition,
        adsorbate_definition,
        context="core_adsorbate_partition_counts",
    )
    if len(ads_list) == 0:
        return None
    if len(core_list) == 0 and not allow_empty_core:
        return None
    return (len(core_list), len(ads_list))


def core_adsorbate_partition_details(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    allow_empty_core: bool = False,
) -> tuple[int, list[int]] | None:
    """Mobile partition details as ``(n_core, ads_fragment_lengths)``."""
    counts = core_adsorbate_partition_counts(
        system_type,
        composition,
        adsorbate_definition,
        allow_empty_core=allow_empty_core,
    )
    if counts is None or adsorbate_definition is None:
        return None
    n_core, n_ads = counts
    lengths = _require_fragment_lengths(adsorbate_definition, n_ads)
    return (n_core, lengths)


def resolve_neb_mobile_dims(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
) -> tuple[int | None, int | None, list[int] | None]:
    """Raise-style NEB block dims: ``(n_core, n_ads, fragment_lengths)``.

    Empty-core adsorbates are allowed (``n_core=0``). Bare surface or missing
    definition returns ``(None, None, None)``. Invalid definitions raise.
    """
    if not get_system_policy(system_type).has_adsorbate or adsorbate_definition is None:
        return None, None, None
    core_list, ads_list = validate_composition_against_adsorbate(
        composition,
        adsorbate_definition,
        context="resolve_neb_mobile_dims",
    )
    if len(ads_list) == 0:
        return None, None, None
    n_core, n_ads = len(core_list), len(ads_list)
    frag_lengths = _require_fragment_lengths(adsorbate_definition, n_ads)
    return n_core, n_ads, frag_lengths


def apply_mobile_core_ads_tags(
    atoms: Atoms, n_slab: int, n_core: int, ads_fragment_lengths: list[int]
) -> None:
    """Tag mobile atoms: core=0; adsorbate fragments get tags 1..N."""
    if n_slab < 0 or n_core < 0:
        raise SCGOValidationError(
            f"apply_mobile_core_ads_tags: n_slab={n_slab} and n_core={n_core} "
            "must be non-negative"
        )
    lengths = (
        parse_positive_fragment_lengths(ads_fragment_lengths)
        if ads_fragment_lengths
        else []
    )
    n = len(atoms)
    n_ads = sum(lengths)
    if n_slab + n_core + n_ads != n:
        raise SCGOValidationError(
            f"apply_mobile_core_ads_tags: len(atoms)={n}, n_slab={n_slab}, "
            f"n_core={n_core}, n_ads={n_ads} (must sum to len)"
        )
    tags: np.ndarray = np.zeros(n, dtype=int)
    offset = n_slab + n_core
    for frag_idx, frag_len in enumerate(lengths):
        next_offset = offset + frag_len
        tags[offset:next_offset] = frag_idx + 1
        offset = next_offset
    atoms.set_tags(tags)


def maybe_apply_mobile_core_ads_tags(
    atoms: Atoms,
    n_slab: int,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    system_type: SystemType,
) -> None:
    part = core_adsorbate_partition_details(
        system_type,
        composition,
        adsorbate_definition,
        allow_empty_core=get_system_policy(system_type).has_adsorbate,
    )
    if part is None:
        return
    n_core, ads_fragment_lengths = part
    apply_mobile_core_ads_tags(atoms, n_slab, n_core, ads_fragment_lengths)


def validate_ga_common_params(
    niter: int,
    population_size: int,
    n_jobs_population_init: int,
    calculator: typing.Any,
    mutation_probability: float,
    offspring_fraction: float,
    vacuum: float,
    fmax: float | None = None,
) -> None:
    """Validate parameters shared by GA and GA TorchSim implementations."""
    validate_integer("niter", niter)
    validate_positive("niter", niter, strict=True)
    validate_integer("population_size", population_size)
    validate_positive("population_size", population_size, strict=True)
    validate_n_jobs(n_jobs_population_init, "n_jobs_population_init")
    if calculator is None:
        raise SCGOValidationError("calculator is required for genetic algorithm")
    if fmax is not None:
        validate_positive("fmax", fmax, strict=True)
    validate_in_range("mutation_probability", mutation_probability, 0.0, 1.0)
    validate_in_range("offspring_fraction", offspring_fraction, 0.0, 1.0)
    validate_positive("offspring_fraction", offspring_fraction, strict=True)
    validate_positive("vacuum", vacuum, strict=True)


class ClusterStartGenerator(StartGenerator):
    """StartGenerator creating initial clusters.

    Uses :func:`scgo.initialization.create_initial_cluster_batch` to produce
    starting candidates. When population_size is provided, pre-generates the
    entire population up front.

    For ``gas_cluster_adsorbate``, ``adsorbate_definition`` and
    ``adsorbate_fragment_template`` are required (``cluster_adsorbate_config`` is
    optional); candidates come from
    :func:`scgo.cluster_adsorbate.hierarchical.build_hierarchical_core_fragment_cluster`
    (same as surface hierarchical seeds without a slab). Plain ``gas_cluster`` must
    not pass these keyword arguments.
    """

    def __init__(
        self,
        composition: list[str],
        vacuum: float,
        rng: np.random.Generator | None = None,
        calculator: Calculator | None = None,
        population_size: int | None = None,
        mode: str = "smart",
        previous_search_glob: str = DEFAULT_DB_GLOB,
        n_jobs: int | None = None,
        *,
        system_type: SystemType = "gas_cluster",
        adsorbate_definition: AdsorbateDefinition | None = None,
        adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
        max_hierarchical_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
        verbosity: int = 1,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        fixed_core: Atoms | None = None,
        sites_per_core: int = 1,
    ) -> None:
        """Initialize ClusterStartGenerator.

        Args:
            composition: List of atomic symbols defining the cluster.
            vacuum: Amount of vacuum to add around the cluster.
            rng: Optional numpy random number generator for reproducibility.
            calculator: Optional calculator to assign to generated atoms.
            population_size: Optional total population size. If provided, pre-generates
                the entire population up front. If None, generates on demand.
            mode: Initialization mode. Default "smart".
            previous_search_glob: Glob pattern used to find prior databases for
                seed-based initialization. Defaults to ``DEFAULT_DB_GLOB``.
            n_jobs: Number of parallel workers for batch initialization.
                ``None`` uses the project default (single worker; opt in with
                -1/-2 for parallelism). Special values: -1 (all CPUs),
                -2 (all except one). Only used when population_size is provided.
            system_type: ``gas_cluster`` or ``gas_cluster_adsorbate``; used to reject
                spurious adsorbate kwargs for plain gas clusters.
            adsorbate_definition: Required for hierarchical gas seeds; optional for
                monolithic (validated at runner; still used for metadata in GA).
            adsorbate_fragment_template: Fragment geometry for the hierarchical
                layout; required for ``system_type=gas_cluster_adsorbate``.
            cluster_adsorbate_config: Optional placement/validation for the fragment.
            max_hierarchical_attempts: Max inner tries in hierarchical core+fragment
                build (per candidate).
        """
        st_pol = get_system_policy(system_type)
        if st_pol.uses_surface:
            raise SCGOValidationError(
                "ClusterStartGenerator is for gas-phase runs only"
            )
        if not st_pol.has_adsorbate and (
            adsorbate_definition is not None
            or adsorbate_fragment_template is not None
            or cluster_adsorbate_config is not None
        ):
            raise SCGOValidationError(
                "adsorbate_definition, adsorbate_fragment_template, and "
                "cluster_adsorbate_config are only valid for system_type=gas_cluster_adsorbate"
            )
        if (
            adsorbate_fragment_template is not None
            or cluster_adsorbate_config is not None
        ) and adsorbate_definition is None:
            raise SCGOValidationError(
                "adsorbate_fragment_template and cluster_adsorbate_config require "
                "adsorbate_definition"
            )
        if st_pol.has_adsorbate and adsorbate_definition is None:
            raise SCGOValidationError(
                "adsorbate_definition is required in ClusterStartGenerator for "
                "system_type=gas_cluster_adsorbate"
            )

        self.rng: Generator = ensure_rng_or_create(rng)
        self.composition: list[str] = composition
        self.vacuum: float = vacuum
        self.calculator: Calculator | None = calculator
        self.population_size: int | None = population_size
        self.mode: str = mode
        self.previous_search_glob: str = previous_search_glob
        self.n_jobs: int = resolve_n_jobs(n_jobs)
        self.system_type: SystemType = system_type
        self.adsorbate_definition = adsorbate_definition
        self.adsorbate_fragment_template = _copy_adsorbate_fragment_template(
            adsorbate_fragment_template
        )
        self.cluster_adsorbate_config = cluster_adsorbate_config
        self.max_hierarchical_attempts: int = max_hierarchical_attempts
        self._hierarchical: bool = bool(adsorbate_definition is not None)
        self.verbosity: int = verbosity
        self.target_point_group = target_point_group
        self.symmetry_tol = float(symmetry_tol)
        self.symmetry_rmsd_max = float(symmetry_rmsd_max)
        self.fixed_core: Atoms | None = (
            copy_atoms(fixed_core) if fixed_core is not None else None
        )
        self.sites_per_core: int = max(1, int(sites_per_core))
        self._batch_site_type_counts: dict[str, int] = {
            "vertex": 0,
            "edge": 0,
            "facet": 0,
        }
        if st_pol.has_adsorbate and self.adsorbate_fragment_template is None:
            raise SCGOValidationError(
                "adsorbate_fragment_template is required for hierarchical "
                "gas_cluster_adsorbate initialization."
            )
        self._candidate_count = 0
        self._candidate_batch: list[Atoms] | None = None

        if population_size is not None:
            log_phase_header(
                logger,
                "Population initialization",
                verbosity=verbosity,
            )
            if self._hierarchical and adsorbate_definition is not None:
                self._candidate_batch = build_hierarchical_core_fragment_cluster_batch(
                    adsorbate_definition,
                    self.rng,
                    self.previous_search_glob,
                    self.adsorbate_fragment_template,
                    self.cluster_adsorbate_config,
                    cluster_init_vacuum=self.vacuum,
                    init_mode=self.mode,
                    n_structures=population_size,
                    max_placement_attempts=self.max_hierarchical_attempts,
                    batch_site_counts=self._batch_site_type_counts,
                    n_jobs=self.n_jobs,
                    verbosity=verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                    fixed_core=self.fixed_core,
                    sites_per_core=self.sites_per_core,
                )
            else:
                self._candidate_batch = create_initial_cluster_batch(
                    composition=composition,
                    n_structures=population_size,
                    rng=self.rng,
                    vacuum=vacuum,
                    previous_search_glob=previous_search_glob,
                    mode=mode,
                    n_jobs=self.n_jobs,
                    verbosity=verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                )

    def get_new_candidate(self) -> Atoms:
        """Generate a single new, random cluster candidate.

        If population_size was provided, serves candidates from pre-generated batch.
        Otherwise, generates structures on-demand.
        """
        atoms: Atoms | None = None
        if self._candidate_batch is not None and self._candidate_count < len(
            self._candidate_batch
        ):
            atoms = self._candidate_batch[self._candidate_count]
            self._candidate_count += 1

        if atoms is None:
            if self._hierarchical and self.adsorbate_definition is not None:
                atoms = build_hierarchical_core_fragment_cluster(
                    self.adsorbate_definition,
                    self.rng,
                    self.previous_search_glob,
                    self.adsorbate_fragment_template,
                    self.cluster_adsorbate_config,
                    cluster_init_vacuum=self.vacuum,
                    init_mode=self.mode,
                    max_placement_attempts=self.max_hierarchical_attempts,
                    batch_site_counts=self._batch_site_type_counts,
                    verbosity=self.verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                    fixed_core=self.fixed_core,
                )
                if atoms is None:
                    raise SCGORuntimeError(
                        "ClusterStartGenerator: hierarchical gas seed could not be placed; "
                        "increase max_hierarchical_attempts or relax ClusterAdsorbateConfig."
                    )
                site_type = get_tag(atoms, "adsorbate_site_type")
                record_site_type(self._batch_site_type_counts, site_type)
            else:
                atoms = create_initial_cluster(
                    self.composition,
                    vacuum=self.vacuum,
                    rng=self.rng,
                    previous_search_glob=self.previous_search_glob,
                    mode=self.mode,
                    verbosity=self.verbosity,
                    target_point_group=self.target_point_group,
                    symmetry_tol=self.symmetry_tol,
                    symmetry_rmsd_max=self.symmetry_rmsd_max,
                )

        if atoms is None:
            raise SCGORuntimeError(
                "StartGenerator failed to produce a valid Atoms object"
            )
        if self.calculator is not None:
            atoms.calc = self.calculator
        return atoms


class SurfaceClusterStartGenerator(StartGenerator):
    """StartGenerator for slab + adsorbate cluster using :mod:`scgo.surface.deposition`."""

    def __init__(
        self,
        composition: list[str],
        slab: Atoms,
        surface_config: SurfaceSystemConfig,
        blmin: dict,
        rng: np.random.Generator | None = None,
        calculator: Calculator | None = None,
        population_size: int | None = None,
        previous_search_glob: str = DEFAULT_DB_GLOB,
        n_jobs: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
        adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
        verbosity: int = 1,
        target_point_group: str | None = None,
        symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
        symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
        fixed_deposited_core: Atoms | None = None,
        sites_per_core: int = 1,
    ) -> None:
        self.rng: Generator = ensure_rng_or_create(rng)
        self.composition = composition
        self.slab = copy_atoms(slab)
        self.surface_config = surface_config
        self.blmin = blmin
        self.calculator = calculator
        self.population_size = population_size
        self.previous_search_glob = previous_search_glob
        self.n_jobs = resolve_n_jobs(n_jobs)
        self.adsorbate_definition = adsorbate_definition
        self.adsorbate_fragment_template = _copy_adsorbate_fragment_template(
            adsorbate_fragment_template
        )
        self.cluster_adsorbate_config = cluster_adsorbate_config
        self.verbosity: int = verbosity
        self.target_point_group = target_point_group
        self.symmetry_tol = float(symmetry_tol)
        self.symmetry_rmsd_max = float(symmetry_rmsd_max)
        self.fixed_deposited_core: Atoms | None = (
            copy_atoms(fixed_deposited_core)
            if fixed_deposited_core is not None
            else None
        )
        self.sites_per_core: int = max(1, int(sites_per_core))
        self._batch_site_type_counts: dict[str, int] = {
            "vertex": 0,
            "edge": 0,
            "facet": 0,
        }
        self._candidate_count = 0
        self._candidate_batch: list[Atoms] | None = None

        if population_size is not None:
            log_phase_header(
                logger,
                "Population initialization",
                verbosity=verbosity,
            )
            self._candidate_batch = create_deposited_cluster_batch(
                composition=composition,
                slab=self.slab,
                blmin=blmin,
                n_structures=population_size,
                rng=self.rng,
                config=surface_config,
                previous_search_glob=previous_search_glob,
                n_jobs=self.n_jobs,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_template=self.adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                batch_site_counts=self._batch_site_type_counts,
                verbosity=verbosity,
                target_point_group=self.target_point_group,
                symmetry_tol=self.symmetry_tol,
                symmetry_rmsd_max=self.symmetry_rmsd_max,
                fixed_deposited_core=self.fixed_deposited_core,
                sites_per_core=self.sites_per_core,
            )

    def get_new_candidate(self) -> Atoms:
        atoms = None
        if self._candidate_batch is not None and self._candidate_count < len(
            self._candidate_batch
        ):
            atoms = self._candidate_batch[self._candidate_count]
            self._candidate_count += 1

        if atoms is None:
            atoms = create_deposited_cluster(
                self.composition,
                self.slab,
                self.blmin,
                self.rng,
                self.surface_config,
                previous_search_glob=self.previous_search_glob,
                adsorbate_definition=self.adsorbate_definition,
                adsorbate_fragment_template=self.adsorbate_fragment_template,
                cluster_adsorbate_config=self.cluster_adsorbate_config,
                batch_site_counts=self._batch_site_type_counts,
                verbosity=self.verbosity,
                target_point_group=self.target_point_group,
                symmetry_tol=self.symmetry_tol,
                symmetry_rmsd_max=self.symmetry_rmsd_max,
                fixed_deposited_core=self.fixed_deposited_core,
            )
            if atoms is None:
                raise SCGORuntimeError(
                    "SurfaceClusterStartGenerator could not place a valid structure; "
                    "increase max_placement_attempts or height range."
                )
            site_type = get_tag(atoms, "adsorbate_site_type")
            record_site_type(self._batch_site_type_counts, site_type)

        if self.calculator is not None:
            atoms.calc = self.calculator
        return atoms


def rattle_mobile_slab_positions(
    slab: Atoms,
    *,
    n_fixed: int,
    rattle_strength: float,
    rng: Generator,
    blmin: dict | None = None,
    check_connectivity: bool = False,
) -> Atoms:
    """Rattle mobile top-layer slab atoms with nearest-neighbor scaling + steric projection."""
    atoms = copy_atoms(slab)
    n_total = len(atoms)
    if n_fixed < 0 or n_fixed >= n_total or rattle_strength <= 0.0:
        return atoms
    base_pos = atoms.get_positions()
    nums = atoms.get_atomic_numbers()
    eff_blmin = (
        blmin
        if blmin is not None
        else build_blmin_from_zs(nums, ratio=BLMIN_RATIO_DEFAULT)
    )
    use_mic = bool(np.any(atoms.pbc))

    from scgo.utils.geometry_math import pairwise_distances as _pw_dist

    mob_pos = base_pos[n_fixed:]
    d_mat = _pw_dist(mob_pos, base_pos, cell=atoms.cell, pbc=atoms.pbc, use_mic=use_mic)
    d_mat_masked = np.where(d_mat > 1e-6, d_mat, np.inf)
    finite_nn = d_mat_masked[np.isfinite(d_mat_masked)]
    d_nn = float(np.median(np.min(d_mat_masked, axis=1))) if finite_nn.size else 2.5
    mean_blmin = float(np.mean(list(eff_blmin.values()))) if eff_blmin else 1.5
    sigma = min(
        float(rattle_strength), 0.15 * d_nn, 0.35 * max(0.05, d_nn - mean_blmin)
    )

    pos = base_pos.copy()
    pos[n_fixed:] += rng.normal(
        0.0, max(sigma, _SLAB_RATTLE_MIN_SIGMA_A), size=mob_pos.shape
    )
    fixed_slab = slab[:n_fixed] if n_fixed > 0 else None
    projected_mob = project_steric_and_connectivity(
        pos[n_fixed:],
        nums[n_fixed:],
        eff_blmin,
        cell=atoms.cell,
        pbc=atoms.pbc,
        slab=fixed_slab,
        test_dist_to_slab=n_fixed > 0,
        use_mic=use_mic,
        check_connectivity=check_connectivity,
        max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
        margin=DEFAULT_LOCAL_RELIEF_MARGIN,
        rng=rng,
    )
    pos[n_fixed:] = projected_mob
    atoms.set_positions(pos)
    return atoms


class SurfaceSlabStartGenerator(StartGenerator):
    """StartGenerator for bare slab search: rattle top-layer atoms of a fixed slab."""

    def __init__(
        self,
        slab: Atoms,
        *,
        n_fixed: int,
        rattle_strength: float | None = None,
        surface_normal_axis: int = 2,
        rng: np.random.Generator | None = None,
        calculator: Calculator | None = None,
        population_size: int | None = None,
        verbosity: int = 1,
    ) -> None:
        self.rng: Generator = ensure_rng_or_create(rng)
        self.slab = copy_atoms(slab)
        self.n_fixed = int(n_fixed)
        self.calculator = calculator
        self._candidate_count = 0
        self._candidate_batch: list[Atoms] = []
        if self.n_fixed < 0 or self.n_fixed >= len(self.slab):
            raise SCGOValidationError(
                f"SurfaceSlabStartGenerator: n_fixed={self.n_fixed} invalid for "
                f"len(slab)={len(self.slab)}"
            )
        if rattle_strength is None:
            mobile_syms = self.slab.get_chemical_symbols()[self.n_fixed :]
            d_cov = mean_covalent_bond_length(mobile_syms)
            self.rattle_strength = float(
                DEFAULT_SLAB_RATTLE_STRENGTH_A
                * (d_cov / DEFAULT_REFERENCE_BOND_DIAMETER_A)
            )
        else:
            self.rattle_strength = float(rattle_strength)
        self._blmin = build_blmin_from_zs(self.slab.numbers, ratio=BLMIN_RATIO_DEFAULT)
        self._use_mic = bool(np.any(self.slab.pbc))
        self._mobile_numbers = self.slab.numbers[self.n_fixed :]
        mobile_template = self.slab[self.n_fixed :]
        self._check_mobile_clashes = not self._mobile_self_clashes(
            mobile_template.positions
        )
        self._check_mobile_connectivity = mobile_is_connected(
            mobile_template,
            use_mic=self._use_mic,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        self._slab_clash_checker: SlabClashChecker | None = None
        if self.n_fixed > 0:
            checker = SlabClashChecker(
                slab_numbers=self.slab.numbers[: self.n_fixed],
                slab_positions=self.slab.positions[: self.n_fixed],
                cell=self.slab.cell,
                pbc=self.slab.pbc,
                blmin=self._blmin,
            )
            if not checker.is_too_close(
                self._mobile_numbers, mobile_template.positions
            ):
                self._slab_clash_checker = checker
        n_pop = int(population_size) if population_size is not None else 1
        self._is_multimetallic = len(set(self._mobile_numbers.tolist())) > 1
        self._surface_normal_axis = int(surface_normal_axis)
        log_phase_header(
            logger,
            "Population initialization",
            verbosity=verbosity,
        )
        for slot_idx in range(max(n_pop, 1)):
            self._candidate_batch.append(self._make_candidate(slot_idx=slot_idx))

    def _diversify_alloy_ordering(self, atoms: Atoms, slot_idx: int) -> Atoms:
        """Permute mobile lattice sites on multimetallic slabs (slot 0 keeps input)."""
        n_mob = len(self._mobile_numbers)
        if not self._is_multimetallic or slot_idx == 0 or n_mob < 2:
            return atoms
        cand = copy_atoms(atoms)
        pos = cand.get_positions()
        mob_pos = pos[self.n_fixed :].copy()
        mob_nums = self._mobile_numbers
        unique_z = sorted(set(mob_nums.tolist()))
        mode = (slot_idx - 1) % 3
        if mode == 0:
            mob_pos = mob_pos[self.rng.permutation(n_mob)]
        elif mode == 1:
            target_z = unique_z[((slot_idx - 1) // 3) % len(unique_z)]
            z_order = np.argsort(mob_pos[:, self._surface_normal_axis])[::-1]
            target_idx = np.flatnonzero(mob_nums == target_z)
            other_idx = np.flatnonzero(mob_nums != target_z)
            self.rng.shuffle(target_idx)
            self.rng.shuffle(other_idx)
            reordered = np.empty_like(mob_pos)
            reordered[target_idx] = mob_pos[z_order[: len(target_idx)]]
            reordered[other_idx] = mob_pos[z_order[len(target_idx) :]]
            mob_pos = reordered
        else:
            for _ in range(max(1, int(round(0.35 * n_mob)))):
                i, j = self.rng.choice(n_mob, size=2, replace=False)
                if mob_nums[int(i)] != mob_nums[int(j)]:
                    mob_pos[[int(i), int(j)]] = mob_pos[[int(j), int(i)]]

        projected = project_steric_and_connectivity(
            mob_pos,
            mob_nums,
            self._blmin,
            cell=cand.cell,
            pbc=cand.pbc,
            slab=self.slab[: self.n_fixed] if self.n_fixed > 0 else None,
            test_dist_to_slab=self.n_fixed > 0,
            use_mic=self._use_mic,
            check_connectivity=self._check_mobile_connectivity,
            max_steps=DEFAULT_SOFT_RELIEF_MAX_STEPS,
            margin=DEFAULT_LOCAL_RELIEF_MARGIN,
            rng=self.rng,
        )
        pos[self.n_fixed :] = projected
        cand.set_positions(pos)
        return cand if self._mobile_candidate_ok(cand, projected) else atoms

    def _mobile_self_clashes(self, mobile_pos: np.ndarray) -> bool:
        return mobile_too_close_no_copy(
            self._mobile_numbers, mobile_pos, self.slab.pbc, self.slab.cell, self._blmin
        )

    def _mobile_candidate_ok(self, atoms: Atoms, mobile_pos: np.ndarray) -> bool:
        if self._check_mobile_clashes and self._mobile_self_clashes(mobile_pos):
            return False
        if (
            self._slab_clash_checker is not None
            and self._slab_clash_checker.is_too_close(self._mobile_numbers, mobile_pos)
        ):
            return False
        return not self._check_mobile_connectivity or mobile_is_connected(
            atoms[self.n_fixed :],
            use_mic=self._use_mic,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

    def _make_candidate(self, *, slot_idx: int = 0) -> Atoms:
        base_slab = self._diversify_alloy_ordering(self.slab, slot_idx)
        atoms = rattle_mobile_slab_positions(
            base_slab,
            n_fixed=self.n_fixed,
            rattle_strength=self.rattle_strength,
            rng=self.rng,
            blmin=self._blmin,
            check_connectivity=self._check_mobile_connectivity,
        )
        if self._mobile_candidate_ok(atoms, atoms.get_positions()[self.n_fixed :]):
            return atoms
        # Final low-amplitude safety draw if parent geometry had tight connectivity
        atoms_small = rattle_mobile_slab_positions(
            base_slab,
            n_fixed=self.n_fixed,
            rattle_strength=min(5e-3, max(0.0, self.rattle_strength)),
            rng=self.rng,
            blmin=self._blmin,
            check_connectivity=self._check_mobile_connectivity,
        )
        if self._mobile_candidate_ok(
            atoms_small, atoms_small.get_positions()[self.n_fixed :]
        ):
            return atoms_small
        fallback = copy_atoms(base_slab)
        if self.rattle_strength > 0.0:
            pos = fallback.get_positions()
            pos[self.n_fixed :] += self.rng.normal(
                0.0, _SLAB_RATTLE_MIN_SIGMA_A, size=pos[self.n_fixed :].shape
            )
            fallback.set_positions(pos)
            if self._mobile_candidate_ok(fallback, pos[self.n_fixed :]):
                return fallback
        return copy_atoms(base_slab)

    def get_new_candidate(self) -> Atoms:
        if self._candidate_count < len(self._candidate_batch):
            atoms = self._candidate_batch[self._candidate_count]
            self._candidate_count += 1
        else:
            slot_idx = self._candidate_count
            self._candidate_count += 1
            atoms = self._make_candidate(slot_idx=slot_idx)
        if self.calculator is not None:
            atoms.calc = self.calculator
        return atoms


def create_ga_pairing(
    atoms_template: Atoms,
    n_to_optimize: int,
    rng: np.random.Generator | None = None,
    slab_atoms: Atoms | None = None,
    system_type: SystemType = "gas_cluster",
    *,
    composition: list[str] | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    exploratory_crossover_probability: float = 0.2,
    exploratory_minfrac: float | None = None,
    surface_normal_axis: int = 2,
    blmin: dict | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    freeze_core_geometry: bool = False,
) -> (
    CutAndSplicePairing
    | DualCutAndSplicePairing
    | DualSymmetricPairing
    | FragmentThenStructuralPairing
    | SymmetricCorePairing
):
    """Create a cut-and-splice pairing operator for GA evolution.

    Accepts an optional RNG; if provided it will be used as a parent RNG
    for creating child RNGs for internal operators.

    Args:
        atoms_template: Template Atoms object with cell and pbc settings.
        n_to_optimize: Number of atoms to optimize (trailing ``n_top`` atoms).
        rng: Random number generator.
        slab_atoms: If provided, real slab atoms for adsorbate GA (non-empty).
            If None, an empty slab with the template cell/pbc is used (gas-phase GA).
        composition, adsorbate_definition: If both set for a two-block ``*_adsorbate``
            run, pairing uses ``use_tags``. Cluster adsorbate types also set
            ``split_core_tag`` (per-atom core cuts; rigid adsorbate fragments).
        exploratory_crossover_probability: When > 0 and exploratory ``minfrac``
            differs from the primary, a dual wrapper uses this probability to
            pick the more asymmetric cut-and-splice variant.
        exploratory_minfrac: Lower ``minfrac`` for the exploratory variant.
            Default ``max(0.1, primary_minfrac - 0.15)``.

    Returns:
        :class:`~scgo.ase_ga_patches.cutandsplicepairing.CutAndSplicePairing`,
        :class:`~scgo.ase_ga_patches.cutandsplicepairing.DualCutAndSplicePairing`,
        :class:`~scgo.symmetry.operators.FragmentThenStructuralPairing` (detected
        fragment exchange wrapping cut-and-splice), or
        :class:`~scgo.symmetry.operators.DualSymmetricPairing` for exact bare-gas
        searches with a target point group.
    """
    resolved_cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    pg = normalize_point_group(target_point_group)
    if pg is not None and enforce_exact_symmetry(system_type):
        n_core_exact = (
            int(adsorbate_definition.n_core)
            if adsorbate_definition is not None
            else None
        )
        return DualSymmetricPairing(
            SymmetryFragmentPairing(
                system_type=system_type,
                target_point_group=pg,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                n_slab=0,
                n_core=n_core_exact,
                adsorbate_definition=adsorbate_definition,
                rng=get_child_rng_or_none(rng),
                connectivity_factor=resolved_cf,
            ),
            SymmetricCorePairing(
                system_type=system_type,
                target_point_group=pg,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                n_slab=0,
                n_core=n_core_exact,
                adsorbate_definition=adsorbate_definition,
                rng=get_child_rng_or_none(rng),
                connectivity_factor=resolved_cf,
            ),
            primary_probability=0.5,
            rng=get_child_rng_or_none(rng),
            connectivity_factor=resolved_cf,
        )

    if not uses_surface(system_type) and slab_atoms is not None and len(slab_atoms) > 0:
        raise SCGOValidationError(
            f"Received non-empty slab_atoms with non-surface system_type={system_type!r}. "
            "Use a surface_* system type."
        )
    n_template = len(atoms_template)
    if uses_surface(system_type):
        if slab_atoms is None or len(slab_atoms) == 0:
            raise SCGOValidationError(
                "Surface system types require slab_atoms for pairing."
            )
        if n_template != len(slab_atoms) + n_to_optimize:
            raise SCGOValidationError(
                "atoms_template length must equal len(slab_atoms) + n_to_optimize "
                f"for surface GA, got {n_template}, slab={len(slab_atoms)}, "
                f"n_to_optimize={n_to_optimize}"
            )
        idx_top = range(len(slab_atoms), n_template)
    else:
        if n_template != n_to_optimize:
            raise SCGOValidationError(
                "atoms_template length must equal n_to_optimize for gas-phase GA"
            )
        idx_top = range(n_to_optimize)

    # ``ase_ga.utilities.get_all_atom_types`` expects atomic numbers for the
    # second argument, not template indices (large slab indices would crash
    # ``closest_distances_generator``).
    if blmin is None:
        top_z = list({int(atoms_template[i].number) for i in idx_top})
        all_atom_types = get_all_atom_types(atoms_template, top_z)
        blmin = build_blmin_from_zs(all_atom_types, ratio=BLMIN_RATIO_DEFAULT)

    if uses_surface(system_type) and slab_atoms is not None:
        slab = copy_atoms(slab_atoms)
    else:
        slab = Atoms(cell=atoms_template.get_cell(), pbc=atoms_template.get_pbc())
    min_parent_fraction: float = min(0.5, max(0.3, 2.0 / max(1, n_to_optimize)))
    child_rng_primary = get_child_rng_or_none(rng)

    use_partition_tags = False
    pairing_target_tags: list[int] | None = None
    if composition is not None:
        use_partition_tags = (
            core_adsorbate_partition_counts(
                system_type,
                composition,
                adsorbate_definition,
                allow_empty_core=get_system_policy(system_type).has_adsorbate,
            )
            is not None
        )
        if use_partition_tags:
            if system_type == "surface_adsorbate" or freeze_core_geometry:
                part = core_adsorbate_partition_details(
                    system_type,
                    composition,
                    adsorbate_definition,
                    allow_empty_core=True,
                )
                if part is not None:
                    n_core_part, ads_fragment_lengths = part
                    ads_tags = list(range(1, len(ads_fragment_lengths) + 1))
                    # For multimetallic surface_adsorbate (with mobile slab free),
                    # cross both alloy slab atoms (per-atom via split_core_tag) and
                    # adsorbates while preserve_periodic_sheet keeps lattice registry.
                    if system_type == "surface_adsorbate":
                        n_ads_total = sum(ads_fragment_lengths)
                        slab_core_syms = atoms_template.get_chemical_symbols()[
                            len(slab) : max(len(slab), n_template - n_ads_total)
                        ]
                    else:
                        slab_core_syms = (
                            list(adsorbate_definition.core_symbols)
                            if (
                                adsorbate_definition is not None
                                and adsorbate_definition.core_symbols
                            )
                            else list(composition[:n_core_part])
                        )
                    is_multimetallic_slab_ads = (
                        system_type == "surface_adsorbate"
                        and not freeze_core_geometry
                        and len(set(slab_core_syms)) > 1
                    )
                    pairing_target_tags = (
                        None
                        if is_multimetallic_slab_ads
                        else (ads_tags if ads_tags else None)
                    )
            else:
                pairing_target_tags = None

    # Cluster adsorbate: per-atom core cuts. surface_adsorbate keeps ads-only targets.
    split_core_tag = use_partition_tags and pairing_target_tags is None

    def _cut_and_splice(
        minfrac: float,
        *,
        pairing_rng: Generator | None,
        prefer_unbalanced: bool = False,
    ) -> CutAndSplicePairing:
        return CutAndSplicePairing(  # type: ignore[arg-type]
            slab,
            n_to_optimize,
            blmin,
            minfrac=minfrac,
            rng=pairing_rng,
            system_type=system_type,
            use_tags=use_partition_tags,
            target_tags=pairing_target_tags,
            prefer_unbalanced=prefer_unbalanced,
            surface_normal_axis=surface_normal_axis,
            split_core_tag=split_core_tag,
        )

    expl_minfrac = (
        float(exploratory_minfrac)
        if exploratory_minfrac is not None
        else max(0.1, min_parent_fraction - 0.15)
    )
    if exploratory_crossover_probability <= 0.0 or math.isclose(
        expl_minfrac, min_parent_fraction
    ):
        pairing: CutAndSplicePairing | DualCutAndSplicePairing = _cut_and_splice(
            min_parent_fraction, pairing_rng=child_rng_primary
        )
    else:
        primary = _cut_and_splice(min_parent_fraction, pairing_rng=child_rng_primary)
        exploratory = _cut_and_splice(
            expl_minfrac,
            pairing_rng=get_child_rng_or_none(rng),
            prefer_unbalanced=True,
        )
        pairing = DualCutAndSplicePairing(
            primary,
            exploratory,
            exploratory_crossover_probability,
            rng=get_child_rng_or_none(rng),
        )
    n_slab_sym = (
        len(slab_atoms) if slab_atoms is not None and uses_surface(system_type) else 0
    )
    n_core_sym = (
        int(adsorbate_definition.n_core) if adsorbate_definition is not None else None
    )
    stamp_pairing_symmetry(
        pairing,
        system_type=system_type,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=resolved_cf,
    )
    if freeze_core_geometry:
        return pairing
    fragment = SymmetryFragmentPairing(
        system_type=system_type,
        target_point_group=None,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=adsorbate_definition,
        rng=get_child_rng_or_none(rng),
        connectivity_factor=resolved_cf,
    )
    return FragmentThenStructuralPairing(fragment, pairing)


# How root weight-table keys fan out onto partitioned operator variants
# (``_core`` / ``_ads``) registered by ``_append_partitioned_mutation``.
OPERATOR_PARTITION_SPECS: dict[str, tuple[str, float]] = {
    "flattening_core": ("flattening", 0.65),
    "flattening_ads": ("flattening", 0.35),
    "breathing_core": ("breathing", 0.65),
    "breathing_ads": ("breathing", 0.35),
    "in_plane_slide_core": ("in_plane_slide", 0.15),
    "in_plane_slide_ads": ("in_plane_slide", 0.15),
}


_UNSCOPED_PARTITION_FRACTION = 0.70


def _effective_operator_weight(
    name: str | None,
    operator_weights: dict[str, float],
    name_map: dict[str, int],
    *,
    core_fraction: float | None = None,
    ads_fraction: float | None = None,
) -> float:
    """Map base adaptive weights onto DOF-partitioned ``_core`` / ``_ads`` operator names."""
    if not name:
        return 0.0

    def _variant_frac(vname: str) -> float:
        root_k, default_f = OPERATOR_PARTITION_SPECS[vname]
        if root_k == "in_plane_slide":
            return default_f
        if vname.endswith("_core") and core_fraction is not None:
            return float(core_fraction)
        if vname.endswith("_ads") and ads_fraction is not None:
            return float(ads_fraction)
        return default_f

    partition_specs = OPERATOR_PARTITION_SPECS
    if name in operator_weights:
        allocated = float(operator_weights[name])
        peer_names = [
            n
            for n in name_map
            if n in partition_specs and partition_specs[n][0] == name
        ]
        if not peer_names:
            return allocated
        active_fraction = _UNSCOPED_PARTITION_FRACTION + sum(
            _variant_frac(n) for n in peer_names
        )
        return allocated * (_UNSCOPED_PARTITION_FRACTION / active_fraction)

    if name not in partition_specs:
        return 0.0

    root, _default_fraction = partition_specs[name]
    if root not in operator_weights:
        return 0.0

    peer_names = [
        n for n in name_map if n in partition_specs and partition_specs[n][0] == root
    ]
    if name not in peer_names:
        return 0.0

    allocated = float(operator_weights[root])
    fraction = _variant_frac(name)
    active_fraction = sum(_variant_frac(n) for n in peer_names) + (
        _UNSCOPED_PARTITION_FRACTION if root in name_map else 0.0
    )
    if active_fraction <= 0.0:
        return allocated / len(peer_names)
    return allocated * (fraction / active_fraction)


def unmatched_operator_weight_keys(
    operator_weights: dict[str, float],
    name_map: dict[str, int],
) -> list[str]:
    """Return weight-table keys that resolve to no registered operator.

    A key is matched when it names a registered operator, or when it is the
    root of a registered partitioned variant (e.g. ``flattening`` covers
    ``flattening_core``/``flattening_ads``). Unmatched keys silently carry no
    selector mass, so they usually indicate a typo or a stale table entry.
    """
    covered: set[str] = set(name_map)
    for name in name_map:
        spec = OPERATOR_PARTITION_SPECS.get(name)
        if spec is not None:
            covered.add(spec[0])
    return sorted(key for key in operator_weights if key not in covered)


def _partitioned_mutation_kwargs_skeleton(
    *,
    blmin,
    n_top: int,
    system_type: SystemType,
    rng,
    surface_normal_axis: int,
    **extra: typing.Any,
) -> dict[str, typing.Any]:
    """Shared constructor kwargs for surface-cluster partitioned mutations."""
    kw: dict[str, typing.Any] = {
        "blmin": blmin,
        "n_top": n_top,
        "system_type": system_type,
        "rng": get_child_rng_or_none(rng),
        "surface_normal_axis": surface_normal_axis,
    }
    kw.update(extra)
    return kw


def _apply_partition_variant_target_tags(
    kw: dict[str, typing.Any],
    variant: str,
    *,
    ads_tags: list[int],
) -> dict[str, typing.Any]:
    if variant == "core":
        kw = {**kw, "target_tags": [0]}
    elif variant == "ads":
        kw = {**kw, "target_tags": ads_tags}
    return kw


def _append_partitioned_mutation(
    operators: list,
    name_map: dict[str, int],
    *,
    base_name: str,
    mutation_cls: type,
    use_partition_tags: bool,
    ads_tags: list[int],
    include_ads_variant: bool,
    include_core_variant: bool = True,
    kwargs_for: typing.Callable[[str], dict[str, typing.Any]],
) -> None:
    """Register a mutation as plain or ``_core`` / ``_ads`` partition variants.

    ``kwargs_for`` receives ``"plain"``, ``"core"``, or ``"ads"`` and must
    return constructor kwargs for that variant (including ``target_tags`` when
    partitioned).
    """
    if not use_partition_tags:
        operators.append(mutation_cls(**kwargs_for("plain")))
        name_map[base_name] = len(operators) - 1
        return
    if include_core_variant:
        operators.append(mutation_cls(**kwargs_for("core")))
        name_map[f"{base_name}_core"] = len(operators) - 1
    if include_ads_variant and ads_tags:
        operators.append(mutation_cls(**kwargs_for("ads")))
        name_map[f"{base_name}_ads"] = len(operators) - 1


def _core_symbols_for_operator_registration(
    composition: Sequence[str],
    *,
    has_adsorbate: bool,
    slab_is_search_target: bool,
    adsorbate_definition: AdsorbateDefinition | None,
) -> list[str]:
    """Resolve core / mobile-slab species list for alloy mutation registration."""
    if has_adsorbate and adsorbate_definition is not None:
        if adsorbate_definition.core_symbols:
            return [str(s) for s in adsorbate_definition.core_symbols]
        if slab_is_search_target:
            n_ads = len(adsorbate_definition.adsorbate_symbols)
            return [str(s) for s in composition[: max(0, len(composition) - n_ads)]]
        return []
    return [str(s) for s in composition]


def create_mutation_operators(
    composition: list[str],
    n_to_optimize: int,
    blmin: dict,
    rng: np.random.Generator | None = None,
    system_type: SystemType = "gas_cluster",
    *,
    n_slab: int = 0,
    surface_normal_axis: int = 2,
    rattle_strength: float | str = "auto",
    anisotropic_in_plane_strength: float | str = "auto",
    anisotropic_normal_strength: float | str = "auto",
    flattening_thickness_factor: float = 0.5,
    flattening_max_inner_attempts: int = 6,
    rotational_max_inner_attempts: int = 24,
    mirror_max_tries: int = 12,
    breathing_max_inner_attempts: int = 8,
    in_plane_slide_max_inner_attempts: int = 12,
    in_plane_slide_max_displacement: float | None = None,
    breathing_scale_min: float = 0.82,
    breathing_scale_max: float = 1.22,
    adsorbate_definition: AdsorbateDefinition | None = None,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
) -> tuple[list, dict[str, int]]:
    """Create mutation operators once at start of GA.

    Accepts an optional RNG (parent); child RNGs will be derived when needed.

    Args:
        composition: List of atomic symbols.
        n_to_optimize: Number of atoms to optimize.
        blmin: Bond length minimums dictionary.
        rng: Random number generator.
        adsorbate_definition: Enables the two-block core/adsorbate mobile
            partition: tag-aware rattle plus ``_core``/``_ads`` variants of the
            flattening, breathing, and in-plane slide mutations, and (for
            cluster searches) a fragment reposition operator.
        n_slab: Number of fixed slab atoms; when > 0, registers in-plane slide.
        surface_normal_axis: Slab normal (0, 1, or 2) for in-plane slide.
        flattening_thickness_factor: Passed to :class:`~scgo.ase_ga_patches.mutations.FlatteningMutation`
            (larger values relax post-projection thickness, helping large clusters).
        flattening_max_inner_attempts: Max ranked flattening candidates per call.
        rotational_max_inner_attempts: Max ranked rotation candidates per call.
        mirror_max_tries: Max ranked mirror cutting-plane candidates per call.
            Mirror is registered only for surface systems and tagged
            adsorbate partitions; untagged gas-phase clusters omit it.
        breathing_max_inner_attempts: Max radial-scale trials per breathing call.
        in_plane_slide_max_inner_attempts: Max slide trials per slide call.
        in_plane_slide_max_displacement: Maximum displacement magnitude (Å) per
            in-plane direction for in-plane slide mutation.
        breathing_scale_min: Lower bound for radial scale factors (about the fragment CoM).
        breathing_scale_max: Upper bound for radial scale factors.
        connectivity_factor: Stamped onto each operator for mutation connectivity gates.
        allow_adsorbate_surface_detachment: When true on a supported cluster with
            adsorbates, also register ``fragment_detach``.

    Returns:
        Tuple of (operators_list, operator_name_to_index_map).
    """
    if not uses_surface(system_type) and n_slab > 0:
        raise SCGOValidationError(
            f"Received n_slab > 0 with non-surface system_type={system_type!r}. "
            "Use a surface_* system type."
        )
    operators = []
    name_map = {}
    policy = get_system_policy(system_type)
    partition_composition = list(composition)
    if policy.slab_is_search_target and policy.has_adsorbate and adsorbate_definition:
        ads = adsorbate_definition.adsorbate_symbols
        core = adsorbate_definition.core_symbols
        if isinstance(ads, list) and isinstance(core, list):
            partition_composition = [str(s) for s in core] + [str(s) for s in ads]
    part = core_adsorbate_partition_details(
        system_type,
        partition_composition,
        adsorbate_definition,
        allow_empty_core=policy.has_adsorbate,
    )
    use_partition_tags = part is not None
    ads_tags: list[int] = []
    if part is not None:
        _n_core, ads_fragment_lengths = part
        ads_tags = list(range(1, len(ads_fragment_lengths) + 1))

    # Adsorbate scale only throttles ads-targeted ops when core/ads are partitioned;
    # shared and core ops keep full strength. Non-partitioned constrained systems
    # (ads-only) keep the global scale.
    ads_move_scale = (
        policy.adsorbate_move_scale if policy.constrain_adsorbate_moves else 1.0
    )
    shared_move_scale = 1.0 if use_partition_tags else ads_move_scale
    core_move_scale = 1.0 if use_partition_tags else ads_move_scale

    core_only_tags = [0] if use_partition_tags else None
    ads_only_rattle_tags = (
        ads_tags if (freeze_core_geometry and use_partition_tags and ads_tags) else None
    )
    # Crystalline slab search: skip cluster-shape operators.
    include_cluster_shape_ops = not policy.slab_is_search_target

    # Estimate a physically meaningful max displacement for in-plane slide
    # based on the expected cluster size. Use 3 * estimated cluster radius,
    # where radius is approximated as n_to_optimize**(1/3) * avg_blmin.
    # This ensures sufficient displacement range even when clusters are
    # placed close to slab atoms.
    avg_blmin = np.mean(list(blmin.values())) if blmin else 1.0
    estimated_cluster_radius = n_to_optimize ** (1.0 / 3.0) * avg_blmin
    default_max_displacement = 3.0 * estimated_cluster_radius

    resolved_cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    split_core_for_ops = bool(use_partition_tags and not freeze_core_geometry)
    exact_pg = normalize_point_group(target_point_group)
    n_core_sym = (
        int(adsorbate_definition.n_core) if adsorbate_definition is not None else None
    )
    n_slab_sym = int(n_slab) if n_slab is not None else 0
    if exact_pg is not None and enforce_exact_symmetry(system_type):
        # Full-atom rattles leave the group; molsymm cannot snap C1→target.
        sym_kw = {
            "system_type": system_type,
            "target_point_group": exact_pg,
            "symmetry_tol": symmetry_tol,
            "symmetry_rmsd_max": symmetry_rmsd_max,
            "n_slab": n_slab_sym,
            "n_core": n_core_sym,
            "adsorbate_definition": adsorbate_definition,
            "connectivity_factor": resolved_cf,
        }
        # Keep the "rattle" key so adaptive weight tables still resolve.
        exact_ops: list[typing.Any] = [
            SymmetricCoreMutation(**sym_kw, rng=get_child_rng_or_none(rng)),  # type: ignore[arg-type]
            SymmetryFragmentMutation(**sym_kw, rng=get_child_rng_or_none(rng)),  # type: ignore[arg-type]
        ]
        return exact_ops, {"rattle": 0, "symmetry_fragment": 1}

    eff_rattle_strength: float | str = (
        "auto"
        if is_auto_sentinel(rattle_strength)
        else float(rattle_strength) * shared_move_scale
    )
    rattle: RattleMutation = RattleMutation(
        blmin,
        n_to_optimize,
        rattle_strength=eff_rattle_strength,
        rattle_prop=min(0.4, 0.4 * shared_move_scale),
        use_tags=use_partition_tags,
        target_tags=ads_only_rattle_tags,
        system_type=system_type,
        surface_normal_axis=surface_normal_axis,
        rng=get_child_rng_or_none(rng),
    )
    rattle._move_scale = shared_move_scale  # type: ignore[attr-defined]
    operators.append(rattle)
    name_map["rattle"] = 0

    def _add(name: str, op: typing.Any) -> None:
        operators.append(op)
        name_map[name] = len(operators) - 1

    core_comp = _core_symbols_for_operator_registration(
        composition,
        has_adsorbate=policy.has_adsorbate,
        slab_is_search_target=policy.slab_is_search_target,
        adsorbate_definition=adsorbate_definition,
    )
    if (
        len(set(core_comp)) > 1
        and policy.allow_composition_permutations
        and not freeze_core_geometry
    ):
        alloy_kw: dict[str, typing.Any] = {
            "blmin": blmin,
            "test_dist_to_slab": uses_surface(system_type),
            "use_tags": use_partition_tags,
            "split_core_tag": use_partition_tags,
            "target_tags": core_only_tags,
            "system_type": system_type,
            "surface_normal_axis": surface_normal_axis,
        }
        _add(
            "permutation",
            PermutationMutation(
                n_to_optimize,
                probability=0.4,
                rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                **alloy_kw,
            ),
        )
        _add(
            "shell_swap",
            ShellSwapMutation(
                n_to_optimize,
                rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                **alloy_kw,
            ),
        )

    def _register_cluster_shape_ops() -> None:
        def _flattening_kwargs(variant: str) -> dict[str, typing.Any]:
            kw = _partitioned_mutation_kwargs_skeleton(
                blmin=blmin,
                n_top=n_to_optimize,
                system_type=system_type,
                rng=rng,
                surface_normal_axis=surface_normal_axis,
                thickness_factor=flattening_thickness_factor,
                max_inner_attempts=flattening_max_inner_attempts,
                use_tags=(use_partition_tags and variant == "ads"),
                split_core_tag=split_core_for_ops,
            )
            return _apply_partition_variant_target_tags(kw, variant, ads_tags=ads_tags)

        _append_partitioned_mutation(
            operators,
            name_map,
            base_name="flattening",
            mutation_cls=FlatteningMutation,
            use_partition_tags=use_partition_tags,
            ads_tags=ads_tags,
            include_ads_variant=(
                not freeze_adsorbate_internal_geometry and len(ads_tags) >= 2
            ),
            include_core_variant=not freeze_core_geometry,
            kwargs_for=_flattening_kwargs,
        )
        if not freeze_core_geometry:
            _add(
                "rotational",
                RotationalMutation(
                    blmin,
                    system_type=system_type,
                    n_top=n_to_optimize,
                    target_tags=core_only_tags,
                    use_tags=use_partition_tags,
                    rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                    max_inner_attempts=rotational_max_inner_attempts,
                    surface_normal_axis=surface_normal_axis,
                ),
            )
            if use_partition_tags or uses_surface(system_type):
                _add(
                    "mirror",
                    MirrorMutation(
                        blmin,
                        n_to_optimize,
                        reflect=True,
                        use_tags=use_partition_tags,
                        system_type=system_type,
                        target_tags=core_only_tags,
                        rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                        max_tries=mirror_max_tries,
                        surface_normal_axis=surface_normal_axis,
                    ),
                )

        anisotropic = AnisotropicRattleMutation(
            blmin,
            n_to_optimize,
            in_plane_strength=(
                "auto"
                if is_auto_sentinel(anisotropic_in_plane_strength)
                else float(anisotropic_in_plane_strength) * shared_move_scale
            ),
            normal_strength=(
                "auto"
                if is_auto_sentinel(anisotropic_normal_strength)
                else float(anisotropic_normal_strength) * shared_move_scale
            ),
            rattle_prop=min(0.5, 0.5 * shared_move_scale),
            use_tags=use_partition_tags,
            target_tags=ads_only_rattle_tags,
            system_type=system_type,
            surface_normal_axis=surface_normal_axis,
            rng=get_child_rng_or_none(rng),
        )
        anisotropic._move_scale = shared_move_scale  # type: ignore[attr-defined]
        _add("anisotropic_rattle", anisotropic)

        def _breathing_kwargs(variant: str) -> dict[str, typing.Any]:
            scale = (
                ads_move_scale
                if variant == "ads"
                else (core_move_scale if variant == "core" else shared_move_scale)
            )
            kw = _partitioned_mutation_kwargs_skeleton(
                blmin=blmin,
                n_top=n_to_optimize,
                system_type=system_type,
                rng=rng,
                surface_normal_axis=surface_normal_axis,
                scale_min=1.0 - (1.0 - breathing_scale_min) * scale,
                scale_max=1.0 + (breathing_scale_max - 1.0) * scale,
                max_inner_attempts=breathing_max_inner_attempts,
                use_tags=(use_partition_tags and variant == "ads"),
                split_core_tag=split_core_for_ops,
            )
            return _apply_partition_variant_target_tags(kw, variant, ads_tags=ads_tags)

        _append_partitioned_mutation(
            operators,
            name_map,
            base_name="breathing",
            mutation_cls=BreathingMutation,
            use_partition_tags=use_partition_tags,
            ads_tags=ads_tags,
            include_ads_variant=(
                not freeze_adsorbate_internal_geometry and len(ads_tags) >= 2
            ),
            include_core_variant=not freeze_core_geometry,
            kwargs_for=_breathing_kwargs,
        )

    def _register_surface_ops() -> None:
        slide_max_disp = (
            max(10.0, default_max_displacement)
            if in_plane_slide_max_displacement is None
            else float(in_plane_slide_max_displacement)
        )

        def _slide_kwargs(variant: str) -> dict[str, typing.Any]:
            kw = _partitioned_mutation_kwargs_skeleton(
                blmin=blmin,
                n_top=n_to_optimize,
                system_type=system_type,
                rng=rng,
                surface_normal_axis=surface_normal_axis,
                use_tags=use_partition_tags,
                max_inner_attempts=in_plane_slide_max_inner_attempts,
                max_displacement=slide_max_disp,
            )
            return _apply_partition_variant_target_tags(kw, variant, ads_tags=ads_tags)

        slab_target_ads = bool(
            (policy.slab_is_search_target or freeze_core_geometry)
            and use_partition_tags
            and ads_tags
        )
        _add(
            "in_plane_slide",
            InPlaneSlideMutation(
                **_slide_kwargs("ads" if slab_target_ads else "plain")
            ),
        )
        if use_partition_tags and not slab_target_ads:
            _add("in_plane_slide_core", InPlaneSlideMutation(**_slide_kwargs("core")))
            if ads_tags:
                _add("in_plane_slide_ads", InPlaneSlideMutation(**_slide_kwargs("ads")))
        if system_type != "surface":
            _add(
                "in_plane_rotate",
                InPlaneRotateMutation(
                    blmin,
                    n_to_optimize,
                    system_type=system_type,
                    surface_normal_axis=surface_normal_axis,
                    use_tags=use_partition_tags,
                    target_tags=ads_tags if slab_target_ads else None,
                    rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                ),
            )

    if include_cluster_shape_ops:
        _register_cluster_shape_ops()
    if uses_surface(system_type) and n_slab > 0:
        _register_surface_ops()

    if use_partition_tags and adsorbate_definition is not None:
        _add(
            "fragment_reposition",
            FragmentRepositionMutation(
                blmin,
                n_to_optimize,
                system_type=system_type,
                adsorbate_definition=adsorbate_definition,
                fragment_templates=adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                surface_normal_axis=surface_normal_axis,
                allow_cluster_fragmentation=allow_cluster_fragmentation,
                allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
            ),
        )

    if (
        allow_adsorbate_surface_detachment
        and use_partition_tags
        and adsorbate_definition is not None
        and int(adsorbate_definition.n_core) > 0
        and ads_tags
        and n_slab > 0
        and uses_surface(system_type)
        and not policy.slab_is_search_target
    ):
        _add(
            "fragment_detach",
            FragmentDetachMutation(
                blmin,
                n_to_optimize,
                system_type=system_type,
                adsorbate_definition=adsorbate_definition,
                fragment_templates=adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                rng=get_child_rng_or_none(rng),  # type: ignore[arg-type]
                surface_normal_axis=surface_normal_axis,
                allow_cluster_fragmentation=allow_cluster_fragmentation,
                allow_adsorbate_surface_detachment=True,
            ),
        )

    if system_type == "gas_cluster":
        sym_kw = {
            "system_type": system_type,
            "target_point_group": None,
            "symmetry_tol": symmetry_tol,
            "symmetry_rmsd_max": symmetry_rmsd_max,
            "n_slab": n_slab_sym,
            "n_core": n_core_sym,
            "adsorbate_definition": adsorbate_definition,
            "connectivity_factor": resolved_cf,
        }
        _add(
            "symmetry_fragment",
            SymmetryFragmentMutation(**sym_kw, rng=get_child_rng_or_none(rng)),  # type: ignore[arg-type]
        )
        _add(
            "symmetry_operator",
            SymmetryOperatorMutation(**sym_kw, rng=get_child_rng_or_none(rng)),  # type: ignore[arg-type]
        )

    for op in operators:
        op.connectivity_factor = resolved_cf
        if split_core_for_ops and hasattr(op, "split_core_tag"):
            op.split_core_tag = True

    stamp_operator_symmetry(
        operators,
        system_type=system_type,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        n_slab=n_slab_sym,
        n_core=n_core_sym,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=resolved_cf,
    )

    return operators, name_map


def reseed_mutation_operator_rngs(
    operators: list,
    rng: np.random.Generator,
) -> None:
    """Assign fresh child RNGs to mutation operators in deterministic list order."""
    for op in operators:
        op.rng = create_child_rng(rng)


def apply_adaptive_operator_params(
    operators_list: list,
    name_map: dict[str, int],
    adaptive_config: dict,
) -> None:
    """Mutate rattle/permutation operator params from ``adaptive_config``."""
    if "rattle" in name_map:
        rattle_op = operators_list[name_map["rattle"]]
        scale = float(getattr(rattle_op, "_move_scale", 1.0))
        raw_strength = float(adaptive_config["rattle_strength"])
        raw_prop = float(adaptive_config["rattle_prop"])
        if isinstance(rattle_op, SymmetricCoreMutation):
            rattle_op.move_strength = raw_strength * scale
            rattle_op.move_frac = min(raw_prop, raw_prop * scale)
        else:
            rattle_op.rattle_strength = raw_strength * scale
            rattle_op.rattle_prop = min(raw_prop, raw_prop * scale)

    if "anisotropic_rattle" in name_map:
        anisotropic_op = operators_list[name_map["anisotropic_rattle"]]
        scale = float(getattr(anisotropic_op, "_move_scale", 1.0))
        if "anisotropic_in_plane_strength" in adaptive_config:
            anisotropic_op.in_plane_strength = (
                float(adaptive_config["anisotropic_in_plane_strength"]) * scale
            )
        if "anisotropic_normal_strength" in adaptive_config:
            anisotropic_op.normal_strength = (
                float(adaptive_config["anisotropic_normal_strength"]) * scale
            )
        if "anisotropic_rattle_prop" in adaptive_config:
            raw_aniso_prop = float(adaptive_config["anisotropic_rattle_prop"])
            anisotropic_op.rattle_prop = min(raw_aniso_prop, raw_aniso_prop * scale)

    if "permutation" in name_map and "permutation_probability" in adaptive_config:
        operators_list[name_map["permutation"]].probability = float(
            adaptive_config["permutation_probability"]
        )


def compute_mutation_weights(
    operators_list: list,
    name_map: dict[str, int],
    adaptive_config: dict,
) -> list[float]:
    """Normalized (and credit-scaled) selector weights for ``operators_list``."""
    operator_weights = adaptive_config["operator_weights"]
    unmatched = unmatched_operator_weight_keys(operator_weights, name_map)
    if unmatched:
        logger.warning(
            "Adaptive operator weights reference unregistered operators; "
            "these keys carry no selector mass: %s",
            unmatched,
        )
    index_to_name = {idx: name for name, idx in name_map.items()}

    core_frac = adaptive_config.get("partition_core_fraction")
    ads_frac = adaptive_config.get("partition_ads_fraction")
    weights: list[float] = []
    for i in range(len(operators_list)):
        name = index_to_name.get(i)
        weights.append(
            _effective_operator_weight(
                name,
                operator_weights,
                name_map,
                core_fraction=float(core_frac) if core_frac is not None else None,
                ads_fraction=float(ads_frac) if ads_frac is not None else None,
            )
        )

    s = float(sum(weights))
    if s > 0.0:
        weights = [w / s for w in weights]
        return scale_weights_by_operator_credit(
            weights,
            [index_to_name.get(i) for i in range(len(operators_list))],
            adaptive_config.get("operator_credit"),
        )
    if weights:
        # All-zero (or negative) weights make OperationSelector.__get_index__
        # return None -> ``oplist[None]`` TypeError. Fall back to uniform.
        logger.warning(
            "All operator weights are non-positive; falling back to uniform "
            "selection over %d operators",
            len(weights),
        )
        return [1.0 / len(weights)] * len(weights)
    return weights


def _selector_weights(selector: OperationSelector) -> np.ndarray:
    rho = np.asarray(selector.rho, dtype=float)
    if len(rho) == 0:
        return rho
    previous = np.concatenate(([0.0], rho[:-1]))
    return rho - previous


def _mutation_draw_probabilities(weights: np.ndarray) -> np.ndarray:
    """``0.8 * weight + 0.2 / n_active`` on positive-weight ops; zero-weight ops stay 0."""
    values = np.asarray(weights, dtype=float)
    n_ops = len(values)
    if n_ops == 0:
        return values
    active = values > 0.0
    n_active = int(np.sum(active))
    if n_active == 0:
        return np.full(n_ops, 1.0 / n_ops)
    probs = np.zeros(n_ops, dtype=float)
    active_vals = values[active]
    probs[active] = 0.8 * (active_vals / float(np.sum(active_vals))) + 0.2 / n_active
    return probs


def _post_process_ga_mutant(
    operator: typing.Any,
    parent: Atoms,
    mutant: Atoms | None,
) -> Atoms | None:
    """Apply symmetry preservation, identity check, and post-symmetry connectivity guard."""
    if mutant is None:
        return None
    mutant.info.pop(_CONNECTIVITY_CHECKED_KEY, None)
    pre_sym_pos = mutant.get_positions()
    mutant = preserve_mutant_symmetry(mutant, creator=operator)
    if mutant is None or not exact_operator_child_ok(operator, mutant):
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
    n_top = getattr(operator, "n_top", None)
    n_mobile = len(mutant) if n_top is None else int(n_top)
    if (
        symmetry_modified_pos
        and n_mobile > 0
        and not getattr(operator, "allow_disconnected_mobile", False)
        and len(parent) == len(mutant)
    ):
        policy = getattr(operator, "_policy", None)
        use_mic = bool(getattr(policy, "uses_surface", False))
        if not preserves_mobile_connectivity(
            parent[len(parent) - n_mobile :],
            mutant[len(mutant) - n_mobile :],
            use_mic=use_mic,
            connectivity_factor=resolve_op_connectivity_factor(operator),
        ):
            return None
    return mutant


def draw_successful_mutation(
    selector: OperationSelector,
    atoms: Atoms,
    index_to_name: dict[int, str],
    *,
    max_tries: int = 3,
) -> tuple[Atoms | None, list[str]]:
    """Try up to ``max_tries`` operators, sampled without replacement."""
    tried_names: list[str] = []
    n_ops = len(selector.oplist)
    weights = _selector_weights(selector)
    if n_ops == 0 or len(weights) == 0 or float(np.sum(weights)) <= 0.0:
        return None, tried_names
    probabilities = _mutation_draw_probabilities(weights)
    remaining = [i for i in range(n_ops) if probabilities[i] > 0.0]
    while remaining and len(tried_names) < max_tries:
        draw_weights = probabilities[remaining]
        total_rem = float(np.sum(draw_weights))
        if total_rem <= 0.0:
            break
        picked = int(selector.rng.choice(len(remaining), p=draw_weights / total_rem))
        chosen = remaining.pop(picked)
        name = index_to_name[chosen]
        operator = selector.oplist[chosen]
        tried_names.append(name)
        mutant = _post_process_ga_mutant(operator, atoms, operator.mutate(atoms))
        if mutant is not None:
            return mutant, tried_names
    return None, tried_names


def apply_unary_exploration(
    operators: list,
    name_map: dict[str, int],
    atoms: Atoms,
    rng: Generator,
) -> tuple[Atoms | None, list[str]]:
    """One large unary move: a twist of the cluster, or a kick of a few atoms."""
    tried_names: list[str] = []
    order = ("rotational", "rattle") if rng.random() < 0.5 else ("rattle", "rotational")
    for name in order:
        if name not in name_map:
            continue
        operator = operators[name_map[name]]
        raw_mutant = (
            operator.mutate_few_atom_kick(atoms)
            if name == "rattle"
            else operator.mutate_twist(atoms)
        )
        tried_names.append(name)
        mutant = _post_process_ga_mutant(operator, atoms, raw_mutant)
        if mutant is not None:
            return mutant, tried_names
    return None, tried_names


def _as_fitness_strategy(fitness_strategy: str | FitnessStrategy) -> FitnessStrategy:
    return (
        FitnessStrategy(fitness_strategy)
        if isinstance(fitness_strategy, str)
        else fitness_strategy
    )


def update_early_stopping_state_unified(
    population: Population,
    fitness_strategy: str | FitnessStrategy,
    best_value: float | None,
    generations_without_improvement: int,
    early_stopping_niter: int,
    *,
    min_delta: float = 0.0,
) -> tuple[float | None, int, bool]:
    """Update early stopping for energy-based and fitness-based strategies."""
    if len(population.pop) == 0:
        return best_value, generations_without_improvement, False

    fitness_strategy = _as_fitness_strategy(fitness_strategy)
    delta_req = max(0.0, float(min_delta))

    if fitness_strategy != FitnessStrategy.LOW_ENERGY:
        current = max(
            (
                float(val)
                if (val := get_fitness_from_atoms(a, default=-float("inf"))) is not None
                else -float("inf")
                for a in population.pop
            ),
            default=-float("inf"),
        )
        improved = best_value is None or current > best_value + delta_req
    else:
        current = -float(get_tag(population.pop[0], "raw_score", default=0.0))
        improved = best_value is None or current < best_value - delta_req

    if improved:
        return current, 0, False

    updated_generations = generations_without_improvement + 1
    should_stop = (
        early_stopping_niter > 0 and updated_generations >= early_stopping_niter
    )
    return best_value, updated_generations, should_stop


def setup_diversity_scorer(
    fitness_strategy: str | FitnessStrategy,
    diversity_reference_db: str | None,
    composition: list[str],
    n_to_optimize: int,
    diversity_max_references: int,
    logger,
    *,
    base_dir: str,
    mic: bool = False,
    uniqueness: UniquenessSettings | None = None,
    blocks: ComparatorBlocks | None = None,
    system_type: SystemType | None = None,
    verbosity: int = 1,
    db_composition: list[str] | None = None,
    comparator: PureInteratomicDistanceComparator | None = None,
) -> DiversityScorer | None:
    """Setup DiversityScorer for diversity fitness strategy.

    Args:
        fitness_strategy: Fitness strategy name.
        diversity_reference_db: Glob pattern for reference structure databases.
        composition: List of atomic symbols for the geometry comparator.
        n_to_optimize: Number of atoms to optimize.
        diversity_max_references: Maximum number of reference structures to load.
        logger: Logger instance for logging messages.
        base_dir: Base directory for resolving reference DB glob patterns.
        mic: Whether the diversity comparator uses the minimum-image convention.
        uniqueness: Geometry tolerances for diversity scoring (GO defaults when omitted).
        blocks: Optional block-aware partition mirroring the uniqueness comparator.
        db_composition: Full-structure atomic symbols used to filter DB rows
            (defaults to ``composition`` when omitted).

    Returns:
        DiversityScorer instance when fitness_strategy is "diversity".

    Raises:
        SCGOValidationError: If diversity_reference_db is None when
            fitness_strategy is "diversity", or if the reference glob loads
            no structures.
    """
    fitness_strategy = _as_fitness_strategy(fitness_strategy)

    if fitness_strategy != FitnessStrategy.DIVERSITY:
        return None

    if diversity_reference_db is None:
        raise SCGOValidationError(
            "diversity_reference_db is required when fitness_strategy='diversity'"
        )

    log_info_v(
        logger,
        "Loading reference structures from: %s",
        diversity_reference_db,
        verbosity=verbosity,
    )
    with SCGODatabaseManager(base_dir=base_dir, enable_caching=True) as db_manager:
        reference_structures: list[Atoms] = db_manager.load_reference_structures(
            db_glob_pattern=diversity_reference_db,
            composition=db_composition if db_composition is not None else composition,
            max_structures=diversity_max_references,
        )
    log_info_v(
        logger,
        "Loaded %d reference structures",
        len(reference_structures),
        verbosity=verbosity,
    )

    if not reference_structures:
        raise SCGOValidationError(
            f"No reference structures found for diversity strategy "
            f"(pattern={diversity_reference_db!r} under {base_dir!r})"
        )

    comparator_for_diversity = (
        comparator
        if comparator is not None
        else create_geometry_comparator(
            n_top=n_to_optimize,
            mic=mic,
            settings=uniqueness,
            blocks=blocks,
            symbols=composition,
            supported_deposit=(
                blocks is not None
                and system_type in {"surface_cluster", "surface_cluster_adsorbate"}
            ),
        )
    )
    return DiversityScorer(reference_structures, comparator_for_diversity)


def select_population_class(
    fitness_strategy: str | FitnessStrategy,
    diversity_scorer: DiversityScorer | None,
    diversity_update_interval: int,
    logger,
    *,
    verbosity: int = 1,
) -> tuple[type, dict[str, typing.Any]]:
    """Select Population class and kwargs for the fitness strategy."""
    fitness_strategy = _as_fitness_strategy(fitness_strategy)

    if fitness_strategy != FitnessStrategy.LOW_ENERGY:
        population_class: type = FitnessStrategyPopulation
        population_kwargs: dict[str, typing.Any] = {
            "fitness_strategy": fitness_strategy,
            "diversity_scorer": diversity_scorer,
            "diversity_update_interval": diversity_update_interval,
        }
        log_info_v(
            logger,
            "Using FitnessStrategyPopulation with fitness_strategy='%s'",
            fitness_strategy,
            verbosity=verbosity,
        )
    else:
        population_class = Population
        population_kwargs = {}

    return population_class, population_kwargs


def log_early_stopping_info(
    verbosity: int,
    fitness_strategy: str | FitnessStrategy,
    early_stopping_niter: int,
    niter: int,
    logger,
) -> None:
    """Log GA start / early-stopping configuration at the given verbosity."""
    fitness_strategy = _as_fitness_strategy(fitness_strategy)

    log_info_v(
        logger, "Starting GA evolution with %d generations", niter, verbosity=verbosity
    )
    log_info_v(
        logger,
        "Using fitness_strategy='%s'",
        fitness_strategy,
        verbosity=verbosity,
    )
    if early_stopping_niter > 0:
        stopping_metric: str = (
            "fitness" if fitness_strategy != FitnessStrategy.LOW_ENERGY else "energy"
        )
        log_info_v(
            logger,
            "Early stopping enabled: will stop after %d generations with no %s improvement",
            early_stopping_niter,
            stopping_metric,
            verbosity=verbosity,
        )


def sort_minima_by_fitness(
    all_minima: list[tuple[float, Atoms]],
    fitness_strategy: str | FitnessStrategy,
    logger,
    *,
    verbosity: int = 1,
) -> None:
    """Sort *all_minima* by fitness in place (no-op for ``low_energy``)."""
    fitness_strategy = _as_fitness_strategy(fitness_strategy)

    if fitness_strategy != FitnessStrategy.LOW_ENERGY:

        def _fitness_key(item: tuple[float, Atoms]) -> float:
            val = get_fitness_from_atoms(item[1], default=-float("inf"))
            return float(val) if val is not None else -float("inf")

        all_minima.sort(
            key=_fitness_key,
            reverse=True,  # Higher fitness first
        )
        log_info_v(
            logger,
            "Sorted %d minima by %s fitness",
            len(all_minima),
            fitness_strategy,
            verbosity=verbosity,
        )
