"""Shared search-run context, DB lifecycle, timing, diversity, and minima helpers."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import typing
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.population import Population
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.constants import is_auto_sentinel, is_penalty_energy
from scgo.database import (
    close_data_connection,
    database_retry,
    load_reference_structures_cached,
)
from scgo.database.sync import PRESET_HPC
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.metadata.atoms import filter_by_tags, get_tag, set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.symmetry.policy import enforce_exact_symmetry, resolve_active_point_group
from scgo.system_types import (
    AdsorbateDefinition,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemPolicy,
    SystemType,
    get_system_policy,
    resolve_connectivity_factor,
    validate_system_type_settings,
)
from scgo.system_types.dedup_geometry import resolve_uniqueness_geometry
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.comparators import (
    PureInteratomicDistanceComparator,
    UniquenessSettings,
    create_geometry_comparator,
)
from scgo.utils.diversity_scorer import DiversityScorer
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    calculate_fitness,
    get_fitness_from_atoms,
    resolve_fitness_strategy,
    set_fitness_in_atoms,
)
from scgo.utils.helpers import extract_minima_from_database
from scgo.utils.logging import get_logger, log_info_v
from scgo.utils.timing_report import (
    build_timing_payload,
    cpu_non_relax_seconds_from_timings,
    emit_timing_data,
    log_timing_summary,
)
from scgo.utils.validation import validate_int_bounds

logger = get_logger(__name__)


@dataclass(frozen=True)
class ResolvedRunContext:
    """Shared fields resolved once at the start of a BH/GA run."""

    system_type: SystemType
    policy: SystemPolicy
    connectivity_factor: NormalizedConnectivityFactor
    fitness_strategy: FitnessStrategy


def resolve_exact_point_group(
    system_type: SystemType, target_point_group: str | None
) -> str | None:
    """Return active canonical point group when *system_type* enforces exact symmetry."""
    pg = resolve_active_point_group(target_point_group)
    return pg if (pg is not None and enforce_exact_symmetry(system_type)) else None


def resolve_validation_n_slab_deposit(
    system_type: SystemType,
    *,
    surface_config: SurfaceSystemConfig | None = None,
    n_fixed: int | None = None,
) -> int | None:
    """Resolve ``n_slab_deposit`` for structural gates (frozen prefix on slab-search types)."""
    if not get_system_policy(system_type).slab_is_search_target:
        return None
    if n_fixed is not None:
        return int(n_fixed)
    if surface_config is None:
        return None
    from scgo.surface.partition import resolve_slab_search_partition

    return int(resolve_slab_search_partition(surface_config).n_fixed)


def validate_and_resolve_run_context(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    fitness_strategy: str | FitnessStrategy | None = None,
    diversity_update_interval: int | None = None,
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
    resolved_fitness = resolve_fitness_strategy(fitness_strategy, allow_none=False)
    if (
        resolved_fitness == FitnessStrategy.DIVERSITY
        and diversity_update_interval is not None
    ):
        validate_int_bounds(
            "diversity_update_interval", diversity_update_interval, min_val=1
        )
    return ResolvedRunContext(
        system_type=system_type,
        policy=policy,
        connectivity_factor=resolved_cf,
        fitness_strategy=resolved_fitness,
    )


@dataclass(frozen=True)
class SurfacePartitionPlan:
    """Resolved slab/mobile split shared by BH and GA setup."""

    surface_config: SurfaceSystemConfig | None
    n_slab: int
    n_fixed: int
    n_mobile_slab: int
    n_slab_deposit: int | None
    search_composition: list[str]
    deposit_composition: list[str]


def resolve_surface_search_partition(
    *,
    system_type: SystemType,
    policy: SystemPolicy,
    surface_config: SurfaceSystemConfig | None,
    composition: Sequence[str],
    adsorbate_definition: AdsorbateDefinition | None = None,
    n_slab: int = 0,
    atoms: Atoms | None = None,
    prepare_slab_config: bool = False,
) -> SurfacePartitionPlan:
    """Resolve slab counts and mobile/deposit compositions for BH and GA."""
    all_syms = list(atoms.get_chemical_symbols()) if atoms is not None else None
    if not policy.uses_surface:
        comp = all_syms if all_syms is not None else list(composition)
        return SurfacePartitionPlan(None, 0, 0, 0, None, comp, list(comp))

    eff_cfg = surface_config
    n_mobile_slab = 0
    if eff_cfg is not None and n_slab > 0 and int(n_slab) != len(eff_cfg.slab):
        raise SCGOValidationError(
            f"n_slab={int(n_slab)} does not match len(surface_config.slab)="
            f"{len(eff_cfg.slab)} for system_type={system_type!r}; omit n_slab "
            "or pass len(surface_config.slab)."
        )
    if policy.slab_is_search_target:
        if eff_cfg is None:
            raise SCGOValidationError(
                f"system_type={system_type!r} requires surface_config."
            )
        from scgo.surface.partition import (
            prepare_slab_search_surface_config,
            resolve_slab_search_partition,
        )

        if prepare_slab_config:
            eff_cfg, part = prepare_slab_search_surface_config(eff_cfg)
        else:
            part = resolve_slab_search_partition(eff_cfg)
            if part.fixed_indices != tuple(range(part.n_fixed)):
                raise SCGOValidationError(
                    "surface_config.slab must be ordered [fixed...][mobile...] "
                    "for slab-as-search-target runs when prepare_slab_config=False; "
                    "call prepare_slab_search_surface_config(surface_config) first."
                )
        eff_n_slab = len(eff_cfg.slab)
        n_fixed, n_mobile_slab = int(part.n_fixed), int(part.n_mobile_slab)
        if all_syms is not None:
            search_comp, deposit_comp = all_syms[n_fixed:], all_syms[eff_n_slab:]
        else:
            from scgo.system_types.composition import resolve_search_mobile_composition

            search_comp = resolve_search_mobile_composition(
                system_type=system_type,
                composition=list(composition),
                surface_config=eff_cfg,
                adsorbate_definition=adsorbate_definition,
            )
            deposit_comp = (
                [str(s) for s in adsorbate_definition.adsorbate_symbols]
                if (policy.has_adsorbate and adsorbate_definition is not None)
                else []
            )
    else:
        if n_slab <= 0 and eff_cfg is None:
            raise SCGOValidationError(
                "Surface system type requires n_slab > 0 or surface_config."
            )
        eff_n_slab = int(n_slab) if n_slab > 0 else len(eff_cfg.slab)  # type: ignore[union-attr]
        n_fixed = eff_n_slab
        search_comp = all_syms[n_fixed:] if all_syms is not None else list(composition)
        deposit_comp = list(search_comp)

    n_slab_deposit = resolve_validation_n_slab_deposit(
        system_type,
        surface_config=eff_cfg,
        n_fixed=n_fixed if policy.slab_is_search_target else None,
    )
    return SurfacePartitionPlan(
        eff_cfg,
        eff_n_slab,
        n_fixed,
        n_mobile_slab,
        n_slab_deposit,
        search_comp,
        deposit_comp,
    )


def resolve_frozen_core_template(
    *,
    reference_core: Atoms | None,
    adsorbate_definition: AdsorbateDefinition | None,
    surface_mode: bool,
    slab_ref: Atoms | None,
    relax_bare_core: typing.Callable[[list[str]], tuple[float, Atoms]],
    skip_single_atom_relax: bool = False,
) -> Atoms | None:
    """Resolve and validate the frozen nanoparticle core template for BH/GA."""
    from scgo.cluster_adsorbate.constraints import resolve_reference_core_atoms

    if adsorbate_definition is None or not adsorbate_definition.core_symbols:
        raise SCGOValidationError(
            "freeze_core_geometry=True requires an adsorbate_definition with non-empty core_symbols."
        )
    core_symbols = [str(s) for s in adsorbate_definition.core_symbols]
    if reference_core is not None:
        return resolve_reference_core_atoms(
            reference_core,
            core_symbols=core_symbols,
            slab_ref=slab_ref if surface_mode else None,
        )
    if skip_single_atom_relax and len(core_symbols) < 2:
        return None
    energy, relaxed_core = relax_bare_core(core_symbols)
    if is_failed_relaxation(energy, relaxed_core):
        raise SCGORuntimeError(
            f"freeze_core_geometry=True failed to relax bare core template (energy={energy!r})."
        )
    return relaxed_core


def resolve_auto_relax_budget(
    niter_local_relaxation: int | str,
    *,
    composition: Sequence[str],
    system_type: SystemType,
    fmax: float,
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> int:
    """Resolve ``'auto'`` and validate ``niter_local_relaxation`` as a positive int."""
    if is_auto_sentinel(niter_local_relaxation, include_none=False):
        from scgo.system_types.composition import resolve_search_mobile_composition
        from scgo.utils.search_budget import auto_niter_local_relaxation

        policy = get_system_policy(system_type)
        comp_list = list(composition)
        mob_comp = (
            resolve_search_mobile_composition(
                system_type=system_type,
                composition=comp_list,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
            if (
                isinstance(surface_config, SurfaceSystemConfig)
                or not policy.slab_is_search_target
            )
            else comp_list
        )
        niter_local_relaxation = auto_niter_local_relaxation(
            mob_comp,
            system_type=system_type,
            fmax=float(fmax),
            adsorbate_definition=adsorbate_definition,
        )
    return validate_int_bounds(
        "niter_local_relaxation", niter_local_relaxation, min_val=1
    )


def resolve_auto_search_budgets(
    *,
    algorithm: typing.Literal["bh", "ga"],
    niter: int | str,
    niter_local_relaxation: int | str,
    composition: Sequence[str],
    system_type: SystemType,
    fmax: float,
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    population_size: int | str | None = None,
    n_slab: int = 0,
) -> tuple[int, int, int]:
    """Resolve ``'auto'`` iteration, population, and local-relaxation budgets."""
    comp_list = list(composition)
    policy = get_system_policy(system_type)
    if algorithm == "bh":
        eff_slab = (
            n_slab
            if n_slab > 0
            else (
                len(surface_config.slab)
                if isinstance(surface_config, SurfaceSystemConfig)
                else 0
            )
        )
        budget_comp = comp_list[eff_slab:] if policy.uses_surface else comp_list
        pop_out = 0
        if is_auto_sentinel(niter, include_none=False):
            from scgo.utils.search_budget import bh_auto_budget

            niter = bh_auto_budget(
                budget_comp,
                system_type=system_type,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
    else:
        if population_size is None:
            raise SCGOValidationError(
                "population_size is required for GA budget resolution."
            )
        budget_comp = comp_list
        if is_auto_sentinel(niter, include_none=False) or is_auto_sentinel(
            population_size, include_none=False
        ):
            from scgo.utils.search_budget import ga_auto_budget

            auto_pop, auto_gen = ga_auto_budget(
                budget_comp,
                system_type=system_type,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
            if is_auto_sentinel(niter, include_none=False):
                niter = auto_gen
            if is_auto_sentinel(population_size, include_none=False):
                population_size = auto_pop
        pop_out = validate_int_bounds("population_size", population_size, min_val=1)

    niter_int = validate_int_bounds("niter", niter, min_val=1)
    relax_int = resolve_auto_relax_budget(
        niter_local_relaxation,
        composition=budget_comp,
        system_type=system_type,
        fmax=float(fmax),
        surface_config=surface_config,
        adsorbate_definition=adsorbate_definition,
    )
    return niter_int, relax_int, pop_out


@contextlib.contextmanager
def open_search_db(da: typing.Any) -> Iterator[typing.Any]:
    """Guarantee rollback-on-exception and clean close for an ASE-GA DataConnection."""
    exc_occurred = False
    try:
        yield da
    except BaseException:
        exc_occurred = True
        raise
    finally:
        close_data_connection(da, rollback=exc_occurred)


def is_failed_relaxation(energy: float, atoms: Atoms) -> bool:
    """Return True when relaxation produced a penalty energy or non-finite positions."""
    return bool(
        is_penalty_energy(float(energy))
        or not bool(np.all(np.isfinite(atoms.get_positions())))
    )


def kill_candidate_if_present(da: typing.Any, atoms: Atoms) -> None:
    """Mark an unrelaxed/rejected candidate killed in *da* if it has a ``confid``."""
    confid = atoms.info.get("confid")
    if confid is not None:
        database_retry(
            functools.partial(da.kill_candidate, int(confid)),
            config=PRESET_HPC,
        )


def emit_search_timing(
    *,
    backend: str,
    kind: str,
    profile_t0: float,
    profile_timings: dict[str, typing.Any],
    extra_payload: dict[str, typing.Any],
    output_dir: str,
    timing_output_dir: str | None,
    write_timing_json: bool,
    timing_collector: list[dict[str, typing.Any]] | None,
    log: typing.Any,
    verbosity: int,
    extra_timings: dict[str, float] | None = None,
) -> None:
    """Finalize timing summary fields, log, and emit optional JSON/collector payload."""
    profile_timings["total_wall_s"] = perf_counter() - profile_t0
    profile_timings["kind"] = kind
    if extra_timings:
        profile_timings.update(extra_timings)
    profile_timings["cpu_non_relax_s"] = cpu_non_relax_seconds_from_timings(
        profile_timings
    )
    log_timing_summary(log, backend, profile_timings, verbosity=verbosity)
    timing_dir = timing_output_dir if timing_output_dir is not None else output_dir
    run_id_for_timing = os.path.basename(str(timing_dir).rstrip(os.sep))
    out_payload = build_timing_payload(
        backend=backend,
        timings_s=profile_timings,
        run_id=run_id_for_timing,
        extra=extra_payload,
    )
    emit_timing_data(
        out_payload,
        write_timing_json=write_timing_json,
        output_dir=output_dir,
        timing_output_dir=timing_output_dir,
        timing_collector=timing_collector,
    )


def collect_run_minima(
    da: typing.Any,
    *,
    run_id: str | None = None,
    operation_name: str | None = None,
) -> list[tuple[float, Atoms]]:
    """Load relaxed candidates, filter by ``run_id`` / ``ga_eligible``, return minima."""
    kwargs: dict[str, typing.Any] = {"config": PRESET_HPC}
    if operation_name is not None:
        kwargs["operation_name"] = operation_name

    candidates = database_retry(da.get_all_relaxed_candidates, **kwargs)
    if run_id is not None:
        candidates = filter_by_tags(candidates, run_id=run_id)
    candidates = [
        c for c in candidates if bool(get_tag(c, "ga_eligible", default=False))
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
    atoms.set_positions(pos, apply_constraint=False)


def _extract_cached_forces(
    atoms: Atoms, *, prefer_constrained: bool = False
) -> np.ndarray | None:
    """Return cached forces from ``atoms.calc.results`` or ``atoms.arrays`` if present.

    When ``prefer_constrained`` is True, checks ``atoms.arrays["forces"]`` first
    (where ``ensure_float64_forces`` / ``perform_local_relaxation`` store
    constraint-projected forces) before falling back to ``atoms.calc.results["forces"]``
    (raw PES forces on ASE ``SinglePointCalculator``).
    """
    if prefer_constrained and "forces" in atoms.arrays:
        return np.asarray(atoms.arrays["forces"], dtype=float).copy()
    if atoms.calc is not None:
        calc_results = getattr(atoms.calc, "results", None)
        if isinstance(calc_results, dict) and "forces" in calc_results:
            val = calc_results["forces"]
            if val is not None:
                return np.asarray(val, dtype=float).copy()
    if not prefer_constrained and "forces" in atoms.arrays:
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

    fitness_strategy = resolve_fitness_strategy(fitness_strategy, allow_none=False)
    delta_req = max(0.0, float(min_delta))

    if fitness_strategy != FitnessStrategy.LOW_ENERGY:
        finite_vals = [
            float(val)
            for a in population.pop
            if (val := get_fitness_from_atoms(a, default=None)) is not None
            and math.isfinite(float(val))
        ]
        if not finite_vals:
            return best_value, generations_without_improvement, False
        current = max(finite_vals)
        improved = best_value is None or current > best_value + delta_req
    else:
        finite_energies = [
            -float(raw)
            for a in population.pop
            if (raw := get_tag(a, "raw_score", default=None)) is not None
            and math.isfinite(float(raw))
        ]
        if not finite_energies:
            return best_value, generations_without_improvement, False
        current = min(finite_energies)
        improved = best_value is None or current < best_value - delta_req

    if improved:
        return current, 0, False

    updated_generations = generations_without_improvement + 1
    should_stop = (
        early_stopping_niter > 0 and updated_generations >= early_stopping_niter
    )
    return best_value, updated_generations, should_stop


def build_comparator_and_diversity(
    *,
    atoms: Atoms,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: AdsorbateDefinition | None,
    comparator_tol: float,
    comparator_pair_cor_max: float | str | None,
    comparator_component_weights: dict[str, float] | None,
    comparator_cross_weight: float,
    comparator_n_top: int | None,
    n_top_default: int,
    mobile_composition: list[str],
    fitness_strategy: str | FitnessStrategy,
    diversity_reference_db: str | None,
    diversity_max_references: int,
    output_dir: str,
    verbosity: int,
    logger: typing.Any,
) -> tuple[PureInteratomicDistanceComparator, DiversityScorer | None]:
    """Build the run uniqueness comparator and optional diversity scorer for BH/GA."""
    from scgo.system_types import resolve_structure_mic

    comp_mic = resolve_structure_mic(system_type, surface_config)
    effective_n_top = (
        int(comparator_n_top) if comparator_n_top is not None else n_top_default
    )
    user_geometry = UniquenessSettings(
        comparator_tol=comparator_tol,
        comparator_pair_cor_max=comparator_pair_cor_max,
        component_weights=comparator_component_weights,
        cross_weight=comparator_cross_weight,
    )
    if comparator_n_top is None:
        resolved_geo = resolve_uniqueness_geometry(
            system_type=system_type,
            n_atoms=len(atoms),
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
            settings=user_geometry,
            symbols=mobile_composition,
        )
        comparator = resolved_geo.build_comparator(n_top=effective_n_top, mic=comp_mic)
    else:
        comparator = create_geometry_comparator(
            n_top=effective_n_top,
            mic=comp_mic,
            settings=user_geometry,
            symbols=mobile_composition,
        )

    resolved_strategy = resolve_fitness_strategy(fitness_strategy, allow_none=False)
    if resolved_strategy != FitnessStrategy.DIVERSITY:
        return comparator, None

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
    reference_structures: list[Atoms] = load_reference_structures_cached(
        base_dir=output_dir,
        db_glob_pattern=diversity_reference_db,
        composition=list(atoms.get_chemical_symbols()),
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
            f"(pattern={diversity_reference_db!r} under {output_dir!r})"
        )

    return comparator, DiversityScorer(reference_structures, comparator)


def precompute_static_constraint_lists(
    *,
    surface_mode: bool,
    surface_config: SurfaceSystemConfig | None,
    n_slab: int,
    freeze_core_geometry: bool,
    freeze_adsorbate_internal_geometry: bool,
    adsorbate_definition: AdsorbateDefinition | None,
    adsorbate_fragment_templates: typing.Any = None,
) -> tuple[list[int], list[list[int]] | None]:
    """Precompute run-invariant FixAtoms indices and static FixBondLengths pairs."""
    from scgo.algorithms.partition_metadata import (
        normalize_adsorbate_fragment_templates,
    )
    from scgo.cluster_adsorbate.constraints import (
        independent_distance_pairs_for_fragment,
    )
    from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths
    from scgo.surface.constraints import attach_slab_constraints_from_surface_config
    from scgo.utils.validation import extract_fixatoms_indices

    eff_n_slab = int(n_slab) if surface_mode else 0
    fixed_set: set[int] = set()
    if (
        surface_mode
        and surface_config is not None
        and eff_n_slab > 0
        and len(surface_config.slab) == eff_n_slab
    ):
        slab_probe = surface_config.slab.copy()
        attach_slab_constraints_from_surface_config(slab_probe, surface_config)
        fixed_set.update(extract_fixatoms_indices(slab_probe))
    if freeze_core_geometry and adsorbate_definition is not None:
        n_core = len(adsorbate_definition.core_symbols)
        fixed_set.update(range(eff_n_slab, eff_n_slab + n_core))
    static_fix_atoms = sorted(fixed_set)

    if not freeze_adsorbate_internal_geometry or adsorbate_definition is None:
        return static_fix_atoms, []

    raw_lengths = adsorbate_definition.effective_fragment_lengths
    if not raw_lengths:
        return static_fix_atoms, []
    fragment_lengths = parse_positive_fragment_lengths(raw_lengths)
    templates = normalize_adsorbate_fragment_templates(
        adsorbate_fragment_templates, copy=False
    )

    pairs: list[list[int]] = []
    cursor = eff_n_slab + len(adsorbate_definition.core_symbols)
    for frag_idx, frag_len in enumerate(fragment_lengths):
        if frag_len == 2:
            pairs.append([cursor, cursor + 1])
        elif frag_len >= 3:
            if (
                templates is None
                or len(templates) != len(fragment_lengths)
                or len(templates[frag_idx]) != frag_len
            ):
                return static_fix_atoms, None
            for a, b in independent_distance_pairs_for_fragment(
                templates[frag_idx].get_positions(), cursor
            ):
                pairs.append([int(min(a, b)), int(max(a, b))])
        cursor += frag_len
    return static_fix_atoms, pairs


def resolve_stored_constraint_lists(
    atoms: Atoms,
    *,
    static_fix_atoms_indices: list[int],
    static_fix_bond_lengths_pairs: list[list[int]] | None,
    freeze_adsorbate_internal_geometry: bool,
    surface_mode: bool,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
    allow_dynamic_bond_fallback: bool = True,
) -> tuple[list[int], list[list[int]]]:
    """Extract persisted FixAtoms/FixBondLengths lists with static run fallbacks."""
    from scgo.algorithms.partition_metadata import extract_constraint_index_lists
    from scgo.cluster_adsorbate.constraints import compute_adsorbate_internal_bond_pairs

    lists = extract_constraint_index_lists(atoms)
    fix_atoms = lists["fix_atoms_indices"] or static_fix_atoms_indices
    fix_bonds = lists["fix_bond_lengths_pairs"]
    if not fix_bonds:
        if static_fix_bond_lengths_pairs is not None:
            fix_bonds = static_fix_bond_lengths_pairs
        elif freeze_adsorbate_internal_geometry and allow_dynamic_bond_fallback:
            fix_bonds = [
                [int(min(a, b)), int(max(a, b))]
                for a, b in compute_adsorbate_internal_bond_pairs(
                    atoms,
                    n_slab=(n_slab if surface_mode else 0),
                    adsorbate_definition=adsorbate_definition,
                )
            ]
    return [int(i) for i in fix_atoms], [[int(a), int(b)] for a, b in fix_bonds]


def sort_minima_by_fitness(
    all_minima: list[tuple[float, Atoms]],
    fitness_strategy: str | FitnessStrategy,
    logger: typing.Any,
    *,
    verbosity: int = 1,
    diversity_scorer: DiversityScorer | None = None,
) -> None:
    """Sort *all_minima* by fitness in place (no-op for ``low_energy``)."""
    fitness_strategy = resolve_fitness_strategy(fitness_strategy, allow_none=False)

    if fitness_strategy != FitnessStrategy.LOW_ENERGY:
        if (
            fitness_strategy == FitnessStrategy.DIVERSITY
            and diversity_scorer is not None
        ):
            for energy, atoms in all_minima:
                fitness = calculate_fitness(
                    energy=energy,
                    atoms=atoms,
                    strategy=fitness_strategy,
                    diversity_scorer=diversity_scorer,
                )
                set_fitness_in_atoms(atoms, fitness, fitness_strategy)

        def _fitness_key(item: tuple[float, Atoms]) -> float:
            val = get_fitness_from_atoms(item[1], default=-float("inf"))
            if val is None:
                return -float("inf")
            fval = float(val)
            return fval if math.isfinite(fval) else -float("inf")

        all_minima.sort(key=_fitness_key, reverse=True)
        log_info_v(
            logger,
            "Sorted %d minima by %s fitness",
            len(all_minima),
            fitness_strategy,
            verbosity=verbosity,
        )
