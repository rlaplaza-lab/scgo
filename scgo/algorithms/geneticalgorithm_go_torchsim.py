"""TorchSim-enhanced Genetic Algorithm global optimization for clusters.

Genetic Algorithm global optimization with batched relaxations (TorchSim for MLIPs,
ASE sequential batch relaxer for classical calculators). Database interaction
remains single-threaded to protect against SQLite locking issues.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, overload

import numpy as np

try:
    import torch
except ImportError:  # PyTorch ships with an MLIP extra; EMT runs do not need it.
    torch = None  # type: ignore[assignment]
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.optimize import FIRE
from ase.optimize.optimize import Optimizer
from ase_ga.data import DataConnection
from ase_ga.offspring_creator import OperationSelector
from ase_ga.utilities import get_all_atom_types
from tqdm import tqdm

from scgo.algorithms.ga_common import (
    ClusterStartGenerator,
    SurfaceClusterStartGenerator,
    SurfaceSlabStartGenerator,
    _extract_cached_forces,
    apply_adaptive_operator_params,
    apply_unary_exploration,
    compute_mutation_weights,
    create_ga_pairing,
    create_mutation_operators,
    draw_successful_mutation,
    extract_constraint_index_lists,
    ga_run_metadata_extras,
    log_early_stopping_info,
    maybe_apply_mobile_core_ads_tags,
    reseed_mutation_operator_rngs,
    resolve_run_uniqueness_comparator,
    select_population_class,
    setup_diversity_scorer,
    sort_minima_by_fitness,
    update_early_stopping_state_unified,
    validate_ga_common_params,
    validate_structure_for_ga_storage,
)
from scgo.algorithms.ga_cpu_gpu_pipeline import (
    TORCHSIM_BATCH_SIZE_MISMATCH,
    GpuRelaxResult,
    GpuRelaxWorker,
    relaxer_supports_cpu_gpu_pipeline,
    resolve_pipeline_chunk,
    run_double_buffered_with_worker,
)
from scgo.algorithms.result_collection import collect_run_minima
from scgo.algorithms.run_context import validate_and_resolve_run_context
from scgo.ase_ga_patches.cutandsplicepairing import (
    CutAndSplicePairing,
    DualCutAndSplicePairing,
    assert_offspring_integrity,
)
from scgo.ase_ga_patches.mutations._finalize import strip_parent_db_tags
from scgo.ase_ga_patches.population import Population
from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer
from scgo.calculators.torchsim_helpers import (
    TorchSimBatchRelaxer,
    build_torchsim_relaxer,
)
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.constraints import (
    prepare_atoms_for_local_relax,
    resolve_reference_core_atoms,
)
from scgo.cluster_adsorbate.rigid import enforce_frozen_adsorbate_geometry
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_DIVERSITY_MAX_REFERENCES,
    DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_LOCAL_RELAX_STEPS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    PENALTY_ENERGY,
    SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
    is_auto_sentinel,
)
from scgo.database import (
    close_data_connection,
    database_retry,
    setup_database,
)
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.database.sync import PRESET_HPC
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization import compute_cell_side, create_initial_cluster
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.initialization.geometry_helpers import reorder_cluster_to_composition
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    VACUUM_DEFAULT,
)
from scgo.metadata.atoms import get_tag, get_tags, set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import create_deposited_cluster
from scgo.symmetry.child_geometry import exact_operator_child_ok
from scgo.symmetry.constraints import PointGroupProjection
from scgo.symmetry.operators import (
    DualSymmetricPairing,
    FragmentThenStructuralPairing,
    SymmetricCorePairing,
    preserve_mutant_symmetry,
)
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    get_system_policy,
    resolve_physical_mic,
    resolve_search_mobile_composition,
    resolve_structure_mic,
    uses_surface,
    validate_cluster_adsorbate_targeting,
    validate_minimum_structure,
)
from scgo.utils.combine_atoms import copy_atoms, detach_atoms_info
from scgo.utils.comparators import EnergyAndStructureComparator
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    calculate_fitness,
    get_fitness_from_atoms,
    set_fitness_in_atoms,
)
from scgo.utils.geometric_prefilter import (
    fails_fast_geometric_prefilter,
)
from scgo.utils.helpers import resolve_energy_tolerance
from scgo.utils.logging import (
    drain_inductor_filelock_summary,
    get_logger,
    log_debug_v,
    log_info_v,
    should_show_progress,
)
from scgo.utils.mutation_weights import (
    decay_operator_credit,
    get_adaptive_mutation_config,
    snapshot_operator_credit,
)
from scgo.utils.parallel_workers import (
    resolve_n_jobs,
    resolve_n_jobs_for_tasks,
)
from scgo.utils.phase_logging import (
    compact_ga_ineligible_reason,
    format_count_of,
    log_generation_offspring_summaries,
    log_initial_population_summary,
    log_mutation_structure_yield,
    log_phase_subheader,
    log_relaxation_summary,
)
from scgo.utils.rng_helpers import (
    create_child_rng,
    ensure_rng_or_create,
    offspring_rng_triple,
)
from scgo.utils.timing_report import (
    accumulate_timing,
    build_timing_payload,
    cpu_non_relax_seconds_from_timings,
    emit_timing_data,
    ga_relax_seconds_from_timings,
    log_timing_summary,
)
from scgo.utils.torchsim_policy import (
    is_ml_calculator,
)
from scgo.utils.validation import (
    validate_composition,
    validate_integer,
    validate_positive,
)

logger = get_logger(__name__)


@overload
def _picklable_atoms_copy(atoms: Atoms) -> Atoms: ...


@overload
def _picklable_atoms_copy(atoms: None) -> None: ...


def _picklable_atoms_copy(atoms: Atoms | None) -> Atoms | None:
    """Return an Atoms copy safe for process-pool pickling (no calculator)."""
    if atoms is None:
        return None
    copied = copy_atoms(atoms)
    copied.calc = None
    return copied


def _mobile_only_copy(atoms: Atoms, n_frozen_prefix: int) -> Atoms:
    """Return only the trailing mobile atoms, dropping the frozen slab prefix.

    The slab is available in the worker via the cached pairing operator so it
    does not need to be transmitted per job.  ``info`` (including nested
    ``key_value_pairs`` and ``data``) is detached so ``confid`` travels with
    the frame without aliasing parent tag bags.
    """
    mobile = atoms[n_frozen_prefix:]
    mobile.info = atoms.info
    detach_atoms_info(mobile)
    mobile.calc = None
    return mobile


def _reconstruct_full_frame(mobile: Atoms, slab: Atoms) -> Atoms:
    """Reconstruct the full slab+mobile frame from a mobile-only job payload.

    The slab is taken from the cached pairing operator; mobile carries ``info``
    (including ``confid``) copied at job-build time.
    """
    full = slab + mobile
    full.info = dict(mobile.info)
    return full


def _picklable_fragment_templates(
    templates: AdsorbateFragmentInput | None,
) -> list[Atoms] | None:
    if templates is None:
        return None
    if isinstance(templates, Atoms):
        copied = _picklable_atoms_copy(templates)
        return [copied] if copied is not None else None
    out: list[Atoms] = []
    for frag in templates:
        copied = _picklable_atoms_copy(frag)
        if copied is not None:
            out.append(copied)
    return out or None


@dataclass(frozen=True)
class OffspringBuildContext:
    """Picklable snapshot of per-generation offspring build inputs."""

    atoms_template: Atoms
    n_to_optimize: int
    composition: list[str]
    blmin: dict
    system_type: SystemType
    n_slab: int
    n_frozen_prefix: int
    use_mic: bool
    slab_for_pairing: Atoms | None
    surface_normal_axis: int
    adsorbate_definition: AdsorbateDefinition | None
    validation: StructureValidationPolicy
    freeze_adsorbate_internal_geometry: bool
    adsorbate_fragment_templates: list[Atoms] | None
    surface_config: SurfaceSystemConfig | None
    adaptive_config: dict[str, Any]
    current_mutation_probability: float
    operators_list: list
    name_map: dict[str, int]
    operators_epoch: int
    fast_prefilter_enabled: bool = True
    freeze_core_geometry: bool = False
    reference_core_positions: np.ndarray | None = None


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


def _resolve_frozen_core_template(
    *,
    reference_core: Atoms | None,
    adsorbate_definition: AdsorbateDefinition | None,
    surface_mode: bool,
    surface_config: SurfaceSystemConfig | None,
    slab_ref: Atoms | None,
    n_slab: int,
    blmin: dict,
    vacuum: float,
    rng: np.random.Generator,
    active_relaxer: TorchSimBatchRelaxer | AseBatchRelaxer,
) -> Atoms:
    """Resolve and validate the canonical frozen nanoparticle core ``Atoms`` (length ``n_core``)."""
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

    if surface_mode:
        if slab_ref is None or surface_config is None:
            raise SCGOValidationError(
                "freeze_core_geometry=True in surface mode requires slab_ref and surface_config."
            )
        bare_seed = create_deposited_cluster(
            core_symbols,
            slab_ref,
            blmin,
            rng,
            surface_config,
            adsorbate_definition=None,
            verbosity=0,
        )
        if bare_seed is None:
            raise SCGORuntimeError(
                "freeze_core_geometry=True could not deposit an initial bare core seed."
            )
        prepared_bare = prepare_atoms_for_local_relax(
            bare_seed,
            surface_mode=True,
            surface_config=surface_config,
            n_slab=n_slab,
            freeze_adsorbate_internal_geometry=False,
            adsorbate_definition=None,
            adsorbate_fragment_templates=None,
        )
        [(_e_bare, relaxed_bare)] = active_relaxer.relax_batch([prepared_bare])
        return copy_atoms(relaxed_bare[n_slab:])

    bare_gas = create_initial_cluster(core_symbols, vacuum=vacuum, rng=rng, verbosity=0)
    bare_gas = reorder_cluster_to_composition(bare_gas, core_symbols)
    [(_e_gas, relaxed_gas)] = active_relaxer.relax_batch([bare_gas])
    return reorder_cluster_to_composition(relaxed_gas, core_symbols)


_OFFSPRING_WORKER_STATE: dict[str, Any] = {}


def _structural_pairing(pairing: Any) -> Any:
    """Unwrap opportunistic fragment wrapper to the cut-and-splice operator."""
    if isinstance(pairing, FragmentThenStructuralPairing):
        return pairing.structural
    return pairing


def _reseed_pairing_rng(pairing: Any, rng: np.random.Generator) -> None:
    if isinstance(pairing, FragmentThenStructuralPairing):
        pairing.fragment.rng = create_child_rng(rng)
        _reseed_pairing_rng(pairing.structural, rng)
        return
    if isinstance(pairing, DualCutAndSplicePairing):
        pairing.rng = create_child_rng(rng)
        pairing.primary.rng = create_child_rng(rng)
        pairing.exploratory.rng = create_child_rng(rng)
        return
    if isinstance(pairing, DualSymmetricPairing):
        pairing.rng = create_child_rng(rng)
        pairing.primary.rng = create_child_rng(rng)
        pairing.secondary.rng = create_child_rng(rng)
        return
    if isinstance(pairing, (CutAndSplicePairing, SymmetricCorePairing)):
        pairing.rng = create_child_rng(rng)


def _load_offspring_worker_state(ctx: OffspringBuildContext) -> None:
    """Build pairing and operators once per worker process / generation."""
    placeholder_rng = np.random.default_rng(0)
    pairing = create_ga_pairing(
        ctx.atoms_template,
        ctx.n_to_optimize,
        placeholder_rng,
        slab_atoms=ctx.slab_for_pairing,
        system_type=ctx.system_type,
        composition=ctx.composition,
        adsorbate_definition=ctx.adsorbate_definition,
        surface_normal_axis=ctx.surface_normal_axis,
        blmin=ctx.blmin,
        connectivity_factor=ctx.validation.connectivity_factor,
        target_point_group=ctx.validation.target_point_group,
        symmetry_tol=ctx.validation.symmetry_tol,
        symmetry_rmsd_max=ctx.validation.symmetry_rmsd_max,
        freeze_core_geometry=ctx.freeze_core_geometry,
    )
    _OFFSPRING_WORKER_STATE["operators_epoch"] = ctx.operators_epoch
    _OFFSPRING_WORKER_STATE["pairing"] = pairing
    _OFFSPRING_WORKER_STATE["operators"] = copy.deepcopy(ctx.operators_list)
    _OFFSPRING_WORKER_STATE["name_map"] = dict(ctx.name_map)
    _OFFSPRING_WORKER_STATE.pop("mutation_weights", None)
    # The full static context is retained so per-job payloads (which only carry
    # the dynamic adaptive_config / mutation probability / epoch) can resolve
    # the static pairing/operator inputs without being re-pickled each job.
    _OFFSPRING_WORKER_STATE["static_ctx"] = ctx


def _offspring_worker_bootstrap_init(ctx: OffspringBuildContext) -> None:
    _offspring_worker_init()
    _load_offspring_worker_state(ctx)


def _ensure_offspring_worker_state(ctx: OffspringBuildContext) -> None:
    if "pairing" not in _OFFSPRING_WORKER_STATE:
        _load_offspring_worker_state(ctx)
    elif _OFFSPRING_WORKER_STATE.get("operators_epoch") != ctx.operators_epoch:
        _OFFSPRING_WORKER_STATE["operators_epoch"] = ctx.operators_epoch
        _OFFSPRING_WORKER_STATE.pop("mutation_weights", None)


def _offspring_worker_init() -> None:
    """Limit BLAS threading in process-pool offspring workers."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _pairing_slab(pairing: Any) -> Atoms | None:
    """Return the slab held by the (possibly dual) pairing operator."""
    pairing = _structural_pairing(pairing)
    if isinstance(pairing, DualCutAndSplicePairing):
        return pairing.primary.slab if len(pairing.primary.slab) > 0 else None
    if isinstance(pairing, CutAndSplicePairing):
        return pairing.slab if len(pairing.slab) > 0 else None
    return None


def _pairing_last_attempt_count(pairing: Any) -> int:
    """Cuts tested by the last ``cross`` call, including a dual-pairing fallback."""
    return int(getattr(pairing, "last_attempt_count", 0))


def _build_offspring_worker(
    job: dict[str, Any],
) -> dict[str, Any]:
    """Build one GA offspring (crossover + optional mutation) in an isolated worker.

    The static build context (pairing, operator list, name map) is held in the
    worker process via ``_OFFSPRING_WORKER_STATE`` (loaded once at bootstrap or
    per generation for the in-process path). Only the lightweight per-job payload
    (parent frames, task seed, and the dynamic adaptive config / mutation
    probability / epoch) is pickled per ``submit``, avoiding the per-job pickle
    of the slab ``Atoms`` and the operator list.

    When ``job["mobile_only"]`` is True the parent frames contain only the
    trailing mobile atoms; the slab prefix is reattached here from the cached
    pairing operator before crossover and integrity checks.
    """
    ctx: OffspringBuildContext = _OFFSPRING_WORKER_STATE["static_ctx"]
    pairing_rng, operator_rng, decision_rng = offspring_rng_triple(job["task_seed"])
    setup_t0 = perf_counter()
    # Refresh adaptive operator params/weights once per generation (epoch) per
    # worker without rebuilding static pairing or deep-copying operators_list.
    if _OFFSPRING_WORKER_STATE.get("operators_epoch") != job["operators_epoch"]:
        _OFFSPRING_WORKER_STATE["operators_epoch"] = job["operators_epoch"]
        _OFFSPRING_WORKER_STATE.pop("mutation_weights", None)
    local_pairing = _OFFSPRING_WORKER_STATE["pairing"]
    _reseed_pairing_rng(local_pairing, pairing_rng)
    local_ops = _OFFSPRING_WORKER_STATE["operators"]
    reseed_mutation_operator_rngs(local_ops, operator_rng)
    name_map = _OFFSPRING_WORKER_STATE["name_map"]
    adaptive_config = job["adaptive_config"]
    if _OFFSPRING_WORKER_STATE.get("mutation_weights") is None:
        apply_adaptive_operator_params(local_ops, name_map, adaptive_config)
        _OFFSPRING_WORKER_STATE["mutation_weights"] = compute_mutation_weights(
            local_ops, name_map, adaptive_config
        )
    local_mutations = OperationSelector(
        _OFFSPRING_WORKER_STATE["mutation_weights"],
        local_ops,
        rng=decision_rng,
    )
    expl_p = adaptive_config.get("exploratory_crossover_probability")
    structural = _structural_pairing(local_pairing)
    if expl_p is not None and isinstance(structural, DualCutAndSplicePairing):
        structural.exploratory_probability = float(expl_p)
    operator_setup_s = perf_counter() - setup_t0
    index_to_name = {idx: name for name, idx in name_map.items()}
    mutation_trials: list[str] = []
    mutation_operator: str | None = None

    # Reconstruct full frames for surface runs where only mobile atoms were sent.
    if job.get("mobile_only"):
        _slab = _pairing_slab(local_pairing)
        if _slab is None or len(_slab) == 0:
            raise SCGORuntimeError(
                "mobile_only job received but pairing has no slab - "
                "reconstruction impossible"
            )
        a1_full = _reconstruct_full_frame(job["a1"], _slab)
        a2_full = _reconstruct_full_frame(job["a2"], _slab)
    else:
        a1_full = job["a1"]
        a2_full = job["a2"]

    crossover_s = 0.0
    pairing_attempt_count = 0
    mutation_s = 0.0
    mutation_applied = False
    mutation_requested = False
    child = None
    desc = None

    def _outcome(
        outcome_child: Atoms | None,
        outcome_desc: str | None,
        failure_reason: str | None,
        *,
        applied: bool,
        requested: bool,
        validation_error: str | None = None,
    ) -> dict[str, Any]:
        result = {
            "index": job["index"],
            "child": outcome_child,
            "desc": outcome_desc,
            "failure_reason": failure_reason,
            "mutation_applied": applied,
            "mutation_requested": requested,
            "operator_setup_s": operator_setup_s,
            "crossover_s": crossover_s,
            "mutation_s": mutation_s,
            "pairing_attempt_count": pairing_attempt_count,
            "mutation_trials": mutation_trials,
            "mutation_operator": mutation_operator,
        }
        if validation_error is not None:
            result["validation_error"] = validation_error
        return result

    def _enforce_frozen_geometries(cand: Atoms) -> None:
        if ctx.freeze_core_geometry and ctx.reference_core_positions is not None:
            _restore_frozen_core_frame(
                cand,
                n_slab=ctx.n_slab,
                reference_core_positions=ctx.reference_core_positions,
                surface_mode=uses_surface(ctx.system_type),
            )
        if ctx.freeze_adsorbate_internal_geometry:
            enforce_frozen_adsorbate_geometry(
                cand,
                n_slab=ctx.n_slab,
                adsorbate_definition=ctx.adsorbate_definition,
                fragment_templates=ctx.adsorbate_fragment_templates,
            )

    forced_mutation_only = bool(job.get("forced_mutation_only", False))
    if job.get("mutation_only") or forced_mutation_only:
        parent_confid = a1_full.info.get("confid")
        child = copy_atoms(a1_full)
        child.calc = None
        mutation_requested = True
        mutation_t0 = perf_counter()
        mutated, mutation_trials = apply_unary_exploration(
            local_ops, name_map, child, decision_rng
        )
        mutation_s = perf_counter() - mutation_t0
        if mutated is not None:
            child = mutated
            strip_parent_db_tags(child, parent_confid=parent_confid)
            mutation_applied = True
            mutation_operator = mutation_trials[-1]
            desc = f"mutation: {mutation_operator}"
        elif forced_mutation_only:
            # 1-member or symmetry-unpaired population: fall back to full
            # mutation selector rather than crossing a member with itself.
            mutation_t0 = perf_counter()
            mutated, fallback_trials = draw_successful_mutation(
                local_mutations,
                child,
                index_to_name,
            )
            mutation_s += perf_counter() - mutation_t0
            mutation_trials = [*mutation_trials, *fallback_trials]
            if mutated is not None:
                child = mutated
                strip_parent_db_tags(child, parent_confid=parent_confid)
                mutation_applied = True
                mutation_operator = mutation_trials[-1]
                desc = f"mutation: {mutation_operator}"
            else:
                return _outcome(
                    None,
                    None,
                    "mutation_failed",
                    applied=False,
                    requested=True,
                )
        else:
            # A failed twist or kick falls through to ordinary crossover.
            child = None
            mutation_trials = []
            mutation_requested = False
    crossover_prefiltered = False
    if not mutation_applied:
        crossover_t0 = perf_counter()
        child, desc = local_pairing.get_new_individual([a1_full, a2_full])
        crossover_s = perf_counter() - crossover_t0
        pairing_attempt_count = _pairing_last_attempt_count(local_pairing)
        if child is not None:
            creator = local_pairing
            if isinstance(local_pairing, FragmentThenStructuralPairing):
                creator = (
                    local_pairing.fragment
                    if isinstance(desc, str)
                    and desc.startswith("pairing: symmetry_fragment")
                    else local_pairing.structural
                )
            child = preserve_mutant_symmetry(child, creator=creator)
            if child is not None and not exact_operator_child_ok(creator, child):
                child = None
        if child is None:
            return _outcome(
                None, None, "pairing_failed", applied=False, requested=False
            )
        _enforce_frozen_geometries(child)
        if ctx.fast_prefilter_enabled and fails_fast_geometric_prefilter(
            child,
            ctx.blmin,
            n_slab=ctx.n_frozen_prefix,
            use_mic=ctx.use_mic,
        ):
            return _outcome(
                None, desc, "too_close_prefilter", applied=False, requested=False
            )
        crossover_prefiltered = True
        mutation_requested = bool(
            decision_rng.random() < job["current_mutation_probability"]
        )
        if mutation_requested:
            mutation_t0 = perf_counter()
            mutated, mutation_trials = draw_successful_mutation(
                local_mutations,
                child,
                index_to_name,
            )
            mutation_s = perf_counter() - mutation_t0
            if mutated is not None:
                child = mutated
                mutation_applied = True
                mutation_operator = mutation_trials[-1]
    if child is None:
        return _outcome(None, None, "pairing_failed", applied=False, requested=False)
    if mutation_applied or not crossover_prefiltered:
        _enforce_frozen_geometries(child)
        if ctx.fast_prefilter_enabled and fails_fast_geometric_prefilter(
            child,
            ctx.blmin,
            n_slab=ctx.n_frozen_prefix,
            use_mic=ctx.use_mic,
        ):
            return _outcome(
                None,
                desc,
                "too_close_prefilter",
                applied=mutation_applied,
                requested=mutation_requested,
            )
    maybe_apply_mobile_core_ads_tags(
        child,
        ctx.n_slab,
        ctx.composition,
        ctx.adsorbate_definition,
        ctx.system_type,
    )
    # Post-operator atom-count + stoichiometry guard (covers crossover + mutation).
    # Use the reconstructed full frame so the length check is against the full
    # slab+mobile count, not the mobile-only payload length.
    assert_offspring_integrity(child, a1_full)
    try:
        # Pre-relax geometric screen (raw frame); eligibility is decided post-relax
        # via validate_structure_for_ga_storage after canonicalization.
        validate_minimum_structure(
            child,
            system_type=ctx.system_type,
            surface_config=ctx.surface_config,
            n_slab=ctx.n_slab,
            adsorbate_definition=ctx.adsorbate_definition,
            validation=ctx.validation,
        )
    except (ValueError, SCGOValidationError) as exc:
        return _outcome(
            None,
            desc,
            "validation_failed",
            applied=mutation_applied,
            requested=mutation_requested,
            validation_error=str(exc),
        )
    return _outcome(
        child,
        desc,
        None,
        applied=mutation_applied,
        requested=mutation_requested,
    )


def _record_relax_batch_steps(
    relaxer: TorchSimBatchRelaxer | AseBatchRelaxer,
    profiling: dict[str, float] | None,
    counters: dict[str, int] | None,
    n_structures: int,
    *,
    steps_override: list[int] | None = None,
) -> None:
    steps_list = (
        list(steps_override)
        if steps_override is not None
        else list(getattr(relaxer, "last_batch_relax_steps", None) or [])
    )
    if not steps_list or profiling is None:
        return
    if len(steps_list) == n_structures:
        steps_sum = float(sum(float(s) for s in steps_list))
        steps_max = float(max(float(s) for s in steps_list))
    else:
        step_val = float(steps_list[0])
        steps_sum = step_val * n_structures
        steps_max = step_val
    profiling["relax_steps_sum"] = profiling.get("relax_steps_sum", 0.0) + steps_sum
    profiling["relax_steps_max"] = max(
        float(profiling.get("relax_steps_max", 0.0)), steps_max
    )
    if counters is not None:
        counters["relax_batches"] = counters.get("relax_batches", 0) + 1
        counters["relax_structures"] = counters.get("relax_structures", 0) + int(
            n_structures
        )


@dataclass(frozen=True)
class GAWriteContext:
    """Tunneled context for :func:`_write_relaxed_candidate`."""

    n_slab: int
    n_frozen_prefix: int
    composition: list[str] | None
    adsorbate_definition: AdsorbateDefinition | None
    system_type: SystemType
    surface_mode: bool
    surface_config: SurfaceSystemConfig | None
    validation: StructureValidationPolicy
    freeze_adsorbate_internal_geometry: bool = False
    freeze_core_geometry: bool = False
    adsorbate_fragment_templates: AdsorbateFragmentInput | None = None
    fitness_strategy: str = "low_energy"
    diversity_scorer: Any | None = None
    static_metadata_extras: dict[str, Any] | None = None


def _build_ga_write_context(
    *,
    n_slab: int,
    n_frozen_prefix: int,
    composition: list[str] | None,
    adsorbate_definition: AdsorbateDefinition | None,
    system_type: SystemType,
    surface_mode: bool,
    surface_config: SurfaceSystemConfig | None,
    validation: StructureValidationPolicy,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    adsorbate_fragment_templates: AdsorbateFragmentInput | None = None,
    fitness_strategy: str = "low_energy",
    diversity_scorer: Any | None = None,
) -> GAWriteContext:
    """Build a reusable :class:`GAWriteContext` with hoisted static metadata."""
    comp_meta = list(composition) if composition is not None else []
    static_meta = ga_run_metadata_extras(
        surface_config,
        n_slab,
        system_type,
        comp_meta,
        adsorbate_definition=adsorbate_definition,
    )
    return GAWriteContext(
        n_slab=n_slab,
        n_frozen_prefix=n_frozen_prefix,
        composition=composition,
        adsorbate_definition=adsorbate_definition,
        system_type=system_type,
        surface_mode=surface_mode,
        surface_config=surface_config,
        validation=validation,
        freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
        freeze_core_geometry=freeze_core_geometry,
        adsorbate_fragment_templates=adsorbate_fragment_templates,
        fitness_strategy=fitness_strategy,
        diversity_scorer=diversity_scorer,
        static_metadata_extras=static_meta,
    )


def _write_relaxed_candidate(
    da: DataConnection,
    original: Atoms,
    relaxed: Atoms,
    energy: float,
    ctx: GAWriteContext,
    *,
    generation: int | None = None,
    run_id: str | None = None,
) -> str | None:
    """Write a single relaxed candidate to the database.

    Returns the validation error string when the structure fails GA storage
    validation, or ``None`` when it is eligible for GA evolution.
    """
    original.set_cell(relaxed.get_cell(), scale_atoms=False)
    original.set_pbc(relaxed.get_pbc())
    original.set_positions(relaxed.get_positions())

    forces = _extract_cached_forces(relaxed)
    relaxed_pos = relaxed.get_positions()
    energy_finite = bool(math.isfinite(float(energy)))
    pos_finite = bool(np.all(np.isfinite(relaxed_pos)))
    non_finite_reason: str | None = None
    if not energy_finite or not pos_finite:
        non_finite_reason = (
            "non-finite relaxation energy"
            if not energy_finite
            else "non-finite relaxed positions"
        )
        logger.warning(
            "Rejecting relaxed candidate (%s; energy=%r); stamping penalty raw_score",
            non_finite_reason,
            energy,
        )
        relaxed_tags = dict(get_tags(relaxed) or {})
        relaxed_tags.pop("potential_energy", None)
        relaxed_tags.pop("raw_score", None)
        if relaxed_tags:
            set_tags(original, **relaxed_tags)
        kvp_orig = original.info.get("key_value_pairs")
        if isinstance(kvp_orig, dict):
            kvp_orig.pop("potential_energy", None)
            kvp_orig.pop("raw_score", None)
        # ASE DataConnection.add_relaxed_step asserts 'raw_score' in key_value_pairs,
        # so stamp finite penalty raw_score while omitting potential_energy and calc.
        set_tags(
            original,
            raw_score=-PENALTY_ENERGY,
            non_finite_energy=not energy_finite,
        )
    else:
        if forces is not None:
            original.arrays["forces"] = forces
        # Energy tags before validate so PG tags are not overwritten by stale ones.
        merged_tags = dict(get_tags(relaxed) or {})
        merged_tags["potential_energy"] = energy
        merged_tags["raw_score"] = -energy
        set_tags(original, **merged_tags)

    if ctx.composition is not None:
        maybe_apply_mobile_core_ads_tags(
            original,
            ctx.n_slab,
            ctx.composition,
            ctx.adsorbate_definition,
            ctx.system_type,
        )
    deposit = (
        ctx.n_frozen_prefix
        if get_system_policy(ctx.system_type).slab_is_search_target
        else None
    )
    if relaxed.constraints:
        # ASE DB cannot round-trip PointGroupProjection; relaxers re-attach it.
        kept = [
            c for c in relaxed.constraints if not isinstance(c, PointGroupProjection)
        ]
        original.set_constraint(copy.deepcopy(kept) if kept else [])

    validation_error = (
        non_finite_reason
        if non_finite_reason is not None
        else validate_structure_for_ga_storage(
            original,
            surface_mode=ctx.surface_mode,
            n_slab=ctx.n_slab,
            system_type=ctx.system_type,
            surface_config=ctx.surface_config,
            adsorbate_definition=ctx.adsorbate_definition,
            validation=replace(ctx.validation, n_slab_deposit=deposit),
            preserve_frame=ctx.freeze_core_geometry,
        )
    )
    set_tags(
        original,
        ga_eligible=(validation_error is None),
    )
    if validation_error is not None:
        set_tags(
            original,
            ga_ineligible_reason=validation_error,
        )

    constraint_lists = extract_constraint_index_lists(relaxed)
    fix_atoms_indices = constraint_lists["fix_atoms_indices"]
    fix_bond_lengths_pairs = constraint_lists["fix_bond_lengths_pairs"]
    need_fix_atoms = (
        ctx.surface_mode or ctx.freeze_core_geometry
    ) and not fix_atoms_indices
    need_fix_bonds = (
        ctx.freeze_adsorbate_internal_geometry and not fix_bond_lengths_pairs
    )
    if need_fix_atoms or need_fix_bonds:
        derived = prepare_atoms_for_local_relax(
            original,
            surface_mode=ctx.surface_mode,
            surface_config=ctx.surface_config,
            n_slab=ctx.n_slab,
            freeze_adsorbate_internal_geometry=ctx.freeze_adsorbate_internal_geometry,
            freeze_core_geometry=ctx.freeze_core_geometry,
            adsorbate_definition=ctx.adsorbate_definition,
            adsorbate_fragment_templates=ctx.adsorbate_fragment_templates,
        )
        derived_lists = extract_constraint_index_lists(derived)
        if need_fix_atoms:
            fix_atoms_indices = derived_lists["fix_atoms_indices"]
        if need_fix_bonds:
            fix_bond_lengths_pairs = derived_lists["fix_bond_lengths_pairs"]
    if ctx.static_metadata_extras is not None:
        extra: dict[str, Any] = dict(ctx.static_metadata_extras)
        extra["fix_atoms_indices_json"] = [int(i) for i in fix_atoms_indices]
        extra["fix_bond_lengths_pairs_json"] = [
            [int(a), int(b)] for a, b in fix_bond_lengths_pairs
        ]
    else:
        comp_meta = list(ctx.composition) if ctx.composition is not None else []
        extra = ga_run_metadata_extras(
            ctx.surface_config,
            ctx.n_slab,
            ctx.system_type,
            comp_meta,
            adsorbate_definition=ctx.adsorbate_definition,
            fix_atoms_indices=fix_atoms_indices,
            fix_bond_lengths_pairs=fix_bond_lengths_pairs,
        )
    eff_generation = (
        generation
        if generation is not None
        else get_tag(original, "generation", default=None)
    )
    set_tags(
        original,
        generation=eff_generation,
        run_id=run_id,
        **extra,
    )

    if non_finite_reason is not None:
        fitness = -PENALTY_ENERGY
    else:
        fitness = calculate_fitness(
            energy=energy,
            atoms=original,
            strategy=ctx.fitness_strategy,
            diversity_scorer=ctx.diversity_scorer,
        )
    set_fitness_in_atoms(original, fitness, ctx.fitness_strategy)

    if non_finite_reason is not None:
        original.calc = None
    elif forces is not None and bool(np.all(np.isfinite(forces))):
        original.calc = SinglePointCalculator(original, energy=energy, forces=forces)
    else:
        original.calc = SinglePointCalculator(original, energy=energy)
    da.add_relaxed_step(original)
    return validation_error


_META_COLS = {"include_data": False, "columns": ["id", "mtime", "key_value_pairs"]}


def _read_candidate_batch(
    da: DataConnection,
    to_take: int | None,
    *,
    run_id: str | None = None,
) -> list[Atoms]:
    """Read a batch of unrelaxed candidates under a single DB connection.

    Uses metadata-only (no blob) indexed ``relaxed`` / ``queued`` / ``extinct``
    filters to build the exclusion set, then ``get_atoms`` only for the taken
    gaids. This avoids deserializing position / force blobs for every row on
    every call.

    Rows without a ``gaid`` (e.g. the stoichiometry template row written at
    database setup) are skipped. A gaid is excluded when *any* of its rows is
    relaxed, queued, or extinct, because ``add_relaxed_step`` appends a new
    ``relaxed=1`` row and leaves the original ``relaxed=0`` row in place. Up to
    ``to_take`` gaids, sorted by gaid, are returned as ``Atoms`` with
    ``confid`` set.
    """
    with da.c:
        excluded_gaids: set[int] = set()
        for flag in ("relaxed", "queued", "extinct"):
            for r in da.c.select(**{flag: 1, **_META_COLS}):
                gaid = getattr(r, "gaid", None)
                if gaid is not None:
                    excluded_gaids.add(int(gaid))

        rows_by_gaid: dict[int, list] = {}
        for r in da.c.select(relaxed=0, **_META_COLS):
            gaid = getattr(r, "gaid", None)
            if gaid is None:
                continue
            if run_id is not None:
                kvp = getattr(r, "key_value_pairs", None)
                row_rid = (
                    kvp.get("run_id")
                    if isinstance(kvp, dict)
                    else getattr(r, "run_id", None)
                )
                if row_rid is not None and row_rid != run_id:
                    continue
            gaid_i = int(gaid)
            if gaid_i in excluded_gaids:
                continue
            rows_by_gaid.setdefault(gaid_i, []).append(r)

        all_gaids = sorted(rows_by_gaid.keys())
        gaids = all_gaids if to_take is None else all_gaids[:to_take]
        out: list[Atoms] = []
        for gaid in gaids:
            latest = max(rows_by_gaid[gaid], key=lambda row: (row.mtime, row.id))
            atoms = da.get_atoms(latest.id)
            atoms.info["confid"] = gaid
            atoms.info.setdefault("data", {})
            out.append(atoms)
        return out


def _eligible_mutation_operator(
    atoms: Atoms,
    validation_error: str | None = None,
) -> str | None:
    """Operator to credit. Validation failures are not duplicate evidence."""
    if validation_error is not None:
        return None
    operator_name = get_tag(atoms, "mutation_operator", default=None)
    if isinstance(operator_name, str) and operator_name:
        return operator_name
    return None


def _credit_unique_operators(
    eligible: list[Atoms],
    population: Population,
    stats: dict[str, dict[str, float | int]],
) -> None:
    """Credit relaxed mutants that entered the population (novel isomers + energy improvements)."""
    pop_members = {
        member.info.get("confid"): member
        for member in population.pop
        if member.info.get("confid") is not None
    }
    best_confid = (
        population.pop[0].info.get("confid") if len(population.pop) > 0 else None
    )
    for atoms in eligible:
        name = get_tag(atoms, "mutation_operator", default=None)
        if not isinstance(name, str) or not name:
            continue
        bucket = stats.setdefault(
            name,
            {
                "trials": 0.0,
                "unique": 0.0,
                "improved": 0.0,
                "raw_trials": 0,
                "raw_unique": 0,
            },
        )
        cid = atoms.info.get("confid")
        member = pop_members.get(cid)
        if member is not None:
            entered_unique = bool(
                member.info.get(
                    "_scgo_entered_unique",
                    int(member.info.get("looks_like", 0)) == 0,
                )
            )
            if entered_unique:
                bucket["unique"] = float(bucket.get("unique", 0.0)) + 1.0
                bucket["raw_unique"] = int(bucket.get("raw_unique", 0)) + 1
            else:
                bonus = 1.5 if (cid is not None and cid == best_confid) else 1.0
                bucket["improved"] = float(bucket.get("improved", 0.0)) + bonus
                bucket["unique"] = float(bucket.get("unique", 0.0)) + 0.5


def _prepare_candidates_for_relax(
    batch: list[Atoms],
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    n_slab: int,
    freeze_adsorbate_internal_geometry: bool,
    adsorbate_definition: AdsorbateDefinition | None,
    adsorbate_fragment_templates: AdsorbateFragmentInput | None,
    freeze_core_geometry: bool = False,
) -> list[Atoms]:
    """Map DB-linked candidates to frames ready for ``relaxer.relax_batch``."""
    surface_mode = uses_surface(system_type)
    return [
        prepare_atoms_for_local_relax(
            cand,
            surface_mode=surface_mode,
            surface_config=surface_config,
            n_slab=n_slab,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_templates=adsorbate_fragment_templates,
        )
        for cand in batch
    ]


def _commit_relaxed_batch(
    da: DataConnection,
    batch: list[Atoms],
    relaxed_results: list[tuple[float, Atoms]],
    *,
    population: Population | None = None,
    generation: int | None = None,
    run_id: str | None = None,
    surface_config: SurfaceSystemConfig | None = None,
    n_slab: int = 0,
    n_frozen_prefix: int = 0,
    system_type: SystemType = "gas_cluster",
    profiling: dict[str, float] | None = None,
    composition: list[str] | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    adsorbate_fragment_templates: AdsorbateFragmentInput | None = None,
    operator_credit: dict[str, dict[str, float | int]] | None = None,
    fitness_strategy: str = "low_energy",
    diversity_scorer: Any | None = None,
    write_ctx: GAWriteContext | None = None,
    eligible_out: list[Atoms] | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Write relaxed results to the DB and optionally update the population.

    Must run on the main (SQLite-owning) thread. Structures that fail validation
    are persisted but marked ineligible for GA evolution.
    """
    if len(relaxed_results) != len(batch):
        raise SCGORuntimeError(TORCHSIM_BATCH_SIZE_MISMATCH)

    surface_mode = uses_surface(system_type)
    resolved_write_ctx = (
        write_ctx
        if write_ctx is not None
        else _build_ga_write_context(
            n_slab=n_slab,
            n_frozen_prefix=n_frozen_prefix,
            composition=composition,
            adsorbate_definition=adsorbate_definition,
            system_type=system_type,
            surface_mode=surface_mode,
            surface_config=surface_config,
            validation=validation,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_fragment_templates=adsorbate_fragment_templates,
            fitness_strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
        )
    )
    successful_count = 0
    ineligible_count = 0
    ineligible_reasons: dict[str, int] = {}
    eligible_relaxed: list[Atoms] = []
    relaxed_operator_names: list[str] = []

    def _write_batch_under_connection() -> None:
        """Write relaxed results under a single connection."""
        nonlocal \
            ineligible_count, \
            successful_count, \
            ineligible_reasons, \
            eligible_relaxed, \
            relaxed_operator_names
        successful_count = 0
        ineligible_count = 0
        ineligible_reasons = {}
        eligible_relaxed = []
        relaxed_operator_names = []
        with da.c:
            for idx, (original, (energy, relaxed)) in enumerate(
                zip(batch, relaxed_results, strict=True)
            ):
                validation_error = _write_relaxed_candidate(
                    da,
                    original,
                    relaxed,
                    energy,
                    resolved_write_ctx,
                    generation=generation,
                    run_id=run_id,
                )
                operator_name = _eligible_mutation_operator(original, validation_error)
                if operator_name is not None:
                    relaxed_operator_names.append(operator_name)
                if validation_error is not None:
                    ineligible_count += 1
                    reason = compact_ga_ineligible_reason(validation_error)
                    ineligible_reasons[reason] = ineligible_reasons.get(reason, 0) + 1
                    label = (
                        "Offspring"
                        if (generation is not None and generation > 0)
                        else "Initial candidate"
                    )
                    logger.debug(
                        "%s %s failed validation after relaxation; storing "
                        "but excluding from GA population: %s",
                        label,
                        format_count_of(idx + 1, len(batch)),
                        validation_error,
                    )
                else:
                    successful_count += 1
                    eligible_relaxed.append(original)

    t0 = perf_counter()
    database_retry(
        _write_batch_under_connection,
        config=PRESET_HPC,
        operation_name="write_relaxed_batch",
    )
    if profiling is not None:
        profiling["db_write_s"] = profiling.get("db_write_s", 0.0) + (
            perf_counter() - t0
        )

    if operator_credit is not None:
        for operator_name in relaxed_operator_names:
            bucket = operator_credit.setdefault(
                operator_name,
                {
                    "trials": 0.0,
                    "unique": 0.0,
                    "improved": 0.0,
                    "raw_trials": 0,
                    "raw_unique": 0,
                },
            )
            bucket["trials"] = float(bucket.get("trials", 0.0)) + 1.0
            bucket["raw_trials"] = int(bucket.get("raw_trials", 0)) + 1
    if eligible_out is not None:
        eligible_out.extend(eligible_relaxed)
    if population is not None:
        t0 = perf_counter()
        population.update(new_cand=eligible_relaxed)
        if operator_credit is not None:
            _credit_unique_operators(eligible_relaxed, population, operator_credit)
        if profiling is not None:
            profiling["population_update_s"] = profiling.get(
                "population_update_s", 0.0
            ) + (perf_counter() - t0)

    return (successful_count, ineligible_count, ineligible_reasons)


def _relax_unrelaxed_candidates(
    da: DataConnection,
    relaxer: TorchSimBatchRelaxer | AseBatchRelaxer,
    *,
    population: Population | None = None,
    max_batch: int | None = None,
    generation: int | None = None,
    run_id: str | None = None,
    surface_config: SurfaceSystemConfig | None = None,
    n_slab: int = 0,
    n_frozen_prefix: int = 0,
    system_type: SystemType = "gas_cluster",
    profiling: dict[str, float] | None = None,
    counters: dict[str, int] | None = None,
    composition: list[str] | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    validation: StructureValidationPolicy,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    adsorbate_fragment_templates: AdsorbateFragmentInput | None = None,
    operator_credit: dict[str, dict[str, float | int]] | None = None,
    fitness_strategy: str = "low_energy",
    diversity_scorer: Any | None = None,
    write_ctx: GAWriteContext | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Drain all pending unrelaxed candidates in chunks of ``max_batch``.

    Performs at most one ``population.update`` across all chunks so generational
    semantics and ``diversity_update_interval`` stay independent of chunk size.

    Returns:
        Tuple of (GA-eligible count, ineligible count, compact ineligible
        reason counts) across all chunks drained by this call.
    """
    surface_mode = uses_surface(system_type)
    resolved_write_ctx = (
        write_ctx
        if write_ctx is not None
        else _build_ga_write_context(
            n_slab=n_slab,
            n_frozen_prefix=n_frozen_prefix,
            composition=composition,
            adsorbate_definition=adsorbate_definition,
            system_type=system_type,
            surface_mode=surface_mode,
            surface_config=surface_config,
            validation=validation,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_fragment_templates=adsorbate_fragment_templates,
            fitness_strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
        )
    )
    total_eligible = 0
    total_ineligible = 0
    total_reasons: dict[str, int] = {}
    all_eligible_atoms: list[Atoms] = []

    while True:
        # Avoid a separate get_number_of_unrelaxed_candidates call (three blob selects);
        # _read_candidate_batch does the same three selects metadata-only.
        t0 = perf_counter()
        batch = database_retry(
            lambda: _read_candidate_batch(da, max_batch, run_id=run_id),
            config=PRESET_HPC,
            operation_name="read_candidate_batch",
        )
        if profiling is not None:
            profiling["db_read_s"] = profiling.get("db_read_s", 0.0) + (
                perf_counter() - t0
            )

        if not batch:
            break

        t0 = perf_counter()
        prepared = _prepare_candidates_for_relax(
            batch,
            system_type=system_type,
            surface_config=surface_config,
            n_slab=n_slab,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_templates=adsorbate_fragment_templates,
        )
        relaxed_results = relaxer.relax_batch(prepared)
        if profiling is not None:
            profiling["relax_batch_s"] = profiling.get("relax_batch_s", 0.0) + (
                perf_counter() - t0
            )
        _record_relax_batch_steps(relaxer, profiling, counters, len(batch))

        ok, bad, reasons = _commit_relaxed_batch(
            da,
            batch,
            relaxed_results,
            population=None,
            generation=generation,
            run_id=run_id,
            surface_config=surface_config,
            n_slab=n_slab,
            n_frozen_prefix=n_frozen_prefix,
            system_type=system_type,
            profiling=profiling,
            composition=composition,
            adsorbate_definition=adsorbate_definition,
            validation=validation,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_fragment_templates=adsorbate_fragment_templates,
            operator_credit=operator_credit,
            fitness_strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
            write_ctx=resolved_write_ctx,
            eligible_out=all_eligible_atoms,
        )
        total_eligible += ok
        total_ineligible += bad
        for reason, count in reasons.items():
            total_reasons[reason] = total_reasons.get(reason, 0) + count

        if max_batch is None or len(batch) < max_batch:
            break

    if population is not None and (total_eligible > 0 or total_ineligible > 0):
        t0 = perf_counter()
        population.update(new_cand=all_eligible_atoms)
        if operator_credit is not None:
            _credit_unique_operators(all_eligible_atoms, population, operator_credit)
        if profiling is not None:
            profiling["population_update_s"] = profiling.get(
                "population_update_s", 0.0
            ) + (perf_counter() - t0)

    return (total_eligible, total_ineligible, total_reasons)


@dataclass
class _OffspringWaveState:
    """Mutable counters shared across offspring waves within one generation."""

    created: int = 0
    attempts: int = 0
    max_attempts: int = 0
    n_offspring: int = 0
    parents_exhausted: bool = False
    parent_selection_misses: int = 0
    max_parent_selection_misses: int = 0
    t_parent_select_s: float = 0.0
    t_operator_setup_s: float = 0.0
    t_crossover_s: float = 0.0
    t_mutation_s: float = 0.0
    t_db_unrelaxed_s: float = 0.0
    t_parallel_wall_s: float = 0.0
    worker_failure_types: dict[str, int] = field(default_factory=dict)
    retry_failure_reasons: dict[str, int] = field(default_factory=dict)
    pairing_cuts: int = 0
    all_job_results: list[dict[str, Any]] = field(default_factory=list)
    total_crossover_jobs: int = 0
    consecutive_failed_waves: int = 0
    worker_failures_aborted: bool = False

    @property
    def production_done(self) -> bool:
        return (
            self.created >= self.n_offspring
            or self.attempts >= self.max_attempts
            or self.parents_exhausted
            or self.worker_failures_aborted
        )


def _build_offspring_jobs_for_wave(
    *,
    state: _OffspringWaveState,
    population: Population,
    offspring_ctx: OffspringBuildContext,
    rng: np.random.Generator,
    jobs_target: int,
    generation: int,
) -> list[dict[str, Any]]:
    """Select parents and assemble up to ``jobs_target`` offspring job payloads."""
    jobs: list[dict[str, Any]] = []
    exact_target = (
        normalize_point_group(offspring_ctx.validation.target_point_group)
        if enforce_exact_symmetry(offspring_ctx.system_type)
        else None
    )
    for _ in range(jobs_target):
        t0 = perf_counter()
        if exact_target is not None:
            n_core = (
                int(offspring_ctx.adsorbate_definition.n_core)
                if offspring_ctx.adsorbate_definition is not None
                else None
            )
            candidates = population.get_two_symmetric_candidates(
                point_group=exact_target,
                tol=float(offspring_ctx.validation.symmetry_tol),
                rmsd_max=float(offspring_ctx.validation.symmetry_rmsd_max),
                n_slab=offspring_ctx.n_slab,
                n_core=n_core,
                adsorbate_definition=offspring_ctx.adsorbate_definition,
            )
        else:
            candidates = population.get_two_candidates()
        state.t_parent_select_s += perf_counter() - t0
        forced_mutation_only = False
        pop_members: list[Atoms] = list(getattr(population, "pop", ()))
        if candidates is None and (
            (exact_target is None and len(pop_members) == 1)
            or (exact_target is not None and len(pop_members) >= 1)
        ):
            chosen = (
                pop_members[0]
                if len(pop_members) == 1
                else pop_members[int(rng.integers(0, len(pop_members)))]
            )
            sole = copy_atoms(chosen)
            candidates = (sole, sole)
            forced_mutation_only = True
        if candidates is None:
            state.parent_selection_misses += 1
            if state.parent_selection_misses >= state.max_parent_selection_misses:
                logger.warning(
                    "Generation %s: %d consecutive empty parent "
                    "selections; ending generation early",
                    generation,
                    state.parent_selection_misses,
                )
                state.parents_exhausted = True
                break
            continue
        state.parent_selection_misses = 0
        state.attempts += 1
        a1, a2 = candidates
        task_seed = int(rng.integers(0, 2**31 - 1))
        nfp = offspring_ctx.n_frozen_prefix
        if nfp > 0:
            a1_job = _mobile_only_copy(a1, nfp)
            a2_job = _mobile_only_copy(a2, nfp)
        else:
            a1_job = copy_atoms(a1)
            a1_job.calc = None
            a2_job = copy_atoms(a2)
            a2_job.calc = None
        unary_fraction = float(
            offspring_ctx.adaptive_config.get("unary_offspring_fraction", 0.0)
        )
        jobs.append(
            {
                "index": len(jobs),
                "a1": a1_job,
                "a2": a2_job,
                "mobile_only": nfp > 0,
                "mutation_only": forced_mutation_only
                or (unary_fraction > 0.0 and float(rng.random()) < unary_fraction),
                "forced_mutation_only": forced_mutation_only,
                "task_seed": task_seed,
                "operators_epoch": offspring_ctx.operators_epoch,
                "adaptive_config": offspring_ctx.adaptive_config,
                "current_mutation_probability": (
                    offspring_ctx.current_mutation_probability
                ),
            }
        )
    return jobs


def _record_offspring_worker_failure(
    state: _OffspringWaveState,
    exc: BaseException,
    worker_exceptions: list[BaseException],
    *,
    log_traceback: bool,
) -> None:
    err_name = type(exc).__name__
    state.worker_failure_types[err_name] = (
        state.worker_failure_types.get(err_name, 0) + 1
    )
    reason = f"worker_exception_{err_name}"
    state.retry_failure_reasons[reason] = state.retry_failure_reasons.get(reason, 0) + 1
    worker_exceptions.append(exc)
    if log_traceback:
        logger.exception(
            "Offspring crossover/mutation worker failed (%s)",
            err_name,
        )
    else:
        logger.debug(
            "Offspring crossover/mutation worker failed (%s): %s",
            err_name,
            exc,
        )


def _execute_offspring_jobs(
    *,
    jobs: list[dict[str, Any]],
    state: _OffspringWaveState,
    n_jobs_offspring: int,
    offspring_executor: ProcessPoolExecutor | None,
    generation: int,
    profile_counters: dict[str, int],
) -> dict[int, dict[str, Any]]:
    """Run offspring jobs in-process or via the ProcessPool; update ``state``."""
    if not jobs:
        return {}
    n_workers = resolve_n_jobs_for_tasks(n_jobs_offspring, len(jobs))
    t_parallel = perf_counter()
    job_results: dict[int, dict[str, Any]] = {}
    worker_exceptions: list[BaseException] = []
    wave_failures = 0

    def _consume_result(result: dict[str, Any]) -> None:
        job_results[result["index"]] = result

    def _handle_exc(exc: BaseException) -> None:
        nonlocal wave_failures
        first = wave_failures == 0
        wave_failures += 1
        _record_offspring_worker_failure(
            state,
            exc,
            worker_exceptions,
            log_traceback=first,
        )

    expected_worker_errors = (SCGOValidationError, ValueError, np.linalg.LinAlgError)
    if n_workers == 1:
        for job in jobs:
            try:
                _consume_result(_build_offspring_worker(job))
            except expected_worker_errors as exc:
                _handle_exc(exc)
    else:
        if offspring_executor is None:
            raise SCGORuntimeError(
                "offspring_executor is None but n_jobs_offspring > 1"
            )
        futures = [
            offspring_executor.submit(_build_offspring_worker, job) for job in jobs
        ]
        for future in as_completed(futures):
            try:
                _consume_result(future.result())
            except expected_worker_errors as exc:
                _handle_exc(exc)

    state.total_crossover_jobs += len(job_results)
    state.all_job_results.extend(job_results.values())
    if jobs and not job_results and wave_failures == len(jobs):
        state.consecutive_failed_waves += 1
        if state.consecutive_failed_waves >= 2:
            state.worker_failures_aborted = True
            logger.warning(
                "Generation %s: %d consecutive full offspring waves failed "
                "with 100%% worker exceptions (%s); ending generation early",
                generation,
                state.consecutive_failed_waves,
                state.worker_failure_types,
            )
    elif job_results:
        state.consecutive_failed_waves = 0
    state.t_parallel_wall_s += perf_counter() - t_parallel
    if wave_failures:
        profile_counters["offspring_worker_failures"] = (
            profile_counters.get("offspring_worker_failures", 0) + wave_failures
        )
        if wave_failures >= max(3, len(jobs) // 2) or not job_results:
            logger.warning(
                "Generation %s offspring worker failures: %s (%s)",
                generation,
                format_count_of(wave_failures, len(jobs)),
                state.worker_failure_types,
            )
    return job_results


def _collect_successful_children_from_jobs(
    *,
    jobs: list[dict[str, Any]],
    job_results: dict[int, dict[str, Any]],
    state: _OffspringWaveState,
) -> list[tuple[Atoms, str]]:
    """Accumulate timing and return ``(child, desc)`` pairs up to ``n_offspring``."""
    pending_inserts: list[tuple[Atoms, str]] = []
    for idx in range(len(jobs)):
        if state.created + len(pending_inserts) >= state.n_offspring:
            break
        result = job_results.get(idx)
        if result is None:
            continue
        state.t_operator_setup_s += float(result["operator_setup_s"])
        state.t_crossover_s += float(result["crossover_s"])
        state.t_mutation_s += float(result["mutation_s"])
        state.pairing_cuts += int(result.get("pairing_attempt_count", 0))
        child = result["child"]
        if child is None:
            reason = result.get("failure_reason") or "unknown"
            state.retry_failure_reasons[reason] = (
                state.retry_failure_reasons.get(reason, 0) + 1
            )
            continue
        operator_name = result.get("mutation_operator")
        if operator_name:
            set_tags(child, mutation_operator=str(operator_name))
        pending_inserts.append((child, result["desc"]))
    return pending_inserts


def _insert_unrelaxed_offspring(
    da: DataConnection,
    pending_inserts: list[tuple[Atoms, str]],
    state: _OffspringWaveState,
    *,
    run_id: str | None = None,
) -> list[Atoms]:
    """Insert successful children as unrelaxed candidates; return DB-linked atoms."""
    remaining_slots = max(0, state.n_offspring - state.created)
    to_insert = pending_inserts[:remaining_slots]
    if not to_insert:
        return []

    def _insert_batch_under_connection() -> list[Atoms]:
        batch_inserted: list[Atoms] = []
        with da.c:
            for child, desc in to_insert:
                cand = copy_atoms(child)
                if run_id is not None:
                    set_tags(cand, run_id=run_id)
                da.add_unrelaxed_candidate(cand, description=desc)
                batch_inserted.append(cand)
        return batch_inserted

    t0 = perf_counter()
    inserted: list[Atoms] = database_retry(
        _insert_batch_under_connection,
        config=PRESET_HPC,
        operation_name="add_unrelaxed_offspring",
    )
    state.created += len(inserted)
    state.t_db_unrelaxed_s += perf_counter() - t0
    return inserted


def _run_offspring_wave(
    *,
    state: _OffspringWaveState,
    population: Population,
    offspring_ctx: OffspringBuildContext,
    rng: np.random.Generator,
    da: DataConnection,
    n_jobs_offspring: int,
    offspring_executor: ProcessPoolExecutor | None,
    generation: int,
    profile_counters: dict[str, int],
    wave_target: int,
    run_id: str | None = None,
) -> list[Atoms]:
    """Build, filter, and insert one wave of offspring; return inserted atoms.

    Continues submitting job batches until ``wave_target`` successes are
    inserted, production limits are hit, or a job batch yields no parents.
    """
    inserted_total: list[Atoms] = []
    while len(inserted_total) < wave_target and not state.production_done:
        need = wave_target - len(inserted_total)
        attempts_remaining = state.max_attempts - state.attempts
        if attempts_remaining <= 0:
            break
        jobs_target = min(need, attempts_remaining, state.n_offspring - state.created)
        if jobs_target <= 0:
            break
        jobs = _build_offspring_jobs_for_wave(
            state=state,
            population=population,
            offspring_ctx=offspring_ctx,
            rng=rng,
            jobs_target=jobs_target,
            generation=generation,
        )
        if not jobs:
            if state.parents_exhausted or state.production_done:
                break
            if state.parent_selection_misses > 0:
                continue
            break
        job_results = _execute_offspring_jobs(
            jobs=jobs,
            state=state,
            n_jobs_offspring=n_jobs_offspring,
            offspring_executor=offspring_executor,
            generation=generation,
            profile_counters=profile_counters,
        )
        pending = _collect_successful_children_from_jobs(
            jobs=jobs,
            job_results=job_results,
            state=state,
        )
        remaining = min(
            wave_target - len(inserted_total),
            state.n_offspring - state.created,
        )
        inserted = _insert_unrelaxed_offspring(
            da, pending[:remaining], state, run_id=run_id
        )
        inserted_total.extend(inserted)
        if not pending and not job_results:
            if state.attempts >= state.max_attempts:
                break
            continue
    return inserted_total


@dataclass
class _PipelineGenerationHooks:
    """Bound callbacks for :func:`run_double_buffered_with_worker`."""

    wave_state: _OffspringWaveState
    population: Population
    offspring_ctx: OffspringBuildContext
    rng: np.random.Generator
    da: DataConnection
    n_jobs_offspring: int
    offspring_executor: ProcessPoolExecutor | None
    generation: int
    profile_counters: dict[str, int]
    wave_target: int
    relaxer: Any
    profile_timings: dict[str, Any]
    commit_kwargs: dict[str, Any]
    eligible_count: int = 0
    ineligible_count: int = 0
    ineligible_reasons: dict[str, int] = field(default_factory=dict)
    eligible_relaxed: list[Atoms] = field(default_factory=list)

    def produce(self) -> list[Atoms] | None:
        state = self.wave_state
        if state.production_done:
            return None
        before_attempts = state.attempts
        before_created = state.created
        inserted = _run_offspring_wave(
            state=state,
            population=self.population,
            offspring_ctx=self.offspring_ctx,
            rng=self.rng,
            da=self.da,
            n_jobs_offspring=self.n_jobs_offspring,
            offspring_executor=self.offspring_executor,
            generation=self.generation,
            profile_counters=self.profile_counters,
            wave_target=self.wave_target,
            run_id=self.commit_kwargs.get("run_id"),
        )
        if inserted:
            return inserted
        if state.production_done:
            return None
        if state.attempts == before_attempts and state.created == before_created:
            return None
        return []

    def prepare(self, batch: list[Atoms]) -> list[Atoms]:
        kw = self.commit_kwargs
        return _prepare_candidates_for_relax(
            batch,
            system_type=kw["system_type"],
            surface_config=kw["surface_config"],
            n_slab=kw["n_slab"],
            freeze_adsorbate_internal_geometry=kw["freeze_adsorbate_internal_geometry"],
            freeze_core_geometry=bool(kw.get("freeze_core_geometry", False)),
            adsorbate_definition=kw["adsorbate_definition"],
            adsorbate_fragment_templates=kw["adsorbate_fragment_templates"],
        )

    def commit(self, result: GpuRelaxResult) -> None:
        _record_relax_batch_steps(
            self.relaxer,
            self.profile_timings,
            self.profile_counters,
            len(result.originals),
            steps_override=result.relax_steps,
        )
        ok, bad, reasons = _commit_relaxed_batch(
            self.da,
            result.originals,
            result.relaxed_results,
            population=None,
            profiling=self.profile_timings,
            generation=self.generation,
            eligible_out=self.eligible_relaxed,
            **self.commit_kwargs,
        )
        self.eligible_count += ok
        self.ineligible_count += bad
        for reason, count in reasons.items():
            self.ineligible_reasons[reason] = (
                self.ineligible_reasons.get(reason, 0) + count
            )


def ga_go(
    composition: list[str],
    output_dir: str,
    rng: np.random.Generator | None,
    calculator: Any,
    *,
    niter: int | str = 10,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    niter_local_relaxation: int | str = DEFAULT_LOCAL_RELAX_STEPS,
    optimizer: type[Optimizer] = FIRE,
    energy_tolerance: float | str = "auto",
    comparator_tol: float = DEFAULT_COMPARATOR_TOL,
    comparator_pair_cor_max: float | str | None = "auto",
    comparator_n_top: int | None = None,
    comparator_component_weights: dict[str, float] | None = None,
    comparator_cross_weight: float = DEFAULT_CROSS_WEIGHT,
    mutation_probability: float = 0.4,
    population_size: int | str = 10,
    offspring_fraction: float = 0.5,
    n_jobs_population_init: int | None = None,
    n_jobs_offspring: int | None = None,
    vacuum: float = VACUUM_DEFAULT,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    use_adaptive_mutations: bool = True,
    stagnation_trigger: int = 4,
    stagnation_full_trigger: int = 8,
    aggressive_burst_multiplier: float = 1.8,
    max_mutation_probability: float = 0.65,
    early_stopping_niter: int = 10,
    relaxer: TorchSimBatchRelaxer | AseBatchRelaxer | None = None,
    batch_size: int | None = None,
    torchsim_dtype: str | None = None,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    fitness_strategy: str = "low_energy",
    diversity_reference_db: str | None = None,
    diversity_max_references: int = DEFAULT_DIVERSITY_MAX_REFERENCES,
    diversity_update_interval: int = DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    surface_config: SurfaceSystemConfig | None = None,
    system_type: SystemType = "gas_cluster",
    write_timing_json: bool = False,
    detailed_timing: bool = False,
    timing_output_dir: str | None = None,
    timing_collector: list[dict[str, Any]] | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    enforce_adsorbate_subgraph_integrity: bool = True,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    go_target_mode: str = "any",
    reference_core: Atoms | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    ga_adaptive_retry_enabled: bool = True,
    ga_retry_floor_multiplier: int = 4,
    ga_retry_ceiling_multiplier: int = 15,
    ga_fast_prefilter_enabled: bool = True,
    db_enable_expression_indexes: bool = False,
) -> list[tuple[float, Atoms]]:
    """Run the GA using TorchSim for batched relaxations.

    Genetic algorithm with batched relaxations (TorchSim for MLIPs, ASE batch otherwise).
    The ``relaxer`` argument controls batching; when omitted the function builds a
    :class:`~scgo.calculators.TorchSimBatchRelaxer` for MLIP calculators and an
    :class:`~scgo.calculators.ase_batch_relaxer.AseBatchRelaxer` otherwise, using
    ``fmax`` as the force tolerance and ``niter_local_relaxation`` as the step cap.

    Args:
        composition: List of element symbols defining the cluster composition.
        calculator: ASE calculator for energy/force evaluations.
        previous_search_glob: Glob pattern used to discover previous database
            files for seed-based initialization.
        n_jobs_population_init: Parallel workers for population initialization.
            ``None`` uses the project default (single worker; opt in with ``-1``
            for all CPUs or ``-2`` for all but one). ``>= 1`` sets an explicit
            worker count.
        n_jobs_offspring: Parallel workers for offspring construction, with the
            same semantics as ``n_jobs_population_init``.
        early_stopping_niter: Number of consecutive generations with no improvement
                              before stopping early. Uses fitness for non-low_energy
                              strategies, energy for low_energy. If 0, no early stopping
                              is applied. Default 10.
        verbosity: Verbosity level (0=quiet, 1=normal, 2=debug, 3=trace). Defaults to 1.
        run_id: Optional run ID for tracking.
        clean: If True, remove an existing GA database and auxiliary files in the
            output directory.
        fitness_strategy: Fitness strategy to use. One of: "low_energy", "high_energy", "diversity".
            Defaults to "low_energy" (minimize energy).
        diversity_reference_db: Glob pattern for reference structure databases (for diversity strategy).
            Required when fitness_strategy="diversity", ignored otherwise.
        diversity_max_references: Maximum number of reference structures to load (for performance).
        diversity_update_interval: Number of generations between reference updates (for diversity strategy).
        surface_config: Optional slab + adsorbate configuration for surface GA runs.
        write_timing_json: If True, write ``timing.json`` (see ``timing_output_dir``).
            Set in ``optimizer_params['ga']`` inside ``go_params``/``params``.
        detailed_timing: If True, include ``per_generation`` rows in ``timing.json``.
            Requires ``write_timing_json=True``.
        timing_output_dir: Directory for ``timing.json`` (defaults to ``output_dir``).
            ``run_trials`` sets this to the run directory alongside ``metadata.json``.
        timing_collector: Optional list appended with the timing payload after the run.
        torchsim_dtype: Optional TorchSim compute dtype, ``"float32"`` or ``"float64"``.
            Defaults to ``None``, which keeps the
            :class:`~scgo.calculators.TorchSimBatchRelaxer`
            default of ``float32``. Set ``"float64"`` for ASE MACE wrapper parity.
            Only applies when this function builds the relaxer; ignored when
            ``relaxer`` is supplied.
    """
    profile_t0 = perf_counter()
    profile_timings: dict[str, Any] = {}
    profile_counters: dict[str, int] = {
        "offspring_created": 0,
        "offspring_relaxed": 0,
        "offspring_worker_failures": 0,
        "offspring_attempts_total": 0,
    }
    profile_retry_failures: dict[str, int] = {}
    per_generation: list[dict[str, Any]] | None = [] if detailed_timing else None

    run_ctx = validate_and_resolve_run_context(
        system_type=system_type,
        surface_config=surface_config,
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        fitness_strategy=fitness_strategy,
    )
    connectivity_factor = run_ctx.connectivity_factor
    policy = run_ctx.policy
    fitness_strategy = run_ctx.fitness_strategy
    validation = StructureValidationPolicy.from_search_flags(
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
    )
    # Bare ``surface`` uses an empty cluster composition; search-mobile symbols
    # come from the top slab layers via ``resolve_search_mobile_composition``.
    validate_composition(
        composition,
        allow_empty=policy.slab_is_search_target and not policy.has_adsorbate,
        allow_tuple=False,
    )
    # Weave the project-wide parallelism default in once, here at the top-level
    # knob, so every downstream helper receives a concrete worker setting.
    n_jobs_population_init = resolve_n_jobs(
        n_jobs_population_init, "n_jobs_population_init"
    )
    n_jobs_offspring = resolve_n_jobs(n_jobs_offspring, "n_jobs_offspring")
    if (
        is_auto_sentinel(niter, include_none=False)
        or is_auto_sentinel(population_size, include_none=False)
        or is_auto_sentinel(niter_local_relaxation, include_none=False)
    ):
        from scgo.utils.helpers import auto_niter_local_relaxation
        from scgo.utils.search_budget import ga_auto_budget

        slab_cfg_auto = (
            surface_config if isinstance(surface_config, SurfaceSystemConfig) else None
        )
        if is_auto_sentinel(niter, include_none=False) or is_auto_sentinel(
            population_size, include_none=False
        ):
            auto_pop, auto_gen = ga_auto_budget(
                list(composition),
                system_type=system_type,
                surface_config=slab_cfg_auto,
                adsorbate_definition=adsorbate_definition,
            )
            if is_auto_sentinel(niter, include_none=False):
                niter = auto_gen
            if is_auto_sentinel(population_size, include_none=False):
                population_size = auto_pop
        if is_auto_sentinel(niter_local_relaxation, include_none=False):
            mob_comp_auto = (
                resolve_search_mobile_composition(
                    system_type=system_type,
                    composition=list(composition),
                    surface_config=slab_cfg_auto,
                    adsorbate_definition=adsorbate_definition,
                )
                if (slab_cfg_auto is not None or not policy.slab_is_search_target)
                else list(composition)
            )
            nlr_auto = auto_niter_local_relaxation(
                mob_comp_auto,
                system_type=system_type,
                fmax=float(fmax),
                adsorbate_definition=adsorbate_definition,
            )
            if policy.uses_surface:
                nlr_auto = max(SURFACE_GA_MIN_LOCAL_RELAX_STEPS, nlr_auto)
            niter_local_relaxation = nlr_auto
    validate_integer("niter", niter)
    validate_integer("population_size", population_size)
    niter = int(niter)
    population_size = int(population_size)
    validate_ga_common_params(
        niter=niter,
        population_size=population_size,
        n_jobs_population_init=n_jobs_population_init,
        calculator=calculator,
        mutation_probability=mutation_probability,
        offspring_fraction=offspring_fraction,
        vacuum=vacuum,
        fmax=fmax,
    )
    validate_integer("niter_local_relaxation", niter_local_relaxation)
    niter_local_relaxation = int(niter_local_relaxation)
    validate_positive("niter_local_relaxation", niter_local_relaxation, strict=True)
    if batch_size is not None:
        validate_integer("batch_size", batch_size)
        validate_positive("batch_size", batch_size, strict=True)
    if fitness_strategy == FitnessStrategy.DIVERSITY:
        validate_integer("diversity_update_interval", diversity_update_interval)
        validate_positive(
            "diversity_update_interval", diversity_update_interval, strict=True
        )

    # Resolve TorchSim dtype for the auto-built relaxer (None -> float32 default).
    if torchsim_dtype is not None and torchsim_dtype not in ("float32", "float64"):
        raise SCGOValidationError(
            f"torchsim_dtype must be 'float32' or 'float64', got {torchsim_dtype!r}"
        )
    if torchsim_dtype is not None and torch is None:
        raise SCGOValidationError(
            "torchsim_dtype requires PyTorch. Install an MLIP extra (scgo[mace], "
            "scgo[uma], or scgo[upet])."
        )
    torchsim_dtype_resolved = (
        getattr(torch, torchsim_dtype) if torchsim_dtype is not None else None
    )

    # Normalize RNG early and enforce Generator-only policy
    rng = ensure_rng_or_create(rng)
    if freeze_adsorbate_internal_geometry and adsorbate_definition is None:
        raise SCGOValidationError(
            "freeze_adsorbate_internal_geometry requires adsorbate_definition."
        )
    resolved_go_target = validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=go_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        reference_core=reference_core,
        param_prefix="go",
    )
    if freeze_core_geometry and adsorbate_definition is None:
        raise SCGOValidationError("freeze_core_geometry requires adsorbate_definition.")
    surface_mode = uses_surface(system_type)
    n_fixed = 0
    search_composition = list(composition)
    deposit_composition = list(composition)
    n_mobile_slab = 0

    if surface_mode:
        if not isinstance(surface_config, SurfaceSystemConfig):
            raise SCGOValidationError(
                "surface_config must be a SurfaceSystemConfig instance or None"
            )
        if policy.slab_is_search_target:
            from scgo.surface.partition import prepare_slab_search_surface_config

            surface_config, partition = prepare_slab_search_surface_config(
                surface_config
            )
            n_fixed = partition.n_fixed
            n_mobile_slab = partition.n_mobile_slab
            search_composition = resolve_search_mobile_composition(
                system_type=system_type,
                composition=list(composition),
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
            if policy.has_adsorbate:
                ads = (
                    adsorbate_definition.adsorbate_symbols
                    if adsorbate_definition
                    else []
                )
                deposit_composition = (
                    [str(s) for s in ads] if isinstance(ads, list) else []
                )
            else:
                deposit_composition = []
        slab_ref = surface_config.slab.copy()
        n_slab = len(slab_ref)
        if not policy.slab_is_search_target:
            n_fixed = n_slab
            search_composition = list(composition)
            deposit_composition = list(composition)
        n_to_optimize = len(search_composition)
        if n_to_optimize < 1:
            raise SCGOValidationError(
                f"system_type={system_type!r} has no search-mobile atoms."
            )
        if policy.slab_is_search_target and not policy.has_adsorbate:
            atoms_template = slab_ref.copy()
        elif policy.slab_is_search_target:
            ads_syms = list(search_composition[n_mobile_slab:])
            if ads_syms:
                dummy_top = [[0.0, 0.0, 0.0] for _ in range(len(ads_syms))]
                atoms_template = Atoms(
                    symbols=list(slab_ref.get_chemical_symbols()) + ads_syms,
                    positions=np.vstack(
                        [slab_ref.get_positions(), np.asarray(dummy_top)]
                    ),
                    cell=slab_ref.get_cell(),
                    pbc=slab_ref.get_pbc(),
                )
            else:
                atoms_template = slab_ref.copy()
        else:
            dummy_top = [[0.0, 0.0, 0.0] for _ in range(n_to_optimize)]
            atoms_template = Atoms(
                symbols=list(slab_ref.get_chemical_symbols()) + list(composition),
                positions=np.vstack([slab_ref.get_positions(), np.asarray(dummy_top)]),
                cell=slab_ref.get_cell(),
                pbc=slab_ref.get_pbc(),
            )
    else:
        n_slab = 0
        slab_ref = None
        n_to_optimize = len(composition)
        search_composition = list(composition)
        cell_side = compute_cell_side(composition, vacuum=vacuum)
        atoms_template = Atoms(
            symbols=composition,
            positions=[[0, 0, 0] for _ in range(n_to_optimize)],  # Dummy positions
            cell=[cell_side] * 3,
            pbc=False,
        )

    expected_max_atoms = (n_to_optimize + n_fixed) * population_size
    if policy.slab_is_search_target:
        validation = replace(validation, n_slab_deposit=n_fixed)

    exact_pg = (
        normalize_point_group(target_point_group)
        if enforce_exact_symmetry(system_type)
        else None
    )
    caller_supplied_relaxer = relaxer is not None
    active_relaxer: TorchSimBatchRelaxer | AseBatchRelaxer
    if relaxer is None:
        if is_ml_calculator(calculator):
            active_relaxer = build_torchsim_relaxer(
                calculator,
                fmax=fmax,
                max_steps=niter_local_relaxation,
                expected_max_atoms=expected_max_atoms,
                dtype=torchsim_dtype_resolved,
            )
        else:
            active_relaxer = AseBatchRelaxer(
                calculator,
                optimizer=optimizer,
                force_tol=fmax,
                max_steps=niter_local_relaxation,
                surface_mode=surface_mode,
                n_slab=n_fixed,
                target_point_group=exact_pg,
                symmetry_tol=symmetry_tol,
                adsorbate_definition=adsorbate_definition,
                preserve_frame=freeze_core_geometry,
            )
    else:
        active_relaxer = relaxer

    if isinstance(active_relaxer, TorchSimBatchRelaxer):
        active_relaxer.ensure_workload_probe_cap(expected_max_atoms)
        atoms_template.calc = None
    else:
        atoms_template.calc = calculator

    # Diversity scorer needs surface-aware mic; set up after operators / comp_mic.
    if surface_mode and slab_ref is not None:
        slab_for_pairing = slab_ref[:n_fixed].copy()
    else:
        slab_for_pairing = None

    adaptive_config = get_adaptive_mutation_config(
        composition=search_composition,
        current_generation=0,
        total_generations=niter,
        use_adaptive=use_adaptive_mutations,
        generations_without_improvement=0,
        stagnation_trigger=stagnation_trigger,
        stagnation_full_trigger=stagnation_full_trigger,
        aggressive_burst_multiplier=aggressive_burst_multiplier,
        max_mutation_probability=max_mutation_probability,
        system_type=system_type,
        adsorbate_definition=adsorbate_definition,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
        freeze_core_geometry=freeze_core_geometry,
        go_target_mode=resolved_go_target,
        target_point_group=target_point_group,
        base_mutation_probability=mutation_probability,
    )

    idx_top = (
        range(n_fixed, n_fixed + n_to_optimize)
        if surface_mode
        else range(n_to_optimize)
    )
    top_z = list({int(atoms_template[i].number) for i in idx_top})
    all_atom_types = get_all_atom_types(atoms_template, top_z)
    blmin = build_blmin_from_zs(all_atom_types, ratio=BLMIN_RATIO_DEFAULT)

    operators_list, name_map = create_mutation_operators(
        composition=search_composition,
        n_to_optimize=n_to_optimize,
        blmin=blmin,
        rng=rng,
        system_type=system_type,
        n_slab=n_fixed if policy.slab_is_search_target else n_slab,
        surface_normal_axis=(
            surface_config.surface_normal_axis if surface_config is not None else 2
        ),
        adsorbate_definition=adsorbate_definition,
        freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
        freeze_core_geometry=freeze_core_geometry,
        adsorbate_fragment_template=adsorbate_fragment_template,
        cluster_adsorbate_config=cluster_adsorbate_config,
        connectivity_factor=connectivity_factor,
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
    )

    # Use user-provided mutation_probability when adaptive mutations are disabled
    current_mutation_probability = (
        mutation_probability
        if not use_adaptive_mutations
        else adaptive_config["mutation_probability"]
    )

    comp_mic = resolve_structure_mic(system_type, surface_config)
    physical_mic = resolve_physical_mic(system_type, surface_config)
    uniqueness_n_top = (
        int(comparator_n_top) if comparator_n_top is not None else n_to_optimize
    )
    if comparator_n_top is None:
        if policy.slab_is_search_target:
            # search_composition already contains the mobile top-layer atoms.
            n_total = int(n_fixed) + len(search_composition)
        elif surface_mode:
            if surface_config is None:
                raise SCGOValidationError(
                    "surface_config is required when surface_mode is enabled"
                )
            n_total = len(surface_config.slab) + len(search_composition)
        else:
            n_total = len(composition)
    else:
        n_total = uniqueness_n_top
    structure_comparator, geometry, uniqueness_blocks = (
        resolve_run_uniqueness_comparator(
            system_type=system_type,
            n_atoms=n_total,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
            comparator_tol=comparator_tol,
            comparator_pair_cor_max=comparator_pair_cor_max,
            comparator_component_weights=comparator_component_weights,
            comparator_cross_weight=comparator_cross_weight,
            comparator_n_top=comparator_n_top,
            effective_n_top=uniqueness_n_top,
            mic=comp_mic,
            symbols=search_composition,
        )
    )
    diversity_scorer = setup_diversity_scorer(
        fitness_strategy=fitness_strategy,
        diversity_reference_db=diversity_reference_db,
        composition=search_composition,
        n_to_optimize=uniqueness_n_top,
        diversity_max_references=diversity_max_references,
        logger=logger,
        base_dir=output_dir,
        mic=comp_mic,
        uniqueness=geometry,
        blocks=uniqueness_blocks,
        system_type=system_type,
        verbosity=verbosity,
        db_composition=list(atoms_template.get_chemical_symbols()),
        comparator=structure_comparator,
    )
    eff_n_mobile_tol = (
        max(1, n_to_optimize - int(adsorbate_definition.n_core))
        if (freeze_core_geometry and adsorbate_definition is not None)
        else n_to_optimize
    )
    resolved_ga_energy_tol = resolve_energy_tolerance(
        energy_tolerance,
        fmax=fmax,
        n_mobile=eff_n_mobile_tol,
    )
    comp = EnergyAndStructureComparator(resolved_ga_energy_tol, structure_comparator)

    # Save and apply caller-supplied relaxer overrides BEFORE initial frozen-core
    # template relaxation so reference-less freeze_core_geometry relaxes under fmax
    # and niter_local_relaxation, and restore cleanly in finally even on early errors.
    da: DataConnection | None = None
    offspring_executor: ProcessPoolExecutor | None = None
    gpu_relax_worker: GpuRelaxWorker | None = None
    _attr_missing = object()
    relaxer_saved_attrs: dict[str, Any] = {}
    if caller_supplied_relaxer:
        saved_names = ["max_steps", "target_point_group", "symmetry_tol"]
        if hasattr(active_relaxer, "force_tol"):
            saved_names.append("force_tol")
        if hasattr(active_relaxer, "preserve_frame"):
            saved_names.append("preserve_frame")
        if isinstance(active_relaxer, (AseBatchRelaxer, TorchSimBatchRelaxer)):
            saved_names.extend(["n_slab", "adsorbate_definition", "surface_mode"])
        for attr_name in saved_names:
            relaxer_saved_attrs[attr_name] = getattr(
                active_relaxer, attr_name, _attr_missing
            )

    exc_occurred = False
    try:
        if caller_supplied_relaxer:
            active_relaxer.max_steps = niter_local_relaxation
            if hasattr(active_relaxer, "force_tol"):
                active_relaxer.force_tol = fmax
            if hasattr(active_relaxer, "preserve_frame"):
                active_relaxer.preserve_frame = freeze_core_geometry
        if exact_pg is not None or hasattr(active_relaxer, "target_point_group"):
            active_relaxer.target_point_group = exact_pg
        if exact_pg is not None:
            active_relaxer.symmetry_tol = symmetry_tol
        if (caller_supplied_relaxer or exact_pg is not None) and isinstance(
            active_relaxer, (AseBatchRelaxer, TorchSimBatchRelaxer)
        ):
            active_relaxer.n_slab = n_fixed
            active_relaxer.adsorbate_definition = adsorbate_definition
            active_relaxer.surface_mode = surface_mode

        fixed_core_for_init: Atoms | None = None
        reference_core_positions: np.ndarray | None = None
        if freeze_core_geometry:
            fixed_core_for_init = _resolve_frozen_core_template(
                reference_core=reference_core,
                adsorbate_definition=adsorbate_definition,
                surface_mode=surface_mode,
                surface_config=surface_config,
                slab_ref=slab_ref,
                n_slab=n_slab,
                blmin=blmin,
                vacuum=vacuum,
                rng=rng,
                active_relaxer=active_relaxer,
            )
            reference_core_positions = fixed_core_for_init.get_positions().copy()
        init_sites_per_core = (
            4
            if (
                not freeze_core_geometry
                and resolved_go_target == "adsorbate_repositioning"
            )
            else 1
        )

        t0_batch_build = perf_counter()
        if surface_mode:
            if surface_config is None or slab_ref is None:
                raise SCGOValidationError(
                    "surface_mode requires both surface_config and slab_ref."
                )
            if policy.slab_is_search_target and not policy.has_adsorbate:
                start_generator: Any = SurfaceSlabStartGenerator(
                    slab_ref,
                    n_fixed=n_fixed,
                    surface_normal_axis=surface_config.surface_normal_axis,
                    rng=rng,
                    calculator=None,
                    population_size=population_size,
                    verbosity=verbosity,
                )
            else:
                start_generator = SurfaceClusterStartGenerator(
                    deposit_composition,
                    slab_ref,
                    surface_config,
                    blmin,
                    rng=rng,
                    calculator=None,
                    population_size=population_size,
                    previous_search_glob=previous_search_glob,
                    n_jobs=n_jobs_population_init,
                    adsorbate_definition=adsorbate_definition,
                    adsorbate_fragment_template=adsorbate_fragment_template,
                    cluster_adsorbate_config=cluster_adsorbate_config,
                    verbosity=verbosity,
                    target_point_group=target_point_group,
                    symmetry_tol=symmetry_tol,
                    symmetry_rmsd_max=symmetry_rmsd_max,
                    fixed_deposited_core=fixed_core_for_init,
                    sites_per_core=init_sites_per_core,
                )
        else:
            start_generator = ClusterStartGenerator(
                composition,
                vacuum,
                rng=rng,
                calculator=None,  # Do not attach calculator to initial population to avoid pickling issues
                population_size=population_size,
                mode="smart",
                previous_search_glob=previous_search_glob,
                n_jobs=n_jobs_population_init,
                system_type=system_type,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_template=adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                verbosity=verbosity,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                fixed_core=fixed_core_for_init,
                sites_per_core=init_sites_per_core,
            )
        profile_timings["initial_population_batch_build_s"] = (
            perf_counter() - t0_batch_build
        )
        t0 = perf_counter()
        initial_population = [
            start_generator.get_new_candidate() for _ in range(population_size)
        ]
        profile_timings["initial_population_generation_s"] = perf_counter() - t0

        log_info_v(
            logger,
            "Generated initial population of %d candidates (batched, parallel: %s)",
            population_size,
            f"{resolve_n_jobs_for_tasks(n_jobs_population_init, population_size)} workers",
            verbosity=verbosity,
        )

        # Do not pass initial_population to setup_database (avoids formula keys in
        # key_value_pairs). Insert unrelaxed starters via the low-level API, then
        # batch-relax them and tag generation=0.
        da = setup_database(
            output_dir=output_dir,
            db_filename="ga_go.db",
            atoms_template=atoms_template,
            remove_existing=clean,
            remove_aux_files=clean,
            enable_expression_indexes=db_enable_expression_indexes,
            run_id=run_id,
        )

        def _emit_ga_timing() -> None:
            profile_timings["total_wall_s"] = perf_counter() - profile_t0
            profile_timings["kind"] = "ga"
            relax_total = ga_relax_seconds_from_timings(profile_timings)
            profile_timings["relax_total_s"] = relax_total
            profile_timings["cpu_non_relax_s"] = cpu_non_relax_seconds_from_timings(
                profile_timings
            )
            log_timing_summary(
                logger, "torchsim_ga", profile_timings, verbosity=verbosity
            )
            extra_payload: dict[str, Any] = {
                "counters": profile_counters,
                "retry_failures": profile_retry_failures,
            }
            if per_generation is not None:
                extra_payload["per_generation"] = per_generation
            timing_dir = (
                timing_output_dir if timing_output_dir is not None else output_dir
            )
            run_id_for_timing = os.path.basename(str(timing_dir).rstrip(os.sep))
            out_payload = build_timing_payload(
                backend="torchsim_ga",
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

        log_info_v(
            logger,
            "Relaxing initial population of up to %d candidates",
            population_size,
            verbosity=verbosity,
        )

        logger.debug(
            "Using GA database at %s",
            os.path.join(output_dir, "ga_go.db"),
        )

        initial_pop_count = 0
        initial_discarded_count = 0
        initial_ineligible_relaxed_count = 0
        initial_ineligible_reasons: dict[str, int] = {}
        inserted_initial_population: list[Atoms] = []

        def _insert_unrelaxed(cand: Atoms) -> None:
            cand.info.setdefault("data", {})
            write_kvp: dict[str, Any] = {
                "origin": "StartingCandidateUnrelaxed",
                "relaxed": 0,
                "generation": 0,
                "extinct": 0,
                "description": "initial",
            }
            if run_id is not None:
                set_tags(cand, run_id=run_id)
                write_kvp["run_id"] = run_id
            gaid = da.c.write(cand, **write_kvp)
            da.c.update(gaid, gaid=gaid)
            cand.info["confid"] = gaid

        t0 = perf_counter()
        valid_initial_candidates: list[Atoms] = []
        initial_validation = replace(
            validation,
            n_slab_deposit=(n_fixed if policy.slab_is_search_target else None),
        )
        for cand in initial_population:
            if adsorbate_definition is None and not surface_mode:
                cand = reorder_cluster_to_composition(cand, list(composition))
            maybe_apply_mobile_core_ads_tags(
                cand,
                n_slab,
                composition,
                adsorbate_definition,
                system_type,
            )
            if freeze_core_geometry and reference_core_positions is not None:
                _restore_frozen_core_frame(
                    cand,
                    n_slab=n_slab,
                    reference_core_positions=reference_core_positions,
                    surface_mode=surface_mode,
                )
            if freeze_adsorbate_internal_geometry:
                enforce_frozen_adsorbate_geometry(
                    cand,
                    n_slab=n_slab,
                    adsorbate_definition=adsorbate_definition,
                    fragment_templates=adsorbate_fragment_template,
                )
            validation_error = validate_structure_for_ga_storage(
                cand,
                surface_mode=surface_mode,
                n_slab=n_slab,
                system_type=system_type,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
                validation=initial_validation,
                preserve_frame=freeze_core_geometry,
            )
            if validation_error is not None:
                initial_discarded_count += 1
                logger.debug(
                    "Discarding invalid initial candidate before DB insert: %s",
                    validation_error,
                )
                continue
            valid_initial_candidates.append(cand)

        if valid_initial_candidates:

            def _insert_initial_batch_under_connection() -> list[Atoms]:
                batch_inserted: list[Atoms] = []
                with da.c:
                    for cand in valid_initial_candidates:
                        row_cand = copy_atoms(cand)
                        _insert_unrelaxed(row_cand)
                        batch_inserted.append(row_cand)
                return batch_inserted

            inserted_initial_population = database_retry(
                _insert_initial_batch_under_connection,
                config=PRESET_HPC,
                operation_name="insert_unrelaxed_candidate",
            )
        profile_timings["initial_unrelaxed_insert_s"] = perf_counter() - t0

        if not inserted_initial_population:
            logger.error(
                "No valid initial GA population after validation (%d discarded)",
                initial_discarded_count,
            )
            _emit_ga_timing()
            return []

        ga_write_ctx = _build_ga_write_context(
            n_slab=n_slab,
            n_frozen_prefix=n_fixed,
            composition=composition,
            adsorbate_definition=adsorbate_definition,
            system_type=system_type,
            surface_mode=surface_mode,
            surface_config=surface_config,
            validation=validation,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            freeze_core_geometry=freeze_core_geometry,
            adsorbate_fragment_templates=adsorbate_fragment_template,
            fitness_strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
        )

        # Process starting population in batches (only candidates inserted above).
        batch_size_internal = batch_size or len(inserted_initial_population)
        t0_relax = 0.0
        t0_write = 0.0
        for i in range(0, len(inserted_initial_population), batch_size_internal):
            batch = inserted_initial_population[i : i + batch_size_internal]
            t_start = perf_counter()
            prepared_batch = _prepare_candidates_for_relax(
                batch,
                system_type=system_type,
                surface_config=surface_config,
                n_slab=n_slab,
                freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_templates=adsorbate_fragment_template,
                freeze_core_geometry=freeze_core_geometry,
            )
            relaxed_results = active_relaxer.relax_batch(prepared_batch)
            t0_relax += perf_counter() - t_start
            _record_relax_batch_steps(
                active_relaxer, profile_timings, profile_counters, len(batch)
            )

            t_start = perf_counter()
            _, batch_ineligible_count, batch_ineligible_reasons = _commit_relaxed_batch(
                da,
                batch,
                relaxed_results,
                population=None,
                generation=0,
                run_id=run_id,
                surface_config=surface_config,
                n_slab=n_slab,
                n_frozen_prefix=n_fixed,
                system_type=system_type,
                composition=composition,
                adsorbate_definition=adsorbate_definition,
                validation=validation,
                freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
                freeze_core_geometry=freeze_core_geometry,
                adsorbate_fragment_templates=adsorbate_fragment_template,
                fitness_strategy=fitness_strategy,
                diversity_scorer=diversity_scorer,
                write_ctx=ga_write_ctx,
            )
            initial_ineligible_relaxed_count += batch_ineligible_count
            for reason, count in batch_ineligible_reasons.items():
                initial_ineligible_reasons[reason] = (
                    initial_ineligible_reasons.get(reason, 0) + count
                )
            t0_write += perf_counter() - t_start

            initial_pop_count += len(batch)
        profile_timings["initial_relax_batch_s"] = t0_relax
        profile_timings["initial_relaxed_write_s"] = t0_write

        if initial_pop_count > 0:
            logger.debug(
                "Tagged %s GA population members with generation=0",
                initial_pop_count,
            )

        log_file = os.path.join(output_dir, "population.log")

        if clean:
            with suppress(FileNotFoundError):
                os.remove(log_file)

        # Select appropriate Population class based on fitness strategy
        PopulationClass, population_kwargs = select_population_class(
            fitness_strategy=fitness_strategy,
            diversity_scorer=diversity_scorer,
            diversity_update_interval=diversity_update_interval,
            logger=logger,
            verbosity=verbosity,
        )

        population = PopulationClass(
            data_connection=da,
            population_size=population_size,
            comparator=comp,
            logfile=log_file,
            rng=rng,  # type: ignore[arg-type]
            run_id=run_id,
            **population_kwargs,
        )
        population._write_log()
        eligible_initial = initial_pop_count - initial_ineligible_relaxed_count
        log_initial_population_summary(
            logger,
            verbosity=verbosity,
            population_size=len(population.pop),
            eligible=eligible_initial,
            discarded=initial_discarded_count,
            ineligible=initial_ineligible_relaxed_count,
            reasons=initial_ineligible_reasons,
        )
        log_debug_v(
            logger,
            "Initial population confids=%s",
            [a.info.get("confid") for a in population.pop],
            verbosity=verbosity,
        )

        log_early_stopping_info(
            verbosity=verbosity,
            fitness_strategy=fitness_strategy,
            early_stopping_niter=early_stopping_niter,
            niter=niter,
            logger=logger,
        )

        # Track best value for early stopping (energy or fitness)
        best_value = None  # Energy for low_energy, fitness for others
        last_diversity_epoch = int(getattr(population, "_diversity_epoch", 0))
        generations_without_improvement = 0
        unrelaxed_drained = True
        recent_acceptance_ratios: list[float] = []
        operator_credit: dict[str, dict[str, float | int]] | None = (
            {} if use_adaptive_mutations else None
        )
        relax_commit_kwargs: dict[str, Any] = {
            "run_id": run_id,
            "surface_config": surface_config,
            "n_slab": n_slab,
            "n_frozen_prefix": n_fixed,
            "system_type": system_type,
            "composition": composition,
            "adsorbate_definition": adsorbate_definition,
            "validation": validation,
            "freeze_adsorbate_internal_geometry": (freeze_adsorbate_internal_geometry),
            "freeze_core_geometry": freeze_core_geometry,
            "adsorbate_fragment_templates": adsorbate_fragment_template,
            "operator_credit": operator_credit,
            "fitness_strategy": fitness_strategy,
            "diversity_scorer": diversity_scorer,
            "write_ctx": ga_write_ctx,
        }

        # The offspring ProcessPoolExecutor is hoisted above the `try` and created
        # lazily below, so it is forked + pickled once instead of every generation.
        # Workers refresh adaptive weights per generation via
        # `_build_offspring_worker` (keyed on `operators_epoch`), so reuse is
        # correctness-preserving.
        gpu_relax_worker = (
            GpuRelaxWorker(active_relaxer)
            if relaxer_supports_cpu_gpu_pipeline(active_relaxer)
            and batch_size is not None
            else None
        )
        if gpu_relax_worker is not None:
            gpu_relax_worker.start()
            log_info_v(
                logger,
                "CPU/GPU offspring pipeline enabled (batch_size=%d)",
                batch_size,
                verbosity=verbosity,
            )

        base_offspring_ctx = OffspringBuildContext(
            atoms_template=_picklable_atoms_copy(atoms_template),
            n_to_optimize=n_to_optimize,
            composition=composition,
            blmin=blmin,
            system_type=system_type,
            n_slab=n_slab,
            n_frozen_prefix=n_fixed,
            use_mic=physical_mic,
            slab_for_pairing=_picklable_atoms_copy(slab_for_pairing),
            surface_normal_axis=(
                surface_config.surface_normal_axis if surface_config is not None else 2
            ),
            adsorbate_definition=adsorbate_definition,
            validation=validation,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            adsorbate_fragment_templates=_picklable_fragment_templates(
                adsorbate_fragment_template
            ),
            surface_config=surface_config,
            adaptive_config=adaptive_config,
            current_mutation_probability=current_mutation_probability,
            operators_list=operators_list,
            name_map=name_map,
            operators_epoch=0,
            fast_prefilter_enabled=ga_fast_prefilter_enabled,
            freeze_core_geometry=freeze_core_geometry,
            reference_core_positions=reference_core_positions,
        )

        for generation in tqdm(
            range(niter),
            desc=f"  GA generations for {n_to_optimize} mobile atoms",
            disable=not should_show_progress(verbosity),
        ):
            if use_adaptive_mutations:
                adaptive_config = get_adaptive_mutation_config(
                    composition=search_composition,
                    current_generation=generation,
                    total_generations=niter,
                    use_adaptive=True,
                    generations_without_improvement=generations_without_improvement,
                    stagnation_trigger=stagnation_trigger,
                    stagnation_full_trigger=stagnation_full_trigger,
                    aggressive_burst_multiplier=aggressive_burst_multiplier,
                    max_mutation_probability=max_mutation_probability,
                    system_type=system_type,
                    adsorbate_definition=adsorbate_definition,
                    allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
                    freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
                    freeze_core_geometry=freeze_core_geometry,
                    go_target_mode=resolved_go_target,
                    target_point_group=target_point_group,
                    base_mutation_probability=mutation_probability,
                )
                current_mutation_probability = adaptive_config["mutation_probability"]
            if use_adaptive_mutations and operator_credit is not None:
                decay_operator_credit(operator_credit)
                adaptive_config["operator_credit"] = snapshot_operator_credit(
                    operator_credit
                )

            n_offspring = max(1, math.ceil(population_size * offspring_fraction))
            max_attempts = max(10, n_offspring * 10)
            if ga_adaptive_retry_enabled:
                recent_ratio = (
                    float(np.mean(recent_acceptance_ratios[-5:]))
                    if recent_acceptance_ratios
                    else 0.35
                )
                target_ratio = max(0.05, min(0.95, recent_ratio))
                estimated_needed = math.ceil(n_offspring / target_ratio)
                floor_attempts = max(10, n_offspring * int(ga_retry_floor_multiplier))
                ceil_attempts = max(
                    floor_attempts, n_offspring * int(ga_retry_ceiling_multiplier)
                )
                max_attempts = max(floor_attempts, min(estimated_needed, ceil_attempts))

            t_loop = perf_counter()
            wave_state = _OffspringWaveState(
                max_attempts=max_attempts,
                n_offspring=n_offspring,
                max_parent_selection_misses=max(20, 2 * n_offspring),
            )

            log_phase_subheader(
                logger,
                f"Generation {generation}",
                verbosity=verbosity,
            )

            offspring_ctx = replace(
                base_offspring_ctx,
                adaptive_config=adaptive_config,
                current_mutation_probability=current_mutation_probability,
                operators_epoch=generation,
            )
            n_workers_offspring = resolve_n_jobs_for_tasks(
                n_jobs_offspring, max(1, n_offspring)
            )
            # Create the (hoisted) pool once on first need; reuse across generations.
            if n_workers_offspring > 1 and offspring_executor is None:
                offspring_executor = ProcessPoolExecutor(
                    max_workers=n_workers_offspring,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_offspring_worker_bootstrap_init,
                    initargs=(offspring_ctx,),
                )
            # The parent process also needs its own state: a batch that yields a
            # single job falls back to the in-process path below, which calls
            # ``_build_offspring_worker`` here rather than in a pool worker.
            _ensure_offspring_worker_state(offspring_ctx)

            pre_db_read = float(profile_timings.get("db_read_s", 0.0))
            pre_relax = float(profile_timings.get("relax_batch_s", 0.0))
            pre_db_write = float(profile_timings.get("db_write_s", 0.0))
            pre_pop_update = float(profile_timings.get("population_update_s", 0.0))
            eligible_count = 0
            ineligible_count = 0
            ineligible_reasons: dict[str, int] = {}
            relax_call_wall_s = 0.0
            offspring_queue_s = 0.0
            gen_pipeline_overlapped_s = 0.0

            if gpu_relax_worker is not None:
                hooks = _PipelineGenerationHooks(
                    wave_state=wave_state,
                    population=population,
                    offspring_ctx=offspring_ctx,
                    rng=rng,
                    da=da,
                    n_jobs_offspring=n_jobs_offspring,
                    offspring_executor=offspring_executor,
                    generation=generation,
                    profile_counters=profile_counters,
                    wave_target=resolve_pipeline_chunk(n_offspring, batch_size),
                    relaxer=active_relaxer,
                    profile_timings=profile_timings,
                    commit_kwargs=relax_commit_kwargs,
                )
                t0_relax_call = perf_counter()
                pipe_timings = run_double_buffered_with_worker(
                    worker=gpu_relax_worker,
                    produce_wave=hooks.produce,
                    prepare_batch=hooks.prepare,
                    commit_result=hooks.commit,
                )
                # Generational parity: perform one population.update at the end
                # of the generation across all waves (rather than per wave).
                if hooks.eligible_count > 0 or hooks.ineligible_count > 0:
                    t0_pop = perf_counter()
                    population.update(new_cand=hooks.eligible_relaxed)
                    if operator_credit is not None:
                        _credit_unique_operators(
                            hooks.eligible_relaxed, population, operator_credit
                        )
                    profile_timings["population_update_s"] = profile_timings.get(
                        "population_update_s", 0.0
                    ) + (perf_counter() - t0_pop)
                relax_call_wall_s = perf_counter() - t0_relax_call
                unrelaxed_drained = True
                offspring_queue_s = float(pipe_timings["produce_s"])
                eligible_count = hooks.eligible_count
                ineligible_count = hooks.ineligible_count
                ineligible_reasons = hooks.ineligible_reasons
                if eligible_count + ineligible_count != wave_state.created:
                    unrelaxed_drained = False
                accumulate_timing(
                    profile_timings, "relax_batch_s", float(pipe_timings["relax_s"])
                )
                gen_pipeline_overlapped_s = float(pipe_timings["overlapped_s"])
                accumulate_timing(
                    profile_timings,
                    "pipeline_overlapped_s",
                    gen_pipeline_overlapped_s,
                )
            else:
                _run_offspring_wave(
                    state=wave_state,
                    population=population,
                    offspring_ctx=offspring_ctx,
                    rng=rng,
                    da=da,
                    n_jobs_offspring=n_jobs_offspring,
                    offspring_executor=offspring_executor,
                    generation=generation,
                    profile_counters=profile_counters,
                    wave_target=n_offspring,
                    run_id=run_id,
                )
                offspring_queue_s = perf_counter() - t_loop
                # ``batch_size is None`` → feed the full population so one
                # relax_batch keeps the InFlight reservoir full. When set,
                # drain all pending candidates of this generation in chunks.
                per_gen_max = (
                    batch_size
                    if batch_size is not None
                    else max(n_offspring, population_size)
                )
                t0_relax_call = perf_counter()
                eligible_count, ineligible_count, ineligible_reasons = (
                    _relax_unrelaxed_candidates(
                        da,
                        active_relaxer,
                        population=population,
                        max_batch=per_gen_max,
                        generation=generation,
                        profiling=profile_timings,
                        counters=profile_counters,
                        **relax_commit_kwargs,
                    )
                )
                relax_call_wall_s = perf_counter() - t0_relax_call
                unrelaxed_drained = True

            created = wave_state.created
            attempts = wave_state.attempts
            if created == 0 and n_offspring > 0:
                if (
                    wave_state.worker_failure_types
                    and wave_state.total_crossover_jobs == 0
                ):
                    raise SCGORuntimeError(
                        f"Generation {generation} produced 0/{n_offspring} offspring: "
                        f"all worker attempts failed ({wave_state.worker_failure_types})"
                    )
                logger.warning(
                    "Generation %s produced 0/%s offspring after %s attempts "
                    "(worker_failures=%s, retry_reasons=%s)",
                    generation,
                    n_offspring,
                    attempts,
                    wave_state.worker_failure_types,
                    wave_state.retry_failure_reasons,
                )
            generation_all_job_results = wave_state.all_job_results
            total_crossover_jobs_gen = wave_state.total_crossover_jobs
            generation_acceptance = created / max(attempts, 1)
            recent_acceptance_ratios.append(generation_acceptance)
            profile_counters["offspring_attempts_total"] += attempts
            profile_counters["pairing_cut_attempts_total"] = (
                profile_counters.get("pairing_cut_attempts_total", 0)
                + wave_state.pairing_cuts
            )
            for reason, count in wave_state.retry_failure_reasons.items():
                profile_retry_failures[reason] = (
                    profile_retry_failures.get(reason, 0) + count
                )
            accumulate_timing(
                profile_timings, "offspring_mutation_queue_s", offspring_queue_s
            )
            accumulate_timing(
                profile_timings,
                "offspring_parent_select_s",
                wave_state.t_parent_select_s,
            )
            accumulate_timing(
                profile_timings,
                "offspring_operator_setup_s",
                wave_state.t_operator_setup_s,
            )
            accumulate_timing(
                profile_timings, "offspring_crossover_s", wave_state.t_crossover_s
            )
            accumulate_timing(
                profile_timings, "offspring_mutation_s", wave_state.t_mutation_s
            )
            accumulate_timing(
                profile_timings,
                "offspring_unrelaxed_insert_s",
                wave_state.t_db_unrelaxed_s,
            )
            accumulate_timing(
                profile_timings,
                "offspring_parallel_wall_s",
                wave_state.t_parallel_wall_s,
            )
            profile_counters["offspring_created"] += created
            profile_counters["offspring_mutations_requested"] = profile_counters.get(
                "offspring_mutations_requested", 0
            ) + sum(
                1 for r in generation_all_job_results if r.get("mutation_requested")
            )
            profile_counters["offspring_mutations_applied"] = profile_counters.get(
                "offspring_mutations_applied", 0
            ) + sum(1 for r in generation_all_job_results if r.get("mutation_applied"))

            log_generation_offspring_summaries(
                logger,
                verbosity=verbosity,
                job_results=generation_all_job_results,
                total_jobs=total_crossover_jobs_gen,
                created=created,
                n_offspring=n_offspring,
                attempts=attempts,
            )
            if operator_credit is not None:
                log_mutation_structure_yield(
                    logger,
                    operator_credit,
                    verbosity=verbosity,
                )
            offspring_count = eligible_count
            post_db_read = float(profile_timings.get("db_read_s", 0.0))
            post_relax = float(profile_timings.get("relax_batch_s", 0.0))
            post_db_write = float(profile_timings.get("db_write_s", 0.0))
            post_pop_update = float(profile_timings.get("population_update_s", 0.0))
            gen_db_read_s = max(0.0, post_db_read - pre_db_read)
            gen_relax_s = max(0.0, post_relax - pre_relax)
            gen_db_write_s = max(0.0, post_db_write - pre_db_write)
            gen_pop_update_s_from_relax = max(0.0, post_pop_update - pre_pop_update)
            pop_update_s = gen_pop_update_s_from_relax
            generation_wall_s = perf_counter() - t_loop
            log_relaxation_summary(
                logger,
                verbosity=verbosity,
                eligible=eligible_count,
                ineligible=ineligible_count,
                reasons=ineligible_reasons,
            )
            if offspring_count > 0:
                profile_counters["offspring_relaxed"] += int(offspring_count)

            if per_generation is not None:
                gen_timings = {
                    "parent_select_s": wave_state.t_parent_select_s,
                    "operator_setup_s": wave_state.t_operator_setup_s,
                    "crossover_s": wave_state.t_crossover_s,
                    "mutation_s": wave_state.t_mutation_s,
                    "db_unrelaxed_insert_s": wave_state.t_db_unrelaxed_s,
                    "offspring_parallel_wall_s": wave_state.t_parallel_wall_s,
                    "torchsim_db_read_s": gen_db_read_s,
                    "torchsim_relax_s": gen_relax_s,
                    "torchsim_db_write_s": gen_db_write_s,
                    "torchsim_relax_call_wall_s": relax_call_wall_s,
                    "population_update_s": pop_update_s,
                    "population_update_s_from_relax": gen_pop_update_s_from_relax,
                    "offspring_loop_wall_s": generation_wall_s,
                    "pipeline_overlapped_s": gen_pipeline_overlapped_s,
                }
                per_generation.append(
                    {
                        "generation": int(generation),
                        "n_offspring_target": int(n_offspring),
                        "offspring_created": int(created),
                        "attempts": int(attempts),
                        "acceptance_ratio": float(generation_acceptance),
                        "offspring_relaxed_this_call": int(offspring_count),
                        "retry_failures": dict(wave_state.retry_failure_reasons),
                        "timings_s": gen_timings,
                    }
                )

            if early_stopping_niter > 0 or use_adaptive_mutations:
                cur_diversity_epoch = int(getattr(population, "_diversity_epoch", 0))
                if (
                    fitness_strategy == FitnessStrategy.DIVERSITY
                    and cur_diversity_epoch != last_diversity_epoch
                ):
                    last_diversity_epoch = cur_diversity_epoch
                    # Reference-set expansion shifts diversity scores downward;
                    # re-baseline best_value on the new epoch scale so genuine
                    # later improvements are not masked by the stale epoch peak.
                    epoch_scores = [
                        float(val)
                        for a in population.pop
                        if (val := get_fitness_from_atoms(a, default=None)) is not None
                    ]
                    if epoch_scores and best_value is not None:
                        best_value = min(best_value, max(epoch_scores))
                min_stop_delta = (
                    max(1e-3, 0.05 * resolved_ga_energy_tol)
                    if fitness_strategy == FitnessStrategy.LOW_ENERGY
                    else 1e-4
                )
                best_value, generations_without_improvement, should_stop = (
                    update_early_stopping_state_unified(
                        population=population,
                        fitness_strategy=fitness_strategy,
                        best_value=best_value,
                        generations_without_improvement=generations_without_improvement,
                        early_stopping_niter=early_stopping_niter,
                        min_delta=min_stop_delta,
                    )
                )
                if early_stopping_niter > 0 and should_stop:
                    stopping_metric = (
                        "fitness"
                        if fitness_strategy != FitnessStrategy.LOW_ENERGY
                        else "energy"
                    )
                    log_info_v(
                        logger,
                        "Early stopping triggered: no %s improvement for %d generations (best %s: %.6f)",
                        stopping_metric,
                        generations_without_improvement,
                        stopping_metric,
                        best_value,
                        verbosity=verbosity,
                    )
                    break

        if not unrelaxed_drained:
            flush_eligible, _flush_ineligible, _flush_reasons = (
                _relax_unrelaxed_candidates(
                    da,
                    active_relaxer,
                    population=population,
                    max_batch=batch_size,
                    profiling=profile_timings,
                    counters=profile_counters,
                    **relax_commit_kwargs,
                )
            )
            if flush_eligible > 0:
                profile_counters["offspring_relaxed"] += int(flush_eligible)

        all_minima = collect_run_minima(
            da,
            run_id=run_id,
            ga_eligible_default=False,
            operation_name="get_final_all_relaxed_candidates",
        )

        log_info_v(
            logger,
            "GA evolution complete: found %d minima",
            len(all_minima),
            verbosity=verbosity,
        )
        drain_inductor_filelock_summary(logger)

        # Sort by fitness (highest first) for non-default strategies
        sort_minima_by_fitness(
            all_minima=all_minima,
            fitness_strategy=fitness_strategy,
            logger=logger,
            verbosity=verbosity,
        )
        _emit_ga_timing()

        return all_minima

    except BaseException:
        exc_occurred = True
        raise

    finally:
        # Shut down the GPU relax worker and offspring pool before close_data_connection.
        if gpu_relax_worker is not None:
            gpu_relax_worker.shutdown()
        if offspring_executor is not None:
            offspring_executor.shutdown(wait=True)
        _OFFSPRING_WORKER_STATE.clear()
        if caller_supplied_relaxer:
            for attr_name, saved_val in relaxer_saved_attrs.items():
                if saved_val is _attr_missing:
                    if hasattr(active_relaxer, attr_name):
                        delattr(active_relaxer, attr_name)
                else:
                    setattr(active_relaxer, attr_name, saved_val)
        if da is not None:
            close_data_connection(da, rollback=exc_occurred)
