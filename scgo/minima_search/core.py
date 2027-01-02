"""Core workflow functions for global optimization.

Coordinates datetime-tagged runs, manages output, filters results, validates minima.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import pickle
import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, FileIOCalculator
from ase.calculators.genericfileio import GenericFileIOCalculator
from ase.data import atomic_numbers

from scgo.algorithms import bh_go, ga_go, simple_go
from scgo.algorithms.search_context import sort_minima_by_fitness
from scgo.algorithms.start_generators import rattle_mobile_slab_positions
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.hierarchical import (
    build_hierarchical_core_fragment_cluster,
)
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
    DEFAULT_SLAB_ADSORBATE_RATTLE_STRENGTH_A,
    DEFAULT_SLAB_RATTLE_STRENGTH_A,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.database.discovery import _filter_by_composition, discover_db_files
from scgo.database.helpers import load_previous_run_results
from scgo.exceptions import (
    SCGODatabaseError,
    SCGOFileError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization import create_initial_cluster
from scgo.initialization.atomic_radii import (
    build_blmin_from_zs,
    mean_covalent_bond_length,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    VACUUM_DEFAULT,
)
from scgo.metadata.atoms import ensure_final_id, get_tag, get_tags, set_tags
from scgo.metadata.persist import mark_final_minima_in_db
from scgo.metadata.provenance import output_json_provenance
from scgo.metadata.run_dir import (
    RunDirJSONEncoder,
    ensure_run_id,
    save_run_dir_record,
)
from scgo.surface.config import SurfaceSystemConfig, full_adsorbate_slab_composition
from scgo.surface.deposition import create_deposited_cluster
from scgo.surface.partition import (
    SlabSearchPartition,
    prepare_slab_search_surface_config,
)
from scgo.surface.validation import (
    validate_stored_mobile_partition_metadata,
    validate_stored_slab_adsorbate_metadata,
)
from scgo.system_types import (
    SYSTEM_TYPE_POLICIES,
    AdsorbateDefinition,
    StructureValidationPolicy,
    SystemPolicy,
    SystemType,
    extract_adsorbate_definition_from_params,
    get_system_policy,
    resolve_mobile_composition,
    resolve_structure_mic,
    validate_adsorbate_definition,
    validate_minimum_structure,
)
from scgo.system_types.dedup_geometry import resolve_uniqueness_geometry
from scgo.system_types.policy import (
    resolve_and_validate_surface_config,
    validate_system_composition,
)
from scgo.ts_search.neb_alignment import align_product_for_neb
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.comparators import uniqueness_settings_from_mapping
from scgo.utils.cuda import is_cuda_oom_error
from scgo.utils.fitness_strategies import resolve_fitness_strategy
from scgo.utils.helpers import (
    adsorbate_primary_cell_shift,
    apply_primary_cell_shift,
    canonicalize_storage_frame,
    filter_unique_minima,
    get_cluster_formula,
    is_true_minimum,
    prepare_atoms_for_xyz_export,
    resolve_energy_tolerance,
)
from scgo.utils.logging import get_logger, log_debug_v, log_info_v, validate_verbosity
from scgo.utils.output_paths import (
    has_matching_xyz_files,
    prune_stale_xyz_files,
    resolve_run_path_key,
)
from scgo.utils.parallel_workers import resolve_n_jobs_for_tasks
from scgo.utils.phase_logging import (
    format_count_of,
    format_count_summary,
    format_counted,
    with_detail,
)
from scgo.utils.rng_helpers import create_child_rng
from scgo.utils.run_helpers import SIMPLE_GO_ACCEPTED_KWARGS
from scgo.utils.torchsim_policy import (
    is_gpu_or_torch_calculator as _is_gpu_or_torch_calculator,
)
from scgo.utils.validation import validate_composition, validate_safe_path_segment

logger = get_logger(__name__)

_VALIDATION_CALCULATOR: Calculator | None = None
_MIN_PARALLEL_VALIDATION_CANDIDATES = 4
_VALIDATION_CANDIDATE_ERRORS = (
    ValueError,
    RuntimeError,
    OSError,
    FloatingPointError,
)
_SYSTEM_TYPE_REQUIRED_MSG = (
    "system_type must be set in global_optimizer_kwargs "
    "(e.g. 'gas_cluster', 'surface_cluster')."
)


def _sanitize_atoms_run_id(raw: object) -> str:
    """Sanitize a DB-sourced ``atoms_run_id`` into a single safe filename segment."""
    if isinstance(raw, str):
        try:
            return validate_safe_path_segment(raw, "run_id")
        except SCGOValidationError:
            pass
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "")).strip("._") or "unknown"


def _prune_stale_final_xyz(
    final_xyz_dir: str | Path,
    path_key: str,
    *,
    keep: set[Path],
) -> None:
    """Remove superseded ``{path_key}_minimum_*.xyz`` files not in ``keep``."""
    prune_stale_xyz_files(final_xyz_dir, f"{path_key}_minimum_", "*.xyz", keep=keep)


def _calculator_needs_workdir(calculator: Calculator) -> bool:
    """Return True if *calculator* writes files to a per-calculation workdir."""
    return isinstance(calculator, (FileIOCalculator, GenericFileIOCalculator))


@contextmanager
def _temporary_calculator_directory(
    calculator: Calculator,
    directory: str,
) -> Iterator[None]:
    """Temporarily point a file-based ASE calculator at *directory* and restore it."""
    if not hasattr(calculator, "directory"):
        yield
        return
    prev_dir = calculator.directory
    calculator.directory = directory
    try:
        yield
    finally:
        calculator.directory = prev_dir


def _init_validation_worker(calculator: Calculator) -> None:
    global _VALIDATION_CALCULATOR
    _VALIDATION_CALCULATOR = calculator


def _validate_one_candidate(
    calculator: Calculator,
    atoms: Atoms,
    *,
    fmax_threshold: float,
    check_hessian: bool,
    imag_freq_threshold: float | str,
    base_workdir: str | None = None,
) -> bool:
    """Validate one candidate, isolating FileIO calculators in a per-candidate temp dir."""
    with ExitStack() as stack:
        if _calculator_needs_workdir(calculator) and hasattr(calculator, "directory"):
            root_dir = base_workdir or str(calculator.directory or ".")
            os.makedirs(root_dir, exist_ok=True)
            work_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="cand_", dir=root_dir)
            )
            stack.enter_context(_temporary_calculator_directory(calculator, work_dir))
        return is_true_minimum(
            atoms=atoms,
            calculator=calculator,
            fmax_threshold=fmax_threshold,
            check_hessian=check_hessian,
            imag_freq_threshold=imag_freq_threshold,
        )


def _validate_minimum_worker(
    payload: tuple[float, Atoms, float, bool, float | str],
) -> tuple[float, Atoms] | None:
    energy, atoms, fmax_threshold, check_hessian, imag_freq_threshold = payload
    if _VALIDATION_CALCULATOR is None:
        raise SCGORuntimeError("Validation worker calculator not initialized")
    if _validate_one_candidate(
        _VALIDATION_CALCULATOR,
        atoms,
        fmax_threshold=fmax_threshold,
        check_hessian=check_hessian,
        imag_freq_threshold=imag_freq_threshold,
    ):
        return (energy, atoms)
    return None


def _validate_candidates_parallel(
    calculator: Calculator,
    payloads: list[tuple[float, Atoms, float, bool, float | str]],
    n_workers: int,
    *,
    failed_indices_out: list[int] | None = None,
) -> tuple[bool, list[tuple[float, Atoms]]]:
    """Validate candidates in a spawned process pool; return ``(ok, minima)``.

    Returns ``(False, [])`` when parallel startup is skipped (e.g. GPU or
    PyTorch-backed calculator) or fails so the caller can fall back to
    sequential validation. Successful runs return ``(True, validated_minima)``;
    if ``failed_indices_out`` is given, indices of any partially-failed tasks
    are appended to it so the caller can re-run them sequentially.
    """
    if n_workers <= 1 or not payloads:
        return False, []

    if _is_gpu_or_torch_calculator(calculator):
        logger.info(
            "Skipping ProcessPoolExecutor validation for GPU/PyTorch-backed "
            "calculator %s; falling back to sequential validation",
            type(calculator).__name__,
        )
        return False, []

    logger.info(
        "Validating %d unique candidates with up to %d parallel workers...",
        len(payloads),
        n_workers,
    )
    validated_minima: list[tuple[float, Atoms]] = []
    failed_indices: list[int] = []
    try:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_validation_worker,
            initargs=(calculator,),
        ) as executor:
            futures = [
                executor.submit(_validate_minimum_worker, payload)
                for payload in payloads
            ]
            for idx, future in enumerate(futures):
                try:
                    validated = future.result()
                except SCGORuntimeError:
                    # Systematic worker initialization / runtime failure must
                    # trigger the outer sequential fallback instead of silently
                    # dropping every candidate.
                    raise
                except _VALIDATION_CANDIDATE_ERRORS as e:
                    if is_cuda_oom_error(e):
                        raise
                    failed_indices.append(idx)
                    logger.warning("Parallel validation task %d failed: %s", idx + 1, e)
                    continue
                if validated is not None:
                    validated_minima.append(validated)
    except (
        TypeError,
        AttributeError,
        OSError,
        RuntimeError,
        pickle.PicklingError,
        BrokenProcessPool,
    ) as e:
        if is_cuda_oom_error(e):
            raise
        logger.warning(
            "Parallel validation failed (%s); falling back to sequential",
            e,
        )
        return False, []

    if len(failed_indices) == len(payloads):
        logger.warning(
            "All %d parallel validation tasks raised exceptions; "
            "falling back to sequential validation",
            len(failed_indices),
        )
        return False, []

    if failed_indices and failed_indices_out is not None:
        failed_indices_out.extend(failed_indices)

    return True, validated_minima


def _create_surface_initialized_atoms(
    *,
    composition: list[str],
    surface_config: SurfaceSystemConfig,
    rng: np.random.Generator,
    adsorbate_definition: AdsorbateDefinition | None = None,
    adsorbate_fragment_template: Atoms | None = None,
    cluster_adsorbate_config: Any = None,
    system_type: SystemType | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_deposited_core: Atoms | None = None,
    prepared_partition: SlabSearchPartition | None = None,
) -> Atoms:
    working_config = surface_config
    policy = get_system_policy(system_type) if system_type is not None else None
    n_fixed = 0
    partition: SlabSearchPartition | None = None
    if policy is not None and policy.slab_is_search_target:
        if prepared_partition is not None:
            partition = prepared_partition
        else:
            working_config, partition = prepare_slab_search_surface_config(
                surface_config
            )
        n_fixed = partition.n_fixed
        if not policy.has_adsorbate:
            d_cov = mean_covalent_bond_length(partition.mobile_slab_symbols)
            rattle_scale = d_cov / DEFAULT_REFERENCE_BOND_DIAMETER_A
            return rattle_mobile_slab_positions(
                working_config.slab,
                n_fixed=n_fixed,
                rattle_strength=DEFAULT_SLAB_RATTLE_STRENGTH_A * rattle_scale,
                rng=rng,
            )
        # Adsorbate-only deposit onto the reordered slab.
        if adsorbate_definition is not None and not isinstance(
            adsorbate_definition, AdsorbateDefinition
        ):
            raise SCGOValidationError(
                "adsorbate_definition must be an AdsorbateDefinition or None, "
                f"got {type(adsorbate_definition).__name__}."
            )
        deposit_composition = (
            list(adsorbate_definition.adsorbate_symbols)
            if adsorbate_definition is not None
            else []
        )
    else:
        deposit_composition = list(composition)

    slab = working_config.slab
    n_slab = len(slab)
    if policy is not None and policy.slab_is_search_target and n_fixed < n_slab:
        mobile_syms = (
            list(partition.mobile_slab_symbols)
            if partition is not None
            else slab.get_chemical_symbols()[n_fixed:]
        ) + list(deposit_composition)
        d_cov = mean_covalent_bond_length(mobile_syms)
        rattle_scale = d_cov / DEFAULT_REFERENCE_BOND_DIAMETER_A
        slab = rattle_mobile_slab_positions(
            slab,
            n_fixed=n_fixed,
            rattle_strength=DEFAULT_SLAB_ADSORBATE_RATTLE_STRENGTH_A * rattle_scale,
            rng=rng,
        )
        working_config = replace(working_config, slab=slab)
    n_top = len(deposit_composition)
    if n_top == 0 and policy is not None and policy.slab_is_search_target:
        raise SCGORuntimeError(
            "surface_adsorbate initialization requires adsorbate symbols."
        )
    all_zs = sorted(
        {int(z) for z in slab.numbers}
        | {int(atomic_numbers[s]) for s in deposit_composition}
    )
    blmin = build_blmin_from_zs(all_zs, ratio=BLMIN_RATIO_DEFAULT)
    deposited = create_deposited_cluster(
        composition=deposit_composition,
        slab=slab,
        blmin=blmin,
        rng=rng,
        config=working_config,
        adsorbate_definition=adsorbate_definition,
        adsorbate_fragment_template=adsorbate_fragment_template,
        cluster_adsorbate_config=cluster_adsorbate_config,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        fixed_deposited_core=fixed_deposited_core,
    )
    if deposited is None:
        raise SCGORuntimeError("Failed to create initial surface-supported structure.")
    return deposited


def _create_gas_cluster_adsorbate_initial_atoms(
    *,
    rng: np.random.Generator,
    adsorbate_definition: Any,
    adsorbate_fragment_template: Atoms | None = None,
    cluster_adsorbate_config: Any = None,
    vacuum: float = VACUUM_DEFAULT,
    init_mode: str = "smart",
    max_hierarchical_attempts: int = DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_core: Atoms | None = None,
) -> Atoms:
    """Build hierarchical gas-phase core+fragment seed for adsorbate runs."""
    atoms = build_hierarchical_core_fragment_cluster(
        adsorbate_definition,
        rng,
        previous_search_glob,
        adsorbate_fragment_template,
        cluster_adsorbate_config,
        cluster_init_vacuum=vacuum,
        init_mode=init_mode,
        max_placement_attempts=max_hierarchical_attempts,
        verbosity=verbosity,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        fixed_core=fixed_core,
    )
    if atoms is None:
        raise SCGORuntimeError(
            "Failed to build hierarchical gas-phase core+fragment seed; "
            "increase max_hierarchical_attempts or relax fragment placement."
        )
    return atoms


def _is_slab_surface_minimum(atoms: Atoms) -> tuple[bool, int]:
    """Return whether ``atoms`` is a slab surface minimum and its ``n_slab_atoms``."""
    raw_st = get_tag(atoms, "system_type")
    n_slab = int(get_tag(atoms, "n_slab_atoms", 0) or 0)
    policy = (
        SYSTEM_TYPE_POLICIES.get(cast(SystemType, raw_st))
        if isinstance(raw_st, str)
        else None
    )
    return bool(policy and policy.uses_surface and n_slab > 0), n_slab


def _resolve_surface_alignment_kwargs(
    policy: SystemPolicy,
) -> dict[str, Any] | None:
    """Resolve slab final-write alignment knobs from the system policy."""
    if not policy.uses_surface:
        return None
    return {
        "enable_cell_remap": policy.neb_surface_cell_remap,
        "max_lattice_shift": DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    }


def _resolve_n_core_mobile_for_alignment(
    atoms: Atoms,
    global_optimizer_kwargs: dict[str, Any],
) -> int | None:
    """Resolve core mobile count for surface PBC final-write alignment."""
    n_core_meta = get_tag(atoms, "n_core_atoms", None)
    if n_core_meta is not None:
        try:
            n_core = int(n_core_meta)
        except (TypeError, ValueError):
            pass
        else:
            if n_core >= 0:
                return n_core

    ads_def = extract_adsorbate_definition_from_params(global_optimizer_kwargs)
    if ads_def is not None:
        return int(ads_def.n_core)
    return None


def _align_slab_minimum_to_reference(
    reference: Atoms,
    candidate: Atoms,
    *,
    n_slab: int,
    enable_cell_remap: bool,
    max_lattice_shift: int,
    n_core_mobile: int | None = None,
) -> None:
    """Align ``candidate`` to ``reference`` using the TS endpoint protocol (in-place).

    Reuses the shared NEB rigid-alignment entry point so GO final writes and NEB
    share one contract. Discrete symmetry copies are off here (lattice shifts
    remain). Constraint projectors are skipped (same contract as NEB
    ``interpolate(..., apply_constraint=False)``).
    """
    aligned, _used_symmetry_copy = align_product_for_neb(
        reference,
        candidate.get_positions(),
        n_slab=n_slab,
        surface_cell_remap=enable_cell_remap,
        surface_max_lattice_shift=max_lattice_shift,
        n_core_mobile=n_core_mobile,
        allow_symmetry_copies=False,
    )
    candidate.set_positions(aligned, apply_constraint=False)
    candidate.set_cell(reference.cell)
    candidate.pbc = reference.pbc


# Consumed by ``scgo`` for hierarchical/surface init only; not passed to simple/BH.
_INIT_ONLY_OPTIMIZER_KWARGS = frozenset(
    {
        "vacuum",
        "init_mode",
        "max_hierarchical_attempts",
        "previous_search_glob",
    }
)

# Kwargs consumed by ``scgo`` or ``simple_go`` only, never accepted by ``bh_go``.
_BH_EXCLUDED_OPTIMIZER_KWARGS = _INIT_ONLY_OPTIMIZER_KWARGS | frozenset(
    {"logfile", "trajectory"}
)

# Kwargs consumed by ``scgo`` or ``simple_go`` only, never accepted by ``ga_go``
# (``ga_go`` accepts ``vacuum`` and ``previous_search_glob`` directly).
_GA_EXCLUDED_OPTIMIZER_KWARGS = frozenset(
    {"init_mode", "max_hierarchical_attempts", "logfile", "trajectory"}
)


# Allowlist of kwargs accepted by ``simple_go`` (derived from SIMPLE_GO_ACCEPTED_KWARGS).
_SIMPLE_GO_CALL_KWARGS = (SIMPLE_GO_ACCEPTED_KWARGS - {"niter"}) | frozenset(
    {
        "adsorbate_definition",
        "cluster_adsorbate_config",
        "enforce_adsorbate_subgraph_integrity",
        "logfile",
        "trajectory",
    }
)


def _optimizer_kwargs_for_algorithm_call(
    optimizer_kwargs: dict[str, Any],
    *,
    global_optimizer: str,
) -> dict[str, Any]:
    """Return kwargs safe to pass to GA/BH/simple after initial structure construction."""
    if global_optimizer == "ga":
        return {
            key: value
            for key, value in optimizer_kwargs.items()
            if key not in _GA_EXCLUDED_OPTIMIZER_KWARGS
        }
    if global_optimizer == "simple":
        return {
            key: value
            for key, value in optimizer_kwargs.items()
            if key in _SIMPLE_GO_CALL_KWARGS
        }
    return {
        key: value
        for key, value in optimizer_kwargs.items()
        if key not in _BH_EXCLUDED_OPTIMIZER_KWARGS
    }


def _sanitize_global_optimizer_kwargs_for_metadata(
    global_optimizer_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Copy GO kwargs for JSON metadata, dropping non-serializable objects.

    ``relaxer``, ``adsorbate_fragment_template`` and ``cluster_adsorbate_config``
    are dropped; ``surface_config`` is replaced by a plain-dict slab summary.

    Raises:
        SCGOValidationError: If ``surface_config`` is set but is not a
            :class:`~scgo.surface.config.SurfaceSystemConfig`.
    """
    gok = global_optimizer_kwargs.copy()
    gok.pop("relaxer", None)
    gok.pop("adsorbate_fragment_template", None)
    gok.pop("cluster_adsorbate_config", None)
    if not isinstance(gok.get("reference_core"), Atoms):
        gok.pop("reference_core", None)
    surface_config = gok.pop("surface_config", None)
    if surface_config is not None:
        if not isinstance(surface_config, SurfaceSystemConfig):
            raise SCGOValidationError(
                "surface_config must be a SurfaceSystemConfig instance or None"
            )
        slab = surface_config.slab
        n_slab = len(slab)
        gok["surface_config"] = {
            "present": True,
            "n_slab_atoms": n_slab,
            "slab_chemical_symbols": slab.get_chemical_symbols(),
            "surface_normal_axis": surface_config.surface_normal_axis,
            "fix_all_slab_atoms": surface_config.fix_all_slab_atoms,
            "n_fix_bottom_slab_layers": surface_config.n_fix_bottom_slab_layers,
            "n_relax_top_slab_layers": surface_config.n_relax_top_slab_layers,
            "adsorption_height_min": surface_config.adsorption_height_min,
            "adsorption_height_max": surface_config.adsorption_height_max,
            "comparator_use_mic": surface_config.comparator_use_mic,
            "cluster_init_vacuum": surface_config.cluster_init_vacuum,
            "init_mode": surface_config.init_mode,
            "max_placement_attempts": surface_config.max_placement_attempts,
        }
    return gok


# Algorithm registry
_ALGORITHM_REGISTRY: dict[str, Callable[..., list[tuple[float, Atoms]]]] = {
    "simple": simple_go,
    "bh": bh_go,
    "ga": ga_go,
}


def _provenance_run_id(provenance: dict[str, Any]) -> str:
    return provenance.get("run_id") or provenance.get("scgo_source_run_id") or "unknown"


def _require_calculator(calculator: Calculator | None) -> Calculator:
    """Require an explicit ASE calculator for global optimization."""
    if calculator is None:
        raise SCGOValidationError(
            "calculator_for_global_optimization is required. "
            "Pass an ASE calculator (e.g. EMT() in tests)."
        )
    return calculator


def _validate_common_run_inputs(
    *,
    composition: list[str],
    global_optimizer_kwargs: dict[str, Any],
    output_dir: str,
    rng: np.random.Generator,
    verbosity: int,
) -> SystemPolicy:
    """Validate arguments shared by :func:`scgo` and :func:`run_trials`."""
    if not isinstance(output_dir, str) or not output_dir:
        raise SCGOValidationError("output_dir must be a non-empty string")

    if not isinstance(rng, np.random.Generator):
        raise SCGOValidationError("rng must be a numpy.random.Generator")

    validate_verbosity(verbosity)

    raw_system_type = global_optimizer_kwargs.get("system_type")
    if isinstance(raw_system_type, str):
        policy = get_system_policy(cast(SystemType, raw_system_type))
        validate_system_composition(composition, policy)
        return policy
    validate_composition(composition, allow_empty=False, allow_tuple=False)
    raise SCGOValidationError(_SYSTEM_TYPE_REQUIRED_MSG)


@dataclass(frozen=True)
class _PreparedRunInputs:
    """Validated and normalized inputs shared by :func:`scgo` and :func:`run_trials`."""

    composition: list[str]
    policy: SystemPolicy
    optimizer_name_lower: str
    optimizer_kwargs: dict[str, Any]
    surface_config: SurfaceSystemConfig | None
    adsorbate_definition: AdsorbateDefinition | None
    calculator: Calculator
    prepared_surface_config: SurfaceSystemConfig | None = None
    slab_partition: SlabSearchPartition | None = None


def _prepare_run_inputs(
    *,
    composition: list[str],
    global_optimizer: str,
    global_optimizer_kwargs: dict[str, Any],
    output_dir: str,
    rng: np.random.Generator,
    calculator_for_global_optimization: Calculator | None,
    verbosity: int,
    run_id: str | None = None,
    context: str = "scgo",
) -> _PreparedRunInputs:
    """Run pre-flight validation and composition normalization once."""
    policy = _validate_common_run_inputs(
        composition=composition,
        global_optimizer_kwargs=global_optimizer_kwargs,
        output_dir=output_dir,
        rng=rng,
        verbosity=verbosity,
    )
    if not isinstance(global_optimizer, str) or (
        global_optimizer.lower() not in _ALGORITHM_REGISTRY
    ):
        raise SCGOValidationError(
            f"Unknown global_optimizer: {global_optimizer}. "
            f"Must be one of {list(_ALGORITHM_REGISTRY.keys())}"
        )
    optimizer_name_lower = global_optimizer.lower()
    calculator = _require_calculator(calculator_for_global_optimization)
    if run_id is not None:
        validate_safe_path_segment(run_id, "run_id")

    # Filter keys handled at scgo/run_trials level so **optimizer_kwargs cannot
    # override explicit run_id/clean.
    optimizer_kwargs = {
        k: v
        for k, v in global_optimizer_kwargs.items()
        if k not in {"run_id", "clean", "timing_output_dir", "timing_collector"}
    }
    if "fitness_strategy" in optimizer_kwargs:
        optimizer_kwargs["fitness_strategy"] = resolve_fitness_strategy(
            optimizer_kwargs["fitness_strategy"], allow_none=False
        )

    system_type = policy.system_type
    surface_cfg = resolve_and_validate_surface_config(
        system_type,
        [("surface_config", optimizer_kwargs.get("surface_config"))],
    )
    prepared_surface_cfg = surface_cfg
    slab_partition: SlabSearchPartition | None = None
    if policy.slab_is_search_target and isinstance(surface_cfg, SurfaceSystemConfig):
        prepared_surface_cfg, slab_partition = prepare_slab_search_surface_config(
            surface_cfg
        )
    ads_def = extract_adsorbate_definition_from_params(optimizer_kwargs)
    resolved_composition = list(composition)
    if ads_def is not None and policy.has_adsorbate:
        resolved_composition, ads_def = resolve_mobile_composition(
            resolved_composition, ads_def, context=context
        )
    if ads_def is not None:
        optimizer_kwargs["adsorbate_definition"] = ads_def
    validate_adsorbate_definition(
        system_type=system_type,
        composition=resolved_composition,
        adsorbate_definition=ads_def,
        context=context,
    )
    return _PreparedRunInputs(
        composition=resolved_composition,
        policy=policy,
        optimizer_name_lower=optimizer_name_lower,
        optimizer_kwargs=optimizer_kwargs,
        surface_config=surface_cfg,
        adsorbate_definition=ads_def,
        calculator=calculator,
        prepared_surface_config=prepared_surface_cfg,
        slab_partition=slab_partition,
    )


def _compact_structural_gate_reason(message: str) -> str:
    """Short label for grouping final-gate drops (strip wrapper and details)."""
    text = message.removeprefix("Mobile-region validation failed: ").strip()
    return text.split(" (", 1)[0].strip().rstrip(".") or "structural gate"


def _gate_structurally_valid_candidates(
    candidates: list[tuple[float, Atoms]],
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    n_slab: int | None,
    global_optimizer_kwargs: dict[str, Any],
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    *,
    adsorbate_definition: AdsorbateDefinition | None = None,
    n_slab_deposit: int | None = None,
    verbosity: int = 1,
) -> list[tuple[float, Atoms]]:
    """Run the final structural gate over candidate minima prior to deduplication.

    ``n_slab`` is applied uniformly when given; for non-surface systems it is
    ``None`` and resolved per-candidate from the ``n_slab_atoms`` tag.
    ``n_slab_deposit`` (slab-search types) marks the frozen bottom-layer prefix
    so the layer-stacking cutoff treats mobile top layers as search core —
    matching the GA storage gate. Default verbosity logs one drop summary;
    per-candidate detail is DEBUG.
    """
    valid: list[tuple[float, Atoms]] = []
    dropped: list[tuple[float, str]] = []
    validation = StructureValidationPolicy(
        connectivity_factor=global_optimizer_kwargs.get("connectivity_factor"),
        cluster_adsorbate_config=cluster_adsorbate_config,
        allow_cluster_fragmentation=bool(
            global_optimizer_kwargs.get("allow_cluster_fragmentation", False)
        ),
        allow_adsorbate_surface_detachment=bool(
            global_optimizer_kwargs.get("allow_adsorbate_surface_detachment", False)
        ),
        enforce_adsorbate_subgraph_integrity=bool(
            global_optimizer_kwargs.get("enforce_adsorbate_subgraph_integrity", True)
        ),
        n_slab_deposit=n_slab_deposit,
        target_point_group=global_optimizer_kwargs.get("target_point_group"),
        symmetry_tol=float(
            global_optimizer_kwargs.get("symmetry_tol", DEFAULT_SYMMETRY_TOL)
        ),
        symmetry_rmsd_max=float(
            global_optimizer_kwargs.get("symmetry_rmsd_max", DEFAULT_SYMMETRY_RMSD_MAX)
        ),
    )
    if adsorbate_definition is not None and not isinstance(
        adsorbate_definition, AdsorbateDefinition
    ):
        raise SCGOValidationError(
            "adsorbate_definition must be an AdsorbateDefinition or None, "
            f"got {type(adsorbate_definition).__name__}."
        )
    coerced_ads_def = (
        adsorbate_definition
        if adsorbate_definition is not None
        else extract_adsorbate_definition_from_params(global_optimizer_kwargs)
    )
    for energy, atoms in candidates:
        resolved_n_slab = (
            n_slab if n_slab is not None else (get_tag(atoms, "n_slab_atoms") or 0)
        )
        try:
            validate_minimum_structure(
                atoms,
                system_type=system_type,
                surface_config=surface_config,
                n_slab=resolved_n_slab,
                adsorbate_definition=coerced_ads_def,
                validation=validation,
                rewrite_point_group=False,
            )
        except SCGOValidationError as exc:
            dropped.append((energy, str(exc)))
            continue
        valid.append((energy, atoms))
    if dropped:
        log_info_v(
            logger,
            "Final structural gate: %s",
            with_detail(
                f"kept {format_count_of(len(valid), len(candidates), after='candidates')}",
                format_count_summary(
                    Counter(_compact_structural_gate_reason(msg) for _, msg in dropped)
                ),
            ),
            verbosity=verbosity,
        )
        for energy, msg in dropped:
            log_debug_v(
                logger,
                "Dropping candidate (E=%.4f eV) failing final structural gate: %s",
                energy,
                msg,
                verbosity=verbosity,
            )
    return valid


def scgo(
    composition: list[str],
    global_optimizer: str,
    global_optimizer_kwargs: dict[str, Any],
    output_dir: str,
    rng: np.random.Generator,
    calculator_for_global_optimization: Calculator | None = None,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    timing_output_dir: str | None = None,
    timing_collector: list[dict[str, Any]] | None = None,
    *,
    _prepared: _PreparedRunInputs | None = None,
) -> list[tuple[float, Atoms]]:
    """Run global optimization for a fixed composition into one run directory."""
    prepared = (
        _prepared
        if _prepared is not None
        else _prepare_run_inputs(
            composition=composition,
            global_optimizer=global_optimizer,
            global_optimizer_kwargs=global_optimizer_kwargs,
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=calculator_for_global_optimization,
            verbosity=verbosity,
            run_id=run_id,
            context="scgo",
        )
    )

    timing_kwargs: dict[str, Any] = {}
    if timing_output_dir is not None:
        timing_kwargs["timing_output_dir"] = timing_output_dir
    if timing_collector is not None:
        timing_kwargs["timing_collector"] = timing_collector

    with _temporary_calculator_directory(prepared.calculator, output_dir):
        return _run_scgo_body(
            composition=prepared.composition,
            policy=prepared.policy,
            optimizer_name_lower=prepared.optimizer_name_lower,
            optimizer_kwargs=dict(prepared.optimizer_kwargs),
            surface_cfg=prepared.prepared_surface_config,
            slab_partition=prepared.slab_partition,
            ads_def=prepared.adsorbate_definition,
            timing_kwargs=timing_kwargs,
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=prepared.calculator,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
        )


def _run_scgo_body(
    *,
    composition: list[str],
    policy: SystemPolicy,
    optimizer_name_lower: str,
    optimizer_kwargs: dict[str, Any],
    surface_cfg: SurfaceSystemConfig | None,
    slab_partition: SlabSearchPartition | None,
    ads_def: AdsorbateDefinition | None,
    timing_kwargs: dict[str, Any],
    output_dir: str,
    rng: np.random.Generator,
    calculator_for_global_optimization: Calculator,
    verbosity: int,
    run_id: str | None,
    clean: bool,
) -> list[tuple[float, Atoms]]:
    system_type = policy.system_type
    if (
        policy.has_adsorbate
        and not policy.uses_surface
        and ads_def is not None
        and ads_def.n_core == 0
    ):
        log_info_v(
            logger,
            "Gas adsorbate run with empty core_symbols: skipping global optimization",
            verbosity=verbosity,
        )
        return []

    os.makedirs(output_dir, exist_ok=True)

    algo_function = _ALGORITHM_REGISTRY[optimizer_name_lower]

    if optimizer_name_lower == "ga":
        ga_call_kwargs = _optimizer_kwargs_for_algorithm_call(
            optimizer_kwargs, global_optimizer="ga"
        )
        all_minima = ga_go(
            composition=composition,
            output_dir=output_dir,
            calculator=calculator_for_global_optimization,
            rng=rng,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
            **{**ga_call_kwargs, **timing_kwargs},
        )
    else:
        # Non-GA algorithms need explicit starting atoms.
        freeze_core_init = bool(optimizer_kwargs.get("freeze_core_geometry", False))
        ref_core_raw = optimizer_kwargs.get("reference_core")
        resolved_ref_core: Atoms | None = None
        if (
            freeze_core_init
            and ref_core_raw is not None
            and ads_def is not None
            and ads_def.core_symbols
        ):
            from scgo.cluster_adsorbate.constraints import (
                resolve_reference_core_atoms,
            )

            resolved_ref_core = resolve_reference_core_atoms(
                ref_core_raw,
                core_symbols=ads_def.core_symbols,
                slab_ref=(
                    surface_cfg.slab
                    if (policy.uses_surface and surface_cfg is not None)
                    else None
                ),
            )
        sym_kwargs: dict[str, Any] = {
            "target_point_group": optimizer_kwargs.get("target_point_group"),
            "symmetry_tol": float(
                optimizer_kwargs.get("symmetry_tol", DEFAULT_SYMMETRY_TOL)
            ),
            "symmetry_rmsd_max": float(
                optimizer_kwargs.get("symmetry_rmsd_max", DEFAULT_SYMMETRY_RMSD_MAX)
            ),
        }
        if policy.uses_surface and surface_cfg is not None:
            surface_config = surface_cfg
            if policy.slab_is_search_target:
                optimizer_kwargs["surface_config"] = surface_config
            optimizer_kwargs.setdefault("n_slab", len(surface_config.slab))
            atoms = _create_surface_initialized_atoms(
                composition=composition,
                surface_config=surface_config,
                rng=rng,
                adsorbate_definition=ads_def,
                adsorbate_fragment_template=optimizer_kwargs.get(
                    "adsorbate_fragment_template"
                ),
                cluster_adsorbate_config=optimizer_kwargs.get(
                    "cluster_adsorbate_config"
                ),
                system_type=system_type,
                fixed_deposited_core=resolved_ref_core,
                prepared_partition=slab_partition,
                **sym_kwargs,
            )
        elif policy.has_adsorbate and ads_def is not None:
            if optimizer_kwargs.get("adsorbate_fragment_template") is None:
                raise SCGOValidationError(
                    f"system_type={system_type!r} requires adsorbate_fragment_template "
                    "for hierarchical adsorbate initialization."
                )
            atoms = _create_gas_cluster_adsorbate_initial_atoms(
                rng=rng,
                adsorbate_definition=ads_def,
                adsorbate_fragment_template=optimizer_kwargs.get(
                    "adsorbate_fragment_template"
                ),
                cluster_adsorbate_config=optimizer_kwargs.get(
                    "cluster_adsorbate_config"
                ),
                vacuum=float(optimizer_kwargs.get("vacuum", VACUUM_DEFAULT)),
                init_mode=str(optimizer_kwargs.get("init_mode", "smart")),
                max_hierarchical_attempts=int(
                    optimizer_kwargs.get(
                        "max_hierarchical_attempts", DEFAULT_MAX_HIERARCHICAL_ATTEMPTS
                    )
                ),
                previous_search_glob=str(
                    optimizer_kwargs.get("previous_search_glob", DEFAULT_DB_GLOB)
                ),
                verbosity=verbosity,
                fixed_core=resolved_ref_core,
                **sym_kwargs,
            )
        else:
            atoms = create_initial_cluster(
                composition,
                vacuum=float(optimizer_kwargs.get("vacuum", VACUUM_DEFAULT)),
                rng=rng,
                previous_search_glob=str(
                    optimizer_kwargs.get("previous_search_glob", DEFAULT_DB_GLOB)
                ),
                mode=str(optimizer_kwargs.get("init_mode", "smart")),
                verbosity=verbosity,
                **sym_kwargs,
            )
        atoms.calc = calculator_for_global_optimization
        algo_kwargs = _optimizer_kwargs_for_algorithm_call(
            optimizer_kwargs,
            global_optimizer=optimizer_name_lower,
        )
        call_timing_kwargs = {} if optimizer_name_lower == "simple" else timing_kwargs
        all_minima = algo_function(
            atoms=atoms,
            output_dir=output_dir,
            rng=rng,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
            **algo_kwargs,
            **call_timing_kwargs,
        )

    if not all_minima:
        logger.info("Global optimization finished but found no valid minima")
        return []

    for _, atoms_obj in all_minima:
        set_tags(atoms_obj, run_id=run_id)

    return all_minima


def _discover_matching_other_dbs(
    output_dir: str | Path,
    *,
    run_id: str,
    prev_comp: list[str],
) -> tuple[list[Path], list[Path], dict[Path, str]]:
    """Return ``(current_dbs, matching_prior_dbs, run_id_by_path)`` under ``output_dir``."""
    from scgo.database.discovery import list_discovered_db_paths_with_run

    current_dbs: list[Path] = []
    other_dbs: list[Path] = []
    run_id_by_path: dict[Path, str] = {}
    for db_path_str, rid in list_discovered_db_paths_with_run(output_dir):
        if rid is None:
            continue
        db_path = Path(db_path_str)
        if rid == run_id:
            current_dbs.append(db_path)
        else:
            run_id_by_path[db_path] = rid
            other_dbs.append(db_path)
    matching_prior = (
        _filter_by_composition(Path(output_dir), other_dbs, prev_comp)
        if other_dbs
        else []
    )
    return current_dbs, matching_prior, run_id_by_path


def _tag_final_minima_in_scoped_dbs(
    final_minima_info: list[dict[str, Any]],
    *,
    output_dir: str,
    run_id: str,
    prev_comp: list[str],
    clean: bool,
    prior_db_paths: list[Path] | None = None,
) -> None:
    """Tag final minima and clear superseded ``final_unique_minimum`` flags.

    When ``clean=True``, only ``current_dbs`` are eligible to receive new
    ``final_unique_minimum`` tags, while matching-composition prior DBs in
    ``output_dir`` are still cleared so campaign-wide DB loaders (e.g.
    ``run_ts_search``) stay synchronized with ``final_unique_minima/``.
    """
    if prior_db_paths is not None and not clean:
        current_dbs = discover_db_files(
            output_dir,
            run_id=run_id,
            merge_registry=True,
            require_scgo=True,
            nested_under_run=True,
        )
        matching_prior = prior_db_paths
    else:
        current_dbs, matching_prior, _ = _discover_matching_other_dbs(
            output_dir, run_id=run_id, prev_comp=prev_comp
        )
    clear_db_paths = list(dict.fromkeys([*current_dbs, *matching_prior]))
    scoped_db_paths = current_dbs if clean else clear_db_paths
    try:
        tag_summary = mark_final_minima_in_db(
            final_minima_info,
            base_dir=output_dir,
            db_paths=scoped_db_paths,
            clear_db_paths=clear_db_paths,
        )
        rows_updated = int(tag_summary.get("rows_updated", 0))
        rows_already_current = int(tag_summary.get("rows_already_current", 0))
        rows_cleared = int(tag_summary.get("rows_cleared", 0))
        n_final = len(final_minima_info)
        rows_matched = rows_updated + rows_already_current
        log_fn = logger.warning if rows_matched < n_final else logger.info
        n_db = int(tag_summary.get("dbs_touched", 0))
        if n_final > 0 or n_db > 0:
            extras: list[str] = []
            if rows_already_current > 0:
                extras.append(f"{rows_already_current} already current")
            if rows_cleared > 0:
                extras.append(f"cleared {rows_cleared} stale")
            extra_suffix = f", {', '.join(extras)}" if extras else ""
            log_fn(
                "Tagged %s in DB under %s (%s touched%s)",
                format_count_of(rows_matched, n_final, after="final minima"),
                output_dir,
                format_counted(n_db, "database"),
                extra_suffix,
            )
    except (
        sqlite3.DatabaseError,
        OSError,
        SCGODatabaseError,
        SCGOFileError,
    ) as e:
        # Consider DB tagging a systemic failure -- surface it after logging
        logger.warning("Failed to tag final minima in DB: %s", e)
        raise


def _deduplicate_candidates(
    all_minima_for_filtering: list[tuple[float, Atoms]],
    prepared: _PreparedRunInputs,
    *,
    fmax_threshold: float,
    search_mobile_count: int | None,
    verbosity: int,
) -> list[tuple[float, Atoms]]:
    """Deduplicate combined raw minima using policy-appropriate tolerances and geometry."""
    policy = prepared.policy
    ads_def = prepared.adsorbate_definition
    normalized_gok = prepared.optimizer_kwargs
    slab_partition = prepared.slab_partition
    dedupe_mic = resolve_structure_mic(policy.system_type, prepared.surface_config)
    uniqueness = uniqueness_settings_from_mapping(normalized_gok)
    raw_algo_fmax = normalized_gok.get("fmax")
    algo_fmax = float(raw_algo_fmax if raw_algo_fmax is not None else fmax_threshold)
    comparator_n_top = normalized_gok.get("comparator_n_top")
    if comparator_n_top is not None:
        if search_mobile_count is not None and int(comparator_n_top) != int(
            search_mobile_count
        ):
            logger.info(
                "comparator_n_top=%d overrides search_mobile_count=%d as the "
                "dedupe n_top window",
                int(comparator_n_top),
                int(search_mobile_count),
            )
        dedupe_n_top = int(comparator_n_top)
    elif search_mobile_count is not None:
        dedupe_n_top = int(search_mobile_count)
    elif slab_partition is not None:
        n_ads_mobile = (
            len(ads_def.adsorbate_symbols)
            if (policy.has_adsorbate and ads_def is not None)
            else len(prepared.composition)
        )
        dedupe_n_top = slab_partition.n_mobile_slab + n_ads_mobile
    else:
        dedupe_n_top = len(prepared.composition)

    freeze_core_dedupe = bool(normalized_gok.get("freeze_core_geometry", False))
    n_mobile_for_etol = max(
        1,
        dedupe_n_top - int(ads_def.n_core)
        if (freeze_core_dedupe and ads_def is not None)
        else dedupe_n_top,
    )
    energy_tol = resolve_energy_tolerance(
        normalized_gok.get("energy_tolerance"),
        fmax=algo_fmax,
        n_mobile=n_mobile_for_etol,
    )

    sample_atoms = all_minima_for_filtering[0][1]
    resolved_geo = resolve_uniqueness_geometry(
        system_type=policy.system_type,
        n_atoms=len(sample_atoms),
        surface_config=prepared.prepared_surface_config,
        adsorbate_definition=ads_def,
        settings=uniqueness,
        symbols=sample_atoms.get_chemical_symbols(),
    )
    comparer = resolved_geo.build_comparator(n_top=dedupe_n_top, mic=dedupe_mic)

    unique_candidates = filter_unique_minima(
        all_minima_for_filtering,
        float(energy_tol),
        n_top=dedupe_n_top,
        mic=dedupe_mic,
        comparer=comparer,
    )
    log_info_v(
        logger,
        "Found %s unique candidates",
        len(unique_candidates),
        verbosity=verbosity,
    )
    return unique_candidates


def _validate_candidates_with_hessian(
    unique_candidates: list[tuple[float, Atoms]],
    *,
    calculator: Calculator,
    output_dir: str,
    fmax_threshold: float,
    check_hessian: bool,
    imag_freq_threshold: float | str,
    validation_n_jobs: int | None,
    verbosity: int,
) -> list[tuple[float, Atoms]]:
    """Validate unique candidates via parallel/sequential force & Hessian checks."""
    logger.info(
        "Validating %s unique candidates to confirm they are true minima...",
        len(unique_candidates),
    )
    val_dir = os.path.join(output_dir, "validation")
    needs_workdir = _calculator_needs_workdir(calculator)

    validated_minima: list[tuple[float, Atoms]] = []
    payloads = [
        (energy, atoms, fmax_threshold, check_hessian, imag_freq_threshold)
        for energy, atoms in unique_candidates
    ]
    n_workers = (
        resolve_n_jobs_for_tasks(
            validation_n_jobs, len(payloads), name="validation_n_jobs"
        )
        if check_hessian
        else 1
    )

    with ExitStack() as stack:
        if needs_workdir:
            os.makedirs(val_dir, exist_ok=True)
            stack.enter_context(_temporary_calculator_directory(calculator, val_dir))
        parallel_ok = False
        parallel_failed_indices: list[int] = []
        if n_workers > 1 and len(payloads) >= _MIN_PARALLEL_VALIDATION_CANDIDATES:
            parallel_ok, validated_minima = _validate_candidates_parallel(
                calculator,
                payloads,
                n_workers,
                failed_indices_out=parallel_failed_indices,
            )

        if not parallel_ok:
            seq_indices = list(range(len(unique_candidates)))
        elif parallel_failed_indices:
            logger.warning(
                "Re-running %d/%d candidates that failed in parallel "
                "validation sequentially...",
                len(parallel_failed_indices),
                len(unique_candidates),
            )
            seq_indices = parallel_failed_indices
        else:
            seq_indices = []

        n_exceptions = 0
        last_exc: Exception | None = None
        for i in seq_indices:
            energy, atoms = unique_candidates[i]
            log_debug_v(
                logger,
                "Validating candidate %s/%s (E=%.4f eV)...",
                i + 1,
                len(unique_candidates),
                energy,
                verbosity=verbosity,
            )
            try:
                if _validate_one_candidate(
                    calculator,
                    atoms,
                    fmax_threshold=fmax_threshold,
                    check_hessian=check_hessian,
                    imag_freq_threshold=imag_freq_threshold,
                    base_workdir=val_dir if needs_workdir else None,
                ):
                    validated_minima.append((energy, atoms))
                else:
                    log_debug_v(
                        logger, "Candidate %s rejected", i + 1, verbosity=verbosity
                    )
            except SCGORuntimeError:
                raise
            except _VALIDATION_CANDIDATE_ERRORS as e:
                if is_cuda_oom_error(e):
                    raise
                n_exceptions += 1
                last_exc = e
                logger.warning(
                    "Validation failed for candidate %s (E=%.4f eV): %s",
                    i + 1,
                    energy,
                    e,
                    exc_info=(verbosity >= 2),
                )
        n_rejected = len(unique_candidates) - len(validated_minima) - n_exceptions
        err_suffix = f", {n_exceptions} errors" if n_exceptions > 0 else ""
        log_info_v(
            logger,
            "Validation rollup: %d confirmed, %d rejected%s of %d candidates",
            len(validated_minima),
            n_rejected,
            err_suffix,
            len(unique_candidates),
            verbosity=verbosity,
        )
        if not validated_minima and n_exceptions > 0 and unique_candidates:
            raise SCGORuntimeError(
                f"Minimum validation produced 0 confirmed minima with "
                f"{n_exceptions}/{len(unique_candidates)} exception(s) "
                f"(last: {last_exc})"
            ) from last_exc

    validated_minima.sort(key=lambda item: item[0])
    return validated_minima


def _export_and_tag_final_minima(
    final_minima: list[tuple[float, Atoms]],
    prepared: _PreparedRunInputs,
    *,
    output_dir: str,
    path_key: str,
    run_id: str,
    metadata_formula: str,
    params: dict[str, Any],
    prev_comp: list[str],
    clean: bool,
    prior_db_paths: list[Path] | None,
    tag_final_minima: bool,
    allow_metadata_mismatch: bool,
    fitness_strategy: Any = "low_energy",
    verbosity: int,
) -> list[tuple[float, Atoms]]:
    """Align, export XYZs, prune stale files, write summary JSON, and tag DBs."""
    final_xyz_dir = os.path.join(output_dir, "final_unique_minima")
    if not final_minima:
        if clean:
            _prune_stale_final_xyz(final_xyz_dir, path_key, keep=set())
        elif has_matching_xyz_files(final_xyz_dir, f"{path_key}_minimum_", "*.xyz"):
            logger.warning(
                "Zero minima found for %s (run_id=%s) with clean=False; "
                "preserving existing campaign exports under %s, results_summary.json, and prior DB tags.",
                path_key,
                run_id,
                final_xyz_dir,
            )
            return []
        _write_results_summary(
            output_dir=output_dir,
            final_minima=[],
            composition_str=metadata_formula,
            run_id=run_id,
            params=params,
        )
        if tag_final_minima:
            _tag_final_minima_in_scoped_dbs(
                [],
                output_dir=output_dir,
                run_id=run_id,
                prev_comp=prev_comp,
                clean=clean,
                prior_db_paths=prior_db_paths,
            )
        return []
    best_energy = final_minima[0][0]
    log_info_v(
        logger,
        "Process complete. Found %s final unique minima",
        len(final_minima),
        verbosity=verbosity,
    )
    fs_label = getattr(fitness_strategy, "value", str(fitness_strategy))
    energy_label = (
        "Best potential energy"
        if fs_label == "low_energy"
        else f"Top-ranked structure potential energy ({fs_label})"
    )
    log_info_v(logger, "%s: %.4f eV", energy_label, best_energy, verbosity=verbosity)
    logger.info(
        'Writing %s final structures to "%s"',
        len(final_minima),
        os.path.basename(final_xyz_dir),
    )

    surface_align_kwargs = _resolve_surface_alignment_kwargs(prepared.policy)
    reference_atoms: Atoms | None = None
    reference_n_slab = 0
    reference_primary_cell_shift: np.ndarray | None = None
    if surface_align_kwargs:
        is_slab_ref, reference_n_slab = _is_slab_surface_minimum(final_minima[0][1])
        if is_slab_ref:
            reference_atoms = final_minima[0][1].copy()
            reference_atoms.calc = None
            reference_primary_cell_shift = adsorbate_primary_cell_shift(
                reference_atoms, n_slab=reference_n_slab
            )

    final_xyz_dir_resolved = Path(final_xyz_dir).resolve()
    final_minima_info: list[dict[str, Any]] = []
    written_xyz: set[Path] = set()
    for i, (_energy, atoms) in enumerate(final_minima):
        if get_tag(atoms, "run_id") is None:
            set_tags(atoms, run_id=run_id)
        final_id = ensure_final_id(atoms, _energy)
        atoms_run_id = _sanitize_atoms_run_id(_provenance_run_id(get_tags(atoms)))
        filename = f"{path_key}_minimum_{i + 1:02d}_{atoms_run_id}.xyz"
        if (
            not (final_xyz_dir_resolved / filename)
            .resolve()
            .is_relative_to(final_xyz_dir_resolved)
        ):
            raise SCGOValidationError(
                f"Refusing to write minimum outside final_unique_minima: {filename!r}"
            )
        filepath = os.path.join(final_xyz_dir, filename)

        atoms_clean = atoms.copy()
        atoms_clean.calc = None
        try:
            validate_stored_slab_adsorbate_metadata(atoms_clean)
            validate_stored_mobile_partition_metadata(atoms_clean)
        except (SCGOValidationError, ValueError) as e:
            if allow_metadata_mismatch:
                logger.warning("Structure metadata check before write: %s", e)
            else:
                raise SCGOValidationError(
                    f"Refusing to write minimum with invalid metadata: {e}"
                ) from e

        is_slab_candidate, n_slab_meta = _is_slab_surface_minimum(atoms_clean)
        if (
            reference_atoms is not None
            and surface_align_kwargs is not None
            and is_slab_candidate
        ):
            if i > 0:
                _align_slab_minimum_to_reference(
                    reference_atoms,
                    atoms_clean,
                    n_slab=reference_n_slab,
                    enable_cell_remap=surface_align_kwargs["enable_cell_remap"],
                    max_lattice_shift=surface_align_kwargs["max_lattice_shift"],
                    n_core_mobile=_resolve_n_core_mobile_for_alignment(
                        atoms_clean, prepared.optimizer_kwargs
                    ),
                )
            if reference_primary_cell_shift is not None and np.any(
                reference_primary_cell_shift != 0
            ):
                apply_primary_cell_shift(
                    atoms_clean, reference_primary_cell_shift, n_slab=reference_n_slab
                )
        elif is_slab_candidate:
            canonicalize_storage_frame(
                atoms_clean, pbc_aware=True, center=False, n_slab=int(n_slab_meta)
            )
        else:
            canonicalize_storage_frame(atoms_clean)

        atomic_write_xyz(
            filepath, prepare_atoms_for_xyz_export(atoms_clean, copy=False)
        )
        written_xyz.add(Path(filepath))
        final_minima_info.append(
            {
                "atoms": atoms,
                "energy": _energy,
                "rank": i + 1,
                "final_written": filepath,
                "final_id": final_id,
            }
        )

    _prune_stale_final_xyz(final_xyz_dir, path_key, keep=written_xyz)
    _write_results_summary(
        output_dir=output_dir,
        final_minima=final_minima,
        composition_str=metadata_formula,
        run_id=run_id,
        params=params,
    )
    if tag_final_minima:
        _tag_final_minima_in_scoped_dbs(
            final_minima_info,
            output_dir=output_dir,
            run_id=run_id,
            prev_comp=prev_comp,
            clean=clean,
            prior_db_paths=prior_db_paths,
        )
    return final_minima


def run_trials(
    composition: list[str],
    global_optimizer: str,
    global_optimizer_kwargs: dict[str, Any],
    output_dir: str,
    rng: np.random.Generator,
    calculator_for_global_optimization: Calculator | None = None,
    validate_with_hessian: bool = False,
    fmax_threshold: float = DEFAULT_FMAX_THRESHOLD,
    check_hessian: bool = True,
    imag_freq_threshold: float | str = "auto",
    validation_n_jobs: int | None = None,
    tag_final_minima: bool = True,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    allow_metadata_mismatch: bool = False,
    search_mobile_count: int | None = None,
) -> list[tuple[float, Atoms]]:
    """Run global optimization once, then deduplicate, validate, and export results."""
    prepared = _prepare_run_inputs(
        composition=composition,
        global_optimizer=global_optimizer,
        global_optimizer_kwargs=global_optimizer_kwargs,
        output_dir=output_dir,
        rng=rng,
        calculator_for_global_optimization=calculator_for_global_optimization,
        verbosity=verbosity,
        run_id=run_id,
        context="run_trials",
    )
    if not isinstance(validate_with_hessian, bool):
        raise SCGOValidationError("validate_with_hessian must be a boolean")

    run_id = validate_safe_path_segment(
        ensure_run_id(run_id, verbosity=verbosity, logger=logger), "run_id"
    )
    base_resolved = Path(output_dir).resolve()
    run_resolved = (base_resolved / run_id).resolve()
    if not run_resolved.is_relative_to(base_resolved) or run_resolved == base_resolved:
        raise SCGOValidationError(
            f"Invalid run_id {run_id!r}: resolved path escapes output_dir."
        )

    normalized_gok = prepared.optimizer_kwargs
    path_key = resolve_run_path_key(
        prepared.composition,
        system_type=prepared.policy.system_type,
        adsorbate_definition=prepared.adsorbate_definition,
        surface_config=prepared.surface_config,
        params=normalized_gok,
    )
    metadata_formula = get_cluster_formula(prepared.composition) or path_key

    run_output_dir = os.path.join(output_dir, run_id)
    os.makedirs(run_output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "final_unique_minima"), exist_ok=True)

    params = {
        "global_optimizer": global_optimizer,
        "global_optimizer_kwargs": _sanitize_global_optimizer_kwargs_for_metadata(
            normalized_gok
        ),
        "validate_with_hessian": validate_with_hessian,
        "verbosity": verbosity,
        "clean": clean,
        "calculator": prepared.calculator.__class__.__name__,
    }
    save_run_dir_record(
        run_output_dir,
        run_id,
        record={
            "path_key": path_key,
            "composition": prepared.composition,
            "formula": metadata_formula,
            "params": params,
        },
    )

    prev_comp = (
        full_adsorbate_slab_composition(prepared.composition, prepared.surface_config)
        if (prepared.policy.uses_surface and prepared.surface_config is not None)
        else prepared.composition
    )
    prior_db_paths: list[Path] | None = None
    previous_minima: list[tuple[float, Atoms]] = []
    if not clean:
        _, prior_db_paths, run_id_by_path = _discover_matching_other_dbs(
            output_dir, run_id=run_id, prev_comp=prev_comp
        )
        if prior_db_paths:
            previous_minima = load_previous_run_results(
                base_output_dir=output_dir,
                composition=prev_comp,
                current_run_id=run_id,
                prefer_final_unique=True,
                discovered_entries=[
                    (str(p), run_id_by_path[p]) for p in prior_db_paths
                ],
            )
            if previous_minima:
                log_info_v(
                    logger,
                    "Loaded %s minima from previous runs (excluding current run %s)",
                    len(previous_minima),
                    run_id,
                    verbosity=verbosity,
                )

    def _export_results(
        minima: list[tuple[float, Atoms]], fitness_strategy: Any = "low_energy"
    ) -> list[tuple[float, Atoms]]:
        return _export_and_tag_final_minima(
            minima,
            prepared,
            output_dir=output_dir,
            path_key=path_key,
            run_id=run_id,
            metadata_formula=metadata_formula,
            params=params,
            prev_comp=prev_comp,
            clean=clean,
            prior_db_paths=prior_db_paths,
            tag_final_minima=tag_final_minima,
            allow_metadata_mismatch=allow_metadata_mismatch,
            fitness_strategy=fitness_strategy,
            verbosity=verbosity,
        )

    log_info_v(
        logger, "Running global optimization for run %s", run_id, verbosity=verbosity
    )
    scgo_kwargs: dict[str, Any] = {
        "composition": prepared.composition,
        "global_optimizer": global_optimizer,
        "global_optimizer_kwargs": normalized_gok,
        "output_dir": run_output_dir,
        "rng": create_child_rng(rng),
        "calculator_for_global_optimization": prepared.calculator,
        "verbosity": verbosity,
        "run_id": run_id,
        "clean": clean,
        "timing_output_dir": (
            run_output_dir if normalized_gok.get("write_timing_json", False) else None
        ),
        "_prepared": prepared,
    }
    all_raw_minima = scgo(**scgo_kwargs)

    all_minima_for_filtering = previous_minima + all_raw_minima
    if previous_minima:
        log_info_v(
            logger,
            "Combined %s previous + %s current minima",
            len(previous_minima),
            len(all_raw_minima),
            verbosity=verbosity,
        )

    if not all_minima_for_filtering:
        log_info_v(logger, "No minima found", verbosity=verbosity, min_verbosity=1)
        return _export_results([])

    log_info_v(
        logger,
        "Run complete. Found %s raw minima from current run",
        len(all_raw_minima),
        verbosity=verbosity,
    )
    raw_ads_cfg = normalized_gok.get("cluster_adsorbate_config")
    prep_surface = prepared.prepared_surface_config
    structurally_valid = _gate_structurally_valid_candidates(
        all_minima_for_filtering,
        prepared.policy.system_type,
        prep_surface,
        len(prep_surface.slab)
        if (prepared.policy.uses_surface and prep_surface is not None)
        else None,
        normalized_gok,
        raw_ads_cfg if isinstance(raw_ads_cfg, ClusterAdsorbateConfig) else None,
        adsorbate_definition=prepared.adsorbate_definition,
        n_slab_deposit=(
            int(prepared.slab_partition.n_fixed)
            if prepared.slab_partition is not None
            else None
        ),
        verbosity=verbosity,
    )
    if not structurally_valid:
        logger.info(
            "All candidates rejected by the final structural gate; "
            "no minima to validate."
        )
        return _export_results([])

    log_info_v(
        logger, "Filtering for unique structures across all runs", verbosity=verbosity
    )
    unique_candidates = _deduplicate_candidates(
        structurally_valid,
        prepared,
        fmax_threshold=fmax_threshold,
        search_mobile_count=search_mobile_count,
        verbosity=verbosity,
    )

    if validate_with_hessian:
        final_minima = _validate_candidates_with_hessian(
            unique_candidates,
            calculator=prepared.calculator,
            output_dir=output_dir,
            fmax_threshold=fmax_threshold,
            check_hessian=check_hessian,
            imag_freq_threshold=imag_freq_threshold,
            validation_n_jobs=validation_n_jobs,
            verbosity=verbosity,
        )
        if not final_minima:
            log_info_v(
                logger,
                "Validation finished. No candidates were confirmed as true minima",
                verbosity=verbosity,
            )
            return _export_results([])
    else:
        final_minima = unique_candidates

    fitness_strategy = normalized_gok.get("fitness_strategy", "low_energy")
    sort_minima_by_fitness(
        all_minima=final_minima,
        fitness_strategy=fitness_strategy,
        logger=logger,
        verbosity=verbosity,
    )
    return _export_results(final_minima, fitness_strategy=fitness_strategy)


def _write_results_summary(
    output_dir: str,
    final_minima: list[tuple[float, Atoms]],
    composition_str: str,
    run_id: str,
    params: dict[str, Any] | None = None,
) -> None:
    """Write ``results_summary.json`` aggregating final minima counts by run."""
    # Count structures by run_id
    run_counts: Counter[str] = Counter()
    for _, atoms in final_minima:
        run_counts[_provenance_run_id(get_tags(atoms))] += 1

    summary = output_json_provenance()
    timing_relpath: str | None = f"{run_id}/timing.json"
    if not os.path.isfile(os.path.join(output_dir, run_id, "timing.json")):
        timing_relpath = None
    summary.update(
        {
            "composition": composition_str,
            "total_unique_minima": len(final_minima),
            "minima_by_run": dict(run_counts),
            "current_run_id": run_id,
            "params": params,
            "run_metadata_relpath": f"{run_id}/metadata.json",
            "run_timing_relpath": timing_relpath,
        }
    )

    summary_file = os.path.join(output_dir, "results_summary.json")
    try:
        atomic_write_json(summary_file, summary, cls=RunDirJSONEncoder)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Wrote results summary to %s", summary_file)
    except (OSError, SCGOFileError, TypeError) as e:
        logger.warning("Failed to write results summary: %s", e)
        raise
