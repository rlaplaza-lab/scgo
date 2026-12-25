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
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.data import atomic_numbers

from scgo.algorithms import bh_go, ga_go, simple_go
from scgo.algorithms.search_context import sort_minima_by_fitness
from scgo.algorithms.start_generators import rattle_mobile_slab_positions
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.hierarchical import (
    build_hierarchical_core_fragment_cluster,
)
from scgo.constants import (
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
    DEFAULT_SLAB_ADSORBATE_RATTLE_STRENGTH_A,
    DEFAULT_SLAB_RATTLE_STRENGTH_A,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.database import SCGODatabaseManager
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.database.discovery import discover_db_files
from scgo.exceptions import (
    SCGOConfigurationError,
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
    StructureValidationPolicy,
    SystemType,
    as_adsorbate_definition,
    get_system_policy,
    resolve_mobile_composition,
    resolve_search_mobile_composition,
    resolve_structure_mic,
    validate_adsorbate_definition,
    validate_minimum_structure,
    validate_system_type_settings,
)
from scgo.system_types.dedup_geometry import resolve_uniqueness_geometry
from scgo.ts_search.transition_state import align_product_for_neb
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.comparators import ComparatorBlocks, uniqueness_settings_from_mapping
from scgo.utils.cuda import is_cuda_oom_error
from scgo.utils.fitness_strategies import resolve_fitness_strategy
from scgo.utils.helpers import (
    adsorbate_primary_cell_shift,
    apply_primary_cell_shift,
    canonicalize_storage_frame,
    ensure_directory_exists,
    filter_unique_minima,
    get_cluster_formula,
    is_true_minimum,
    prepare_atoms_for_xyz_export,
    resolve_energy_tolerance,
)
from scgo.utils.logging import get_logger, log_debug_v, log_info_v, validate_verbosity
from scgo.utils.output_paths import resolve_run_path_key
from scgo.utils.parallel_workers import resolve_n_jobs_for_tasks
from scgo.utils.phase_logging import (
    format_count_of,
    format_count_summary,
    format_counted,
    with_detail,
)
from scgo.utils.rng_helpers import create_child_rng
from scgo.utils.validation import validate_composition, validate_safe_path_segment

logger = get_logger(__name__)

_VALIDATION_CALCULATOR: Calculator | None = None
_MIN_PARALLEL_VALIDATION_CANDIDATES = 4
_VALIDATION_CANDIDATE_ERRORS = (
    ValueError,
    RuntimeError,
    OSError,
    FloatingPointError,
    np.linalg.LinAlgError,
)
_SYSTEM_TYPE_REQUIRED_MSG = (
    "system_type must be set in global_optimizer_kwargs "
    "(e.g. 'gas_cluster', 'surface_cluster')."
)


def _require_system_type(system_type: object) -> SystemType:
    if not isinstance(system_type, str):
        raise SCGOValidationError(_SYSTEM_TYPE_REQUIRED_MSG)
    return get_system_policy(cast(SystemType, system_type)).system_type


def _validate_run_id(run_id: str) -> str:
    """Reject ``run_id`` values that could escape ``output_dir``."""
    validated = validate_safe_path_segment(run_id, "run_id")
    if Path(validated).name != validated:
        raise SCGOValidationError(
            f"Invalid run_id {run_id!r}: must be a single safe path segment."
        )
    return validated


def _sanitize_atoms_run_id(raw: object) -> str:
    """Sanitize a DB-sourced ``atoms_run_id`` into a single safe filename segment."""
    if isinstance(raw, str):
        try:
            return _validate_run_id(raw)
        except SCGOValidationError:
            pass
    text = str(raw or "")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    if not cleaned:
        return "unknown"
    try:
        return _validate_run_id(cleaned)
    except SCGOValidationError:
        return "unknown"


def _prune_stale_final_xyz(
    final_xyz_dir: str | Path,
    path_key: str,
    *,
    keep: set[Path] | None = None,
) -> None:
    """Remove superseded ``{path_key}_minimum_*.xyz`` files not in ``keep``."""
    keep_paths = keep or set()
    for stale in Path(final_xyz_dir).glob(f"{path_key}_minimum_*.xyz"):
        if stale not in keep_paths:
            stale.unlink(missing_ok=True)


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


def _validate_minimum_worker(
    payload: tuple[float, Atoms, float, bool, float | str],
) -> tuple[float, Atoms] | None:
    energy, atoms, fmax_threshold, check_hessian, imag_freq_threshold = payload
    if _VALIDATION_CALCULATOR is None:
        raise SCGORuntimeError("Validation worker calculator not initialized")
    with ExitStack() as stack:
        if hasattr(_VALIDATION_CALCULATOR, "directory"):
            base_dir = str(_VALIDATION_CALCULATOR.directory or ".")
            ensure_directory_exists(base_dir)
            work_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="cand_", dir=base_dir)
            )
            stack.enter_context(
                _temporary_calculator_directory(_VALIDATION_CALCULATOR, work_dir)
            )
        if is_true_minimum(
            atoms=atoms,
            calculator=_VALIDATION_CALCULATOR,
            fmax_threshold=fmax_threshold,
            check_hessian=check_hessian,
            imag_freq_threshold=imag_freq_threshold,
        ):
            return (energy, atoms)
    return None


_TORCH_OR_MLIP_MODULE_PREFIXES: tuple[str, ...] = (
    "torch",
    "torch_sim",
    "mace",
    "fairchem",
    "metatomic",
    "upet",
    "sevenn",
    "chgnet",
    "orb_models",
    "mattersim",
    "nequip",
    "allegro",
    "scgo.calculators.mace_helpers",
    "scgo.calculators.uma_helpers",
    "scgo.calculators.upet_helpers",
    "scgo.calculators.torchsim_helpers",
    "scgo.calculators.dispersion",
)


def _is_gpu_or_torch_calculator(calculator: Calculator) -> bool:
    """Return True when ``calculator`` is GPU- or PyTorch/MLIP-backed."""
    torch_mod = sys.modules.get("torch")
    nn_module = (
        getattr(getattr(torch_mod, "nn", None), "Module", None)
        if torch_mod is not None
        else None
    )
    seen: set[int] = set()
    cur: Any = calculator
    while cur is not None and id(cur) not in seen and len(seen) < 8:
        seen.add(id(cur))
        mod = getattr(type(cur), "__module__", "") or ""
        if any(
            mod == prefix or mod.startswith(f"{prefix}.")
            for prefix in _TORCH_OR_MLIP_MODULE_PREFIXES
        ):
            return True
        for attr in ("device", "_device"):
            dev = getattr(cur, attr, None)
            if dev is not None:
                dev_s = str(dev).strip().lower()
                if any(tok in dev_s for tok in ("cuda", "mps", "gpu", "xpu")):
                    return True
        if nn_module is not None:
            for attr in ("model", "predictor"):
                if isinstance(getattr(cur, attr, None), nn_module):
                    return True
            models = getattr(cur, "models", None)
            if isinstance(models, (list, tuple)) and any(
                isinstance(m, nn_module) for m in models
            ):
                return True
        cur = getattr(cur, "_inner", None)
    return False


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
                except (
                    KeyboardInterrupt,
                    SystemExit,
                    SCGOConfigurationError,
                ):
                    raise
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
    adsorbate_definition: Any = None,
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
        ads_def = as_adsorbate_definition(adsorbate_definition)
        deposit_composition = (
            list(ads_def.adsorbate_symbols) if ads_def is not None else []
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
    raw_system_type = get_tag(atoms, "system_type")
    n_slab = int(get_tag(atoms, "n_slab_atoms", 0) or 0)
    if isinstance(raw_system_type, str) and n_slab > 0:
        try:
            uses_surf = get_system_policy(
                cast(SystemType, raw_system_type)
            ).uses_surface
        except SCGOValidationError:
            uses_surf = False
        if uses_surf:
            return True, n_slab
    return False, n_slab


def _resolve_surface_alignment_kwargs(
    global_optimizer_kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve slab final-write alignment knobs from GO kwargs and system policy."""
    system_type = _require_system_type(global_optimizer_kwargs.get("system_type"))
    policy = get_system_policy(system_type)
    if not policy.uses_surface:
        return None

    cell_remap = bool(
        global_optimizer_kwargs.get(
            "neb_surface_cell_remap", policy.neb_surface_cell_remap
        )
    )
    max_shift = int(global_optimizer_kwargs.get("neb_surface_max_lattice_shift", 1))
    cell_remap = policy.neb_surface_cell_remap and cell_remap
    return {
        "enable_cell_remap": cell_remap,
        "max_lattice_shift": max_shift,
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

    ads_def = as_adsorbate_definition(
        global_optimizer_kwargs.get("adsorbate_definition")
    )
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


def _write_timing_json_enabled(global_optimizer_kwargs: dict[str, Any]) -> bool:
    return bool(global_optimizer_kwargs.get("write_timing_json", False))


# Consumed by ``run_trials`` / BH only, not accepted by ``simple_go``.
_SIMPLE_ONLY_STRIPPED_KWARGS = frozenset(
    {
        "adsorbate_fragment_template",
        "niter",
        "energy_tolerance",
        "comparator_tol",
        "comparator_pair_cor_max",
        "comparator_n_top",
        "write_timing_json",
        "detailed_timing",
    }
)


def _optimizer_kwargs_for_algorithm_call(
    optimizer_kwargs: dict[str, Any],
    *,
    global_optimizer: str,
) -> dict[str, Any]:
    """Return kwargs safe to pass to simple/BH after initial structure construction."""
    if global_optimizer == "ga":
        return optimizer_kwargs
    stripped = _INIT_ONLY_OPTIMIZER_KWARGS
    if global_optimizer == "simple":
        stripped = stripped | _SIMPLE_ONLY_STRIPPED_KWARGS
    return {
        key: value for key, value in optimizer_kwargs.items() if key not in stripped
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
    ref_core = gok.pop("reference_core", None)
    if isinstance(ref_core, Atoms):
        gok["reference_core"] = {
            "present": True,
            "n_atoms": len(ref_core),
            "symbols": ref_core.get_chemical_symbols(),
        }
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
    require_system_type: bool = False,
) -> None:
    """Validate arguments shared by :func:`scgo` and :func:`run_trials`."""
    raw_system_type = global_optimizer_kwargs.get("system_type")
    allow_empty = False
    if isinstance(raw_system_type, str):
        try:
            policy = get_system_policy(cast(SystemType, raw_system_type))
        except SCGOValidationError:
            pass
        else:
            allow_empty = policy.slab_is_search_target and not policy.has_adsorbate
    validate_composition(composition, allow_empty=allow_empty, allow_tuple=False)

    if require_system_type:
        _require_system_type(raw_system_type)

    if not isinstance(output_dir, str) or not output_dir:
        raise SCGOValidationError("output_dir must be a non-empty string")

    if not isinstance(rng, np.random.Generator):
        raise SCGOValidationError("rng must be a numpy.random.Generator")

    validate_verbosity(verbosity)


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
    n_slab_deposit: int | None = None,
    verbosity: int = 1,
) -> list[tuple[float, Atoms]]:
    """Run the final structural gate over dedup'd candidates.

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
    coerced_ads_def = as_adsorbate_definition(
        global_optimizer_kwargs.get("adsorbate_definition")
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
                "Dropping dedup'd candidate (E=%.4f eV) failing final structural gate: %s",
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
) -> list[tuple[float, Atoms]]:
    """Run global optimization for a fixed composition into one run directory.

    Args:
        composition: List of atomic symbols.
        global_optimizer: Optimizer name ("simple", "bh", or "ga").
        global_optimizer_kwargs: Optimizer parameters.
        output_dir: Run output directory (typically ``run_*/``).
        rng: Random number generator.
        calculator_for_global_optimization: ASE calculator.
        verbosity: Verbosity level (0=quiet, 1=normal, 2=debug, 3=trace).
        run_id: Optional run ID.
        clean: Start fresh if True.

    Returns:
        List of (energy, Atoms) for minima.

    Raises:
        SCGOValidationError: For invalid parameters (unknown ``global_optimizer``,
            missing ``system_type``, missing calculator, or unusable
            ``surface_config`` / ``adsorbate_definition``).
    """
    _validate_common_run_inputs(
        composition=composition,
        global_optimizer_kwargs=global_optimizer_kwargs,
        output_dir=output_dir,
        rng=rng,
        verbosity=verbosity,
    )

    calculator_for_global_optimization = _require_calculator(
        calculator_for_global_optimization
    )

    # Filter keys handled at scgo/run_trials level so **optimizer_kwargs cannot
    # override explicit run_id/clean.
    optimizer_name_lower = global_optimizer.lower()
    if optimizer_name_lower not in _ALGORITHM_REGISTRY:
        raise SCGOValidationError(
            f"Unknown global_optimizer: {global_optimizer}. "
            f"Must be one of {list(_ALGORITHM_REGISTRY.keys())}"
        )
    optimizer_kwargs = {
        k: v
        for k, v in global_optimizer_kwargs.items()
        if k not in {"run_id", "clean", "timing_output_dir", "timing_collector"}
    }
    timing_kwargs: dict[str, Any] = {}
    if timing_output_dir is not None:
        timing_kwargs["timing_output_dir"] = timing_output_dir
    if timing_collector is not None:
        timing_kwargs["timing_collector"] = timing_collector

    with _temporary_calculator_directory(
        calculator_for_global_optimization, output_dir
    ):
        return _run_scgo_body(
            composition=composition,
            optimizer_name_lower=optimizer_name_lower,
            optimizer_kwargs=optimizer_kwargs,
            timing_kwargs=timing_kwargs,
            output_dir=output_dir,
            rng=rng,
            calculator_for_global_optimization=calculator_for_global_optimization,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
        )


def _run_scgo_body(
    *,
    composition: list[str],
    optimizer_name_lower: str,
    optimizer_kwargs: dict[str, Any],
    timing_kwargs: dict[str, Any],
    output_dir: str,
    rng: np.random.Generator,
    calculator_for_global_optimization: Calculator,
    verbosity: int,
    run_id: str | None,
    clean: bool,
) -> list[tuple[float, Atoms]]:
    if "fitness_strategy" in optimizer_kwargs:
        optimizer_kwargs["fitness_strategy"] = resolve_fitness_strategy(
            optimizer_kwargs["fitness_strategy"], allow_none=False
        )
    if run_id is not None:
        _validate_run_id(run_id)
    system_type = _require_system_type(optimizer_kwargs.get("system_type"))
    policy = get_system_policy(system_type)
    surface_cfg = optimizer_kwargs.get("surface_config")
    if surface_cfg is not None and not isinstance(surface_cfg, SurfaceSystemConfig):
        raise SCGOValidationError(
            "surface_config must be a SurfaceSystemConfig instance or None, "
            f"got {type(surface_cfg).__name__}."
        )
    validate_system_type_settings(
        system_type=system_type,
        surface_config=surface_cfg,
    )
    ads_def = as_adsorbate_definition(optimizer_kwargs.get("adsorbate_definition"))
    if ads_def is not None:
        optimizer_kwargs["adsorbate_definition"] = ads_def
    if ads_def is not None and policy.has_adsorbate:
        composition, ads_def = resolve_mobile_composition(
            composition, ads_def, context="scgo"
        )
        optimizer_kwargs["adsorbate_definition"] = ads_def
    validate_adsorbate_definition(
        system_type=system_type,
        composition=composition,
        adsorbate_definition=ads_def,
        context="scgo",
    )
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

    ensure_directory_exists(output_dir)

    algo_function = _ALGORITHM_REGISTRY[optimizer_name_lower]

    if optimizer_name_lower == "ga":
        all_minima = ga_go(
            composition=composition,
            output_dir=output_dir,
            calculator=calculator_for_global_optimization,
            rng=rng,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
            **{**optimizer_kwargs, **timing_kwargs},
        )
    else:
        # Non-GA algorithms need explicit starting atoms.
        freeze_core_init = bool(optimizer_kwargs.get("freeze_core_geometry", False))
        ref_core_raw = optimizer_kwargs.get("reference_core")
        resolved_ref_core: Atoms | None = None
        if freeze_core_init and ref_core_raw is not None:
            ads_def_ref = as_adsorbate_definition(
                optimizer_kwargs.get("adsorbate_definition")
            )
            if ads_def_ref is not None and ads_def_ref.core_symbols:
                from scgo.cluster_adsorbate.constraints import (
                    resolve_reference_core_atoms,
                )

                surf_cfg_ref = optimizer_kwargs.get("surface_config")
                resolved_ref_core = resolve_reference_core_atoms(
                    ref_core_raw,
                    core_symbols=ads_def_ref.core_symbols,
                    slab_ref=(
                        surf_cfg_ref.slab
                        if (
                            policy.uses_surface
                            and isinstance(surf_cfg_ref, SurfaceSystemConfig)
                        )
                        else None
                    ),
                )
        if policy.uses_surface:
            surface_config = optimizer_kwargs.get("surface_config")
            if not isinstance(surface_config, SurfaceSystemConfig):
                raise SCGOValidationError(
                    f"system_type={system_type!r} requires surface_config for "
                    f"{optimizer_name_lower.upper()} initialization."
                )
            prepared_partition: SlabSearchPartition | None = None
            if policy.slab_is_search_target:
                prepared, prepared_partition = prepare_slab_search_surface_config(
                    surface_config
                )
                surface_config = prepared
                optimizer_kwargs["surface_config"] = prepared
                optimizer_kwargs.setdefault("n_slab", len(prepared.slab))
            else:
                optimizer_kwargs.setdefault("n_slab", len(surface_config.slab))
            atoms = _create_surface_initialized_atoms(
                composition=composition,
                surface_config=surface_config,
                rng=rng,
                adsorbate_definition=optimizer_kwargs.get("adsorbate_definition"),
                adsorbate_fragment_template=optimizer_kwargs.get(
                    "adsorbate_fragment_template"
                ),
                cluster_adsorbate_config=optimizer_kwargs.get(
                    "cluster_adsorbate_config"
                ),
                system_type=system_type,
                target_point_group=optimizer_kwargs.get("target_point_group"),
                symmetry_tol=float(
                    optimizer_kwargs.get("symmetry_tol", DEFAULT_SYMMETRY_TOL)
                ),
                symmetry_rmsd_max=float(
                    optimizer_kwargs.get("symmetry_rmsd_max", DEFAULT_SYMMETRY_RMSD_MAX)
                ),
                fixed_deposited_core=resolved_ref_core,
                prepared_partition=prepared_partition,
            )
        elif policy.has_adsorbate:
            ads_def = as_adsorbate_definition(
                optimizer_kwargs.get("adsorbate_definition")
            )
            if ads_def is None:
                raise SCGOValidationError(
                    f"system_type={system_type!r} requires adsorbate_definition in "
                    f"global_optimizer_kwargs for {optimizer_name_lower.upper()}."
                )
            optimizer_kwargs["adsorbate_definition"] = ads_def
            if optimizer_kwargs.get("adsorbate_fragment_template") is None:
                raise SCGOValidationError(
                    f"system_type={system_type!r} requires adsorbate_fragment_template "
                    "for hierarchical adsorbate initialization."
                )
            vac = float(optimizer_kwargs.get("vacuum", VACUUM_DEFAULT))
            mode = str(optimizer_kwargs.get("init_mode", "smart"))
            max_h = int(
                optimizer_kwargs.get(
                    "max_hierarchical_attempts", DEFAULT_MAX_HIERARCHICAL_ATTEMPTS
                )
            )
            glb = str(optimizer_kwargs.get("previous_search_glob", DEFAULT_DB_GLOB))
            atoms = _create_gas_cluster_adsorbate_initial_atoms(
                rng=rng,
                adsorbate_definition=ads_def,
                adsorbate_fragment_template=optimizer_kwargs.get(
                    "adsorbate_fragment_template"
                ),
                cluster_adsorbate_config=optimizer_kwargs.get(
                    "cluster_adsorbate_config"
                ),
                vacuum=vac,
                init_mode=mode,
                max_hierarchical_attempts=max_h,
                previous_search_glob=glb,
                verbosity=verbosity,
                target_point_group=optimizer_kwargs.get("target_point_group"),
                symmetry_tol=float(
                    optimizer_kwargs.get("symmetry_tol", DEFAULT_SYMMETRY_TOL)
                ),
                symmetry_rmsd_max=float(
                    optimizer_kwargs.get("symmetry_rmsd_max", DEFAULT_SYMMETRY_RMSD_MAX)
                ),
                fixed_core=resolved_ref_core,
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
                target_point_group=optimizer_kwargs.get("target_point_group"),
                symmetry_tol=float(
                    optimizer_kwargs.get("symmetry_tol", DEFAULT_SYMMETRY_TOL)
                ),
                symmetry_rmsd_max=float(
                    optimizer_kwargs.get("symmetry_rmsd_max", DEFAULT_SYMMETRY_RMSD_MAX)
                ),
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


def _collect_scoped_db_paths(
    output_dir: str | Path,
    *,
    run_id: str,
    prev_comp: list[str],
    clean: bool,
) -> list[Path]:
    """Collect DB files scoped to this run (plus matching prior runs if not clean)."""
    paths: dict[str, Path] = {}
    for db_path in discover_db_files(
        output_dir,
        run_id=run_id,
        merge_registry=True,
        require_scgo=True,
        nested_under_run=True,
    ):
        paths[str(db_path.resolve())] = db_path
    if not clean:
        for db_path in discover_db_files(
            output_dir,
            composition=prev_comp,
            merge_registry=True,
            require_scgo=True,
            nested_under_run=True,
        ):
            paths.setdefault(str(db_path.resolve()), db_path)
    return list(paths.values())


def _tag_final_minima_in_scoped_dbs(
    final_minima_info: list[dict[str, Any]],
    *,
    output_dir: str,
    run_id: str,
    prev_comp: list[str],
    clean: bool,
) -> None:
    """Tag final minima and clear superseded ``final_unique_minimum`` flags."""
    scoped_db_paths = _collect_scoped_db_paths(
        output_dir,
        run_id=run_id,
        prev_comp=prev_comp,
        clean=clean,
    )
    try:
        tag_summary = mark_final_minima_in_db(
            final_minima_info,
            base_dir=output_dir,
            db_paths=scoped_db_paths or None,
            clear_db_paths=scoped_db_paths,
        )
        rows_updated = int(tag_summary.get("rows_updated", 0))
        rows_cleared = int(tag_summary.get("rows_cleared", 0))
        n_final = len(final_minima_info)
        log_fn = logger.warning if rows_updated == 0 and n_final > 0 else logger.info
        n_db = int(tag_summary.get("dbs_touched", 0))
        if n_final > 0 or n_db > 0:
            cleared_suffix = (
                f", cleared {rows_cleared} stale" if rows_cleared > 0 else ""
            )
            log_fn(
                "Tagged %s in DB under %s (%s touched%s)",
                format_count_of(rows_updated, n_final, after="final minima"),
                output_dir,
                format_counted(n_db, "database"),
                cleared_suffix,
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
    """Run global optimization once, filter and validate results across runs.

    Args:
        composition: List of atomic symbols.
        global_optimizer: Optimizer name (e.g., "bh", "ga").
        global_optimizer_kwargs: Optimizer parameters.
        output_dir: Searches directory (parent of ``run_*/`` dirs).
        rng: Random number generator.
        calculator_for_global_optimization: ASE calculator.
        validate_with_hessian: Whether to validate with Hessian.
        check_hessian: Whether to compute the Hessian during validation.
        imag_freq_threshold: Imaginary-frequency cutoff for validation (cm^-1).
        validation_n_jobs: Parallel workers for Hessian/force validation; ``None``
            inherits the top-level ``params["n_jobs"]`` (and defaults to
            ``DEFAULT_N_JOBS`` when that is also unset).
        verbosity: Verbosity level.
        run_id: Optional run ID.
        clean: Start fresh if True.
        search_mobile_count: Optional trailing-mobile atom count used as
            ``n_top`` for uniqueness filtering. When omitted, defaults to
            ``len(composition)``. Slab-target runs pass the true mobile count
            here so dedupe does not collapse distinct top-layer geometries.

    Returns:
        List of (energy, Atoms) for unique minima.
    """
    _validate_common_run_inputs(
        composition=composition,
        global_optimizer_kwargs=global_optimizer_kwargs,
        output_dir=output_dir,
        rng=rng,
        verbosity=verbosity,
        require_system_type=True,
    )

    if not isinstance(validate_with_hessian, bool):
        raise SCGOValidationError("validate_with_hessian must be a boolean")

    if not isinstance(global_optimizer, str) or (
        global_optimizer.lower() not in _ALGORITHM_REGISTRY
    ):
        raise SCGOValidationError(
            f"Unknown global_optimizer: {global_optimizer}. "
            f"Must be one of {list(_ALGORITHM_REGISTRY.keys())}"
        )

    calculator_for_global_optimization = _require_calculator(
        calculator_for_global_optimization
    )

    # Generate and validate run_id before creating any directories.
    run_id = _validate_run_id(ensure_run_id(run_id, verbosity=verbosity, logger=logger))
    base_resolved = Path(output_dir).resolve()
    run_resolved = (base_resolved / run_id).resolve()
    if not run_resolved.is_relative_to(base_resolved) or run_resolved == base_resolved:
        raise SCGOValidationError(
            f"Invalid run_id {run_id!r}: resolved path escapes output_dir."
        )

    # Validate system_type and metadata payload before creating directories.
    composition_str = get_cluster_formula(composition)
    system_type = _require_system_type(global_optimizer_kwargs.get("system_type"))
    gok_for_metadata = _sanitize_global_optimizer_kwargs_for_metadata(
        global_optimizer_kwargs
    )
    path_key = resolve_run_path_key(
        composition,
        system_type=system_type,
        params=global_optimizer_kwargs,
    )
    # Slab-target runs have an empty composition (and thus empty chemical
    # formula); fall back to the directory identity so ``formula`` is never empty.
    metadata_formula = composition_str or path_key

    # Create run-specific output directory
    run_output_dir = os.path.join(output_dir, run_id)
    ensure_directory_exists(run_output_dir)

    # Ensure final unique minima directory exists even if no minima are found
    final_xyz_dir = os.path.join(output_dir, "final_unique_minima")
    ensure_directory_exists(final_xyz_dir)

    # Save run metadata (include formula and run parameters for traceability)
    params = {
        "global_optimizer": global_optimizer,
        "global_optimizer_kwargs": gok_for_metadata,
        "validate_with_hessian": validate_with_hessian,
        "verbosity": verbosity,
        "clean": clean,
        "calculator": calculator_for_global_optimization.__class__.__name__,
    }
    save_run_dir_record(
        run_output_dir,
        run_id,
        record={
            "path_key": path_key,
            "composition": composition,
            "formula": metadata_formula,
            "params": params,
        },
    )

    surface_cfg = global_optimizer_kwargs.get("surface_config")
    prev_comp = (
        full_adsorbate_slab_composition(composition, surface_cfg)
        if (
            get_system_policy(system_type).uses_surface
            and isinstance(surface_cfg, SurfaceSystemConfig)
        )
        else composition
    )

    def _finalize_empty_outcome(
        resolved_run_id: str = run_id,
    ) -> list[tuple[float, Atoms]]:
        _prune_stale_final_xyz(final_xyz_dir, path_key)
        if tag_final_minima:
            _tag_final_minima_in_scoped_dbs(
                [],
                output_dir=output_dir,
                run_id=resolved_run_id,
                prev_comp=prev_comp,
                clean=clean,
            )
        _write_results_summary(
            output_dir=output_dir,
            final_minima=[],
            composition_str=metadata_formula,
            run_id=resolved_run_id,
            params=params,
        )
        return []

    # Load previous run results BEFORE running trials (better UX)
    previous_minima = []
    if not clean:
        # Single-use DB manager: disable throwaway caching to avoid extra
        # fingerprinting and deep-copying every loaded Atoms.
        with SCGODatabaseManager(
            base_dir=output_dir, enable_caching=False
        ) as db_manager:
            previous_minima = db_manager.load_previous_results(
                composition=prev_comp,
                current_run_id=run_id,
                prefer_final_unique=True,
            )
            if previous_minima:
                log_info_v(
                    logger,
                    "Loaded %s minima from previous runs (excluding current run %s)",
                    len(previous_minima),
                    run_id,
                    verbosity=verbosity,
                )

    write_timing = _write_timing_json_enabled(global_optimizer_kwargs)

    run_rng = create_child_rng(rng)
    log_info_v(
        logger,
        "Running global optimization for run %s",
        run_id,
        verbosity=verbosity,
    )

    all_raw_minima = scgo(
        composition=composition,
        global_optimizer=global_optimizer,
        global_optimizer_kwargs=global_optimizer_kwargs,
        output_dir=run_output_dir,
        rng=run_rng,
        calculator_for_global_optimization=calculator_for_global_optimization,
        verbosity=verbosity,
        run_id=run_id,
        clean=clean,
        timing_output_dir=run_output_dir if write_timing else None,
    )

    # Combine all results (previous + current) before deduplication
    if previous_minima:
        all_minima_for_filtering = previous_minima + all_raw_minima
        log_info_v(
            logger,
            "Combined %s previous + %s current minima",
            len(previous_minima),
            len(all_raw_minima),
            verbosity=verbosity,
        )
    else:
        all_minima_for_filtering = all_raw_minima

    if not all_minima_for_filtering:
        log_info_v(
            logger,
            "No minima found",
            verbosity=verbosity,
            min_verbosity=1,
        )
        return _finalize_empty_outcome()

    log_info_v(
        logger,
        "Run complete. Found %s raw minima from current run",
        len(all_raw_minima),
        verbosity=verbosity,
    )
    log_info_v(
        logger,
        "Filtering for unique structures across all runs",
        verbosity=verbosity,
    )
    dedupe_mic = resolve_structure_mic(system_type, surface_cfg)
    uniqueness = uniqueness_settings_from_mapping(global_optimizer_kwargs)
    raw_energy_tol = global_optimizer_kwargs.get("energy_tolerance")
    algo_fmax = float(global_optimizer_kwargs.get("fmax") or fmax_threshold)
    ads_def_for_dedupe = as_adsorbate_definition(
        global_optimizer_kwargs.get("adsorbate_definition")
    )
    comparator_n_top = global_optimizer_kwargs.get("comparator_n_top")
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
    elif get_system_policy(system_type).slab_is_search_target and isinstance(
        surface_cfg, SurfaceSystemConfig
    ):
        dedupe_n_top = len(
            resolve_search_mobile_composition(
                system_type=system_type,
                composition=list(composition),
                surface_config=surface_cfg,
                adsorbate_definition=ads_def_for_dedupe,
            )
        )
    else:
        dedupe_n_top = len(composition)
    freeze_core_dedupe = bool(
        global_optimizer_kwargs.get("freeze_core_geometry", False)
    )
    n_mobile_for_etol = (
        max(1, dedupe_n_top - int(ads_def_for_dedupe.n_core))
        if (freeze_core_dedupe and ads_def_for_dedupe is not None)
        else max(1, dedupe_n_top)
    )
    energy_tol = resolve_energy_tolerance(
        raw_energy_tol,
        fmax=algo_fmax,
        n_mobile=n_mobile_for_etol,
    )

    # Block-aware geometry mirrors the GA/BH in-search comparators; an explicit
    # comparator_n_top forces the legacy trailing-window comparison instead.
    # Adsorbate types without any split info stay on the legacy rule too.
    dedupe_blocks: ComparatorBlocks | None = None
    dedupe_weights: dict[str, float] | None = None
    dedupe_cross_weight = DEFAULT_CROSS_WEIGHT
    dedupe_settings = uniqueness
    ads_info_available = (
        not get_system_policy(system_type).has_adsorbate
        or ads_def_for_dedupe is not None
    )
    if comparator_n_top is None and ads_info_available:
        sample_min_atoms = all_minima_for_filtering[0][1]
        resolved_geo = resolve_uniqueness_geometry(
            system_type=system_type,
            n_atoms=len(sample_min_atoms),
            surface_config=surface_cfg,
            adsorbate_definition=ads_def_for_dedupe,
            settings=uniqueness,
            symbols=sample_min_atoms.get_chemical_symbols(),
        )
        dedupe_blocks = resolved_geo.blocks
        dedupe_settings = resolved_geo.settings
        if dedupe_blocks is not None:
            dedupe_weights = resolved_geo.component_weights
            dedupe_cross_weight = resolved_geo.cross_weight

    unique_candidates = filter_unique_minima(
        all_minima_for_filtering,
        float(energy_tol),
        n_top=dedupe_n_top,
        mic=dedupe_mic,
        comparator_tol=dedupe_settings.comparator_tol,
        comparator_pair_cor_max=dedupe_settings.comparator_pair_cor_max,
        supported_deposit=(
            dedupe_blocks is not None
            and system_type in {"surface_cluster", "surface_cluster_adsorbate"}
        ),
        blocks=dedupe_blocks,
        component_weights=dedupe_weights,
        cross_weight=dedupe_cross_weight,
    )
    log_info_v(
        logger,
        "Found %s unique candidates",
        len(unique_candidates),
        verbosity=verbosity,
    )

    # Final structural gate on the dedup'd candidates so *every* final minimum
    # passes connectivity / connected-components checks regardless of which
    # algorithm produced it (simple/BH/GA already gate internally; this is a
    # defense-in-depth backstop before the physical hessian/vibration gate).
    gate_system_type: SystemType = system_type
    gate_policy = get_system_policy(gate_system_type)
    gate_surface_config_raw = global_optimizer_kwargs.get("surface_config")
    gate_cluster_adsorbate_config_raw = global_optimizer_kwargs.get(
        "cluster_adsorbate_config"
    )
    gate_cluster_adsorbate_config = (
        gate_cluster_adsorbate_config_raw
        if isinstance(gate_cluster_adsorbate_config_raw, ClusterAdsorbateConfig)
        else None
    )
    if gate_policy.uses_surface:
        sc = gate_surface_config_raw
        if sc is None:
            raise SCGOValidationError(
                f"Surface system {gate_system_type!r} missing surface_config "
                "at final structural gate."
            )
        gate_n_slab_deposit: int | None = None
        if gate_policy.slab_is_search_target:
            prepared_sc, gate_part = prepare_slab_search_surface_config(sc)
            gate_surface_config = prepared_sc
            # Match GA storage: the frozen bottom prefix defines the deposit
            # boundary so mobile top layers count as search core.
            gate_n_slab_deposit = int(gate_part.n_fixed)
        else:
            gate_surface_config = sc
        gate_n_slab = len(gate_surface_config.slab)
        structurally_valid = _gate_structurally_valid_candidates(
            unique_candidates,
            gate_system_type,
            gate_surface_config,
            gate_n_slab,
            global_optimizer_kwargs,
            gate_cluster_adsorbate_config,
            n_slab_deposit=gate_n_slab_deposit,
            verbosity=verbosity,
        )
    else:
        structurally_valid = _gate_structurally_valid_candidates(
            unique_candidates,
            gate_system_type,
            gate_surface_config_raw,
            None,
            global_optimizer_kwargs,
            gate_cluster_adsorbate_config,
            verbosity=verbosity,
        )
    unique_candidates = structurally_valid
    if not unique_candidates:
        logger.info(
            "All dedup'd candidates rejected by the final structural gate; "
            "no minima to validate."
        )
        return _finalize_empty_outcome()

    if validate_with_hessian:
        logger.info(
            "Validating %s unique candidates to confirm they are true minima...",
            len(unique_candidates),
        )

        # Ensure validation runs in a separate directory without permanently
        # mutating the caller's calculator.directory attribute.
        val_dir = os.path.join(output_dir, "validation")
        if hasattr(calculator_for_global_optimization, "directory"):
            ensure_directory_exists(val_dir)

        validated_minima: list[tuple[float, Atoms]] = []
        payloads = [
            (energy, atoms, fmax_threshold, check_hessian, imag_freq_threshold)
            for energy, atoms in unique_candidates
        ]
        n_validate_workers = (
            resolve_n_jobs_for_tasks(validation_n_jobs, len(payloads))
            if check_hessian
            else 1
        )

        with _temporary_calculator_directory(
            calculator_for_global_optimization, val_dir
        ):
            parallel_ok = False
            parallel_failed_indices: list[int] = []
            if (
                n_validate_workers > 1
                and len(payloads) >= _MIN_PARALLEL_VALIDATION_CANDIDATES
            ):
                parallel_ok, validated_minima = _validate_candidates_parallel(
                    calculator_for_global_optimization,
                    payloads,
                    n_validate_workers,
                    failed_indices_out=parallel_failed_indices,
                )

            seq_indices: list[int] = []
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

            if seq_indices:
                n_rejected = 0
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
                        is_valid = is_true_minimum(
                            atoms=atoms,
                            calculator=calculator_for_global_optimization,
                            fmax_threshold=fmax_threshold,
                            check_hessian=check_hessian,
                            imag_freq_threshold=imag_freq_threshold,
                        )
                        if is_valid:
                            validated_minima.append((energy, atoms))
                        else:
                            n_rejected += 1
                            log_debug_v(
                                logger,
                                "Candidate %s rejected",
                                i + 1,
                                verbosity=verbosity,
                            )
                    except (
                        KeyboardInterrupt,
                        SystemExit,
                        SCGOConfigurationError,
                        SCGORuntimeError,
                    ):
                        raise
                    except _VALIDATION_CANDIDATE_ERRORS as e:
                        if is_cuda_oom_error(e):
                            raise
                        n_rejected += 1
                        n_exceptions += 1
                        last_exc = e
                        logger.warning(
                            "Validation failed for candidate %s (E=%.4f eV): %s",
                            i + 1,
                            energy,
                            e,
                            exc_info=(verbosity >= 2),
                        )
                if parallel_ok:
                    validated_minima.sort(key=lambda item: item[0])
                else:
                    log_info_v(
                        logger,
                        "Validation rollup: %d confirmed, %d rejected of %d candidates",
                        len(validated_minima),
                        n_rejected,
                        len(unique_candidates),
                        verbosity=verbosity,
                    )
                    if (
                        n_exceptions == len(unique_candidates)
                        and len(unique_candidates) > 0
                    ):
                        raise SCGORuntimeError(
                            f"All {n_exceptions} minimum-validation attempts raised "
                            f"exceptions (last: {last_exc})"
                        ) from last_exc

        if not validated_minima:
            log_info_v(
                logger,
                "Validation finished. No candidates were confirmed as true minima",
                verbosity=verbosity,
            )
            return _finalize_empty_outcome()

        final_minima = validated_minima
    else:
        final_minima = unique_candidates

    # Preserve strategy ordering (highest fitness first for high_energy / diversity)
    # after deduplication and parallel validation, which sort by ascending energy.
    sort_minima_by_fitness(
        all_minima=final_minima,
        fitness_strategy=global_optimizer_kwargs.get("fitness_strategy", "low_energy"),
        logger=logger,
        verbosity=verbosity,
    )

    best_energy, _ = final_minima[0]
    log_info_v(
        logger,
        "Process complete. Found %s final unique minima",
        len(final_minima),
        verbosity=verbosity,
    )
    log_info_v(
        logger,
        "Best potential energy: %.4f eV",
        best_energy,
        verbosity=verbosity,
    )

    logger.info(
        'Writing %s final structures to "%s"',
        len(final_minima),
        os.path.basename(final_xyz_dir),
    )

    align_kwargs_source = dict(global_optimizer_kwargs)
    surface_align_kwargs = _resolve_surface_alignment_kwargs(align_kwargs_source)
    reference_atoms: Atoms | None = None
    reference_n_slab = 0
    reference_primary_cell_shift: np.ndarray | None = None
    if surface_align_kwargs and final_minima:
        _best_energy, best_atoms = final_minima[0]
        is_slab_ref, reference_n_slab = _is_slab_surface_minimum(best_atoms)
        if is_slab_ref:
            reference_atoms = best_atoms.copy()
            reference_atoms.calc = None
            reference_primary_cell_shift = adsorbate_primary_cell_shift(
                reference_atoms, n_slab=reference_n_slab
            )

    final_xyz_dir_resolved = Path(final_xyz_dir).resolve()
    final_minima_info: list[dict] = []
    written_xyz: set[Path] = set()
    for i, (_energy, atoms) in enumerate(final_minima):
        provenance = get_tags(atoms)
        atoms_run_id = _sanitize_atoms_run_id(_provenance_run_id(provenance))

        filename = f"{path_key}_minimum_{i + 1:02d}_{atoms_run_id}.xyz"
        filepath_resolved = (final_xyz_dir_resolved / filename).resolve()
        if not filepath_resolved.is_relative_to(final_xyz_dir_resolved):
            raise SCGOValidationError(
                f"Refusing to write minimum outside final_unique_minima: {filename!r}"
            )
        filepath = os.path.join(final_xyz_dir, filename)

        # Match DB rows by pre-alignment geometry (same frame as relaxed candidates).
        if get_tag(atoms, "run_id") is None:
            set_tags(atoms, run_id=run_id)
        final_id = ensure_final_id(atoms, _energy)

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
        aligned_to_surface_reference = False
        if (
            reference_atoms is not None
            and surface_align_kwargs is not None
            and is_slab_candidate
        ):
            if i > 0:
                n_core_mobile = _resolve_n_core_mobile_for_alignment(
                    atoms_clean, align_kwargs_source
                )
                _align_slab_minimum_to_reference(
                    reference_atoms,
                    atoms_clean,
                    n_slab=reference_n_slab,
                    enable_cell_remap=surface_align_kwargs["enable_cell_remap"],
                    max_lattice_shift=surface_align_kwargs["max_lattice_shift"],
                    n_core_mobile=n_core_mobile,
                )
            aligned_to_surface_reference = True
            if reference_primary_cell_shift is not None and np.any(
                reference_primary_cell_shift != 0
            ):
                apply_primary_cell_shift(
                    atoms_clean,
                    reference_primary_cell_shift,
                    n_slab=reference_n_slab,
                )
        if not aligned_to_surface_reference:
            if is_slab_candidate:
                canonicalize_storage_frame(
                    atoms_clean,
                    pbc_aware=True,
                    center=False,
                    n_slab=int(n_slab_meta),
                )
            else:
                canonicalize_storage_frame(atoms_clean)

        atomic_write_xyz(filepath, prepare_atoms_for_xyz_export(atoms_clean))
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

    # Drop superseded XYZ files so the folder mirrors the deduplicated final set.
    _prune_stale_final_xyz(final_xyz_dir, path_key, keep=written_xyz)

    # Write results summary file after XYZ validation and export succeed.
    _write_results_summary(
        output_dir=output_dir,
        final_minima=final_minima,
        composition_str=metadata_formula,
        run_id=run_id,
        params=params,
    )

    # Mark final minima in DB (if enabled) to avoid re-scanning later
    if tag_final_minima:
        _tag_final_minima_in_scoped_dbs(
            final_minima_info,
            output_dir=output_dir,
            run_id=run_id,
            prev_comp=prev_comp,
            clean=clean,
        )

    return final_minima


def _write_results_summary(
    output_dir: str,
    final_minima: list[tuple[float, Atoms]],
    composition_str: str,
    run_id: str,
    params: dict[str, Any] | None = None,
) -> None:
    """Write a summary file of results by run.

    Args:
        output_dir: Base output directory.
        final_minima: List of final unique minima.
        composition_str: Chemical formula string.
        run_id: Current run ID.
        params: Same snapshot as ``run_*/metadata.json`` (optimizer, trials, etc.).
    """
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
