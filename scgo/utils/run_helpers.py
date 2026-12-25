"""Helper functions for running SCGO campaigns.

This module provides utility functions used by the high-level API in
scgo.runner_api
to eliminate code duplication and improve maintainability.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from ase.calculators.emt import EMT
from ase.optimize import BFGS, FIRE, LBFGS

from scgo.calculators.dispersion import drop_mace_dispersion_unless_matpes
from scgo.cluster_adsorbate.config import resolve_cluster_adsorbate_config
from scgo.constants import (
    DEFAULT_DIVERSITY_MAX_REFERENCES,
    DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    DEFAULT_FMAX_THRESHOLD,
    SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
    is_auto_sentinel,
    normalize_calculator_name,
)
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.param_presets import (
    _get_default_params_template,
    default_calculator_kwargs,
    get_default_params,
    get_ts_search_params,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    AdsorbateDefinition,
    SystemType,
    extract_adsorbate_definition_from_params,
    get_system_policy,
    resolve_search_mobile_composition,
    validate_cluster_adsorbate_targeting,
    validate_system_type_settings,
)
from scgo.utils.fitness_strategies import resolve_fitness_strategy
from scgo.utils.helpers import (
    deep_merge_dicts,
    get_cluster_formula,
)
from scgo.utils.logging import get_logger
from scgo.utils.parallel_workers import inherit_n_jobs
from scgo.utils.search_budget import (
    auto_niter_local_relaxation,
    bh_auto_budget,
    ga_auto_budget,
)
from scgo.utils.ts_runner_kwargs import ts_config_log_keys

logger = get_logger(__name__)

OPTIMIZERS: dict[str, type] = {
    "FIRE": FIRE,
    "BFGS": BFGS,
    "LBFGS": LBFGS,
}


def get_optimizer_class(optimizer_name: str) -> type:
    """Convert an ASE optimizer name (``FIRE``/``BFGS``/``LBFGS``) to its class."""
    if optimizer_name is None:
        raise SCGOValidationError("optimizer_name cannot be None")
    if not isinstance(optimizer_name, str):
        raise SCGOValidationError(
            f"optimizer_name must be a string, got {type(optimizer_name).__name__}"
        )
    optimizer_upper = optimizer_name.strip().upper()
    if optimizer_upper not in OPTIMIZERS:
        supported = ", ".join(OPTIMIZERS.keys())
        raise SCGOValidationError(
            f"Unknown optimizer '{optimizer_name}'. Supported optimizers: {supported}",
        )
    return OPTIMIZERS[optimizer_upper]


# Allowed per-algorithm parameter keys for :func:`validate_algorithm_params`.
_VALID_ALGO_PARAMS: dict[str, frozenset[str]] = {
    "simple": frozenset(
        {
            "optimizer",
            "fmax",
            "niter",
            "niter_local_relaxation",
            "energy_tolerance",
            "comparator_tol",
            "comparator_pair_cor_max",
            "comparator_n_top",
        }
    ),
    "bh": frozenset(
        {
            "optimizer",
            "fmax",
            "niter",
            "niter_local_relaxation",
            "temperature",
            "dr",
            "move_fraction",
            "move_strategy",
            "deduplicate",
            "energy_tolerance",
            "comparator_tol",
            "comparator_pair_cor_max",
            "comparator_n_top",
            "comparator_component_weights",
            "comparator_cross_weight",
            "fitness_strategy",
            "diversity_reference_db",
            "diversity_max_references",
            "diversity_update_interval",
            "n_slab",
            "write_timing_json",
            "detailed_timing",
            "enforce_adsorbate_subgraph_integrity",
            "freeze_adsorbate_internal_geometry",
            "freeze_core_geometry",
            "go_target_mode",
        }
    ),
    "ga": frozenset(
        {
            "optimizer",
            "fmax",
            "niter",
            "niter_local_relaxation",
            "population_size",
            "offspring_fraction",
            "n_jobs_population_init",
            "n_jobs_offspring",
            "mutation_probability",
            "max_mutation_probability",
            "vacuum",
            "previous_search_glob",
            "energy_tolerance",
            "comparator_tol",
            "comparator_pair_cor_max",
            "comparator_n_top",
            "comparator_component_weights",
            "comparator_cross_weight",
            "use_adaptive_mutations",
            "stagnation_trigger",
            "stagnation_full_trigger",
            "aggressive_burst_multiplier",
            "early_stopping_niter",
            "batch_size",
            "relaxer",
            "fitness_strategy",
            "diversity_reference_db",
            "diversity_max_references",
            "diversity_update_interval",
            "write_timing_json",
            "detailed_timing",
            "enforce_adsorbate_subgraph_integrity",
            "freeze_adsorbate_internal_geometry",
            "freeze_core_geometry",
            "go_target_mode",
        }
    ),
}


_CALCULATORS: dict[str, Any] | None = None


RUNNER_TS_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "base_dir",
        "seed",
        "verbosity",
        "system_type",
        "cluster_adsorbate_config",
    }
)


def strip_ts_runner_overrides(ts_kwargs: dict) -> tuple[dict, bool]:
    """Drop keys owned by the GO+TS / campaign runner; return write_timing_json."""
    local = dict(ts_kwargs)
    for key in RUNNER_TS_STRIP_KEYS:
        local.pop(key, None)
    write_timing_json = bool(local.pop("write_timing_json", False))
    return local, write_timing_json


def resolve_run_formula(
    composition,
    *,
    surface_config=None,
) -> str:
    """Formula string for logging/paths; surface name when composition is empty."""
    if composition:
        return get_cluster_formula(composition)
    return getattr(surface_config, "name", None) or "surface"


def _get_calculators() -> dict[str, Any]:
    """ASE calculator registry; MLIP entries are None if extras are not installed."""
    global _CALCULATORS
    if _CALCULATORS is None:
        import importlib

        calcs: dict[str, Any] = {"EMT": EMT}
        for name, mod_name in (
            ("MACE", "scgo.calculators.mace_helpers"),
            ("UMA", "scgo.calculators.uma_helpers"),
            ("UPET", "scgo.calculators.upet_helpers"),
        ):
            try:
                calcs[name] = getattr(importlib.import_module(mod_name), name)
            except ImportError:
                calcs[name] = None
        _CALCULATORS = calcs
    return _CALCULATORS


def _normalize_mace_dispersion(
    params_dict: dict[str, Any],
    *,
    user_calculator_kwargs: Any,
) -> None:
    """Drop inherited MatPES dispersion_xc when the final MACE checkpoint is not MatPES."""
    if normalize_calculator_name(str(params_dict.get("calculator", ""))) != "MACE":
        return
    ck = params_dict.get("calculator_kwargs")
    if not isinstance(ck, dict):
        return
    explicit = isinstance(user_calculator_kwargs, Mapping) and (
        "dispersion_xc" in user_calculator_kwargs
    )
    drop_mace_dispersion_unless_matpes(
        ck,
        str(ck.get("model_name", "")),
        explicit=explicit,
    )


def _calculator_kwargs_for_change(
    calculator: str,
    user_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Defaults for ``calculator``, overlaid with explicit user kwargs."""
    merged = default_calculator_kwargs(calculator)
    if user_kwargs:
        merged.update(dict(user_kwargs))
    return merged


def initialize_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Initialize and merge params with defaults.

    When ``calculator`` changes vs defaults, ``calculator_kwargs`` are replaced
    wholesale (new-calculator defaults, then any user kwargs).
    """
    default_params: dict[str, Any] = dict(get_default_params())
    if params is None:
        return default_params

    # copy_base=False mutates default_params; capture calculator first.
    default_calc = normalize_calculator_name(str(default_params["calculator"]))
    merged = deep_merge_dicts(default_params, params, copy_base=False)
    user_ck = params.get("calculator_kwargs")
    if "calculator" in params:
        user_calc = normalize_calculator_name(str(params["calculator"]))
        if user_calc != default_calc:
            merged["calculator_kwargs"] = _calculator_kwargs_for_change(
                str(params["calculator"]),
                user_ck if isinstance(user_ck, Mapping) else None,
            )
    if merged.get("calculator_kwargs") is None:
        merged["calculator_kwargs"] = default_calculator_kwargs(
            str(merged["calculator"])
        )
    _normalize_mace_dispersion(merged, user_calculator_kwargs=user_ck)
    return merged


def initialize_ts_params(
    ts_params: Mapping[str, Any] | None,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    go_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize and merge TS params with :func:`~scgo.get_ts_search_params` defaults.

    When ``go_params`` is provided, calculator settings are aligned with the
    merged GO dict unless overridden in ``ts_params``. Changing ``calculator``
    in ``ts_params`` replaces ``calculator_kwargs`` wholesale (new-calculator
    defaults plus any explicit TS kwargs) so GO backend keys do not leak.
    """
    resolved_surface = surface_config
    if ts_params is not None:
        ts_sc = ts_params.get("surface_config")
        if ts_sc is not None:
            resolved_surface = resolved_surface or ts_sc
    if go_params is not None and resolved_surface is None:
        go_sc = go_params.get("surface_config")
        if go_sc is not None:
            resolved_surface = go_sc

    inherited_calc = "MACE"
    inherited_kwargs: dict[str, Any] | None = None
    if go_params is not None:
        inherited_calc = str(go_params.get("calculator", "MACE"))
        ck = go_params.get("calculator_kwargs")
        if ck:
            inherited_kwargs = dict(ck)
    elif ts_params is not None:
        if "calculator" in ts_params:
            inherited_calc = str(ts_params["calculator"])
        ck = ts_params.get("calculator_kwargs")
        if ck:
            inherited_kwargs = {
                **default_calculator_kwargs(inherited_calc),
                **dict(ck),
            }

    if ts_params is not None and "calculator" in ts_params:
        final_calc = str(ts_params["calculator"])
    else:
        final_calc = inherited_calc

    calc_changed = (
        go_params is not None
        and ts_params is not None
        and "calculator" in ts_params
        and normalize_calculator_name(final_calc)
        != normalize_calculator_name(inherited_calc)
    )

    if calc_changed and ts_params is not None:
        calc_kwargs: dict[str, Any] | None = _calculator_kwargs_for_change(
            final_calc,
            ts_params.get("calculator_kwargs"),
        )
    else:
        calc_kwargs = inherited_kwargs

    base = get_ts_search_params(
        calculator=final_calc,
        calculator_kwargs=calc_kwargs,
        system_type=system_type,
        surface_config=resolved_surface,
    )
    if ts_params is None:
        _normalize_mace_dispersion(
            base,
            user_calculator_kwargs=(
                go_params.get("calculator_kwargs") if go_params is not None else None
            ),
        )
        return base

    user_ck = ts_params.get("calculator_kwargs")
    if calc_changed:
        # Keep kwargs atomic: base already has defaults + explicit TS overlay.
        override = {k: v for k, v in ts_params.items() if k != "calculator_kwargs"}
        merged = deep_merge_dicts(base, override, copy_base=False)
        merged["calculator_kwargs"] = dict(base["calculator_kwargs"])
    else:
        merged = deep_merge_dicts(base, ts_params, copy_base=False)
    if merged.get("calculator_kwargs") is None:
        merged["calculator_kwargs"] = default_calculator_kwargs(
            str(merged["calculator"])
        )
    disp_ck = (
        go_params.get("calculator_kwargs")
        if (not calc_changed and user_ck is None and go_params is not None)
        else user_ck
    )
    _normalize_mace_dispersion(merged, user_calculator_kwargs=disp_ck)
    return merged


def _values_equal(left: Any, right: Any) -> bool:
    """Compare parameter values safely, including NumPy arrays."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(left, right))
        except (TypeError, ValueError):
            return False
    return bool(left == right)


def diff_param_overrides(
    base: Mapping[str, Any],
    merged: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, Any]:
    """Return flat ``path -> value`` entries where ``merged`` differs from ``base``."""
    overrides: dict[str, Any] = {}
    for key in set(base) | set(merged):
        path = key if not prefix else f"{prefix}.{key}"
        base_val = base.get(key)
        merged_val = merged.get(key)
        if isinstance(base_val, Mapping) and isinstance(merged_val, Mapping):
            overrides.update(diff_param_overrides(base_val, merged_val, prefix=path))
        elif not _values_equal(base_val, merged_val):
            overrides[path] = merged_val
    return overrides


def log_params_resolution(
    context: str,
    *,
    source_label: str,
    user_params: Mapping[str, Any] | None,
    merged: Mapping[str, Any],
    base: Mapping[str, Any],
    verbosity: int,
) -> None:
    """Log how user params were merged onto preset defaults."""
    if verbosity < 1:
        return
    if user_params is None:
        logger.info("%s params: using %s (no user overrides)", context, source_label)
        return
    overrides = diff_param_overrides(base, merged)
    if overrides:
        logger.info(
            "%s params: merged user overrides on top of %s: %s",
            context,
            source_label,
            overrides,
        )
    else:
        logger.info(
            "%s params: using %s (user dict matched defaults)",
            context,
            source_label,
        )


def get_calculator_class(calculator_name: str) -> type:
    """Get calculator class by name.

    Args:
        calculator_name: Name of the calculator (e.g., "MACE", "EMT").
            Case and surrounding whitespace are normalized.

    Returns:
        Calculator class.

    Raises:
        SCGOValidationError: If calculator name is unknown or not available.
    """
    calculators = _get_calculators()
    normalized = normalize_calculator_name(calculator_name)
    if normalized not in calculators:
        raise SCGOValidationError(
            f"Unknown calculator: {calculator_name}. "
            f"Available calculators: {list(calculators.keys())}",
        )

    calculator_class = calculators[normalized]
    if calculator_class is None:
        raise SCGOValidationError(
            f"Calculator {calculator_name} is not available. "
            "Install the matching optional dependencies."
        )
    return calculator_class


def validate_algorithm_params(
    algo_params: dict[str, Any],
    chosen_go: str,
) -> None:
    """Validate algorithm-specific parameters.

    Args:
        algo_params: Dictionary of algorithm-specific parameters.
        chosen_go: Name of chosen algorithm ('simple', 'bh', or 'ga').

    Raises:
        SCGOValidationError: If ``chosen_go`` is unknown or ``algo_params``
            contains keys that are not allowed for ``chosen_go``.
    """
    valid_algo_params = _VALID_ALGO_PARAMS

    if chosen_go not in valid_algo_params:
        raise SCGOValidationError(
            f"Unknown algorithm: {chosen_go!r}. "
            f"Allowed algorithms: {sorted(valid_algo_params)}"
        )

    unexpected_algo_keys = set(algo_params.keys()) - valid_algo_params[chosen_go]
    if unexpected_algo_keys:
        raise SCGOValidationError(
            f"Unexpected {chosen_go.upper()} algorithm parameters: "
            f"{sorted(unexpected_algo_keys)}. "
            f"Allowed keys: {sorted(valid_algo_params[chosen_go])}"
        )


def resolve_auto_params(
    algo_params: dict[str, Any],
    composition: list[str],
    chosen_go: str,
    *,
    system_type: SystemType = "gas_cluster",
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> dict[str, Any]:
    """Resolve 'auto' parameter values.

    Genetic algorithm and basin hopping automatic budgets come from
    :mod:`scgo.utils.search_budget`. Local-relaxation iteration counts follow
    how many atoms move and ``fmax``.

    Args:
        algo_params: Dictionary of algorithm-specific parameters.
        composition: List of atomic symbols.
        chosen_go: Name of chosen algorithm.
        system_type: Resolved system type. Defaults to a vacuum cluster.
        surface_config: Slab settings, required for slab-as-target searches.
        adsorbate_definition: Core versus adsorbate partition, when present.

    Returns:
        Dictionary with resolved values to merge into global_optimizer_kwargs.
    """
    niter_val = algo_params.get("niter")
    niter_local_val = algo_params.get("niter_local_relaxation")

    def _mobile_composition() -> list[str]:
        return resolve_search_mobile_composition(
            system_type=system_type,
            composition=composition,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
        )

    if chosen_go == "ga":
        pop_size_val = algo_params.get("population_size")
        auto_pop: int | None = None
        auto_gen: int | None = None
        if is_auto_sentinel(niter_val, include_none=True) or is_auto_sentinel(
            pop_size_val, include_none=True
        ):
            auto_pop, auto_gen = ga_auto_budget(
                composition,
                system_type=system_type,
                surface_config=surface_config,
                adsorbate_definition=adsorbate_definition,
            )
        resolved: dict[str, Any] = {
            "niter": auto_gen
            if is_auto_sentinel(niter_val, include_none=True)
            else niter_val
        }
        if is_auto_sentinel(pop_size_val, include_none=True):
            resolved["population_size"] = auto_pop
        else:
            resolved["population_size"] = pop_size_val
    elif chosen_go == "bh":
        resolved = {
            "niter": (
                bh_auto_budget(
                    composition,
                    system_type=system_type,
                    surface_config=surface_config,
                    adsorbate_definition=adsorbate_definition,
                )
                if is_auto_sentinel(niter_val, include_none=True)
                else niter_val
            )
        }
    else:
        resolved = {}

    # Resolve niter_local_relaxation for all algorithms using mobile DOFs and fmax.
    raw_fmax = algo_params.get("fmax")
    fmax_val = DEFAULT_FMAX_THRESHOLD if raw_fmax is None else float(raw_fmax)
    resolved["niter_local_relaxation"] = (
        auto_niter_local_relaxation(
            _mobile_composition(),
            system_type=system_type,
            fmax=fmax_val,
            adsorbate_definition=adsorbate_definition,
        )
        if is_auto_sentinel(niter_local_val, include_none=True)
        else niter_local_val
    )
    return resolved


def _normalize_optimizer_class(optimizer: str | type) -> type:
    """Normalize optimizer parameter to class.

    Converts optimizer string name to class if needed, otherwise returns as-is.

    Args:
        optimizer: Optimizer name (string) or class.

    Returns:
        Optimizer class.
    """
    if isinstance(optimizer, str):
        return get_optimizer_class(optimizer)
    return optimizer


def _resolve_fitness_strategy(
    algo_params: dict[str, Any], params: dict[str, Any]
) -> str:
    """Resolve fitness strategy with validation.

    Algorithm-specific fitness_strategy overrides top-level default.
    Both are validated.

    Args:
        algo_params: Algorithm-specific parameter dictionary.
        params: Top-level parameter dictionary.

    Returns:
        Resolved fitness strategy string.

    Raises:
        SCGOValidationError: If fitness strategy is invalid.
    """
    top_level_fitness_strategy = params.get("fitness_strategy", "low_energy")
    return resolve_fitness_strategy(
        algo_params.get("fitness_strategy"),
        inherit_from=top_level_fitness_strategy,
    )


def resolve_diversity_params(
    algo_params: dict[str, Any],
    params: dict[str, Any],
    chosen_go: str,
) -> dict[str, Any]:
    """Resolve diversity parameters for fitness strategy.

    Extracts diversity parameters from algorithm-specific params or top-level params,
    with algorithm-specific taking precedence. Raises SCGOValidationError if required
    diversity_reference_db is missing.

    Args:
        algo_params: Algorithm-specific parameter dictionary.
        params: Top-level parameter dictionary.
        chosen_go: Name of chosen algorithm (for error messages).

    Returns:
        Dictionary with resolved diversity parameters:
        - diversity_reference_db (required)
        - diversity_max_references (default: 100)
        - diversity_update_interval (default: 5)

    Raises:
        SCGOValidationError: If diversity_reference_db is not provided.
    """
    diversity_params = {}

    # Resolve reference_db (algorithm-specific overrides top-level)
    algo_reference_db = algo_params.get("diversity_reference_db")
    if algo_reference_db is None:
        algo_reference_db = params.get("diversity_reference_db")

    if algo_reference_db is None:
        raise SCGOValidationError(
            f"diversity_reference_db is required for fitness_strategy='diversity'. "
            f"Set params['diversity_reference_db'] or "
            f"params['optimizer_params']['{chosen_go}']['diversity_reference_db']"
        )

    diversity_params["diversity_reference_db"] = algo_reference_db
    max_refs = algo_params.get("diversity_max_references")
    diversity_params["diversity_max_references"] = (
        max_refs
        if max_refs is not None
        else params.get("diversity_max_references", DEFAULT_DIVERSITY_MAX_REFERENCES)
    )
    update_interval = algo_params.get("diversity_update_interval")
    diversity_params["diversity_update_interval"] = (
        update_interval
        if update_interval is not None
        else params.get("diversity_update_interval", DEFAULT_DIVERSITY_UPDATE_INTERVAL)
    )

    return diversity_params


def prepare_algorithm_kwargs(
    algo_params: dict[str, Any],
    params: dict[str, Any],
    composition: list[str],
    chosen_go: str,
    *,
    system_type: SystemType,
) -> dict[str, Any]:
    """Unified parameter preparation for algorithm execution.

    Resolves "auto" parameter values, converts optimizer string names to
    classes, resolves fitness strategy, and replaces the raw ``niter`` /
    ``population_size`` entries with their resolved values. For the GA it also
    applies the CPU parallelism cascade, so ``n_jobs_population_init`` /
    ``n_jobs_offspring`` inherit the top-level ``params["n_jobs"]`` when they are
    not set explicitly (see :mod:`scgo.utils.parallel_workers`).

    Args:
        algo_params: Dictionary of algorithm-specific parameters from optimizer_params.
        params: Full top-level parameter dictionary (for fitness strategy and diversity resolution).
        composition: List of atomic symbols.
        chosen_go: Name of chosen algorithm ('simple', 'bh', or 'ga').
        system_type: Resolved system type; validated against ``surface_config``
            and used to add system-specific keys.

    Returns:
        Dictionary ready for direct algorithm execution.
    """
    surface_config = params.get("surface_config")
    policy = get_system_policy(system_type)
    validate_system_type_settings(
        system_type=system_type,
        surface_config=surface_config,
    )
    if chosen_go == "simple" and (policy.uses_surface or policy.has_adsorbate):
        raise SCGOValidationError(
            f"simple optimizer only supports system_type='gas_cluster', got {system_type!r}."
        )

    slab_config = (
        surface_config if isinstance(surface_config, SurfaceSystemConfig) else None
    )
    resolved = resolve_auto_params(
        algo_params,
        composition,
        chosen_go,
        system_type=system_type,
        surface_config=slab_config,
        adsorbate_definition=extract_adsorbate_definition_from_params(params),
    )

    base_kwargs = {k: v for k, v in algo_params.items() if k not in resolved}
    base_kwargs.update(resolved)
    base_kwargs["system_type"] = system_type
    if surface_config is not None:
        base_kwargs["surface_config"] = surface_config
    if chosen_go == "ga":
        # CPU parallelism cascade: the per-stage keys inherit the single
        # top-level ``n_jobs`` unless they are set explicitly. Only the GA takes
        # these kwargs; ``simple`` / ``bh`` signatures reject them.
        top_n_jobs = params.get("n_jobs")
        base_kwargs["n_jobs_population_init"] = inherit_n_jobs(
            algo_params.get("n_jobs_population_init"), top_n_jobs
        )
        base_kwargs["n_jobs_offspring"] = inherit_n_jobs(
            algo_params.get("n_jobs_offspring"), top_n_jobs
        )
    if chosen_go == "ga" and policy.uses_surface:
        nlr = int(base_kwargs["niter_local_relaxation"])
        base_kwargs["niter_local_relaxation"] = max(
            SURFACE_GA_MIN_LOCAL_RELAX_STEPS, nlr
        )

    if "optimizer" in base_kwargs:
        base_kwargs["optimizer"] = _normalize_optimizer_class(base_kwargs["optimizer"])

    base_kwargs["fitness_strategy"] = _resolve_fitness_strategy(algo_params, params)

    if base_kwargs["fitness_strategy"] == "diversity":
        diversity_params = resolve_diversity_params(algo_params, params, chosen_go)
        base_kwargs.update(diversity_params)

    _per_algo_override_keys = frozenset(
        {
            "enforce_adsorbate_subgraph_integrity",
            "freeze_adsorbate_internal_geometry",
            "freeze_core_geometry",
            "go_target_mode",
        }
    )
    for key in (
        "adsorbate_definition",
        "adsorbate_fragment_template",
        "cluster_adsorbate_config",
        "connectivity_factor",
        "allow_cluster_fragmentation",
        "allow_adsorbate_surface_detachment",
        "enforce_adsorbate_subgraph_integrity",
        "freeze_adsorbate_internal_geometry",
        "freeze_core_geometry",
        "go_target_mode",
        "reference_core",
        "target_point_group",
        "symmetry_tol",
        "symmetry_rmsd_max",
    ):
        if key in _per_algo_override_keys and algo_params.get(key) is not None:
            continue
        v = params.get(key)
        if v is not None:
            base_kwargs[key] = v

    resolved_go_target = validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=base_kwargs.get("go_target_mode"),
        freeze_core_geometry=base_kwargs.get("freeze_core_geometry", False),
        reference_core=base_kwargs.get("reference_core"),
        param_prefix="go",
    )
    base_kwargs["go_target_mode"] = resolved_go_target
    base_kwargs["freeze_core_geometry"] = bool(
        base_kwargs.get("freeze_core_geometry", False)
    )

    if policy.has_adsorbate:
        base_kwargs["cluster_adsorbate_config"] = resolve_cluster_adsorbate_config(
            base_kwargs.get("cluster_adsorbate_config")
        )

    if chosen_go == "simple":
        # simple_go only runs for gas_cluster. Keep its declared params plus the
        # deduplication tolerances consumed by run_trials() (stripped before
        # invoking simple_go() in scgo()).
        _simple_keys = {
            "fmax",
            "niter",
            "niter_local_relaxation",
            "optimizer",
            "energy_tolerance",
            "comparator_tol",
            "comparator_pair_cor_max",
            "comparator_n_top",
            "system_type",
            "connectivity_factor",
            "allow_cluster_fragmentation",
            "target_point_group",
            "symmetry_tol",
            "symmetry_rmsd_max",
        }
        base_kwargs = {k: v for k, v in base_kwargs.items() if k in _simple_keys}

    return base_kwargs


def log_ts_configuration(
    ts_params: Mapping[str, Any],
    coerced_kwargs: Mapping[str, Any],
    *,
    verbosity: int,
    user_params: Mapping[str, Any] | None = None,
    base: Mapping[str, Any] | None = None,
) -> None:
    """Log resolved transition-state search configuration."""
    if verbosity < 1:
        return

    if base is not None:
        log_params_resolution(
            "TS",
            source_label="get_ts_search_params()",
            user_params=user_params,
            merged=ts_params,
            base=base,
            verbosity=verbosity,
        )

    calc_params = coerced_kwargs.get("params") or {}
    logger.info(
        "TS config: calculator=%s calculator_kwargs=%s",
        calc_params.get("calculator"),
        calc_params.get("calculator_kwargs", {}),
    )
    for key in ts_config_log_keys():
        if key in coerced_kwargs and coerced_kwargs[key] is not None:
            logger.info("TS config: %s=%s", key, coerced_kwargs[key])


def log_configuration(
    params: dict[str, Any],
    chosen_go: str,
    cluster_formula: str,
    n_atoms: int,
    global_optimizer_kwargs: dict[str, Any],
    verbosity: int,
    *,
    user_params: dict[str, Any] | None = None,
    params_base: dict[str, Any] | None = None,
) -> None:
    """Log final configuration.

    Args:
        params: Full parameter dictionary.
        chosen_go: Name of chosen algorithm.
        cluster_formula: Chemical formula string.
        n_atoms: Number of atoms.
        global_optimizer_kwargs: Resolved algorithm parameters.
        verbosity: Logging verbosity level.
        user_params: Original user dict before merge (for provenance logging).
        params_base: Base defaults used for merge (defaults to ``get_default_params()``).
    """
    if verbosity < 1:
        return

    log_params_resolution(
        "SCGO",
        source_label="get_default_params()",
        user_params=user_params,
        merged=params,
        base=(
            params_base if params_base is not None else _get_default_params_template()
        ),
        verbosity=verbosity,
    )

    logger.info(
        "SCGO config: composition=%s atoms=%d algorithm=%s calculator=%s",
        cluster_formula,
        n_atoms,
        chosen_go.upper(),
        params["calculator"],
    )

    calculator_kwargs = params.get("calculator_kwargs", {})
    if calculator_kwargs:
        logger.info("SCGO config: calculator_kwargs=%s", calculator_kwargs)

    logger.info(
        "SCGO config: validate_with_hessian=%s check_hessian=%s fmax_threshold=%s imag_freq_threshold=%s",
        params["validate_with_hessian"],
        params["check_hessian"],
        params["fmax_threshold"],
        params["imag_freq_threshold"],
    )

    def _format_optimizer_log_value(key: str, value: Any) -> Any:
        """Format optimizer values to avoid overly verbose object dumps."""
        if key == "relaxer" and value is not None:
            return f"<{value.__class__.__name__}>"
        return value

    for key, value in sorted(global_optimizer_kwargs.items()):
        # Convert numpy types to native Python types for cleaner output
        if isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)

        value = _format_optimizer_log_value(key, value)

        if key == "temperature" and isinstance(value, float):
            # BH Metropolis energy scale (eV), not a physical temperature.
            logger.info("SCGO optimizer: %s=%0.6f eV", key, value)
        elif isinstance(value, float) and abs(value) < 0.001:
            logger.info("SCGO optimizer: %s=%0.6f", key, value)
        else:
            logger.info("SCGO optimizer: %s=%s", key, value)
