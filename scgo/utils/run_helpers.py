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

from scgo.cluster_adsorbate.config import resolve_cluster_adsorbate_config
from scgo.constants import (
    DEFAULT_DIVERSITY_MAX_REFERENCES,
    DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    DEFAULT_FMAX_THRESHOLD,
    SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
    is_auto_sentinel,
    normalize_calculator_name,
)
from scgo.exceptions import SCGOValidationError
from scgo.param_presets import (
    _get_default_params_template,
    default_calculator_kwargs,
    get_default_params,
    get_ts_search_params,
    normalize_mace_dispersion_kwargs,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    AdsorbateDefinition,
    SystemType,
    extract_adsorbate_definition_from_params,
    get_system_policy,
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
    bh_auto_budget,
    ga_auto_budget,
)
from scgo.utils.ts_runner_kwargs import ts_config_log_keys
from scgo.utils.validation import validate_int_bounds, validate_positive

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
_SIMPLE_DEDUPE_KEYS: frozenset[str] = frozenset(
    {
        "energy_tolerance",
        "comparator_tol",
        "comparator_pair_cor_max",
        "comparator_n_top",
    }
)
_COMMON_ALGO_KEYS: frozenset[str] = (
    frozenset(
        {
            "optimizer",
            "fmax",
            "niter",
            "niter_local_relaxation",
        }
    )
    | _SIMPLE_DEDUPE_KEYS
)
SIMPLE_GO_ACCEPTED_KWARGS: frozenset[str] = (
    _COMMON_ALGO_KEYS - _SIMPLE_DEDUPE_KEYS - {"niter"}
) | frozenset(
    {
        "system_type",
        "connectivity_factor",
        "allow_cluster_fragmentation",
        "target_point_group",
        "symmetry_tol",
        "symmetry_rmsd_max",
    }
)
SIMPLE_GO_RUNNER_KWARGS: frozenset[str] = (
    SIMPLE_GO_ACCEPTED_KWARGS | _SIMPLE_DEDUPE_KEYS
)
_SEARCH_ALGO_SHARED_KEYS: frozenset[str] = frozenset(
    {
        "comparator_component_weights",
        "comparator_cross_weight",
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
)
_VALID_ALGO_PARAMS: dict[str, frozenset[str]] = {
    "simple": _COMMON_ALGO_KEYS,
    "bh": _COMMON_ALGO_KEYS
    | _SEARCH_ALGO_SHARED_KEYS
    | frozenset(
        {
            "temperature",
            "dr",
            "move_fraction",
            "move_strategy",
            "deduplicate",
            "n_slab",
        }
    ),
    "ga": _COMMON_ALGO_KEYS
    | _SEARCH_ALGO_SHARED_KEYS
    | frozenset(
        {
            "population_size",
            "offspring_fraction",
            "n_jobs_population_init",
            "n_jobs_offspring",
            "mutation_probability",
            "max_mutation_probability",
            "vacuum",
            "previous_search_glob",
            "use_adaptive_mutations",
            "stagnation_trigger",
            "stagnation_full_trigger",
            "aggressive_burst_multiplier",
            "early_stopping_niter",
            "ga_adaptive_retry_enabled",
            "ga_retry_floor_multiplier",
            "ga_retry_ceiling_multiplier",
            "batch_size",
            "relaxer",
            "torchsim_params",
        }
    ),
}


_CALCULATORS: dict[str, Any] | None = None


RUNNER_TS_STRIP_KEYS: frozenset[str] = frozenset(
    {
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
    """ASE calculator registry."""
    global _CALCULATORS
    if _CALCULATORS is None:
        import importlib

        calcs: dict[str, Any] = {"EMT": EMT}
        for name, mod_name in (
            ("MACE", "scgo.calculators.mace_helpers"),
            ("UMA", "scgo.calculators.uma_helpers"),
            ("UPET", "scgo.calculators.upet_helpers"),
        ):
            calcs[name] = getattr(importlib.import_module(mod_name), name)
        _CALCULATORS = calcs
    return _CALCULATORS


def _validate_calculator_kwargs_mapping(
    value: Any, *, label: str = "calculator_kwargs"
) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise SCGOValidationError(
            f"{label} must be a mapping or None, got {type(value).__name__}."
        )
    return value


def _normalize_mace_dispersion(
    params_dict: dict[str, Any],
    *,
    user_calculator_kwargs: Any,
) -> None:
    ck = params_dict.get("calculator_kwargs")
    if isinstance(ck, dict):
        normalize_mace_dispersion_kwargs(
            ck,
            calculator=str(params_dict.get("calculator", "")),
            user_calculator_kwargs=user_calculator_kwargs,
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


def any_go_freeze_core(go_params: Mapping[str, Any] | None) -> bool:
    """Return True when ``freeze_core_geometry`` is enabled top-level or in any GA/BH slot."""
    if not isinstance(go_params, Mapping):
        return False
    if bool(go_params.get("freeze_core_geometry")):
        return True
    opt_params = go_params.get("optimizer_params")
    if isinstance(opt_params, Mapping):
        for slot_name in ("bh", "ga"):
            slot_cfg = opt_params.get(slot_name)
            if isinstance(slot_cfg, Mapping) and bool(
                slot_cfg.get("freeze_core_geometry")
            ):
                return True
    return False


def _validate_attached_ga_relaxer(merged: Mapping[str, Any]) -> None:
    """Reject a pre-attached ``TorchSimBatchRelaxer`` that disagrees with ``calculator``."""
    opt_params = merged.get("optimizer_params")
    if not isinstance(opt_params, Mapping):
        return
    ga_cfg = opt_params.get("ga")
    if not isinstance(ga_cfg, Mapping):
        return
    relaxer = ga_cfg.get("relaxer")
    if relaxer is None or type(relaxer).__name__ != "TorchSimBatchRelaxer":
        return
    from scgo.calculators.torchsim_params import canonical_model_kind

    expected_kind = canonical_model_kind(str(merged.get("calculator", "")))
    raw_kind = getattr(relaxer, "model_kind", None)
    relaxer_kind = canonical_model_kind(str(raw_kind or ""))
    if expected_kind is None or relaxer_kind != expected_kind:
        raise SCGOValidationError(
            f"optimizer_params['ga']['relaxer'] (model_kind={raw_kind!r}) does not "
            f"match calculator={merged.get('calculator')!r}. Clear ga['relaxer'] or "
            "pass a matching relaxer."
        )
    ck = merged.get("calculator_kwargs")
    if isinstance(ck, Mapping) and ck.get("model_name"):
        name_attr = {
            "mace": "mace_model_name",
            "fairchem": "fairchem_model_name",
            "upet": "upet_model_name",
        }[expected_kind]
        rel_name = getattr(relaxer, name_attr, None)
        if rel_name is not None and str(rel_name) != str(ck["model_name"]):
            raise SCGOValidationError(
                f"optimizer_params['ga']['relaxer'].{name_attr}={rel_name!r} does not "
                f"match calculator_kwargs['model_name']={ck['model_name']!r}."
            )


def initialize_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Initialize and merge GO params with defaults.

    Changing ``calculator`` replaces ``calculator_kwargs`` wholesale with the
    new calculator's defaults overlaid by any user kwargs.
    """
    default_params: dict[str, Any] = dict(get_default_params())
    if params is None:
        return default_params

    user_ck = _validate_calculator_kwargs_mapping(
        params.get("calculator_kwargs"), label="params['calculator_kwargs']"
    )
    default_calc = normalize_calculator_name(str(default_params["calculator"]))
    merged = deep_merge_dicts(default_params, params, copy_base=False)
    if "calculator" in params:
        user_calc = normalize_calculator_name(str(params["calculator"]))
        if user_calc != default_calc:
            merged["calculator_kwargs"] = _calculator_kwargs_for_change(
                str(params["calculator"]), user_ck
            )
    if merged.get("calculator_kwargs") is None:
        merged["calculator_kwargs"] = default_calculator_kwargs(
            str(merged["calculator"])
        )
    _normalize_mace_dispersion(merged, user_calculator_kwargs=user_ck)
    _validate_attached_ga_relaxer(merged)
    return merged


def initialize_ts_params(
    ts_params: Mapping[str, Any] | None,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    go_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize and merge TS params with :func:`~scgo.get_ts_search_params` defaults."""
    resolved_surface = surface_config
    if ts_params is not None and ts_params.get("surface_config") is not None:
        resolved_surface = resolved_surface or ts_params.get("surface_config")
    if go_params is not None and resolved_surface is None:
        resolved_surface = go_params.get("surface_config")

    go_ck = (
        _validate_calculator_kwargs_mapping(
            go_params.get("calculator_kwargs"), label="go_params['calculator_kwargs']"
        )
        if go_params is not None
        else None
    )
    ts_ck = (
        _validate_calculator_kwargs_mapping(
            ts_params.get("calculator_kwargs"), label="ts_params['calculator_kwargs']"
        )
        if ts_params is not None
        else None
    )

    inherited_calc = "MACE"
    inherited_kwargs: dict[str, Any] | None = None
    if go_params is not None:
        inherited_calc = str(go_params.get("calculator", "MACE"))
        if go_ck:
            inherited_kwargs = dict(go_ck)
    elif ts_params is not None:
        if "calculator" in ts_params:
            inherited_calc = str(ts_params["calculator"])
        if ts_ck:
            inherited_kwargs = dict(ts_ck)

    final_calc = (
        str(ts_params["calculator"])
        if (ts_params is not None and "calculator" in ts_params)
        else inherited_calc
    )
    calc_changed = (
        go_params is not None
        and ts_params is not None
        and "calculator" in ts_params
        and normalize_calculator_name(final_calc)
        != normalize_calculator_name(inherited_calc)
    )
    if calc_changed:
        calc_kwargs: dict[str, Any] | None = _calculator_kwargs_for_change(
            final_calc, ts_ck
        )
    elif inherited_kwargs is not None or ts_ck is not None:
        calc_kwargs = dict(inherited_kwargs or {})
        if ts_ck is not None:
            calc_kwargs.update(dict(ts_ck))
            if (
                normalize_calculator_name(final_calc) == "MACE"
                and "model_name" in ts_ck
                and "dispersion_xc" not in ts_ck
            ):
                calc_kwargs.pop("dispersion_xc", None)
                default_disp = default_calculator_kwargs("MACE").get("dispersion_xc")
                if default_disp is not None:
                    calc_kwargs["dispersion_xc"] = default_disp
    else:
        calc_kwargs = None

    raw_ts_mode = ts_params.get("ts_target_mode") if ts_params is not None else None
    ts_target_mode = "any" if raw_ts_mode is None else raw_ts_mode
    if ts_params is not None and ts_params.get("freeze_core_geometry") is not None:
        raw_freeze = ts_params.get("freeze_core_geometry")
        if not isinstance(raw_freeze, bool):
            raise SCGOValidationError(
                f"ts_params['freeze_core_geometry'] must be a bool, got {raw_freeze!r} "
                f"({type(raw_freeze).__name__})"
            )
        freeze_core = raw_freeze
    else:
        freeze_core = any_go_freeze_core(go_params)

    base = get_ts_search_params(
        calculator=final_calc,
        calculator_kwargs=calc_kwargs,
        system_type=system_type,
        surface_config=resolved_surface,
        ts_target_mode=ts_target_mode,
        freeze_core_geometry=freeze_core,
    )
    if go_params is not None:
        # Inherit explicit GO structural-validity overrides when TS did not
        # explicitly supply them, while keeping TS's intentional surface NEB
        # default (allow_cluster_fragmentation=True) when GO used its default.
        _go_structural_defaults = {
            "allow_cluster_fragmentation": False,
            "allow_adsorbate_surface_detachment": False,
            "enforce_adsorbate_subgraph_integrity": True,
        }
        for flag_key, go_default in _go_structural_defaults.items():
            if ts_params is not None and flag_key in ts_params:
                continue
            if flag_key not in go_params:
                continue
            go_val = bool(go_params[flag_key])
            if go_val != go_default:
                base[flag_key] = go_val
            elif (
                flag_key == "allow_cluster_fragmentation"
                and bool(base.get(flag_key, False)) != go_val
            ):
                logger.info(
                    "GO->TS stage default difference for system_type=%r: "
                    "GO uses allow_cluster_fragmentation=%s while TS uses %s "
                    "(pass ts_params={'allow_cluster_fragmentation': %s} to enforce GO strictness).",
                    system_type,
                    go_val,
                    bool(base[flag_key]),
                    go_val,
                )
    if ts_params is None:
        _normalize_mace_dispersion(base, user_calculator_kwargs=go_ck)
        return base

    skip_keys: set[str] = set()
    if calc_changed or ts_ck is not None:
        skip_keys.add("calculator_kwargs")
    for inherit_key in ("freeze_core_geometry", "ts_target_mode"):
        if inherit_key in ts_params and ts_params[inherit_key] is None:
            skip_keys.add(inherit_key)
    override = (
        {k: v for k, v in ts_params.items() if k not in skip_keys}
        if skip_keys
        else ts_params
    )
    merged = deep_merge_dicts(base, override, copy_base=False)
    if calc_changed or ts_ck is not None:
        merged["calculator_kwargs"] = dict(base["calculator_kwargs"])
    if merged.get("calculator_kwargs") is None:
        merged["calculator_kwargs"] = default_calculator_kwargs(
            str(merged["calculator"])
        )
    # Preserve explicit GO dispersion_xc when TS only overrides unrelated kwargs
    # (e.g. default_dtype) without changing calculator, model_name, or dispersion_xc.
    ts_overrides_model_or_disp = isinstance(ts_ck, Mapping) and (
        "model_name" in ts_ck or "dispersion_xc" in ts_ck
    )
    disp_ck = (
        go_ck
        if (
            not calc_changed
            and go_params is not None
            and not ts_overrides_model_or_disp
        )
        else ts_ck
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
    """Resolve ASE calculator class by name (case-insensitive)."""
    calculators = _get_calculators()
    normalized = normalize_calculator_name(calculator_name)
    if normalized not in calculators:
        raise SCGOValidationError(
            f"Unknown calculator: {calculator_name}. "
            f"Available calculators: {list(calculators.keys())}",
        )
    return calculators[normalized]


def validate_algorithm_params(
    algo_params: dict[str, Any],
    chosen_go: str,
) -> None:
    """Validate that ``chosen_go`` is known and all keys in ``algo_params`` are allowed."""
    if chosen_go not in _VALID_ALGO_PARAMS:
        raise SCGOValidationError(
            f"Unknown algorithm: {chosen_go!r}. "
            f"Allowed algorithms: {sorted(_VALID_ALGO_PARAMS)}"
        )

    unexpected_algo_keys = set(algo_params.keys()) - _VALID_ALGO_PARAMS[chosen_go]
    if unexpected_algo_keys:
        raise SCGOValidationError(
            f"Unexpected {chosen_go.upper()} algorithm parameters: "
            f"{sorted(unexpected_algo_keys)}. "
            f"Allowed keys: {sorted(_VALID_ALGO_PARAMS[chosen_go])}"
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
    """Resolve ``"auto"`` budget and local-relaxation knobs via :mod:`scgo.utils.search_budget`."""
    niter_val = algo_params.get("niter")
    niter_local_val = algo_params.get("niter_local_relaxation")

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
            else niter_val,
            "population_size": auto_pop
            if is_auto_sentinel(pop_size_val, include_none=True)
            else pop_size_val,
        }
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

    raw_fmax = algo_params.get("fmax")
    if raw_fmax is None:
        fmax_val = DEFAULT_FMAX_THRESHOLD
    else:
        validate_positive("fmax", raw_fmax, strict=True)
        fmax_val = float(raw_fmax)
    if is_auto_sentinel(niter_local_val, include_none=True):
        from scgo.algorithms.search_context import resolve_auto_relax_budget

        resolved["niter_local_relaxation"] = resolve_auto_relax_budget(
            "auto",
            composition=composition,
            system_type=system_type,
            fmax=fmax_val,
            surface_config=surface_config,
            adsorbate_definition=adsorbate_definition,
        )
    else:
        resolved["niter_local_relaxation"] = niter_local_val
    return resolved


def _normalize_optimizer_class(optimizer: str | type) -> type:
    """Convert an optimizer name string to its ASE class; return classes unchanged."""
    return get_optimizer_class(optimizer) if isinstance(optimizer, str) else optimizer


def _resolve_fitness_strategy(
    algo_params: dict[str, Any], params: dict[str, Any]
) -> str:
    """Resolve validated fitness strategy (slot override > top-level default)."""
    return resolve_fitness_strategy(
        algo_params.get("fitness_strategy"),
        inherit_from=params.get("fitness_strategy", "low_energy"),
    )


def resolve_diversity_params(
    algo_params: dict[str, Any],
    params: dict[str, Any],
    chosen_go: str,
) -> dict[str, Any]:
    """Resolve diversity fitness parameters (slot override > top-level > defaults)."""
    ref_db = algo_params.get("diversity_reference_db")
    if ref_db is None:
        ref_db = params.get("diversity_reference_db")
    if ref_db is None:
        raise SCGOValidationError(
            f"diversity_reference_db is required for fitness_strategy='diversity'. "
            f"Set params['diversity_reference_db'] or "
            f"params['optimizer_params']['{chosen_go}']['diversity_reference_db']"
        )
    max_refs = algo_params.get("diversity_max_references")
    update_interval = algo_params.get("diversity_update_interval")
    return {
        "diversity_reference_db": ref_db,
        "diversity_max_references": (
            max_refs
            if max_refs is not None
            else params.get(
                "diversity_max_references", DEFAULT_DIVERSITY_MAX_REFERENCES
            )
        ),
        "diversity_update_interval": (
            update_interval
            if update_interval is not None
            else params.get(
                "diversity_update_interval", DEFAULT_DIVERSITY_UPDATE_INTERVAL
            )
        ),
    }


def prepare_algorithm_kwargs(
    algo_params: dict[str, Any],
    params: dict[str, Any],
    composition: list[str],
    chosen_go: str,
    *,
    system_type: SystemType,
) -> dict[str, Any]:
    """Resolve auto budgets, optimizer class, fitness strategy, and ``n_jobs`` cascade."""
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
        nlr = validate_int_bounds(
            "niter_local_relaxation", base_kwargs["niter_local_relaxation"], min_val=0
        )
        if 0 < nlr < SURFACE_GA_MIN_LOCAL_RELAX_STEPS:
            logger.warning(
                "Surface GA niter_local_relaxation=%d is below the recommended "
                "minimum (%d steps); honoring explicit value, though soft surface "
                "modes may remain unconverged.",
                nlr,
                SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
            )
        base_kwargs["niter_local_relaxation"] = nlr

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
        global_optimizer=chosen_go,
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
        base_kwargs = {
            k: v for k, v in base_kwargs.items() if k in SIMPLE_GO_RUNNER_KWARGS
        }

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
    """Log final resolved GO configuration when ``verbosity >= 1``."""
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
            fmt = "%0.6g" if 0.0 < abs(value) < 1e-4 else "%0.6f"
            logger.info(f"SCGO optimizer: %s={fmt} eV", key, value)
        elif isinstance(value, float) and 0.0 < abs(value) < 1e-4:
            logger.info("SCGO optimizer: %s=%.6g", key, value)
        elif isinstance(value, float) and abs(value) < 0.001:
            logger.info("SCGO optimizer: %s=%0.6f", key, value)
        else:
            logger.info("SCGO optimizer: %s=%s", key, value)
