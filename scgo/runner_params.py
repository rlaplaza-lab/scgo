"""Param merging, allowlists, coherence checks, and run-context dataclasses.

These helpers resolve/merge ``go_params`` / ``ts_params`` against preset
defaults, validate consistency between run-level ``system_type`` /
``surface_config`` and the params dicts, and build the frozen context
dataclasses consumed by :mod:`scgo.runner_api`'s public run functions.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator

from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.exceptions import CAMPAIGN_RECOVERABLE_ERRORS, SCGOValidationError
from scgo.param_presets import default_params_top_level_keys
from scgo.runner_composition import (
    CompositionInput,
    _as_composition,
    _as_composition_list,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbatesInput,
    SystemType,
    extract_adsorbate_definition_from_params,
    get_system_policy,
    normalize_cluster_adsorbate_target_mode,
    resolve_adsorbate_run_composition,
    resolve_connectivity_factor,
    validate_cluster_adsorbate_targeting,
)
from scgo.system_types.policy import resolve_and_validate_surface_config
from scgo.utils.logging import configure_logging, get_logger, log_warning_v
from scgo.utils.output_paths import (
    calculator_slug_from_go_params,
    resolve_campaign_root_from_args,
    resolve_go_searches_dir,
    resolve_run_path_key,
)
from scgo.utils.phase_logging import format_count_of
from scgo.utils.run_helpers import (
    initialize_params,
    initialize_ts_params,
    validate_algorithm_params,
)
from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs
from scgo.utils.validation import as_int_like

_ALGO_KEYS = ("simple", "bh", "ga")
# Forbidden inside optimizer_params slots (run identity, not algo hyperparameters).
_SLOT_IDENTITY_KEYS = frozenset(
    {
        "system_type",
        "surface_config",
        "adsorbate_definition",
        "adsorbate_fragment_template",
        "cluster_adsorbate_config",
        "reference_core",
    }
)
# Top-level param keys accepted by the GO runner that are intentionally absent
# from :func:`scgo.param_presets.get_default_params` (surface/adsorbate config and
# the validation-only ``validation_n_jobs`` knob). Kept as a single source of
# truth so the allowlist stays in sync with defaults across GO and GO+TS.
_EXTRA_ACCEPTED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "surface_config",
        "adsorbate_definition",
        "adsorbate_fragment_template",
        "cluster_adsorbate_config",
        "reference_core",
        "validation_n_jobs",
    }
)
_EXPECTED_TOP_LEVEL_KEYS: frozenset[str] = (
    default_params_top_level_keys() | _EXTRA_ACCEPTED_TOP_LEVEL_KEYS
)
logger = get_logger(__name__)
_VALIDATION_LOGGER = get_logger("scgo.validation")


def _log_validation_error(exc: SCGOValidationError) -> None:
    """Emit user-facing ERROR for validation failures at the runner API boundary."""
    _VALIDATION_LOGGER.error("Validation error: %s", exc)


@dataclass(frozen=True)
class RunGOContext:
    composition: list[str]
    system_type: SystemType
    params: dict[str, Any]
    seed: int | None
    run_id: str | None
    clean: bool
    output_dir: Path | None
    verbosity: int
    calculator_for_global_optimization: Calculator | None
    output_summary_dir: str
    user_params: dict[str, Any] | None = None


@dataclass(frozen=True)
class RunGOCampaignContext:
    compositions: list[list[str]]
    system_type: SystemType
    params: dict[str, Any]
    seed: int | None
    run_id: str | None
    clean: bool
    output_dir: Path | None
    verbosity: int
    calculator_for_global_optimization: Calculator | None
    output_summary_dir: str
    # Parallel to ``compositions``.
    composition_adsorbate: list[
        tuple[AdsorbateDefinition | None, Atoms | list[Atoms] | None]
    ]
    user_params: dict[str, Any] | None = None


@dataclass(frozen=True)
class RunGOTSContext:
    composition: list[str]
    system_type: SystemType
    go_params: dict[str, Any]
    ts_kwargs: dict[str, Any]
    seed: int | None
    verbosity: int
    output_dir: Path
    adsorbate_definition: AdsorbateDefinition | None
    user_go_params: dict[str, Any] | None = None
    ts_params: dict[str, Any] | None = None
    user_ts_params: dict[str, Any] | None = None
    ts_base: dict[str, Any] | None = None
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None


@dataclass(frozen=True)
class RunTSContext:
    composition: list[str]
    system_type: SystemType
    ts_params: dict[str, Any]
    ts_base: dict[str, Any] | None
    ts_kwargs: dict[str, Any]
    seed: int | None
    verbosity: int
    output_dir: Path | None
    searches_dir: Path | None
    adsorbate_definition: AdsorbateDefinition | None


@dataclass(frozen=True)
class _WorkflowPreamble:
    system_type: SystemType
    resolved_surface: SurfaceSystemConfig | None
    ts_mat: dict[str, Any]
    ts_base: dict[str, Any] | None
    seed: int | None
    ts_kwargs: dict[str, Any]
    go_mat: dict[str, Any] = field(default_factory=dict)
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None


@contextmanager
def _runner_boundary(verbosity: int) -> Generator[None, None, None]:
    """Configure runtime & logging and log any ``SCGOValidationError`` uniformly."""
    from scgo import configure

    configure()
    try:
        configure_logging(verbosity)
        yield
    except SCGOValidationError as exc:
        _log_validation_error(exc)
        raise


def _optimizer_write_timing_json_enabled(params: dict[str, Any]) -> bool:
    """Return True when any GO optimizer slot requests ``write_timing_json``."""
    opt = params.get("optimizer_params") or {}
    for algo in _ALGO_KEYS:
        slot = opt.get(algo)
        if isinstance(slot, dict) and slot.get("write_timing_json"):
            return True
    return False


def _copy_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Shallow-copy params with isolated per-slot ``optimizer_params`` dicts (sharing heavy objects)."""
    if params is None:
        return {}
    out = dict(params)
    opt = out.get("optimizer_params")
    if isinstance(opt, dict):
        out["optimizer_params"] = {
            key: dict(slot) if isinstance(slot, dict) else slot
            for key, slot in opt.items()
        }
    return out


def _validate_top_level_keys(params: Mapping[str, Any]) -> None:
    """Validate that no unexpected top-level parameter keys were provided."""
    unexpected_keys = set(params.keys()) - _EXPECTED_TOP_LEVEL_KEYS
    if unexpected_keys:
        raise SCGOValidationError(
            f"Unexpected parameter keys: {sorted(unexpected_keys)}. "
            f"Expected keys: {sorted(_EXPECTED_TOP_LEVEL_KEYS)}"
        )


def _validate_optimizer_rng(params: Mapping[str, Any]) -> None:
    """Validate ``optimizer_params`` slot names, mappings, per-slot ``rng``, and keys."""
    opt = params.get("optimizer_params")
    if not isinstance(opt, Mapping):
        raise SCGOValidationError(
            f"params['optimizer_params'] must be a mapping, got {type(opt).__name__}."
        )
    unknown_slots = set(opt) - set(_ALGO_KEYS)
    if unknown_slots:
        raise SCGOValidationError(
            f"Unknown optimizer_params slot(s): {sorted(unknown_slots)}. "
            f"Expected keys: {list(_ALGO_KEYS)}"
        )
    for algo in _ALGO_KEYS:
        if algo not in opt:
            continue
        algo_params = opt[algo]
        if not isinstance(algo_params, Mapping):
            raise SCGOValidationError(
                f'params["optimizer_params"]["{algo}"] must be a mapping, '
                f"got {type(algo_params).__name__}."
            )
        if "rng" in algo_params:
            raise SCGOValidationError(
                f'"rng" should not be in params["optimizer_params"]["{algo}"]. '
                f'Use the "seed" parameter instead.'
            )
        validate_algorithm_params(dict(algo_params), algo)


def _reject_slot_identity_keys(params: Mapping[str, Any] | None) -> None:
    """Reject run-identity keys inside ``optimizer_params`` slots."""
    if not params:
        return
    opt = params.get("optimizer_params")
    if not isinstance(opt, Mapping):
        return
    for algo, slot in opt.items():
        if not isinstance(slot, Mapping):
            continue
        bad = sorted(k for k in slot if k in _SLOT_IDENTITY_KEYS)
        if bad:
            raise SCGOValidationError(
                f"optimizer_params['{algo}'] must not contain identity keys {bad}. "
                "Use the run function arguments (system_type=, surface_config=, "
                "adsorbates=) and/or top-level go_params keys instead."
            )


def _resolved_path(path: str | Path | None) -> Path | None:
    return Path(path).expanduser().resolve() if path is not None else None


def _require_system_type(system_type: SystemType | None, fn_name: str) -> SystemType:
    if system_type is None:
        raise SCGOValidationError(f"system_type is required for {fn_name}.")
    return get_system_policy(system_type).system_type


def _connectivity_for_adsorbate_inputs(
    params: Mapping[str, Any] | None,
    surface_config: SurfaceSystemConfig | None,
):
    """Connectivity spec used to accept input adsorbate fragments."""
    explicit = None
    cluster_cfg = None
    if params is not None:
        explicit = params.get("connectivity_factor")
        cluster_cfg = params.get("cluster_adsorbate_config")
    return resolve_connectivity_factor(
        explicit,
        cluster_adsorbate_config=cluster_cfg,
        surface_config=surface_config,
    )


def _open_system_preamble(
    *,
    context: str,
    system_type: SystemType | None,
    surface_config: SurfaceSystemConfig | None,
    go_params: Mapping[str, Any] | None = None,
    ts_params: Mapping[str, Any] | None = None,
) -> tuple[SystemType, SurfaceSystemConfig | None]:
    """Validate system_type, reject forbidden system keys, and reconcile surface_config."""
    st = _require_system_type(system_type, context)
    sources: list[tuple[str, Any]] = [("surface_config", surface_config)]
    if go_params is not None:
        _reject_system_keys(go_params, context=context, kind="go")
        _reject_slot_identity_keys(go_params)
        sources.append(("go_params['surface_config']", go_params.get("surface_config")))
    if ts_params is not None:
        _reject_system_keys(ts_params, context=context, kind="ts")
        sources.append(("ts_params['surface_config']", ts_params.get("surface_config")))
    return st, resolve_and_validate_surface_config(st, sources)


def _resolve_adsorbate_composition_for_params(
    composition: CompositionInput,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    params: Mapping[str, Any] | None,
    adsorbates: AdsorbatesInput | None,
    context: str,
) -> tuple[AdsorbateDefinition | None, list[Atoms] | None, list[str]]:
    """Resolve core/adsorbate composition against validated system and params."""
    policy = get_system_policy(system_type)
    comp = _as_composition(composition, allow_empty=policy.slab_is_search_target)
    preset_ads = (
        extract_adsorbate_definition_from_params(params) if params is not None else None
    )
    return resolve_adsorbate_run_composition(
        system_type=system_type,
        composition=comp,
        adsorbates=adsorbates,
        preset_adsorbate_definition=preset_ads,
        context=context,
        connectivity_factor=_connectivity_for_adsorbate_inputs(params, surface_config),
    )


def _validate_cluster_adsorbate_config(
    value: Any, *, label: str
) -> ClusterAdsorbateConfig | None:
    if value is not None and not isinstance(value, ClusterAdsorbateConfig):
        raise SCGOValidationError(
            f"{label} must be a ClusterAdsorbateConfig or None, got {type(value).__name__}."
        )
    return value


def _validate_and_merge_cluster_adsorbate_config(
    go_ca: Any,
    ts_ca: Any,
) -> ClusterAdsorbateConfig | None:
    """Validate optional GO/TS ``cluster_adsorbate_config`` values and return the merged config."""
    go_cfg = _validate_cluster_adsorbate_config(
        go_ca, label="go_params['cluster_adsorbate_config']"
    )
    ts_cfg = _validate_cluster_adsorbate_config(
        ts_ca, label="ts_params['cluster_adsorbate_config']"
    )
    if go_cfg is not None and ts_cfg is not None and go_cfg != ts_cfg:
        raise SCGOValidationError(
            "go_params['cluster_adsorbate_config'] and "
            "ts_params['cluster_adsorbate_config'] must match when both are set."
        )
    return go_cfg if go_cfg is not None else ts_cfg


def _validate_resolved_common_params(merged: Mapping[str, Any], *, kind: str) -> None:
    _validate_cluster_adsorbate_config(
        merged.get("cluster_adsorbate_config"),
        label=f"{kind}_params['cluster_adsorbate_config']",
    )
    ck = merged.get("calculator_kwargs")
    if ck is not None and not isinstance(ck, Mapping):
        raise SCGOValidationError(
            f"{kind}_params['calculator_kwargs'] must be a mapping or None, "
            f"got {type(ck).__name__}."
        )


def _validate_go_ts_param_coherence(
    *,
    go_prepared: dict[str, Any],
    ts_params: dict[str, Any],
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    _surface_validated: bool = False,
) -> ClusterAdsorbateConfig | None:
    """Validate GO/TS params coherence against run-level system definition."""
    if not _surface_validated:
        resolve_and_validate_surface_config(
            system_type,
            [
                ("surface_config", surface_config),
                ("go_params['surface_config']", go_prepared.get("surface_config")),
                ("ts_params['surface_config']", ts_params.get("surface_config")),
            ],
        )
    raw_top_freeze = go_prepared.get("freeze_core_geometry", False)
    top_freeze = False if raw_top_freeze is None else raw_top_freeze
    top_ref_core = go_prepared.get("reference_core")
    validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=go_prepared.get("go_target_mode"),
        freeze_core_geometry=top_freeze,
        reference_core=top_ref_core,
        param_prefix="go",
    )
    any_slot_freeze = bool(top_freeze)
    opt_params = go_prepared.get("optimizer_params")
    if isinstance(opt_params, Mapping):
        for slot_name in ("bh", "ga"):
            slot_cfg = opt_params.get(slot_name)
            if not isinstance(slot_cfg, Mapping):
                continue
            raw_sf = slot_cfg.get("freeze_core_geometry")
            slot_freeze = top_freeze if raw_sf is None else raw_sf
            slot_mode = (
                slot_cfg.get("go_target_mode")
                if slot_cfg.get("go_target_mode") is not None
                else go_prepared.get("go_target_mode")
            )
            validate_cluster_adsorbate_targeting(
                system_type=system_type,
                target_mode=slot_mode,
                freeze_core_geometry=slot_freeze,
                reference_core=top_ref_core,
                param_prefix="go",
            )
            if bool(slot_freeze):
                any_slot_freeze = True
    ts_mode = normalize_cluster_adsorbate_target_mode(
        ts_params.get("ts_target_mode"),
        param_name="ts_target_mode",
    )
    if any_slot_freeze and ts_mode == "nanoparticle_restructuring":
        raise SCGOValidationError(
            "GO/TS coherence error: go_params['freeze_core_geometry']=True "
            "cannot be paired with ts_params['ts_target_mode']='nanoparticle_restructuring'."
        )
    return _validate_and_merge_cluster_adsorbate_config(
        go_prepared.get("cluster_adsorbate_config"),
        ts_params.get("cluster_adsorbate_config"),
    )


def _merge_adsorbate_context_into_params(
    base: Mapping[str, Any] | None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Attach adsorbate/surface init context for :func:`_run_go_trials` / GA."""
    out = _copy_params(base)
    out.update({k: v for k, v in kwargs.items() if v is not None})
    return out


def _resolve_go_params(
    go_params: Mapping[str, Any] | None,
    *,
    surface_config: SurfaceSystemConfig | None = None,
) -> dict[str, Any]:
    """Merge GO params with defaults, validate keys/slots/types, and inject ``surface_config``."""
    merged = initialize_params(go_params)
    _validate_top_level_keys(merged)
    _reject_slot_identity_keys(merged)
    _validate_optimizer_rng(merged)
    _validate_resolved_common_params(merged, kind="go")
    if surface_config is not None and merged.get("surface_config") is None:
        merged["surface_config"] = surface_config
    return merged


def _resolve_ts_params(
    ts_params: Mapping[str, Any] | None,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    go_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge TS params with defaults; validate types and align calculator with GO."""
    merged = initialize_ts_params(
        ts_params,
        system_type=system_type,
        surface_config=surface_config,
        go_params=go_params,
    )
    _validate_resolved_common_params(merged, kind="ts")
    if surface_config is not None and merged.get("surface_config") is None:
        merged["surface_config"] = surface_config
    return merged


def _default_go_ts_output_path(
    composition: list[str],
    *,
    go_params: dict[str, Any],
    output_stem: str | None,
    output_root: str | Path | None,
    system_type: SystemType | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    surface_config: SurfaceSystemConfig | None = None,
) -> Path:
    stem = output_stem or resolve_run_path_key(
        composition,
        system_type=system_type,
        adsorbate_definition=adsorbate_definition,
        surface_config=surface_config,
        params=go_params,
    )
    path = resolve_campaign_root_from_args(
        None,
        output_root=output_root,
        output_stem=stem,
        path_key=stem,
        calc_slug=calculator_slug_from_go_params(go_params),
    )
    if output_root is None:
        logger.info("No output_dir provided; using default campaign root %s", path)
    return path


def _check_unique_campaign_keys(keys: Sequence[str], campaign_name: str) -> None:
    """Raise ``SCGOValidationError`` if ``keys`` contains duplicates."""
    if len(set(keys)) != len(keys):
        dupes = list(dict.fromkeys(k for k in keys if keys.count(k) > 1))
        raise SCGOValidationError(
            f"Duplicate campaign path_key(s) in {campaign_name}: {dupes}. "
            "Each campaign item must resolve to a unique path key."
        )


def _run_campaign_loop[T, R](
    items: Sequence[T],
    *,
    key_fn: Callable[[int, T], str],
    step_fn: Callable[[int, T, str], R],
    empty_factory: Callable[[], R],
    campaign_name: str,
    verbosity: int,
    campaign_logger: logging.Logger,
    error_detail_fn: Callable[[int, T, str, Exception], str] | None = None,
) -> dict[str, R]:
    """Run per-composition campaign steps with uniform recoverable error isolation."""
    keys = [key_fn(i, item) for i, item in enumerate(items)]
    _check_unique_campaign_keys(keys, campaign_name)

    results: dict[str, R] = {}
    total = len(items)
    for i, (item, key) in enumerate(zip(items, keys, strict=True)):
        try:
            results[key] = step_fn(i, item, key)
        except CAMPAIGN_RECOVERABLE_ERRORS as exc:
            if error_detail_fn is not None:
                campaign_logger.error(
                    "%s",
                    error_detail_fn(i, item, key, exc),
                    exc_info=(verbosity >= 2),
                )
            else:
                campaign_logger.error(
                    "%s failed for %s: %s",
                    campaign_name,
                    key,
                    exc,
                    exc_info=(verbosity >= 2),
                )
            log_warning_v(
                campaign_logger,
                "Skipping %s and continuing %s (%s)",
                key,
                campaign_name,
                format_count_of(i + 1, total, after="compositions"),
                verbosity=verbosity,
            )
            results[key] = empty_factory()
    return results


def _build_campaign_items(
    compositions: Sequence[list[str]],
    composition_adsorbate: Sequence[tuple[AdsorbateDefinition | None, Any]] | None,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    base_params: Mapping[str, Any],
    merge_adsorbate_params: bool = True,
) -> list[tuple[list[str], AdsorbateDefinition | None, dict[str, Any], str]]:
    """Pair compositions with per-item adsorbate params and resolved path keys."""
    ads_pairs = composition_adsorbate or [(None, None)] * len(compositions)
    items: list[tuple[list[str], AdsorbateDefinition | None, dict[str, Any], str]] = []
    for comp, (ads_def, ads_temp) in zip(compositions, ads_pairs, strict=True):
        if merge_adsorbate_params and (ads_def is not None or ads_temp is not None):
            item_params = _merge_adsorbate_context_into_params(
                base_params,
                adsorbate_definition=ads_def,
                adsorbate_fragment_template=ads_temp,
            )
        elif not merge_adsorbate_params and ads_def is not None:
            item_params = {**base_params, "adsorbate_definition": ads_def}
        else:
            item_params = dict(base_params)
        path_key = resolve_run_path_key(
            comp,
            system_type=system_type,
            adsorbate_definition=ads_def,
            surface_config=surface_config,
            params=item_params,
        )
        items.append((comp, ads_def, item_params, path_key))
    return items


def _log_completion(kind: str, *, elapsed_s: float, details: str) -> None:
    logger.info("%s completed in %.2f s (%s)", kind, elapsed_s, details)


def format_completion_details(
    *,
    compositions: int | None = None,
    minima: int | None = None,
    successful_nebs: tuple[int, int] | None = None,
    output_dir: str | Path | None = None,
) -> str:
    """Build a uniform ``details=`` string for ``_log_completion``.

    Fields are always rendered in the same order (``compositions``, ``minima``,
    ``successful_nebs``, ``output_dir``) and omitted when not applicable.
    """
    parts: list[str] = []
    if compositions is not None:
        parts.append(f"compositions={compositions}")
    if minima is not None:
        parts.append(f"minima={minima}")
    if successful_nebs is not None:
        ok, total = successful_nebs
        parts.append(f"successful_nebs={format_count_of(ok, total)}")
    if output_dir is not None:
        parts.append(f"output_dir={output_dir}")
    return " ".join(parts)


def resolve_workflow_seed(
    *,
    seed_kw: int | None = None,
    go_params: Mapping[str, Any] | None = None,
    ts_params: Mapping[str, Any] | None = None,
) -> int | None:
    """Unify run ``seed=...``, ``go_params['seed']``, and ``ts_params['seed']``; all non-null must agree."""
    parts: list[tuple[str, int]] = []
    if seed_kw is not None:
        parts.append(("run_kwd(seed=...)", as_int_like("run seed", seed_kw)))
    if go_params is not None and go_params.get("seed") is not None:
        parts.append(
            (
                "go_params['seed']",
                as_int_like("go_params['seed']", go_params.get("seed")),
            )
        )
    if ts_params is not None and ts_params.get("seed") is not None:
        parts.append(
            (
                "ts_params['seed']",
                as_int_like("ts_params['seed']", ts_params.get("seed")),
            )
        )
    if not parts:
        return None
    values = {v for _, v in parts}
    if len(values) > 1:
        desc = ", ".join(f"{name}={v}" for name, v in parts)
        raise SCGOValidationError(f"Inconsistent random seeds: {desc}")
    return next(iter(values))


def _resolve_campaign_compositions(
    compositions: Iterable[CompositionInput],
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    params: Mapping[str, Any] | None,
    adsorbates: AdsorbatesInput | None,
    context: str,
) -> tuple[
    list[list[str]],
    list[tuple[AdsorbateDefinition | None, Atoms | list[Atoms] | None]],
]:
    """Expand and validate campaign compositions + per-composition adsorbate tuples."""
    preset_ads = (
        extract_adsorbate_definition_from_params(params) if params is not None else None
    )
    conn_factor = _connectivity_for_adsorbate_inputs(params, surface_config)
    allow_empty = get_system_policy(system_type).slab_is_search_target
    full_compositions: list[list[str]] = []
    composition_adsorbate: list[
        tuple[AdsorbateDefinition | None, Atoms | list[Atoms] | None]
    ] = []
    for item in _as_composition_list(compositions, allow_empty=allow_empty):
        ads_def, ads_temp, full_comp = resolve_adsorbate_run_composition(
            system_type=system_type,
            composition=item,
            adsorbates=adsorbates,
            preset_adsorbate_definition=preset_ads,
            context=context,
            connectivity_factor=conn_factor,
        )
        full_compositions.append(full_comp)
        composition_adsorbate.append((ads_def, ads_temp))
    return full_compositions, composition_adsorbate


def _reject_system_keys(
    params: Mapping[str, Any], *, context: str, kind: str = "go"
) -> None:
    """Reject ``system_type`` in go/ts params (use the run-function argument).

    Top-level ``surface_config`` in params is allowed; only ``system_type`` remains
    forbidden here.
    """
    if "system_type" in params:
        guidance = "Use the run function argument instead."
        if kind == "ts":
            guidance = (
                "Use the run function system_type argument; "
                "ts_params['surface_config'] is allowed."
            )
        raise SCGOValidationError(
            f"{context} does not allow top-level {kind}_params['system_type']. "
            f"{guidance}"
        )


def _prepare_run_go_context(
    composition: CompositionInput,
    *,
    params: Mapping[str, Any] | None,
    seed: int | None,
    verbosity: int,
    run_id: str | None,
    clean: bool,
    output_dir: str | Path | None,
    calculator_for_global_optimization: Calculator | None,
    surface_config: SurfaceSystemConfig | None,
    system_type: SystemType | None,
    adsorbates: AdsorbatesInput | None,
) -> RunGOContext:
    st, resolved_surface = _open_system_preamble(
        context="run_go",
        system_type=system_type,
        surface_config=surface_config,
        go_params=params,
    )
    ads_def, ads_temp, comp = _resolve_adsorbate_composition_for_params(
        composition,
        system_type=st,
        surface_config=resolved_surface,
        params=params,
        adsorbates=adsorbates,
        context="run_go",
    )
    eff_seed = resolve_workflow_seed(seed_kw=seed, go_params=params)
    eff_params = _merge_adsorbate_context_into_params(
        params,
        surface_config=resolved_surface,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=ads_temp,
    )
    out_path = _resolved_path(output_dir)
    path_key = resolve_run_path_key(
        comp,
        system_type=st,
        adsorbate_definition=ads_def,
        surface_config=resolved_surface,
        params=eff_params,
    )
    searches_dir = str(resolve_go_searches_dir(output_dir, path_key))
    return RunGOContext(
        composition=comp,
        system_type=st,
        params=eff_params,
        seed=eff_seed,
        run_id=run_id,
        clean=clean,
        output_dir=out_path,
        verbosity=verbosity,
        calculator_for_global_optimization=calculator_for_global_optimization,
        output_summary_dir=searches_dir,
        user_params=dict(params) if params is not None else None,
    )


def _prepare_run_go_campaign_context(
    compositions: Iterable[CompositionInput],
    *,
    params: Mapping[str, Any] | None,
    seed: int | None,
    verbosity: int,
    run_id: str | None,
    clean: bool,
    output_dir: str | Path | None,
    calculator_for_global_optimization: Calculator | None,
    surface_config: SurfaceSystemConfig | None,
    system_type: SystemType | None,
    adsorbates: AdsorbatesInput | None,
) -> RunGOCampaignContext:
    st, resolved_surface = _open_system_preamble(
        context="run_go_campaign",
        system_type=system_type,
        surface_config=surface_config,
        go_params=params,
    )
    params_prep = _merge_adsorbate_context_into_params(
        params,
        surface_config=resolved_surface,
    )
    eff_seed = resolve_workflow_seed(seed_kw=seed, go_params=params)
    full_compositions, composition_adsorbate = _resolve_campaign_compositions(
        compositions,
        system_type=st,
        surface_config=resolved_surface,
        params=params_prep,
        adsorbates=adsorbates,
        context="run_go_campaign",
    )
    first_ads, _first_temp = composition_adsorbate[0]
    campaign_path_key = resolve_run_path_key(
        full_compositions[0],
        system_type=st,
        adsorbate_definition=first_ads,
        surface_config=resolved_surface,
        params=params_prep,
    )
    campaign_root_path = resolve_campaign_root_from_args(
        output_dir, path_key=campaign_path_key
    )
    return RunGOCampaignContext(
        compositions=full_compositions,
        system_type=st,
        params=params_prep,
        seed=eff_seed,
        run_id=run_id,
        clean=clean,
        output_dir=campaign_root_path if output_dir is not None else None,
        verbosity=verbosity,
        calculator_for_global_optimization=calculator_for_global_optimization,
        output_summary_dir=str(campaign_root_path),
        composition_adsorbate=composition_adsorbate,
        user_params=dict(params) if params is not None else None,
    )


def _prepare_ts_workflow_preamble(
    *,
    context: str,
    system_type: SystemType | None,
    surface_config: SurfaceSystemConfig | None,
    ts_params: Mapping[str, Any] | None,
    seed: int | None,
    verbosity: int = 1,
    go_params: Mapping[str, Any] | None = None,
    include_go: bool = False,
) -> _WorkflowPreamble:
    """Resolve and validate TS or GO+TS workflow preamble; callers own composition."""
    st, resolved_surface = _open_system_preamble(
        context=context,
        system_type=system_type,
        surface_config=surface_config,
        go_params=go_params if include_go else None,
        ts_params=ts_params,
    )
    go_mat = (
        _resolve_go_params(go_params, surface_config=resolved_surface)
        if include_go
        else None
    )
    ts_mat = _resolve_ts_params(
        ts_params,
        system_type=st,
        surface_config=resolved_surface,
        go_params=go_mat,
    )
    eff_seed = resolve_workflow_seed(seed_kw=seed, go_params=go_mat, ts_params=ts_mat)
    cluster_cfg = (
        _validate_go_ts_param_coherence(
            go_prepared=go_mat,
            ts_params=ts_mat,
            system_type=st,
            surface_config=resolved_surface,
            _surface_validated=True,
        )
        if go_mat is not None
        else None
    )
    ts_base = (
        initialize_ts_params(
            None,
            system_type=st,
            surface_config=resolved_surface,
            go_params=go_mat,
        )
        if verbosity > 0
        else None
    )
    ts_kwargs = coerce_ts_params_to_runner_kwargs(
        ts_mat, system_type=st, surface_config=resolved_surface
    )
    if not include_go:
        ts_kwargs.pop("system_type", None)
    return _WorkflowPreamble(
        system_type=st,
        resolved_surface=resolved_surface,
        ts_mat=ts_mat,
        ts_base=ts_base,
        seed=eff_seed,
        ts_kwargs=ts_kwargs,
        go_mat=go_mat if go_mat is not None else {},
        cluster_adsorbate_config=cluster_cfg,
    )


def _prepare_go_ts_preamble(
    *,
    context: str,
    system_type: SystemType | None,
    surface_config: SurfaceSystemConfig | None,
    go_params: Mapping[str, Any] | None,
    ts_params: Mapping[str, Any] | None,
    seed: int | None,
    verbosity: int = 1,
) -> _WorkflowPreamble:
    """Resolve and validate GO+TS params. Callers own adsorbate composition."""
    return _prepare_ts_workflow_preamble(
        context=context,
        system_type=system_type,
        surface_config=surface_config,
        go_params=go_params,
        ts_params=ts_params,
        seed=seed,
        verbosity=verbosity,
        include_go=True,
    )


def _prepare_ts_preamble(
    *,
    context: str,
    system_type: SystemType | None,
    surface_config: SurfaceSystemConfig | None,
    ts_params: Mapping[str, Any] | None,
    seed: int | None,
    verbosity: int = 1,
) -> _WorkflowPreamble:
    """Resolve and validate TS params. Callers own adsorbate composition."""
    return _prepare_ts_workflow_preamble(
        context=context,
        system_type=system_type,
        surface_config=surface_config,
        ts_params=ts_params,
        seed=seed,
        verbosity=verbosity,
        include_go=False,
    )


def _prepare_run_go_ts_context(
    composition: CompositionInput,
    *,
    go_params: Mapping[str, Any] | None,
    ts_params: Mapping[str, Any] | None,
    seed: int | None,
    verbosity: int,
    output_dir: str | Path | None,
    output_root: str | Path | None,
    output_stem: str | None,
    surface_config: SurfaceSystemConfig | None,
    system_type: SystemType | None,
    adsorbates: AdsorbatesInput | None,
) -> RunGOTSContext:
    context_name = "run_go_ts"
    prepared = _prepare_go_ts_preamble(
        context=context_name,
        system_type=system_type,
        surface_config=surface_config,
        go_params=go_params,
        ts_params=ts_params,
        seed=seed,
        verbosity=verbosity,
    )
    st = prepared.system_type
    resolved_surface = prepared.resolved_surface
    ads_def, ads_temp, comp = _resolve_adsorbate_composition_for_params(
        composition,
        system_type=st,
        surface_config=resolved_surface,
        params=prepared.go_mat,
        adsorbates=adsorbates,
        context=context_name,
    )
    go_local = _merge_adsorbate_context_into_params(
        prepared.go_mat,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=ads_temp,
    )
    out_path = _resolved_path(output_dir) or _default_go_ts_output_path(
        comp,
        go_params=prepared.go_mat,
        output_stem=output_stem,
        output_root=output_root,
        system_type=st,
        adsorbate_definition=ads_def,
        surface_config=resolved_surface,
    )
    return RunGOTSContext(
        composition=comp,
        system_type=st,
        go_params=go_local,
        ts_kwargs=prepared.ts_kwargs,
        seed=prepared.seed,
        verbosity=verbosity,
        output_dir=out_path,
        adsorbate_definition=ads_def,
        user_go_params=dict(go_params) if go_params is not None else None,
        ts_params=prepared.ts_mat,
        user_ts_params=dict(ts_params) if ts_params is not None else None,
        ts_base=prepared.ts_base,
        cluster_adsorbate_config=prepared.cluster_adsorbate_config,
    )


def _prepare_run_ts_search_context(
    composition: CompositionInput,
    *,
    ts_params: Mapping[str, Any] | None,
    output_dir: str | Path | None,
    searches_dir: str | Path | None,
    seed: int | None,
    verbosity: int,
    surface_config: SurfaceSystemConfig | None,
    system_type: SystemType | None,
    adsorbates: AdsorbatesInput | None,
) -> RunTSContext:
    context_name = "run_ts_search"
    prepared = _prepare_ts_preamble(
        context=context_name,
        system_type=system_type,
        surface_config=surface_config,
        ts_params=ts_params,
        seed=seed,
        verbosity=verbosity,
    )
    ads_def, _, comp = _resolve_adsorbate_composition_for_params(
        composition,
        system_type=prepared.system_type,
        surface_config=prepared.resolved_surface,
        params=prepared.ts_mat,
        adsorbates=adsorbates,
        context=context_name,
    )
    return RunTSContext(
        composition=comp,
        system_type=prepared.system_type,
        ts_params=prepared.ts_mat,
        ts_base=prepared.ts_base,
        ts_kwargs=prepared.ts_kwargs,
        seed=prepared.seed,
        verbosity=verbosity,
        output_dir=_resolved_path(output_dir),
        searches_dir=_resolved_path(searches_dir),
        adsorbate_definition=ads_def,
    )
