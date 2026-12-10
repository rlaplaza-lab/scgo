"""Transition-state (TS) and GO+TS pipeline runners.

Implements the GO->TS pipeline plumbing and the public ``run_go_ts`` /
``run_go_ts_campaign`` / ``run_ts_search`` / ``run_ts_campaign`` API.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.exceptions import SCGOValidationError
from scgo.metadata.run_dir import get_run_directories, get_run_id_from_dir
from scgo.runner_composition import CompositionInput, _as_composition_list
from scgo.runner_go import _run_go_trials
from scgo.runner_params import (
    RunGOTSContext,
    _connectivity_for_adsorbate_inputs,
    _default_go_ts_output_path,
    _log_completion,
    _log_validation_error,
    _merge_adsorbate_context_into_params,
    _optimizer_write_timing_json_enabled,
    _prepare_go_ts_preamble,
    _prepare_run_go_ts_context,
    _prepare_run_ts_search_context,
    _prepare_ts_preamble,
    _resolved_path,
    format_completion_details,
    resolve_run_path_key,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbatesInput,
    SystemType,
    extract_adsorbate_definition_from_params,
    get_system_policy,
    resolve_adsorbate_run_composition,
    resolve_connectivity_factor,
)
from scgo.ts_search.transition_state_run import (
    run_transition_state_campaign as _ts_campaign,
)
from scgo.ts_search.transition_state_run import (
    run_transition_state_search as _ts_search,
)
from scgo.utils.logging import configure_logging, get_logger
from scgo.utils.messages import NO_OUTPUT_DIR_CAMPAIGN_ROOT
from scgo.utils.output_paths import (
    calculator_slug_from_go_params,
    resolve_campaign_root_from_args,
    resolve_go_ts_pipeline_paths,
)
from scgo.utils.phase_logging import format_count_of
from scgo.utils.rng_helpers import ensure_rng
from scgo.utils.run_helpers import (
    cleanup_torch_cuda,
    get_calculator_class,
    log_ts_configuration,
    resolve_run_formula,
    strip_ts_runner_overrides,
)
from scgo.utils.timing_report import (
    GO_TS_TIMING_JSON_FILENAME,
    build_timing_payload,
    log_timing_summary,
    sum_neb_seconds_from_ts_results,
    write_timing_file,
)
from scgo.utils.validation import validate_composition

logger = get_logger(__name__)


def _run_go_ts_pipeline(
    composition: list[str],
    system_type: SystemType,
    *,
    go_params: dict[str, Any],
    ts_kwargs: dict[str, Any],
    adsorbate_definition: AdsorbateDefinition | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    output_dir: str | Path | None = None,
    timing_filename: str = GO_TS_TIMING_JSON_FILENAME,
) -> dict[str, Any]:
    """Run global optimization then transition-state search; return a compact run summary.

    ``go_params`` is the same global-optimization dict as ``run_go`` / ``run_go_ts``'s
    ``go_params=``. Minima and TS artifacts are sibling ``{path_key}_searches/`` and
    ``{path_key}_ts_results/`` directories under ``output_path`` (see
    :mod:`scgo.utils.output_paths`).
    ``adsorbate_definition`` (when provided) is forwarded to TS search so endpoint
    alignment can use explicit core/adsorbate block sizes.
    For high-level entry points see :mod:`scgo.runner_api`.
    """
    configure_logging(verbosity)

    policy = get_system_policy(system_type)
    allow_empty_comp = policy.slab_is_search_target and not policy.has_adsorbate
    validate_composition(composition, allow_empty=allow_empty_comp, allow_tuple=False)

    surface_cfg = (
        go_params.get("surface_config")
        if isinstance(go_params.get("surface_config"), SurfaceSystemConfig)
        else None
    )
    formula = resolve_run_formula(composition, surface_config=surface_cfg)
    path_key = resolve_run_path_key(
        composition,
        system_type=system_type,
        adsorbate_definition=extract_adsorbate_definition_from_params(go_params),
        surface_config=surface_cfg,
        params=go_params,
    )
    output_path = (
        resolve_campaign_root_from_args(output_dir, path_key=path_key)
        if output_dir is not None
        else _default_go_ts_output_path(
            composition,
            go_params=go_params,
            output_stem=path_key,
            output_root=None,
            system_type=system_type,
            adsorbate_definition=extract_adsorbate_definition_from_params(go_params),
            surface_config=surface_cfg,
        )
    )
    output_path.mkdir(parents=True, exist_ok=True)
    searches_dir, ts_results_dir = resolve_go_ts_pipeline_paths(output_path, path_key)

    pipeline_t0 = perf_counter()
    calculator_name = go_params["calculator"]
    calculator_kwargs = go_params.get("calculator_kwargs", {})
    calc_cls = get_calculator_class(calculator_name)
    calculator_for_global_optimization = calc_cls(
        **calculator_kwargs,
    )
    go_t0 = perf_counter()
    try:
        minima_list = _run_go_trials(
            composition,
            system_type,
            params=go_params,
            seed=seed,
            verbosity=verbosity,
            output_dir=str(searches_dir),
            calculator_for_global_optimization=calculator_for_global_optimization,
        )
    finally:
        go_wall_s = perf_counter() - go_t0
        del calculator_for_global_optimization
        cleanup_torch_cuda(logger=logger)

    minima_by_formula = {formula: minima_list}

    ts_cluster_cfg_raw = ts_kwargs.get("cluster_adsorbate_config")
    ts_kwargs_local, write_ts_json = strip_ts_runner_overrides(ts_kwargs)

    connectivity_factor_raw = ts_kwargs_local.pop("connectivity_factor", None)
    surface_config_ts = ts_kwargs_local.get("surface_config")
    surface_cfg = (
        surface_config_ts
        if isinstance(surface_config_ts, SurfaceSystemConfig)
        else None
    )
    go_cluster_cfg_raw = go_params.get("cluster_adsorbate_config")
    go_cluster_cfg = (
        go_cluster_cfg_raw
        if isinstance(go_cluster_cfg_raw, ClusterAdsorbateConfig)
        else None
    )
    ts_cluster_cfg = (
        ts_cluster_cfg_raw
        if isinstance(ts_cluster_cfg_raw, ClusterAdsorbateConfig)
        else None
    )
    if (
        go_cluster_cfg is not None
        and ts_cluster_cfg is not None
        and go_cluster_cfg != ts_cluster_cfg
    ):
        raise SCGOValidationError(
            "go_params['cluster_adsorbate_config'] and "
            "ts_params['cluster_adsorbate_config'] must match when both are set."
        )
    cluster_cfg = go_cluster_cfg if go_cluster_cfg is not None else ts_cluster_cfg
    connectivity_factor = resolve_connectivity_factor(
        connectivity_factor_raw,
        cluster_adsorbate_config=cluster_cfg,
        surface_config=surface_cfg,
    )

    ts_results = _ts_search(
        composition,
        output_dir=output_path,
        seed=seed,
        verbosity=verbosity,
        write_timing_json=write_ts_json,
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_cfg,
        adsorbate_definition=adsorbate_definition,
        system_type=system_type,
        **ts_kwargs_local,
    )
    ts_success = sum(1 for result in ts_results if result.get("status") == "success")

    ts_neb = sum_neb_seconds_from_ts_results(ts_results)
    elapsed_s = perf_counter() - pipeline_t0
    go_ts_timings: dict[str, Any] = {
        "kind": "go_ts",
        "total_wall_s": elapsed_s,
        "go_phase_s": go_wall_s,
        "ts_neb_sum_s": ts_neb,
        "cpu_non_relax_s": max(0.0, elapsed_s - go_wall_s - ts_neb),
    }
    log_timing_summary(logger, "go_ts", go_ts_timings, verbosity=verbosity)
    write_go_json = _optimizer_write_timing_json_enabled(go_params)
    if write_ts_json or write_go_json:
        go_run_dirs = get_run_directories(str(searches_dir))
        ts_run_dirs = get_run_directories(str(ts_results_dir))
        current_go_run_id = (
            get_run_id_from_dir(go_run_dirs[-1]) if go_run_dirs else None
        )
        current_ts_run_id = (
            get_run_id_from_dir(ts_run_dirs[-1]) if ts_run_dirs else None
        )
        go_timing_relpath = None
        if current_go_run_id:
            go_timing_path = searches_dir / current_go_run_id / "timing.json"
            if go_timing_path.is_file():
                go_timing_relpath = os.path.relpath(go_timing_path, output_path)
        ts_timing_relpath = None
        if current_ts_run_id:
            ts_timing_path = ts_results_dir / current_ts_run_id / "timing.json"
            if ts_timing_path.is_file():
                ts_timing_relpath = os.path.relpath(ts_timing_path, output_path)
        write_timing_file(
            str(output_path),
            build_timing_payload(
                backend="go_ts",
                timings_s=go_ts_timings,
                extra={
                    "formula": formula,
                    "counters": {
                        "ts_success": ts_success,
                        "ts_total": len(ts_results),
                    },
                    "current_go_run_id": current_go_run_id,
                    "current_ts_run_id": current_ts_run_id,
                    "go_run_timing_relpath": go_timing_relpath,
                    "ts_run_timing_relpath": ts_timing_relpath,
                },
            ),
            filename=timing_filename,
        )
    logger.debug(
        "Completed GO->TS pipeline for %s: %s succeeded, wall_time=%.2f s",
        formula,
        format_count_of(ts_success, len(ts_results), after="NEBs"),
        elapsed_s,
    )
    return {
        "formula": formula,
        "output_dir": output_path,
        "searches_dir": searches_dir,
        "ts_results_dir": ts_results_dir,
        "minima_by_formula": minima_by_formula,
        "ts_results": ts_results,
        "ts_success_count": ts_success,
        "ts_total_count": len(ts_results),
        "wall_time_s": elapsed_s,
        "timings_s": go_ts_timings,
    }


def run_go_ts(
    composition: CompositionInput,
    *,
    go_params: Mapping[str, Any] | None = None,
    ts_params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    output_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    output_stem: str | None = None,
    surface_config: SurfaceSystemConfig | None = None,
    system_type: SystemType | None = None,
    adsorbates: AdsorbatesInput | None = None,
    log_summary: bool = True,
) -> dict[str, Any]:
    """Run global optimization then transition-state search for one composition."""
    from scgo import configure

    configure()
    configure_logging(verbosity)
    try:
        context = _prepare_run_go_ts_context(
            composition,
            go_params=go_params,
            ts_params=ts_params,
            seed=seed,
            verbosity=verbosity,
            output_dir=output_dir,
            output_root=output_root,
            output_stem=output_stem,
            surface_config=surface_config,
            system_type=system_type,
            adsorbates=adsorbates,
        )
        t0 = perf_counter()
        summary = _run_go_ts_pipeline(
            context.composition,
            context.system_type,
            go_params=context.go_params,
            ts_kwargs=context.ts_kwargs,
            adsorbate_definition=context.adsorbate_definition,
            seed=context.seed,
            verbosity=context.verbosity,
            output_dir=context.output_dir,
        )
        if log_summary:
            log_go_ts_summary(logger, summary, wall_time_s=perf_counter() - t0)
        return summary
    except SCGOValidationError as exc:
        _log_validation_error(exc)
        raise


def run_go_ts_campaign(
    compositions: Iterable[CompositionInput],
    *,
    go_params: Mapping[str, Any] | None = None,
    ts_params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    output_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    output_stem: str | None = None,
    surface_config: SurfaceSystemConfig | None = None,
    system_type: SystemType | None = None,
    adsorbates: AdsorbatesInput | None = None,
    log_summary: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run GO+TS for multiple compositions.

    Each composition gets a reproducible sub-seed derived from ``seed`` /
    resolved workflow seed (same pattern as ``run_go_campaign``).
    """
    from scgo import configure

    configure()
    configure_logging(verbosity)
    try:
        prepared = _prepare_go_ts_preamble(
            context="run_go_ts_campaign",
            system_type=system_type,
            surface_config=surface_config,
            go_params=go_params,
            ts_params=ts_params,
            seed=seed,
        )
        st = prepared.system_type
        resolved_surface = prepared.resolved_surface
        go_mat = prepared.go_mat
        go_prep = prepared.go_prep
        ts_kwargs = prepared.ts_kwargs
        rng = ensure_rng(prepared.seed)

        full_compositions: list[list[str]] = []
        composition_adsorbate: list = []
        ads_def, ads_temp = None, None
        preset_ads = (
            extract_adsorbate_definition_from_params(go_mat)
            if adsorbates is None
            else None
        )
        allow_empty = get_system_policy(st).slab_is_search_target
        for core_comp in _as_composition_list(compositions, allow_empty=allow_empty):
            ads_def, ads_temp, full_comp = resolve_adsorbate_run_composition(
                system_type=st,
                composition=core_comp,
                adsorbates=adsorbates,
                preset_adsorbate_definition=preset_ads,
                context="run_go_ts_campaign",
                connectivity_factor=_connectivity_for_adsorbate_inputs(
                    go_prep, resolved_surface
                ),
            )
            full_compositions.append(full_comp)
            composition_adsorbate.append((ads_def, ads_temp))
    except SCGOValidationError as exc:
        _log_validation_error(exc)
        raise

    campaign_root = resolve_campaign_root_from_args(
        output_dir,
        output_root=output_root,
        output_stem=output_stem or "go_ts_campaign",
        path_key=resolve_run_path_key(
            full_compositions[0],
            system_type=st,
            adsorbate_definition=composition_adsorbate[0][0],
            surface_config=resolved_surface,
            params=go_prep,
        ),
        calc_slug=calculator_slug_from_go_params(go_mat),
    )
    if output_dir is None and output_root is None:
        logger.info(NO_OUTPUT_DIR_CAMPAIGN_ROOT, campaign_root)
    out: dict[str, dict[str, Any]] = {}
    t0 = perf_counter()
    try:
        for comp, (ads_def, ads_temp) in zip(
            full_compositions, composition_adsorbate, strict=True
        ):
            go_local = _merge_adsorbate_context_into_params(
                go_prep,
                adsorbate_definition=ads_def,
                adsorbate_fragment_template=ads_temp,
            )
            path_key = resolve_run_path_key(
                comp,
                system_type=st,
                adsorbate_definition=ads_def,
                surface_config=resolved_surface,
                params=go_local,
            )
            comp_seed = int(rng.integers(0, 2**63 - 1))
            context = RunGOTSContext(
                composition=comp,
                system_type=st,
                go_params=go_local,
                ts_kwargs=ts_kwargs,
                seed=comp_seed,
                verbosity=verbosity,
                # Sibling layout, same as ``run_go_ts``: the campaign root is shared
                # and each composition gets ``{root}/{path_key}_searches`` +
                # ``{root}/{path_key}_ts_results``.
                output_dir=campaign_root,
                adsorbate_definition=ads_def,
            )
            out[path_key] = _run_go_ts_pipeline(
                context.composition,
                context.system_type,
                go_params=context.go_params,
                ts_kwargs=context.ts_kwargs,
                adsorbate_definition=context.adsorbate_definition,
                seed=context.seed,
                verbosity=context.verbosity,
                output_dir=context.output_dir,
                timing_filename=f"{path_key}_{GO_TS_TIMING_JSON_FILENAME}",
            )
    except SCGOValidationError as exc:
        _log_validation_error(exc)
        raise
    if log_summary:
        total = sum(int(s.get("ts_total_count") or 0) for s in out.values())
        ok = sum(int(s.get("ts_success_count") or 0) for s in out.values())
        _log_completion(
            "run_go_ts_campaign",
            elapsed_s=perf_counter() - t0,
            details=format_completion_details(
                compositions=len(out),
                successful_nebs=(ok, total),
                output_dir=campaign_root,
            ),
        )
    return out


def run_ts_search(
    composition: CompositionInput,
    *,
    ts_params: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    searches_dir: str | Path | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    surface_config: SurfaceSystemConfig | None = None,
    system_type: SystemType | None = None,
    adsorbates: AdsorbatesInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    log_summary: bool = True,
) -> list[dict[str, Any]]:
    """Run transition-state search for one composition.

    ``output_dir`` is the campaign root. Minima are loaded from
    ``{path_key}_searches/`` (or from ``searches_dir`` when provided). TS
    artifacts are written to sibling ``{path_key}_ts_results/`` with
    ``run_*/pair_*/`` subdirectories. If ``output_dir`` points at an existing
    ``*_searches`` directory, its parent is treated as the campaign root.
    """
    from scgo import configure

    configure()
    try:
        configure_logging(verbosity)
        if cluster_adsorbate_config is not None:
            warnings.warn(
                "run_ts_search(cluster_adsorbate_config=...) is deprecated; "
                "set ts_params['cluster_adsorbate_config'] instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        context = _prepare_run_ts_search_context(
            composition,
            ts_params=ts_params,
            output_dir=output_dir,
            searches_dir=searches_dir,
            seed=seed,
            verbosity=verbosity,
            surface_config=surface_config,
            system_type=system_type,
            adsorbates=adsorbates,
            cluster_adsorbate_config=cluster_adsorbate_config,
        )
    except SCGOValidationError as exc:
        _log_validation_error(exc)
        raise
    log_ts_configuration(
        context.ts_params,
        context.ts_kwargs,
        verbosity=verbosity,
        user_params=ts_params,
        base=context.ts_base,
    )
    t0 = perf_counter()
    # Prefer ts_params value; deprecated run-level kwarg overrides when set.
    ts_kwargs = dict(context.ts_kwargs)
    ts_cac = ts_kwargs.pop("cluster_adsorbate_config", None)
    if cluster_adsorbate_config is None:
        cluster_adsorbate_config = ts_cac
    results = _ts_search(
        context.composition,
        output_dir=context.output_dir,
        searches_dir=context.searches_dir,
        seed=context.seed,
        verbosity=verbosity,
        adsorbate_definition=context.adsorbate_definition,
        system_type=context.system_type,
        cluster_adsorbate_config=cluster_adsorbate_config,
        **ts_kwargs,
    )
    if log_summary:
        ok = sum(1 for r in results if r.get("status") == "success")
        _log_completion(
            "run_ts_search",
            elapsed_s=perf_counter() - t0,
            details=format_completion_details(
                successful_nebs=(ok, len(results)),
                output_dir=context.output_dir,
            ),
        )
    return results


def run_ts_campaign(
    compositions: Iterable[CompositionInput],
    *,
    ts_params: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    surface_config: SurfaceSystemConfig | None = None,
    system_type: SystemType | None = None,
    adsorbates: AdsorbatesInput | None = None,
    log_summary: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Run transition-state search across multiple compositions in sequence.

    ``output_dir`` is the shared campaign root. For each composition, minima are
    loaded from ``{output_dir}/{path_key}_searches/`` (or under the current
    working directory when ``output_dir`` is ``None``) and transition-state
    artifacts are written to sibling ``{path_key}_ts_results/`` directories.

    Args:
        compositions: Iterable of compositions (formula strings, symbol lists,
            or ``Atoms`` templates).
        ts_params: Transition-state search parameter dictionary (built from or
            merged onto :func:`~scgo.param_presets.get_ts_search_params`).
        output_dir: Campaign root directory containing ``*_searches`` and
            receiving ``*_ts_results``.
        seed: Optional random seed unified with ``ts_params['seed']``.
        verbosity: Logging verbosity level (``0``..``3``).
        surface_config: Slab configuration for surface system types.
        system_type: Explicit system type governing pairing and NEB policy.
        adsorbates: Optional adsorbate fragment(s) attached to each core
            composition for adsorbate system types.
        log_summary: If ``True``, log overall NEB completion counts and elapsed
            wall time.

    Returns:
        Mapping from resolved ``path_key`` to the list of per-pair NEB result
        dictionaries for that composition.

    Raises:
        SCGOValidationError: If ``verbosity``, ``system_type``, ``ts_params``,
            ``surface_config``, ``compositions``, or ``adsorbates`` are invalid.
    """
    from scgo import configure

    configure()
    try:
        configure_logging(verbosity)
        prepared = _prepare_ts_preamble(
            context="run_ts_campaign",
            system_type=system_type,
            surface_config=surface_config,
            ts_params=ts_params,
            seed=seed,
        )
        st = prepared.system_type
        resolved_surface = prepared.resolved_surface
        ts_mat = prepared.ts_mat
        ts_kwargs = prepared.ts_kwargs

        resolved_compositions: list[tuple[list[str], AdsorbateDefinition | None]] = []
        preset_ads = (
            extract_adsorbate_definition_from_params(ts_mat)
            if adsorbates is None
            else None
        )
        allow_empty = get_system_policy(st).slab_is_search_target
        for core in _as_composition_list(compositions, allow_empty=allow_empty):
            ads_def, _, full = resolve_adsorbate_run_composition(
                system_type=st,
                composition=core,
                adsorbates=adsorbates,
                preset_adsorbate_definition=preset_ads,
                context="run_ts_campaign",
                connectivity_factor=_connectivity_for_adsorbate_inputs(
                    ts_mat, resolved_surface
                ),
            )
            resolved_compositions.append((full, ads_def))
    except SCGOValidationError as exc:
        _log_validation_error(exc)
        raise

    log_ts_configuration(
        ts_mat,
        ts_kwargs,
        verbosity=verbosity,
        user_params=ts_params,
        base=prepared.ts_base,
    )
    # ``params`` (calculator name/kwargs) is a named argument of the campaign
    # runner, which forwards it to ``run_transition_state_search`` alongside
    # ``**ts_kwargs``; pop it after logging so ``log_ts_configuration`` sees it.
    ts_calc_params = ts_kwargs.pop("params", None)
    ts_kwargs.pop("adsorbate_definition", None)

    out_path = _resolved_path(output_dir)
    t0 = perf_counter()
    campaign: dict[str, list[dict[str, Any]]] = {}
    for comp, comp_ads_def in resolved_compositions:
        comp_ts_kwargs = (
            {**ts_kwargs, "adsorbate_definition": comp_ads_def}
            if comp_ads_def is not None
            else ts_kwargs
        )
        campaign.update(
            _ts_campaign(
                [comp],
                st,
                output_dir=out_path,
                params=ts_calc_params,
                seed=prepared.seed,
                verbosity=verbosity,
                ts_kwargs=comp_ts_kwargs,
            )
        )
    if log_summary:
        total = sum(len(v) for v in campaign.values())
        ok = sum(
            1 for rl in campaign.values() for r in rl if r.get("status") == "success"
        )
        _log_completion(
            "run_ts_campaign",
            elapsed_s=perf_counter() - t0,
            details=format_completion_details(
                compositions=len(campaign),
                successful_nebs=(ok, total),
                output_dir=out_path,
            ),
        )
    return campaign


def log_go_ts_summary(
    logger: Any,
    summary: dict[str, Any],
    *,
    wall_time_s: float | None = None,
) -> None:
    """Log NEB success counts from a ``run_go_ts*`` summary dict."""
    ts_results = summary.get("ts_results") or []
    ok = sum(1 for r in ts_results if r.get("status") == "success")
    logger.info(
        "%s succeeded",
        format_count_of(ok, len(ts_results), after="NEBs"),
    )
    if wall_time_s is not None:
        logger.info("Total wall time: %.2f s", wall_time_s)
