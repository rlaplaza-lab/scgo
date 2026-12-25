"""Transition-state (TS) and GO+TS pipeline runners.

Implements the GO->TS pipeline plumbing and the public ``run_go_ts`` /
``run_go_ts_campaign`` / ``run_ts_search`` / ``run_ts_campaign`` API.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

from scgo.metadata.run_dir import get_run_directories, get_run_id_from_dir
from scgo.runner_composition import CompositionInput
from scgo.runner_go import _run_go_trials
from scgo.runner_params import (
    _default_go_ts_output_path,
    _log_completion,
    _merge_adsorbate_context_into_params,
    _optimizer_write_timing_json_enabled,
    _prepare_go_ts_preamble,
    _prepare_run_go_ts_context,
    _prepare_run_ts_search_context,
    _prepare_ts_preamble,
    _resolve_campaign_compositions,
    _resolved_path,
    _run_campaign_loop,
    _runner_boundary,
    _validate_and_merge_cluster_adsorbate_config,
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
    resolve_connectivity_factor,
)
from scgo.ts_search import transition_state_run as _ts_run_mod
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import configure_logging, get_logger
from scgo.utils.output_paths import (
    calculator_slug_from_go_params,
    resolve_campaign_root_from_args,
    resolve_go_ts_pipeline_paths,
)
from scgo.utils.phase_logging import format_count_of
from scgo.utils.rng_helpers import derive_child_seed, ensure_rng
from scgo.utils.run_helpers import (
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


def _ts_search(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Indirection so monkeypatching either ``runner_ts._ts_search`` or ``transition_state_run.run_transition_state_search`` works."""
    return _ts_run_mod.run_transition_state_search(*args, **kwargs)


def _latest_run_timing_info(
    phase_dir: Path, root: Path
) -> tuple[str | None, str | None]:
    run_dirs = get_run_directories(str(phase_dir))
    if not run_dirs:
        return None, None
    rid = get_run_id_from_dir(run_dirs[-1])
    if not rid:
        return None, None
    timing_path = phase_dir / rid / "timing.json"
    relpath = os.path.relpath(timing_path, root) if timing_path.is_file() else None
    return rid, relpath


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
    _user_go_params: Mapping[str, Any] | None = None,
    _has_user_go_params: bool = False,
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
    effective_ads = adsorbate_definition or extract_adsorbate_definition_from_params(
        go_params
    )
    formula = resolve_run_formula(composition, surface_config=surface_cfg)
    path_key = resolve_run_path_key(
        composition,
        system_type=system_type,
        adsorbate_definition=effective_ads,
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
            adsorbate_definition=effective_ads,
            surface_config=surface_cfg,
        )
    )
    output_path.mkdir(parents=True, exist_ok=True)
    searches_dir, ts_results_dir = resolve_go_ts_pipeline_paths(output_path, path_key)

    if seed is not None:
        stage_rng = ensure_rng(seed)
        go_seed: int | None = derive_child_seed(stage_rng)
        ts_seed: int | None = derive_child_seed(stage_rng)
    else:
        go_seed = None
        ts_seed = None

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
            seed=go_seed,
            verbosity=verbosity,
            output_dir=str(searches_dir),
            calculator_for_global_optimization=calculator_for_global_optimization,
            _user_params=_user_go_params,
            _has_user_params=_has_user_go_params,
            _params_prepared=True,
        )
    finally:
        go_wall_s = perf_counter() - go_t0
        del calculator_for_global_optimization
        release_gpu_memory(logger=logger)

    minima_by_formula = {formula: minima_list}

    ts_cluster_cfg_raw = ts_kwargs.get("cluster_adsorbate_config")
    ts_kwargs_local, write_ts_json = strip_ts_runner_overrides(ts_kwargs)

    connectivity_factor_raw = ts_kwargs_local.pop("connectivity_factor", None)
    if connectivity_factor_raw is None:
        connectivity_factor_raw = go_params.get("connectivity_factor")
    surface_config_ts = ts_kwargs_local.get("surface_config")
    if isinstance(surface_config_ts, SurfaceSystemConfig):
        surface_cfg = surface_config_ts
    cluster_cfg = _validate_and_merge_cluster_adsorbate_config(
        go_params.get("cluster_adsorbate_config"),
        ts_cluster_cfg_raw,
    )
    connectivity_factor = resolve_connectivity_factor(
        connectivity_factor_raw,
        cluster_adsorbate_config=cluster_cfg,
        surface_config=surface_cfg,
    )

    log_ts_configuration(
        ts_kwargs,
        {**ts_kwargs_local, "connectivity_factor": connectivity_factor},
        verbosity=verbosity,
    )

    ts_results = _ts_search(
        composition,
        output_dir=output_path,
        seed=ts_seed,
        verbosity=verbosity,
        write_timing_json=write_ts_json,
        connectivity_factor=connectivity_factor,
        cluster_adsorbate_config=cluster_cfg,
        adsorbate_definition=effective_ads,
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
        current_go_run_id, go_timing_relpath = _latest_run_timing_info(
            searches_dir, output_path
        )
        current_ts_run_id, ts_timing_relpath = _latest_run_timing_info(
            ts_results_dir, output_path
        )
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
    with _runner_boundary(verbosity):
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
            _user_go_params=context.user_go_params,
            _has_user_go_params=True,
        )
        if log_summary:
            log_go_ts_summary(logger, summary, wall_time_s=perf_counter() - t0)
        return summary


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
    with _runner_boundary(verbosity):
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
        ts_kwargs = prepared.ts_kwargs
        rng = ensure_rng(prepared.seed)

        full_compositions, composition_adsorbate = _resolve_campaign_compositions(
            compositions,
            system_type=st,
            surface_config=resolved_surface,
            params=go_mat,
            adsorbates=adsorbates,
            context="run_go_ts_campaign",
        )
        campaign_root = resolve_campaign_root_from_args(
            output_dir,
            output_root=output_root,
            output_stem=output_stem or "go_ts_campaign",
            path_key=resolve_run_path_key(
                full_compositions[0],
                system_type=st,
                adsorbate_definition=composition_adsorbate[0][0],
                surface_config=resolved_surface,
                params=go_mat,
            ),
            calc_slug=calculator_slug_from_go_params(go_mat),
        )
        if output_dir is None and output_root is None:
            logger.info(
                "No output_dir provided; using default campaign root %s",
                campaign_root,
            )
        user_go_params_copy = dict(go_params) if go_params is not None else None
        pairs = list(zip(full_compositions, composition_adsorbate, strict=True))

        def _go_ts_local(
            ads_def: AdsorbateDefinition | None, ads_temp: Any
        ) -> dict[str, Any]:
            return _merge_adsorbate_context_into_params(
                go_mat,
                adsorbate_definition=ads_def,
                adsorbate_fragment_template=ads_temp,
            )

        def _key_fn(
            _i: int, pair: tuple[list[str], tuple[AdsorbateDefinition | None, Any]]
        ) -> str:
            comp, (ads_def, ads_temp) = pair
            return resolve_run_path_key(
                comp,
                system_type=st,
                adsorbate_definition=ads_def,
                surface_config=resolved_surface,
                params=_go_ts_local(ads_def, ads_temp),
            )

        def _step_fn(
            _i: int,
            pair: tuple[list[str], tuple[AdsorbateDefinition | None, Any]],
            path_key: str,
        ) -> dict[str, Any]:
            comp, (ads_def, ads_temp) = pair
            return _run_go_ts_pipeline(
                comp,
                st,
                go_params=_go_ts_local(ads_def, ads_temp),
                ts_kwargs=ts_kwargs,
                adsorbate_definition=ads_def,
                seed=derive_child_seed(rng),
                verbosity=verbosity,
                output_dir=campaign_root,
                timing_filename=f"{path_key}_{GO_TS_TIMING_JSON_FILENAME}",
                _user_go_params=user_go_params_copy,
                _has_user_go_params=True,
            )

        t0 = perf_counter()
        out: dict[str, dict[str, Any]] = _run_campaign_loop(
            pairs,
            key_fn=_key_fn,
            step_fn=_step_fn,
            empty_factory=dict,
            campaign_name="run_go_ts_campaign",
            verbosity=verbosity,
            campaign_logger=logger,
        )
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
    log_summary: bool = True,
) -> list[dict[str, Any]]:
    """Run transition-state search for one composition.

    ``output_dir`` is the campaign root. Minima are loaded from
    ``{path_key}_searches/`` (or from ``searches_dir`` when provided). TS
    artifacts are written to sibling ``{path_key}_ts_results/`` with
    ``run_*/pair_*/`` subdirectories. If ``output_dir`` points at an existing
    ``*_searches`` directory, its parent is treated as the campaign root.
    """
    with _runner_boundary(verbosity):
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
        )
        if context.ts_base is not None:
            log_ts_configuration(
                context.ts_params,
                context.ts_kwargs,
                verbosity=verbosity,
                user_params=ts_params,
                base=context.ts_base,
            )
        t0 = perf_counter()
        results = _ts_search(
            context.composition,
            output_dir=context.output_dir,
            searches_dir=context.searches_dir,
            seed=context.seed,
            verbosity=verbosity,
            adsorbate_definition=context.adsorbate_definition,
            system_type=context.system_type,
            **context.ts_kwargs,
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
    with _runner_boundary(verbosity):
        prepared = _prepare_ts_preamble(
            context="run_ts_campaign",
            system_type=system_type,
            surface_config=surface_config,
            ts_params=ts_params,
            seed=seed,
            verbosity=verbosity,
        )
        st = prepared.system_type
        resolved_surface = prepared.resolved_surface
        ts_mat = prepared.ts_mat
        ts_kwargs = prepared.ts_kwargs

        full_compositions, composition_adsorbate = _resolve_campaign_compositions(
            compositions,
            system_type=st,
            surface_config=resolved_surface,
            params=ts_mat,
            adsorbates=adsorbates,
            context="run_ts_campaign",
        )
        if prepared.ts_base is not None:
            log_ts_configuration(
                ts_mat,
                ts_kwargs,
                verbosity=verbosity,
                user_params=ts_params,
                base=prepared.ts_base,
            )
        # Forward per-composition TS searches directly with uniform recoverable
        # error isolation instead of re-entering ``_ts_campaign([comp])``.
        out_path = _resolved_path(output_dir)
        rng = ensure_rng(prepared.seed)
        pairs = list(zip(full_compositions, composition_adsorbate, strict=True))

        def _comp_ts_kwargs(comp_ads_def: AdsorbateDefinition | None) -> dict[str, Any]:
            return (
                {**ts_kwargs, "adsorbate_definition": comp_ads_def}
                if comp_ads_def is not None
                else ts_kwargs
            )

        def _key_fn(
            _i: int, pair: tuple[list[str], tuple[AdsorbateDefinition | None, Any]]
        ) -> str:
            comp, (comp_ads_def, _) = pair
            return resolve_run_path_key(
                comp,
                system_type=st,
                adsorbate_definition=comp_ads_def,
                surface_config=resolved_surface,
                params=_comp_ts_kwargs(comp_ads_def),
            )

        def _step_fn(
            _i: int,
            pair: tuple[list[str], tuple[AdsorbateDefinition | None, Any]],
            _key: str,
        ) -> list[dict[str, Any]]:
            comp, (comp_ads_def, _) = pair
            return _ts_search(
                comp,
                output_dir=out_path,
                seed=derive_child_seed(rng),
                verbosity=verbosity,
                system_type=st,
                **_comp_ts_kwargs(comp_ads_def),
            )

        t0 = perf_counter()
        campaign: dict[str, list[dict[str, Any]]] = _run_campaign_loop(
            pairs,
            key_fn=_key_fn,
            step_fn=_step_fn,
            empty_factory=list,
            campaign_name="run_ts_campaign",
            verbosity=verbosity,
            campaign_logger=logger,
        )
        if log_summary:
            total = sum(len(v) for v in campaign.values())
            ok = sum(
                1
                for rl in campaign.values()
                for r in rl
                if r.get("status") == "success"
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
