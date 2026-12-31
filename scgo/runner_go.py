"""Global-optimization (GO) trial and campaign runners.

Implements algorithm selection and the low-level GO execution used by the
public ``run_go`` / ``run_go_campaign`` API in :mod:`scgo.runner_api`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator

from scgo.exceptions import SCGOValidationError
from scgo.metadata.run_dir import ensure_run_id
from scgo.minima_search import run_trials
from scgo.runner_params import (
    _build_campaign_items,
    _resolve_go_params,
    _run_campaign_loop,
    resolve_workflow_seed,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    AdsorbateDefinition,
    SystemType,
    extract_adsorbate_definition_from_params,
    get_system_policy,
    resolve_search_mobile_composition,
    select_scgo_minima_algorithm,
)
from scgo.system_types.policy import validate_system_composition
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import (
    get_logger,
    log_info_v,
    log_warning_v,
)
from scgo.utils.output_paths import (
    formula_searches_dir,
    resolve_go_searches_dir,
    resolve_run_path_key,
)
from scgo.utils.parallel_workers import inherit_n_jobs
from scgo.utils.phase_logging import format_count_of, log_phase_header
from scgo.utils.rng_helpers import derive_child_seed, ensure_rng
from scgo.utils.run_helpers import (
    get_calculator_class,
    log_configuration,
    prepare_algorithm_kwargs,
    resolve_run_formula,
)

logger = get_logger(__name__)


def _run_go_trials(
    composition: list[str],
    system_type: SystemType,
    params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    output_dir: str | Path | None = None,
    calculator_for_global_optimization: Calculator | None = None,
    *,
    fail_fast: bool = False,
    _failed_keys: list[str] | None = None,
    _user_params: Mapping[str, Any] | None = None,
    _has_user_params: bool = False,
    _params_prepared: bool = False,
) -> list[tuple[float, Atoms]]:
    """Run global optimization for a composition; return unique minima sorted by energy."""
    policy = get_system_policy(system_type)
    validate_system_composition(composition, policy)

    user_params = (
        (dict(_user_params) if _user_params is not None else None)
        if _has_user_params
        else (dict(params) if params is not None else None)
    )
    params = (
        dict(params)
        if (_params_prepared and params is not None)
        else _resolve_go_params(params)
    )

    calculator_cls = (
        get_calculator_class(params["calculator"])
        if calculator_for_global_optimization is None
        else None
    )

    seed = resolve_workflow_seed(seed_kw=seed, go_params=params)
    if seed is not None:
        params["seed"] = seed

    rng = ensure_rng(seed)

    surface_cfg = params.get("surface_config")
    ads_def = extract_adsorbate_definition_from_params(params)
    search_comp = resolve_search_mobile_composition(
        system_type=system_type,
        composition=list(composition),
        surface_config=surface_cfg
        if isinstance(surface_cfg, SurfaceSystemConfig)
        else None,
        adsorbate_definition=ads_def,
    )
    n_atoms = len(search_comp)
    cluster_formula = resolve_run_formula(composition, surface_config=surface_cfg)
    path_key = resolve_run_path_key(composition, system_type=system_type, params=params)
    main_output_dir = str(resolve_go_searches_dir(output_dir, path_key))

    # Algorithm selection: simple optimization for 1-2 search-mobile atoms (plain
    # gas clusters only), Basin Hopping for 3 (Genetic Algorithm when adsorbates
    # are present), Genetic Algorithm otherwise
    chosen_go = select_scgo_minima_algorithm(n_atoms, system_type)
    if chosen_go == "simple":
        logger.info(
            "Selected simple optimization for %d-atom cluster (trivial structure)",
            n_atoms,
        )
    elif chosen_go == "bh":
        logger.info(
            "Selected Basin Hopping for %d search-mobile atoms (small system)", n_atoms
        )
    else:
        logger.info("Selected Genetic Algorithm for %d search-mobile atoms", n_atoms)

    # Extract algorithm-specific parameters without mutation (already validated
    # up front by _resolve_go_params).
    algo_params = params["optimizer_params"].get(chosen_go, {})

    # Get calculator kwargs if provided
    calculator_kwargs = params.get("calculator_kwargs", {})

    # Unified parameter preparation (resolves auto params, fitness strategy, diversity, etc.)
    global_optimizer_kwargs = prepare_algorithm_kwargs(
        algo_params=algo_params,
        params=params,
        composition=composition,
        chosen_go=chosen_go,
        system_type=system_type,
    )

    # Log the final configuration being used
    log_configuration(
        params=params,
        chosen_go=chosen_go,
        cluster_formula=cluster_formula,
        n_atoms=n_atoms,
        global_optimizer_kwargs=global_optimizer_kwargs,
        verbosity=verbosity,
        user_params=user_params,
        params_base=None,
    )

    owns_calculator = calculator_for_global_optimization is None
    resolved_calculator: Calculator | None = (
        calculator_cls(**calculator_kwargs)  # type: ignore[misc]
        if owns_calculator
        else calculator_for_global_optimization
    )

    try:
        final_unique_minima = run_trials(
            composition=composition,
            global_optimizer=chosen_go,
            global_optimizer_kwargs=global_optimizer_kwargs,
            output_dir=main_output_dir,
            calculator_for_global_optimization=resolved_calculator,
            validate_with_hessian=params["validate_with_hessian"],
            fmax_threshold=params["fmax_threshold"],
            check_hessian=params["check_hessian"],
            imag_freq_threshold=params["imag_freq_threshold"],
            validation_n_jobs=inherit_n_jobs(
                params.get("validation_n_jobs"), params.get("n_jobs")
            ),
            tag_final_minima=params["tag_final_minima"],
            rng=rng,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
            search_mobile_count=len(search_comp),
        )
    finally:
        # Drop strong reference before release_gpu_memory() triggers gc.collect().
        if owns_calculator:
            resolved_calculator = None
        release_gpu_memory(logger=logger)

    return final_unique_minima


def _run_go_campaign_compositions(
    compositions: Iterable[list[str]],
    system_type: SystemType,
    params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    run_id: str | None = None,
    clean: bool = False,
    output_dir: str | Path | None = None,
    calculator_for_global_optimization: Calculator | None = None,
    composition_adsorbate: Sequence[tuple[AdsorbateDefinition | None, Any]]
    | None = None,
    *,
    fail_fast: bool = False,
    _failed_keys: list[str] | None = None,
    _user_params: Mapping[str, Any] | None = None,
    _has_user_params: bool = False,
    _params_prepared: bool = False,
) -> dict[str, list[tuple[float, Atoms]]]:
    """Run global optimization for an iterable of compositions; map path key->minima."""
    compositions_list = list(compositions)
    if not compositions_list:
        raise SCGOValidationError("compositions iterable must not be empty")
    if composition_adsorbate is not None and len(composition_adsorbate) != len(
        compositions_list
    ):
        raise SCGOValidationError(
            "composition_adsorbate must be parallel to compositions "
            f"(got {len(composition_adsorbate)} vs {len(compositions_list)})."
        )

    raw_user_params = (
        (dict(_user_params) if _user_params is not None else None)
        if _has_user_params
        else (dict(params) if params is not None else None)
    )
    params = (
        dict(params)
        if (_params_prepared and params is not None)
        else _resolve_go_params(params)
    )

    # Generate run_id once at campaign start if not provided
    run_id = ensure_run_id(run_id, verbosity=verbosity, logger=logger)

    seed = resolve_workflow_seed(seed_kw=seed, go_params=params)

    # Convert seed to generator at API boundary
    rng = ensure_rng(seed)

    num_compositions = len(compositions_list)
    logger.info(
        "Starting global optimization campaign for %d compositions", num_compositions
    )

    policy = get_system_policy(system_type)
    surface_cfg = (
        params.get("surface_config")
        if isinstance(params.get("surface_config"), SurfaceSystemConfig)
        else None
    )
    campaign_items = _build_campaign_items(
        compositions_list,
        composition_adsorbate,
        system_type=system_type,
        surface_config=surface_cfg,
        base_params=params,
        campaign_name="run_go_campaign",
    )
    for comp, _ads_def, _trial_params, _path_key in campaign_items:
        validate_system_composition(comp, policy)

    # Create the calculator once after fast validation and reuse it across items.
    owns_calculator = calculator_for_global_optimization is None
    if owns_calculator:
        calculator_kwargs = params.get("calculator_kwargs", {})
        calculator_for_global_optimization = get_calculator_class(params["calculator"])(
            **calculator_kwargs,
        )
    campaign_parent = (
        Path(output_dir).expanduser().resolve() if output_dir is not None else None
    )

    def _step_fn(
        idx: int,
        item: tuple[list[str], AdsorbateDefinition | None, dict[str, Any], str],
        path_key: str,
    ) -> list[tuple[float, Atoms]]:
        composition, _ads_def, trial_params, _ = item
        comp_seed = derive_child_seed(rng)
        log_phase_header(
            logger,
            f"Running minima search for {path_key} "
            f"({format_count_of(idx + 1, num_compositions, after='compositions')}, "
            f"seed={comp_seed})",
            verbosity=verbosity,
        )
        trial_output_dir = (
            formula_searches_dir(campaign_parent, path_key)
            if campaign_parent is not None
            else None
        )
        trial_output_dir_str = (
            str(trial_output_dir) if trial_output_dir is not None else None
        )
        results = _run_go_trials(
            composition,
            system_type,
            {**trial_params, "seed": comp_seed},
            seed=comp_seed,
            verbosity=verbosity,
            run_id=run_id,
            clean=clean,
            output_dir=trial_output_dir_str,
            calculator_for_global_optimization=calculator_for_global_optimization,
            _user_params=raw_user_params,
            _has_user_params=True,
            _params_prepared=True,
        )
        if not results:
            log_warning_v(
                logger,
                "No minima found for %s (results empty)",
                path_key,
                verbosity=verbosity,
                min_verbosity=1,
            )
        log_info_v(logger, "Finished processing %s", path_key, verbosity=verbosity)
        log_info_v(
            logger,
            "  Returned %d final minima for %s",
            len(results),
            path_key,
            verbosity=verbosity,
        )
        return results

    def _error_detail_fn(
        _idx: int,
        item: tuple[list[str], AdsorbateDefinition | None, dict[str, Any], str],
        path_key: str,
        exc: Exception,
    ) -> str:
        composition, _ads_def, trial_params, _ = item
        formula_str = resolve_run_formula(
            composition,
            surface_config=trial_params.get("surface_config")
            if isinstance(trial_params.get("surface_config"), SurfaceSystemConfig)
            else None,
        )
        trial_output_dir = (
            formula_searches_dir(campaign_parent, path_key)
            if campaign_parent is not None
            else None
        )
        if trial_output_dir:
            if os.path.exists(trial_output_dir):
                try:
                    out_dir_detail = f"contents={os.listdir(trial_output_dir)!r}"
                except OSError:
                    out_dir_detail = "exists but cannot list contents"
            else:
                out_dir_detail = "does not exist"
            return (
                f"Failed to process {path_key} ({formula_str}): {exc} | "
                f"Working directory: {os.getcwd()} | "
                f"Output directory: {trial_output_dir} ({out_dir_detail})"
            )
        return (
            f"Failed to process {path_key} ({formula_str}): {exc} | "
            f"Working directory: {os.getcwd()}"
        )

    try:
        all_results: dict[str, list[tuple[float, Atoms]]] = _run_campaign_loop(
            campaign_items,
            key_fn=lambda _i, item: item[3],
            step_fn=_step_fn,
            empty_factory=list,
            campaign_name="run_go_campaign",
            verbosity=verbosity,
            campaign_logger=logger,
            error_detail_fn=_error_detail_fn,
            fail_fast=fail_fast,
            failed_keys=_failed_keys,
        )
    finally:
        # Drop local/closure reference before release_gpu_memory() triggers gc.collect().
        if owns_calculator:
            calculator_for_global_optimization = None
        release_gpu_memory(logger=logger)

    return all_results
