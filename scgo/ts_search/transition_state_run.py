"""Transition-state orchestration for NEB-based searches.

This module is the implementation layer behind ``scgo.runner_api`` TS helpers.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np

from scgo import pair_selection_defaults as _psd
from scgo.algorithms.partition_metadata import resolve_neb_mobile_dims
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_NEB_TANGENT_METHOD,
    HESSIAN_MAX_MOBILE,
    is_auto_sentinel,
)
from scgo.database.discovery import list_discovered_db_paths_with_run
from scgo.exceptions import (
    CAMPAIGN_RECOVERABLE_ERRORS,
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.metadata.run_dir import ensure_run_id, save_run_dir_record
from scgo.param_presets import (
    default_energy_gap_threshold,
)
from scgo.surface.config import SurfaceSystemConfig, full_adsorbate_slab_composition
from scgo.surface.constraints import (
    surface_slab_constraint_summary,
)
from scgo.system_types import (
    AdsorbateDefinition,
    ClusterAdsorbateTargetMode,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    effective_cluster_adsorbate_target_mode,
    extract_adsorbate_definition_from_params,
    get_system_policy,
    resolve_connectivity_factor,
    uses_surface,
    validate_cluster_adsorbate_targeting,
    validate_minimum_structure,
    validate_system_type_settings,
)
from scgo.system_types.dedup_geometry import (
    ResolvedUniquenessGeometry,
    resolve_uniqueness_geometry,
)
from scgo.utils.comparators import (
    get_shared_mobile_atom_indices,
)
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.geometry_math import effective_mic_pbc, find_mic_fast
from scgo.utils.helpers import (
    filter_unique_minima,
    get_cluster_formula,
    resolve_energy_tolerance,
)
from scgo.utils.logging import (
    configure_logging,
    get_logger,
    log_debug_v,
    log_info_v,
)
from scgo.utils.output_paths import (
    _resolve_child_under,
    check_unique_campaign_keys,
    resolve_run_path_key,
    resolve_ts_campaign_paths,
)
from scgo.utils.phase_logging import format_count_of, log_neb_search_summaries
from scgo.utils.rng_helpers import ensure_rng
from scgo.utils.run_helpers import get_calculator_class
from scgo.utils.timing_report import (
    build_timing_payload,
    log_timing_summary,
    sum_neb_seconds_from_ts_results,
    write_timing_file,
)
from scgo.utils.torchsim_policy import resolve_ts_torchsim_flags
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
    calculator_identity_from_params,
    resolve_hessian_max_mobile,
    resolve_ts_neb_knobs,
)
from scgo.utils.validation import validate_composition

from .neb_checkpoint import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    UnexpectedPairErrorTracker,
    _detach_calc,
    _detach_result_calculators,
    _resolve_saddle_gate_opts,
    _Unset,
    _validate_safe_id,
    resume_completed_pair,
    save_neb_result,
)
from .neb_execution import PairExecutionSession, validate_prescreened_band_energy
from .neb_interpolation import (
    band_uses_mic,
    build_ts_torchsim_relaxer,
    build_validated_neb_band_from_cfg,
    evaluate_bands_single_point,
    idpp_band_optimization_priority,
    interpolate_path,
    mobile_chemical_symbols,
    resolve_neb_band_params,
    support_reference_symbols,
    validate_initial_neb_energy_profile,
    validate_initial_neb_path,
)
from .parallel_neb import run_parallel_neb_search
from .transition_state import find_transition_state
from .transition_state_io import (
    collect_ts_candidates_for_db,
    load_minima_by_composition,
    resolve_ts_pair_select_cap,
    save_transition_state_results,
    select_structure_pairs,
    write_final_unique_ts,
)
from .ts_network import (
    save_ts_network_metadata,
    tag_unique_ts_in_databases,
)

logger = get_logger(__name__)

__all__ = [
    "run_transition_state_campaign",
    "run_transition_state_search",
]


def _screen_pairs_by_geometry(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    *,
    neb_cfg: NebRunConfig,
    rng: Any,
    logger: Any,
    verbosity: int = 1,
    relaxer: Any | None = None,
    calculator: Any | None = None,
    stop_at: int | None = None,
    stage_label: str = "IDPP geometry screen",
) -> list[tuple[int, int, list[Any]]]:
    """Validate candidate pairs through endpoint prep + IDPP interpolation."""
    valid_pairs: list[tuple[int, int, list[Any]]] = []
    geom_tracker = UnexpectedPairErrorTracker()
    for i, j in pairs:
        try:
            images = build_validated_neb_band_from_cfg(
                minima[i][1],
                minima[j][1],
                neb_cfg,
                rng=rng,
                verbosity=verbosity,
                relaxer=relaxer,
                calculator=calculator,
                interpolate_fn=interpolate_path,
                validate_path_fn=validate_initial_neb_path,
            )
        except SCGOValidationError as exc:
            logger.debug(
                "Pair %s_%s dropped during %s: %s",
                i,
                j,
                stage_label,
                exc,
            )
            continue
        except _UNEXPECTED_PAIR_ERRORS as exc:
            geom_tracker.record(exc)
            logger.error(
                "Unexpected error for pair %s_%s during %s: %s: %s",
                i,
                j,
                stage_label,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=logger)
            continue
        valid_pairs.append((i, j, images))
        if stop_at is not None and len(valid_pairs) >= int(stop_at):
            break

    geom_tracker.raise_if_all_failed(
        len(valid_pairs) + geom_tracker.count,
        label=stage_label,
    )
    return valid_pairs


def _reposition_hop_bucket(
    band_imgs: list[Any],
    *,
    neb_cfg: NebRunConfig,
    eff_target: str,
    n_s: int,
    n_c: int,
    n_a: int,
) -> int:
    """Return 0 for in-range adsorbate hops, 1 for out-of-range hops.

    For ``surface_adsorbate``, in-range means within ``[min, max] * d_ref``
    (sub-threshold tiny hops and long hops both return 1). For other modes,
    in-range means ``centroid_hop <= cap``.
    """
    is_reposition = eff_target == "adsorbate_repositioning"
    is_surf_ads = neb_cfg.system_type == "surface_adsorbate"
    is_cluster_ads_any = eff_target == "any" and n_c > 0 and n_a > 0
    if not (is_reposition or is_surf_ads or is_cluster_ads_any) or len(band_imgs) < 2:
        return 0
    if (
        not (n_c > 0 or (is_surf_ads and n_s > 0))
        or n_a <= 0
        or len(band_imgs[0]) < n_s + n_c + n_a
    ):
        return 0
    ref_syms = support_reference_symbols(
        band_imgs[0].get_chemical_symbols(),
        n_slab=n_s,
        n_core=n_c,
        use_slab_when_no_core=True,
    )
    d_core = mean_covalent_bond_length(ref_syms)
    sl = slice(n_s + n_c, n_s + n_c + n_a)
    ads_0 = np.asarray(band_imgs[0].get_positions()[sl], dtype=float)
    ads_1 = np.asarray(band_imgs[-1].get_positions()[sl], dtype=float)
    use_band_mic = band_uses_mic(neb_cfg.neb_interpolation_mic, band_imgs[-1]) and any(
        bool(x) for x in band_imgs[0].pbc
    )
    if use_band_mic:
        disp, _ = find_mic_fast(
            ads_1 - ads_0,
            band_imgs[0].cell,
            effective_mic_pbc(band_imgs[0], n_slab=n_s),
        )
        centroid_hop = float(np.linalg.norm(np.mean(disp, axis=0)))
    else:
        centroid_hop = float(np.linalg.norm(np.mean(ads_1 - ads_0, axis=0)))
    if is_surf_ads:
        d_ref = max(_psd.PAIR_SCORE_SURF_ADS_D_COV_FLOOR, d_core)
        return (
            0
            if _psd.PAIR_HOP_BUCKET_SURF_ADS_MIN_MULT * d_ref
            <= centroid_hop
            <= _psd.PAIR_HOP_BUCKET_SURF_ADS_MAX_MULT * d_ref
            else 1
        )
    cap = (
        _psd.PAIR_HOP_BUCKET_CLUSTER_ANY_MAX_MULT
        if is_cluster_ads_any
        else _psd.PAIR_HOP_BUCKET_REPOS_MAX_MULT
    ) * d_core
    return 0 if centroid_hop <= cap else 1


def _prioritize_adsorbate_pairs_by_idpp(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    *,
    max_pairs: int,
    relaxer: Any,
    neb_cfg: NebRunConfig,
    rng: Any,
    logger: Any,
    verbosity: int = 1,
) -> list[tuple[int, int, list[Any]]]:
    """Keep up to ``max_pairs`` TorchSim-screened bands, preferring IDPP interiors."""
    valid_pairs = _screen_pairs_by_geometry(
        pairs,
        minima,
        neb_cfg=neb_cfg,
        rng=rng,
        logger=logger,
        verbosity=verbosity,
        relaxer=relaxer,
        stage_label="IDPP geometry screen",
    )
    if not valid_pairs:
        log_info_v(
            logger,
            "Adsorbate IDPP priority screen: %s passed geometry screening",
            format_count_of(0, len(pairs), after="pairs"),
            verbosity=verbosity,
        )
        return []

    band_energy_lists = evaluate_bands_single_point(
        [images for _i, _j, images in valid_pairs], relaxer
    )
    eff_target = effective_cluster_adsorbate_target_mode(
        neb_cfg.ts_target_mode,
        freeze_core_geometry=bool(neb_cfg.freeze_core_geometry),
    )
    n_s = max(0, int(neb_cfg.n_slab or 0))
    n_c = max(0, int(neb_cfg.n_core_mobile or 0))
    n_a = max(0, int(neb_cfg.n_adsorbate_mobile or 0))

    ranked: list[tuple[tuple[int, float, float], int, int, int, list[Any]]] = []
    energy_tracker = UnexpectedPairErrorTracker()
    n_energy_ok = 0
    for (i, j, images), energies in zip(valid_pairs, band_energy_lists, strict=True):
        ref_prod_e = float(
            images[-1].info.get("scgo_frozen_core_product_energy", minima[j][0])
            if images
            else minima[j][0]
        )
        try:
            validate_prescreened_band_energy(
                energies,
                product_energy=float(energies[-1]) if energies else None,
                reference_reactant_energy=float(minima[i][0]),
                reference_product_energy=ref_prod_e,
                used_symmetry_copy=bool(
                    images and images[-1].info.get("scgo_symmetry_copy")
                ),
                min_saddle_prominence=neb_cfg.min_saddle_prominence,
                max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                energy_already_verified=False,
                validate_profile_fn=validate_initial_neb_energy_profile,
            )
        except SCGOValidationError as exc:
            logger.debug(
                "Adsorbate pair %s_%s dropped during IDPP energy screen: %s", i, j, exc
            )
            continue
        except _UNEXPECTED_PAIR_ERRORS as exc:
            energy_tracker.record(exc)
            logger.error(
                "Unexpected error for adsorbate pair %s_%s during IDPP energy screen: %s: %s",
                i,
                j,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=logger)
            continue
        n_energy_ok += 1
        priority = idpp_band_optimization_priority(
            energies,
            min_saddle_prominence=float(neb_cfg.min_saddle_prominence or 0.0),
        )
        if priority[0] <= 0:
            continue
        if images:
            images[-1].info["scgo_band_energy_verified"] = True
        hop_b = _reposition_hop_bucket(
            images, neb_cfg=neb_cfg, eff_target=eff_target, n_s=n_s, n_c=n_c, n_a=n_a
        )
        ranked.append((priority, hop_b, i, j, images))

    energy_tracker.raise_if_all_failed(
        n_energy_ok + energy_tracker.count, label="IDPP energy screen"
    )
    ranked.sort(
        key=lambda item: (
            -item[0][0],
            item[1],
            item[0][1],
            item[0][2],
            item[2],
            item[3],
        )
    )
    robust = sum(1 for item in ranked if item[0][0] >= 2)
    kept = [(i, j, images) for _p, _hb, i, j, images in ranked[: int(max_pairs)]]
    log_info_v(
        logger,
        "Adsorbate IDPP priority screen: %s kept (%d robust-interior candidates in pool)",
        format_count_of(len(kept), len(pairs), after="pairs"),
        robust,
        verbosity=verbosity,
    )
    return kept


def _run_serial_neb_search(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    *,
    neb_cfg: NebRunConfig,
    run_dir: Path,
    calculator_class: Any,
    calculator_kwargs: dict[str, Any],
    rng: Any,
    use_torchsim: bool,
    verbosity: int,
    write_timing_json: bool = False,
    prebuilt_bands: dict[tuple[int, int], list[Any]] | None = None,
    relaxer: Any | None = None,
    shared_ase_calc: Any | None = None,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
    resumed_cache: dict[tuple[int, int], dict[str, Any]] | None = None,
    raise_on_all_failed: bool = True,
    error_tracker_out: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Run NEBs sequentially via :func:`find_transition_state`."""
    ts_results: list[dict[str, Any]] = []
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )
    session = PairExecutionSession(
        neb_cfg=neb_cfg,
        minima=minima,
        run_dir=run_dir,
        use_torchsim=use_torchsim,
        use_parallel_neb=False,
        verbosity=verbosity,
        require_first_order_saddle=eff_require_first_order_saddle,
        resumed_cache={} if resumed_cache is None else resumed_cache,
    )

    shared_relaxer = relaxer
    owns_relaxer = False
    owns_ase_calc = shared_ase_calc is None
    try:
        for idx, (i, j) in enumerate(pairs, 1):
            if not use_torchsim:
                release_gpu_memory(logger=logger)

            energy_i, atoms_i = minima[i]
            energy_j, atoms_j = minima[j]
            pair_id = f"{i}_{j}"
            pair_dir = run_dir / f"pair_{pair_id}"
            pair_dir.mkdir(parents=True, exist_ok=True)

            resumed = session.try_resume_pair(i, j)
            if resumed is not None:
                log_info_v(
                    logger,
                    "Pair %s: skipping %s (already completed)",
                    format_count_of(idx, len(pairs)),
                    pair_id,
                    verbosity=verbosity,
                )
                ts_results.append(resumed)
                continue

            if use_torchsim and shared_relaxer is None:
                shared_relaxer = build_ts_torchsim_relaxer(
                    neb_cfg=neb_cfg, minima=minima
                )
                owns_relaxer = True

            log_debug_v(
                logger,
                "Pair %s: finding transition state for %s",
                format_count_of(idx, len(pairs)),
                pair_id,
                verbosity=verbosity,
            )

            prebuilt_for_pair = (
                None if prebuilt_bands is None else prebuilt_bands.get((i, j))
            )
            calculator: Any = None
            if not use_torchsim:
                if shared_ase_calc is None:
                    shared_ase_calc = calculator_class(**calculator_kwargs)
                calculator = shared_ase_calc

            band_images: list[Any] | None = None
            stage = "NEB band setup"
            try:
                band_images = build_validated_neb_band_from_cfg(
                    atoms_i,
                    atoms_j,
                    neb_cfg,
                    rng=rng,
                    verbosity=verbosity,
                    relaxer=shared_relaxer if use_torchsim else None,
                    calculator=calculator,
                    prebuilt_band=prebuilt_for_pair,
                    interpolate_fn=interpolate_path,
                    validate_path_fn=validate_initial_neb_path,
                )
                react_ep, prod_ep = band_images[0], band_images[-1]
                if not use_torchsim:
                    react_ep.calc = calculator
                    prod_ep.calc = calculator
                stage = "TS search"
                result = find_transition_state(
                    react_ep,
                    prod_ep,
                    calculator if not use_torchsim else None,
                    output_dir=str(pair_dir),
                    pair_id=pair_id,
                    rng=rng,
                    use_torchsim=use_torchsim,
                    relaxer=shared_relaxer,
                    verbosity=verbosity,
                    write_timing_json=write_timing_json,
                    neb_cfg=neb_cfg,
                    prebuilt_images=band_images,
                    require_first_order_saddle=eff_require_first_order_saddle,
                    hessian_max_mobile=eff_hessian_max_mobile,
                    reference_reactant_energy=float(energy_i),
                    reference_product_energy=float(energy_j),
                    error_tracker=session.error_tracker,
                )
            except SCGOValidationError as exc:
                ts_results.append(
                    session.record_skipped(i, j, energy_i, energy_j, str(exc))
                )
                continue
            except _UNEXPECTED_PAIR_ERRORS as exc:
                ts_results.append(
                    session.record_unexpected_failure(
                        i, j, energy_i, energy_j, exc, stage, log=logger
                    )
                )
                continue
            finally:
                if band_images:
                    for img in band_images:
                        _detach_calc(img)

            _detach_result_calculators(result)
            session.finalize_and_save_result(result, i, j)
            ts_results.append(result)
    finally:
        calculator = None
        if owns_ase_calc and shared_ase_calc is not None:
            shared_ase_calc = None
        if use_torchsim and owns_relaxer and shared_relaxer is not None:
            shared_relaxer = None
        release_gpu_memory(logger=logger)

    log_neb_search_summaries(
        logger,
        ts_results,
        verbosity=verbosity,
        run_dir=str(run_dir),
    )
    if error_tracker_out is not None:
        error_tracker_out.append(session.error_tracker)
    if raise_on_all_failed:
        session.error_tracker.raise_if_all_attempted_failed(ts_results, label="TS")
    return ts_results


def _warn_on_surface_mobile_indices(
    minima: list[tuple[float, Any]],
    *,
    system_type: SystemType,
    n_slab: int = 0,
) -> None:
    """Log diagnostics when surface minima lack a usable mobile partition."""
    if not get_system_policy(system_type).uses_surface:
        return
    slab_n = int(n_slab) if n_slab > 0 else None
    sample_count = min(3, len(minima))
    for i in range(sample_count):
        for j in range(i + 1, sample_count):
            ai, aj = minima[i][1], minima[j][1]
            try:
                shared = get_shared_mobile_atom_indices(ai, aj, n_slab=slab_n)
            except (ValueError, SCGOValidationError):
                logger.warning(
                    "Surface TS pair (%d,%d) has no shared mobile atoms for comparison; "
                    "pair similarity may be skipped",
                    i,
                    j,
                )
                continue
            if slab_n is None and shared.size >= len(ai):
                logger.warning(
                    "Surface TS pair (%d,%d) compares all atoms as mobile; pass "
                    "surface_config so TS can use len(slab) as n_slab, or ensure "
                    "minima carry FixAtoms / n_slab_atoms metadata",
                    i,
                    j,
                )


def _apply_surface_ts_geometry_gate(
    ts_results: list[dict[str, Any]],
    *,
    surface_config: SurfaceSystemConfig | None,
    system_type: SystemType,
    adsorbate_definition: Any | None = None,
    validation: StructureValidationPolicy | None = None,
    run_dir: Path | None = None,
    verbosity: int = 1,
) -> None:
    """Reject successful TS results violating supported-deposit geometry and rewrite metadata."""
    policy = get_system_policy(system_type)
    if surface_config is None or not (
        policy.uses_surface and policy.needs_supported_deposit_validation
    ):
        return

    n_slab = len(surface_config.slab)
    checks = (
        ("reactant", "reactant_structure"),
        ("product", "product_structure"),
        ("transition_state", "transition_state"),
    )
    for result in ts_results:
        if result.get("status") != "success":
            continue
        fail_msg: str | None = None
        for label, key in checks:
            atoms = result.get(key)
            if atoms is None:
                fail_msg = f"Missing {label} structure for surface TS validation"
                break
            try:
                validate_minimum_structure(
                    atoms,
                    system_type=system_type,
                    surface_config=surface_config,
                    n_slab=n_slab,
                    adsorbate_definition=adsorbate_definition,
                    validation=validation,
                    rewrite_point_group=False,
                )
            except SCGOValidationError as exc:
                fail_msg = f"{label} failed surface geometry validation: {exc}"
                break
        if fail_msg is not None:
            result.update(
                {"status": "failed", "neb_converged": False, "error": fail_msg}
            )
            pair_id = str(result.get("pair_id") or "")
            if run_dir is not None and pair_id:
                pair_dir = run_dir / f"pair_{pair_id}"
                pair_dir.mkdir(parents=True, exist_ok=True)
                save_neb_result(result, str(pair_dir), pair_id, verbosity=verbosity)


def _block_dedupe_kwargs(
    geo: ResolvedUniquenessGeometry | None,
) -> dict[str, Any]:
    """Keyword args forwarding a resolved geometry to dedupe helpers."""
    if geo is None or geo.blocks is None:
        return {"blocks": None, "component_weights": None, "cross_weight": 1.0}
    return {
        "blocks": geo.blocks,
        "component_weights": geo.component_weights,
        "cross_weight": geo.cross_weight,
    }


def _prepare_ts_minima_and_geometry(
    minima_dir: Path,
    comp_spec: tuple[list[str], list[str], str],
    system_type: SystemType,
    surf_spec: tuple[SurfaceSystemConfig | None, Any | None, Any | None],
    dims: tuple[int, int | None, int | None],
    resolved_knobs: dict[str, Any],
    eff_flags: tuple[float, bool, bool],
    torchsim_params: dict[str, Any],
    dedupe_opts: tuple[bool, float | str],
    verbosity: int,
) -> (
    tuple[
        list[tuple[float, Any]],
        int | None,
        ResolvedUniquenessGeometry | None,
        Any,
        int,
    ]
    | None
):
    """Load minima, resolve band defaults, infer core block, build dedupe geometry, and deduplicate."""
    composition, adsorbate_composition, formula = comp_spec
    surface_config, slab_part, ads_def = surf_spec
    neb_n_slab, neb_n_core_m, neb_n_ads_m = dims
    eff_fmax, eff_mic, eff_cell_remap = eff_flags
    dedupe_minima, minima_energy_tolerance = dedupe_opts
    system_policy = get_system_policy(system_type)

    log_info_v(
        logger, "Loading minima for composition %s", formula, verbosity=verbosity
    )
    minima_by_formula = load_minima_by_composition(
        str(minima_dir), composition, prefer_final_unique=True
    )
    minima = minima_by_formula.get(formula, [])
    mobile_ts_symbols = (
        mobile_chemical_symbols(minima[0][1], n_slab=neb_n_slab)
        if minima
        else (list(adsorbate_composition) or list(composition[neb_n_slab:]))
    )
    _, resolved_spring_default, resolved_steps_default = resolve_neb_band_params(
        neb_n_images=resolved_knobs["neb_n_images"],
        neb_spring_constant=resolved_knobs["neb_spring_constant"],
        neb_steps=resolved_knobs["neb_steps"],
        system_type=system_type,
        n_slab=neb_n_slab,
        fmax=eff_fmax,
        mobile_symbols=mobile_ts_symbols,
    )
    eff_spring_k = (
        resolved_spring_default
        if is_auto_sentinel(resolved_knobs["neb_spring_constant"])
        else resolved_knobs["neb_spring_constant"]
    )
    if is_auto_sentinel(torchsim_params.get("max_steps"), include_none=True):
        torchsim_params["max_steps"] = int(resolved_steps_default)

    if not minima_by_formula:
        minima_path = Path(minima_dir)
        if not minima_path.is_dir():
            parent_dir = minima_path.parent
            parent_dbs = (
                list_discovered_db_paths_with_run(
                    str(parent_dir), composition=composition
                )
                if parent_dir.is_dir()
                else []
            )
            if parent_dbs:
                raise SCGOValidationError(
                    f"Expected GO searches directory {minima_path} does not exist, "
                    f"but {parent_dir} directly contains {len(parent_dbs)} run DB(s). "
                    f"Pass searches_dir={str(parent_dir)!r} to load a flat searches directory."
                )
        n_dbs = len(
            list_discovered_db_paths_with_run(str(minima_dir), composition=composition)
        )
        xyz_dir = Path(minima_dir) / "final_unique_minima"
        n_xyz = len(list(xyz_dir.glob("*.xyz"))) if xyz_dir.is_dir() else 0
        logger.error(
            "No minima found in %s (discovered_dbs=%d, final_unique_minima_xyz=%d). "
            "TS loads only DB rows tagged final_unique_minimum; XYZ under final_unique_minima is export-only.",
            minima_dir,
            n_dbs,
            n_xyz,
        )
        return None
    if not minima:
        logger.error("Only 0 minima found, need at least 2 to find TS")
        return None

    n_atoms0 = len(minima[0][1])
    n_ads_i = int(neb_n_ads_m or 0)
    if slab_part is not None and n_ads_i > 0 and not neb_n_core_m:
        inferred_core = n_atoms0 - int(neb_n_slab) - n_ads_i
        if inferred_core > 0:
            neb_n_core_m = inferred_core
            log_info_v(
                logger,
                "Inferred n_core_mobile=%d for slab-search adsorbate (n_slab=%d n_ads=%d n_atoms=%d)",
                neb_n_core_m,
                neb_n_slab,
                neb_n_ads_m,
                n_atoms0,
                verbosity=verbosity,
            )

    ts_minima_geo: ResolvedUniquenessGeometry | None = None
    if (
        not system_policy.has_adsorbate
        or ads_def is not None
        or neb_n_ads_m is not None
    ):
        geo_kw: dict[str, Any] = {
            "system_type": system_type,
            "n_atoms": n_atoms0,
            "surface_config": surface_config,
            "adsorbate_definition": ads_def,
            "symbols": minima[0][1].get_chemical_symbols(),
        }
        if ads_def is None and neb_n_ads_m is not None:
            geo_kw["counts"] = (int(neb_n_core_m or 0), n_ads_i)
        ts_minima_geo = resolve_uniqueness_geometry(**geo_kw)

    if dedupe_minima:
        original_count = len(minima)
        dedupe_n_top = (
            max(1, n_atoms0 - int(slab_part.n_fixed))
            if slab_part is not None
            else (
                int(neb_n_core_m) + n_ads_i
                if (neb_n_core_m is not None and neb_n_ads_m is not None)
                else len(adsorbate_composition)
            )
        )
        geo_s = ts_minima_geo.settings if ts_minima_geo else None
        minima = filter_unique_minima(
            minima,
            resolve_energy_tolerance(
                minima_energy_tolerance, fmax=eff_fmax, n_mobile=max(1, dedupe_n_top)
            ),
            n_top=dedupe_n_top,
            mic=uses_surface(system_type),
            **_block_dedupe_kwargs(ts_minima_geo),
            comparator_tol=geo_s.comparator_tol if geo_s else DEFAULT_COMPARATOR_TOL,
            comparator_pair_cor_max=geo_s.comparator_pair_cor_max if geo_s else "auto",
            supported_deposit=system_type
            in {"surface_cluster", "surface_cluster_adsorbate"},
        )
        if len(minima) != original_count:
            log_info_v(
                logger,
                "Deduplicated minima for %s: %d -> %d unique entries",
                formula,
                original_count,
                len(minima),
                verbosity=verbosity,
            )

    if len(minima) < 2:
        logger.error("Only %d minima found, need at least 2 to find TS", len(minima))
        return None
    log_info_v(
        logger, "Found %d minima for %s", len(minima), formula, verbosity=verbosity
    )
    if resolved_knobs["neb_align_endpoints"]:
        log_debug_v(
            logger,
            "NEB endpoint alignment enabled (align=%s, mic=%s, cell_remap=%s)",
            True,
            eff_mic,
            eff_cell_remap,
            verbosity=verbosity,
        )
    _warn_on_surface_mobile_indices(minima, system_type=system_type, n_slab=neb_n_slab)
    return (
        minima,
        neb_n_core_m,
        ts_minima_geo,
        eff_spring_k,
        int(resolved_steps_default),
    )


def _collect_resumed_pairs(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    cand_dir: Path,
    neb_cfg: NebRunConfig,
    *,
    use_torchsim: bool | None = None,
) -> tuple[
    list[tuple[int, int]], list[tuple[int, int]], dict[tuple[int, int], dict[str, Any]]
]:
    """Partition ``pairs`` into already-completed resumed pairs and remaining unresumed pairs."""
    resumed_prefix: list[tuple[int, int]] = []
    unresumed: list[tuple[int, int]] = []
    resumed_cache: dict[tuple[int, int], dict[str, Any]] = {}
    if not cand_dir.is_dir():
        return resumed_prefix, list(pairs), resumed_cache
    neb_backend = (
        None if use_torchsim is None else ("torchsim" if use_torchsim else "ase")
    )
    for i_p, j_p in pairs:
        resumed = resume_completed_pair(
            cand_dir / f"pair_{i_p}_{j_p}",
            f"{i_p}_{j_p}",
            minima,
            i_p,
            j_p,
            neb_cfg=neb_cfg,
            neb_backend=neb_backend,
        )
        if resumed is not None:
            resumed_cache[(i_p, j_p)] = resumed
            resumed_prefix.append((i_p, j_p))
        else:
            unresumed.append((i_p, j_p))
    return resumed_prefix, unresumed, resumed_cache


def _resume_and_screen_ts_pairs(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    ts_results_root: Path,
    clean_run_id: str | None,
    neb_cfg: NebRunConfig,
    max_pairs: int | None,
    backend_flags: tuple[bool, bool],
    ase_calc_spec: tuple[Any, dict[str, Any]],
    rng: Any,
    verbosity: int,
) -> tuple[
    list[tuple[int, int]],
    dict[tuple[int, int], list[Any]],
    dict[tuple[int, int], dict[str, Any]],
    Any,
    Any,
]:
    """Resume completed pairs, build shared relaxer/calc, and run IDPP or CPU screening."""
    use_torchsim, use_parallel_neb = backend_flags
    calculator_class, calculator_kwargs = ase_calc_spec
    max_cap: int | None = (
        int(max_pairs) if (max_pairs is not None and int(max_pairs) > 0) else None
    )
    remaining = max_cap
    resumed_prefix, pairs_to_screen, resumed_cache = (
        _collect_resumed_pairs(
            pairs,
            minima,
            _resolve_child_under(ts_results_root, clean_run_id, "run_id"),
            neb_cfg,
            use_torchsim=use_torchsim,
        )
        if clean_run_id
        else ([], list(pairs), {})
    )
    if resumed_prefix and remaining is not None:
        if len(resumed_prefix) >= remaining:
            pairs = resumed_prefix[:remaining]
            resumed_prefix, pairs_to_screen, remaining = list(pairs), [], 0
        else:
            remaining -= len(resumed_prefix)

    all_resumed = bool(resumed_prefix and (remaining == 0 or not pairs_to_screen))
    screen_budget: int | None
    if neb_cfg.max_endpoint_mismatch is not None and pairs_to_screen:
        if remaining is None:
            screen_budget = len(pairs_to_screen)
        elif remaining > 0:
            screen_budget = remaining
        else:
            screen_budget = None
    else:
        screen_budget = None
    shared_relaxer: Any = None
    shared_ase_calc: Any = None
    if (
        use_torchsim
        and not all_resumed
        and (use_parallel_neb or screen_budget is not None)
    ):
        shared_relaxer = build_ts_torchsim_relaxer(neb_cfg=neb_cfg, minima=minima)

    prebuilt_bands: dict[tuple[int, int], list[Any]] = {}
    if screen_budget is not None:
        if use_torchsim:
            screened = _prioritize_adsorbate_pairs_by_idpp(
                pairs_to_screen,
                minima,
                max_pairs=screen_budget,
                relaxer=shared_relaxer,
                neb_cfg=neb_cfg,
                rng=rng,
                logger=logger,
                verbosity=verbosity,
            )
        else:
            if neb_cfg.freeze_core_geometry:
                shared_ase_calc = calculator_class(**calculator_kwargs)
            screened = _screen_pairs_by_geometry(
                pairs_to_screen,
                minima,
                neb_cfg=neb_cfg,
                rng=rng,
                logger=logger,
                verbosity=verbosity,
                calculator=shared_ase_calc,
                stop_at=screen_budget,
                stage_label="CPU geometry backfill",
            )
        if not screened and not resumed_prefix:
            detail = (
                f"IDPP priority screening for TS search. Relax neb_prescreen_clash_distance={neb_cfg.neb_prescreen_clash_distance:.3f}, "
                f"neb_max_spurious_barrier={neb_cfg.neb_max_spurious_barrier!r} eV, or min_saddle_prominence={neb_cfg.min_saddle_prominence!r} eV."
                if use_torchsim
                else f"CPU geometry screening for TS search. Relax neb_prescreen_clash_distance={neb_cfg.neb_prescreen_clash_distance:.3f} "
                f"or max_endpoint_mismatch={neb_cfg.max_endpoint_mismatch!r}."
            )
            logger.error("No pairs survived %s", detail)
            return [], {}, resumed_cache, shared_relaxer, shared_ase_calc
        pairs = resumed_prefix + [(i, j) for i, j, _imgs in screened]
        prebuilt_bands = {(i, j): imgs for i, j, imgs in screened}

    if max_cap is not None:
        pairs = pairs[:max_cap]
        prebuilt_bands = {k: prebuilt_bands[k] for k in pairs if k in prebuilt_bands}
    return pairs, prebuilt_bands, resumed_cache, shared_relaxer, shared_ase_calc


def _emit_ts_timing(
    run_dir: Path,
    run_id: str,
    ts_results: list[dict[str, Any]],
    *,
    t_ts0: float,
    parallel_meta: dict[str, float],
    write_timing_json: bool,
    verbosity: int,
) -> int:
    """Log and optionally write ``timing.json`` for a TS search run; return success count."""
    ts_phase_wall = perf_counter() - t_ts0
    screening_s = float(parallel_meta.get("screening_wall_s", 0.0))
    neb_sum = float(parallel_meta.get("neb_batch_optimization_s", 0.0))
    if neb_sum <= 0.0 and ts_results:
        logger.debug(
            "Timing key neb_batch_optimization_s unavailable; summing per-pair NEB timings"
        )
        neb_sum = sum_neb_seconds_from_ts_results(ts_results)
    ts_rollup = {
        "kind": "neb",
        "total_wall_s": ts_phase_wall,
        "screening_s": screening_s,
        "neb_optimization_s": neb_sum,
        "cpu_non_relax_s": max(0.0, ts_phase_wall - neb_sum - screening_s),
    }
    log_timing_summary(logger, "ts_search", ts_rollup, verbosity=verbosity)
    num_success = sum(1 for r in ts_results if r.get("status") == "success")
    if write_timing_json:
        write_timing_file(
            str(run_dir),
            build_timing_payload(
                backend="ts_search",
                timings_s=ts_rollup,
                run_id=run_id,
                extra={
                    "counters": {
                        "n_results": len(ts_results),
                        "n_success": num_success,
                    },
                    "parallel_batch_s": parallel_meta,
                },
            ),
        )
    return num_success


def _postprocess_and_persist_ts_results(
    ts_results: list[dict[str, Any]],
    minima: list[tuple[float, Any]],
    neb_cfg: NebRunConfig,
    slab_part: Any | None,
    paths: tuple[Path, Path, Path],
    labels: tuple[list[str], str, str, str],
    run_context: dict[str, Any],
    timing_spec: tuple[float, dict[str, float], bool],
    dedupe_spec: tuple[
        bool,
        bool,
        float | str,
        float,
        float | str | None,
        ResolvedUniquenessGeometry | None,
    ],
    verbosity: int,
) -> None:
    """Apply surface gate, log/write timing, save summaries & network metadata, and tag DBs."""
    run_dir, ts_results_root, minima_dir = paths
    composition, formula, path_key_formula, run_id = labels
    t_ts0, parallel_meta, write_timing_json = timing_spec
    (
        dedupe_ts,
        tag_ts_in_db,
        ts_energy_tolerance,
        similarity_tolerance,
        similarity_pair_cor_max,
        ts_minima_geo,
    ) = dedupe_spec
    system_type = cast(SystemType, neb_cfg.system_type)
    system_policy = get_system_policy(system_type)
    require_saddle = bool(neb_cfg.require_first_order_saddle)
    _apply_surface_ts_geometry_gate(
        ts_results,
        surface_config=neb_cfg.surface_config,
        system_type=system_type,
        adsorbate_definition=neb_cfg.adsorbate_definition,
        validation=neb_cfg.to_validation_policy(
            n_slab_deposit=(int(slab_part.n_fixed) if slab_part is not None else None)
        ),
        run_dir=run_dir,
        verbosity=verbosity,
    )

    num_success = _emit_ts_timing(
        run_dir,
        run_id,
        ts_results,
        t_ts0=t_ts0,
        parallel_meta=parallel_meta,
        write_timing_json=write_timing_json,
        verbosity=verbosity,
    )

    save_transition_state_results(
        ts_results,
        str(ts_results_root),
        composition,
        run_context=run_context,
        run_id=run_id,
    )
    save_ts_network_metadata(
        ts_results,
        str(ts_results_root),
        composition,
        minima_count=len(minima),
        minima=minima,
        minima_base_dir=str(minima_dir),
        run_context=run_context,
        path_key=path_key_formula,
        run_id=run_id,
    )

    unique_ts: list[dict[str, Any]] = []
    if dedupe_ts:
        unique_ts = write_final_unique_ts(
            ts_results,
            str(ts_results_root),
            composition,
            energy_tolerance=ts_energy_tolerance,
            similarity_tolerance=similarity_tolerance,
            similarity_pair_cor_max=similarity_pair_cor_max,
            minima=minima,
            minima_base_dir=str(minima_dir),
            run_context=run_context,
            surface_aware=system_policy.uses_surface,
            n_slab=neb_cfg.n_slab if neb_cfg.n_slab > 0 else None,
            path_key=path_key_formula,
            require_first_order_saddle=require_saddle,
            **_block_dedupe_kwargs(ts_minima_geo),
        )
    elif tag_ts_in_db:
        unique_ts = collect_ts_candidates_for_db(
            ts_results, minima=minima, require_first_order_saddle=require_saddle
        )
    if tag_ts_in_db and unique_ts:
        tag_unique_ts_in_databases(unique_ts, minima, str(minima_dir))

    log_info_v(
        logger,
        "TS search complete for %s: %d result(s) (%d successful)",
        formula,
        len(ts_results),
        num_success,
        verbosity=verbosity,
    )
    log_info_v(logger, "Results written to: %s", ts_results_root, verbosity=verbosity)
    release_gpu_memory(logger=logger)


def run_transition_state_search(
    composition: list[str],
    system_type: SystemType,
    output_dir: str | Path | None = None,
    searches_dir: str | Path | None = None,
    params: dict | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    max_pairs: int | None = None,
    energy_gap_threshold: float | str | None = None,
    similarity_tolerance: float = DEFAULT_COMPARATOR_TOL,
    similarity_pair_cor_max: float | str | None = "auto",
    ts_target_mode: ClusterAdsorbateTargetMode | str | None = "any",
    freeze_core_geometry: bool = False,
    pair_core_rms_min: float | str | None | _Unset = _UNSET,
    pair_core_rms_max: float | str | None | _Unset = _UNSET,
    pair_ads_hop_min: float | str | None | _Unset = _UNSET,
    pair_ads_hop_max: float | str | None | _Unset = _UNSET,
    pair_score_gap_center: float | str | None = None,
    pair_score_gap_width: float | str | None = None,
    pair_score_cum_scale: float | str | None = None,
    pair_score_mismatch_scale: float | str | None = None,
    pair_score_core_rms_scale: float | str | None = None,
    pair_score_w_gap: float | None = None,
    pair_score_w_distinct: float | None = None,
    pair_score_w_mismatch: float | None = None,
    pair_score_w_core: float | None = None,
    neb_n_images: int | str | None = None,
    neb_spring_constant: float | str | None = None,
    neb_fmax: float | None = None,
    neb_steps: int | str | None = None,
    neb_climb: bool | None = None,
    neb_interpolation_method: str | None = None,
    neb_align_endpoints: bool | None = None,
    neb_perturb_sigma: float | None = None,
    neb_interpolation_mic: bool | None = None,
    neb_surface_cell_remap: bool | None = None,
    neb_surface_max_lattice_shift: int | None = None,
    neb_tangent_method: str = DEFAULT_NEB_TANGENT_METHOD,
    max_endpoint_mismatch: float | str | None | _Unset = _UNSET,
    neb_prescreen_clash_distance: float | None = None,
    min_saddle_prominence: float | None | _Unset = _UNSET,
    neb_max_spurious_barrier: float | None | _Unset = _UNSET,
    binding_penetration_tolerance_a: float | None = None,
    layer_cluster_threshold_ang: float | str | None = None,
    neb_interpolation_bond_tolerance_a: float | None | _Unset = _UNSET,
    use_torchsim: bool = False,
    use_parallel_neb: bool | None = None,
    parallel_neb_max_bands: int | str | None = None,
    parallel_neb_max_batch_atoms: int | str | None = None,
    torchsim_params: dict | None = None,
    # Post-processing controls
    dedupe_minima: bool = True,
    minima_energy_tolerance: float | str = "auto",
    dedupe_ts: bool = True,
    tag_ts_in_db: bool = True,
    ts_energy_tolerance: float | str = "auto",
    surface_config: SurfaceSystemConfig | None = None,
    write_timing_json: bool = False,
    adsorbate_definition: Any | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    allow_cluster_fragmentation: bool = False,
    allow_adsorbate_surface_detachment: bool = False,
    enforce_adsorbate_subgraph_integrity: bool = True,
    run_id: str | None = None,
    require_first_order_saddle: bool = True,
    hessian_max_mobile: int | None = HESSIAN_MAX_MOBILE,
) -> list[dict[str, Any]]:
    """Run transition-state search for a composition by pairing GO minima and running NEB.

    Prefer :func:`scgo.param_presets.get_ts_search_params` (or ``run_ts_search`` /
    ``run_go_ts``) for production defaults. Minima are loaded from
    ``{output_dir}/{path_key}_searches/`` (or ``searches_dir``) and TS outputs
    are written to ``{output_dir}/{path_key}_ts_results/``. When ``run_id`` is
    provided, completed pairs in that run directory are resumed.

    Returns:
        List of per-pair TS result dictionaries (including skipped and failed pairs).

    Raises:
        SCGOValidationError: If composition, ``params``, calculator, or parallel-NEB
            flags are invalid.
    """
    configure_logging(verbosity)
    release_gpu_memory(logger=logger)
    if adsorbate_definition is not None and not isinstance(
        adsorbate_definition, AdsorbateDefinition
    ):
        raise SCGOValidationError(
            "adsorbate_definition must be an AdsorbateDefinition or None, "
            f"got {type(adsorbate_definition).__name__}."
        )
    hessian_max_mobile = resolve_hessian_max_mobile(hessian_max_mobile)
    connectivity_factor = resolve_connectivity_factor(
        connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        surface_config=surface_config,
    )

    system_policy = get_system_policy(system_type)
    resolved_knobs = resolve_ts_neb_knobs(
        system_type,
        {
            "neb_n_images": neb_n_images,
            "neb_spring_constant": neb_spring_constant,
            "neb_fmax": neb_fmax,
            "neb_steps": neb_steps,
            "max_endpoint_mismatch": max_endpoint_mismatch,
            "parallel_neb_max_bands": parallel_neb_max_bands,
            "parallel_neb_max_batch_atoms": parallel_neb_max_batch_atoms,
            "neb_climb": neb_climb,
            "neb_interpolation_method": neb_interpolation_method,
            "neb_tangent_method": neb_tangent_method,
            "neb_align_endpoints": neb_align_endpoints,
            "neb_perturb_sigma": neb_perturb_sigma,
            "neb_interpolation_mic": neb_interpolation_mic,
            "neb_surface_cell_remap": neb_surface_cell_remap,
            "neb_surface_max_lattice_shift": neb_surface_max_lattice_shift,
            "neb_prescreen_clash_distance": neb_prescreen_clash_distance,
            "min_saddle_prominence": min_saddle_prominence,
            "neb_max_spurious_barrier": neb_max_spurious_barrier,
            "binding_penetration_tolerance_a": binding_penetration_tolerance_a,
            "layer_cluster_threshold_ang": layer_cluster_threshold_ang,
            "neb_interpolation_bond_tolerance_a": neb_interpolation_bond_tolerance_a,
        },
        unset_token=_UNSET,
    )
    parallel_neb_max_bands = resolved_knobs["parallel_neb_max_bands"]
    eff_fmax = float(resolved_knobs["neb_fmax"])
    resolved_max_endpoint_mismatch = resolved_knobs["max_endpoint_mismatch"]
    eff_mic = bool(resolved_knobs["neb_interpolation_mic"]) or bool(
        system_policy.neb_force_mic
    )
    eff_cell_remap = bool(
        system_policy.uses_surface
        and system_policy.neb_surface_cell_remap
        and resolved_knobs["neb_surface_cell_remap"]
    )
    energy_gap_threshold = (
        default_energy_gap_threshold(
            system_policy.has_adsorbate, system_type=system_type
        )
        if energy_gap_threshold is None or is_auto_sentinel(energy_gap_threshold)
        else float(energy_gap_threshold)
    )
    validate_composition(
        composition,
        allow_empty=system_policy.slab_is_search_target
        and not system_policy.has_adsorbate,
    )
    validate_system_type_settings(
        system_type=system_type, surface_config=surface_config
    )
    resolved_ts_target_mode = validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        param_prefix="ts",
    )
    raw_run_id = str(run_id).strip() if run_id is not None else ""
    clean_run_id = _validate_safe_id(raw_run_id, "run_id") if raw_run_id else None

    adsorbate_composition = list(composition)
    neb_n_slab = 0
    slab_search_partition = None
    active_surface: SurfaceSystemConfig | None = None
    if system_policy.uses_surface:
        if surface_config is None:
            raise SCGOValidationError(
                f"surface_config is required for system_type={system_type!r}"
            )
        composition = full_adsorbate_slab_composition(
            adsorbate_composition, surface_config
        )
        if not surface_config.comparator_use_mic:
            logger.warning(
                "comparator_use_mic=False affects GO comparators only; TS "
                "dedupe/pairing/NEB force MIC for surface types (uses_surface)."
            )
        neb_n_slab = len(surface_config.slab)
        if system_policy.slab_is_search_target:
            from scgo.surface.partition import prepare_slab_search_surface_config

            surface_config, slab_search_partition = prepare_slab_search_surface_config(
                surface_config,
                layer_cluster_threshold_ang=resolved_knobs[
                    "layer_cluster_threshold_ang"
                ],
            )
            neb_n_slab = int(slab_search_partition.n_fixed)
        active_surface = surface_config

    neb_n_core_m, neb_n_ads_m, neb_ads_frag_lengths = resolve_neb_mobile_dims(
        system_type, adsorbate_composition, adsorbate_definition
    )
    rng = ensure_rng(seed)
    if use_parallel_neb is True and not use_torchsim:
        raise SCGOValidationError("use_parallel_neb requires use_torchsim=True")

    path_key_formula = resolve_run_path_key(
        adsorbate_composition if active_surface is not None else composition,
        system_type=system_type,
        adsorbate_definition=adsorbate_definition,
        surface_config=active_surface,
    )
    formula = get_cluster_formula(composition)
    _campaign_root, minima_dir, ts_results_root = resolve_ts_campaign_paths(
        output_dir, path_key_formula, searches_dir=searches_dir
    )

    if params is None or "calculator" not in params:
        raise SCGOValidationError(
            "params with 'calculator' is required for transition-state search. "
            "Build with get_ts_search_params(system_type=...) or initialize_ts_params()."
        )
    calculator_name = str(params["calculator"])
    calculator_kwargs = params.get("calculator_kwargs") or {}
    use_torchsim, use_parallel_neb = resolve_ts_torchsim_flags(
        calculator_name, use_torchsim, use_parallel_neb
    )
    calculator_class = get_calculator_class(calculator_name)
    torchsim_params = dict(torchsim_params or {})

    prepared = _prepare_ts_minima_and_geometry(
        minima_dir,
        (composition, adsorbate_composition, formula),
        system_type,
        (surface_config, slab_search_partition, adsorbate_definition),
        (neb_n_slab, neb_n_core_m, neb_n_ads_m),
        resolved_knobs,
        (eff_fmax, eff_mic, eff_cell_remap),
        torchsim_params,
        (dedupe_minima, minima_energy_tolerance),
        verbosity,
    )
    if prepared is None:
        release_gpu_memory(logger=logger)
        return []
    minima, neb_n_core_m, ts_minima_geo, eff_spring_k, resolved_steps_default = prepared

    pair_gate_defaults = _psd.pair_selection_param_defaults(
        adsorbate_aware=bool(system_policy.has_adsorbate),
        target_mode=resolved_ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
    )
    eff_pair_core_rms_min = (
        pair_gate_defaults.get("pair_core_rms_min")
        if isinstance(pair_core_rms_min, _Unset)
        else pair_core_rms_min
    )
    eff_pair_core_rms_max = (
        pair_gate_defaults.get("pair_core_rms_max")
        if isinstance(pair_core_rms_max, _Unset)
        else pair_core_rms_max
    )
    eff_pair_ads_hop_min = (
        pair_gate_defaults.get("pair_ads_hop_min")
        if isinstance(pair_ads_hop_min, _Unset)
        else pair_ads_hop_min
    )
    eff_pair_ads_hop_max = (
        pair_gate_defaults.get("pair_ads_hop_max")
        if isinstance(pair_ads_hop_max, _Unset)
        else pair_ads_hop_max
    )

    pairs = select_structure_pairs(
        minima,
        max_pairs=resolve_ts_pair_select_cap(
            max_pairs, max_endpoint_mismatch=resolved_max_endpoint_mismatch
        ),
        energy_gap_threshold=energy_gap_threshold,
        similarity_tolerance=similarity_tolerance,
        similarity_pair_cor_max=similarity_pair_cor_max,
        surface_aware=bool(system_policy.uses_surface),
        use_mic=uses_surface(system_type),
        n_slab=neb_n_slab if neb_n_slab > 0 else None,
        max_endpoint_mismatch=resolved_max_endpoint_mismatch,
        adsorbate_aware=bool(system_policy.has_adsorbate),
        n_core_mobile=neb_n_core_m,
        n_adsorbate_mobile=neb_n_ads_m,
        ts_target_mode=resolved_ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        system_type=system_type,
        pair_core_rms_min=eff_pair_core_rms_min,
        pair_core_rms_max=eff_pair_core_rms_max,
        pair_ads_hop_min=eff_pair_ads_hop_min,
        pair_ads_hop_max=eff_pair_ads_hop_max,
        pair_score_gap_center=pair_score_gap_center,
        pair_score_gap_width=pair_score_gap_width,
        pair_score_cum_scale=pair_score_cum_scale,
        pair_score_mismatch_scale=pair_score_mismatch_scale,
        pair_score_core_rms_scale=pair_score_core_rms_scale,
        pair_score_w_gap=pair_score_w_gap,
        pair_score_w_distinct=pair_score_w_distinct,
        pair_score_w_mismatch=pair_score_w_mismatch,
        pair_score_w_core=pair_score_w_core,
        max_lattice_shift=int(resolved_knobs["neb_surface_max_lattice_shift"]),
    )
    if not pairs:
        logger.error("No suitable pairs found for TS search")
        release_gpu_memory(logger=logger)
        return []

    neb_cfg = NebRunConfig.from_resolved_knobs(
        resolved_knobs,
        system_type=system_type,
        surface_config=surface_config,
        n_slab=neb_n_slab,
        n_core_mobile=neb_n_core_m,
        n_adsorbate_mobile=neb_n_ads_m,
        adsorbate_fragment_lengths=neb_ads_frag_lengths,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=cast(ConnectivityFactorInput | None, connectivity_factor),
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
        torchsim_params=torchsim_params,
        cluster_adsorbate_config=cluster_adsorbate_config,
        ts_target_mode=resolved_ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        pair_core_rms_min=eff_pair_core_rms_min,
        pair_core_rms_max=eff_pair_core_rms_max,
        pair_ads_hop_min=eff_pair_ads_hop_min,
        pair_ads_hop_max=eff_pair_ads_hop_max,
        require_first_order_saddle=bool(require_first_order_saddle),
        hessian_max_mobile=hessian_max_mobile,
        neb_spring_constant=eff_spring_k,
        neb_interpolation_mic=eff_mic,
        neb_surface_cell_remap=eff_cell_remap,
        calculator_identity=calculator_identity_from_params(
            calculator_name, calculator_kwargs, torchsim_params
        ),
    )
    run_context = neb_cfg.to_run_context(
        calculator_name=calculator_name,
        neb_steps_resolved=resolved_steps_default,
        use_torchsim=use_torchsim,
        use_parallel_neb=use_parallel_neb,
        parallel_neb_max_bands=resolved_knobs["parallel_neb_max_bands"],
    )
    if surface_config is not None:
        run_context["surface_slab_constraints"] = surface_slab_constraint_summary(
            surface_config
        )

    shared_relaxer: Any = None
    shared_ase_calc: Any = None
    parallel_meta: dict[str, float] = {}
    common_neb_kw: dict[str, Any] = {}
    ts_results: list[dict[str, Any]] = []
    t_ts0 = perf_counter()
    run_id = clean_run_id or _validate_safe_id(
        ensure_run_id(None, verbosity=verbosity, logger=logger), "run_id"
    )
    run_dir = _resolve_child_under(ts_results_root, run_id, "run_id")
    try:
        pairs, prebuilt_bands, resumed_cache, shared_relaxer, shared_ase_calc = (
            _resume_and_screen_ts_pairs(
                pairs,
                minima,
                ts_results_root,
                clean_run_id,
                neb_cfg,
                max_pairs,
                (use_torchsim, use_parallel_neb),
                (calculator_class, calculator_kwargs),
                rng,
                verbosity,
            )
        )
        screening_wall_s = perf_counter() - t_ts0
        parallel_meta["screening_wall_s"] = screening_wall_s
        ts_results_root.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        save_run_dir_record(
            str(run_dir),
            run_id,
            record={
                "path_key": path_key_formula,
                "composition": list(composition),
                "formula": formula or path_key_formula,
                "params": run_context,
            },
        )
        if not pairs:
            _emit_ts_timing(
                run_dir,
                run_id,
                [],
                t_ts0=t_ts0,
                parallel_meta=parallel_meta,
                write_timing_json=write_timing_json,
                verbosity=verbosity,
            )
            return []
        log_info_v(
            logger,
            "Selected %d structure pairs for TS search",
            len(pairs),
            verbosity=verbosity,
        )
        error_tracker_holder: list[Any] = []
        common_neb_kw = {
            "neb_cfg": neb_cfg,
            "run_dir": run_dir,
            "rng": rng,
            "relaxer": shared_relaxer,
            "verbosity": verbosity,
            "prebuilt_bands": prebuilt_bands or None,
            "require_first_order_saddle": require_first_order_saddle,
            "hessian_max_mobile": hessian_max_mobile,
            "resumed_cache": resumed_cache,
            "raise_on_all_failed": False,
            "error_tracker_out": error_tracker_holder,
        }
        if use_parallel_neb:
            ts_results, run_parallel_meta = run_parallel_neb_search(
                pairs,
                minima,
                parallel_neb_max_bands=parallel_neb_max_bands,
                **common_neb_kw,
            )
            parallel_meta.update(run_parallel_meta)
        else:
            ts_results = _run_serial_neb_search(
                pairs,
                minima,
                calculator_class=calculator_class,
                calculator_kwargs=calculator_kwargs,
                use_torchsim=use_torchsim,
                write_timing_json=write_timing_json,
                shared_ase_calc=shared_ase_calc,
                **common_neb_kw,
            )
    finally:
        common_neb_kw.clear()
        shared_ase_calc = None
        shared_relaxer = None
        release_gpu_memory(logger=logger)

    _postprocess_and_persist_ts_results(
        ts_results,
        minima,
        neb_cfg,
        slab_search_partition,
        (run_dir, ts_results_root, minima_dir),
        (composition, formula, path_key_formula, run_id),
        run_context,
        (t_ts0, parallel_meta, write_timing_json),
        (
            dedupe_ts,
            tag_ts_in_db,
            ts_energy_tolerance,
            similarity_tolerance,
            similarity_pair_cor_max,
            ts_minima_geo,
        ),
        verbosity,
    )
    if error_tracker_holder:
        error_tracker_holder[0].raise_if_all_attempted_failed(
            ts_results,
            label="parallel NEB" if use_parallel_neb else "TS",
        )
    return ts_results


def run_transition_state_campaign(
    compositions: list[list[str]],
    system_type: SystemType,
    output_dir: str | Path | None = None,
    params: dict | None = None,
    seed: int | None = None,
    verbosity: int = 1,
    ts_kwargs: dict | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run :func:`~scgo.ts_search.run_transition_state_search` for multiple compositions in sequence.

    ``output_dir`` is the campaign root. Minima are read from
    ``{output_dir}/{path_key}_searches`` (or ``{path_key}_searches`` under the
    current working directory when ``output_dir`` is None). TS results are
    written to sibling ``{path_key}_ts_results/`` directories. Extra search/NEB
    arguments are forwarded via ``ts_kwargs``. Upfront configuration errors fail
    fast; recoverable per-composition failures are logged and mapped to an empty
    result list without aborting the rest of the campaign.
    """
    configure_logging(verbosity)

    ts_kwargs = dict(ts_kwargs or {})
    ts_kwargs.pop("system_type", None)
    ts_kwargs_params = ts_kwargs.pop("params", None)
    if params is None:
        params = ts_kwargs_params
    campaign_results: dict[str, list[dict[str, Any]]] = {}
    ads_def = extract_adsorbate_definition_from_params(ts_kwargs)
    if ads_def is not None:
        ts_kwargs["adsorbate_definition"] = ads_def
    raw_surf = ts_kwargs.get("surface_config")
    surface_cfg = raw_surf if isinstance(raw_surf, SurfaceSystemConfig) else None
    validate_system_type_settings(system_type=system_type, surface_config=surface_cfg)
    if not isinstance(params, dict) or "calculator" not in params:
        raise SCGOValidationError(
            "params must be a dict containing 'calculator' for run_transition_state_campaign."
        )

    campaign_root = (
        str(Path(output_dir).expanduser().resolve()) if output_dir is not None else None
    )
    compositions_list = list(compositions)
    resolved_items = [
        (
            composition,
            resolve_run_path_key(
                composition,
                system_type=system_type,
                adsorbate_definition=ads_def,
                surface_config=surface_cfg,
            ),
        )
        for composition in compositions_list
    ]
    check_unique_campaign_keys(
        [pk for _, pk in resolved_items], "run_transition_state_campaign"
    )
    campaign_rng = (
        ensure_rng(seed) if (seed is not None and len(compositions_list) > 1) else None
    )
    for composition, path_key in resolved_items:
        comp_seed = (
            int(campaign_rng.integers(0, 2**63 - 1))
            if campaign_rng is not None
            else seed
        )
        log_info_v(
            logger, "Running TS search campaign for %s", path_key, verbosity=verbosity
        )
        try:
            campaign_results[path_key] = run_transition_state_search(
                composition,
                output_dir=campaign_root,
                params=params,
                seed=comp_seed,
                verbosity=verbosity,
                system_type=system_type,
                **ts_kwargs,
            )
        except CAMPAIGN_RECOVERABLE_ERRORS as exc:
            logger.error(
                "TS search campaign failed for %s: %s: %s",
                path_key,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=logger)
            campaign_results[path_key] = []
    return campaign_results
