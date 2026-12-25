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
    is_auto_sentinel,
)
from scgo.database.discovery import list_discovered_db_paths_with_run
from scgo.exceptions import (
    CAMPAIGN_RECOVERABLE_ERRORS,
    SCGOConfigurationError,
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.metadata.run_dir import ensure_run_id, save_run_dir_record
from scgo.param_presets import (
    HESSIAN_MAX_MOBILE,
    default_energy_gap_threshold,
)
from scgo.surface.config import SurfaceSystemConfig, full_adsorbate_slab_composition
from scgo.surface.constraints import (
    surface_slab_constraint_summary,
)
from scgo.system_types import (
    ClusterAdsorbateTargetMode,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    as_adsorbate_definition,
    effective_cluster_adsorbate_target_mode,
    get_system_policy,
    resolve_connectivity_factor,
    resolve_neb_mic,
    validate_cluster_adsorbate_targeting,
    validate_minimum_structure,
    validate_system_type_settings,
)
from scgo.system_types.dedup_geometry import (
    ResolvedUniquenessGeometry,
    resolve_uniqueness_geometry,
)
from scgo.utils.comparators import (
    UniquenessSettings,
    get_shared_mobile_atom_indices,
    resolve_pair_cor_max,
)
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.geometry_math import find_mic_fast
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
    resolve_hessian_max_mobile,
    resolve_ts_neb_knobs,
)
from scgo.utils.validation import validate_composition

from .neb_endpoints import prepare_neb_endpoints
from .neb_surface import _effective_mic_pbc, ensure_symmetry_copy_energy
from .parallel_neb import run_parallel_neb_search
from .transition_state import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    UnexpectedPairErrorTracker,
    _detach_calc,
    _detach_result_calculators,
    _resolve_saddle_gate_opts,
    _Unset,
    _validate_safe_id,
    align_and_polish_frozen_core_pair,
    build_ts_torchsim_relaxer,
    build_validated_neb_band_from_cfg,
    evaluate_bands_single_point,
    evaluate_neb_image_energies_ase,
    find_transition_state,
    idpp_band_optimization_priority,
    interpolate_path,
    make_ts_result_from_config,
    record_pair_result,
    record_skipped_pair,
    resolve_neb_band_params,
    resume_completed_pair,
    save_neb_result,
    support_reference_symbols,
    validate_initial_neb_energy_profile,
    validate_initial_neb_path,
)
from .transition_state_io import (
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

_PAIR_HANDLED_ERRORS: tuple[type[Exception], ...] = (
    SCGOValidationError,
    *_UNEXPECTED_PAIR_ERRORS,
)

logger = get_logger(__name__)

__all__ = [
    "run_transition_state_campaign",
    "run_transition_state_search",
]


def _build_validated_neb_band_from_cfg(
    atom_i: Any,
    atom_j: Any,
    neb_cfg: NebRunConfig,
    *,
    rng: Any,
    verbosity: int,
    relaxer: Any | None = None,
    calculator: Any | None = None,
) -> list[Any]:
    return build_validated_neb_band_from_cfg(
        atom_i,
        atom_j,
        neb_cfg,
        rng=rng,
        verbosity=verbosity,
        relaxer=relaxer,
        calculator=calculator,
        prepare_endpoints_fn=prepare_neb_endpoints,
        align_polish_fn=align_and_polish_frozen_core_pair,
        interpolate_fn=interpolate_path,
        validate_path_fn=validate_initial_neb_path,
    )


def _prioritize_adsorbate_pairs_by_idpp(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    *,
    max_pairs: int,
    relaxer: Any | None = None,
    calculator: Any | None = None,
    neb_cfg: NebRunConfig,
    rng: Any,
    logger: Any,
    verbosity: int = 1,
) -> list[tuple[int, int, list[Any]]]:
    """Keep up to ``max_pairs`` bands across GPU/CPU backends, preferring IDPP interiors."""
    valid_pairs: list[tuple[int, int, list[Any]]] = []
    geom_tracker = UnexpectedPairErrorTracker()
    for i, j in pairs:
        try:
            images = _build_validated_neb_band_from_cfg(
                minima[i][1],
                minima[j][1],
                neb_cfg,
                rng=rng,
                verbosity=verbosity,
                relaxer=relaxer,
                calculator=calculator,
            )
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
        except SCGOValidationError as exc:
            logger.debug(
                "Adsorbate pair %s_%s dropped during IDPP geometry screen: %s",
                i,
                j,
                exc,
            )
            continue
        except _UNEXPECTED_PAIR_ERRORS as exc:
            geom_tracker.record(exc)
            logger.error(
                "Unexpected error for adsorbate pair %s_%s during IDPP geometry screen: %s: %s",
                i,
                j,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=logger)
            continue
        valid_pairs.append((i, j, images))

    geom_tracker.raise_if_all_failed(
        len(valid_pairs) + geom_tracker.count,
        label="IDPP geometry screen",
    )

    if not valid_pairs:
        log_info_v(
            logger,
            "Adsorbate IDPP priority screen: %s passed geometry screening",
            format_count_of(0, len(pairs), after="pairs"),
            verbosity=verbosity,
        )
        return []

    bands = [images for _i, _j, images in valid_pairs]
    if relaxer is not None:
        band_energy_lists = evaluate_bands_single_point(bands, relaxer)
    elif calculator is not None:
        band_energy_lists = []
        for band_imgs in bands:
            for img in band_imgs:
                img.calc = calculator
            band_energy_lists.append(evaluate_neb_image_energies_ase(band_imgs))
            for img in band_imgs:
                img.calc = None
    else:
        return valid_pairs[: int(max_pairs)]

    eff_target = effective_cluster_adsorbate_target_mode(
        neb_cfg.ts_target_mode,
        freeze_core_geometry=bool(neb_cfg.freeze_core_geometry),
    )
    n_s = max(0, int(neb_cfg.n_slab or 0))
    n_c = max(0, int(neb_cfg.n_core_mobile or 0))
    n_a = max(0, int(neb_cfg.n_adsorbate_mobile or 0))

    def _reposition_hop_bucket(band_imgs: list[Any]) -> int:
        is_reposition = eff_target == "adsorbate_repositioning"
        is_surf_ads = neb_cfg.system_type == "surface_adsorbate"
        is_cluster_ads_any = eff_target == "any" and n_c > 0 and n_a > 0
        if (
            not (is_reposition or is_surf_ads or is_cluster_ads_any)
            or len(band_imgs) < 2
        ):
            return 0
        has_support_ref = n_c > 0 or (is_surf_ads and n_s > 0)
        if not has_support_ref or n_a <= 0 or len(band_imgs[0]) < n_s + n_c + n_a:
            return 0
        all_syms = band_imgs[0].get_chemical_symbols()
        ref_syms = support_reference_symbols(
            all_syms,
            n_slab=n_s,
            n_core=n_c,
            use_slab_when_no_core=True,
        )
        d_core = mean_covalent_bond_length(ref_syms)
        ads_0 = np.asarray(
            band_imgs[0].get_positions()[n_s + n_c : n_s + n_c + n_a], dtype=float
        )
        ads_1 = np.asarray(
            band_imgs[-1].get_positions()[n_s + n_c : n_s + n_c + n_a], dtype=float
        )
        use_band_mic = (
            bool(neb_cfg.neb_interpolation_mic)
            and any(bool(x) for x in band_imgs[0].pbc)
            and not bool(band_imgs[-1].info.get("scgo_moiety_breaks_mic"))
        )
        if use_band_mic:
            disp, _ = find_mic_fast(
                ads_1 - ads_0,
                band_imgs[0].cell,
                _effective_mic_pbc(band_imgs[0], n_slab=n_s),
            )
            centroid_hop = float(np.linalg.norm(np.mean(disp, axis=0)))
        else:
            centroid_hop = float(np.linalg.norm(np.mean(ads_1 - ads_0, axis=0)))
        if is_surf_ads:
            d_ref = max(_psd.PAIR_SCORE_SURF_ADS_D_COV_FLOOR, d_core)
            lo = _psd.PAIR_HOP_BUCKET_SURF_ADS_MIN_MULT * d_ref
            hi = _psd.PAIR_HOP_BUCKET_SURF_ADS_MAX_MULT * d_ref
            return 0 if lo <= centroid_hop <= hi else 1
        cap = (
            _psd.PAIR_HOP_BUCKET_CLUSTER_ANY_MAX_MULT
            if is_cluster_ads_any
            else _psd.PAIR_HOP_BUCKET_REPOS_MAX_MULT
        ) * d_core
        return 0 if centroid_hop <= cap else 1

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
            ensure_symmetry_copy_energy(
                float(energies[-1]) if energies else None,
                ref_prod_e,
                used_symmetry_copy=bool(
                    images and images[-1].info.get("scgo_symmetry_copy")
                ),
            )
            validate_initial_neb_energy_profile(
                energies,
                reference_reactant_energy=float(minima[i][0]),
                reference_product_energy=ref_prod_e,
                min_saddle_prominence=neb_cfg.min_saddle_prominence,
                max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
            )
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
        except SCGOValidationError as exc:
            logger.debug(
                "Adsorbate pair %s_%s dropped during IDPP energy screen: %s",
                i,
                j,
                exc,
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
            min_saddle_prominence=(
                0.0
                if neb_cfg.min_saddle_prominence is None
                else float(neb_cfg.min_saddle_prominence)
            ),
        )
        if priority[0] <= 0:
            continue
        if images:
            images[-1].info["scgo_band_energy_verified"] = True
        ranked.append((priority, _reposition_hop_bucket(images), i, j, images))

    energy_tracker.raise_if_all_failed(
        n_energy_ok + energy_tracker.count,
        label="IDPP energy screen",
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
    robust = [item for item in ranked if item[0][0] >= 2]
    kept = [
        (i, j, images) for _priority, _hop_b, i, j, images in ranked[: int(max_pairs)]
    ]
    log_info_v(
        logger,
        "Adsorbate IDPP priority screen: %s kept "
        "(%d robust-interior candidates in pool)",
        format_count_of(len(kept), len(pairs), after="pairs"),
        len(robust),
        verbosity=verbosity,
    )
    return kept


def _backfill_pairs_by_geometry(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Any]],
    *,
    max_pairs: int,
    neb_cfg: NebRunConfig,
    rng: Any,
    logger: Any,
    verbosity: int = 1,
    calculator: Any | None = None,
) -> list[tuple[int, int, list[Any]]]:
    """CPU-only geometry backfill collecting up to ``max_pairs`` valid IDPP bands."""
    kept: list[tuple[int, int, list[Any]]] = []
    backfill_tracker = UnexpectedPairErrorTracker()
    for i, j in pairs:
        try:
            images = _build_validated_neb_band_from_cfg(
                minima[i][1],
                minima[j][1],
                neb_cfg,
                rng=rng,
                verbosity=verbosity,
                calculator=calculator,
            )
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
        except SCGOValidationError as exc:
            logger.debug(
                "Pair %s_%s dropped during CPU geometry backfill: %s",
                i,
                j,
                exc,
            )
            continue
        except _UNEXPECTED_PAIR_ERRORS as exc:
            backfill_tracker.record(exc)
            logger.error(
                "Unexpected error for pair %s_%s during CPU geometry backfill: %s: %s",
                i,
                j,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=logger)
            continue
        kept.append((i, j, images))
        if len(kept) >= int(max_pairs):
            break
    backfill_tracker.raise_if_all_failed(
        len(kept) + backfill_tracker.count,
        label="CPU geometry backfill",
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
) -> list[dict[str, Any]]:
    """Run NEBs sequentially via :func:`find_transition_state`.

    Without TorchSim a single ASE calculator is built and reused across pairs;
    the TorchSim path instead shares one ``TorchSimBatchRelaxer`` across all
    pairs (reusing ``relaxer`` when supplied by the caller).
    ``prebuilt_bands`` maps ``(i, j)`` to IDPP-screen images (with cached forces)
    so NEB can skip a second interpolation and single-point.
    """
    ts_results: list[dict[str, Any]] = []
    system_type = neb_cfg.system_type
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )
    error_tracker = UnexpectedPairErrorTracker()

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

            resumed = resume_completed_pair(
                pair_dir,
                pair_id,
                minima,
                i,
                j,
                system_type=system_type,
                ts_target_mode=neb_cfg.ts_target_mode,
                freeze_core_geometry=neb_cfg.freeze_core_geometry,
                require_first_order_saddle=eff_require_first_order_saddle,
            )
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
            band_geom_verified = bool(
                prebuilt_for_pair
                and prebuilt_for_pair[-1].info.get("scgo_band_geom_verified")
            )
            if band_geom_verified and prebuilt_for_pair is not None:
                react_ep, prod_ep = prebuilt_for_pair[0], prebuilt_for_pair[-1]
            else:
                try:
                    react_ep, prod_ep = prepare_neb_endpoints(atoms_i, atoms_j, neb_cfg)
                except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
                    raise
                except _PAIR_HANDLED_ERRORS as e:
                    is_val = isinstance(e, SCGOValidationError)
                    if not is_val:
                        error_tracker.record(e)
                        logger.error(
                            "Unexpected error preparing NEB endpoints for pair %s: %s: %s",
                            pair_id,
                            type(e).__name__,
                            e,
                            exc_info=True,
                        )
                        release_gpu_memory(logger=logger)
                    ts_results.append(
                        record_skipped_pair(
                            neb_cfg,
                            minima,
                            i,
                            j,
                            pair_dir=pair_dir,
                            pair_id=pair_id,
                            reactant_energy=energy_i,
                            product_energy=energy_j,
                            error=str(e),
                            use_torchsim=use_torchsim,
                            verbosity=verbosity,
                            save_fn=save_neb_result,
                            status="skipped" if is_val else "failed",
                        )
                    )
                    continue

            calculator: Any = None
            if not use_torchsim:
                if shared_ase_calc is None:
                    shared_ase_calc = calculator_class(**calculator_kwargs)
                calculator = shared_ase_calc
                react_ep.calc = calculator
                prod_ep.calc = calculator

            try:
                if prebuilt_for_pair is None:
                    react_ep, prod_ep = align_and_polish_frozen_core_pair(
                        react_ep,
                        prod_ep,
                        neb_cfg,
                        relaxer=shared_relaxer if use_torchsim else None,
                        calculator=calculator,
                    )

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
                    prebuilt_images=prebuilt_for_pair,
                    require_first_order_saddle=eff_require_first_order_saddle,
                    hessian_max_mobile=eff_hessian_max_mobile,
                )
                unexpected_err = result.pop("_unexpected_error", None)
                if isinstance(unexpected_err, Exception):
                    error_tracker.record(unexpected_err)
            except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
                raise
            except _PAIR_HANDLED_ERRORS as e:
                is_val = isinstance(e, SCGOValidationError)
                if not is_val:
                    error_tracker.record(e)
                    logger.error(
                        "Unexpected error while finding TS for pair %s: %s: %s",
                        pair_id,
                        type(e).__name__,
                        e,
                        exc_info=True,
                    )
                    release_gpu_memory(logger=logger)
                    if is_cuda_oom_error(e):
                        logger.warning(
                            "Detected CUDA OOM for pair %s; freed cached GPU memory",
                            pair_id,
                        )
                result = make_ts_result_from_config(
                    neb_cfg,
                    pair_id=pair_id,
                    use_torchsim=use_torchsim,
                    reactant_energy=energy_i,
                    product_energy=energy_j,
                    error=str(e),
                )
                result["status"] = "skipped" if is_val else "failed"
            finally:
                _detach_calc(react_ep)
                _detach_calc(prod_ep)

            _detach_result_calculators(result)
            record_pair_result(
                result,
                minima,
                i,
                j,
                pair_dir=pair_dir,
                pair_id=pair_id,
                system_type=system_type,
                verbosity=verbosity,
                save_fn=save_neb_result,
            )
            ts_results.append(result)
    finally:
        if owns_ase_calc and shared_ase_calc is not None:
            del shared_ase_calc
        if use_torchsim and owns_relaxer and shared_relaxer is not None:
            del shared_relaxer
        release_gpu_memory(logger=logger)

    log_neb_search_summaries(
        logger,
        ts_results,
        verbosity=verbosity,
        run_dir=str(run_dir),
    )
    error_tracker.raise_if_all_attempted_failed(ts_results, label="TS")
    return ts_results


def _warn_on_surface_mobile_indices(
    minima: list[tuple[float, Any]],
    *,
    system_type: SystemType,
    n_slab: int = 0,
) -> None:
    r"""Log diagnostics when surface minima lack a usable mobile partition.

    When ``n_slab > 0`` (from ``surface_config``), pair comparison uses the slab
    prefix from the live surface template, not stored ``n_slab_atoms`` metadata.
    Warnings about ``all atoms mobile`` apply only when that partition is
    unavailable.
    """
    policy = get_system_policy(system_type)
    if not policy.uses_surface:
        return

    slab_n = int(n_slab) if n_slab > 0 else None
    sample_count = min(3, len(minima))
    for i in range(sample_count):
        for j in range(i + 1, sample_count):
            ai = minima[i][1]
            aj = minima[j][1]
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
    """Reject successful TS results that violate supported-deposit geometry.

    When a result is demoted, rewrite ``pair_*/neb_*_metadata.json`` under
    ``run_dir`` so resume cannot reload a stale success.
    """
    if surface_config is None:
        return
    policy = get_system_policy(system_type)
    if not (policy.uses_surface and policy.needs_supported_deposit_validation):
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
        demoted = False
        for label, key in checks:
            atoms = result.get(key)
            if atoms is None:
                result["status"] = "failed"
                result["neb_converged"] = False
                result["error"] = f"Missing {label} structure for surface TS validation"
                demoted = True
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
                result["status"] = "failed"
                result["neb_converged"] = False
                result["error"] = f"{label} failed surface geometry validation: {exc}"
                demoted = True
                break
        if demoted and run_dir is not None:
            pair_id = str(result.get("pair_id") or "")
            if pair_id:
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
    parallel_neb_max_bands: int | None = None,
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
    """Run transition state search for clusters of given composition.

    Loads minima from previous global optimization searches, pairs nearby structures,
    and finds transition states connecting them using nudged elastic band (NEB) with
    IDPP (default) or linear interpolation for initial path generation.

    Prefer :func:`scgo.param_presets.get_ts_search_params` (or ``run_ts_search`` /
    ``run_go_ts``) for production defaults: shared ``neb_fmax=0.05``, climbing
    image (``neb_climb=True``), ``"auto"`` NEB band resolution
    (``neb_n_images="auto"``, ``neb_spring_constant="auto"``, ``neb_steps="auto"``,
    ``torchsim_max_steps="auto"``), and parallel TorchSim NEB with live VRAM
    batch sizing (``parallel_neb_max_bands=None``,
    ``parallel_neb_max_batch_atoms="auto"``) across every system type;
    ``energy_gap_threshold`` defaults to ``0.75`` for adsorbates, ``4.0`` on
    bare ``surface``, and ``2.0`` on bare clusters. NEB knobs left as ``None``
    resolve from :func:`~scgo.param_presets.get_ts_defaults`.
    ``use_parallel_neb`` defaults to ``True`` whenever TorchSim is enabled
    (``None`` → on with TorchSim, off without).

    Args:
        composition: List of atomic symbols for the mobile region. For high-level
            ``run_go_ts`` / ``run_ts_search`` with ``*_adsorbate`` types, pass
            core-only symbols plus ``adsorbates=``; the runner supplies the full
            mobile composition here. For surface types without explicit adsorbate
            blocks, this is the supported cluster on the slab.
        output_dir: Campaign root directory. TS results are written to
            ``{path_key}_ts_results/`` as a sibling of ``{path_key}_searches/``.
            If None, uses the current working directory.
        searches_dir: Optional explicit path to the GO searches directory
            (``{path_key}_searches/``). When set, minima are loaded from here
            instead of ``{output_dir}/{path_key}_searches``.
        params: Dictionary of run parameters including:
            - "calculator": Calculator name (e.g., "MACE", "EMT"). Required.
            - "calculator_kwargs": Optional kwargs for calculator initialization.
            Other fields are ignored.
        seed: Integer seed for random number generation. Default None.
        verbosity: Logging verbosity (0=quiet, 1=normal, 2=debug, 3=trace). Default 1.
        max_pairs: Maximum number of structure pairs to evaluate. If None, evaluates all pairs.
        energy_gap_threshold: Only pair structures with energy gap below this threshold (eV).
            ``None`` selects the system-aware preset (``2.0`` bare clusters /
            ``4.0`` bare ``surface`` / ``0.75`` adsorbate).
            Pass ``float("inf")`` to disable the gap filter.
        similarity_tolerance: Cumulative difference tolerance for structure comparison.
        similarity_pair_cor_max: Maximum single distance difference tolerance for similarity.
        pair_core_rms_max: Hard max core RMS (Å) for adsorbate+core pair gating.
        pair_score_gap_center: Preferred endpoint energy gap (eV) for ranking.
        pair_score_gap_width: Gaussian width (eV) around the preferred gap.
        pair_score_cum_scale: Scale (Å) for distinctness / adsorbate-hop ranking.
        pair_score_mismatch_scale: Scale (Å) for fingerprint ``max_diff`` ranking.
        pair_score_core_rms_scale: Scale (Å) for soft core-RMS ranking.
        pair_score_w_gap: Ranking weight for the energy-gap term.
        pair_score_w_distinct: Ranking weight for distinctness / adsorbate hop.
        pair_score_w_mismatch: Ranking weight for fingerprint mismatch.
        pair_score_w_core: Ranking weight for core RMS (adsorbate+core only).
        neb_n_images: Number of intermediate NEB images, or ``"auto"`` (preset
            default; arc-length scaled, floored at ``5`` bare / ``7`` adsorbate).
        neb_spring_constant: Spring constant for NEB band (eV/Å²), or ``"auto"``
            (preset default; covalent-radius scaled).
        neb_fmax: Maximum force convergence for NEB (eV/Å). ``None`` selects the
            shared preset (``0.05`` across all system types).
        neb_steps: Maximum NEB optimization steps, or ``"auto"`` (preset default;
            composition, image-count, and ``fmax`` scaled).
        neb_climb: Use climbing image NEB for better TS convergence. ``None``
            selects the system-aware preset (``True`` across all system types).
        neb_interpolation_method: Path interpolation method ('idpp' or 'linear'). Default 'idpp'.
        neb_interpolation_mic: If True, use minimum-image convention for NEB path
            interpolation. Use for periodic cells (e.g. slabs). Default False.
        neb_tangent_method: ASE NEB tangent method.
        max_endpoint_mismatch: Optional Å geometric gate on comparator ``max_diff``;
            when set (all surface and adsorbate presets), also enables pair
            oversampling and pre-NEB path/energy checks.
        neb_prescreen_clash_distance: Covalent scale for the interior-image
            prescreen. ``None`` uses the preset (0.4). A mobile pair closer than
            this times ``(r_i + r_j)`` is rejected.
        use_torchsim: Use TorchSim for GPU-efficient batched force evaluation
            (MACE/UMA/UPET only).
            Low-level default ``False``; presets set ``True``.
        use_parallel_neb: Batch multiple NEB bands (requires TorchSim). Default
            ``None`` resolves to ``True`` when ``use_torchsim=True`` (same as
            presets) and ``False`` otherwise. Explicit ``True`` without TorchSim
            raises.
        parallel_neb_max_bands: Cap concurrent bands inside parallel NEB
            (``None`` = no band cap, the preset default across all system types).
            Applied together with ``parallel_neb_max_batch_atoms``.
        parallel_neb_max_batch_atoms: Atom budget (sum of ``n_images * n_atoms``)
            for one fused parallel-NEB force batch. ``"auto"`` (preset default)
            or ``None`` calibrates dynamically against live VRAM; positive ints
            apply an explicit atom budget alongside ``parallel_neb_max_bands``.
        torchsim_params: Optional parameters for TorchSimBatchRelaxer when use_torchsim=True.
        surface_config: When set, the same :class:`scgo.surface.config.SurfaceSystemConfig`
            used for GA. Endpoint structures are copied per pair and slab
            constraints are applied to match GO behavior.
        adsorbate_definition: Optional; two-block mobile runs use blockwise NEB alignment
            when ``neb_align_endpoints`` is True.
        run_id: Optional existing TS run directory name under
            ``{path_key}_ts_results/``. When set, resumes that run and skips pairs
            whose ``neb_{pair_id}_metadata.json`` already has ``status="success"``.
            When ``None``, a new run id is generated.

    Returns:
        List of per-pair TS result dictionaries (one entry per selected pair,
        including skipped and failed pairs).

    Raises:
        SCGOValidationError: If the composition is invalid, ``params`` is missing
            or lacks ``"calculator"``, the calculator class cannot be located, or
            ``use_parallel_neb=True`` is requested without TorchSim.
    """
    configure_logging(verbosity)
    release_gpu_memory(logger=logger)
    adsorbate_definition = as_adsorbate_definition(adsorbate_definition)
    hessian_max_mobile = resolve_hessian_max_mobile(hessian_max_mobile)

    connectivity_factor = resolve_connectivity_factor(
        connectivity_factor,
        cluster_adsorbate_config=cluster_adsorbate_config,
        surface_config=surface_config,
    )

    system_policy = get_system_policy(system_type)
    # Direct callers omitting NEB knobs resolve them through the same shared
    # per-system preset resolver used by ``coerce_ts_params_to_runner_kwargs``.
    resolved_knobs = resolve_ts_neb_knobs(
        system_type,
        {
            "neb_n_images": neb_n_images,
            "neb_spring_constant": neb_spring_constant,
            "neb_fmax": neb_fmax,
            "neb_steps": neb_steps,
            "max_endpoint_mismatch": max_endpoint_mismatch,
            "parallel_neb_max_batch_atoms": parallel_neb_max_batch_atoms,
            "neb_climb": neb_climb,
            "neb_interpolation_method": neb_interpolation_method,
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

    def _opt_float(val: Any) -> float | None:
        return None if val is None else float(val)

    neb_n_images = (
        resolved_knobs["neb_n_images"]
        if isinstance(resolved_knobs["neb_n_images"], str)
        else int(resolved_knobs["neb_n_images"])
    )
    neb_spring_constant = (
        resolved_knobs["neb_spring_constant"]
        if isinstance(resolved_knobs["neb_spring_constant"], str)
        else float(resolved_knobs["neb_spring_constant"])
    )
    neb_fmax = float(resolved_knobs["neb_fmax"])
    neb_steps = resolved_knobs["neb_steps"]
    resolved_max_endpoint_mismatch: float | str | None = resolved_knobs[
        "max_endpoint_mismatch"
    ]
    resolved_batch_atoms: int | None = resolved_knobs["parallel_neb_max_batch_atoms"]
    parallel_neb_max_batch_atoms = resolved_batch_atoms
    neb_climb = bool(resolved_knobs["neb_climb"])
    neb_interpolation_method = str(resolved_knobs["neb_interpolation_method"])
    neb_align_endpoints = bool(resolved_knobs["neb_align_endpoints"])
    neb_perturb_sigma = float(resolved_knobs["neb_perturb_sigma"])
    neb_interpolation_mic = bool(resolved_knobs["neb_interpolation_mic"])
    neb_surface_cell_remap = bool(resolved_knobs["neb_surface_cell_remap"])
    neb_surface_max_lattice_shift = int(resolved_knobs["neb_surface_max_lattice_shift"])
    neb_prescreen_clash_distance = float(resolved_knobs["neb_prescreen_clash_distance"])
    resolved_min_saddle_prominence = _opt_float(resolved_knobs["min_saddle_prominence"])
    resolved_max_spurious_barrier = _opt_float(
        resolved_knobs["neb_max_spurious_barrier"]
    )
    binding_penetration_tolerance_a = float(
        resolved_knobs["binding_penetration_tolerance_a"]
    )
    layer_cluster_threshold_ang = resolved_knobs["layer_cluster_threshold_ang"]
    resolved_bond_tolerance_a = _opt_float(
        resolved_knobs["neb_interpolation_bond_tolerance_a"]
    )
    if energy_gap_threshold is None or is_auto_sentinel(energy_gap_threshold):
        energy_gap_threshold = default_energy_gap_threshold(
            system_policy.has_adsorbate,
            system_type=system_type,
        )
    else:
        energy_gap_threshold = float(energy_gap_threshold)
    validate_composition(
        composition,
        allow_empty=system_policy.slab_is_search_target
        and not system_policy.has_adsorbate,
    )
    validate_system_type_settings(
        system_type=system_type,
        surface_config=surface_config,
    )
    resolved_ts_target_mode = validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        param_prefix="ts",
    )
    if run_id is not None and str(run_id).strip():
        _validate_safe_id(str(run_id).strip(), "run_id")
    adsorbate_composition = list(composition)
    if system_policy.uses_surface:
        if surface_config is None:
            raise SCGOValidationError(
                f"surface_config is required for system_type={system_type!r}"
            )
        composition = full_adsorbate_slab_composition(
            adsorbate_composition, surface_config
        )
    if system_policy.neb_force_mic:
        neb_interpolation_mic = True
    if (
        system_policy.uses_surface
        and surface_config is not None
        and not surface_config.comparator_use_mic
    ):
        logger.warning(
            "comparator_use_mic=False affects GO comparators only; TS "
            "dedupe/pairing/NEB force MIC for surface types (resolve_neb_mic)."
        )
    if not system_policy.uses_surface:
        neb_surface_cell_remap = False
    else:
        neb_surface_cell_remap = (
            system_policy.neb_surface_cell_remap and neb_surface_cell_remap
        )
    neb_n_slab = (
        len(surface_config.slab)
        if surface_config is not None and system_policy.uses_surface
        else 0
    )
    slab_search_partition = None
    if (
        system_policy.slab_is_search_target
        and surface_config is not None
        and system_policy.uses_surface
    ):
        from scgo.surface.partition import prepare_slab_search_surface_config

        surface_config, slab_search_partition = prepare_slab_search_surface_config(
            surface_config,
            layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        )
        # Match GA: fixed bottom layers are the NEB ``n_slab`` prefix; top
        # layers (+ adsorbates) remain mobile.
        neb_n_slab = int(slab_search_partition.n_fixed)
    neb_n_core_m, neb_n_ads_m, neb_ads_frag_lengths = resolve_neb_mobile_dims(
        system_type,
        adsorbate_composition,
        adsorbate_definition,
    )
    rng = ensure_rng(seed)

    if use_parallel_neb is True and not use_torchsim:
        raise SCGOValidationError("use_parallel_neb requires use_torchsim=True")

    path_key_formula = resolve_run_path_key(
        adsorbate_composition if system_policy.uses_surface else composition,
        system_type=system_type,
        adsorbate_definition=adsorbate_definition,
        surface_config=surface_config if system_policy.uses_surface else None,
    )
    formula = get_cluster_formula(composition)
    _campaign_root, minima_dir, ts_results_root = resolve_ts_campaign_paths(
        output_dir,
        path_key_formula,
        searches_dir=searches_dir,
    )

    if params is None:
        raise SCGOValidationError(
            "params is required for transition-state search. Build with "
            "get_ts_search_params(system_type=...) or initialize_ts_params()."
        )
    if "calculator" not in params:
        raise SCGOValidationError(
            "params must include 'calculator'. Build with get_ts_search_params()."
        )
    calculator_name = str(params["calculator"])
    calculator_kwargs = params.get("calculator_kwargs") or {}

    use_torchsim, use_parallel_neb = resolve_ts_torchsim_flags(
        calculator_name,
        use_torchsim,
        use_parallel_neb,
    )

    calculator_class = get_calculator_class(calculator_name)

    log_info_v(
        logger, "Loading minima for composition %s", formula, verbosity=verbosity
    )

    minima_by_formula = load_minima_by_composition(
        str(minima_dir), composition, prefer_final_unique=True
    )
    loaded_minima_preview = minima_by_formula.get(formula, [])
    if loaded_minima_preview and len(loaded_minima_preview[0][1]) > neb_n_slab:
        mobile_ts_symbols = list(
            loaded_minima_preview[0][1].get_chemical_symbols()[neb_n_slab:]
        )
    elif adsorbate_composition:
        mobile_ts_symbols = list(adsorbate_composition)
    else:
        mobile_ts_symbols = list(composition[neb_n_slab:])

    # Validate similarity_pair_cor_max up front (including explicit floats / 'auto').
    resolve_pair_cor_max(
        similarity_pair_cor_max,
        symbols=mobile_ts_symbols,
        ts_mode=True,
    )

    _auto_imgs_preview, resolved_spring_default, resolved_steps_default = (
        resolve_neb_band_params(
            neb_n_images=neb_n_images,
            neb_spring_constant=neb_spring_constant,
            neb_steps=neb_steps,
            system_type=system_type,
            n_slab=neb_n_slab,
            fmax=float(neb_fmax),
            mobile_symbols=mobile_ts_symbols,
        )
    )
    if is_auto_sentinel(neb_spring_constant):
        neb_spring_constant = resolved_spring_default

    torchsim_params = {} if torchsim_params is None else dict(torchsim_params)
    raw_ts_max_steps = torchsim_params.get("max_steps")
    if is_auto_sentinel(raw_ts_max_steps, include_none=True):
        torchsim_params["max_steps"] = int(resolved_steps_default)

    run_context: dict[str, Any] = {
        "system_type": system_type,
        "calculator_name": calculator_name,
        "neb_fmax": neb_fmax,
        "neb_steps_resolved": int(resolved_steps_default),
        "neb_backend": "torchsim" if use_torchsim else "ase",
        "use_parallel_neb": use_parallel_neb,
        "parallel_neb_max_bands": parallel_neb_max_bands,
        "parallel_neb_max_batch_atoms": parallel_neb_max_batch_atoms,
        "neb_climb": neb_climb,
        "neb_interpolation_method": neb_interpolation_method,
        "neb_n_images": neb_n_images,
        "neb_spring_constant": neb_spring_constant,
        "neb_align_endpoints": neb_align_endpoints,
        "neb_perturb_sigma": neb_perturb_sigma,
        "neb_interpolation_mic": neb_interpolation_mic,
        "neb_surface_cell_remap": neb_surface_cell_remap,
        "neb_surface_max_lattice_shift": neb_surface_max_lattice_shift,
        "neb_tangent_method": neb_tangent_method,
        "ts_target_mode": resolved_ts_target_mode,
        "freeze_core_geometry": bool(freeze_core_geometry),
        "require_first_order_saddle": bool(require_first_order_saddle),
        "hessian_max_mobile": hessian_max_mobile,
    }
    if surface_config is not None:
        run_context["surface_slab_constraints"] = surface_slab_constraint_summary(
            surface_config
        )

    if not minima_by_formula:
        n_dbs = len(
            list_discovered_db_paths_with_run(str(minima_dir), composition=composition)
        )
        xyz_dir = Path(minima_dir) / "final_unique_minima"
        n_xyz = len(list(xyz_dir.glob("*.xyz"))) if xyz_dir.is_dir() else 0
        logger.error(
            "No minima found in %s (discovered_dbs=%d, "
            "final_unique_minima_xyz=%d). TS loads only DB rows tagged "
            "final_unique_minimum; XYZ under final_unique_minima is export-only.",
            minima_dir,
            n_dbs,
            n_xyz,
        )
        release_gpu_memory(logger=logger)
        return []

    minima = minima_by_formula.get(formula, [])

    # Type-aware uniqueness geometry shared by pre-pair minima filtering and
    # final TS clustering. Resolved twice with different gate sets (GO rule vs
    # TS similarity knobs); blocks/weights are identical, only tolerances vary.
    ts_minima_geo: ResolvedUniquenessGeometry | None = None
    ts_similarity_geo: ResolvedUniquenessGeometry | None = None
    active_ts_dedup_syms = (
        minima[0][1].get_chemical_symbols()[neb_n_slab:]
        if minima and len(minima[0][1]) > neb_n_slab
        else mobile_ts_symbols
    )
    resolved_ts_dedup_pair_cor = resolve_pair_cor_max(
        similarity_pair_cor_max,
        symbols=active_ts_dedup_syms,
        ts_mode=True,
    )
    if minima:
        # Adsorbate types without any split info (no definition, no NEB dims)
        # stay on the legacy trailing-window rule; everything else resolves.
        policy_has_ads = get_system_policy(system_type).has_adsorbate
        ads_info_available = (
            not policy_has_ads
            or adsorbate_definition is not None
            or neb_n_ads_m is not None
        )
        if ads_info_available:
            common_geo_kwargs: dict[str, Any] = {
                "system_type": system_type,
                "n_atoms": len(minima[0][1]),
                "surface_config": surface_config,
                "adsorbate_definition": adsorbate_definition,
            }
            ts_minima_geo = resolve_uniqueness_geometry(**common_geo_kwargs)
            if dedupe_ts or tag_ts_in_db:
                ts_similarity_geo = resolve_uniqueness_geometry(
                    settings=UniquenessSettings(
                        comparator_tol=similarity_tolerance,
                        comparator_pair_cor_max=resolved_ts_dedup_pair_cor,
                    ),
                    **common_geo_kwargs,
                )

    if dedupe_minima:
        original_count = len(minima)
        # Match NEB MIC geometry (resolve_neb_mic), not GA comparator knob.
        ts_dedupe_mic = resolve_neb_mic(system_type)
        if slab_search_partition is not None and minima:
            # Slab-target types fingerprint only the [fixed | MOBILE] tail
            # (top layers + adsorbates), matching GO-phase semantics
            # (run_trials ``search_mobile_count`` / core.py:844-847): frozen
            # bottom layers cannot move, so their geometry must not gate
            # pre-pair uniqueness nor dilute the cumulative difference.
            dedupe_n_top = max(
                1, len(minima[0][1]) - int(slab_search_partition.n_fixed)
            )
        else:
            # Match GA ``n_to_optimize``: trailing mobile atoms (core +
            # adsorbates).
            dedupe_n_top = len(adsorbate_composition)
            if neb_n_core_m is not None and neb_n_ads_m is not None:
                dedupe_n_top = int(neb_n_core_m) + int(neb_n_ads_m)
        resolved_minima_e_tol = resolve_energy_tolerance(
            minima_energy_tolerance,
            fmax=float(neb_fmax),
            n_mobile=max(1, dedupe_n_top),
        )
        minima = filter_unique_minima(
            minima,
            resolved_minima_e_tol,
            n_top=dedupe_n_top,
            mic=ts_dedupe_mic,
            **_block_dedupe_kwargs(ts_minima_geo),
            comparator_tol=(
                ts_minima_geo.settings.comparator_tol
                if ts_minima_geo
                else DEFAULT_COMPARATOR_TOL
            ),
            comparator_pair_cor_max=(
                ts_minima_geo.settings.comparator_pair_cor_max
                if ts_minima_geo
                else "auto"
            ),
            supported_deposit=(
                system_type in {"surface_cluster", "surface_cluster_adsorbate"}
            ),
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
        release_gpu_memory(logger=logger)
        return []

    log_info_v(
        logger,
        "Found %d minima for %s",
        len(minima),
        formula,
        verbosity=verbosity,
    )
    # Surface adsorbate on a searchable top layer: run metadata / resolve dims
    # only know the adsorbate fragment (e.g. OH → n_ads=2, n_core=0). Infer the
    # middle mobile-slab block as the NEB "core" so layout is
    # [fixed | top_layer | adsorbate] for pairing, hop gates, and FixBondLengths.
    if (
        slab_search_partition is not None
        and neb_n_ads_m is not None
        and int(neb_n_ads_m) > 0
        and minima
        and (neb_n_core_m is None or int(neb_n_core_m) == 0)
    ):
        inferred_core = len(minima[0][1]) - int(neb_n_slab) - int(neb_n_ads_m)
        if inferred_core > 0:
            neb_n_core_m = inferred_core
            log_info_v(
                logger,
                "Inferred n_core_mobile=%d for slab-search adsorbate "
                "(n_slab=%d n_ads=%d n_atoms=%d)",
                neb_n_core_m,
                neb_n_slab,
                neb_n_ads_m,
                len(minima[0][1]),
                verbosity=verbosity,
            )
    if neb_align_endpoints:
        log_debug_v(
            logger,
            "NEB endpoint alignment enabled (align=%s, mic=%s, cell_remap=%s)",
            neb_align_endpoints,
            neb_interpolation_mic,
            neb_surface_cell_remap,
            verbosity=verbosity,
        )
    _warn_on_surface_mobile_indices(minima, system_type=system_type, n_slab=neb_n_slab)

    # Adsorbate: oversample for IDPP re-rank. Bare: select cap is the NEB budget.
    pair_select_cap = resolve_ts_pair_select_cap(
        max_pairs,
        max_endpoint_mismatch=resolved_max_endpoint_mismatch,
    )
    pairs = select_structure_pairs(
        minima,
        max_pairs=pair_select_cap,
        energy_gap_threshold=energy_gap_threshold,
        similarity_tolerance=similarity_tolerance,
        similarity_pair_cor_max=similarity_pair_cor_max,
        surface_aware=bool(system_policy.uses_surface),
        use_mic=resolve_neb_mic(system_type),
        n_slab=neb_n_slab if neb_n_slab > 0 else None,
        max_endpoint_mismatch=resolved_max_endpoint_mismatch,
        adsorbate_aware=bool(system_policy.has_adsorbate),
        n_core_mobile=neb_n_core_m,
        n_adsorbate_mobile=neb_n_ads_m,
        ts_target_mode=resolved_ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        system_type=system_type,
        pair_core_rms_min=pair_core_rms_min,
        pair_core_rms_max=pair_core_rms_max,
        pair_ads_hop_min=pair_ads_hop_min,
        pair_ads_hop_max=pair_ads_hop_max,
        pair_score_gap_center=pair_score_gap_center,
        pair_score_gap_width=pair_score_gap_width,
        pair_score_cum_scale=pair_score_cum_scale,
        pair_score_mismatch_scale=pair_score_mismatch_scale,
        pair_score_core_rms_scale=pair_score_core_rms_scale,
        pair_score_w_gap=pair_score_w_gap,
        pair_score_w_distinct=pair_score_w_distinct,
        pair_score_w_mismatch=pair_score_w_mismatch,
        pair_score_w_core=pair_score_w_core,
        max_lattice_shift=neb_surface_max_lattice_shift,
    )

    if not pairs:
        logger.error("No suitable pairs found for TS search")
        release_gpu_memory(logger=logger)
        return []

    neb_cfg = NebRunConfig(
        neb_n_images=neb_n_images,
        neb_spring_constant=neb_spring_constant,
        neb_fmax=neb_fmax,
        neb_steps=neb_steps,
        neb_climb=neb_climb,
        neb_interpolation_method=neb_interpolation_method,
        neb_align_endpoints=neb_align_endpoints,
        neb_perturb_sigma=neb_perturb_sigma,
        neb_interpolation_mic=neb_interpolation_mic,
        neb_tangent_method=neb_tangent_method,
        neb_surface_cell_remap=neb_surface_cell_remap,
        neb_surface_max_lattice_shift=neb_surface_max_lattice_shift,
        n_slab=neb_n_slab,
        n_core_mobile=neb_n_core_m,
        n_adsorbate_mobile=neb_n_ads_m,
        adsorbate_fragment_lengths=neb_ads_frag_lengths,
        max_endpoint_mismatch=resolved_max_endpoint_mismatch,
        neb_prescreen_clash_distance=neb_prescreen_clash_distance,
        min_saddle_prominence=resolved_min_saddle_prominence,
        neb_max_spurious_barrier=resolved_max_spurious_barrier,
        layer_cluster_threshold_ang=layer_cluster_threshold_ang,
        neb_interpolation_bond_tolerance_a=resolved_bond_tolerance_a,
        adsorbate_definition=adsorbate_definition,
        connectivity_factor=cast(ConnectivityFactorInput | None, connectivity_factor),
        allow_cluster_fragmentation=allow_cluster_fragmentation,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
        system_type=system_type,
        surface_config=surface_config,
        torchsim_params=torchsim_params,
        cluster_adsorbate_config=cluster_adsorbate_config,
        parallel_neb_max_batch_atoms=resolved_batch_atoms,
        ts_target_mode=resolved_ts_target_mode,
        freeze_core_geometry=bool(freeze_core_geometry),
        pair_core_rms_min=(
            None if isinstance(pair_core_rms_min, _Unset) else pair_core_rms_min
        ),
        pair_core_rms_max=(
            None if isinstance(pair_core_rms_max, _Unset) else pair_core_rms_max
        ),
        pair_ads_hop_min=(
            None if isinstance(pair_ads_hop_min, _Unset) else pair_ads_hop_min
        ),
        pair_ads_hop_max=(
            None if isinstance(pair_ads_hop_max, _Unset) else pair_ads_hop_max
        ),
        require_first_order_saddle=bool(require_first_order_saddle),
        hessian_max_mobile=hessian_max_mobile,
        binding_penetration_tolerance_a=binding_penetration_tolerance_a,
    )

    resumed_prefix_pairs: list[tuple[int, int]] = []
    pairs_to_screen: list[tuple[int, int]] = list(pairs)
    remaining_budget: int | None = (
        int(max_pairs) if (max_pairs is not None and int(max_pairs) > 0) else None
    )
    if run_id is not None and str(run_id).strip():
        cand_dir = _resolve_child_under(
            ts_results_root, _validate_safe_id(str(run_id).strip(), "run_id"), "run_id"
        )
        if cand_dir.is_dir():
            unresumed: list[tuple[int, int]] = []
            for i_p, j_p in pairs:
                resumed = resume_completed_pair(
                    cand_dir / f"pair_{i_p}_{j_p}",
                    f"{i_p}_{j_p}",
                    minima,
                    i_p,
                    j_p,
                    system_type=system_type,
                    ts_target_mode=neb_cfg.ts_target_mode,
                    freeze_core_geometry=neb_cfg.freeze_core_geometry,
                    require_first_order_saddle=bool(require_first_order_saddle),
                )
                (resumed_prefix_pairs if resumed is not None else unresumed).append(
                    (i_p, j_p)
                )
            if resumed_prefix_pairs:
                if (
                    remaining_budget is not None
                    and len(resumed_prefix_pairs) >= remaining_budget
                ):
                    pairs = resumed_prefix_pairs[:remaining_budget]
                    resumed_prefix_pairs, pairs_to_screen, remaining_budget = (
                        list(pairs),
                        [],
                        0,
                    )
                else:
                    pairs_to_screen = unresumed
                    if remaining_budget is not None:
                        remaining_budget -= len(resumed_prefix_pairs)

    # The adsorbate IDPP priority screen needs a TorchSim relaxer, and the
    # parallel NEB runner can reuse the same one. Build it at most once, and only
    # when something will actually use it: the serial path builds and owns its own
    # relaxer inside _run_serial_neb_search.
    all_pairs_resumed = bool(
        resumed_prefix_pairs
        and (
            (remaining_budget is not None and remaining_budget <= 0)
            or not pairs_to_screen
        )
    )
    needs_idpp_screen = (
        use_torchsim
        and resolved_max_endpoint_mismatch is not None
        and remaining_budget is not None
        and remaining_budget > 0
        and len(pairs_to_screen) > remaining_budget
    )
    shared_relaxer: Any = None
    shared_ase_calc: Any = None
    parallel_meta: dict[str, float] = {}
    try:
        if (
            use_torchsim
            and not all_pairs_resumed
            and (use_parallel_neb or needs_idpp_screen)
        ):
            shared_relaxer = build_ts_torchsim_relaxer(neb_cfg=neb_cfg, minima=minima)

        prebuilt_bands: dict[tuple[int, int], list[Any]] = {}
        if needs_idpp_screen and remaining_budget is not None:
            screened = _prioritize_adsorbate_pairs_by_idpp(
                pairs_to_screen,
                minima,
                max_pairs=remaining_budget,
                relaxer=shared_relaxer,
                neb_cfg=neb_cfg,
                rng=rng,
                logger=logger,
                verbosity=verbosity,
            )

            if not screened and not resumed_prefix_pairs:
                logger.error(
                    "No pairs survived IDPP priority screening for TS search. "
                    "Relax neb_prescreen_clash_distance=%.3f (covalent scale), "
                    "neb_max_spurious_barrier=%r eV, and/or "
                    "min_saddle_prominence=%r eV "
                    "(or raise max_pairs / inspect pair debug logs).",
                    neb_prescreen_clash_distance,
                    resolved_max_spurious_barrier,
                    resolved_min_saddle_prominence,
                )
                return []
            pairs = resumed_prefix_pairs + [(i, j) for i, j, _images in screened]
            prebuilt_bands = {(i, j): images for i, j, images in screened}
        elif (
            not use_torchsim
            and resolved_max_endpoint_mismatch is not None
            and remaining_budget is not None
            and remaining_budget > 0
            and len(pairs_to_screen) > remaining_budget
        ):
            if freeze_core_geometry:
                shared_ase_calc = calculator_class(**calculator_kwargs)
            geo_screened = _backfill_pairs_by_geometry(
                pairs_to_screen,
                minima,
                max_pairs=remaining_budget,
                neb_cfg=neb_cfg,
                rng=rng,
                logger=logger,
                verbosity=verbosity,
                calculator=shared_ase_calc,
            )
            if not geo_screened and not resumed_prefix_pairs:
                logger.error(
                    "No pairs survived CPU geometry screening for TS search. "
                    "Relax neb_prescreen_clash_distance=%.3f (covalent scale) "
                    "and/or max_endpoint_mismatch=%r "
                    "(or raise max_pairs / inspect pair debug logs).",
                    neb_prescreen_clash_distance,
                    resolved_max_endpoint_mismatch,
                )
                return []
            pairs = resumed_prefix_pairs + [(i, j) for i, j, _images in geo_screened]
            prebuilt_bands = {(i, j): images for i, j, images in geo_screened}
        if max_pairs is not None and int(max_pairs) > 0:
            pairs = pairs[: int(max_pairs)]
            if prebuilt_bands:
                prebuilt_bands = {
                    key: prebuilt_bands[key] for key in pairs if key in prebuilt_bands
                }

        log_info_v(
            logger,
            "Selected %d structure pairs for TS search",
            len(pairs),
            verbosity=verbosity,
        )

        run_id = ensure_run_id(run_id, verbosity=verbosity, logger=logger)
        run_id = _validate_safe_id(run_id, "run_id")
        run_dir = _resolve_child_under(ts_results_root, run_id, "run_id")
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

        t_ts0 = perf_counter()
        if use_parallel_neb:
            # Always use the parallel runner when requested; live VRAM atom batching
            # (`parallel_neb_max_batch_atoms="auto"`) keeps large slab cells OOM-safe.
            ts_results, parallel_meta = run_parallel_neb_search(
                pairs,
                minima,
                neb_cfg=neb_cfg,
                run_dir=run_dir,
                rng=rng,
                parallel_neb_max_bands=parallel_neb_max_bands,
                relaxer=shared_relaxer,
                verbosity=verbosity,
                prebuilt_bands=prebuilt_bands or None,
                require_first_order_saddle=require_first_order_saddle,
                hessian_max_mobile=hessian_max_mobile,
            )
        else:
            ts_results = _run_serial_neb_search(
                pairs,
                minima,
                neb_cfg=neb_cfg,
                run_dir=run_dir,
                calculator_class=calculator_class,
                calculator_kwargs=calculator_kwargs,
                rng=rng,
                use_torchsim=use_torchsim,
                verbosity=verbosity,
                write_timing_json=write_timing_json,
                prebuilt_bands=prebuilt_bands or None,
                relaxer=shared_relaxer,
                shared_ase_calc=shared_ase_calc,
                require_first_order_saddle=require_first_order_saddle,
                hessian_max_mobile=hessian_max_mobile,
            )
    finally:
        shared_ase_calc = None
        shared_relaxer = None
        release_gpu_memory(logger=logger)

    _apply_surface_ts_geometry_gate(
        ts_results,
        surface_config=surface_config,
        system_type=system_type,
        adsorbate_definition=adsorbate_definition,
        validation=StructureValidationPolicy(
            connectivity_factor=connectivity_factor,
            cluster_adsorbate_config=cluster_adsorbate_config,
            allow_cluster_fragmentation=allow_cluster_fragmentation,
            allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
            enforce_adsorbate_subgraph_integrity=enforce_adsorbate_subgraph_integrity,
            binding_penetration_tolerance_a=binding_penetration_tolerance_a,
            n_slab_deposit=(
                int(slab_search_partition.n_fixed)
                if slab_search_partition is not None
                else None
            ),
        ),
        run_dir=run_dir,
        verbosity=verbosity,
    )

    ts_phase_wall = perf_counter() - t_ts0
    neb_sum = float(parallel_meta.get("neb_batch_optimization_s", 0.0))
    if neb_sum <= 0.0:
        logger.debug(
            "Timing key neb_batch_optimization_s unavailable; "
            "summing per-pair NEB timings"
        )
        neb_sum = sum_neb_seconds_from_ts_results(ts_results)
    ts_rollup: dict[str, Any] = {
        "kind": "neb",
        "total_wall_s": ts_phase_wall,
        "neb_optimization_s": neb_sum,
        "cpu_non_relax_s": max(0.0, ts_phase_wall - neb_sum),
    }
    log_timing_summary(
        logger,
        "ts_search",
        ts_rollup,
        verbosity=verbosity,
    )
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
                        "n_success": sum(
                            1 for r in ts_results if r.get("status") == "success"
                        ),
                    },
                    "parallel_batch_s": parallel_meta,
                },
            ),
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
    )

    if dedupe_ts or tag_ts_in_db:
        unique_ts = write_final_unique_ts(
            ts_results,
            str(ts_results_root),
            composition,
            energy_tolerance=ts_energy_tolerance,
            similarity_tolerance=similarity_tolerance,
            similarity_pair_cor_max=resolved_ts_dedup_pair_cor,
            minima=minima,
            minima_base_dir=str(minima_dir),
            run_context=run_context,
            surface_aware=system_policy.uses_surface,
            n_slab=neb_n_slab if neb_n_slab > 0 else None,
            path_key=path_key_formula,
            require_first_order_saddle=require_first_order_saddle,
            **_block_dedupe_kwargs(ts_similarity_geo),
        )

        if tag_ts_in_db and unique_ts:
            tag_unique_ts_in_databases(unique_ts, minima, str(minima_dir))

    num_success = sum(1 for r in ts_results if r.get("status") == "success")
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
    # ``params`` and ``system_type`` are named arguments of this function and are
    # forwarded explicitly below; duplicates inside ``ts_kwargs`` (e.g. from
    # ``coerce_ts_params_to_runner_kwargs``) would raise ``TypeError`` at the
    # ``**ts_kwargs`` expansion. The explicit arguments win.
    ts_kwargs.pop("system_type", None)
    ts_kwargs_params = ts_kwargs.pop("params", None)
    if params is None:
        params = ts_kwargs_params
    campaign_results: dict[str, list[dict[str, Any]]] = {}
    ads_def = as_adsorbate_definition(ts_kwargs.get("adsorbate_definition"))
    if ads_def is not None:
        ts_kwargs["adsorbate_definition"] = ads_def
    surface_cfg = ts_kwargs.get("surface_config")
    if not isinstance(surface_cfg, SurfaceSystemConfig):
        surface_cfg = None
    # Upfront config validation fails fast before the per-composition loop.
    validate_system_type_settings(system_type=system_type, surface_config=surface_cfg)
    if not isinstance(params, dict) or "calculator" not in params:
        raise SCGOValidationError(
            "params must be a dict containing 'calculator' for run_transition_state_campaign."
        )

    campaign_root = (
        str(Path(output_dir).expanduser().resolve()) if output_dir is not None else None
    )

    compositions_list = list(compositions)
    campaign_rng = (
        ensure_rng(seed) if (seed is not None and len(compositions_list) > 1) else None
    )

    for composition in compositions_list:
        comp_seed = (
            int(campaign_rng.integers(0, 2**63 - 1))
            if campaign_rng is not None
            else seed
        )
        path_key = resolve_run_path_key(
            composition,
            system_type=system_type,
            adsorbate_definition=ads_def,
            surface_config=surface_cfg,
        )
        log_info_v(
            logger,
            "Running TS search campaign for %s",
            path_key,
            verbosity=verbosity,
        )

        try:
            results = run_transition_state_search(
                composition,
                output_dir=campaign_root,
                params=params,
                seed=comp_seed,
                verbosity=verbosity,
                system_type=system_type,
                **ts_kwargs,
            )
            campaign_results[path_key] = results
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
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
