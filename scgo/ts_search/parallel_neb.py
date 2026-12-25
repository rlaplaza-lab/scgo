"""Native TorchSim multi-band parallel NEB search runner."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms

from scgo.calculators import torchsim_helpers as _tsh
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import get_logger, log_debug_v, log_info_v
from scgo.utils.phase_logging import log_neb_search_summaries
from scgo.utils.ts_runner_kwargs import NebRunConfig

from .neb_endpoints import prepare_neb_endpoints
from .neb_surface import ensure_symmetry_copy_energy
from .transition_state import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    UnexpectedPairErrorTracker,
    _detach_calc,
    _finalize_neb_result,
    _image_has_cached_forces,
    _image_potential_energy,
    _is_torchsim_band_unusable,
    _make_neb_hessian_evaluators,
    _resolve_saddle_gate_opts,
    _Unset,
    align_and_polish_frozen_core_pair,
    attach_singlepoint_from_relax_output,
    build_ts_torchsim_relaxer,
    build_validated_neb_band_from_cfg,
    evaluate_bands_single_point,
    interpolate_path,
    make_ts_result_from_config,
    neb_two_stage_barrier_floor,
    neb_uses_two_stage_climb,
    record_pair_result,
    record_skipped_pair,
    resolve_neb_band_params,
    resume_completed_pair,
    save_neb_result,
    should_prescreen_neb_energy_profile,
    validate_initial_neb_energy_profile,
    validate_initial_neb_path,
)

_MISSING_PAIR_RESULT = "Parallel NEB produced a missing pair result"

logger = get_logger(__name__)


def normalize_parallel_neb_band_cap(parallel_neb_max_bands: int | None) -> int | None:
    """Return a positive int band cap, or ``None`` when disabled."""
    if parallel_neb_max_bands is not None and int(parallel_neb_max_bands) > 0:
        return int(parallel_neb_max_bands)
    return None


def run_parallel_neb_search(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Atoms]],
    *,
    neb_cfg: NebRunConfig,
    run_dir: Path,
    rng: np.random.Generator | None,
    parallel_neb_max_bands: int | None = None,
    relaxer: Any | None = None,
    verbosity: int = 1,
    prebuilt_bands: dict[tuple[int, int], list[Atoms]] | None = None,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run candidate pairs through native TorchSim multi-band CI-NEB.

    Prepares and geometry-validates bands on CPU, runs one batched single-point
    energy pre-screen when enabled, optimizes all surviving bands via
    :meth:`~scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer.relax_neb_bands`
    (grouped ``SimState.group_idx`` + ``InFlightAutoBatcher`` + OOM split retry),
    and finalizes/persists each pair result.
    """
    t_parallel0 = perf_counter()
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )
    system_type = neb_cfg.system_type
    sample_mob_syms = (
        minima[0][1].get_chemical_symbols()[max(0, int(neb_cfg.n_slab)) :]
        if minima
        else []
    )
    _default_imgs, spring_constant_f, default_neb_steps_i = resolve_neb_band_params(
        neb_n_images=neb_cfg.neb_n_images,
        neb_spring_constant=neb_cfg.neb_spring_constant,
        neb_steps=neb_cfg.neb_steps,
        system_type=system_type,
        n_slab=neb_cfg.n_slab,
        fmax=float(neb_cfg.neb_fmax),
        mobile_symbols=sample_mob_syms,
    )

    def _ensure_relaxer() -> Any:
        nonlocal relaxer
        if relaxer is None:
            relaxer = build_ts_torchsim_relaxer(
                neb_cfg=neb_cfg,
                neb_steps=default_neb_steps_i,
                minima=minima,
                relaxer_cls=_tsh.TorchSimBatchRelaxer,
            )
        return relaxer

    active_bands: list[list[Atoms]] = []
    neb_meta: list[tuple[int, int, int]] = []
    neb_two_stage: list[bool] = []
    neb_step_budgets: list[int] = []
    pair_results: list[dict[str, Any] | None] = [None] * len(pairs)
    error_tracker = UnexpectedPairErrorTracker()

    def _make_pair_ts_result(
        pair_id: str,
        *,
        react_e: float,
        prod_e: float,
        error: str | None = None,
    ) -> dict[str, Any]:
        return make_ts_result_from_config(
            neb_cfg,
            pair_id=pair_id,
            use_torchsim=True,
            use_parallel_neb=True,
            reactant_energy=react_e,
            product_energy=prod_e,
            error=error,
        )

    def _record_skipped(
        pair_ord: int,
        pair_id: str,
        i: int,
        j: int,
        react_e: float,
        prod_e: float,
        error: str,
    ) -> None:
        pair_results[pair_ord] = record_skipped_pair(
            neb_cfg,
            minima,
            i,
            j,
            pair_dir=run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            reactant_energy=react_e,
            product_energy=prod_e,
            error=error,
            use_torchsim=True,
            use_parallel_neb=True,
            verbosity=verbosity,
            save_fn=save_neb_result,
        )

    def _record_unexpected_failure(
        pair_ord: int,
        pair_id: str,
        i: int,
        j: int,
        react_e: float,
        prod_e: float,
        exc: Exception,
        stage: str,
    ) -> None:
        error_tracker.record(exc)
        logger.error(
            "Unexpected error during parallel NEB %s for pair %s: %s: %s",
            stage,
            pair_id,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        release_gpu_memory(logger=logger)
        pair_results[pair_ord] = record_skipped_pair(
            neb_cfg,
            minima,
            i,
            j,
            pair_dir=run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            reactant_energy=react_e,
            product_energy=prod_e,
            error=str(exc),
            use_torchsim=True,
            use_parallel_neb=True,
            verbosity=verbosity,
            save_fn=save_neb_result,
            status="failed",
        )

    setup_pairs: list[tuple[int, str, int, int, float, float, list[Atoms]]] = []
    for pair_ord, (i, j) in enumerate(pairs):
        pair_id = f"{i}_{j}"
        pair_dir = run_dir / f"pair_{pair_id}"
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
            log_debug_v(
                logger,
                "Skipping pair %s (resumed success)",
                pair_id,
                verbosity=verbosity,
            )
            pair_results[pair_ord] = resumed
            continue

        react_e = float(minima[i][0])
        prod_e = float(minima[j][0])
        prebuilt = None if prebuilt_bands is None else prebuilt_bands.get((i, j))
        try:
            band_relaxer = (
                _ensure_relaxer()
                if (prebuilt is None and neb_cfg.freeze_core_geometry)
                else relaxer
            )
            images = build_validated_neb_band_from_cfg(
                minima[i][1],
                minima[j][1],
                neb_cfg,
                rng=rng,
                verbosity=verbosity,
                relaxer=band_relaxer,
                prebuilt_band=prebuilt,
                prepare_endpoints_fn=prepare_neb_endpoints,
                align_polish_fn=align_and_polish_frozen_core_pair,
                interpolate_fn=interpolate_path,
                validate_path_fn=validate_initial_neb_path,
            )
            prod_e = float(
                images[-1].info.get("scgo_frozen_core_product_energy", prod_e)
            )
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
        except SCGOValidationError as e:
            _record_skipped(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue
        except _UNEXPECTED_PAIR_ERRORS as e:
            _record_unexpected_failure(
                pair_ord, pair_id, i, j, react_e, prod_e, e, "band setup"
            )
            continue
        setup_pairs.append((pair_ord, pair_id, i, j, react_e, prod_e, images))

    band_energy_lists: list[list[float] | None]
    if setup_pairs and should_prescreen_neb_energy_profile(
        neb_cfg.max_endpoint_mismatch,
        neb_cfg.min_saddle_prominence,
        neb_cfg.neb_max_spurious_barrier,
    ):
        need_eval_indices: list[int] = []
        band_energy_lists = [None] * len(setup_pairs)
        for setup_i, (_ord, _pid, _i, _j, _re, _pe, imgs) in enumerate(setup_pairs):
            if all(_image_has_cached_forces(img) for img in imgs):
                band_energy_lists[setup_i] = [
                    float(_image_potential_energy(img)) for img in imgs
                ]
            else:
                need_eval_indices.append(setup_i)
        if need_eval_indices:
            evaluated = evaluate_bands_single_point(
                [setup_pairs[i][6] for i in need_eval_indices],
                _ensure_relaxer(),
            )
            for local_i, setup_i in enumerate(need_eval_indices):
                band_energy_lists[setup_i] = evaluated[local_i]
    else:
        band_energy_lists = []

    product_sp_by_setup: dict[int, float] = {}
    sym_need_product: list[int] = []
    for setup_i, (_ord, _pid, _i, _j, _re, _pe, imgs) in enumerate(setup_pairs):
        if not imgs[-1].info.get("scgo_symmetry_copy") or imgs[-1].info.get(
            "scgo_band_energy_verified"
        ):
            continue
        band_e = band_energy_lists[setup_i] if band_energy_lists else None
        if band_e is not None:
            product_sp_by_setup[setup_i] = float(band_e[-1])
        elif _image_has_cached_forces(imgs[-1]):
            product_sp_by_setup[setup_i] = float(_image_potential_energy(imgs[-1]))
        else:
            sym_need_product.append(setup_i)
    if sym_need_product:
        ep_atoms = [setup_pairs[i][6][-1] for i in sym_need_product]
        ep_results = _ensure_relaxer().relax_batch(ep_atoms, steps=0)
        for setup_i, ep_img, (ep_energy, ep_relaxed) in zip(
            sym_need_product, ep_atoms, ep_results, strict=True
        ):
            attach_singlepoint_from_relax_output(
                ep_img, ep_energy, ep_relaxed, require_forces=False
            )
            product_sp_by_setup[setup_i] = float(ep_energy)

    for setup_i, (pair_ord, pair_id, i, j, react_e, prod_e, images) in enumerate(
        setup_pairs
    ):
        band_energies: list[float] | None = (
            band_energy_lists[setup_i] if band_energy_lists else None
        )
        energy_verified = bool(
            images and images[-1].info.get("scgo_band_energy_verified")
        )
        try:
            if not energy_verified:
                if setup_i in product_sp_by_setup:
                    ensure_symmetry_copy_energy(
                        product_sp_by_setup[setup_i],
                        prod_e,
                        used_symmetry_copy=True,
                    )
                if band_energies is not None:
                    validate_initial_neb_energy_profile(
                        band_energies,
                        reference_reactant_energy=react_e,
                        reference_product_energy=prod_e,
                        min_saddle_prominence=neb_cfg.min_saddle_prominence,
                        max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                    )
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
        except SCGOValidationError as e:
            _record_skipped(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue
        except _UNEXPECTED_PAIR_ERRORS as e:
            _record_unexpected_failure(
                pair_ord, pair_id, i, j, react_e, prod_e, e, "energy prescreen"
            )
            continue
        pair_n_imgs = max(1, len(images) - 2)
        _n_img_p, _k_p, pair_steps_i = resolve_neb_band_params(
            images[0],
            images[-1],
            neb_n_images=pair_n_imgs,
            neb_spring_constant=spring_constant_f,
            neb_steps=neb_cfg.neb_steps,
            system_type=system_type,
            n_slab=neb_cfg.n_slab,
            fmax=float(neb_cfg.neb_fmax),
            mic=bool(
                neb_cfg.neb_interpolation_mic
                and not images[-1].info.get("scgo_moiety_breaks_mic")
            ),
            mobile_symbols=sample_mob_syms,
        )
        pair_two_stage = neb_uses_two_stage_climb(
            neb_cfg.neb_climb,
            pair_steps_i,
            initial_energies=band_energies,
            min_interior_barrier=neb_two_stage_barrier_floor(
                neb_cfg.n_adsorbate_mobile
            ),
        )
        active_bands.append(images)
        neb_two_stage.append(pair_two_stage)
        neb_step_budgets.append(int(pair_steps_i))
        if band_energies is not None:
            react_e = float(band_energies[0])
            prod_e = float(band_energies[-1])
        result = _make_pair_ts_result(pair_id, react_e=react_e, prod_e=prod_e)
        result["n_images"] = pair_n_imgs
        result["spring_constant"] = spring_constant_f
        result["neb_steps"] = pair_steps_i
        result["system_type"] = system_type
        pair_results[pair_ord] = result
        neb_meta.append((pair_ord, i, j))

    if active_bands:
        active_relaxer = _ensure_relaxer()
        t_batch0 = perf_counter()
        band_cap = normalize_parallel_neb_band_cap(parallel_neb_max_bands)
        atom_budget = neb_cfg.parallel_neb_max_batch_atoms
        if band_cap is not None and band_cap < len(active_bands):
            log_info_v(
                logger,
                "Parallel NEB concurrency capped at %d band(s) "
                "(%d total; explicit parallel_neb_max_bands override)",
                band_cap,
                len(active_bands),
                verbosity=verbosity,
            )
        if atom_budget is not None and int(atom_budget) > 0:
            band_costs = [sum(len(img) for img in band) for band in active_bands]
            log_info_v(
                logger,
                "Parallel NEB atom budget: %d atoms/batch (%d band(s), costs %s)",
                int(atom_budget),
                len(active_bands),
                band_costs,
                verbosity=verbosity,
            )

        # Group bands by their own resolved step budget so shorter bands are
        # never inflated to the batch maximum.
        groups_by_steps: dict[int, list[int]] = {}
        for band_i, steps_b in enumerate(neb_step_budgets):
            groups_by_steps.setdefault(steps_b, []).append(band_i)

        neb_outputs: list[Any] = [None] * len(active_bands)
        for group_steps, group_indices in groups_by_steps.items():
            group_outs = active_relaxer.relax_neb_bands(
                [active_bands[k] for k in group_indices],
                fmax=float(neb_cfg.neb_fmax),
                max_steps=int(group_steps),
                spring_constant=spring_constant_f,
                climb=bool(neb_cfg.neb_climb),
                two_stage=[neb_two_stage[k] for k in group_indices],
                max_concurrent_bands=band_cap,
                max_batch_atoms=atom_budget,
            )
            if len(group_outs) != len(group_indices):
                raise SCGORuntimeError(
                    f"Parallel NEB returned {len(group_outs)} output(s) for "
                    f"{len(group_indices)} submitted band(s)"
                )
            for idx_k, out_k in zip(group_indices, group_outs, strict=True):
                neb_outputs[idx_k] = out_k
        release_gpu_memory(logger=logger)
        neb_batch_s = perf_counter() - t_batch0

        _force_fn, _hessian_fn = _make_neb_hessian_evaluators(relaxer=active_relaxer)

        for (pair_ord, i, j), out in zip(neb_meta, neb_outputs, strict=True):
            if out is None:
                raise SCGORuntimeError(
                    f"Parallel NEB returned None output for pair {i}_{j}"
                )
            band_res = pair_results[pair_ord]
            if band_res is None:
                raise SCGOValidationError(_MISSING_PAIR_RESULT)
            band_res["neb_converged"] = bool(out.converged)
            band_res["error"] = out.error
            band_res["final_fmax"] = out.final_fmax
            band_res["force_calls"] = int(out.force_calls)
            band_res["steps_taken"] = int(out.steps_taken)

            error_text = str(band_res.get("error") or "")
            band_unusable, unusable_reason, is_runtime_failure = (
                _is_torchsim_band_unusable(out)
            )
            if band_unusable:
                band_res["status"] = "failed"
                band_res["neb_converged"] = False
                if is_runtime_failure:
                    error_tracker.record(
                        RuntimeError(
                            error_text
                            or f"Parallel NEB band unusable ({unusable_reason})"
                        )
                    )
                logger.warning(
                    "Parallel NEB band unusable for pair %s (%s): %s",
                    band_res.get("pair_id"),
                    unusable_reason,
                    error_text,
                )
            else:
                try:
                    _finalize_neb_result(
                        band_res,
                        out.images,
                        logger=logger,
                        neb_cfg=neb_cfg,
                        force_fn=_force_fn,
                        hessian_fn=_hessian_fn,
                        require_first_order_saddle=eff_require_first_order_saddle,
                        hessian_max_mobile=eff_hessian_max_mobile,
                    )
                except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
                    raise
                except SCGOValidationError as e:
                    band_res["status"] = "failed"
                    band_res["neb_converged"] = False
                    band_res["error"] = str(e)
                    _detach_calc(band_res.get("transition_state"))
                except _UNEXPECTED_PAIR_ERRORS as e:
                    error_tracker.record(e)
                    logger.error(
                        "Unexpected error finalizing parallel NEB pair %s: %s: %s",
                        band_res.get("pair_id"),
                        type(e).__name__,
                        e,
                        exc_info=True,
                    )
                    release_gpu_memory(logger=logger)
                    band_res["status"] = "failed"
                    band_res["neb_converged"] = False
                    band_res["error"] = str(e)
                    _detach_calc(band_res.get("transition_state"))

            if band_res["neb_converged"] and band_res.get("status") != "success":
                band_res["status"] = "failed"
                band_res["neb_converged"] = False
                logger.warning(
                    "Parallel NEB converged but no usable TS for pair %s; marking failed",
                    band_res.get("pair_id"),
                )

            pair_id = str(band_res["pair_id"])
            record_pair_result(
                band_res,
                minima,
                i,
                j,
                pair_dir=run_dir / f"pair_{pair_id}",
                pair_id=pair_id,
                system_type=system_type,
                verbosity=verbosity,
                save_fn=save_neb_result,
            )
    else:
        neb_batch_s = 0.0

    wall_total = perf_counter() - t_parallel0
    n_active = max(1, len(active_bands))
    neb_each = neb_batch_s / n_active
    wall_each = wall_total / max(1, len(pairs))

    for pair_ord, _i, _j in neb_meta:
        pair_res = pair_results[pair_ord]
        if pair_res is None:
            raise SCGOValidationError(_MISSING_PAIR_RESULT)
        pair_res["timings_s"] = {
            "kind": "neb",
            "total_wall_avg_s": wall_each,
            "neb_optimization_avg_s": neb_each,
            "cpu_non_relax_avg_s": max(0.0, wall_each - neb_each),
        }

    meta = {
        "neb_batch_optimization_s": neb_batch_s,
        "parallel_wall_s": wall_total,
    }
    if not all(r is not None for r in pair_results):
        raise SCGOValidationError(_MISSING_PAIR_RESULT)
    results: list[dict[str, Any]] = [r for r in pair_results if r is not None]
    log_neb_search_summaries(logger, results, verbosity=verbosity, run_dir=str(run_dir))
    error_tracker.raise_if_all_attempted_failed(results, label="parallel NEB")
    return results, meta
