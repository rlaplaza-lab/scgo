"""Native TorchSim multi-band parallel NEB search runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms

from scgo.constants import DEFAULT_NEB_TANGENT_METHOD, is_auto_sentinel
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.ts_search.neb_checkpoint import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    _detach_result_calculators,
    _resolve_saddle_gate_opts,
    _Unset,
    make_ts_result_from_config,
)
from scgo.ts_search.neb_execution import (
    PairExecutionSession,
    apply_torchsim_band_output,
    prescreen_band_energies_batch,
    validate_prescreened_band_energy,
)
from scgo.ts_search.neb_finalize import _make_neb_hessian_evaluators
from scgo.ts_search.neb_interpolation import (
    build_ts_torchsim_relaxer,
    build_validated_neb_band_from_cfg,
    mobile_chemical_symbols,
    neb_two_stage_barrier_floor,
    neb_uses_two_stage_climb,
    resolve_neb_band_params_for_cfg,
    should_prescreen_neb_energy_profile,
)
from scgo.utils.cuda import clear_oom_traceback, release_gpu_memory
from scgo.utils.logging import get_logger, log_debug_v, log_info_v
from scgo.utils.phase_logging import log_neb_search_summaries
from scgo.utils.ts_runner_kwargs import NebRunConfig
from scgo.utils.validation import validate_int_bounds

_MISSING_PAIR_RESULT = "Parallel NEB produced a missing pair result"

logger = get_logger(__name__)


@dataclass(slots=True)
class _SetupPair:
    """Validated band staged for parallel NEB energy prescreening and dispatch."""

    pair_ord: int
    pair_id: str
    i: int
    j: int
    reactant_energy: float
    product_energy: float
    images: list[Atoms]


def run_parallel_neb_search(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Atoms]],
    *,
    neb_cfg: NebRunConfig,
    run_dir: Path,
    rng: np.random.Generator | None,
    parallel_neb_max_bands: int | str | None = None,
    relaxer: Any | None = None,
    verbosity: int = 1,
    prebuilt_bands: dict[tuple[int, int], list[Atoms]] | None = None,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
    resumed_cache: dict[tuple[int, int], dict[str, Any]] | None = None,
    raise_on_all_failed: bool = True,
    error_tracker_out: list[Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run candidate pairs through native TorchSim multi-band CI-NEB."""
    t_parallel0 = perf_counter()
    band_cap = (
        None
        if is_auto_sentinel(parallel_neb_max_bands, include_none=True)
        else validate_int_bounds(
            "parallel_neb_max_bands", parallel_neb_max_bands, min_val=1
        )
    )
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )
    system_type = neb_cfg.system_type
    sample_mob_syms = (
        mobile_chemical_symbols(minima[0][1], n_slab=neb_cfg.n_slab) if minima else []
    )
    _, spring_constant_f, default_neb_steps_i = resolve_neb_band_params_for_cfg(
        neb_cfg,
        mobile_symbols=sample_mob_syms,
    )

    if (
        str(neb_cfg.neb_tangent_method).strip().lower()
        != DEFAULT_NEB_TANGENT_METHOD.lower()
    ):
        raise SCGOValidationError(
            f"TorchSim NEB does not support custom neb_tangent_method="
            f"{neb_cfg.neb_tangent_method!r} (only {DEFAULT_NEB_TANGENT_METHOD!r} "
            "is supported; set use_torchsim=False for ASE NEB tangent methods)."
        )

    def _ensure_relaxer() -> Any:
        nonlocal relaxer
        if relaxer is None:
            relaxer = build_ts_torchsim_relaxer(
                neb_cfg=neb_cfg,
                neb_steps=default_neb_steps_i,
                minima=minima,
            )
        return relaxer

    session = PairExecutionSession(
        neb_cfg=neb_cfg,
        minima=minima,
        run_dir=run_dir,
        use_torchsim=True,
        use_parallel_neb=True,
        verbosity=verbosity,
        require_first_order_saddle=eff_require_first_order_saddle,
        resumed_cache={} if resumed_cache is None else resumed_cache,
    )
    active_bands: list[list[Atoms]] = []
    neb_meta: list[tuple[int, int, int, dict[str, Any]]] = []
    neb_two_stage: list[bool] = []
    neb_step_budgets: list[int] = []
    pair_results: list[dict[str, Any] | None] = [None] * len(pairs)

    setup_pairs: list[_SetupPair] = []
    for pair_ord, (i, j) in enumerate(pairs):
        pair_id = f"{i}_{j}"
        resumed = session.try_resume_pair(i, j)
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
            )
            prod_e = float(
                images[-1].info.get("scgo_frozen_core_product_energy", prod_e)
            )
        except SCGOValidationError as exc:
            pair_results[pair_ord] = session.record_skipped(
                i, j, react_e, prod_e, str(exc)
            )
            continue
        except _UNEXPECTED_PAIR_ERRORS as exc:
            pair_results[pair_ord] = session.record_unexpected_failure(
                i, j, react_e, prod_e, exc, "parallel NEB band setup", log=logger
            )
            continue
        setup_pairs.append(_SetupPair(pair_ord, pair_id, i, j, react_e, prod_e, images))

    band_energy_lists: list[list[float] | None] = []
    product_sp_by_setup: dict[int, float] = {}
    if setup_pairs:
        try:
            band_energy_lists, product_sp_by_setup = prescreen_band_energies_batch(
                [sp.images for sp in setup_pairs],
                _ensure_relaxer,
                prescreen_energy=should_prescreen_neb_energy_profile(
                    neb_cfg.max_endpoint_mismatch,
                    neb_cfg.min_saddle_prominence,
                    neb_cfg.neb_max_spurious_barrier,
                ),
            )
        except _UNEXPECTED_PAIR_ERRORS as exc:
            logger.error(
                "Unexpected error during parallel NEB energy prescreen (%d pair(s)): %s: %s",
                len(setup_pairs),
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=logger)
            for sp in setup_pairs:
                session.error_tracker.record(exc)
                pair_results[sp.pair_ord] = session.record_skipped(
                    sp.i,
                    sp.j,
                    sp.reactant_energy,
                    sp.product_energy,
                    str(exc),
                    status="failed",
                )
            setup_pairs = []

    for setup_i, sp in enumerate(setup_pairs):
        band_energies = band_energy_lists[setup_i] if band_energy_lists else None
        energy_verified = bool(
            sp.images and sp.images[-1].info.get("scgo_band_energy_verified")
        )
        try:
            validate_prescreened_band_energy(
                band_energies,
                product_energy=product_sp_by_setup.get(setup_i),
                reference_reactant_energy=sp.reactant_energy,
                reference_product_energy=sp.product_energy,
                used_symmetry_copy=(setup_i in product_sp_by_setup),
                min_saddle_prominence=neb_cfg.min_saddle_prominence,
                max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                energy_already_verified=energy_verified,
            )
        except SCGOValidationError as exc:
            pair_results[sp.pair_ord] = session.record_skipped(
                sp.i, sp.j, sp.reactant_energy, sp.product_energy, str(exc)
            )
            continue
        except _UNEXPECTED_PAIR_ERRORS as exc:
            pair_results[sp.pair_ord] = session.record_unexpected_failure(
                sp.i,
                sp.j,
                sp.reactant_energy,
                sp.product_energy,
                exc,
                "parallel NEB energy prescreen",
                log=logger,
            )
            continue

        pair_n_imgs = max(1, len(sp.images) - 2)
        _n_img_p, _k_p, pair_steps_i = resolve_neb_band_params_for_cfg(
            neb_cfg,
            reactant=sp.images[0],
            product=sp.images[-1],
            neb_n_images=pair_n_imgs,
            neb_spring_constant=spring_constant_f,
            mobile_symbols=sample_mob_syms,
        )
        active_bands.append(sp.images)
        neb_two_stage.append(
            neb_uses_two_stage_climb(
                neb_cfg.neb_climb,
                pair_steps_i,
                initial_energies=band_energies,
                min_interior_barrier=neb_two_stage_barrier_floor(
                    neb_cfg.n_adsorbate_mobile
                ),
            )
        )
        neb_step_budgets.append(int(pair_steps_i))
        react_e, prod_e = (
            (float(band_energies[0]), float(band_energies[-1]))
            if band_energies is not None
            else (sp.reactant_energy, sp.product_energy)
        )
        result = make_ts_result_from_config(
            neb_cfg,
            pair_id=sp.pair_id,
            use_torchsim=True,
            use_parallel_neb=True,
            reactant_energy=react_e,
            product_energy=prod_e,
        )
        result["n_images"] = pair_n_imgs
        result["spring_constant"] = spring_constant_f
        result["neb_steps"] = pair_steps_i
        result["system_type"] = system_type
        pair_results[sp.pair_ord] = result
        neb_meta.append((sp.pair_ord, sp.i, sp.j, result))

    if active_bands:
        active_relaxer = _ensure_relaxer()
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

        _force_fn, _hessian_fn = _make_neb_hessian_evaluators(relaxer=active_relaxer)
        neb_batch_s = 0.0

        def _relax_indices_isolated(
            idxs: list[int],
        ) -> tuple[list[tuple[int, Any | None, Exception | None]], float]:
            sub_bands = [active_bands[k] for k in idxs]
            sub_steps = [int(neb_step_budgets[k]) for k in idxs]
            sub_two_stage = [neb_two_stage[k] for k in idxs]
            sub_max_steps: int | list[int] = (
                sub_steps[0] if len(set(sub_steps)) == 1 else sub_steps
            )
            t0 = perf_counter()
            split_exc: Exception | None = None
            try:
                outs = active_relaxer.relax_neb_bands(
                    sub_bands,
                    fmax=float(neb_cfg.neb_fmax),
                    max_steps=sub_max_steps,
                    spring_constant=spring_constant_f,
                    climb=bool(neb_cfg.neb_climb),
                    two_stage=sub_two_stage,
                    max_concurrent_bands=band_cap,
                    max_batch_atoms=atom_budget,
                    n_slab=int(neb_cfg.n_slab),
                )
            except _UNEXPECTED_PAIR_ERRORS as exc:
                failed_elapsed = perf_counter() - t0
                if len(idxs) > 1:
                    logger.warning(
                        "Parallel NEB batch of %d band(s) raised %s (%s); "
                        "splitting batch to isolate failing band(s).",
                        len(idxs),
                        type(exc).__name__,
                        exc,
                    )
                    split_exc = exc
                else:
                    logger.error(
                        "Unexpected error during parallel NEB relaxation (band %d): %s: %s",
                        idxs[0],
                        type(exc).__name__,
                        exc,
                        exc_info=True,
                    )
                    clear_oom_traceback(exc)
                    release_gpu_memory(logger=logger)
                    return [(idxs[0], None, exc)], failed_elapsed
            if split_exc is not None:
                # Release traceback & GPU buffers outside the except block before splitting.
                clear_oom_traceback(split_exc)
                split_exc = None
                release_gpu_memory(logger=logger)
                mid = len(idxs) // 2
                left_res, left_s = _relax_indices_isolated(idxs[:mid])
                right_res, right_s = _relax_indices_isolated(idxs[mid:])
                return left_res + right_res, failed_elapsed + left_s + right_s
            elapsed = perf_counter() - t0
            if len(outs) != len(idxs):
                raise SCGORuntimeError(
                    f"Parallel NEB returned {len(outs)} output(s) for "
                    f"{len(idxs)} submitted band(s)"
                )
            return [
                (k, out_k, None) for k, out_k in zip(idxs, outs, strict=True)
            ], elapsed

        try:
            wave_outcomes, wave_s = _relax_indices_isolated(
                list(range(len(active_bands)))
            )
            neb_batch_s += wave_s
            n_ok = sum(
                1
                for _, out_k, err in wave_outcomes
                if err is None and out_k is not None
            )
            wave_neb_each = (wave_s / n_ok) if n_ok > 0 else 0.0
            for idx_k, out_k, err in wave_outcomes:
                pair_ord, i, j, band_res = neb_meta[idx_k]
                if err is not None:
                    react_e = (
                        float(band_res["reactant_energy"])
                        if band_res.get("reactant_energy") is not None
                        else float(minima[i][0])
                    )
                    prod_e = (
                        float(band_res["product_energy"])
                        if band_res.get("product_energy") is not None
                        else float(minima[j][0])
                    )
                    session.error_tracker.record(err)
                    pair_results[pair_ord] = session.record_skipped(
                        i,
                        j,
                        react_e,
                        prod_e,
                        str(err),
                        status="failed",
                    )
                    continue
                if out_k is None:
                    raise SCGORuntimeError(
                        f"Parallel NEB returned None output for pair {i}_{j}"
                    )
                t_post0 = perf_counter()
                apply_torchsim_band_output(
                    band_res,
                    out_k,
                    neb_cfg=neb_cfg,
                    force_fn=_force_fn,
                    hessian_fn=_hessian_fn,
                    require_first_order_saddle=eff_require_first_order_saddle,
                    hessian_max_mobile=eff_hessian_max_mobile,
                    error_tracker=session.error_tracker,
                    log=logger,
                    verbosity=verbosity,
                )
                post_s = perf_counter() - t_post0
                band_res["timings_s"] = {
                    "kind": "neb",
                    "total_wall_avg_s": wave_neb_each + post_s,
                    "neb_optimization_avg_s": wave_neb_each,
                    "cpu_non_relax_avg_s": post_s,
                }
                _detach_result_calculators(band_res)
                session.finalize_and_save_result(band_res, i, j)
        finally:
            release_gpu_memory(logger=logger)
        wall_total = perf_counter() - t_parallel0
    else:
        neb_batch_s = 0.0
        wall_total = perf_counter() - t_parallel0

    meta = {
        "neb_batch_optimization_s": neb_batch_s,
        "parallel_wall_s": wall_total,
    }
    if not all(r is not None for r in pair_results):
        raise SCGOValidationError(_MISSING_PAIR_RESULT)
    results: list[dict[str, Any]] = [r for r in pair_results if r is not None]
    log_neb_search_summaries(logger, results, verbosity=verbosity, run_dir=str(run_dir))
    if error_tracker_out is not None:
        error_tracker_out.append(session.error_tracker)
    if raise_on_all_failed:
        session.error_tracker.raise_if_all_attempted_failed(
            results, label="parallel NEB"
        )
    return results, meta
