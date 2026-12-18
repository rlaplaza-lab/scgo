"""Native TorchSim multi-band parallel NEB search runner."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms

from scgo.calculators import torchsim_helpers as _tsh
from scgo.constants import is_auto_sentinel
from scgo.exceptions import SCGOValidationError
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import get_logger, log_debug_v, log_info_v
from scgo.utils.phase_logging import log_neb_search_summaries
from scgo.utils.ts_runner_kwargs import NebRunConfig

from .neb_endpoints import apply_endpoint_constraints_to_band, prepare_neb_endpoints
from .neb_surface import ensure_symmetry_copy_energy
from .transition_state import (
    _detach_calc,
    _finalize_neb_result,
    _forces_from_relaxer,
    _image_has_cached_forces,
    _image_potential_energy,
    align_and_polish_frozen_core_pair,
    attach_singlepoint_from_relax_output,
    evaluate_bands_single_point,
    interpolate_kwargs_from_neb_config,
    interpolate_path,
    make_ts_result_from_config,
    neb_two_stage_barrier_floor,
    neb_uses_two_stage_climb,
    record_pair_result,
    resolve_neb_band_params,
    resume_completed_pair,
    save_neb_result,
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
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run candidate pairs through native TorchSim multi-band CI-NEB.

    Prepares and geometry-validates bands on CPU, runs one batched single-point
    energy pre-screen when enabled, optimizes all surviving bands via
    :meth:`~scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer.relax_neb_bands`
    (grouped ``SimState.group_idx`` + ``InFlightAutoBatcher`` + OOM split retry),
    and finalizes/persists each pair result.
    """
    t_parallel0 = perf_counter()
    torchsim_params = neb_cfg.torchsim_params or {}
    system_type = neb_cfg.system_type
    sample_mob_syms = (
        minima[0][1].get_chemical_symbols()[max(0, int(neb_cfg.n_slab)) :]
        if minima
        else []
    )
    _default_imgs, spring_constant_f, neb_steps_i = resolve_neb_band_params(
        neb_n_images=neb_cfg.neb_n_images,
        neb_spring_constant=neb_cfg.neb_spring_constant,
        neb_steps=neb_cfg.neb_steps,
        system_type=system_type,
        n_slab=neb_cfg.n_slab,
        fmax=float(neb_cfg.neb_fmax),
        mobile_symbols=sample_mob_syms,
    )
    if relaxer is None:
        tp_clean = dict(torchsim_params)
        if is_auto_sentinel(tp_clean.get("max_steps")):
            tp_clean["max_steps"] = int(neb_steps_i)
        if (
            neb_cfg.parallel_neb_max_batch_atoms is not None
            and int(neb_cfg.parallel_neb_max_batch_atoms) > 0
        ):
            tp_clean.setdefault(
                "expected_max_atoms", int(neb_cfg.parallel_neb_max_batch_atoms)
            )
            tp_clean.setdefault(
                "max_atoms_to_try", int(neb_cfg.parallel_neb_max_batch_atoms)
            )
        relaxer = _tsh.TorchSimBatchRelaxer(**tp_clean)

    active_bands: list[list[Atoms]] = []
    neb_meta: list[tuple[int, int, int]] = []
    neb_two_stage: list[bool] = []
    pair_results: list[dict[str, Any] | None] = [None] * len(pairs)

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

    def _record_skipped_pair(
        pair_ord: int,
        pair_id: str,
        i: int,
        j: int,
        react_e: float,
        prod_e: float,
        error: str,
    ) -> None:
        skipped = _make_pair_ts_result(
            pair_id, react_e=react_e, prod_e=prod_e, error=error
        )
        skipped["status"] = "skipped"
        record_pair_result(
            skipped,
            minima,
            i,
            j,
            pair_dir=run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            system_type=system_type,
            verbosity=verbosity,
            save_fn=save_neb_result,
        )
        pair_results[pair_ord] = skipped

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
        try:
            react_ep, prod_ep = prepare_neb_endpoints(
                minima[i][1],
                minima[j][1],
                neb_cfg,
            )
        except (ValueError, SCGOValidationError) as e:
            _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue

        prebuilt = None if prebuilt_bands is None else prebuilt_bands.get((i, j))
        if prebuilt is not None:
            images = list(prebuilt)
            apply_endpoint_constraints_to_band(images, react_ep, prod_ep)
            prod_e = float(
                images[-1].info.get("scgo_frozen_core_product_energy", prod_e)
            )
        else:
            try:
                react_ep, prod_ep = align_and_polish_frozen_core_pair(
                    react_ep, prod_ep, neb_cfg, relaxer=relaxer
                )
                prod_e = float(
                    prod_ep.info.get("scgo_frozen_core_product_energy", prod_e)
                )
                images = interpolate_path(
                    react_ep,
                    prod_ep,
                    **interpolate_kwargs_from_neb_config(
                        neb_cfg, rng=rng, verbosity=verbosity
                    ),
                )
            except (SCGOValidationError, ValueError, RuntimeError) as e:
                _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
                continue
        try:
            validate_initial_neb_path(
                images,
                n_slab=neb_cfg.n_slab,
                mic=neb_cfg.neb_interpolation_mic,
                max_endpoint_mismatch=neb_cfg.max_endpoint_mismatch,
                clash_distance=neb_cfg.neb_prescreen_clash_distance,
                system_type=system_type,
                n_core_mobile=neb_cfg.n_core_mobile,
                ts_target_mode=neb_cfg.ts_target_mode,
                freeze_core_geometry=bool(neb_cfg.freeze_core_geometry),
                pair_ads_hop_max=neb_cfg.pair_ads_hop_max,
            )
        except SCGOValidationError as e:
            _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue
        setup_pairs.append((pair_ord, pair_id, i, j, react_e, prod_e, images))

    band_energy_lists: list[list[float] | None]
    if setup_pairs and neb_cfg.max_endpoint_mismatch is not None:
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
                relaxer,
            )
            for local_i, setup_i in enumerate(need_eval_indices):
                band_energy_lists[setup_i] = evaluated[local_i]
    else:
        band_energy_lists = []

    product_sp_by_setup: dict[int, float] = {}
    sym_need_product: list[int] = []
    for setup_i, (_ord, _pid, _i, _j, _re, _pe, imgs) in enumerate(setup_pairs):
        if not imgs[-1].info.get("scgo_symmetry_copy"):
            continue
        if band_energy_lists and band_energy_lists[setup_i] is not None:
            band_e = band_energy_lists[setup_i]
            assert band_e is not None
            product_sp_by_setup[setup_i] = float(band_e[-1])
        elif _image_has_cached_forces(imgs[-1]):
            product_sp_by_setup[setup_i] = float(_image_potential_energy(imgs[-1]))
        else:
            sym_need_product.append(setup_i)
    if sym_need_product:
        ep_atoms = [setup_pairs[i][6][-1] for i in sym_need_product]
        ep_results = relaxer.relax_batch(ep_atoms, steps=0)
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
        band_energies: list[float] | None = None
        try:
            if setup_i in product_sp_by_setup:
                ensure_symmetry_copy_energy(
                    product_sp_by_setup[setup_i],
                    prod_e,
                    used_symmetry_copy=True,
                )
            if band_energy_lists:
                band_energies = band_energy_lists[setup_i]
                if band_energies is not None:
                    validate_initial_neb_energy_profile(
                        band_energies,
                        reference_reactant_energy=react_e,
                        reference_product_energy=prod_e,
                        min_saddle_prominence=neb_cfg.min_saddle_prominence,
                        max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                    )
        except SCGOValidationError as e:
            _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue
        pair_two_stage = neb_uses_two_stage_climb(
            neb_cfg.neb_climb,
            neb_steps_i,
            initial_energies=band_energies,
            min_interior_barrier=neb_two_stage_barrier_floor(
                neb_cfg.n_adsorbate_mobile
            ),
        )
        active_bands.append(images)
        neb_two_stage.append(pair_two_stage)
        if band_energies is not None:
            react_e = float(band_energies[0])
            prod_e = float(band_energies[-1])
        result = _make_pair_ts_result(pair_id, react_e=react_e, prod_e=prod_e)
        result["n_images"] = max(1, len(images) - 2)
        result["spring_constant"] = spring_constant_f
        result["neb_steps"] = neb_steps_i
        result["system_type"] = system_type
        pair_results[pair_ord] = result
        neb_meta.append((pair_ord, i, j))

    if active_bands:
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

        neb_outputs = relaxer.relax_neb_bands(
            active_bands,
            fmax=float(neb_cfg.neb_fmax),
            max_steps=neb_steps_i,
            spring_constant=spring_constant_f,
            climb=bool(neb_cfg.neb_climb),
            two_stage=neb_two_stage,
            max_concurrent_bands=band_cap,
            max_batch_atoms=atom_budget,
        )
        release_gpu_memory(logger=logger)
        neb_batch_s = perf_counter() - t_batch0

        def _force_fn(displaced: list[Atoms]) -> list[np.ndarray]:
            return _forces_from_relaxer(relaxer, displaced)

        def _hessian_fn(ts_img: Atoms) -> np.ndarray | None:
            get_h = getattr(relaxer, "get_hessian", None)
            return get_h(ts_img) if callable(get_h) else None

        for neb_idx, out in enumerate(neb_outputs):
            pair_ord, i, j = neb_meta[neb_idx]
            band_res = pair_results[pair_ord]
            if band_res is None:
                raise SCGOValidationError(_MISSING_PAIR_RESULT)
            band_res["neb_converged"] = bool(out.converged)
            band_res["error"] = out.error
            band_res["final_fmax"] = out.final_fmax
            band_res["force_calls"] = int(out.force_calls)
            band_res["steps_taken"] = int(out.steps_taken)

            error_text = str(band_res.get("error") or "")
            batch_never_ran = bool(
                error_text
                and (band_res.get("force_calls") or 0) == 0
                and not band_res.get("steps_taken")
            )
            forces_non_finite = "non-finite" in error_text.lower()
            band_unusable = batch_never_ran or forces_non_finite or bool(out.failed)
            if band_unusable:
                band_res["status"] = "failed"
                band_res["neb_converged"] = False
                reason = (
                    "non-finite forces"
                    if forces_non_finite
                    else ("no steps taken" if batch_never_ran else "hard failure")
                )
                logger.warning(
                    "Parallel NEB band unusable for pair %s (%s): %s",
                    band_res.get("pair_id"),
                    reason,
                    error_text,
                )
            else:
                try:
                    _finalize_neb_result(
                        band_res,
                        out.images,
                        logger=logger,
                        max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                        n_slab=neb_cfg.n_slab,
                        connectivity_factor=neb_cfg.connectivity_factor,
                        force_fn=_force_fn,
                        hessian_fn=_hessian_fn,
                        system_type=neb_cfg.system_type,
                        n_core_mobile=neb_cfg.n_core_mobile,
                        n_adsorbate_mobile=neb_cfg.n_adsorbate_mobile,
                        use_mic=neb_cfg.neb_interpolation_mic,
                        max_lattice_shift=neb_cfg.neb_surface_max_lattice_shift,
                        ts_target_mode=neb_cfg.ts_target_mode,
                        freeze_core_geometry=neb_cfg.freeze_core_geometry,
                        pair_core_rms_min=neb_cfg.pair_core_rms_min,
                        pair_core_rms_max=neb_cfg.pair_core_rms_max,
                        pair_ads_hop_min=neb_cfg.pair_ads_hop_min,
                        pair_ads_hop_max=neb_cfg.pair_ads_hop_max,
                    )
                except (RuntimeError, SCGOValidationError) as e:
                    band_res["status"] = "failed"
                    band_res["neb_converged"] = False
                    band_res["error"] = str(e)
                    _detach_calc(band_res.get("transition_state"))

            if band_res["neb_converged"] and band_res.get("status") != "success":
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
    return results, meta
