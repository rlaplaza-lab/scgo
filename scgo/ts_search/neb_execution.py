"""Shared pair execution, energy prescreening, and TorchSim band finalization."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.system_types import SystemType
from scgo.ts_search.neb_checkpoint import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    UnexpectedPairErrorTracker,
    _detach_result_calculators,
    _Unset,
    attach_singlepoint_from_relax_output,
    make_ts_result_from_config,
    record_pair_result,
    resume_completed_pair,
    save_neb_result,
)
from scgo.ts_search.neb_finalize import (
    _finalize_neb_result,
    _is_torchsim_band_unusable,
)
from scgo.ts_search.neb_interpolation import (
    _image_has_cached_forces,
    _image_potential_energy,
    evaluate_bands_single_point,
    evaluate_neb_image_energies,
    evaluate_neb_image_energies_ase,
    neb_two_stage_barrier_floor,
    neb_uses_two_stage_climb,
    should_prescreen_neb_energy_profile,
    validate_initial_neb_energy_profile,
)
from scgo.ts_search.neb_surface import ensure_symmetry_copy_energy
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import get_logger, log_debug_v
from scgo.utils.ts_runner_kwargs import NebRunConfig

logger = get_logger(__name__)


@dataclass
class PairExecutionSession:
    """Shared checkpoint-resume, skip/failure persistence, and error tracking for NEB runners."""

    neb_cfg: NebRunConfig
    minima: list[tuple[float, Atoms]]
    run_dir: Path
    use_torchsim: bool
    use_parallel_neb: bool
    verbosity: int
    require_first_order_saddle: bool
    error_tracker: UnexpectedPairErrorTracker = field(
        default_factory=UnexpectedPairErrorTracker
    )
    resumed_cache: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)

    def try_resume_pair(self, i: int, j: int) -> dict[str, Any] | None:
        """Return a cached or on-disk completed pair result if valid for current gates."""
        cached = self.resumed_cache.get((i, j))
        if cached is not None:
            return cached
        pair_id = f"{i}_{j}"
        resumed = resume_completed_pair(
            self.run_dir / f"pair_{pair_id}",
            pair_id,
            self.minima,
            i,
            j,
            system_type=self.neb_cfg.system_type,
            ts_target_mode=self.neb_cfg.ts_target_mode,
            freeze_core_geometry=self.neb_cfg.freeze_core_geometry,
            require_first_order_saddle=self.require_first_order_saddle,
            neb_fmax=self.neb_cfg.neb_fmax,
            neb_n_images=self.neb_cfg.neb_n_images,
            neb_spring_constant=self.neb_cfg.neb_spring_constant,
            neb_steps=self.neb_cfg.neb_steps,
            neb_interpolation_method=self.neb_cfg.neb_interpolation_method,
            neb_interpolation_mic=self.neb_cfg.neb_interpolation_mic,
            neb_align_endpoints=self.neb_cfg.neb_align_endpoints,
            neb_perturb_sigma=self.neb_cfg.neb_perturb_sigma,
            neb_climb=self.neb_cfg.neb_climb,
            neb_tangent_method=self.neb_cfg.neb_tangent_method,
            neb_backend="torchsim" if self.use_torchsim else "ase",
        )
        if resumed is not None:
            self.resumed_cache[(i, j)] = resumed
        return resumed

    def record_skipped(
        self,
        i: int,
        j: int,
        react_e: float,
        prod_e: float,
        error: str,
        *,
        status: str = "skipped",
    ) -> dict[str, Any]:
        """Persist a skipped or failed pair result with minima provenance."""
        pair_id = f"{i}_{j}"
        res = make_ts_result_from_config(
            self.neb_cfg,
            pair_id=pair_id,
            use_torchsim=self.use_torchsim,
            use_parallel_neb=self.use_parallel_neb,
            reactant_energy=float(react_e),
            product_energy=float(prod_e),
            error=error,
        )
        res["status"] = status
        record_pair_result(
            res,
            self.minima,
            i,
            j,
            pair_dir=self.run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            system_type=self.neb_cfg.system_type,
            verbosity=self.verbosity,
            save=True,
            save_fn=save_neb_result,
        )
        return res

    def record_unexpected_failure(
        self,
        i: int,
        j: int,
        react_e: float,
        prod_e: float,
        exc: Exception,
        stage: str,
        *,
        log: Any = None,
    ) -> dict[str, Any]:
        """Track, log, free GPU memory, and persist an unexpected pair failure."""
        active_log = logger if log is None else log
        pair_id = f"{i}_{j}"
        self.error_tracker.record(exc)
        active_log.error(
            "Unexpected error during %s for pair %s: %s: %s",
            stage,
            pair_id,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        release_gpu_memory(logger=active_log)
        return self.record_skipped(i, j, react_e, prod_e, str(exc), status="failed")

    def finalize_and_save_result(self, result: dict[str, Any], i: int, j: int) -> None:
        """Attach provenance, log summary, and persist a pair result."""
        pair_id = str(result["pair_id"])
        record_pair_result(
            result,
            self.minima,
            i,
            j,
            pair_dir=self.run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            system_type=self.neb_cfg.system_type,
            verbosity=self.verbosity,
            save_fn=save_neb_result,
        )


def validate_prescreened_band_energy(
    band_energies: list[float] | None,
    *,
    product_energy: float | None,
    reference_reactant_energy: float | None,
    reference_product_energy: float | None,
    used_symmetry_copy: bool,
    min_saddle_prominence: float | None,
    max_spurious_barrier: float | None,
    energy_already_verified: bool,
    validate_profile_fn: Callable[..., None] | None = None,
) -> None:
    """Run symmetry-copy drift and initial energy-profile validation when not yet verified."""
    if energy_already_verified:
        return
    ensure_symmetry_copy_energy(
        product_energy,
        reference_product_energy,
        used_symmetry_copy=used_symmetry_copy,
    )
    if band_energies is not None:
        profile_fn = validate_profile_fn or validate_initial_neb_energy_profile
        profile_fn(
            band_energies,
            reference_reactant_energy=reference_reactant_energy,
            reference_product_energy=reference_product_energy,
            min_saddle_prominence=min_saddle_prominence,
            max_spurious_barrier=max_spurious_barrier,
        )


def prescreen_band_energies_batch(
    bands: Sequence[list[Atoms]],
    ensure_relaxer: Callable[[], Any],
    *,
    prescreen_energy: bool,
    evaluate_bands_fn: Callable[[Sequence[Sequence[Atoms]], Any], list[list[float]]]
    | None = None,
) -> tuple[list[list[float] | None], dict[int, float]]:
    """Batch-evaluate cached/missing band and symmetry-copy product energies via TorchSim."""
    eval_fn = evaluate_bands_fn or evaluate_bands_single_point
    band_energy_lists: list[list[float] | None] = [None] * len(bands)
    if bands and prescreen_energy:
        uncached_bands: list[list[Atoms]] = []
        uncached_map: list[tuple[int, list[int]]] = []
        for idx, imgs in enumerate(bands):
            energies: list[float] = [0.0] * len(imgs)
            missing_pos: list[int] = []
            for k, img in enumerate(imgs):
                if _image_has_cached_forces(img):
                    energies[k] = float(_image_potential_energy(img))
                else:
                    missing_pos.append(k)
            band_energy_lists[idx] = energies
            if missing_pos:
                uncached_bands.append([imgs[k] for k in missing_pos])
                uncached_map.append((idx, missing_pos))
        if uncached_bands:
            evaluated = eval_fn(uncached_bands, ensure_relaxer())
            for (idx, missing_pos), eval_vals in zip(
                uncached_map, evaluated, strict=True
            ):
                target = band_energy_lists[idx]
                if target is None:
                    continue
                for k, val in zip(missing_pos, eval_vals, strict=True):
                    target[k] = float(val)

    product_sp_by_idx: dict[int, float] = {}
    sym_need_product: list[int] = []
    for idx, imgs in enumerate(bands):
        if (
            not imgs
            or not imgs[-1].info.get("scgo_symmetry_copy")
            or imgs[-1].info.get("scgo_band_energy_verified")
        ):
            continue
        band_e = band_energy_lists[idx]
        if band_e is not None:
            product_sp_by_idx[idx] = float(band_e[-1])
        elif _image_has_cached_forces(imgs[-1]):
            product_sp_by_idx[idx] = float(_image_potential_energy(imgs[-1]))
        else:
            sym_need_product.append(idx)
    if sym_need_product:
        ep_atoms = [bands[k][-1] for k in sym_need_product]
        ep_results = ensure_relaxer().relax_batch(ep_atoms, steps=0)
        for idx, ep_img, (ep_energy, ep_relaxed) in zip(
            sym_need_product, ep_atoms, ep_results, strict=True
        ):
            attach_singlepoint_from_relax_output(
                ep_img, ep_energy, ep_relaxed, require_forces=False
            )
            product_sp_by_idx[idx] = float(ep_energy)

    return band_energy_lists, product_sp_by_idx


def prescreen_single_band_energy(
    images: list[Atoms],
    result: dict[str, Any],
    *,
    neb_cfg: NebRunConfig,
    use_torchsim: bool,
    relaxer: Any | None,
    reference_reactant_energy: float | None,
    reference_product_energy: float | None,
    energy_already_verified: bool,
    steps_budget: int,
) -> tuple[list[float] | None, bool]:
    """Run initial energy prescreening and return ``(band_energies, use_two_stage)``."""
    used_sym_copy = bool(images[-1].info.get("scgo_symmetry_copy"))
    prescreen_energy = should_prescreen_neb_energy_profile(
        neb_cfg.max_endpoint_mismatch,
        neb_cfg.min_saddle_prominence,
        neb_cfg.neb_max_spurious_barrier,
    )
    band_energies: list[float] | None = None
    prod_e_check: float | None = None

    if use_torchsim:
        batch_energies, sym_prod = prescreen_band_energies_batch(
            [images],
            lambda: relaxer,
            prescreen_energy=prescreen_energy,
        )
        band_energies = batch_energies[0]
        if band_energies is not None:
            result["reactant_energy"] = float(band_energies[0])
            result["product_energy"] = float(band_energies[-1])
        else:
            if 0 in sym_prod:
                result["product_energy"] = sym_prod[0]
            need_react = result.get("reactant_energy") is None
            need_prod = result.get("product_energy") is None
            ep_needed = [
                *([] if not need_react else [images[0]]),
                *([] if not need_prod else [images[-1]]),
            ]
            if ep_needed:
                evaluate_neb_image_energies(ep_needed, relaxer)
                if need_react:
                    result["reactant_energy"] = float(
                        _image_potential_energy(images[0])
                    )
                if need_prod:
                    result["product_energy"] = float(
                        _image_potential_energy(images[-1])
                    )
        prod_e_check = result.get("product_energy")
    else:
        if prescreen_energy:
            if not energy_already_verified:
                band_energies = evaluate_neb_image_energies_ase(images)
                prod_e_check = band_energies[-1]
            elif all(_image_has_cached_forces(img) for img in images):
                band_energies = [float(_image_potential_energy(img)) for img in images]
        elif used_sym_copy and not energy_already_verified:
            prod_e_check = float(images[-1].get_potential_energy())

    validate_prescreened_band_energy(
        band_energies,
        product_energy=prod_e_check,
        reference_reactant_energy=reference_reactant_energy,
        reference_product_energy=reference_product_energy,
        used_symmetry_copy=used_sym_copy,
        min_saddle_prominence=neb_cfg.min_saddle_prominence,
        max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
        energy_already_verified=energy_already_verified,
    )

    use_two_stage = neb_uses_two_stage_climb(
        neb_cfg.neb_climb,
        steps_budget,
        initial_energies=band_energies,
        min_interior_barrier=neb_two_stage_barrier_floor(neb_cfg.n_adsorbate_mobile),
    )
    return band_energies, use_two_stage


def finalize_neb_band_result(
    result: dict[str, Any],
    final_images: list[Atoms],
    *,
    final_fmax: float | None,
    neb_converged: bool,
    steps_taken: int,
    force_calls: int | None = None,
    band_unusable: bool = False,
    unusable_reason: str | None = None,
    band_runtime_failure: bool = False,
    neb_cfg: NebRunConfig,
    system_type: SystemType | None | _Unset = _UNSET,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]] | None,
    hessian_fn: Callable[[Atoms], np.ndarray | None] | None,
    require_first_order_saddle: bool,
    hessian_max_mobile: int | None,
    error_tracker: UnexpectedPairErrorTracker | None = None,
    verbosity: int = 1,
    log: Any = None,
    label: str = "NEB",
) -> None:
    """Stamp convergence fields, guard unusable bands, and run post-NEB finalization."""
    active_log = logger if log is None else log
    pair_id = result.get("pair_id")
    result["final_fmax"] = final_fmax
    result["neb_converged"] = bool(neb_converged)
    result["steps_taken"] = int(steps_taken)
    if force_calls is not None:
        result["force_calls"] = int(force_calls)

    if band_unusable:
        result["status"] = "failed"
        result["neb_converged"] = False
        if result.get("error") is None:
            result["error"] = (
                f"NEB forces are non-finite (final_fmax={final_fmax!r})"
                if unusable_reason == "non-finite forces"
                else f"{label} band unusable ({unusable_reason or 'failed'})"
            )
        if band_runtime_failure and error_tracker is not None:
            error_tracker.record(
                RuntimeError(
                    str(result["error"] or f"{label} band unusable ({unusable_reason})")
                )
            )
        active_log.warning(
            "Skipping %s finalization for pair %s (%s): %s",
            label,
            pair_id,
            unusable_reason or "unusable",
            result["error"],
        )
        return

    if not result["neb_converged"] and result.get("error") is None:
        result["error"] = (
            f"NEB did not converge (final_fmax={final_fmax}, fmax={neb_cfg.neb_fmax})"
        )
    fmax_str = f"{final_fmax:.6f}" if final_fmax is not None else "None"
    if result["neb_converged"]:
        log_debug_v(
            active_log,
            "NEB converged in %d steps (final_fmax=%s < %.6f)",
            result["steps_taken"],
            fmax_str,
            neb_cfg.neb_fmax,
            verbosity=verbosity,
        )
    else:
        active_log.warning(
            "NEB not converged after %d steps (final_fmax=%s, target_fmax=%.6f)",
            result["steps_taken"],
            fmax_str,
            neb_cfg.neb_fmax,
        )

    try:
        eff_system_type = (
            neb_cfg.system_type if isinstance(system_type, _Unset) else system_type
        )
        _finalize_neb_result(
            result,
            final_images,
            logger=active_log,
            neb_cfg=neb_cfg,
            system_type=eff_system_type,
            force_fn=force_fn,
            hessian_fn=hessian_fn,
            require_first_order_saddle=require_first_order_saddle,
            hessian_max_mobile=hessian_max_mobile,
        )
    except SCGOValidationError as exc:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = str(exc)
        _detach_result_calculators(result)
    except _UNEXPECTED_PAIR_ERRORS as exc:
        if error_tracker is None:
            raise
        error_tracker.record(exc)
        active_log.error(
            "Unexpected error finalizing %s pair %s: %s: %s",
            label,
            pair_id,
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        release_gpu_memory(logger=active_log)
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = str(exc)
        _detach_result_calculators(result)

    if result["neb_converged"] and result.get("status") != "success":
        result["status"] = "failed"
        result["neb_converged"] = False
        active_log.warning(
            "%s converged but no usable TS for pair %s; marking failed",
            label,
            pair_id,
        )


def apply_torchsim_band_output(
    band_res: dict[str, Any],
    out: Any,
    *,
    neb_cfg: NebRunConfig,
    system_type: SystemType | None | _Unset = _UNSET,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]] | None,
    hessian_fn: Callable[[Atoms], np.ndarray | None] | None,
    require_first_order_saddle: bool,
    hessian_max_mobile: int | None,
    error_tracker: UnexpectedPairErrorTracker | None = None,
    log: Any = None,
    verbosity: int = 1,
    label: str = "Parallel NEB",
) -> None:
    """Apply a ``NebBandRelaxOutput`` onto ``band_res`` and run NEB finalization."""
    if out.error:
        band_res["error"] = out.error
    band_unusable, unusable_reason, is_runtime_failure = _is_torchsim_band_unusable(out)
    finalize_neb_band_result(
        band_res,
        out.images,
        final_fmax=out.final_fmax,
        neb_converged=False if band_unusable else bool(out.converged),
        steps_taken=int(out.steps_taken),
        force_calls=int(out.force_calls),
        band_unusable=band_unusable,
        unusable_reason=unusable_reason,
        band_runtime_failure=is_runtime_failure,
        neb_cfg=neb_cfg,
        system_type=system_type,
        force_fn=force_fn,
        hessian_fn=hessian_fn,
        require_first_order_saddle=require_first_order_saddle,
        hessian_max_mobile=hessian_max_mobile,
        error_tracker=error_tracker,
        verbosity=verbosity,
        log=log,
        label=label,
    )
