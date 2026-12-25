"""Shared pair execution, energy prescreening, and TorchSim band finalization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.ts_search.neb_checkpoint import (
    _UNEXPECTED_PAIR_ERRORS,
    UnexpectedPairErrorTracker,
    _detach_calc,
    _detach_result_calculators,
    record_pair_result,
    record_skipped_pair,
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
    evaluate_neb_image_energies,
    evaluate_neb_image_energies_ase,
    neb_two_stage_barrier_floor,
    neb_uses_two_stage_climb,
    should_prescreen_neb_energy_profile,
    validate_initial_neb_energy_profile,
)
from scgo.ts_search.neb_surface import ensure_symmetry_copy_energy
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import get_logger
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
        return record_skipped_pair(
            self.neb_cfg,
            self.minima,
            i,
            j,
            pair_dir=self.run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            reactant_energy=react_e,
            product_energy=prod_e,
            error=error,
            use_torchsim=self.use_torchsim,
            use_parallel_neb=self.use_parallel_neb,
            verbosity=self.verbosity,
            save_fn=save_neb_result,
            status=status,
        )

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


def prescreen_single_band_energy(
    images: list[Atoms],
    result: dict[str, Any],
    *,
    use_torchsim: bool,
    relaxer: Any | None,
    reference_reactant_energy: float | None,
    reference_product_energy: float | None,
    max_endpoint_mismatch: float | str | None,
    min_saddle_prominence: float | None,
    max_spurious_barrier: float | None,
    energy_already_verified: bool,
    climb: bool,
    steps_budget: int,
    n_adsorbate_mobile: int | None,
    ensure_sym_energy_fn: Callable[..., Any] = ensure_symmetry_copy_energy,
) -> tuple[list[float] | None, bool]:
    """Run initial energy prescreening and return ``(band_energies, use_two_stage)``."""
    used_sym_copy = bool(images[-1].info.get("scgo_symmetry_copy"))
    prescreen_energy = should_prescreen_neb_energy_profile(
        max_endpoint_mismatch,
        min_saddle_prominence,
        max_spurious_barrier,
    )
    band_energies: list[float] | None = None

    if use_torchsim:
        if prescreen_energy:
            band_energies = (
                [float(_image_potential_energy(img)) for img in images]
                if all(_image_has_cached_forces(img) for img in images)
                else evaluate_neb_image_energies(images, relaxer)
            )
            result["reactant_energy"] = float(band_energies[0])
            result["product_energy"] = float(band_energies[-1])
        else:
            ep_needed: list[Atoms] = []
            if result.get("reactant_energy") is None:
                ep_needed.append(images[0])
            if (used_sym_copy and not energy_already_verified) or result.get(
                "product_energy"
            ) is None:
                ep_needed.append(images[-1])
            if ep_needed:
                evaluate_neb_image_energies(ep_needed, relaxer)
                if images[0] in ep_needed:
                    result["reactant_energy"] = float(
                        _image_potential_energy(images[0])
                    )
                if images[-1] in ep_needed:
                    result["product_energy"] = float(
                        _image_potential_energy(images[-1])
                    )
        if not energy_already_verified:
            ensure_sym_energy_fn(
                result.get("product_energy"),
                reference_product_energy,
                used_symmetry_copy=used_sym_copy,
            )
            if band_energies is not None:
                validate_initial_neb_energy_profile(
                    band_energies,
                    reference_reactant_energy=reference_reactant_energy,
                    reference_product_energy=reference_product_energy,
                    min_saddle_prominence=min_saddle_prominence,
                    max_spurious_barrier=max_spurious_barrier,
                )
    else:
        if prescreen_energy:
            if not energy_already_verified:
                band_energies = evaluate_neb_image_energies_ase(images)
                ensure_sym_energy_fn(
                    band_energies[-1],
                    reference_product_energy,
                    used_symmetry_copy=used_sym_copy,
                )
                validate_initial_neb_energy_profile(
                    band_energies,
                    reference_reactant_energy=reference_reactant_energy,
                    reference_product_energy=reference_product_energy,
                    min_saddle_prominence=min_saddle_prominence,
                    max_spurious_barrier=max_spurious_barrier,
                )
            elif all(_image_has_cached_forces(img) for img in images):
                band_energies = [float(_image_potential_energy(img)) for img in images]
        elif used_sym_copy and not energy_already_verified:
            ensure_sym_energy_fn(
                float(images[-1].get_potential_energy()),
                reference_product_energy,
                used_symmetry_copy=True,
            )

    use_two_stage = neb_uses_two_stage_climb(
        climb,
        steps_budget,
        initial_energies=band_energies,
        min_interior_barrier=neb_two_stage_barrier_floor(n_adsorbate_mobile),
    )
    return band_energies, use_two_stage


def apply_torchsim_band_output(
    band_res: dict[str, Any],
    out: Any,
    *,
    neb_cfg: NebRunConfig,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]] | None,
    hessian_fn: Callable[[Atoms], np.ndarray | None] | None,
    require_first_order_saddle: bool,
    hessian_max_mobile: int | None,
    error_tracker: UnexpectedPairErrorTracker | None = None,
    log: Any = None,
) -> None:
    """Apply a ``NebBandRelaxOutput`` onto ``band_res`` and run NEB finalization."""
    active_log = logger if log is None else log
    band_res["neb_converged"] = bool(out.converged)
    band_res["error"] = out.error
    band_res["final_fmax"] = out.final_fmax
    band_res["force_calls"] = int(out.force_calls)
    band_res["steps_taken"] = int(out.steps_taken)

    error_text = str(band_res.get("error") or "")
    band_unusable, unusable_reason, is_runtime_failure = _is_torchsim_band_unusable(out)
    if band_unusable:
        band_res["status"] = "failed"
        band_res["neb_converged"] = False
        if is_runtime_failure and error_tracker is not None:
            error_tracker.record(
                RuntimeError(
                    error_text or f"Parallel NEB band unusable ({unusable_reason})"
                )
            )
        active_log.warning(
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
                logger=active_log,
                neb_cfg=neb_cfg,
                force_fn=force_fn,
                hessian_fn=hessian_fn,
                require_first_order_saddle=require_first_order_saddle,
                hessian_max_mobile=hessian_max_mobile,
            )
        except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
            raise
        except SCGOValidationError as exc:
            band_res["status"] = "failed"
            band_res["neb_converged"] = False
            band_res["error"] = str(exc)
            _detach_calc(band_res.get("transition_state"))
        except _UNEXPECTED_PAIR_ERRORS as exc:
            if error_tracker is not None:
                error_tracker.record(exc)
            active_log.error(
                "Unexpected error finalizing parallel NEB pair %s: %s: %s",
                band_res.get("pair_id"),
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            release_gpu_memory(logger=active_log)
            band_res["status"] = "failed"
            band_res["neb_converged"] = False
            band_res["error"] = str(exc)
            _detach_result_calculators(band_res)

    if band_res["neb_converged"] and band_res.get("status") != "success":
        band_res["status"] = "failed"
        band_res["neb_converged"] = False
        active_log.warning(
            "Parallel NEB converged but no usable TS for pair %s; marking failed",
            band_res.get("pair_id"),
        )
