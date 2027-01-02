"""Single-pair NEB transition-state search entry point."""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from dataclasses import replace
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.optimize import FIRE
from ase.optimize.optimize import Optimizer

from scgo.calculators.inner_calculator import InnerDelegatingCalculator
from scgo.calculators.torchsim_helpers import build_torchsim_relaxer
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    DEFAULT_NEB_TANGENT_METHOD,
    MAX_SPURIOUS_NEB_BARRIER_EV,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
from scgo.system_types import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    normalize_cluster_adsorbate_target_mode,
)
from scgo.ts_search.neb_checkpoint import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    UnexpectedPairErrorTracker,
    _detach_result_calculators,
    _resolve_saddle_gate_opts,
    _Unset,
    _validate_neb_endpoint_species,
    _validate_safe_id,
    make_ts_result_from_config,
)
from scgo.ts_search.neb_execution import (
    apply_torchsim_band_output,
    finalize_neb_band_result,
    prescreen_single_band_energy,
)
from scgo.ts_search.neb_finalize import (
    _make_neb_hessian_evaluators,
    neb_max_atom_force,
)
from scgo.ts_search.neb_interpolation import (
    _ConstrainedNEB,
    _image_potential_energy,
    build_ts_torchsim_relaxer,
    build_validated_neb_band_from_cfg,
    neb_stage1_schedule,
    neb_stage2_step_budget,
    resolve_neb_band_params_for_cfg,
)
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.helpers import extract_energy_from_atoms
from scgo.utils.logging import get_logger, log_debug_v, log_warning_v
from scgo.utils.phase_logging import format_count_of
from scgo.utils.timing_report import (
    build_timing_payload,
    log_timing_summary,
    write_timing_file,
)
from scgo.utils.torchsim_policy import (
    is_gpu_or_torch_calculator,
    is_uma_like_calculator,
    is_upet_like_calculator,
    require_torchsim,
    require_torchsim_fairchem,
    require_torchsim_upet,
)
from scgo.utils.ts_runner_kwargs import NebRunConfig
from scgo.utils.validation import validate_atoms, validate_calculator_attached

logger = get_logger(__name__)

_FINAL_FORCE_ERRORS: tuple[type[Exception], ...] = (
    AttributeError,
    *_UNEXPECTED_PAIR_ERRORS,
)


def _infer_default_system_type(
    atoms: Any,
    *,
    n_slab: int,
    n_core_mobile: int | None,
    n_adsorbate_mobile: int | None,
) -> SystemType:
    """Infer a consistent ``SystemType`` when direct callers omit ``neb_cfg`` and ``system_type``."""
    has_surf = int(n_slab) > 0 or (
        isinstance(atoms, Atoms)
        and int(np.count_nonzero(np.asarray(atoms.pbc, dtype=bool))) == 2
    )
    has_ads = n_adsorbate_mobile is not None and int(n_adsorbate_mobile) > 0
    has_core = n_core_mobile is not None and int(n_core_mobile) > 0
    if has_surf:
        if has_ads:
            return "surface_cluster_adsorbate" if has_core else "surface_adsorbate"
        return "surface_cluster"
    return "gas_cluster_adsorbate" if has_ads else "gas_cluster"


def find_transition_state(
    atoms1: Atoms,
    atoms2: Atoms,
    calculator: Calculator | None,
    output_dir: str,
    pair_id: str,
    rng: np.random.Generator | None = None,
    n_images: int | str = 3,
    spring_constant: float | str = DEFAULT_NEB_SPRING_CONSTANT,
    optimizer: type[Optimizer] = FIRE,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    neb_steps: int | str = 500,
    trajectory: str | None = None,
    verbosity: int = 1,
    use_torchsim: bool = False,
    torchsim_params: dict[str, Any] | None = None,
    climb: bool = False,
    interpolation_method: str = "idpp",
    align_endpoints: bool = True,
    perturb_sigma: float = 0.0,
    neb_interpolation_mic: bool = False,
    neb_tangent_method: str = DEFAULT_NEB_TANGENT_METHOD,
    system_type: SystemType | None = None,
    write_timing_json: bool = False,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    max_endpoint_mismatch: float | str | None = None,
    neb_prescreen_clash_distance: float = CLASH_HARD_CAP_FACTOR,
    min_saddle_prominence: float | None = DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    neb_max_spurious_barrier: float | None = MAX_SPURIOUS_NEB_BARRIER_EV,
    neb_interpolation_bond_tolerance_a: float | None = None,
    neb_surface_cell_remap: bool = True,
    neb_surface_max_lattice_shift: int = DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    pair_core_rms_min: float | str | None = None,
    pair_core_rms_max: float | str | None = None,
    pair_ads_hop_min: float | str | None = None,
    pair_ads_hop_max: float | str | None = None,
    relaxer: Any | None = None,
    neb_cfg: NebRunConfig | None = None,
    prebuilt_images: list[Atoms] | None = None,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
    reference_reactant_energy: float | None = None,
    reference_product_energy: float | None = None,
    error_tracker: UnexpectedPairErrorTracker | None = None,
) -> dict[str, Any]:
    """Run NEB to locate a transition state between two structures."""
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )
    if neb_cfg is not None:
        cfg_updates: dict[str, Any] = {
            "require_first_order_saddle": eff_require_first_order_saddle,
            "hessian_max_mobile": eff_hessian_max_mobile,
        }
        if system_type is not None:
            cfg_updates["system_type"] = system_type
        if torchsim_params is not None:
            cfg_updates["torchsim_params"] = torchsim_params
        eff_cfg = replace(neb_cfg, **cfg_updates)
    else:
        eff_system_type: SystemType = (
            system_type
            if system_type is not None
            else _infer_default_system_type(
                atoms1,
                n_slab=n_slab,
                n_core_mobile=n_core_mobile,
                n_adsorbate_mobile=n_adsorbate_mobile,
            )
        )
        eff_cfg = NebRunConfig(
            neb_n_images=n_images,
            neb_spring_constant=spring_constant,
            neb_fmax=fmax,
            neb_steps=neb_steps,
            neb_climb=climb,
            neb_interpolation_method=interpolation_method,
            neb_align_endpoints=align_endpoints,
            neb_perturb_sigma=perturb_sigma,
            neb_interpolation_mic=neb_interpolation_mic,
            neb_tangent_method=neb_tangent_method,
            neb_surface_cell_remap=neb_surface_cell_remap,
            neb_surface_max_lattice_shift=neb_surface_max_lattice_shift,
            n_slab=n_slab,
            n_core_mobile=n_core_mobile,
            n_adsorbate_mobile=n_adsorbate_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            max_endpoint_mismatch=max_endpoint_mismatch,
            neb_prescreen_clash_distance=neb_prescreen_clash_distance,
            min_saddle_prominence=min_saddle_prominence,
            neb_max_spurious_barrier=neb_max_spurious_barrier,
            neb_interpolation_bond_tolerance_a=neb_interpolation_bond_tolerance_a,
            connectivity_factor=connectivity_factor,  # type: ignore[arg-type]
            system_type=eff_system_type,
            torchsim_params=torchsim_params,
            ts_target_mode=normalize_cluster_adsorbate_target_mode(
                ts_target_mode, param_name="ts_target_mode"
            ),
            freeze_core_geometry=bool(freeze_core_geometry),
            pair_core_rms_min=pair_core_rms_min,
            pair_core_rms_max=pair_core_rms_max,
            pair_ads_hop_min=pair_ads_hop_min,
            pair_ads_hop_max=pair_ads_hop_max,
            require_first_order_saddle=eff_require_first_order_saddle,
            hessian_max_mobile=eff_hessian_max_mobile,
        )

    pair_id = _validate_safe_id(pair_id, "pair_id")
    validate_atoms(atoms1)
    validate_atoms(atoms2)

    _validate_neb_endpoint_species(
        atoms1,
        atoms2,
        require_same_order=(
            not eff_cfg.neb_align_endpoints and prebuilt_images is None
        ),
    )

    if use_torchsim:
        if (
            str(eff_cfg.neb_tangent_method).strip().lower()
            != DEFAULT_NEB_TANGENT_METHOD.lower()
        ):
            raise SCGOValidationError(
                f"TorchSim NEB does not support custom neb_tangent_method="
                f"{eff_cfg.neb_tangent_method!r} (only {DEFAULT_NEB_TANGENT_METHOD!r} "
                "is supported; set use_torchsim=False for ASE NEB tangent methods)."
            )
        if is_uma_like_calculator(calculator):
            require_torchsim_fairchem()
        elif is_upet_like_calculator(calculator):
            require_torchsim_upet()
        else:
            require_torchsim()
    else:
        validate_calculator_attached(atoms1, "NEB reactant")
        validate_calculator_attached(atoms2, "NEB product")

    if trajectory is None:
        trajectory = os.path.join(output_dir, f"neb_{pair_id}.traj")

    reactant_energy = (
        float(reference_reactant_energy)
        if reference_reactant_energy is not None
        else extract_energy_from_atoms(atoms1)
    )
    product_energy = (
        float(reference_product_energy)
        if reference_product_energy is not None
        else extract_energy_from_atoms(atoms2)
    )
    frozen_prod_e = atoms2.info.get("scgo_frozen_core_product_energy")
    if frozen_prod_e is None and prebuilt_images:
        frozen_prod_e = prebuilt_images[-1].info.get("scgo_frozen_core_product_energy")
    if frozen_prod_e is not None:
        product_energy = float(frozen_prod_e)

    if not use_torchsim:
        if reactant_energy is None:
            raise SCGOValidationError(
                f"Cannot extract energy from reactant atoms for pair {pair_id}"
            )
        if product_energy is None:
            raise SCGOValidationError(
                f"Cannot extract energy from product atoms for pair {pair_id}"
            )

    log_debug_v(
        logger, "Finding transition state for pair %s", pair_id, verbosity=verbosity
    )
    if reactant_energy is not None:
        log_debug_v(
            logger, "  Reactant energy: %.6f eV", reactant_energy, verbosity=verbosity
        )
    if product_energy is not None:
        log_debug_v(
            logger, "  Product energy: %.6f eV", product_energy, verbosity=verbosity
        )

    result = make_ts_result_from_config(
        eff_cfg,
        pair_id=pair_id,
        use_torchsim=use_torchsim,
        reactant_energy=reactant_energy,
        product_energy=product_energy,
    )

    t_wall0: float | None = None
    neb_opt = 0.0
    try:
        t_wall0 = perf_counter()
        if np.array_equal(atoms1.numbers, atoms2.numbers) and np.allclose(
            atoms1.get_positions(), atoms2.get_positions(), atol=1e-8
        ):
            raise SCGOValidationError(
                f"Endpoints are identical for pair {pair_id}; no interior TS"
            )

        hessian_budget = eff_cfg.parallel_neb_max_batch_atoms

        def _make_ts_relaxer(n_band_atoms: int, max_steps_val: int) -> Any:
            if relaxer is not None:
                return relaxer
            if eff_cfg.torchsim_params is None and calculator is not None:
                expected_atoms = (
                    int(hessian_budget)
                    if hessian_budget is not None and int(hessian_budget) > 0
                    else n_band_atoms
                )
                return build_torchsim_relaxer(
                    calculator,
                    fmax=float(eff_cfg.neb_fmax),
                    max_steps=int(max_steps_val),
                    expected_max_atoms=expected_atoms,
                )
            return build_ts_torchsim_relaxer(
                torchsim_params=eff_cfg.torchsim_params,
                neb_steps=max_steps_val,
                parallel_neb_max_batch_atoms=hessian_budget,
            )

        ts_relaxer: Any | None = None
        if prebuilt_images is None and eff_cfg.freeze_core_geometry and use_torchsim:
            est_n_imgs, _est_k, est_steps = resolve_neb_band_params_for_cfg(
                eff_cfg,
                reactant=atoms1,
                product=atoms2,
            )
            ts_relaxer = _make_ts_relaxer((est_n_imgs + 2) * len(atoms1), est_steps)

        log_debug_v(
            logger,
            "Generating initial path with %s interpolation",
            eff_cfg.neb_interpolation_method,
            verbosity=verbosity,
        )
        images = build_validated_neb_band_from_cfg(
            atoms1,
            atoms2,
            eff_cfg,
            rng=rng,
            verbosity=verbosity,
            relaxer=ts_relaxer if use_torchsim else None,
            calculator=None if use_torchsim else calculator,
            prebuilt_band=prebuilt_images,
            prepare_endpoints=False,
        )
        polished_prod_e = (
            images[-1].info.get("scgo_frozen_core_product_energy") if images else None
        )
        if polished_prod_e is not None:
            product_energy = float(polished_prod_e)
            result["polished_product_energy"] = product_energy
            result["product_energy"] = product_energy
        energy_already_verified = bool(
            images and images[-1].info.get("scgo_band_energy_verified")
        )
        resolved_n_imgs, resolved_k, resolved_steps = resolve_neb_band_params_for_cfg(
            eff_cfg,
            reactant=images[0],
            product=images[-1],
            neb_n_images=len(images) - 2,
        )
        result["n_images"] = resolved_n_imgs
        result["spring_constant"] = resolved_k
        result["neb_steps"] = resolved_steps

        final_images: list[Atoms]

        if use_torchsim:
            if ts_relaxer is None:
                ts_relaxer = _make_ts_relaxer(
                    sum(len(img) for img in images), resolved_steps
                )
            _band_energies, use_two_stage = prescreen_single_band_energy(
                images,
                result,
                neb_cfg=eff_cfg,
                use_torchsim=True,
                relaxer=ts_relaxer,
                reference_reactant_energy=reactant_energy,
                reference_product_energy=product_energy,
                energy_already_verified=energy_already_verified,
                steps_budget=resolved_steps,
            )
            log_debug_v(
                logger,
                "Using TorchSim native batched NEB (climb=%s)",
                eff_cfg.neb_climb,
                verbosity=verbosity,
            )
            t_neb0 = perf_counter()
            try:
                [neb_out] = ts_relaxer.relax_neb_bands(
                    [images],
                    fmax=float(eff_cfg.neb_fmax),
                    max_steps=int(resolved_steps),
                    spring_constant=float(resolved_k),
                    climb=bool(eff_cfg.neb_climb),
                    two_stage=use_two_stage,
                    max_batch_atoms=hessian_budget,
                    n_slab=int(eff_cfg.n_slab),
                )
            finally:
                release_gpu_memory(logger=logger)
            neb_opt = perf_counter() - t_neb0
            final_images = neb_out.images
            _force_fn, _hessian_fn = _make_neb_hessian_evaluators(relaxer=ts_relaxer)
            apply_torchsim_band_output(
                result,
                neb_out,
                neb_cfg=eff_cfg,
                force_fn=_force_fn,
                hessian_fn=_hessian_fn,
                require_first_order_saddle=eff_cfg.require_first_order_saddle,
                hessian_max_mobile=eff_cfg.hessian_max_mobile,
                error_tracker=error_tracker,
                log=logger,
                verbosity=verbosity,
                label="TorchSim NEB",
            )
        else:
            if calculator is None:
                raise SCGOValidationError("Calculator required when use_torchsim=False")
            shared_calc = isinstance(
                calculator, InnerDelegatingCalculator
            ) or is_gpu_or_torch_calculator(calculator)
            for img in images:
                if shared_calc:
                    img.calc = calculator
                else:
                    try:
                        img.calc = deepcopy(calculator)
                    except (TypeError, AttributeError, RuntimeError):
                        shared_calc = True
                        img.calc = calculator

            _band_energies, use_two_stage = prescreen_single_band_energy(
                images,
                result,
                neb_cfg=eff_cfg,
                use_torchsim=False,
                relaxer=None,
                reference_reactant_energy=reactant_energy,
                reference_product_energy=product_energy,
                energy_already_verified=energy_already_verified,
                steps_budget=resolved_steps,
            )
            neb = _ConstrainedNEB(
                images,
                k=resolved_k,
                climb=bool(eff_cfg.neb_climb) and not use_two_stage,
                method=eff_cfg.neb_tangent_method,
                allow_shared_calculator=shared_calc,
            )
            opt_logfile = None if verbosity <= 1 else sys.stdout
            stage1_cap, stage1_fmax = (
                neb_stage1_schedule(resolved_steps, eff_cfg.neb_fmax, backend="ase")
                if use_two_stage
                else (resolved_steps, float(eff_cfg.neb_fmax))
            )

            log_debug_v(
                logger,
                "Starting NEB optimization with %s",
                optimizer.__name__,
                verbosity=verbosity,
            )
            t_neb0 = perf_counter()
            with optimizer(neb, trajectory=trajectory, logfile=opt_logfile) as dyn:  # type: ignore[arg-type]
                dyn.run(fmax=stage1_fmax, steps=stage1_cap)
                steps_taken = int(dyn.nsteps)
            if use_two_stage:
                stage1_finite = True
                try:
                    stage1_fmax_val = neb_max_atom_force(neb.get_forces())
                    stage1_energies = [
                        float(_image_potential_energy(img)) for img in neb.images
                    ]
                    stage1_finite = bool(
                        np.isfinite(stage1_fmax_val)
                        and all(np.isfinite(stage1_energies))
                    )
                except _FINAL_FORCE_ERRORS:
                    stage1_finite = False
                if not stage1_finite:
                    log_warning_v(
                        logger,
                        "Aborting ASE NEB Stage 2 for pair %s: Stage 1 diverged to non-finite forces/energies",
                        pair_id,
                        verbosity=verbosity,
                    )
                else:
                    neb.climb = True
                    stage2_steps = neb_stage2_step_budget(resolved_steps, steps_taken)
                    stage2_kwargs: dict[str, Any] = {
                        "trajectory": trajectory,
                        "logfile": opt_logfile,
                    }
                    if trajectory is not None:
                        stage2_kwargs["append_trajectory"] = True
                    with optimizer(neb, **stage2_kwargs) as dyn2:  # type: ignore[arg-type]
                        dyn2.run(fmax=eff_cfg.neb_fmax, steps=stage2_steps)
                        steps_taken += int(dyn2.nsteps)
            neb_opt = perf_counter() - t_neb0
            final_images = list(neb.images)
            band_runtime_failure = False
            try:
                final_fmax: float | None = neb_max_atom_force(neb.get_forces())
            except _FINAL_FORCE_ERRORS as exc:
                final_fmax = None
                result["error"] = f"Failed to evaluate final NEB forces: {exc}"
                band_runtime_failure = True
                if is_cuda_oom_error(exc):
                    release_gpu_memory(logger=logger)
            fmax_is_finite = final_fmax is not None and bool(np.isfinite(final_fmax))
            band_unusable = not fmax_is_finite
            unusable_reason = (
                "final force evaluation failed"
                if band_runtime_failure
                else ("non-finite forces" if band_unusable else None)
            )
            neb_converged = fmax_is_finite and float(final_fmax) < eff_cfg.neb_fmax  # type: ignore[arg-type]
            _force_fn, _hessian_fn = _make_neb_hessian_evaluators(calculator=calculator)
            finalize_neb_band_result(
                result,
                final_images,
                final_fmax=final_fmax,
                neb_converged=neb_converged,
                steps_taken=steps_taken,
                force_calls=None,
                band_unusable=band_unusable,
                unusable_reason=unusable_reason,
                band_runtime_failure=band_runtime_failure,
                neb_cfg=eff_cfg,
                force_fn=_force_fn,
                hessian_fn=_hessian_fn,
                require_first_order_saddle=eff_cfg.require_first_order_saddle,
                hessian_max_mobile=eff_cfg.hessian_max_mobile,
                error_tracker=error_tracker,
                verbosity=verbosity,
                log=logger,
                label="NEB",
            )

        if result["status"] == "success":
            log_debug_v(
                logger,
                "Transition state found at image %s (E=%.6f eV, barrier=%.6f eV "
                "[from lower endpoint; fwd=%.6f, rev=%.6f])",
                format_count_of(result["ts_image_index"], len(final_images) - 1),
                result["ts_energy"],
                result["barrier_height"],
                result["barrier_forward"],
                result["barrier_reverse"],
                verbosity=verbosity,
            )

    except SCGOValidationError as e:
        result["error"] = str(e)
        result["status"] = "skipped"
        result["neb_converged"] = False
        _detach_result_calculators(result)
    except _UNEXPECTED_PAIR_ERRORS as e:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = str(e)
        _detach_result_calculators(result)
        if error_tracker is not None:
            error_tracker.record(e)
        if is_cuda_oom_error(e):
            release_gpu_memory(logger=logger)
            log_warning_v(
                logger,
                "Detected CUDA out-of-memory during NEB for pair %s — attempted GPU cleanup",
                pair_id,
                verbosity=verbosity,
            )
        logger.error(
            "Failed to find TS for pair %s: %s: %s",
            pair_id,
            type(e).__name__,
            e,
            exc_info=True,
        )

    if t_wall0 is not None:
        total_s = perf_counter() - t_wall0
        ts_timings: dict[str, Any] = {
            "kind": "neb",
            "total_wall_s": total_s,
            "neb_optimization_s": neb_opt,
            "cpu_non_relax_s": max(0.0, total_s - neb_opt),
        }
        result["timings_s"] = ts_timings
        neb_backend = "neb_torchsim" if use_torchsim else "neb_ase"
        log_timing_summary(logger, neb_backend, ts_timings, verbosity=verbosity)
        if write_timing_json:
            write_timing_file(
                output_dir,
                build_timing_payload(
                    backend=neb_backend,
                    timings_s=ts_timings,
                    extra={"pair_id": pair_id},
                ),
                filename=f"timing_{pair_id}.json",
            )

    return result
