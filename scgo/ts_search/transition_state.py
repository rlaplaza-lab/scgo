"""Single-pair NEB transition-state search entry point."""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.optimize import FIRE
from ase.optimize.optimize import Optimizer

from scgo.calculators.inner_calculator import InnerDelegatingCalculator
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    DEFAULT_NEB_TANGENT_METHOD,
    MAX_SPURIOUS_NEB_BARRIER_EV,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGOValidationError,
)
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
    _detach_result_calculators,
    _resolve_saddle_gate_opts,
    _Unset,
    _validate_neb_endpoint_species,
    _validate_safe_id,
    make_ts_result,
)
from scgo.ts_search.neb_endpoints import apply_endpoint_constraints_to_band
from scgo.ts_search.neb_execution import prescreen_single_band_energy
from scgo.ts_search.neb_finalize import (
    _finalize_neb_result,
    _is_torchsim_band_unusable,
    _make_neb_hessian_evaluators,
    neb_max_atom_force,
)
from scgo.ts_search.neb_interpolation import (
    _ConstrainedNEB,
    build_ts_torchsim_relaxer,
    interpolate_path,
    neb_stage1_schedule,
    neb_stage2_step_budget,
    resolve_neb_band_params,
    validate_initial_neb_path,
)
from scgo.ts_search.neb_surface import ensure_symmetry_copy_energy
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
    is_uma_like_calculator,
    is_upet_like_calculator,
    require_torchsim,
    require_torchsim_fairchem,
    require_torchsim_upet,
)
from scgo.utils.ts_runner_kwargs import NebRunConfig
from scgo.utils.validation import validate_atoms, validate_calculator_attached

logger = get_logger(__name__)


def find_transition_state(
    atoms1: Atoms,
    atoms2: Atoms,
    calculator: Calculator | None,
    output_dir: str,
    pair_id: str,
    rng: np.random.Generator | None = None,
    n_images: int | str = 3,
    spring_constant: float | str = 0.1,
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
    neb_surface_max_lattice_shift: int = 1,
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
) -> dict[str, Any]:
    """Run NEB to locate a transition state between two structures."""
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )
    if neb_cfg is not None:
        eff_system_type: SystemType | None = (
            neb_cfg.system_type if system_type is None else system_type
        )
        eff_torchsim_params = (
            neb_cfg.torchsim_params if torchsim_params is None else torchsim_params
        )
        eff_cfg = neb_cfg
    else:
        eff_system_type = system_type
        eff_torchsim_params = torchsim_params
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
            layer_cluster_threshold_ang=None,
            neb_interpolation_bond_tolerance_a=neb_interpolation_bond_tolerance_a,
            adsorbate_definition=None,
            connectivity_factor=connectivity_factor,  # type: ignore[arg-type]
            allow_cluster_fragmentation=False,
            allow_adsorbate_surface_detachment=False,
            enforce_adsorbate_subgraph_integrity=True,
            system_type=eff_system_type or "gas_cluster",
            surface_config=None,
            torchsim_params=eff_torchsim_params,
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

    if use_torchsim:
        if is_uma_like_calculator(calculator):
            require_torchsim_fairchem()
        elif is_upet_like_calculator(calculator):
            require_torchsim_upet()
        else:
            require_torchsim()
    else:
        validate_calculator_attached(atoms1, "NEB reactant")
        validate_calculator_attached(atoms2, "NEB product")

    _validate_neb_endpoint_species(
        atoms1,
        atoms2,
        require_same_order=(
            not eff_cfg.neb_align_endpoints and prebuilt_images is None
        ),
    )

    if trajectory is None:
        trajectory = os.path.join(output_dir, f"neb_{pair_id}.traj")

    reactant_energy = extract_energy_from_atoms(atoms1)
    product_energy = extract_energy_from_atoms(atoms2)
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

    result = make_ts_result(
        pair_id=pair_id,
        n_images=eff_cfg.neb_n_images,
        spring_constant=eff_cfg.neb_spring_constant,
        use_torchsim=use_torchsim,
        fmax=eff_cfg.neb_fmax,
        neb_steps=eff_cfg.neb_steps,
        interpolation_method=eff_cfg.neb_interpolation_method,
        climb=eff_cfg.neb_climb,
        align_endpoints=eff_cfg.neb_align_endpoints,
        perturb_sigma=eff_cfg.neb_perturb_sigma,
        neb_interpolation_mic=eff_cfg.neb_interpolation_mic,
        neb_tangent_method=eff_cfg.neb_tangent_method,
        reactant_energy=reactant_energy,
        product_energy=product_energy,
    )
    result["ts_target_mode"] = normalize_cluster_adsorbate_target_mode(
        eff_cfg.ts_target_mode, param_name="ts_target_mode"
    )
    result["freeze_core_geometry"] = bool(eff_cfg.freeze_core_geometry)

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

        log_debug_v(
            logger,
            "Generating initial path with %s interpolation",
            eff_cfg.neb_interpolation_method,
            verbosity=verbosity,
        )
        geom_already_verified = False
        if prebuilt_images is not None:
            images = list(prebuilt_images)
            geom_already_verified = bool(
                images and images[-1].info.get("scgo_band_geom_verified")
            )
            if not geom_already_verified:
                apply_endpoint_constraints_to_band(images, atoms1, atoms2)
        else:
            images = interpolate_path(
                atoms1,
                atoms2,
                n_images=eff_cfg.neb_n_images,
                method=eff_cfg.neb_interpolation_method,
                mic=eff_cfg.neb_interpolation_mic,
                align_endpoints=eff_cfg.neb_align_endpoints,
                perturb_sigma=eff_cfg.neb_perturb_sigma,
                rng=rng,
                system_type=eff_system_type,
                n_slab=eff_cfg.n_slab,
                n_core_mobile=eff_cfg.n_core_mobile,
                n_adsorbate_mobile=eff_cfg.n_adsorbate_mobile,
                adsorbate_fragment_lengths=eff_cfg.adsorbate_fragment_lengths,
                neb_surface_cell_remap=eff_cfg.neb_surface_cell_remap,
                neb_surface_max_lattice_shift=eff_cfg.neb_surface_max_lattice_shift,
                neb_interpolation_bond_tolerance_a=eff_cfg.neb_interpolation_bond_tolerance_a,
                connectivity_factor=eff_cfg.connectivity_factor,
                allow_symmetry_copies=not bool(eff_cfg.freeze_core_geometry),
                freeze_core_geometry=bool(eff_cfg.freeze_core_geometry),
                verbosity=verbosity,
            )
        if not geom_already_verified:
            validate_initial_neb_path(
                images,
                n_slab=eff_cfg.n_slab,
                mic=eff_cfg.neb_interpolation_mic,
                max_endpoint_mismatch=eff_cfg.max_endpoint_mismatch,
                clash_distance=eff_cfg.neb_prescreen_clash_distance,
                system_type=eff_system_type,
                n_core_mobile=eff_cfg.n_core_mobile,
                ts_target_mode=eff_cfg.ts_target_mode,
                freeze_core_geometry=bool(eff_cfg.freeze_core_geometry),
                pair_ads_hop_max=eff_cfg.pair_ads_hop_max,
            )
        energy_already_verified = bool(
            images and images[-1].info.get("scgo_band_energy_verified")
        )
        resolved_n_imgs, resolved_k, resolved_steps = resolve_neb_band_params(
            images[0],
            images[-1],
            neb_n_images=len(images) - 2,
            neb_spring_constant=eff_cfg.neb_spring_constant,
            neb_steps=eff_cfg.neb_steps,
            system_type=eff_system_type,
            n_slab=eff_cfg.n_slab,
            fmax=eff_cfg.neb_fmax,
            mic=bool(
                eff_cfg.neb_interpolation_mic
                and not images[-1].info.get("scgo_moiety_breaks_mic")
            ),
        )
        result["n_images"] = resolved_n_imgs
        result["spring_constant"] = resolved_k
        result["neb_steps"] = resolved_steps

        hessian_budget = eff_cfg.parallel_neb_max_batch_atoms
        final_images: list[Atoms]
        final_fmax: float | None
        steps_taken: int
        force_calls: int | None = None
        band_unusable = False
        unusable_reason: str | None = None
        band_runtime_failure = False
        neb_converged = False
        ts_relaxer: Any = None

        if use_torchsim:
            ts_relaxer = (
                relaxer
                if relaxer is not None
                else build_ts_torchsim_relaxer(
                    torchsim_params=eff_torchsim_params,
                    neb_steps=resolved_steps,
                    parallel_neb_max_batch_atoms=hessian_budget,
                )
            )
            _band_energies, use_two_stage = prescreen_single_band_energy(
                images,
                result,
                use_torchsim=True,
                relaxer=ts_relaxer,
                reference_reactant_energy=reactant_energy,
                reference_product_energy=product_energy,
                max_endpoint_mismatch=eff_cfg.max_endpoint_mismatch,
                min_saddle_prominence=eff_cfg.min_saddle_prominence,
                max_spurious_barrier=eff_cfg.neb_max_spurious_barrier,
                energy_already_verified=energy_already_verified,
                climb=eff_cfg.neb_climb,
                steps_budget=resolved_steps,
                n_adsorbate_mobile=eff_cfg.n_adsorbate_mobile,
                ensure_sym_energy_fn=ensure_symmetry_copy_energy,
            )
            log_debug_v(
                logger,
                "Using TorchSim native batched NEB (climb=%s)",
                eff_cfg.neb_climb,
                verbosity=verbosity,
            )
            t_neb0 = perf_counter()
            [neb_out] = ts_relaxer.relax_neb_bands(
                [images],
                fmax=float(eff_cfg.neb_fmax),
                max_steps=int(resolved_steps),
                spring_constant=float(resolved_k),
                climb=bool(eff_cfg.neb_climb),
                two_stage=use_two_stage,
                max_batch_atoms=hessian_budget,
            )
            release_gpu_memory(logger=logger)
            neb_opt = perf_counter() - t_neb0
            final_images = neb_out.images
            final_fmax = neb_out.final_fmax
            steps_taken = int(neb_out.steps_taken)
            force_calls = int(neb_out.force_calls)
            if neb_out.error:
                result["error"] = neb_out.error
            band_unusable, unusable_reason, band_runtime_failure = (
                _is_torchsim_band_unusable(neb_out)
            )
            neb_converged = False if band_unusable else bool(neb_out.converged)
        else:
            if calculator is None:
                raise SCGOValidationError("Calculator required when use_torchsim=False")
            shared_calc = isinstance(calculator, InnerDelegatingCalculator)
            for img in images:
                if shared_calc:
                    img.calc = calculator
                else:
                    try:
                        img.calc = deepcopy(calculator)
                    except (TypeError, AttributeError):
                        shared_calc = True
                        img.calc = calculator

            _band_energies, use_two_stage = prescreen_single_band_energy(
                images,
                result,
                use_torchsim=False,
                relaxer=None,
                reference_reactant_energy=reactant_energy,
                reference_product_energy=product_energy,
                max_endpoint_mismatch=eff_cfg.max_endpoint_mismatch,
                min_saddle_prominence=eff_cfg.min_saddle_prominence,
                max_spurious_barrier=eff_cfg.neb_max_spurious_barrier,
                energy_already_verified=energy_already_verified,
                climb=eff_cfg.neb_climb,
                steps_budget=resolved_steps,
                n_adsorbate_mobile=eff_cfg.n_adsorbate_mobile,
                ensure_sym_energy_fn=ensure_symmetry_copy_energy,
            )
            neb = _ConstrainedNEB(
                images,
                k=resolved_k,
                climb=bool(eff_cfg.neb_climb) and not use_two_stage,
                method=eff_cfg.neb_tangent_method,
                allow_shared_calculator=shared_calc,
            )
            opt_logfile = None if verbosity <= 1 else sys.stdout
            if use_two_stage:
                stage1_cap, stage1_fmax = neb_stage1_schedule(
                    resolved_steps, eff_cfg.neb_fmax, backend="ase"
                )
            else:
                stage1_cap, stage1_fmax = resolved_steps, float(eff_cfg.neb_fmax)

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
                neb.climb = True
                stage2_steps = neb_stage2_step_budget(resolved_steps, steps_taken)
                log_debug_v(
                    logger,
                    "Enabling climbing image for second NEB stage (%d steps)",
                    stage2_steps,
                    verbosity=verbosity,
                )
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
            try:
                final_fmax = neb_max_atom_force(neb.get_forces())
            except (AttributeError, RuntimeError, ValueError) as exc:
                final_fmax = None
                result["error"] = f"Failed to evaluate final NEB forces: {exc}"
            fmax_is_finite = final_fmax is not None and bool(np.isfinite(final_fmax))
            band_unusable = not fmax_is_finite
            unusable_reason = "non-finite forces" if band_unusable else None
            neb_converged = fmax_is_finite and float(final_fmax) < eff_cfg.neb_fmax  # type: ignore[arg-type]

        result["final_fmax"] = final_fmax
        result["neb_converged"] = neb_converged
        result["steps_taken"] = steps_taken

        if band_unusable:
            result["status"] = "failed"
            result["neb_converged"] = False
            if result.get("error") is None:
                result["error"] = (
                    f"NEB forces are non-finite (final_fmax={final_fmax!r})"
                    if unusable_reason == "non-finite forces"
                    else f"TorchSim NEB band unusable ({unusable_reason or 'failed'})"
                )
            if band_runtime_failure:
                result["_unexpected_error"] = RuntimeError(str(result["error"]))
            logger.warning(
                "Skipping NEB finalization for pair %s (%s): %s",
                pair_id,
                unusable_reason or "unusable",
                result["error"],
            )
        else:
            if not result["neb_converged"] and result.get("error") is None:
                result["error"] = (
                    f"NEB did not converge (final_fmax={final_fmax}, fmax={eff_cfg.neb_fmax})"
                )
            fmax_str = f"{final_fmax:.6f}" if final_fmax is not None else "None"
            if result["neb_converged"]:
                log_debug_v(
                    logger,
                    "NEB converged in %d steps (final_fmax=%s < %.6f)",
                    result["steps_taken"],
                    fmax_str,
                    eff_cfg.neb_fmax,
                    verbosity=verbosity,
                )
            else:
                logger.warning(
                    "NEB not converged after %d steps (final_fmax=%s, target_fmax=%.6f)",
                    result["steps_taken"],
                    fmax_str,
                    eff_cfg.neb_fmax,
                )

            _force_fn, _hessian_fn = _make_neb_hessian_evaluators(
                relaxer=ts_relaxer if use_torchsim else None,
                calculator=None if use_torchsim else calculator,
            )
            try:
                _finalize_neb_result(
                    result,
                    final_images,
                    logger=logger,
                    neb_cfg=eff_cfg,
                    system_type=eff_system_type,
                    force_fn=_force_fn,
                    hessian_fn=_hessian_fn,
                    require_first_order_saddle=eff_require_first_order_saddle,
                    hessian_max_mobile=eff_hessian_max_mobile,
                )
            except SCGOValidationError as e:
                result["status"] = "failed"
                result["neb_converged"] = False
                result["error"] = str(e)
                _detach_result_calculators(result)

        if force_calls is not None:
            result["force_calls"] = int(force_calls)

        if result["status"] == "success":
            log_debug_v(
                logger,
                "Transition state found at image %s (E=%.6f eV, barrier=%.6f eV)",
                format_count_of(result["ts_image_index"], len(final_images) - 1),
                result["ts_energy"],
                result["barrier_height"],
                verbosity=verbosity,
            )
            if use_torchsim:
                log_debug_v(
                    logger,
                    "  GPU-batched force calls: %s",
                    result.get("force_calls"),
                    verbosity=verbosity,
                )

    except (KeyboardInterrupt, SystemExit, SCGOConfigurationError):
        raise
    except SCGOValidationError as e:
        result["error"] = str(e)
        result["status"] = "skipped"
        result["neb_converged"] = False
        _detach_result_calculators(result)
    except _UNEXPECTED_PAIR_ERRORS as e:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = str(e)
        result["_unexpected_error"] = e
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
