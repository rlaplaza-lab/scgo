"""Utilities for integrating TorchSim batched relaxations with SCGO.

This module wraps the TorchSim high-level optimization API so SCGO can relax
multiple candidate structures in a single batched call.

**Important:**

- Imports for optional stacks (TorchSim, MACE, FairChem, UPET) are **lazy** so
  SCGO can be imported in minimal environments without pulling MLIP dependencies.
- TorchSim can run with multiple model families. SCGO supports MACE, FairChem/UMA,
  and UPET/metatomic via TorchSim model wrappers.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixBondLengths as ASEFixBondLengths

from scgo.calculators.ase_batch_relaxer import (
    _finalize_torchsim_atoms,
    resolve_relax_max_steps,
)
from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    R2SCAN_DISPERSION_XC,
    DispersionXC,
    is_r2scan_d3_model,
    resolve_relaxer_dispersion_xc,
    wrap_model_with_r2scan_d3,
)
from scgo.calculators.torch_device import (
    as_torch_device,
    devices_equivalent,
    is_cuda_device,
    resolve_torch_device,
    resolve_torch_dtype,
    torch,
)
from scgo.calculators.torchsim_autobatch import (
    DEFAULT_AUTOBATCHER_PROBE_CAP_ATOMS,
    DEFAULT_TARGET_VRAM_FRACTION,
    MIN_TARGET_VRAM_FRACTION,
    OOM_SCALER_BACKOFF_FACTOR,
    OOM_SCALER_BACKOFF_MAX_FACTOR,
    OOM_SCALER_BACKOFF_MIN_FACTOR,
    OOM_SCALER_BACKOFF_STEPS,
    VramBatcherState,
    build_autobatcher,
    calibrate_vram_with_meta,
    call_torchsim_quiet,
    clear_batcher_scaler,
    count_incoming_groups,
    evict_batcher_cached_states,
    max_incoming_group_scaler,
    register_torchsim_warning_filters,
    run_items_recovering_oom,
    step_down_scaler,
)
from scgo.calculators.torchsim_models import (
    classify_torchsim_model,
    compute_relaxer_analytical_hessian,
    ensure_torchsim_mace_wrapper,
    iter_extra_sum_submodels,
    resolve_default_model,
    unwrap_torchsim_base_model,
)
from scgo.calculators.torchsim_neb import (
    NebBandRelaxOutput,
    relax_neb_bands_for_relaxer,
)
from scgo.calculators.torchsim_params import (
    build_torchsim_params,
    canonical_model_kind,
)
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_SYMMETRY_TOL,
    DEFAULT_UPET_VERSION,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import infer_model_name_from_calculator
from scgo.utils.validation import extract_fixatoms_indices

logger = get_logger(__name__)

# TorchSim's batched default step cap stays at 100 (smaller than ASE's 250) to
# keep unconfigured GPU batch calls bounded; presets/runners pass explicit caps.
_DEFAULT_TORCHSIM_MAX_STEPS: int = 100
_DEFAULT_TORCHSIM_CUTOFF_A: float = 6.0
_DEFAULT_STEPS_BETWEEN_SWAPS: int = 5

__all__ = [
    "TorchSimBatchRelaxer",
    "build_torchsim_relaxer",
]


def _per_system_steps_from_optimize_state(
    state: Any, n_systems: int
) -> list[int] | None:
    """Extract per-system optimizer step counts from a TorchSim state when available."""
    if n_systems <= 0:
        return []
    extras = getattr(state, "system_extras", None)
    candidates = (
        extras.get("scgo_relax_steps") if isinstance(extras, dict) else None,
        getattr(state, "n_iter", None),
    )
    for val in candidates:
        if val is None:
            continue
        raw = val.detach().cpu().tolist() if hasattr(val, "detach") else val
        seq = (
            [int(x) for x in np.asarray(raw).reshape(-1)]
            if isinstance(raw, (list, tuple, np.ndarray))
            else [int(raw)]
        )
        if len(seq) == 1:
            return seq * n_systems
        if len(seq) == n_systems:
            return seq
    return None


def build_torchsim_relaxer(
    calculator: Any,
    *,
    fmax: float,
    max_steps: int,
    expected_max_atoms: int,
    torchsim_params: dict[str, Any] | None = None,
    dtype: Any | None = None,
) -> TorchSimBatchRelaxer:
    """Build a TorchSim relaxer from a live MLIP ASE calculator.

    Cascades UMA/FairChem → UPET → MACE: classify the calculator, extract a
    shared TorchSim model when possible (leaving ``calculator._inner`` intact
    so caller-owned calculators remain usable), then construct
    :class:`TorchSimBatchRelaxer`. Optional ``torchsim_params`` override any
    constructed kwargs.
    """
    from scgo.utils.torchsim_policy import (
        is_mace_like_calculator,
        is_uma_like_calculator,
        is_upet_like_calculator,
    )

    validated_params = _validate_torchsim_params(torchsim_params)

    base: dict[str, Any] = {
        "force_tol": fmax,
        "max_steps": max_steps,
        "expected_max_atoms": expected_max_atoms,
        "max_atoms_to_try": expected_max_atoms,
    }
    calc_device = getattr(calculator, "device", None)
    if calc_device is not None:
        base["device"] = calc_device
    if dtype is not None:
        base["dtype"] = dtype

    warn_reload_msg: str | None = None
    allow_missing_name = False
    if is_uma_like_calculator(calculator):
        from scgo.calculators.uma_helpers import (
            _uses_single_system_uma_inference_settings,
            try_extract_torchsim_model_from_uma_calculator,
        )

        kind = "UMA"
        param_name_key = "fairchem_model_name"
        model_name = infer_model_name_from_calculator(calculator, prefixes=("UMA-",))
        calc_kwargs: dict[str, Any] = {
            "model_name": model_name,
            "task_name": getattr(calculator, "task_name", None),
        }
        shared_model = try_extract_torchsim_model_from_uma_calculator(
            calculator, model_name=model_name
        )
        if not _uses_single_system_uma_inference_settings(calculator):
            warn_reload_msg = (
                "Could not extract live FairChem predictor from UMA "
                "calculator; TorchSim will reload the checkpoint"
            )
    elif is_upet_like_calculator(calculator):
        from scgo.calculators.upet_helpers import (
            try_extract_torchsim_model_from_upet_calculator,
        )

        kind = "UPET"
        param_name_key = "upet_model_name"
        model_name = infer_model_name_from_calculator(
            calculator, prefixes=("UPET-",), strip_version_suffix=True
        )
        calc_kwargs = {
            "model_name": model_name,
            "version": getattr(calculator, "version", None),
            "checkpoint_path": getattr(calculator, "checkpoint_path", None),
            "non_conservative": getattr(calculator, "non_conservative", False),
        }
        shared_model = try_extract_torchsim_model_from_upet_calculator(calculator)
        warn_reload_msg = (
            "Could not extract live AtomisticModel from UPET "
            "calculator; TorchSim will reload the checkpoint"
        )
        allow_missing_name = bool(
            getattr(calculator, "checkpoint_path", None)
            or validated_params.get("upet_checkpoint_path")
        )
    elif is_mace_like_calculator(calculator):
        from scgo.calculators.mace_helpers import (
            try_extract_torchsim_model_from_mace_calculator,
        )

        kind = "MACE"
        param_name_key = "mace_model_name"
        model_name = infer_model_name_from_calculator(calculator, prefixes=("MACE-",))
        # Raw ASE MACECalculator does not attach SCGO's r²SCAN-D3 wrapper;
        # default to None so TorchSim matches the caller's PES unless overridden.
        calc_kwargs = {
            "model_name": model_name,
            "dispersion_xc": getattr(calculator, "dispersion_xc", None),
        }
        shared_model = try_extract_torchsim_model_from_mace_calculator(calculator)
        warn_reload_msg = (
            "Could not extract live MACE module from MACE calculator; "
            "TorchSim will reload the checkpoint"
        )
    else:
        raise SCGOValidationError(
            f"Calculator {type(calculator).__name__!r} does not support TorchSim; "
            "expected a MACE, UMA/FAIRChem, or UPET calculator."
        )

    resolved_name = model_name or validated_params.get(param_name_key)
    has_model_obj = (
        shared_model is not None or validated_params.get("model") is not None
    )
    if not resolved_name and not allow_missing_name and not has_model_obj:
        raise SCGOValidationError(
            f"Cannot infer {kind} model_name from calculator for TorchSim relaxer."
        )
    if (
        shared_model is None
        and validated_params.get("model") is None
        and warn_reload_msg
    ):
        logger.warning(warn_reload_msg)
    if resolved_name:
        calc_kwargs["model_name"] = resolved_name
    fields = build_torchsim_params(
        kind, calc_kwargs, allow_missing_model_name=has_model_obj
    )
    fields["model"] = shared_model
    base.update(fields)

    if validated_params:
        base.update(validated_params)
    return TorchSimBatchRelaxer(**base)


def _validate_torchsim_params(
    torchsim_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate ``torchsim_params`` keys against :class:`TorchSimBatchRelaxer` fields."""
    if not torchsim_params:
        return {}
    unknown = set(torchsim_params) - _TORCHSIM_RELAXER_INIT_FIELDS
    if unknown:
        raise SCGOConfigurationError(
            f"Unknown torchsim_params key(s): {', '.join(sorted(unknown))}"
        )
    return dict(torchsim_params)


@dataclass(eq=False, repr=False)
class TorchSimBatchRelaxer:
    """Batched relaxer built on :func:`torch_sim.optimize` and :func:`torch_sim.static`.

    Translates input ASE ``FixAtoms``, ``FixBondLengths``, and optional
    ``target_point_group`` symmetry constraints to TorchSim constraints before
    batched optimization or multi-band NEB relaxation.
    """

    device: object | None = None
    dtype: object | None = None
    model: object | None = None
    model_kind: str = "mace"
    mace_model_name: str | None = None
    fairchem_model_name: str | None = None
    fairchem_task_name: str | None = None
    upet_model_name: str | None = None
    upet_version: str | None = DEFAULT_UPET_VERSION
    upet_checkpoint_path: str | None = None
    upet_non_conservative: bool = False
    optimizer_name: str = "fire"
    force_tol: float | None = DEFAULT_FMAX_THRESHOLD
    max_steps: int | None = _DEFAULT_TORCHSIM_MAX_STEPS
    autobatcher: bool | None = None
    memory_scales_with: str | None = None
    max_memory_scaler: float | None = None
    max_memory_padding: float = 1.0
    target_vram_fraction: float = DEFAULT_TARGET_VRAM_FRACTION
    expected_max_atoms: int | None = None
    max_atoms_to_try: int | None = None
    cutoff: float = _DEFAULT_TORCHSIM_CUTOFF_A
    init_kwargs: dict | None = None
    optimizer_kwargs: dict | None = None
    runner_kwargs: dict | None = None
    seed: int | None = None
    dispersion_xc: DispersionXC = DISPERSION_UNSET
    target_point_group: str | None = None
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL
    surface_mode: bool = False
    n_slab: int = 0
    adsorbate_definition: Any = None

    def __post_init__(self) -> None:
        import torch_sim as ts  # type: ignore
        from torch_sim.optimizers import OPTIM_REGISTRY  # type: ignore

        self._ts: Any = ts
        self._real_ts_optimize: Any = ts.optimize
        self._optim_registry: Any = OPTIM_REGISTRY
        self._workload_probe_cap: int | None = None
        self._hessian_calc: Any | None = None
        self._d3_hessian_model: Any | None = None
        self._optimize_batcher: Any = None
        self._static_batcher: Any = None
        self._neb_vram_state: VramBatcherState = VramBatcherState()
        self._announced_autobatcher_kinds: set[str] = set()
        self.last_batch_relax_steps: list[int] = []
        self.last_batch_converged: list[bool] = []
        self._captured_custom_convergence: list[bool | None] | None = None
        self._last_custom_convergence_energy: Any = None
        vram_frac = float(self.target_vram_fraction)
        if not (
            math.isfinite(vram_frac) and MIN_TARGET_VRAM_FRACTION <= vram_frac <= 1.0
        ):
            raise SCGOValidationError(
                f"target_vram_fraction must be within [{MIN_TARGET_VRAM_FRACTION}, 1.0], "
                f"got {self.target_vram_fraction!r}"
            )
        self.target_vram_fraction = vram_frac
        self._explicit_device = self.device is not None
        self._explicit_dtype = self.dtype is not None
        allow_mps = not (self._is_model_kind("fairchem") or self._is_model_kind("upet"))
        self.device = as_torch_device(
            resolve_torch_device(
                self.device, allow_mps=allow_mps, backend_name="TorchSim"
            )
        )
        if self.dtype is None:
            self.dtype = (
                torch.float64 if self._is_model_kind("fairchem") else torch.float32
            )
        else:
            self.dtype = resolve_torch_dtype(self.dtype, label="TorchSim")

        if self.seed is not None:
            logger.debug(
                "TorchSimBatchRelaxer.seed=%r noted; global torch RNG is left untouched.",
                self.seed,
            )

        if isinstance(self.optimizer_name, str):
            try:
                self.optimizer = getattr(ts.Optimizer, self.optimizer_name.lower())
            except AttributeError as exc:
                available = [x for x in dir(ts.Optimizer) if not x.startswith("_")]
                raise SCGOValidationError(
                    f"Unknown TorchSim optimizer '{self.optimizer_name}'. "
                    f"Available: {available}",
                ) from exc
        else:
            self.optimizer = self.optimizer_name

        supplied_model = self.model is not None
        self._supplied_model = supplied_model
        self._explicit_mace_model_name = self.mace_model_name is not None
        resolved_mace_name = (
            MATPES_R2SCAN_MODEL
            if self.mace_model_name is None
            else str(self.mace_model_name)
        )
        self.mace_model_name = resolved_mace_name
        effective_model_kind = self.model_kind
        if supplied_model:
            detected_kind = classify_torchsim_model(self.model)
            if detected_kind is not None:
                self.model_kind = detected_kind
                effective_model_kind = detected_kind
            else:
                base = unwrap_torchsim_base_model(self.model)
                base_mod = getattr(type(base), "__module__", "") or ""
                if (
                    base_mod.startswith("torch_sim.models.")
                    and not base_mod.startswith("torch_sim.models.mace")
                    and not base_mod.startswith("torch_sim.models.interface")
                ):
                    effective_model_kind = type(base).__name__
        raw_dispersion_xc = self.dispersion_xc
        self.dispersion_xc = resolve_relaxer_dispersion_xc(
            model_kind=effective_model_kind,
            mace_model_name=resolved_mace_name,
            dispersion_xc=raw_dispersion_xc,
            supplied_model=supplied_model,
        )
        if self.model is None:
            self.model = resolve_default_model(self)
        else:
            wrapped = ensure_torchsim_mace_wrapper(self.model, self.device, self.dtype)
            if wrapped is None:
                if not self._explicit_mace_model_name:
                    raise SCGORuntimeError(
                        "Could not deep-copy the supplied MACE module to cast it to "
                        f"{self.dtype} for TorchSim without mutating the live ASE "
                        "calculator, and no explicit mace_model_name was given for "
                        "clean reload. Pass a matching dtype or an explicit "
                        "mace_model_name."
                    )
                self._supplied_model = False
                self.dispersion_xc = resolve_relaxer_dispersion_xc(
                    model_kind=effective_model_kind,
                    mace_model_name=resolved_mace_name,
                    dispersion_xc=raw_dispersion_xc,
                    supplied_model=False,
                )
                self.model = resolve_default_model(self)
            else:
                self.model = wrapped
        self._sync_device_dtype_from_model()
        register_torchsim_warning_filters()
        if self.dispersion_xc is not None:
            self.model = wrap_model_with_r2scan_d3(self.model)
        else:
            extra_subs = iter_extra_sum_submodels(self.model)
            if len(extra_subs) == 1 and is_r2scan_d3_model(extra_subs[0]):
                # Supplied SumModel already wraps r²SCAN-D3: record dispersion_xc so
                # get_hessian() adds the matching D3 Hessian instead of silently dropping it.
                self.dispersion_xc = R2SCAN_DISPERSION_XC

        if self.memory_scales_with is None:
            resolved_scales = getattr(self.model, "memory_scales_with", None)
            if resolved_scales is None:
                resolved_scales = getattr(
                    unwrap_torchsim_base_model(self.model), "memory_scales_with", None
                )
            self.memory_scales_with = str(resolved_scales or "n_atoms_x_density")

        device_type = as_torch_device(self.device).type
        self._runner_kwargs = dict(self.runner_kwargs or {})

        if "autobatcher" not in self._runner_kwargs:
            use_in_flight = device_type == "cuda" and self.autobatcher is not False
            if use_in_flight:
                cap = self._autobatcher_probe_cap()
                kw: dict[str, Any] = {
                    "model": self.model,
                    "memory_scales_with": self.memory_scales_with,
                    "cutoff": self.cutoff,
                    "max_memory_scaler": self.max_memory_scaler,
                    "max_atoms_to_try": cap,
                    "max_memory_padding": self.max_memory_padding,
                }
                self._optimize_batcher = build_autobatcher(
                    self._ts.InFlightAutoBatcher, **kw
                )
                self._static_batcher = build_autobatcher(
                    self._ts.BinningAutoBatcher, **kw
                )
                self._runner_kwargs["autobatcher"] = self._optimize_batcher
            else:
                self._runner_kwargs["autobatcher"] = False

        if self.init_kwargs and "init_kwargs" not in self._runner_kwargs:
            self._runner_kwargs["init_kwargs"] = dict(self.init_kwargs)
        if self.optimizer_kwargs:
            for key, value in self.optimizer_kwargs.items():
                self._runner_kwargs.setdefault(key, value)
        self._custom_convergence_fn = "convergence_fn" in self._runner_kwargs
        self._cached_force_tol = None
        if self.force_tol is not None and not self._custom_convergence_fn:
            self._runner_kwargs["convergence_fn"] = ts.generate_force_convergence_fn(
                force_tol=self.force_tol,
                include_cell_forces=False,
            )
            self._cached_force_tol = self.force_tol
        runner_max_steps = self._runner_kwargs.pop("max_steps", None)
        if runner_max_steps is not None:
            self.max_steps = runner_max_steps

    def get_hessian(self, atoms: Atoms) -> np.ndarray | None:
        """Return analytical ``(3N, 3N)`` Hessian in eV/Å² for MACE, UMA, UPET, or custom models."""
        return compute_relaxer_analytical_hessian(self, atoms)

    def relax_batch(
        self, atoms_list: Sequence[Atoms], steps: int | None = None
    ) -> list[tuple[float, Atoms]]:
        """Relax a batch of ASE ``Atoms`` objects using TorchSim."""
        if not atoms_list:
            self.last_batch_relax_steps = []
            self.last_batch_converged = []
            return []

        resolved_steps = resolve_relax_max_steps(steps, self.max_steps)
        return self._relax_batch_recovering(
            list(atoms_list),
            steps=resolved_steps,
            same_batch_retry=True,
            scaler_backoff_steps=OOM_SCALER_BACKOFF_STEPS,
        )

    def _release_device_vram(self) -> str:
        if is_cuda_device(self.device):
            return release_gpu_memory(
                logger=logger, device=self.device, include_snapshot=True
            )
        return release_gpu_memory(logger=logger, include_snapshot=True)

    def _evict_hessian_caches(self) -> None:
        if self._hessian_calc is not None:
            if hasattr(self._hessian_calc, "reset"):
                with contextlib.suppress(AttributeError, RuntimeError):
                    self._hessian_calc.reset()
            self._hessian_calc = None
        self._d3_hessian_model = None

    def _evict_and_release_vram(self) -> str:
        evict_batcher_cached_states(self._optimize_batcher, self._static_batcher)
        self._evict_hessian_caches()
        return self._release_device_vram()

    def _run_items_recovering_oom[ItemT, ResultT, SplitMetaT](
        self,
        items: list[ItemT],
        *,
        run_once_fn: Callable[[list[ItemT]], list[ResultT]],
        item_noun: str,
        same_batch_retry: bool = True,
        scaler_backoff_steps: int = 0,
        scaler_kind: str | None = None,
        on_single_item_oom: Callable[[ItemT, str, str], list[ResultT]],
        snapshot_split_meta: Callable[[int], SplitMetaT] | None = None,
        on_split_merge: Callable[[SplitMetaT, SplitMetaT], None] | None = None,
    ) -> list[ResultT]:
        return run_items_recovering_oom(
            items,
            run_once_fn=run_once_fn,
            evict_and_release_vram=self._evict_and_release_vram,
            backoff_scalers=lambda factor: self._backoff_batcher_scalers(
                factor, kind=scaler_kind
            ),
            item_noun=item_noun,
            same_batch_retry=same_batch_retry,
            scaler_backoff_steps=scaler_backoff_steps,
            on_single_item_oom=on_single_item_oom,
            snapshot_split_meta=snapshot_split_meta,
            on_split_merge=on_split_merge,
            is_oom_fn=is_cuda_oom_error,
        )

    def _relax_batch_recovering(
        self,
        atoms_list: list[Atoms],
        *,
        steps: int | None,
        same_batch_retry: bool,
        scaler_backoff_steps: int = 0,
    ) -> list[tuple[float, Atoms]]:
        def _raise_single_structure(
            _item: Atoms, oom_msg: str, report: str
        ) -> list[tuple[float, Atoms]]:
            raise SCGORuntimeError(
                "TorchSim ran out of GPU memory while relaxing one structure "
                f"({oom_msg}). {report}."
            ) from None

        def _snapshot_meta(expected_len: int) -> tuple[int, list[int], list[bool]]:
            return (
                expected_len,
                list(self.last_batch_relax_steps),
                list(self.last_batch_converged),
            )

        def _merge_meta(
            left_meta: tuple[int, list[int], list[bool]],
            right_meta: tuple[int, list[int], list[bool]],
        ) -> None:
            left_n, left_steps, left_conv = left_meta
            right_n, right_steps, right_conv = right_meta
            if (
                left_n > 0
                and right_n > 0
                and len(left_steps) == left_n
                and len(right_steps) == right_n
            ):
                self.last_batch_relax_steps = left_steps + right_steps
            else:
                self.last_batch_relax_steps = []
            if (
                left_n > 0
                and right_n > 0
                and len(left_conv) == left_n
                and len(right_conv) == right_n
            ):
                self.last_batch_converged = left_conv + right_conv
            else:
                self.last_batch_converged = []

        eff_steps = steps if steps is not None else self.max_steps
        active_kind = "static" if eff_steps == 0 else "relax"
        return self._run_items_recovering_oom(
            atoms_list,
            run_once_fn=lambda batch: self._relax_batch_once(batch, steps=steps),
            item_noun="structures",
            same_batch_retry=same_batch_retry,
            scaler_backoff_steps=scaler_backoff_steps,
            scaler_kind=active_kind,
            on_single_item_oom=_raise_single_structure,
            snapshot_split_meta=_snapshot_meta,
            on_split_merge=_merge_meta,
        )

    def _prepare_batch_atoms(
        self,
        atoms_list: Sequence[Atoms],
        *,
        always_state: bool = False,
        include_constraints: bool = True,
        allow_point_group: bool = True,
    ) -> tuple[list[Atoms], Any]:
        """Prepare ASE atoms for TorchSim (constraints + FairChem extras)."""
        use_pg = (
            include_constraints
            and allow_point_group
            and self.target_point_group is not None
            and not self.surface_mode
        )
        atoms_seq = [copy_atoms(a) for a in atoms_list] if use_pg else list(atoms_list)

        if include_constraints and not use_pg and any(a.constraints for a in atoms_seq):
            from scgo.symmetry.constraints import PointGroupProjection

            if any(
                isinstance(c, PointGroupProjection)
                for a in atoms_seq
                for c in a.constraints
            ):
                raise SCGOValidationError(
                    "Attached PointGroupProjection constraint cannot be enforced "
                    "by TorchSim when target_point_group is unset, "
                    "surface_mode=True, or point-group projection is disabled."
                )

        dev: Any = self.device
        dt: Any = self.dtype
        ts_fix = None
        if include_constraints:
            from scgo.calculators.torchsim_constraints import (
                build_torchsim_fixatoms_from_ase_batch,
            )

            ts_fix = build_torchsim_fixatoms_from_ase_batch(atoms_seq, dev)
        has_bond_constraints = include_constraints and any(
            isinstance(c, ASEFixBondLengths) for a in atoms_seq for c in a.constraints
        )
        ts_bond = None
        ts_pg = None
        if has_bond_constraints or use_pg:
            from scgo.calculators.torchsim_constraints import (
                build_torchsim_fixbondlengths_from_ase_batch,
                build_torchsim_point_group_from_ase_batch,
            )

            if has_bond_constraints:
                fixed_indices = (
                    getattr(ts_fix, "atom_idx", None) if ts_fix is not None else None
                )
                ts_bond = build_torchsim_fixbondlengths_from_ase_batch(
                    atoms_seq, dev, fixed_atom_indices=fixed_indices
                )
            if use_pg:
                from scgo.system_types.composition import as_adsorbate_definition

                ts_pg = build_torchsim_point_group_from_ase_batch(
                    atoms_seq,
                    self.target_point_group,
                    tol=float(self.symmetry_tol),
                    device=dev,
                    dtype=dt,
                    n_slab=int(self.n_slab),
                    adsorbate_definition=as_adsorbate_definition(
                        self.adsorbate_definition
                    ),
                )
        batch_constraints: list[Any] = [
            c for c in (ts_fix, ts_bond, ts_pg) if c is not None
        ]
        fairchem_extras = self._build_fairchem_charge_spin_extras(atoms_seq)
        system_in: Any
        if always_state or batch_constraints or fairchem_extras is not None:
            system_in = self._ts.initialize_state(atoms_seq, dev, dt)
            if batch_constraints:
                system_in.constraints = batch_constraints
            if fairchem_extras is not None:
                charges, spins = fairchem_extras
                system_in.system_extras["charge"] = charges
                system_in.system_extras["spin"] = spins
        else:
            system_in = atoms_seq
        return atoms_seq, system_in

    def _results_from_static_props(
        self,
        props: Sequence[dict[str, Any]],
        *,
        atoms_seq: Sequence[Atoms],
        fixed_indices_per_sys: Sequence[Sequence[int]],
    ) -> list[tuple[float, Atoms]]:
        """Map ``ts.static`` property dicts onto ASE ``(energy, atoms)`` results."""
        if len(props) != len(atoms_seq):
            raise SCGORuntimeError(
                "TorchSim static returned mismatched counts for atoms and energies"
            )

        self.last_batch_relax_steps = [0] * len(atoms_seq)
        self.last_batch_converged = []
        results: list[tuple[float, Atoms]] = []
        for idx, prop in enumerate(props):
            energy_t = prop.get("potential_energy")
            if energy_t is None:
                raise SCGORuntimeError(
                    "TorchSim static did not return potential_energy"
                )
            energy = float(energy_t.detach().cpu().reshape(-1)[0])
            out = copy_atoms(atoms_seq[idx])
            forces_t = prop.get("forces")
            forces = (
                np.asarray(forces_t.detach().cpu().numpy(), dtype=np.float64)
                if forces_t is not None
                else None
            )
            final_fmax: float | None = None
            if forces is not None:
                fixed_idx = fixed_indices_per_sys[idx]
                if len(forces) > 0 and fixed_idx:
                    mobile_mask = np.ones(len(forces), dtype=bool)
                    mobile_mask[list(fixed_idx)] = False
                    mobile_forces = forces[mobile_mask]
                else:
                    mobile_forces = forces
                final_fmax = (
                    float(np.linalg.norm(mobile_forces, axis=1).max())
                    if len(mobile_forces) > 0
                    else 0.0
                )
            _finalize_torchsim_atoms(
                out,
                atoms_seq[idx],
                energy,
                forces=forces,
                relaxation_steps=0,
                final_fmax=final_fmax,
            )
            results.append((energy, out))
        return results

    def _single_point_batch(
        self,
        atoms_list: Sequence[Atoms],
    ) -> list[tuple[float, Atoms]]:
        """True single-point PES eval via ``ts.static``."""
        static_arg = self._static_batcher if self._static_batcher is not None else False
        atoms_seq, system_in = self._prepare_batch_atoms(
            atoms_list, always_state=False, include_constraints=False
        )
        fixed_indices_per_sys = [sorted(extract_fixatoms_indices(a)) for a in atoms_seq]
        logger.debug("Running TorchSim single-point evaluation via static()")

        def _static_once(state_arg: Any = system_in):
            self._maybe_calibrate_batcher_vram(
                static_arg,
                atoms_seq,
                self.model,
                probe_cap=self._autobatcher_probe_cap(),
                prebuilt_state=state_arg if hasattr(state_arg, "n_groups") else None,
            )
            return self._ts.static(  # type: ignore[call-arg]
                system=state_arg, model=self.model, autobatcher=static_arg
            )

        try:
            props = self._run_with_max_metric_retry(
                "single-point",
                _static_once,
                max_metric_warning=(
                    "Cached/sticky max_memory_scaler too tight for this single-point "
                    "batch (%s); resetting batchers and re-probing GPU memory"
                ),
            )
            return self._results_from_static_props(
                props,
                atoms_seq=atoms_seq,
                fixed_indices_per_sys=fixed_indices_per_sys,
            )
        finally:
            evict_batcher_cached_states(
                self._optimize_batcher, self._static_batcher, static_arg
            )

    def _run_with_max_metric_retry(
        self,
        kind: str,
        fn: Any,
        *,
        max_metric_warning: str,
        batcher_override: Any = None,
        probe_cap_override: int | None = None,
    ) -> Any:
        def _on_complete(captured: list[str]) -> None:
            self._maybe_announce_autobatcher(
                kind,
                captured,
                batcher_override=batcher_override,
                probe_cap_override=probe_cap_override,
            )

        try:
            return call_torchsim_quiet(fn, on_complete=_on_complete)
        except ValueError as exc:
            if not self._is_max_metric_value_error(exc):
                raise
            logger.warning(max_metric_warning, exc)
            self._reset_and_reprobe(extra_batcher=batcher_override)
            return call_torchsim_quiet(fn, on_complete=_on_complete)

    @staticmethod
    def _is_max_metric_value_error(exc: BaseException) -> bool:
        return isinstance(exc, ValueError) and "max_metric" in str(exc)

    def _autobatcher_probe_cap(self) -> int:
        return int(
            self.max_atoms_to_try
            or self.expected_max_atoms
            or self._workload_probe_cap
            or DEFAULT_AUTOBATCHER_PROBE_CAP_ATOMS
        )

    def ensure_workload_probe_cap(self, workload_atoms: int) -> None:
        """Align unpinned batcher probe caps to the active campaign workload size."""
        if self.max_atoms_to_try is not None or self.expected_max_atoms is not None:
            return
        w_atoms = max(1, int(workload_atoms))
        prev = self._workload_probe_cap
        if prev is not None and w_atoms <= int(prev):
            return
        self._workload_probe_cap = w_atoms
        for batcher in (self._optimize_batcher, self._static_batcher):
            if batcher is not None and not isinstance(batcher, bool):
                if hasattr(batcher, "max_atoms_to_try"):
                    batcher.max_atoms_to_try = w_atoms
                if (
                    prev is not None
                    and self.max_memory_scaler is None
                    and getattr(batcher, "max_memory_scaler", None) is not None
                ):
                    clear_batcher_scaler(batcher)
                    self._announced_autobatcher_kinds.clear()

    def _backoff_batcher_scalers(
        self,
        factor: float = OOM_SCALER_BACKOFF_FACTOR,
        *,
        kind: str | None = None,
    ) -> bool:
        """Step down auto-calibrated batcher scalers after a runtime OOM."""
        if self.max_memory_scaler is not None:
            return False
        backed_off = False
        f_val = float(
            np.clip(
                factor, OOM_SCALER_BACKOFF_MIN_FACTOR, OOM_SCALER_BACKOFF_MAX_FACTOR
            )
        )
        if kind in (None, "neb") and self._neb_vram_state.step_down(f_val):
            backed_off = True

        batchers_to_backoff: list[Any] = []
        if kind in (None, "relax"):
            batchers_to_backoff.append(self._optimize_batcher)
            runner_b = self._runner_kwargs.get("autobatcher")
            if runner_b is not None and runner_b is not self._optimize_batcher:
                batchers_to_backoff.append(runner_b)
        if kind in (None, "static"):
            batchers_to_backoff.append(self._static_batcher)

        for batcher in batchers_to_backoff:
            if batcher is None or isinstance(batcher, bool):
                continue
            scaler = getattr(batcher, "max_memory_scaler", None)
            if scaler is not None:
                b_floor = getattr(batcher, "_scgo_min_group_scaler", None)
                reduced = step_down_scaler(float(scaler), b_floor, f_val)
                if reduced is not None:
                    cast(Any, batcher).max_memory_scaler = reduced
                    cast(Any, batcher)._scgo_vram_clamped_groups = None
                    backed_off = True
        return backed_off

    def _maybe_calibrate_batcher_vram(
        self,
        batcher: Any,
        system_in: Any,
        model: Any,
        *,
        probe_cap: int,
        prebuilt_state: Any | None = None,
    ) -> None:
        """Seed ``batcher.max_memory_scaler`` to ~``target_vram_fraction`` of free CUDA VRAM."""
        if batcher is None or isinstance(batcher, bool):
            return
        if not is_cuda_device(self.device) or not torch.cuda.is_available():
            return
        batcher_types = tuple(
            t
            for t in (
                getattr(self._ts, "InFlightAutoBatcher", None),
                getattr(self._ts, "BinningAutoBatcher", None),
            )
            if isinstance(t, type)
        )
        if not batcher_types or not isinstance(batcher, batcher_types):
            return
        mem_scales = str(
            getattr(batcher, "memory_scales_with", self.memory_scales_with)
        )
        eff_cutoff = float(getattr(batcher, "cutoff", self.cutoff))
        existing_scaler = getattr(batcher, "max_memory_scaler", None)
        if existing_scaler is not None:
            clamped_groups = getattr(batcher, "_scgo_vram_clamped_groups", None)
            needs_reprobe = clamped_groups is not None and count_incoming_groups(
                system_in
            ) > int(clamped_groups)
            if not needs_reprobe:
                incoming_max = max_incoming_group_scaler(
                    self._ts,
                    self.dtype,
                    system_in,
                    memory_scales_with=mem_scales,
                    cutoff=eff_cutoff,
                )
                if incoming_max is not None and incoming_max > float(existing_scaler):
                    needs_reprobe = True
                    if self.max_memory_scaler is not None and incoming_max > float(
                        self.max_memory_scaler
                    ):
                        logger.warning(
                            "Incoming group metric (%.4g) exceeds pinned "
                            "max_memory_scaler (%.4g); clearing pin and re-probing VRAM",
                            float(incoming_max),
                            float(self.max_memory_scaler),
                        )
                        self.max_memory_scaler = None
            if not needs_reprobe:
                return
            cast(Any, batcher).max_memory_scaler = None
        cal_target = prebuilt_state if prebuilt_state is not None else system_in
        calibrated, clamped_at, min_group_scaler = calibrate_vram_with_meta(
            self._ts,
            self.device,
            self.dtype,
            cal_target,
            model,
            probe_cap=probe_cap,
            memory_scales_with=mem_scales,
            cutoff=eff_cutoff,
            max_memory_padding=self.max_memory_padding,
            target_vram_fraction=self.target_vram_fraction,
        )
        if calibrated is not None and calibrated > 0:
            cast(Any, batcher).max_memory_scaler = float(calibrated)
            cast(Any, batcher)._scgo_vram_clamped_groups = clamped_at
            cast(Any, batcher)._scgo_min_group_scaler = min_group_scaler
        elif min_group_scaler is not None and min_group_scaler > 0:
            cast(Any, batcher).max_memory_scaler = float(min_group_scaler)
            cast(Any, batcher)._scgo_vram_clamped_groups = None
            cast(Any, batcher)._scgo_min_group_scaler = float(min_group_scaler)

    def _maybe_announce_autobatcher(
        self,
        kind: str,
        captured: list[str],
        *,
        batcher_override: Any = None,
        probe_cap_override: int | None = None,
    ) -> None:
        if captured and logger.isEnabledFor(logging.DEBUG):
            for line in captured:
                logger.debug("%s", line.rstrip("\n"))
        batcher = (
            batcher_override
            if batcher_override is not None
            else (self._optimize_batcher if kind == "relax" else self._static_batcher)
        )
        if batcher is None or isinstance(batcher, bool):
            return
        scaler = getattr(batcher, "max_memory_scaler", None)
        if scaler is None or kind in self._announced_autobatcher_kinds:
            return
        self._announced_autobatcher_kinds.add(kind)
        logger.info(
            "TorchSim autobatcher (%s): estimated max_memory_scaler=%.4g "
            "(probe cap %d atoms)",
            kind,
            float(scaler),
            int(
                probe_cap_override
                if probe_cap_override is not None
                else self._autobatcher_probe_cap()
            ),
        )

    def _reset_and_reprobe(self, extra_batcher: Any = None) -> None:
        """Drop sticky native-batcher scalers, evict cached GPU states, and re-probe."""
        self.max_memory_scaler = None
        self._neb_vram_state.reset()
        runner_b = self._runner_kwargs.get("autobatcher")
        batchers_to_reset = (
            self._optimize_batcher,
            self._static_batcher,
            runner_b,
            extra_batcher,
        )
        evict_batcher_cached_states(*batchers_to_reset)
        clear_batcher_scaler(*batchers_to_reset)
        self._announced_autobatcher_kinds.clear()
        self._release_device_vram()

    def _run_optimize_with_step_counting(
        self,
        atoms_seq: list[Atoms],
        system_in: Any,
        runner_kwargs: dict[str, Any],
    ) -> Any:
        """Run ``ts.optimize`` with per-system step counting and max-metric retry."""
        optimizer_arg: Any = self.optimizer
        prebuilt_state: Any | None = (
            system_in if hasattr(system_in, "n_groups") else None
        )
        can_count_steps = (
            self._ts.optimize is self._real_ts_optimize
            and self.optimizer in self._optim_registry
        )
        needs_state_extras = self._ts.optimize is self._real_ts_optimize and (
            can_count_steps or self._custom_convergence_fn
        )
        if needs_state_extras:
            if not hasattr(system_in, "system_extras"):
                system_in = self._ts.initialize_state(
                    atoms_seq, cast(Any, self.device), cast(Any, self.dtype)
                )
            prebuilt_state = system_in
        if can_count_steps:
            init_fn, step_fn = self._optim_registry[self.optimizer]

            def _counted_step(state: Any, model: Any, **kw: Any) -> Any:
                out = step_fn(state=state, model=model, **kw)
                counts = out.system_extras.get("scgo_relax_steps")
                if counts is not None:
                    out.system_extras["scgo_relax_steps"] = counts + 1
                return out

            optimizer_arg = (init_fn, _counted_step)

        effective_runner_kwargs = dict(runner_kwargs)
        raw_conv_fn = effective_runner_kwargs.get("convergence_fn")
        if self._custom_convergence_fn and callable(raw_conv_fn):
            orig_conv_fn = raw_conv_fn

            def _capturing_conv(*args: Any, **kw: Any) -> Any:
                res = orig_conv_fn(*args, **kw)
                vals = (
                    res.detach().cpu().reshape(-1).tolist()
                    if hasattr(res, "detach")
                    else list(res)
                )
                state_arg = args[0] if args else kw.get("state")
                extras = getattr(state_arg, "system_extras", None)
                orig_idx = (
                    extras.get("scgo_orig_idx") if isinstance(extras, dict) else None
                )
                if (
                    orig_idx is not None
                    and self._captured_custom_convergence is not None
                ):
                    idxs = (
                        orig_idx.detach().cpu().reshape(-1).tolist()
                        if hasattr(orig_idx, "detach")
                        else list(orig_idx)
                    )
                    if len(idxs) == len(vals):
                        for idx_i, flag in zip(idxs, vals, strict=True):
                            pos = int(idx_i)
                            if 0 <= pos < len(self._captured_custom_convergence):
                                self._captured_custom_convergence[pos] = bool(flag)
                elif len(vals) == len(atoms_seq):
                    self._captured_custom_convergence = [bool(v) for v in vals]
                if len(vals) == len(atoms_seq):
                    if len(args) >= 2:
                        self._last_custom_convergence_energy = args[1]
                    elif "last_energy" in kw:
                        self._last_custom_convergence_energy = kw["last_energy"]
                return res

            effective_runner_kwargs["convergence_fn"] = _capturing_conv

        def _optimize_once(state_arg: Any = system_in) -> Any:
            self._captured_custom_convergence = (
                [None] * len(atoms_seq) if self._custom_convergence_fn else None
            )
            self._last_custom_convergence_energy = None
            if hasattr(state_arg, "system_extras"):
                if can_count_steps:
                    state_arg.system_extras["scgo_relax_steps"] = torch.zeros(
                        len(atoms_seq), dtype=torch.long, device=self.device
                    )
                if self._custom_convergence_fn:
                    state_arg.system_extras["scgo_orig_idx"] = torch.arange(
                        len(atoms_seq), dtype=torch.long, device=self.device
                    )
            self._maybe_calibrate_batcher_vram(
                effective_runner_kwargs.get("autobatcher"),
                atoms_seq,
                self.model,
                probe_cap=self._autobatcher_probe_cap(),
                prebuilt_state=prebuilt_state,
            )
            return self._ts.optimize(  # type: ignore[call-arg]
                system=state_arg,
                model=self.model,
                optimizer=optimizer_arg,
                **effective_runner_kwargs,
            )

        custom_batcher = runner_kwargs.get("autobatcher")
        try:
            return self._run_with_max_metric_retry(
                "relax",
                _optimize_once,
                max_metric_warning=(
                    "Cached/sticky max_memory_scaler too tight for this batch (%s); "
                    "resetting batchers and re-probing GPU memory"
                ),
                batcher_override=(
                    None if isinstance(custom_batcher, bool) else custom_batcher
                ),
            )
        finally:
            evict_batcher_cached_states(
                self._optimize_batcher, self._static_batcher, custom_batcher
            )

    def _evaluate_batch_convergence(
        self,
        state: Any,
        relaxed_atoms: Sequence[Atoms],
        energies: Sequence[float],
        fmax_list: Sequence[float | None],
        runner_kwargs: dict[str, Any],
    ) -> list[bool | None]:
        """Compute per-system convergence flags, rejecting non-finite states."""
        converged: list[bool | None] = [None] * len(relaxed_atoms)
        if not self._custom_convergence_fn and self.force_tol is not None:
            tol_f = float(self.force_tol)
            converged = [
                None if fmax_i is None else (math.isfinite(fmax_i) and fmax_i < tol_f)
                for fmax_i in fmax_list
            ]
        elif self._custom_convergence_fn and callable(
            conv_fn := runner_kwargs.get("convergence_fn")
        ):
            captured = getattr(self, "_captured_custom_convergence", None)
            if (
                captured is not None
                and len(captured) == len(relaxed_atoms)
                and None not in captured
            ):
                converged = [bool(v) for v in captured]
            else:
                try:
                    raw_conv = conv_fn(
                        state, getattr(self, "_last_custom_convergence_energy", None)
                    )
                    vals = (
                        raw_conv.detach().cpu().reshape(-1).tolist()
                        if hasattr(raw_conv, "detach")
                        else list(raw_conv)
                    )
                    if len(vals) == len(relaxed_atoms):
                        converged = [bool(v) for v in vals]
                except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
                    logger.warning("Custom convergence_fn evaluation failed: %s", exc)

        return [
            False
            if (
                flag is True
                and not (
                    math.isfinite(energy_i)
                    and bool(np.all(np.isfinite(relaxed_i.get_positions())))
                )
            )
            else flag
            for flag, energy_i, relaxed_i in zip(
                converged, energies, relaxed_atoms, strict=True
            )
        ]

    def _unpack_relaxed_state(
        self,
        state: Any,
        atoms_seq: Sequence[Atoms],
        *,
        runner_kwargs: dict[str, Any],
        max_steps_now: int,
    ) -> list[tuple[float, Atoms]]:
        """Unpack energies, forces, convergence, and finalized Atoms from a state."""
        steps_per_sys = _per_system_steps_from_optimize_state(state, len(atoms_seq))
        self.last_batch_relax_steps = (
            list(steps_per_sys) if steps_per_sys is not None else []
        )

        energies_tensor = getattr(state, "energy", None)
        if energies_tensor is None:
            raise SCGORuntimeError(
                "TorchSim optimize did not return energy information"
            )
        energies = [
            float(v) for v in energies_tensor.detach().cpu().reshape(-1).tolist()
        ]
        relaxed_atoms = state.to_atoms()
        if len(relaxed_atoms) != len(energies):
            raise SCGORuntimeError(
                "TorchSim returned mismatched counts for atoms and energies"
            )

        forces_tensor = getattr(state, "forces", None)
        forces_list: list[np.ndarray] | None = None
        if forces_tensor is not None:
            forces_np = forces_tensor.detach().cpu().numpy()
            forces_list, offset = [], 0
            for atoms in relaxed_atoms:
                forces_list.append(forces_np[offset : offset + len(atoms)])
                offset += len(atoms)
            if offset != forces_np.shape[0]:
                raise SCGORuntimeError(
                    f"Forces shape mismatch: expected {offset} total atoms, "
                    f"got {forces_np.shape[0]} forces"
                )

        fmax_list: list[float | None] = (
            [
                float(np.linalg.norm(f, axis=1).max()) if len(f) > 0 else 0.0
                for f in forces_list
            ]
            if forces_list is not None
            else [None] * len(relaxed_atoms)
        )
        converged_list = self._evaluate_batch_convergence(
            state, relaxed_atoms, energies, fmax_list, runner_kwargs
        )
        self.last_batch_converged = (
            [bool(c) for c in converged_list]
            if converged_list and None not in converged_list
            else []
        )

        if logger.isEnabledFor(logging.DEBUG):
            n_unconv = converged_list.count(False)
            if n_unconv > 0:
                unconv_fmax = [
                    f
                    for f, c in zip(fmax_list, converged_list, strict=True)
                    if c is False and f is not None
                ]
                worst_fmax = (
                    max(unconv_fmax)
                    if unconv_fmax and all(math.isfinite(f) for f in unconv_fmax)
                    else float("nan")
                )
                logger.debug(
                    "TorchSim relax_batch: %d/%d structures did not %s "
                    "within max_steps=%d (worst fmax=%.4g)",
                    n_unconv,
                    len(relaxed_atoms),
                    f"reach force_tol={float(self.force_tol):g}"
                    if self.force_tol is not None
                    else "converge",
                    max_steps_now,
                    worst_fmax,
                )
            elif steps_per_sys is not None:
                logger.debug(
                    "TorchSim relax_batch: %d structures, steps_taken=%s (max_steps=%d)",
                    len(atoms_seq),
                    steps_per_sys,
                    max_steps_now,
                )

        return [
            (
                energy,
                _finalize_torchsim_atoms(
                    relaxed,
                    atoms_seq[idx],
                    energy,
                    forces=forces_list[idx] if forces_list is not None else None,
                    relaxation_steps=(
                        steps_per_sys[idx] if steps_per_sys is not None else None
                    ),
                    final_fmax=fmax_list[idx],
                    relax_converged=converged_list[idx],
                    reattach_metadata=True,
                ),
            )
            for idx, (energy, relaxed) in enumerate(
                zip(energies, relaxed_atoms, strict=True)
            )
        ]

    def _relax_batch_once(
        self,
        atoms_list: Sequence[Atoms],
        *,
        steps: int | None,
    ) -> list[tuple[float, Atoms]]:
        runner_kwargs = self._runner_kwargs.copy()
        if not self._custom_convergence_fn:
            if self.force_tol is not None:
                if (
                    self.force_tol != self._cached_force_tol
                    or "convergence_fn" not in self._runner_kwargs
                ):
                    self._runner_kwargs["convergence_fn"] = (
                        self._ts.generate_force_convergence_fn(
                            force_tol=self.force_tol,
                            include_cell_forces=False,
                        )
                    )
                    self._cached_force_tol = self.force_tol
                runner_kwargs["convergence_fn"] = self._runner_kwargs["convergence_fn"]
            else:
                runner_kwargs.pop("convergence_fn", None)
        max_steps_now = resolve_relax_max_steps(steps, self.max_steps)
        runner_kwargs["max_steps"] = max_steps_now
        if max_steps_now == 0:
            return self._single_point_batch(atoms_list)
        sbs = int(
            runner_kwargs.get("steps_between_swaps", _DEFAULT_STEPS_BETWEEN_SWAPS)
        )
        if sbs <= 0 or max_steps_now % sbs != 0:
            runner_kwargs["steps_between_swaps"] = (
                1 if max_steps_now < sbs else math.gcd(max_steps_now, max(1, sbs))
            )

        atoms_seq, system_in = self._prepare_batch_atoms(atoms_list)
        state = self._run_optimize_with_step_counting(
            atoms_seq, system_in, runner_kwargs
        )
        return self._unpack_relaxed_state(
            state, atoms_seq, runner_kwargs=runner_kwargs, max_steps_now=max_steps_now
        )

    def relax_neb_bands(
        self,
        bands: Sequence[Sequence[Atoms]],
        *,
        fmax: float,
        max_steps: int | Sequence[int],
        spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
        climb: bool = False,
        two_stage: Sequence[bool] | bool = False,
        max_concurrent_bands: int | None = None,
        max_batch_atoms: int | None = None,
        n_slab: int | None = None,
    ) -> list[NebBandRelaxOutput]:
        """Optimize one or more NEB bands on GPU/CPU using native TorchSim NEB forces."""
        return relax_neb_bands_for_relaxer(
            self,
            bands,
            fmax=fmax,
            max_steps=max_steps,
            spring_constant=spring_constant,
            climb=climb,
            two_stage=two_stage,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
            n_slab=n_slab,
        )

    def _is_model_kind(self, kind: str) -> bool:
        detected = classify_torchsim_model(self.model)
        if detected is not None:
            return detected == kind
        return canonical_model_kind(self.model_kind or "mace") == kind

    def _build_fairchem_charge_spin_extras(
        self, atoms_seq: Sequence[Atoms]
    ) -> tuple[Any, Any] | None:
        if not atoms_seq or not self._is_model_kind("fairchem"):
            return None
        base_model = unwrap_torchsim_base_model(self.model)
        task_raw = getattr(base_model, "task_name", None) or self.fairchem_task_name
        task_str = str(getattr(task_raw, "value", task_raw) or "").strip().lower()
        has_explicit = any(
            at.info.get("charge") is not None or at.info.get("spin") is not None
            for at in atoms_seq
        )
        if task_str != "omol" and not has_explicit:
            return None
        default_spin = 1 if task_str == "omol" else 0
        charges, spins = (
            torch.tensor(
                [
                    default if at.info.get(key) is None else int(at.info[key])
                    for at in atoms_seq
                ],
                dtype=torch.long,
                device=self.device,
            )
            for key, default in (("charge", 0), ("spin", default_spin))
        )
        return charges, spins

    def _sync_device_dtype_from_model(self) -> None:
        for attr, explicit, eq_fn in (
            ("device", self._explicit_device, devices_equivalent),
            ("dtype", self._explicit_dtype, lambda a, b: a == b),
        ):
            model_val = getattr(self.model, attr, None)
            if model_val is None:
                continue
            cur_val = getattr(self, attr)
            if explicit and not eq_fn(cur_val, model_val):
                logger.warning(
                    "TorchSimBatchRelaxer %s=%s differs from model.%s=%s; "
                    "using model %s %s",
                    attr,
                    cur_val,
                    attr,
                    model_val,
                    attr,
                    model_val,
                )
            setattr(self, attr, model_val)
        if self._is_model_kind("upet"):
            logger.info(
                "UPET/TorchSim model ready: device=%s dtype=%s model_kind=%s",
                self.device,
                self.dtype,
                self.model_kind,
            )

    def __repr__(self) -> str:
        return (
            f"TorchSimBatchRelaxer(model_kind={self.model_kind!r}, "
            f"device={self.device!r}, max_steps={self.max_steps!r})"
        )

    def __deepcopy__(self, memo):  # pragma: no cover - deepcopy helper
        memo[id(self)] = self
        return self


_TORCHSIM_RELAXER_INIT_FIELDS: frozenset[str] = frozenset(
    f.name for f in dataclasses.fields(TorchSimBatchRelaxer) if f.init
)
