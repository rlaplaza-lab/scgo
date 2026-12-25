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
import copy
import dataclasses
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths

from scgo.calculators.ase_batch_relaxer import (
    finalize_non_finite_atoms_tags,
    resolve_relax_max_steps,
)
from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    DispersionXC,
    resolve_relaxer_dispersion_xc,
    wrap_model_with_r2scan_d3,
)
from scgo.calculators.torch_device import (
    as_torch_device,
    devices_equivalent,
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
    calibrate_vram_with_meta,
    call_torchsim_quiet,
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
    relaxer_fields_from_live_calculator,
    resolve_default_model,
    unwrap_torchsim_base_model,
)
from scgo.calculators.torchsim_neb import (
    NebBandRelaxOutput,
    relax_neb_bands_for_relaxer,
    relax_neb_subset_once,
    run_neb_stage,
    unwrap_periodic_neb_band,
)
from scgo.calculators.torchsim_params import (
    build_torchsim_params,
    canonical_model_kind,
)
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_SYMMETRY_TOL,
    DEFAULT_UPET_VERSION,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.helpers import (
    copy_atoms,
    ensure_float64_forces,
    extract_fixatoms_indices,
)
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_TORCHSIM_MAX_STEPS: int = 100
_DEFAULT_TORCHSIM_CUTOFF_A: float = 6.0

_ItemT = TypeVar("_ItemT")
_ResultT = TypeVar("_ResultT")
_SplitMetaT = TypeVar("_SplitMetaT")

__all__ = [
    "TorchSimBatchRelaxer",
    "build_torchsim_fixatoms_from_ase_batch",
    "build_torchsim_relaxer",
    "collect_ase_fixatoms_indices",
]


def collect_ase_fixatoms_indices(atoms: Atoms) -> list[int]:
    """Return sorted unique indices fixed by ASE :class:`ase.constraints.FixAtoms`.

    Negative indices (ASE allows ``FixAtoms(indices=[-1])``) are normalized to
    their positive equivalents so that batching them into global TorchSim
    indices cannot freeze the wrong atom.

    Raises:
        SCGOValidationError: If an unsupported ASE constraint is attached (instead
            of silently dropping it during GPU relaxation).
    """
    from scgo.symmetry.constraints import PointGroupProjection

    unsupported = [
        type(c).__name__
        for c in atoms.constraints
        if not isinstance(c, (ASEFixAtoms, ASEFixBondLengths, PointGroupProjection))
    ]
    if unsupported:
        names = ", ".join(sorted(set(unsupported)))
        raise SCGOValidationError(
            f"Unsupported ASE constraint(s) for TorchSim batched execution: {names}. "
            "Only FixAtoms, FixBondLengths, and PointGroupProjection are supported."
        )

    n_atoms = len(atoms)
    if n_atoms == 0:
        if any(isinstance(c, ASEFixAtoms) for c in atoms.constraints):
            logger.warning("Ignoring FixAtoms on an empty Atoms object")
        return []

    return sorted(extract_fixatoms_indices(atoms))


def build_torchsim_fixatoms_from_ase_batch(
    atoms_list: Sequence[Atoms],
    device: object,
) -> Any:
    """Map per-structure ASE ``FixAtoms`` to one TorchSim ``FixAtoms`` (global indices)."""
    from torch_sim.constraints import FixAtoms as TSFixAtoms  # type: ignore

    register_torchsim_warning_filters()

    merged: list[int] = []
    offset = 0
    for atoms in atoms_list:
        merged.extend(offset + idx for idx in collect_ase_fixatoms_indices(atoms))
        offset += len(atoms)
    if not merged:
        return None
    idx_t = torch.tensor(merged, device=device, dtype=torch.long)
    return TSFixAtoms(atom_idx=idx_t)


def _finalize_torchsim_atoms(
    out: Atoms,
    reference: Atoms,
    energy: float,
    *,
    forces: np.ndarray | None = None,
    relaxation_steps: int | None = None,
    final_fmax: float | None = None,
    relax_converged: bool | None = None,
    reattach_metadata: bool = False,
) -> Atoms:
    """Apply shared static/optimize result finalization to one Atoms object."""
    if reattach_metadata:
        _reattach_input_metadata(out, reference)
    if forces is not None:
        forces_arr = np.asarray(forces, dtype=np.float64)
        if forces_arr.shape[0] != len(out):
            raise SCGORuntimeError(
                f"Forces shape mismatch: expected {len(out)} atoms, "
                f"got {forces_arr.shape[0]}"
            )
        out.arrays["forces"] = forces_arr
    elif "forces" in out.arrays or out.calc is not None:
        ensure_float64_forces(out)
    tag_kwargs: dict[str, Any] = {}
    if relaxation_steps is not None:
        tag_kwargs["relaxation_steps"] = relaxation_steps
    if final_fmax is not None and math.isfinite(final_fmax):
        tag_kwargs["final_fmax"] = float(final_fmax)
    if relax_converged is not None:
        tag_kwargs["relax_converged"] = bool(relax_converged)
    finite_tags = {**tag_kwargs, "potential_energy": energy, "raw_score": -energy}
    finalize_non_finite_atoms_tags(
        out,
        energy,
        extra_tags=tag_kwargs,
        finite_tags=finite_tags,
        source_label="TorchSim",
    )
    return out


def _reattach_input_metadata(relaxed: Atoms, source: Atoms) -> None:
    """Copy ``tags`` / ``constraints`` / ``info`` from the input onto an output."""
    if len(relaxed) == len(source):
        relaxed.set_tags(source.get_tags())
        if source.constraints:
            relaxed.set_constraint(copy.deepcopy(source.constraints))
    for key, value in source.info.items():
        if key in relaxed.info:
            continue
        relaxed.info[key] = (
            copy.deepcopy(value)
            if key == "data"
            else (dict(value) if isinstance(value, dict) else value)
        )


def _coerce_per_system_steps(val: Any, n_systems: int) -> list[int] | None:
    """Coerce a scalar or length-``n_systems`` tensor/sequence into per-system step counts."""
    if val is None or n_systems <= 0:
        return None
    try:
        if hasattr(val, "detach"):
            t = val.detach().cpu()
            if t.ndim == 0 or int(t.numel()) == 1:
                return [int(t.reshape(-1)[0].item())] * n_systems
            flat = t.reshape(-1)
            if int(flat.numel()) == n_systems:
                return [int(x) for x in flat.tolist()]
            return None
        if isinstance(val, (list, tuple, np.ndarray)):
            seq = [int(x) for x in val]
            if len(seq) == 1:
                return seq * n_systems
            return seq if len(seq) == n_systems else None
        return [int(val)] * n_systems
    except (TypeError, ValueError, RuntimeError):
        return None


def _per_system_steps_from_optimize_state(
    state: Any, n_systems: int
) -> list[int] | None:
    """Extract per-system optimizer step counts from a TorchSim state when available."""
    if n_systems <= 0:
        return []
    extras = getattr(state, "system_extras", None)
    if isinstance(extras, dict):
        steps = _coerce_per_system_steps(extras.get("scgo_relax_steps"), n_systems)
        if steps is not None:
            return steps
    for attr in ("n_iter", "n_steps"):
        steps = _coerce_per_system_steps(getattr(state, attr, None), n_systems)
        if steps is not None:
            return steps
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

    if is_uma_like_calculator(calculator):
        from scgo.calculators.uma_helpers import (
            _uses_single_system_uma_inference_settings,
            infer_uma_model_name_from_calculator,
            try_extract_torchsim_model_from_uma_calculator,
        )

        model_name = infer_uma_model_name_from_calculator(calculator)
        intentional_skip = _uses_single_system_uma_inference_settings(calculator)
        base.update(
            relaxer_fields_from_live_calculator(
                "UMA",
                model_name=model_name,
                calc_kwargs={
                    "model_name": model_name,
                    "task_name": getattr(calculator, "task_name", None),
                },
                shared_model=try_extract_torchsim_model_from_uma_calculator(calculator),
                missing_name_msg=(
                    "Cannot infer UMA model_name from calculator for TorchSim relaxer."
                ),
                warn_reload_msg=(
                    None
                    if intentional_skip
                    else (
                        "Could not extract live FairChem predictor from UMA "
                        "calculator; TorchSim will reload the checkpoint"
                    )
                ),
            )
        )
    elif is_upet_like_calculator(calculator):
        from scgo.calculators.upet_helpers import (
            infer_upet_model_name_from_calculator,
            try_extract_torchsim_model_from_upet_calculator,
        )

        model_name = infer_upet_model_name_from_calculator(calculator)
        allow_missing = bool(getattr(calculator, "checkpoint_path", None))
        base.update(
            relaxer_fields_from_live_calculator(
                "UPET",
                model_name=model_name,
                calc_kwargs={
                    "model_name": model_name,
                    "version": getattr(calculator, "version", None),
                    "checkpoint_path": getattr(calculator, "checkpoint_path", None),
                    "non_conservative": getattr(calculator, "non_conservative", False),
                },
                shared_model=try_extract_torchsim_model_from_upet_calculator(
                    calculator
                ),
                missing_name_msg=(
                    "Cannot infer UPET model_name from calculator for TorchSim relaxer."
                ),
                warn_reload_msg=(
                    "Could not extract live AtomisticModel from UPET "
                    "calculator; TorchSim will reload the checkpoint"
                ),
                allow_missing_name=allow_missing,
            )
        )
    elif is_mace_like_calculator(calculator):
        from scgo.calculators.mace_helpers import (
            infer_mace_model_name_from_calculator,
            try_extract_torchsim_model_from_mace_calculator,
        )

        mace_model_name = infer_mace_model_name_from_calculator(calculator)
        if not mace_model_name:
            raise SCGOValidationError(
                "Cannot infer MACE model_name from calculator for TorchSim relaxer."
            )
        shared_model = try_extract_torchsim_model_from_mace_calculator(calculator)
        fields = build_torchsim_params("MACE", {"model_name": mace_model_name})
        fields["model"] = shared_model
        if hasattr(calculator, "dispersion_xc"):
            fields["dispersion_xc"] = calculator.dispersion_xc
        base.update(fields)
    else:
        raise SCGOValidationError(
            f"Calculator {type(calculator).__name__!r} does not support TorchSim; "
            "expected a MACE, UMA/FAIRChem, or UPET calculator."
        )

    if torchsim_params:
        base.update(_validate_torchsim_params(torchsim_params))
    return TorchSimBatchRelaxer(**base)


def _validate_torchsim_params(
    torchsim_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate ``torchsim_params`` keys against :class:`TorchSimBatchRelaxer` fields."""
    if not torchsim_params:
        return {}
    known_fields = {f.name for f in dataclasses.fields(TorchSimBatchRelaxer) if f.init}
    unknown = set(torchsim_params) - known_fields
    if unknown:
        raise SCGOConfigurationError(
            f"Unknown torchsim_params key(s): {', '.join(sorted(unknown))}"
        )
    return dict(torchsim_params)


class _DefaultMaceModelName(str):
    """String subclass flagging an un-overridden default ``mace_model_name``."""


_DEFAULT_MACE_MODEL_NAME: str = _DefaultMaceModelName(MATPES_R2SCAN_MODEL)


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
    mace_model_name: str = _DEFAULT_MACE_MODEL_NAME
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
    memory_scales_with: str = "n_atoms_x_density"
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

    # Private / post-init runtime state (class-level defaults support bare test stubs).
    _ts: Any = dataclasses.field(init=False, repr=False, default=None)
    _real_ts_optimize: Any = dataclasses.field(init=False, repr=False, default=None)
    _optim_registry: Any = dataclasses.field(init=False, repr=False, default=None)
    _workload_probe_cap: int | None = dataclasses.field(
        init=False, repr=False, default=None
    )
    _explicit_device: bool = dataclasses.field(init=False, repr=False, default=False)
    _explicit_dtype: bool = dataclasses.field(init=False, repr=False, default=False)
    _supplied_model: bool = dataclasses.field(init=False, repr=False, default=False)
    _explicit_mace_model_name: bool = dataclasses.field(
        init=False, repr=False, default=False
    )
    _hessian_calc: Any | None = dataclasses.field(init=False, repr=False, default=None)
    _d3_hessian_model: Any | None = dataclasses.field(
        init=False, repr=False, default=None
    )
    _optimize_batcher: Any = dataclasses.field(init=False, repr=False, default=None)
    _static_batcher: Any = dataclasses.field(init=False, repr=False, default=None)
    _neb_vram_state: VramBatcherState | None = dataclasses.field(
        init=False, repr=False, default=None
    )
    _custom_convergence_fn: bool = dataclasses.field(
        init=False, repr=False, default=False
    )
    _cached_force_tol: float | None = dataclasses.field(
        init=False, repr=False, default=None
    )
    _runner_kwargs: dict[str, Any] = dataclasses.field(
        init=False, repr=False, default_factory=dict
    )
    _announced_autobatcher_kinds: set[str] = dataclasses.field(
        init=False, repr=False, default_factory=set
    )
    last_batch_relax_steps: list[int] = dataclasses.field(
        init=False, repr=False, default_factory=list
    )
    last_batch_converged: list[bool] = dataclasses.field(
        init=False, repr=False, default_factory=list
    )

    def _get_neb_vram_state(self) -> VramBatcherState:
        state = self._neb_vram_state
        if state is None:
            state = VramBatcherState()
            self._neb_vram_state = state
        return state

    def __post_init__(self) -> None:
        import torch_sim as ts  # type: ignore
        from torch_sim.optimizers import OPTIM_REGISTRY  # type: ignore

        self._ts = ts
        self._real_ts_optimize = ts.optimize
        self._optim_registry = OPTIM_REGISTRY
        self._neb_vram_state = VramBatcherState()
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
        self.device = as_torch_device(
            resolve_torch_device(self.device, allow_mps=True, backend_name="TorchSim")
        )
        if self.dtype is None:
            self.dtype = torch.float64 if self._uses_fairchem_model() else torch.float32
        else:
            self.dtype = resolve_torch_dtype(self.dtype, label="TorchSim")

        if self.seed is not None:
            torch.manual_seed(self.seed)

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
        self._explicit_mace_model_name = not isinstance(
            self.mace_model_name, _DefaultMaceModelName
        )
        self.mace_model_name = str(self.mace_model_name)
        effective_model_kind = self.model_kind
        if supplied_model:
            detected_kind = classify_torchsim_model(self.model)
            if detected_kind is not None:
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
            mace_model_name=self.mace_model_name,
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
                    mace_model_name=self.mace_model_name,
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
                self._optimize_batcher = self._ts.InFlightAutoBatcher(**kw)  # type: ignore[call-arg]
                self._static_batcher = self._ts.BinningAutoBatcher(**kw)  # type: ignore[call-arg]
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
        if self.device is not None and str(self.device).startswith("cuda"):
            return release_gpu_memory(logger=logger, device=self.device)
        return release_gpu_memory(logger=logger)

    def _evict_hessian_caches(self) -> None:
        if self._hessian_calc is not None:
            if hasattr(self._hessian_calc, "reset"):
                with contextlib.suppress(AttributeError, RuntimeError):
                    self._hessian_calc.reset()
            self._hessian_calc = None
        if self._d3_hessian_model is not None:
            self._d3_hessian_model = None

    def _evict_and_release_vram(self) -> str:
        self._evict_batcher_cached_states()
        self._evict_hessian_caches()
        return self._release_device_vram()

    def _run_items_recovering_oom(
        self,
        items: list[_ItemT],
        *,
        run_once_fn: Callable[[list[_ItemT]], list[_ResultT]],
        item_noun: str,
        same_batch_retry: bool = True,
        scaler_backoff_steps: int = 0,
        scaler_kind: str | None = None,
        on_single_item_oom: Callable[[_ItemT, str, str], list[_ResultT]],
        snapshot_split_meta: Callable[[], _SplitMetaT] | None = None,
        on_split_merge: Callable[[_SplitMetaT, _SplitMetaT], None] | None = None,
    ) -> list[_ResultT]:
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

        def _snapshot_meta() -> tuple[list[int], list[bool]]:
            return (list(self.last_batch_relax_steps), list(self.last_batch_converged))

        def _merge_meta(
            left_meta: tuple[list[int], list[bool]],
            right_meta: tuple[list[int], list[bool]],
        ) -> None:
            self.last_batch_relax_steps = left_meta[0] + right_meta[0]
            self.last_batch_converged = left_meta[1] + right_meta[1]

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

        if include_constraints and not use_pg:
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
        ts_fix = (
            build_torchsim_fixatoms_from_ase_batch(atoms_seq, dev)
            if include_constraints
            else None
        )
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
        fixed_indices_per_sys: Sequence[Sequence[int]] | None = None,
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
                if len(forces) > 0:
                    fixed_idx = (
                        fixed_indices_per_sys[idx]
                        if fixed_indices_per_sys is not None
                        else collect_ase_fixatoms_indices(atoms_seq[idx])
                    )
                    if fixed_idx:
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
                else:
                    final_fmax = 0.0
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
        fixed_indices_per_sys = [collect_ase_fixatoms_indices(a) for a in atoms_seq]
        logger.debug("Running TorchSim single-point evaluation via static()")

        def _static_once(state_arg: Any = system_in):
            self._maybe_calibrate_batcher_vram(
                static_arg,
                state_arg,
                self.model,
                probe_cap=self._autobatcher_probe_cap(),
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
            self._evict_batcher_cached_states(static_arg)

    def _run_with_max_metric_retry(
        self,
        kind: str,
        fn: Any,
        *,
        max_metric_warning: str,
        batcher_override: Any = None,
        probe_cap_override: int | None = None,
    ) -> Any:
        try:
            return self._call_torchsim_quiet(
                kind,
                fn,
                batcher_override=batcher_override,
                probe_cap_override=probe_cap_override,
            )
        except ValueError as exc:
            if not self._is_max_metric_value_error(exc):
                raise
            logger.warning(max_metric_warning, exc)
            self._reset_and_reprobe(extra_batcher=batcher_override)
            return self._call_torchsim_quiet(
                kind,
                fn,
                batcher_override=batcher_override,
                probe_cap_override=probe_cap_override,
            )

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
                    and getattr(batcher, "max_memory_scaler", None) is not None
                ):
                    batcher.max_memory_scaler = None
                    self._announced_autobatcher_kinds.clear()

    def _evict_batcher_cached_states(self, *extra_batchers: Any) -> None:
        evict_batcher_cached_states(
            self._optimize_batcher, self._static_batcher, *extra_batchers
        )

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
        if kind in (None, "neb") and self._get_neb_vram_state().step_down(f_val):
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

    def _max_incoming_group_scaler(
        self,
        system_in: Any,
        *,
        memory_scales_with: str,
        cutoff: float,
    ) -> float | None:
        return max_incoming_group_scaler(
            self._ts,
            self.dtype,
            system_in,
            memory_scales_with=memory_scales_with,
            cutoff=cutoff,
        )

    def _calibrate_vram_with_meta(
        self,
        system_in: Any,
        model: Any,
        *,
        probe_cap: int,
        memory_scales_with: str,
        cutoff: float,
    ) -> tuple[float | None, int | None, float | None]:
        return calibrate_vram_with_meta(
            self._ts,
            self.device,
            self.dtype,
            system_in,
            model,
            probe_cap=probe_cap,
            memory_scales_with=memory_scales_with,
            cutoff=cutoff,
            max_memory_padding=self.max_memory_padding,
            target_vram_fraction=self.target_vram_fraction,
        )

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
        if as_torch_device(self.device).type != "cuda" or not torch.cuda.is_available():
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
        cal_target = prebuilt_state if prebuilt_state is not None else system_in
        existing_scaler = getattr(batcher, "max_memory_scaler", None)
        if existing_scaler is not None:
            clamped_groups = getattr(batcher, "_scgo_vram_clamped_groups", None)
            needs_reprobe = clamped_groups is not None and count_incoming_groups(
                cal_target
            ) > int(clamped_groups)
            if not needs_reprobe:
                incoming_max = self._max_incoming_group_scaler(
                    cal_target, memory_scales_with=mem_scales, cutoff=eff_cutoff
                )
                if incoming_max is not None and incoming_max > float(existing_scaler):
                    needs_reprobe = True
            if not needs_reprobe:
                return
            cast(Any, batcher).max_memory_scaler = None
        calibrated, clamped_at, min_group_scaler = self._calibrate_vram_with_meta(
            cal_target,
            model,
            probe_cap=probe_cap,
            memory_scales_with=mem_scales,
            cutoff=eff_cutoff,
        )
        if calibrated is not None and calibrated > 0:
            cast(Any, batcher).max_memory_scaler = float(calibrated)
            cast(Any, batcher)._scgo_vram_clamped_groups = clamped_at
            cast(Any, batcher)._scgo_min_group_scaler = min_group_scaler

    def _call_torchsim_quiet(
        self,
        kind: str,
        fn: Any,
        *,
        batcher_override: Any = None,
        probe_cap_override: int | None = None,
    ) -> Any:
        return call_torchsim_quiet(
            fn,
            on_complete=lambda captured: self._maybe_announce_autobatcher(
                kind,
                captured,
                batcher_override=batcher_override,
                probe_cap_override=probe_cap_override,
            ),
        )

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
        self._get_neb_vram_state().reset()
        runner_b = self._runner_kwargs.get("autobatcher")
        batchers_to_reset = (
            self._optimize_batcher,
            self._static_batcher,
            runner_b,
            extra_batcher,
        )
        self._evict_batcher_cached_states(runner_b, extra_batcher)
        for batcher in batchers_to_reset:
            if batcher is not None and not isinstance(batcher, bool):
                batcher.max_memory_scaler = None
                cast(Any, batcher)._scgo_vram_clamped_groups = None
                cast(Any, batcher)._scgo_min_group_scaler = None
        self._announced_autobatcher_kinds.clear()
        self._release_device_vram()

    def _relax_batch_once(
        self,
        atoms_list: Sequence[Atoms],
        *,
        steps: int | None,
    ) -> list[tuple[float, Atoms]]:
        runner_kwargs = self._runner_kwargs.copy()
        custom_conv = bool(self._custom_convergence_fn)
        force_tol_now = self.force_tol
        if not custom_conv:
            if force_tol_now is not None:
                if (
                    force_tol_now != self._cached_force_tol
                    or "convergence_fn" not in self._runner_kwargs
                ):
                    self._runner_kwargs["convergence_fn"] = (
                        self._ts.generate_force_convergence_fn(
                            force_tol=force_tol_now,
                            include_cell_forces=False,
                        )
                    )
                    self._cached_force_tol = force_tol_now
                runner_kwargs["convergence_fn"] = self._runner_kwargs["convergence_fn"]
            else:
                runner_kwargs.pop("convergence_fn", None)
        max_steps_now = resolve_relax_max_steps(steps, self.max_steps)
        runner_kwargs["max_steps"] = max_steps_now
        if max_steps_now == 0:
            return self._single_point_batch(atoms_list)

        atoms_seq, system_in = self._prepare_batch_atoms(atoms_list)
        optimizer_arg: Any = self.optimizer
        prebuilt_state: Any | None = (
            system_in if hasattr(system_in, "n_groups") else None
        )
        can_count_steps = (
            self._real_ts_optimize is not None
            and self._optim_registry is not None
            and getattr(self._ts, "optimize", None) is self._real_ts_optimize
            and callable(getattr(self._ts, "initialize_state", None))
            and self.optimizer in self._optim_registry
        )

        if can_count_steps:
            if not hasattr(system_in, "system_extras"):
                system_in = self._ts.initialize_state(
                    atoms_seq, cast(Any, self.device), cast(Any, self.dtype)
                )
            system_in.system_extras["scgo_relax_steps"] = torch.zeros(
                len(atoms_seq), dtype=torch.long, device=self.device
            )
            prebuilt_state = system_in
            init_fn, step_fn = self._optim_registry[self.optimizer]

            def _counted_step(state: Any, model: Any, **kw: Any) -> Any:
                out = step_fn(state=state, model=model, **kw)
                counts = out.system_extras.get("scgo_relax_steps")
                if counts is not None:
                    out.system_extras["scgo_relax_steps"] = counts + 1
                return out

            optimizer_arg = (init_fn, _counted_step)

        def _optimize_once(state_arg: Any = system_in):
            if can_count_steps and hasattr(state_arg, "system_extras"):
                state_arg.system_extras["scgo_relax_steps"] = torch.zeros(
                    len(atoms_seq), dtype=torch.long, device=self.device
                )
            self._maybe_calibrate_batcher_vram(
                runner_kwargs.get("autobatcher"),
                state_arg,
                self.model,
                probe_cap=self._autobatcher_probe_cap(),
                prebuilt_state=prebuilt_state,
            )
            return self._ts.optimize(  # type: ignore[call-arg]
                system=state_arg,
                model=self.model,
                optimizer=optimizer_arg,
                **runner_kwargs,
            )

        try:
            custom_batcher = runner_kwargs.get("autobatcher")
            state = self._run_with_max_metric_retry(
                "relax",
                _optimize_once,
                max_metric_warning=(
                    "Cached/sticky max_memory_scaler too tight for this batch (%s); "
                    "resetting batchers and re-probing GPU memory"
                ),
                batcher_override=(
                    custom_batcher
                    if custom_batcher is not None
                    and not isinstance(custom_batcher, bool)
                    else None
                ),
            )
        finally:
            self._evict_batcher_cached_states(runner_kwargs.get("autobatcher"))

        steps_per_sys = _per_system_steps_from_optimize_state(state, len(atoms_list))
        self.last_batch_relax_steps = (
            list(steps_per_sys) if steps_per_sys is not None else []
        )

        energies_tensor = getattr(state, "energy", None)
        if energies_tensor is None:
            raise SCGORuntimeError(
                "TorchSim optimize did not return energy information"
            )
        energies = [
            float(val) for val in energies_tensor.detach().cpu().reshape(-1).tolist()
        ]
        forces_tensor = getattr(state, "forces", None)
        forces_list = None
        relaxed_atoms = state.to_atoms()
        if len(relaxed_atoms) != len(energies):
            raise SCGORuntimeError(
                "TorchSim returned mismatched counts for atoms and energies"
            )

        if forces_tensor is not None:
            forces_np = forces_tensor.detach().cpu().numpy()
            forces_list = []
            offset = 0
            for atoms in relaxed_atoms:
                n_atoms = len(atoms)
                forces_list.append(forces_np[offset : offset + n_atoms])
                offset += n_atoms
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
        converged_list: list[bool | None] = [None] * len(relaxed_atoms)
        if not custom_conv and force_tol_now is not None:
            tol_f = float(force_tol_now)
            converged_list = [
                (math.isfinite(fmax_i) and fmax_i < tol_f)
                if fmax_i is not None
                else None
                for fmax_i in fmax_list
            ]
        elif custom_conv:
            conv_fn = runner_kwargs.get("convergence_fn")
            if callable(conv_fn):
                try:
                    raw_conv = conv_fn(state, None)
                    vals = (
                        raw_conv.detach().cpu().reshape(-1).tolist()
                        if hasattr(raw_conv, "detach")
                        else list(raw_conv)
                    )
                    if len(vals) == len(relaxed_atoms):
                        converged_list = [bool(v) for v in vals]
                except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
                    logger.warning("Custom convergence_fn evaluation failed: %s", exc)

        for idx, (energy_i, relaxed_i) in enumerate(
            zip(energies, relaxed_atoms, strict=True)
        ):
            if converged_list[idx] is True and not (
                math.isfinite(energy_i)
                and bool(np.all(np.isfinite(relaxed_i.get_positions())))
            ):
                converged_list[idx] = False

        self.last_batch_converged = (
            [bool(c) for c in converged_list]
            if converged_list and all(c is not None for c in converged_list)
            else []
        )

        n_unconverged = sum(1 for c in converged_list if c is False)
        if n_unconverged > 0 and logger.isEnabledFor(logging.DEBUG):
            unconv_fmax = [
                f
                for f, c in zip(fmax_list, converged_list, strict=True)
                if c is False and f is not None
            ]
            worst_fmax = (
                float("nan")
                if not unconv_fmax or any(not math.isfinite(f) for f in unconv_fmax)
                else max(unconv_fmax)
            )
            tol_desc = (
                f"reach force_tol={float(force_tol_now):g}"
                if force_tol_now is not None
                else "converge"
            )
            logger.debug(
                "TorchSim relax_batch: %d/%d structures did not %s "
                "within max_steps=%d (worst fmax=%.4g)",
                n_unconverged,
                len(relaxed_atoms),
                tol_desc,
                max_steps_now,
                worst_fmax,
            )
        elif steps_per_sys is not None and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "TorchSim relax_batch: %d structures, steps_taken=%s (max_steps=%d)",
                len(atoms_list),
                steps_per_sys,
                max_steps_now,
            )

        results: list[tuple[float, Atoms]] = []
        for idx, (energy, relaxed) in enumerate(
            zip(energies, relaxed_atoms, strict=True)
        ):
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
            )
            results.append((energy, relaxed))
        return results

    def relax_neb_bands(
        self,
        bands: Sequence[Sequence[Atoms]],
        *,
        fmax: float,
        max_steps: int,
        spring_constant: float = 0.1,
        climb: bool = False,
        two_stage: Sequence[bool] | bool = False,
        max_concurrent_bands: int | None = None,
        max_batch_atoms: int | None = None,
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
        )

    def _relax_neb_subset_recovering(
        self,
        bands: list[list[Atoms]],
        **subset_kwargs: Any,
    ) -> list[NebBandRelaxOutput]:
        same_batch_retry = bool(subset_kwargs.pop("same_batch_retry", True))
        scaler_backoff_steps = int(
            subset_kwargs.pop("scaler_backoff_steps", OOM_SCALER_BACKOFF_STEPS)
        )

        def _failed_single_band(
            band: list[Atoms], oom_msg: str, report: str
        ) -> list[NebBandRelaxOutput]:
            logger.warning(
                "TorchSim NEB single band still ran out of GPU memory (%s). %s.",
                oom_msg,
                report,
            )
            return [
                NebBandRelaxOutput(
                    images=[copy_atoms(img) for img in band],
                    energies=[],
                    converged=False,
                    final_fmax=None,
                    steps_taken=0,
                    force_calls=0,
                    failed=True,
                    error=str(oom_msg),
                )
            ]

        return self._run_items_recovering_oom(
            bands,
            run_once_fn=lambda sub_bands: self._relax_neb_subset_once(
                sub_bands, **subset_kwargs
            ),
            item_noun="NEB bands",
            same_batch_retry=same_batch_retry,
            scaler_backoff_steps=scaler_backoff_steps,
            scaler_kind="neb",
            on_single_item_oom=_failed_single_band,
        )

    @staticmethod
    def _unwrap_periodic_neb_band(band: Sequence[Atoms]) -> list[Atoms]:
        return unwrap_periodic_neb_band(
            band, collect_fixatoms_fn=collect_ase_fixatoms_indices
        )

    def _run_neb_stage(
        self,
        state_in: Any,
        *,
        n_bands: int,
        band_atoms: Sequence[int],
        fmax: float,
        stage_max_steps: int,
        spring_constant: float,
        climb: bool,
        band_caps: Sequence[int] | None,
        max_concurrent_bands: int | None,
        max_batch_atoms: int | None,
    ) -> tuple[Any, list[int]]:
        return run_neb_stage(
            self,
            state_in,
            n_bands=n_bands,
            band_atoms=band_atoms,
            fmax=fmax,
            stage_max_steps=stage_max_steps,
            spring_constant=spring_constant,
            climb=climb,
            band_caps=band_caps,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
        )

    def _relax_neb_subset_once(
        self,
        bands: list[list[Atoms]],
        *,
        fmax: float,
        max_steps: int,
        spring_constant: float,
        climb: bool,
        two_stage: bool,
        max_concurrent_bands: int | None,
        max_batch_atoms: int | None,
    ) -> list[NebBandRelaxOutput]:
        return relax_neb_subset_once(
            self,
            bands,
            fmax=fmax,
            max_steps=max_steps,
            spring_constant=spring_constant,
            climb=climb,
            two_stage=two_stage,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
            finalize_atoms_fn=_finalize_torchsim_atoms,
        )

    def _uses_metatomic_model(self) -> bool:
        return (
            canonical_model_kind(self.model_kind or "mace") == "upet"
            or classify_torchsim_model(self.model) == "upet"
        )

    def _uses_fairchem_model(self) -> bool:
        return (
            canonical_model_kind(self.model_kind or "mace") == "fairchem"
            or classify_torchsim_model(self.model) == "fairchem"
        )

    def _build_fairchem_charge_spin_extras(
        self, atoms_seq: Sequence[Atoms]
    ) -> tuple[Any, Any] | None:
        if not atoms_seq or not self._uses_fairchem_model():
            return None
        task_raw = getattr(self.model, "task_name", None) or self.fairchem_task_name
        task_str = str(getattr(task_raw, "value", task_raw) or "").strip().lower()
        has_explicit = any(
            at.info.get("charge") is not None or at.info.get("spin") is not None
            for at in atoms_seq
        )
        if task_str != "omol" and not has_explicit:
            return None
        default_spin = 1 if task_str == "omol" else 0
        charges = torch.tensor(
            [
                0 if at.info.get("charge") is None else int(at.info["charge"])
                for at in atoms_seq
            ],
            dtype=torch.long,
            device=self.device,
        )
        spins = torch.tensor(
            [
                default_spin if at.info.get("spin") is None else int(at.info["spin"])
                for at in atoms_seq
            ],
            dtype=torch.long,
            device=self.device,
        )
        return charges, spins

    def _sync_device_dtype_from_model(self) -> None:
        model_device = getattr(self.model, "device", None)
        if model_device is not None:
            if self._explicit_device and not devices_equivalent(
                self.device, model_device
            ):
                logger.warning(
                    "TorchSimBatchRelaxer device=%s differs from model.device=%s; "
                    "using model device %s",
                    self.device,
                    model_device,
                    model_device,
                )
            self.device = model_device
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            if self._explicit_dtype and self.dtype != model_dtype:
                logger.warning(
                    "TorchSimBatchRelaxer dtype=%s differs from model.dtype=%s; "
                    "using model dtype %s",
                    self.dtype,
                    model_dtype,
                    model_dtype,
                )
            self.dtype = model_dtype
        if self._uses_metatomic_model():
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
