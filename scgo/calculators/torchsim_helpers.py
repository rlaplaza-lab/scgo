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

import copy
import dataclasses
import functools
import logging
import math
import traceback
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths
from ase.geometry import find_mic

from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    DispersionXC,
    _torch_dtype,
    make_r2scan_d3_model,
    r2scan_d3_hessian,
    resolve_relaxer_dispersion_xc,
    wrap_model_with_r2scan_d3,
)
from scgo.calculators.torch_device import resolve_torch_device
from scgo.calculators.torchsim_params import (
    build_torchsim_params,
    canonical_model_kind,
)
from scgo.constants import (
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_SYMMETRY_TOL,
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    DEFAULT_UPET_VERSION,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import set_tags
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.helpers import copy_atoms, ensure_float64_forces
from scgo.utils.logging import (
    drain_inductor_filelock_summary,
    get_logger,
    suppress_matching_stdout,
)

torch: Any
try:
    import torch as _torch

    torch = _torch
except ImportError:
    torch = None  # TorchSim stack unavailable; module still importable.

logger = get_logger(__name__)

_MODEL_MEMORY_ESTIMATION = "Model Memory Estimation:"
_OOM_SCALER_BACKOFF_FACTOR: float = 0.78

_ItemT = TypeVar("_ItemT")
_ResultT = TypeVar("_ResultT")
_SplitMetaT = TypeVar("_SplitMetaT")

__all__ = [
    "NebBandRelaxOutput",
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

    out: list[int] = []
    for c in atoms.constraints:
        if isinstance(c, ASEFixAtoms):
            out.extend(int(i) % n_atoms for i in c.index)
    return sorted(set(out))


_TORCHSIM_WARNINGS_REGISTERED = False


class _UnconvergedRunnersLogFilter(logging.Filter):
    """Silence TorchSim 0.7.0 max-steps warning logs during bounded relax/NEB passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not (
            "reached the maximum number of steps (" in msg
            and "without converging." in msg
        )


_UNCONVERGED_RUNNERS_LOG_FILTER = _UnconvergedRunnersLogFilter()


_UNCONVERGED_MAX_STEPS_RE = (
    r"\d+ of \d+ (?:systems|optimizer groups) reached the maximum "
    r"number of steps \(\d+\) without converging\."
)


def _register_torchsim_warning_filters() -> None:
    """Suppress known upstream TorchSim/warp warnings (not actionable in SCGO)."""
    global _TORCHSIM_WARNINGS_REGISTERED
    if _TORCHSIM_WARNINGS_REGISTERED:
        return
    warnings.filterwarnings(
        "ignore",
        message=r"The \.grad attribute of a Tensor that is not a leaf Tensor",
        category=UserWarning,
        module=r"warp\._src\.torch",
    )
    warnings.filterwarnings(
        "ignore",
        message=_UNCONVERGED_MAX_STEPS_RE,
        category=UserWarning,
    )
    _TORCHSIM_WARNINGS_REGISTERED = True


@dataclass
class NebBandRelaxOutput:
    """Per-band output from :meth:`TorchSimBatchRelaxer.relax_neb_bands`."""

    images: list[Atoms]
    energies: list[float]
    converged: bool
    final_fmax: float | None
    steps_taken: int
    force_calls: int
    failed: bool = False
    error: str | None = None


@functools.lru_cache(maxsize=1)
def _tracked_neb_model_cls() -> type[Any]:
    """Lazily construct the ``ModelInterface`` subclass wrapping ``neb_forces``."""
    from torch_sim.models.interface import ModelInterface  # type: ignore
    from torch_sim.optimizers import OptimState  # type: ignore
    from torch_sim.state import SimState  # type: ignore
    from torch_sim.workflows.neb import neb_forces  # type: ignore

    class _TrackedNEBModel(ModelInterface):  # type: ignore[misc]
        """Wrap a TorchSim model with ``neb_forces`` and per-band step counting."""

        def __init__(
            self,
            model: Any,
            *,
            n_bands: int,
            spring_constant: float,
            climb: bool,
        ) -> None:
            super().__init__()
            if not getattr(model, "compute_forces", True):
                raise SCGOValidationError(
                    "TorchSim NEB requires a model with compute_forces=True."
                )
            self.model = model
            self._device = model.device
            self._dtype = model.dtype
            self._compute_forces = True
            self._compute_stress = False
            self._memory_scales_with = getattr(
                model, "memory_scales_with", "n_atoms_x_density"
            )
            self.spring_constant = float(spring_constant)
            self.climb = bool(climb)
            self.band_steps = torch.zeros(
                int(n_bands), dtype=torch.long, device=self._device
            )
            self._reactant_energy = torch.zeros(
                int(n_bands), dtype=self._dtype, device=self._device
            )
            self._product_energy = torch.zeros(
                int(n_bands), dtype=self._dtype, device=self._device
            )
            self._has_reactant = torch.zeros(
                int(n_bands), dtype=torch.bool, device=self._device
            )
            self._has_product = torch.zeros(
                int(n_bands), dtype=torch.bool, device=self._device
            )

        def reset_step_tracking(self) -> None:
            self.band_steps.zero_()
            self._has_reactant.zero_()
            self._has_product.zero_()

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            band_ids = state.system_extras.get("scgo_band_id")
            band_roles = state.system_extras.get("scgo_band_role")
            used_cached_endpoints = False
            if (
                isinstance(state, OptimState)
                and band_ids is not None
                and band_roles is not None
            ):
                interior_mask = band_roles == 0
                if (
                    bool(interior_mask.any())
                    and bool(self._has_reactant[band_ids].all())
                    and bool(self._has_product[band_ids].all())
                ):
                    interior_sys_idx = torch.nonzero(
                        interior_mask, as_tuple=False
                    ).reshape(-1)
                    bare_state = SimState.from_state(state)
                    if bare_state.constraints:
                        bare_state.constraints = []
                    int_out = self.model(bare_state[interior_sys_idx], **kwargs)
                    int_energy = int_out["energy"].reshape(-1)
                    int_forces = int_out["forces"]
                    energy = torch.empty(
                        state.n_systems,
                        dtype=int_energy.dtype,
                        device=self._device,
                    )
                    r_mask = band_roles == -1
                    p_mask = band_roles == 1
                    if bool(r_mask.any()):
                        energy[r_mask] = self._reactant_energy[band_ids[r_mask]].to(
                            energy.dtype
                        )
                    if bool(p_mask.any()):
                        energy[p_mask] = self._product_energy[band_ids[p_mask]].to(
                            energy.dtype
                        )
                    energy[interior_sys_idx] = int_energy
                    raw_forces = torch.zeros(
                        (state.n_atoms, 3),
                        dtype=int_forces.dtype,
                        device=self._device,
                    )
                    raw_forces[interior_mask[state.system_idx]] = int_forces
                    output: dict[str, Any] = {
                        "energy": energy,
                        "forces": raw_forces,
                    }
                    used_cached_endpoints = True

            if not used_cached_endpoints:
                output = self.model(state, **kwargs)
                raw_forces = output["forces"]
                if band_ids is not None and band_roles is not None:
                    e_flat = output["energy"].reshape(-1)
                    r_mask = band_roles == -1
                    p_mask = band_roles == 1
                    if bool(r_mask.any()):
                        self._reactant_energy[band_ids[r_mask]] = (
                            e_flat[r_mask].detach().to(self._dtype)
                        )
                        self._has_reactant[band_ids[r_mask]] = True
                    if bool(p_mask.any()):
                        self._product_energy[band_ids[p_mask]] = (
                            e_flat[p_mask].detach().to(self._dtype)
                        )
                        self._has_product[band_ids[p_mask]] = True

            if state.constraints:
                raw_forces = raw_forces.clone()
                for con in state.constraints:
                    con.adjust_forces(state, raw_forces)
            forces = neb_forces(
                state,
                output["energy"],
                raw_forces,
                spring_constant=self.spring_constant,
                climb=self.climb,
            )
            if state.constraints:
                forces = forces.clone()
                for con in state.constraints:
                    con.adjust_forces(state, forces)
            if isinstance(state, OptimState):
                band_ids = state.system_extras.get("scgo_band_id")
                if band_ids is not None:
                    uniq = torch.unique(band_ids)
                    self.band_steps.index_add_(0, uniq, torch.ones_like(uniq))
            return {**output, "forces": forces}

    return _TrackedNEBModel


def build_torchsim_fixatoms_from_ase_batch(
    atoms_list: Sequence[Atoms],
    device: object,
) -> Any:
    """Map per-structure ASE ``FixAtoms`` to one TorchSim ``FixAtoms`` (global indices).

    :func:`torch_sim.initialize_state` (and the lower-level
    :func:`torch_sim.io.atoms_to_state`) do not read ``atoms.constraints``, so
    SCGO builds the TorchSim constraint explicitly here and attaches it to the
    resulting ``SimState`` before calling ``ts.optimize``.

    Args:
        atoms_list: One or more ASE systems in batch order (same order as
            :func:`torch_sim.initialize_state`).
        device: ``torch.device`` for the index tensor (match compute device).

    Returns:
        A ``torch_sim.constraints.FixAtoms`` instance, or ``None`` if nothing to fix.
    """
    # Lazy import: do not require TorchSim until needed.
    from torch_sim.constraints import FixAtoms as TSFixAtoms  # type: ignore

    _register_torchsim_warning_filters()

    merged: list[int] = []
    offset = 0
    for atoms in atoms_list:
        merged.extend(offset + idx for idx in collect_ase_fixatoms_indices(atoms))
        offset += len(atoms)
    if not merged:
        return None
    idx_t = torch.tensor(merged, device=device, dtype=torch.long)
    return TSFixAtoms(atom_idx=idx_t)


def _load_default_mace_model(
    *,
    device,
    dtype,
    mace_model_name: str = MATPES_R2SCAN_MODEL,
    compute_forces: bool = True,
    compute_stress: bool = False,
):
    """Create a TorchSim MACE model given a canonical model identifier."""
    from scgo.calculators.mace_helpers import (
        MaceUrls,
        torch_load_weights_only_false,
    )
    from scgo.utils.mlip_extras import suppress_torch_force_no_weights_only_load_env

    model_selector = (
        MaceUrls[mace_model_name]
        if mace_model_name in MaceUrls.__members__
        else mace_model_name
    )
    with (
        suppress_torch_force_no_weights_only_load_env(),
        torch_load_weights_only_false(),
    ):
        # Lazy imports: only required for the MACE TorchSim path.
        from mace.calculators.foundations_models import mace_mp  # type: ignore
        from torch_sim.models.mace import MaceModel  # type: ignore

        raw_model = mace_mp(
            model=model_selector,
            return_raw_model=True,
            default_dtype=str(dtype).removeprefix("torch."),
            device=device,
        )
    return MaceModel(  # type: ignore[abstract]
        model=raw_model,
        device=device,
        dtype=dtype,
        compute_forces=compute_forces,
        compute_stress=compute_stress,
    )


def _ensure_torchsim_mace_wrapper(
    model: object, device: object, dtype: object
) -> object:
    """Wrap a raw ASE/MACE ``ScaleShiftMACE`` for :func:`torch_sim.optimize`.

    ``ga_go`` reuses the calculator's loaded weights via
    :func:`try_extract_torchsim_model_from_mace_calculator`, which returns the
    inner torch module. TorchSim expects a model exposing ``.device`` and
    ``.dtype`` (e.g. :class:`torch_sim.models.mace.MaceModel`).

    The module handed in is the **live** ASE calculator's module and
    ``MaceModel`` casts it to ``dtype`` in place, which would silently change
    the user's ASE calculator precision. Wrap a deep copy instead; if copying
    fails, fall back to the shared module with a warning.
    """
    if hasattr(model, "device") and hasattr(model, "dtype"):
        return model
    mod = getattr(type(model), "__module__", "") or ""
    name = type(model).__name__
    if "mace" not in mod.lower() and "MACE" not in name:
        return model
    from torch_sim.models.mace import MaceModel  # type: ignore

    try:
        model_for_wrapper = copy.deepcopy(model)
    except (TypeError, RuntimeError) as exc:
        logger.warning(
            "Could not deep-copy the live MACE module before wrapping it for "
            "TorchSim (%s); the ASE calculator shares this module and its "
            "weights may be cast to %s",
            exc,
            dtype,
        )
        model_for_wrapper = model

    return MaceModel(  # type: ignore[abstract]
        model=model_for_wrapper,
        device=device,
        dtype=dtype,
        compute_forces=True,
        compute_stress=False,
    )


def _load_default_fairchem_model(
    *,
    device,
    dtype,
    fairchem_model_name: str,
    fairchem_task_name: str | None,
    compute_stress: bool = False,
):
    """Create a TorchSim FairChem model for UMA checkpoints."""
    from torch_sim.models.fairchem import FairChemModel  # type: ignore

    from scgo.calculators.uma_helpers import ensure_fairchem_torchsim_pbc_compat

    ensure_fairchem_torchsim_pbc_compat()

    return FairChemModel(
        model=fairchem_model_name,
        task_name=fairchem_task_name,
        device=device,
        dtype=dtype,
        compute_stress=compute_stress,
    )


def _parse_upet_model_and_size(model_name: str) -> tuple[str, str]:
    """Split a UPET model id (e.g. ``pet-mad-s``) into base model and size."""
    if "-" not in model_name:
        raise SCGOValidationError(
            f"Invalid UPET model_name {model_name!r}; expected form 'pet-mad-s'."
        )
    model, size = model_name.rsplit("-", 1)
    return model, size


def _finalize_torchsim_atoms(
    out: Atoms,
    reference: Atoms,
    energy: float,
    *,
    forces: np.ndarray | None = None,
    relaxation_steps: int | None = None,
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
    tag_kwargs: dict[str, Any] = {
        "potential_energy": energy,
        "raw_score": -energy,
    }
    if relaxation_steps is not None:
        tag_kwargs["relaxation_steps"] = relaxation_steps
    set_tags(out, **tag_kwargs)
    return out


def _reattach_input_metadata(relaxed: Atoms, source: Atoms) -> None:
    """Copy ``tags`` / ``constraints`` / ``info`` from the input onto an output.

    ``SimState.to_atoms()`` builds fresh :class:`ase.Atoms` from positions,
    numbers and cell only, so the optimize path would otherwise return
    structures without the integer ``tags`` array, without ASE constraints and
    without ``atoms.info`` — unlike the ``ts.static`` path, which copies the
    input. This aligns both output contracts.

    Nested ``info`` dicts are de-aliased (``copy_atoms``-style) so later
    ``set_tags`` writes cannot corrupt the caller's ``key_value_pairs``.
    """
    if len(relaxed) == len(source):
        relaxed.set_tags(source.get_tags())
        if source.constraints:
            relaxed.set_constraint(copy.deepcopy(source.constraints))
    for key, value in source.info.items():
        if key in relaxed.info:
            continue
        relaxed.info[key] = dict(value) if isinstance(value, dict) else value


def _load_default_upet_model(
    *,
    device,
    upet_model_name: str,
    upet_version: str | None,
    upet_checkpoint_path: str | None = None,
    upet_non_conservative: bool = False,
    compute_stress: bool = False,
):
    """Create a TorchSim MetatomicModel for UPET checkpoints."""
    from metatomic_torchsim import MetatomicModel  # type: ignore
    from upet import get_upet

    from scgo.calculators.upet_helpers import ensure_metatomic_torchsim_compat

    ensure_metatomic_torchsim_compat()

    if upet_checkpoint_path:
        atomistic = get_upet(checkpoint_path=upet_checkpoint_path)
    else:
        model, size = _parse_upet_model_and_size(upet_model_name)
        atomistic = get_upet(
            model=model,
            size=size,
            version=upet_version or DEFAULT_UPET_VERSION,
        )

    return MetatomicModel(
        atomistic,
        device=device,
        non_conservative=upet_non_conservative,
        compute_stress=compute_stress,
    )


def _load_mace_for_relaxer(relaxer: TorchSimBatchRelaxer) -> object:
    return _load_default_mace_model(
        device=relaxer.device,
        dtype=relaxer.dtype,
        mace_model_name=relaxer.mace_model_name,
    )


def _load_fairchem_for_relaxer(relaxer: TorchSimBatchRelaxer) -> object:
    if not relaxer.fairchem_model_name:
        raise SCGOValidationError(
            "TorchSimBatchRelaxer(model_kind='fairchem') requires fairchem_model_name"
        )
    from scgo.calculators.uma_helpers import validate_uma_task

    validate_uma_task(str(relaxer.fairchem_model_name), relaxer.fairchem_task_name)
    return _load_default_fairchem_model(
        device=relaxer.device,
        dtype=relaxer.dtype,
        fairchem_model_name=str(relaxer.fairchem_model_name),
        fairchem_task_name=relaxer.fairchem_task_name,
    )


def _load_upet_for_relaxer(relaxer: TorchSimBatchRelaxer) -> object:
    if not relaxer.upet_model_name and not relaxer.upet_checkpoint_path:
        raise SCGOValidationError(
            "TorchSimBatchRelaxer(model_kind='upet') requires "
            "upet_model_name or upet_checkpoint_path"
        )
    return _load_default_upet_model(
        device=relaxer.device,
        upet_model_name=str(relaxer.upet_model_name or ""),
        upet_version=relaxer.upet_version,
        upet_checkpoint_path=relaxer.upet_checkpoint_path,
        upet_non_conservative=relaxer.upet_non_conservative,
    )


_MODEL_KIND_LOADERS: dict[str, Callable[[TorchSimBatchRelaxer], object]] = {
    "mace": _load_mace_for_relaxer,
    "fairchem": _load_fairchem_for_relaxer,
    "upet": _load_upet_for_relaxer,
}


def _resolve_default_model(relaxer: TorchSimBatchRelaxer) -> object:
    """Load a TorchSim model for ``relaxer.model_kind`` aliases."""
    mk = canonical_model_kind(str(relaxer.model_kind or "mace"))
    loader = _MODEL_KIND_LOADERS.get(mk or "")
    if loader is None:
        raise SCGOValidationError(
            f"Unknown model_kind {relaxer.model_kind!r}; "
            "expected 'mace', 'fairchem', or 'upet'"
        )
    return loader(relaxer)


def _coerce_step_count(val: Any) -> int | None:
    """Convert a scalar/tensor step count to int, or None on failure."""
    try:
        if hasattr(val, "detach"):
            val = val.detach().cpu()
        if hasattr(val, "item"):
            return int(val.item())
        return int(val)
    except (TypeError, ValueError):
        return None


def _steps_taken_from_optimize_state(state: Any) -> int | None:
    """Extract optimizer steps from a TorchSim state when available.

    FIRE ``OptimState`` does not expose a step count (the runner keeps a local
    counter). Prefer ``n_iter`` (BFGS/LBFGS), then ``n_steps``.
    """
    for attr in ("n_iter", "n_steps"):
        val = getattr(state, attr, None)
        if val is None:
            continue
        steps = _coerce_step_count(val)
        if steps is not None:
            return steps
    return None


def _relaxer_fields_from_live_calculator(
    kind: str,
    *,
    model_name: str | None,
    calc_kwargs: dict[str, Any],
    shared_model: Any,
    missing_name_msg: str,
    warn_reload_msg: str | None,
    allow_missing_name: bool = False,
) -> dict[str, Any]:
    """Shared UMA/UPET TorchSim field assembly from a live ASE calculator."""
    if not model_name and not allow_missing_name:
        raise SCGOValidationError(missing_name_msg)
    if shared_model is None and warn_reload_msg:
        logger.warning(warn_reload_msg)
    fields = build_torchsim_params(kind, calc_kwargs)
    fields["model"] = shared_model
    return fields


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
    constructed kwargs. Preset builders that already know ``model_kind`` / model
    names construct :class:`TorchSimBatchRelaxer` directly.

    Args:
        dtype: Optional torch dtype (e.g. ``torch.float64``). Pass ``None`` to
            keep :class:`TorchSimBatchRelaxer`'s default (``torch.float64`` for
            FairChem/UMA, ``torch.float32`` for MACE/UPET).
            ``torch.float64`` restores ASE MACE wrapper parity at higher cost.
    """
    from scgo.utils.torchsim_policy import (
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
        # Override the relaxer default (float32). ``None`` leaves float32.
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
            _relaxer_fields_from_live_calculator(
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
            _relaxer_fields_from_live_calculator(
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
    else:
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

    if torchsim_params:
        base.update(_validate_torchsim_params(torchsim_params))
    return TorchSimBatchRelaxer(**base)


def _validate_torchsim_params(
    torchsim_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate ``torchsim_params`` keys against :class:`TorchSimBatchRelaxer` fields."""
    if not torchsim_params:
        return {}
    known_fields = {f.name for f in dataclasses.fields(TorchSimBatchRelaxer)}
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

    Since :func:`torch_sim.initialize_state` does not import ``atoms.constraints``,
    input ASE constraints and symmetry targets are translated before optimization:
    :class:`ase.constraints.FixAtoms` maps to :class:`torch_sim.constraints.FixAtoms`,
    :class:`ase.constraints.FixBondLengths` maps to
    :class:`~scgo.calculators.torchsim_constraints.TorchSimFixBondLengths`
    (iterative SHAKE/RATTLE honoring fixed atoms), and ``target_point_group``
    attaches :class:`~scgo.calculators.torchsim_constraints.TorchSimPointGroupProjection`.

    Args:
        device: Optional torch device. Defaults to CUDA when available, then MPS,
            otherwise CPU.
        dtype: Torch dtype. Defaults to ``torch.float64`` for FairChem/UMA models
            (preserving total-energy precision while the predictor executes in
            native FP32/AMP) and ``torch.float32`` for MACE/UPET. Pass
            ``torch.float64`` for ASE MACE wrapper parity.
        model: Optional TorchSim model implementing ``ModelInterface``. If
            omitted, a model is loaded according to ``model_kind`` (``"mace"``
            by default, from ``mace_model_name``).
        model_kind: Which stack to load when ``model`` is omitted: ``"mace"``
            (default), ``"fairchem"``/``"uma"``, or ``"upet"``/``"metatomic"``.
        mace_model_name: Name of the SCGO ``MaceUrls`` member (or any ``mace_mp``
            model name) to load when ``model`` is not provided (default:
            ``"mace_matpes_0"``).
        fairchem_model_name: FairChem/UMA checkpoint name or path loaded when
            ``model_kind`` is ``"fairchem"``/``"uma"`` and ``model`` is omitted.
        fairchem_task_name: UMA task head (e.g. ``"oc25"``, ``"omat"``,
            ``"omol"``) paired with ``fairchem_model_name``.
        upet_model_name: UPET model identifier (e.g. ``"pet-mad-s"``) loaded when
            ``model_kind`` is ``"upet"``/``"metatomic"`` and ``model`` is omitted.
        upet_version: UPET checkpoint release string (default: ``"1.6.0"``).
        upet_checkpoint_path: Optional local UPET checkpoint path taking
            precedence over ``upet_model_name``.
        upet_non_conservative: Enable direct non-conservative UPET force
            prediction (default: ``False``).
        optimizer_name: Name of TorchSim optimizer (e.g. ``"fire"``), resolved
            to ``ts.Optimizer.*``.
        force_tol: Force convergence threshold (eV/Å) passed to
            :func:`torch_sim.generate_force_convergence_fn`. ``None`` uses the
            torch-sim default energy-based convergence.
        max_steps: Default maximum optimizer steps per :meth:`relax_batch` call
            when ``steps`` is not supplied (default: ``100``).
        autobatcher: Whether to use :class:`torch_sim.InFlightAutoBatcher` when
            calling :func:`torch_sim.optimize`. ``None`` (the default) enables
            it on CUDA and disables it otherwise. ``True``/``False`` force the
            choice, but non-CUDA devices still pass ``False`` (torch-sim's
            memory probe uses ``torch.cuda``). Only
            :class:`torch_sim.InFlightAutoBatcher` is accepted by
            :func:`torch_sim.optimize`; a matching
            :class:`torch_sim.BinningAutoBatcher` is built for ``ts.static``
            (NEB).
        memory_scales_with: Memory-scaling metric forwarded to
            :class:`torch_sim.InFlightAutoBatcher` and
            :class:`torch_sim.BinningAutoBatcher` (default:
            ``"n_atoms_x_density"``).
        max_memory_scaler: Optional pre-calibrated memory scaler cap forwarded
            to :class:`torch_sim.InFlightAutoBatcher`; ``None`` estimates on
            first use.
        max_memory_padding: Safety multiplier applied by the native autobatchers
            when estimating peak GPU memory (default: ``1.0``).
        expected_max_atoms: Optional atom count (e.g.
            ``cluster_size * population_size``) used to cap the native
            autobatcher's GPU probe via ``max_atoms_to_try`` (see
            :class:`torch_sim.InFlightAutoBatcher`). Without this cap, the probe
            can geometrically climb to its 500k-atom default and OOM small GPUs.
            Recommended for GA/BH/TS campaigns with known population sizes.
        max_atoms_to_try: Explicit override for the autobatcher's probe cap.
            Defaults to ``expected_max_atoms`` when that is set, else the dynamic
            campaign workload cap, falling back to ``500,000`` atoms. Always pass
            a tight value on GPUs with limited memory.
        cutoff: Neighbor cutoff (Å) forwarded to
            :class:`torch_sim.InFlightAutoBatcher` and
            :class:`torch_sim.BinningAutoBatcher` (used when
            ``memory_scales_with == "n_edges"``; default: ``6.0``).
        init_kwargs: Extra kwargs forwarded to the torch-sim optimizer init
            function via ``init_kwargs`` of :func:`torch_sim.optimize`.
        optimizer_kwargs: Extra kwargs forwarded to the torch-sim optimizer step
            function via :func:`torch_sim.optimize`.
        runner_kwargs: Extra keyword arguments forwarded directly to
            :func:`torch_sim.optimize` (overrides anything set above).
        seed: Optional integer seed. When set, calls **global**
            ``torch.manual_seed`` during ``__post_init__``. This mutates the
            shared process RNG and can desync other Torch streams; deterministic
            algorithms are intentionally not forced (CuBLAS constraints).
        dispersion_xc: DFT-D3(BJ) functional summed onto the loaded model. Unset
            applies ``"r2scan"`` when this relaxer loads ``mace_matpes_0``
            itself. ``None`` turns it off. A caller-supplied ``model`` stays
            bare unless this is set explicitly.
        target_point_group: Optional Schoenflies point-group symbol enforced
            during bare-gas relaxation via
            :class:`~scgo.calculators.torchsim_constraints.TorchSimPointGroupProjection`.
        symmetry_tol: Point-group projection tolerance passed to ``libmolsymm``
            when ``target_point_group`` is active (default: ``1e-3``).
        surface_mode: When True, suppress bare-gas point-group projection during
            relaxation (matching :class:`~scgo.calculators.ase_batch_relaxer.AseBatchRelaxer`).
        n_slab: Number of leading slab atoms for core-slice resolution.
        adsorbate_definition: Optional adsorbate layout used to slice core atoms
            when attaching point-group constraints.
    """

    device: object | None = None
    dtype: object | None = None
    model: object | None = None
    model_kind: str = "mace"  # "mace", "fairchem", or "upet"
    mace_model_name: str = _DEFAULT_MACE_MODEL_NAME
    fairchem_model_name: str | None = None
    fairchem_task_name: str | None = None
    upet_model_name: str | None = None
    upet_version: str | None = DEFAULT_UPET_VERSION
    upet_checkpoint_path: str | None = None
    upet_non_conservative: bool = False
    optimizer_name: str = "fire"
    force_tol: float | None = DEFAULT_FMAX_THRESHOLD
    max_steps: int | None = 100
    # Autobatching: None -> enabled on CUDA only (CPU/MPS cannot probe CUDA memory).
    autobatcher: bool | None = None
    memory_scales_with: str = "n_atoms_x_density"
    max_memory_scaler: float | None = None
    max_memory_padding: float = 1.0
    target_vram_fraction: float = 0.95
    expected_max_atoms: int | None = (
        None  # Probe memory upfront with this atom count (cluster_size * pop_size)
    )
    # Hard cap on the native InFlightAutoBatcher / BinningAutoBatcher GPU probe.
    # None -> fall back to expected_max_atoms, dynamic workload cap, or 500,000.
    max_atoms_to_try: int | None = None
    # Forwarded to InFlightAutoBatcher / BinningAutoBatcher (used for "n_edges").
    cutoff: float = 6.0
    init_kwargs: dict | None = None
    optimizer_kwargs: dict | None = None  # forwarded as **optimizer_kwargs to step-fn
    runner_kwargs: dict | None = None
    seed: int | None = None
    dispersion_xc: DispersionXC = DISPERSION_UNSET
    target_point_group: str | None = None
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL
    surface_mode: bool = False
    n_slab: int = 0
    adsorbate_definition: Any = None

    def __post_init__(self) -> None:
        # Lazy import: only require TorchSim when actually instantiating the relaxer.
        import torch_sim as ts  # type: ignore

        self._ts = ts
        vram_frac = float(self.target_vram_fraction)
        if not (math.isfinite(vram_frac) and 0.05 <= vram_frac <= 1.0):
            raise SCGOValidationError(
                f"target_vram_fraction must be within [0.05, 1.0], got {self.target_vram_fraction!r}"
            )
        self.target_vram_fraction = vram_frac
        self._workload_probe_cap: int | None = None
        self.device = torch.device(
            resolve_torch_device(self.device, allow_mps=True, backend_name="TorchSim")
        )
        if self.dtype is None:
            # FairChem predictors keep native FP32/AMP network execution while
            # returning float64 total energies (needed for ~10^6 eV all-electron
            # omol/r2scan references); MACE/UPET default to float32 on GPU.
            self.dtype = torch.float64 if self._uses_fairchem_model() else torch.float32
        else:
            self.dtype = _torch_dtype(self.dtype)

        # Optional seeding: mutates the global torch RNG (see ``seed`` docstring).
        # Deterministic algorithms are not forced, to avoid CuBLAS constraints.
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
        self._hessian_calc: Any | None = None
        self._d3_hessian_model: Any | None = None
        self._neb_min_group_scaler: float | None = None
        self.dispersion_xc = resolve_relaxer_dispersion_xc(
            model_kind=self.model_kind,
            mace_model_name=self.mace_model_name,
            dispersion_xc=self.dispersion_xc,
            supplied_model=supplied_model,
        )
        if self.model is None:
            self.model = _resolve_default_model(self)
        else:
            self.model = _ensure_torchsim_mace_wrapper(
                self.model, self.device, self.dtype
            )
        self._sync_device_dtype_from_model()
        _register_torchsim_warning_filters()
        if self.dispersion_xc is not None:
            self.model = wrap_model_with_r2scan_d3(self.model)

        device_type = torch.device(self.device).type
        self.last_batch_relax_steps: list[int] = []
        self._neb_max_memory_scaler: float | None = None
        self._neb_scaler_cap_atoms: int | None = None
        self._runner_kwargs = dict(self.runner_kwargs or {})

        if "autobatcher" not in self._runner_kwargs:
            # Native batchers probe CUDA memory; CPU raises and MPS is not CUDA.
            use_in_flight = device_type == "cuda" and self.autobatcher is not False
            if use_in_flight:
                cap = self._autobatcher_probe_cap()
                kw: dict[str, Any] = {
                    "model": self.model,
                    "memory_scales_with": self.memory_scales_with,
                    "cutoff": self.cutoff,
                    "max_memory_scaler": self.max_memory_scaler,  # None -> estimate on first use
                    "max_atoms_to_try": cap,
                    "max_memory_padding": self.max_memory_padding,
                }
                self._optimize_batcher: Any = self._ts.InFlightAutoBatcher(**kw)  # type: ignore[call-arg]
                self._static_batcher: Any = self._ts.BinningAutoBatcher(**kw)  # type: ignore[call-arg]
                self._runner_kwargs["autobatcher"] = self._optimize_batcher
            else:
                self._runner_kwargs["autobatcher"] = False

        self._announced_autobatcher_kinds: set[str] = set()

        if self.init_kwargs and "init_kwargs" not in self._runner_kwargs:
            self._runner_kwargs["init_kwargs"] = dict(self.init_kwargs)
        # ts.optimize forwards **optimizer_kwargs to the step function; flatten them in.
        if self.optimizer_kwargs:
            for key, value in self.optimizer_kwargs.items():
                self._runner_kwargs.setdefault(key, value)
        self._custom_convergence_fn = "convergence_fn" in self._runner_kwargs
        if self.force_tol is not None and not self._custom_convergence_fn:
            self._runner_kwargs["convergence_fn"] = ts.generate_force_convergence_fn(
                force_tol=self.force_tol,
                include_cell_forces=False,
            )
        # ``max_steps`` is deliberately NOT baked into ``_runner_kwargs``: it is
        # resolved per call in ``_relax_batch_once`` so that mutating
        # ``relaxer.max_steps`` after construction (the GA sets it from
        # ``niter_local_relaxation``) actually takes effect. A caller-supplied
        # ``runner_kwargs['max_steps']`` seeds the field instead.
        runner_max_steps = self._runner_kwargs.pop("max_steps", None)
        if runner_max_steps is not None:
            self.max_steps = runner_max_steps

    def _add_d3_hessian_if_enabled(self, atoms: Atoms, hess: np.ndarray) -> np.ndarray:
        """Add ``float64`` r²SCAN-D3(BJ) Hessian when ``dispersion_xc`` is active."""
        if self.dispersion_xc is None or len(atoms) == 0:
            return hess
        if self._d3_hessian_model is None:
            self._d3_hessian_model = make_r2scan_d3_model(
                device=self.device,
                dtype="float64",
                compute_stress=False,
            )
        clean = atoms.copy()
        clean.constraints = []
        return hess + r2scan_d3_hessian(clean, self._d3_hessian_model)

    def _base_submodel(self) -> Any:
        submodels = getattr(self.model, "models", None)
        if isinstance(submodels, (list, tuple)) and len(submodels) > 0:
            return submodels[0]
        return self.model

    def get_hessian(self, atoms: Atoms) -> np.ndarray | None:
        """Return analytical ``(3N, 3N)`` Hessian in eV/Å² for MACE, UMA, UPET, or custom models."""
        from scgo.calculators.inner_calculator import finalize_analytical_hessian

        if len(atoms) == 0:
            return np.zeros((0, 0), dtype=np.float64)
        clean = atoms.copy()
        clean.constraints = []

        model_hess_fn = getattr(self.model, "get_hessian", None)
        if callable(model_hess_fn):
            return finalize_analytical_hessian(
                model_hess_fn(clean), len(clean), device=self.device
            )

        base_model = self._base_submodel()
        base_hess_fn = getattr(base_model, "get_hessian", None)
        if callable(base_hess_fn):
            h_base = finalize_analytical_hessian(
                base_hess_fn(clean), len(clean), device=self.device
            )
            return self._add_d3_hessian_if_enabled(clean, h_base)

        base_cls = type(base_model).__name__
        kind = canonical_model_kind(self.model_kind)

        if base_cls == "MetatomicModel":
            from scgo.calculators.upet_helpers import (
                compute_metatomic_analytical_hessian,
            )

            h_upet = compute_metatomic_analytical_hessian(base_model, clean)
            return self._add_d3_hessian_if_enabled(clean, h_upet)

        if base_cls == "FairChemModel" or (
            not self._supplied_model and kind == "fairchem"
        ):
            from scgo.calculators.uma_helpers import (
                build_uma_hessian_calculator,
                compute_uma_analytical_hessian,
            )

            if self._hessian_calc is None:
                if self._supplied_model and self.fairchem_model_name is None:
                    inferred_name = getattr(base_model, "model_name", None)
                    if not isinstance(inferred_name, str) or not inferred_name.strip():
                        return None
                    model_name = inferred_name.strip()
                else:
                    model_name = self.fairchem_model_name or DEFAULT_UMA_MODEL
                task_name = (
                    self.fairchem_task_name
                    or getattr(base_model, "task_name", None)
                    or DEFAULT_UMA_TASK
                )
                self._hessian_calc = build_uma_hessian_calculator(
                    model_name,
                    task_name=task_name,
                    device=str(self.device),
                )
            h_uma = compute_uma_analytical_hessian(
                self._hessian_calc, clean, device=self.device
            )
            return self._add_d3_hessian_if_enabled(clean, h_uma)

        if base_cls == "MaceModel" or (not self._supplied_model and kind == "mace"):
            raw_mace = getattr(base_model, "model", None)
            if self._supplied_model and not self._explicit_mace_model_name:
                if not isinstance(raw_mace, torch.nn.Module):
                    return None
                if self._hessian_calc is None:
                    from mace.calculators import MACECalculator  # type: ignore

                    cloned_f64 = copy.deepcopy(raw_mace).to(
                        device=self.device, dtype=torch.float64
                    )
                    self._hessian_calc = MACECalculator(
                        models=[cloned_f64],
                        device=str(self.device),
                        default_dtype="float64",
                    )
                raw_h = self._hessian_calc.get_hessian(atoms=clean)
                h_mace = finalize_analytical_hessian(
                    raw_h,
                    len(clean),
                    device=self.device,
                    calculator_to_reset=self._hessian_calc,
                    modules_to_zero_grad=list(
                        getattr(self._hessian_calc, "models", ()) or ()
                    ),
                )
                return self._add_d3_hessian_if_enabled(clean, h_mace)

            if self._hessian_calc is None:
                from scgo.calculators.mace_helpers import MACE

                self._hessian_calc = MACE(
                    model_name=self.mace_model_name,
                    device=str(self.device),
                    default_dtype="float64",
                    dispersion_xc=self.dispersion_xc,
                )
            return self._hessian_calc.get_hessian(clean)

        return None

    def relax_batch(
        self, atoms_list: Sequence[Atoms], steps: int | None = None
    ) -> list[tuple[float, Atoms]]:
        """Relax a batch of ASE ``Atoms`` objects using TorchSim.

        Args:
            atoms_list: List of Atoms objects to relax.
            steps: Optional override for max_steps. Set to 0 for a true single-point
                evaluation via ``torch_sim.static`` (used by NEB/TS force paths).

        Returns:
            A list of ``(energy, atoms)`` in the same order as the input list.
            Energies are converted to Python floats in eV.
        """
        if not atoms_list:
            return []

        return self._relax_batch_recovering(
            list(atoms_list),
            steps=steps,
            same_batch_retry=True,
            scaler_backoff_steps=2,
        )

    @staticmethod
    def _clear_oom_traceback(exc: BaseException) -> str:
        """Capture ``str(exc)`` and clear traceback frames so GPU tensors can be freed."""
        msg = str(exc)
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        return msg

    def _release_device_vram(self) -> str:
        dev_str = str(getattr(self, "device", "") or "")
        if dev_str.startswith("cuda:") and dev_str != "cuda:0":
            return release_gpu_memory(logger=logger, device=self.device)
        return release_gpu_memory(logger=logger)

    def _evict_and_release_vram(self) -> str:
        """Evict cached AutoBatcher GPU state buffers and release CUDA/Warp allocator pools."""
        self._evict_batcher_cached_states()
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
        on_backoff_exhausted: Callable[[], None] | None = None,
        on_single_item_oom: Callable[[_ItemT, str, str], list[_ResultT]],
        snapshot_split_meta: Callable[[], _SplitMetaT] | None = None,
        on_split_merge: Callable[[_SplitMetaT, _SplitMetaT], None] | None = None,
    ) -> list[_ResultT]:
        """Execute ``run_once_fn(items)`` with VRAM release, scaler backoff, and binary split."""
        try:
            return run_once_fn(items)
        except (MemoryError, RuntimeError) as exc:
            if not is_cuda_oom_error(exc):
                raise
            oom_msg = self._clear_oom_traceback(exc)

        # Exit the `except` block before freeing GPU memory so Python drops `exc`
        # and its traceback frame references to live forward/autograd tensors.
        report = self._evict_and_release_vram()
        if same_batch_retry:
            logger.warning(
                "TorchSim batch of %d %s ran out of GPU memory (%s). "
                "%s. Retrying the same batch.",
                len(items),
                item_noun,
                oom_msg,
                report,
            )
            return self._run_items_recovering_oom(
                items,
                run_once_fn=run_once_fn,
                item_noun=item_noun,
                same_batch_retry=False,
                scaler_backoff_steps=scaler_backoff_steps,
                scaler_kind=scaler_kind,
                on_backoff_exhausted=on_backoff_exhausted,
                on_single_item_oom=on_single_item_oom,
                snapshot_split_meta=snapshot_split_meta,
                on_split_merge=on_split_merge,
            )
        if (
            scaler_backoff_steps > 0
            and len(items) > 1
            and self._backoff_batcher_scalers(
                _OOM_SCALER_BACKOFF_FACTOR, kind=scaler_kind
            )
        ):
            logger.warning(
                "TorchSim batch of %d %s still exceeded VRAM (%s). "
                "%s. Stepping down auto-calibrated batcher scaler by %.2fx.",
                len(items),
                item_noun,
                oom_msg,
                report,
                _OOM_SCALER_BACKOFF_FACTOR,
            )
            return self._run_items_recovering_oom(
                items,
                run_once_fn=run_once_fn,
                item_noun=item_noun,
                same_batch_retry=False,
                scaler_backoff_steps=scaler_backoff_steps - 1,
                scaler_kind=scaler_kind,
                on_backoff_exhausted=on_backoff_exhausted,
                on_single_item_oom=on_single_item_oom,
                snapshot_split_meta=snapshot_split_meta,
                on_split_merge=on_split_merge,
            )
        if on_backoff_exhausted is not None:
            on_backoff_exhausted()
        if len(items) == 1:
            return on_single_item_oom(items[0], oom_msg, report)
        mid = len(items) // 2
        logger.warning(
            "TorchSim batch of %d %s still does not fit after "
            "releasing GPU caches (%s). %s. Retrying as %d and %d.",
            len(items),
            item_noun,
            oom_msg,
            report,
            mid,
            len(items) - mid,
        )
        left = self._run_items_recovering_oom(
            items[:mid],
            run_once_fn=run_once_fn,
            item_noun=item_noun,
            same_batch_retry=True,
            scaler_backoff_steps=0,
            scaler_kind=scaler_kind,
            on_backoff_exhausted=on_backoff_exhausted,
            on_single_item_oom=on_single_item_oom,
            snapshot_split_meta=snapshot_split_meta,
            on_split_merge=on_split_merge,
        )
        left_meta = snapshot_split_meta() if snapshot_split_meta is not None else None
        right = self._run_items_recovering_oom(
            items[mid:],
            run_once_fn=run_once_fn,
            item_noun=item_noun,
            same_batch_retry=True,
            scaler_backoff_steps=0,
            scaler_kind=scaler_kind,
            on_backoff_exhausted=on_backoff_exhausted,
            on_single_item_oom=on_single_item_oom,
            snapshot_split_meta=snapshot_split_meta,
            on_split_merge=on_split_merge,
        )
        right_meta = snapshot_split_meta() if snapshot_split_meta is not None else None
        if (
            on_split_merge is not None
            and left_meta is not None
            and right_meta is not None
        ):
            on_split_merge(left_meta, right_meta)
        return left + right

    def _relax_batch_recovering(
        self,
        atoms_list: list[Atoms],
        *,
        steps: int | None,
        same_batch_retry: bool,
        scaler_backoff_steps: int = 0,
    ) -> list[tuple[float, Atoms]]:
        """Relax ``atoms_list``, releasing GPU caches once if the device is full."""

        def _raise_single_structure(
            _item: Atoms, oom_msg: str, report: str
        ) -> list[tuple[float, Atoms]]:
            raise SCGORuntimeError(
                "TorchSim ran out of GPU memory while relaxing one structure "
                f"({oom_msg}). {report}."
            ) from None

        def _merge_steps(left_steps: list[int], right_steps: list[int]) -> None:
            self.last_batch_relax_steps = left_steps + right_steps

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
            snapshot_split_meta=lambda: list(
                getattr(self, "last_batch_relax_steps", [])
            ),
            on_split_merge=_merge_steps,
        )

    def _prepare_batch_atoms(
        self,
        atoms_list: Sequence[Atoms],
        *,
        always_state: bool = False,
    ) -> tuple[list[Atoms], Any]:
        """Prepare ASE atoms for TorchSim (constraints + FairChem extras).

        Returns:
            ``(atoms_seq, system_in)`` where ``system_in`` is either ``atoms_seq``
            or an initialized ``SimState`` when constraints, FairChem extras, or
            ``always_state=True`` require one.
        """
        atoms_seq = list(atoms_list)

        # torch_sim.initialize_state ignores ASE constraints; map FixAtoms,
        # FixBondLengths, and optional point-group projection -> TorchSim.
        from scgo.calculators.torchsim_constraints import (
            build_torchsim_fixbondlengths_from_ase_batch,
            build_torchsim_point_group_from_ase_batch,
        )

        dev: Any = self.device
        dt: Any = self.dtype
        ts_fix = build_torchsim_fixatoms_from_ase_batch(atoms_seq, dev)
        fixed_indices = (
            getattr(ts_fix, "atom_idx", None) if ts_fix is not None else None
        )
        ts_bond = build_torchsim_fixbondlengths_from_ase_batch(
            atoms_seq,
            dev,
            fixed_atom_indices=fixed_indices,
        )
        ts_pg = None
        if self.target_point_group is not None and not self.surface_mode:
            from scgo.system_types.composition import as_adsorbate_definition

            ts_pg = build_torchsim_point_group_from_ase_batch(
                atoms_seq,
                self.target_point_group,
                tol=float(self.symmetry_tol),
                device=dev,
                dtype=dt,
                n_slab=int(self.n_slab),
                adsorbate_definition=as_adsorbate_definition(self.adsorbate_definition),
            )
        batch_constraints: list[Any] = [
            c for c in (ts_fix, ts_bond, ts_pg) if c is not None
        ]
        fairchem_extras = self._build_fairchem_charge_spin_extras(atoms_seq)
        system_in: Any
        if always_state or batch_constraints or fairchem_extras is not None:
            system_in = self._ts.initialize_state(
                atoms_seq,
                dev,
                dt,
            )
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
    ) -> list[tuple[float, Atoms]]:
        """Map ``ts.static`` property dicts onto ASE ``(energy, atoms)`` results."""
        if len(props) != len(atoms_seq):
            raise SCGORuntimeError(
                "TorchSim static returned mismatched counts for atoms and energies"
            )

        self.last_batch_relax_steps = [0] * len(atoms_seq)
        results: list[tuple[float, Atoms]] = []
        for idx, prop in enumerate(props):
            energy_t = prop.get("potential_energy")
            if energy_t is None:
                raise SCGORuntimeError(
                    "TorchSim static did not return potential_energy"
                )
            energy = float(energy_t.detach().cpu().reshape(-1)[0])

            # Isolate nested info so raw_score writes cannot corrupt caller atoms
            # (ASE Atoms.copy() shares key_value_pairs dicts).
            out = copy_atoms(atoms_seq[idx])
            forces_t = prop.get("forces")
            forces = (
                np.asarray(forces_t.detach().cpu().numpy(), dtype=np.float64)
                if forces_t is not None
                else None
            )
            _finalize_torchsim_atoms(
                out,
                atoms_seq[idx],
                energy,
                forces=forces,
                relaxation_steps=0,
            )
            results.append((energy, out))
        return results

    def _single_point_batch(
        self,
        atoms_list: Sequence[Atoms],
    ) -> list[tuple[float, Atoms]]:
        """True single-point PES eval via ``ts.static`` (no FIRE / no max_steps warn).

        Used for NEB/TS force evaluations and endpoint energies. Unlike
        ``optimize(max_steps=0)``, positions are not updated and forces match the
        input geometry (ASE calculator semantics).
        """
        atoms_seq, system_in = self._prepare_batch_atoms(atoms_list)
        logger.debug("Running TorchSim single-point evaluation via static()")
        # Persistent BinningAutoBatcher when native batching was enabled; else False.
        static_batcher = getattr(self, "_static_batcher", None)
        static_arg = static_batcher if static_batcher is not None else False

        def _static_once(state_arg: Any = system_in):
            self._maybe_calibrate_batcher_vram(
                static_arg,
                state_arg,
                self.model,
                probe_cap=self._autobatcher_probe_cap(),
            )
            return self._ts.static(  # type: ignore[call-arg]
                system=state_arg,
                model=self.model,
                autobatcher=static_arg,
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
            return self._results_from_static_props(props, atoms_seq=atoms_seq)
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
        """Run ``fn``; on sticky max_metric, release GPU memory and reprobe once.

        A device OOM is not handled here. ``_relax_batch_recovering`` classifies
        it once, releases memory once, and retries or splits the batch.
        """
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
            self._reset_and_reprobe()
            if batcher_override is not None and hasattr(
                batcher_override, "max_memory_scaler"
            ):
                batcher_override.max_memory_scaler = None
            return self._call_torchsim_quiet(
                kind,
                fn,
                batcher_override=batcher_override,
                probe_cap_override=probe_cap_override,
            )

    @staticmethod
    def _is_max_metric_value_error(exc: BaseException) -> bool:
        """True for torch-sim's sticky-scaler overflow (``"max_metric"`` ValueError)."""
        return isinstance(exc, ValueError) and "max_metric" in str(exc)

    def _autobatcher_probe_cap(self) -> int:
        """Atom count cap passed to the native InFlight/Binning probe."""
        workload_cap = getattr(self, "_workload_probe_cap", None)
        return int(
            self.max_atoms_to_try or self.expected_max_atoms or workload_cap or 500_000
        )

    def ensure_workload_probe_cap(self, workload_atoms: int) -> None:
        """Align unpinned batcher probe caps to the active campaign workload size."""
        if self.max_atoms_to_try is not None or self.expected_max_atoms is not None:
            return
        w_atoms = max(1, int(workload_atoms))
        prev = getattr(self, "_workload_probe_cap", None)
        if prev is not None and w_atoms <= int(prev):
            return
        self._workload_probe_cap = w_atoms
        for batcher_attr in ("_optimize_batcher", "_static_batcher"):
            batcher = getattr(self, batcher_attr, None)
            if batcher is not None and not isinstance(batcher, bool):
                if hasattr(batcher, "max_atoms_to_try"):
                    batcher.max_atoms_to_try = w_atoms
                if (
                    prev is not None
                    and getattr(batcher, "max_memory_scaler", None) is not None
                ):
                    batcher.max_memory_scaler = None
                    self._announced_kinds().clear()

    def _evict_batcher_cached_states(self, *extra_batchers: Any) -> None:
        """Release transient GPU ``SimState`` buffers retained on AutoBatcher instances."""
        candidates = (
            getattr(self, "_optimize_batcher", None),
            getattr(self, "_static_batcher", None),
            *extra_batchers,
        )
        for batcher in candidates:
            if batcher is None or isinstance(batcher, bool):
                continue
            for attr in ("_batched", "_first_batch", "states_iterator"):
                if hasattr(batcher, attr):
                    setattr(batcher, attr, None)
            pending = getattr(batcher, "_pending", None)
            if pending is not None and hasattr(pending, "clear"):
                pending.clear()

    def _backoff_batcher_scalers(
        self,
        factor: float = _OOM_SCALER_BACKOFF_FACTOR,
        *,
        kind: str | None = None,
    ) -> bool:
        """Step down auto-calibrated batcher scalers after a runtime OOM."""
        if getattr(self, "max_memory_scaler", None) is not None:
            return False
        backed_off = False
        f_val = float(np.clip(factor, 0.25, 0.95))

        def _step_down(curr: float, floor_opt: float | None) -> float | None:
            if curr <= 0:
                return None
            if floor_opt is not None and floor_opt > 0:
                if curr <= floor_opt * 1.001:
                    return None
                return max(curr * f_val, floor_opt * 1.0001)
            return curr * f_val

        if kind in (None, "neb"):
            neb_scaler = getattr(self, "_neb_max_memory_scaler", None)
            if neb_scaler is not None:
                neb_floor = getattr(self, "_neb_min_group_scaler", None)
                reduced = _step_down(float(neb_scaler), neb_floor)
                if reduced is not None:
                    self._neb_max_memory_scaler = reduced
                    backed_off = True

        batcher_targets: tuple[str, ...]
        if kind == "relax":
            batcher_targets = ("_optimize_batcher",)
        elif kind == "static":
            batcher_targets = ("_static_batcher",)
        elif kind == "neb":
            batcher_targets = ()
        else:
            batcher_targets = ("_optimize_batcher", "_static_batcher")

        for batcher_attr in batcher_targets:
            batcher = getattr(self, batcher_attr, None)
            if batcher is None or isinstance(batcher, bool):
                continue
            scaler = getattr(batcher, "max_memory_scaler", None)
            if scaler is not None:
                b_floor = getattr(batcher, "_scgo_min_group_scaler", None)
                reduced = _step_down(float(scaler), b_floor)
                if reduced is not None:
                    cast(Any, batcher).max_memory_scaler = reduced
                    cast(Any, batcher)._scgo_vram_clamped_groups = None
                    backed_off = True
        return backed_off

    @staticmethod
    def _count_incoming_groups(system_in: Any) -> int:
        if hasattr(system_in, "n_groups"):
            return max(1, int(system_in.n_groups))
        if isinstance(system_in, Sequence):
            return len(system_in)
        return 1

    def _maybe_calibrate_batcher_vram(
        self,
        batcher: Any,
        system_in: Any,
        model: Any,
        *,
        probe_cap: int,
    ) -> None:
        """Seed ``batcher.max_memory_scaler`` to ~``target_vram_fraction`` of free CUDA VRAM."""
        if batcher is None or isinstance(batcher, bool):
            return
        if getattr(batcher, "max_memory_scaler", None) is not None:
            clamped_groups = getattr(batcher, "_scgo_vram_clamped_groups", None)
            if clamped_groups is None:
                return
            if self._count_incoming_groups(system_in) <= int(clamped_groups):
                return
            cast(Any, batcher).max_memory_scaler = None
        if (
            torch.device(cast(Any, self.device)).type != "cuda"
            or not torch.cuda.is_available()
        ):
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
        calibrated, clamped_at, min_group_scaler = self._calibrate_vram_with_meta(
            system_in,
            model,
            probe_cap=probe_cap,
            memory_scales_with=str(
                getattr(batcher, "memory_scales_with", self.memory_scales_with)
            ),
            cutoff=float(getattr(batcher, "cutoff", self.cutoff)),
        )
        if calibrated is not None and calibrated > 0:
            cast(Any, batcher).max_memory_scaler = float(calibrated)
            cast(Any, batcher)._scgo_vram_clamped_groups = clamped_at
            cast(Any, batcher)._scgo_min_group_scaler = min_group_scaler

    def _calibrate_vram_max_memory_scaler(
        self,
        system_in: Any,
        model: Any,
        *,
        probe_cap: int,
        memory_scales_with: str,
        cutoff: float,
    ) -> float | None:
        """Estimate maximum memory scaler targeting ``target_vram_fraction`` of free VRAM."""
        calibrated, _clamped_at, _min_scaler = self._calibrate_vram_with_meta(
            system_in,
            model,
            probe_cap=probe_cap,
            memory_scales_with=memory_scales_with,
            cutoff=cutoff,
        )
        return calibrated

    def _calibrate_vram_with_meta(
        self,
        system_in: Any,
        model: Any,
        *,
        probe_cap: int,
        memory_scales_with: str,
        cutoff: float,
    ) -> tuple[float | None, int | None, float | None]:
        """Return ``(calibrated_scaler, input_clamped_groups, max_single_group_scaler)``."""
        from torch_sim.autobatching import (  # type: ignore
            _group_memory_scalers,
            _group_system_offsets,
            _systems_of_groups,
        )

        if hasattr(system_in, "n_groups") and hasattr(system_in, "n_atoms"):
            batched = system_in
        elif isinstance(system_in, Sequence):
            if len(system_in) == 0:
                return None, None, None
            batched = self._ts.initialize_state(
                list(system_in),
                cast(Any, self.device),
                cast(Any, self.dtype),
            )
        else:
            return None, None, None

        group_scalers = _group_memory_scalers(
            batched, cast(Any, memory_scales_with), float(cutoff)
        )
        if not group_scalers:
            return None, None, None
        n_groups = len(group_scalers)
        max_scaler_val = max(float(max(group_scalers)), 1e-6)
        raw_padding = float(getattr(self, "max_memory_padding", 1.0))
        eff_padding = min(1.0, max(raw_padding, 1e-6))

        max_idx = int(np.argmax(group_scalers))
        offsets = _group_system_offsets(batched)
        max_group_state = batched[_systems_of_groups([max_idx], offsets)]
        g_atoms = max(1, int(max_group_state.n_atoms))
        g_metric = max(float(group_scalers[max_idx]), 1e-6)
        cap_groups = max(1, max(1, int(probe_cap)) // g_atoms)
        if n_groups <= 1:
            clamped = 1 if cap_groups > 1 else None
            return max_scaler_val, clamped, max_scaler_val
        b_max = max(1, min(n_groups, cap_groups))
        if b_max <= 1:
            return max_scaler_val, None, max_scaler_val

        dev = torch.device(cast(Any, self.device))

        def _measure_transient_bytes(
            rep_count: int, ref_group: Any = max_group_state
        ) -> int:
            probe_state = (
                ref_group
                if rep_count == 1
                else self._ts.concatenate_states([ref_group] * rep_count)
            )
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            base_alloc = int(torch.cuda.memory_allocated(dev))
            base_reserved = int(torch.cuda.memory_reserved(dev))
            torch.cuda.reset_peak_memory_stats(dev)
            _out = model(probe_state)
            peak_alloc = int(torch.cuda.max_memory_allocated(dev))
            peak_reserved = int(torch.cuda.max_memory_reserved(dev))
            del _out, probe_state
            return max(1, peak_alloc - base_alloc, peak_reserved - base_reserved)

        try:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            free_bytes, _total_bytes = torch.cuda.mem_get_info(dev)
            target_frac = float(getattr(self, "target_vram_fraction", 0.95))
            budget_bytes = float(free_bytes) * target_frac

            try:
                mem_1 = _measure_transient_bytes(1)
            except (MemoryError, RuntimeError) as exc:
                if is_cuda_oom_error(exc):
                    self._clear_oom_traceback(exc)
                    return None, None, max_scaler_val
                raise

            b_verified = 1
            delta_mem = float(mem_1)
            if b_max >= 2 and float(mem_1) < 0.55 * float(free_bytes):
                try:
                    mem_2 = _measure_transient_bytes(2)
                    b_verified = 2
                    delta_mem = max(float(mem_2 - mem_1), 0.35 * float(mem_1), 1.0)
                except (MemoryError, RuntimeError) as exc:
                    if not is_cuda_oom_error(exc):
                        raise
                    self._clear_oom_traceback(exc)
                    return max_scaler_val, None, max_scaler_val

            b_opt = int(
                np.clip(
                    1 + math.floor(max(0.0, budget_bytes - float(mem_1)) / delta_mem),
                    1,
                    b_max,
                )
            )
            b_accepted = b_verified
            if b_opt > b_verified:
                b_try = b_opt
                hard_cap = budget_bytes
                for _attempt in range(4):
                    if b_try <= b_verified:
                        b_accepted = b_verified
                        break
                    try:
                        mem_try = _measure_transient_bytes(b_try)
                        if float(mem_try) <= hard_cap:
                            b_accepted = b_try
                        else:
                            b_accepted = max(
                                b_verified,
                                min(
                                    b_try - 1,
                                    math.floor(b_try * (budget_bytes / float(mem_try))),
                                ),
                            )
                        break
                    except (MemoryError, RuntimeError) as exc:
                        if not is_cuda_oom_error(exc):
                            raise
                        self._clear_oom_traceback(exc)
                        torch.cuda.empty_cache()
                        b_try = max(
                            b_verified,
                            min(b_try - 1, math.floor(b_try * 0.85)),
                        )
                        b_accepted = b_try

            clamped_groups = (
                b_max if (b_accepted >= b_max and b_max < cap_groups) else None
            )
            calibrated_val = float(
                max(float(b_accepted) * g_metric * eff_padding, max_scaler_val)
            )
            return calibrated_val, clamped_groups, max_scaler_val
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()

    def _call_torchsim_quiet(
        self,
        kind: str,
        fn: Any,
        *,
        batcher_override: Any = None,
        probe_cap_override: int | None = None,
    ) -> Any:
        """Run ``fn`` while suppressing torch-sim Model Memory Estimation prints.

        Emits one INFO summary the first time the corresponding native batcher
        gains a ``max_memory_scaler``. Captured probe lines are re-logged at DEBUG.
        """
        _register_torchsim_warning_filters()
        captured: list[str] = []
        runners_logger = logging.getLogger("torch_sim.runners")
        runners_logger.addFilter(_UNCONVERGED_RUNNERS_LOG_FILTER)
        try:
            with (
                warnings.catch_warnings(),
                suppress_matching_stdout(_MODEL_MEMORY_ESTIMATION, captured=captured),
            ):
                warnings.filterwarnings(
                    "ignore",
                    message=_UNCONVERGED_MAX_STEPS_RE,
                    category=UserWarning,
                )
                result = fn()
        finally:
            runners_logger.removeFilter(_UNCONVERGED_RUNNERS_LOG_FILTER)
        self._maybe_announce_autobatcher(
            kind,
            captured,
            batcher_override=batcher_override,
            probe_cap_override=probe_cap_override,
        )
        drain_inductor_filelock_summary(logger)
        return result

    def _announced_kinds(self) -> set[str]:
        """Return per-instance set of announced autobatcher kinds (stub-safe)."""
        try:
            return self._announced_autobatcher_kinds
        except AttributeError:
            self._announced_autobatcher_kinds = set()
            return self._announced_autobatcher_kinds

    def _maybe_announce_autobatcher(
        self,
        kind: str,
        captured: list[str],
        *,
        batcher_override: Any = None,
        probe_cap_override: int | None = None,
    ) -> None:
        """Log a one-line autobatcher summary once per kind/scaler generation."""
        if captured and logger.isEnabledFor(logging.DEBUG):
            for line in captured:
                logger.debug("%s", line.rstrip("\n"))

        if batcher_override is not None:
            batcher = batcher_override
        else:
            batcher_attr = "_optimize_batcher" if kind == "relax" else "_static_batcher"
            batcher = getattr(self, batcher_attr, None)
        if batcher is None or isinstance(batcher, bool):
            return
        scaler = getattr(batcher, "max_memory_scaler", None)
        announced = self._announced_kinds()
        if scaler is None or kind in announced:
            return
        announced.add(kind)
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

    def _reset_and_reprobe(self) -> None:
        """Drop the sticky native-batcher scalers and re-probe on the next call.

        The native InFlight/Binning ``max_memory_scaler`` is estimated once (on the
        first workload) and then stays sticky. A later batch whose
        ``n_atoms_x_density`` metric exceeds the cached scaler raises a hard
        ``ValueError`` ("... > max_metric ...") instead of being re-binned. Resetting
        the scalers to ``None`` makes torch-sim re-estimate memory rather than crash.
        The allocator is also freed so the re-probe starts on a clean GPU.
        """
        self.max_memory_scaler = None
        self._neb_max_memory_scaler = None
        self._neb_scaler_cap_atoms = None
        self._neb_min_group_scaler = None
        for batcher_attr in ("_optimize_batcher", "_static_batcher"):
            batcher = getattr(self, batcher_attr, None)
            if batcher is not None:
                batcher.max_memory_scaler = None
                cast(Any, batcher)._scgo_vram_clamped_groups = None
                cast(Any, batcher)._scgo_min_group_scaler = None
        self._announced_kinds().clear()
        self._release_device_vram()

    def _relax_batch_once(
        self,
        atoms_list: Sequence[Atoms],
        *,
        steps: int | None,
    ) -> list[tuple[float, Atoms]]:
        runner_kwargs = self._runner_kwargs.copy()
        if not getattr(self, "_custom_convergence_fn", False):
            force_tol_now = getattr(self, "force_tol", None)
            if force_tol_now is not None and hasattr(
                self._ts, "generate_force_convergence_fn"
            ):
                runner_kwargs["convergence_fn"] = (
                    self._ts.generate_force_convergence_fn(
                        force_tol=force_tol_now,
                        include_cell_forces=False,
                    )
                )
            elif force_tol_now is None:
                runner_kwargs.pop("convergence_fn", None)
        # Resolve ``max_steps`` at call time so a post-construction
        # ``relaxer.max_steps = N`` (GA ``niter_local_relaxation``) is honoured.
        max_steps_now = steps if steps is not None else self.max_steps
        if max_steps_now is not None:
            runner_kwargs["max_steps"] = max_steps_now

        # `steps=0` is single-point mode (NEB/TS force evals and endpoint energies).
        # Use ts.static: optimize(max_steps=0) still takes one FIRE step, displaces
        # atoms, returns forces at the wrong geometry, and emits
        # "All systems have reached the maximum number of steps: 0".
        if max_steps_now == 0:
            return self._single_point_batch(atoms_list)

        atoms_seq, system_in = self._prepare_batch_atoms(atoms_list)

        def _optimize_once(state_arg: Any = system_in):
            self._maybe_calibrate_batcher_vram(
                runner_kwargs.get("autobatcher"),
                state_arg,
                self.model,
                probe_cap=self._autobatcher_probe_cap(),
            )
            return self._ts.optimize(  # type: ignore[call-arg]
                system=state_arg,
                model=self.model,
                optimizer=self.optimizer,
                **runner_kwargs,
            )

        try:
            state = self._run_with_max_metric_retry(
                "relax",
                _optimize_once,
                max_metric_warning=(
                    "Cached/sticky max_memory_scaler too tight for this batch (%s); "
                    "resetting batchers and re-probing GPU memory"
                ),
            )
        finally:
            self._evict_batcher_cached_states(runner_kwargs.get("autobatcher"))

        batch_steps = _steps_taken_from_optimize_state(state)
        self.last_batch_relax_steps = (
            [batch_steps] * len(atoms_list) if batch_steps is not None else []
        )
        if batch_steps is not None and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "TorchSim relax_batch: %d structures, steps_taken=%d (max_steps=%s)",
                len(atoms_list),
                batch_steps,
                max_steps_now,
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
                "TorchSim returned mismatched counts for atoms and energies",
            )

        if forces_tensor is not None:
            forces_np = forces_tensor.detach().cpu().numpy()  # Shape: (total_atoms, 3)
            # Split forces by number of atoms per structure
            forces_list = []
            offset = 0
            for atoms in relaxed_atoms:
                n_atoms = len(atoms)
                struct_forces = forces_np[offset : offset + n_atoms]  # (n_atoms, 3)
                forces_list.append(struct_forces)
                offset += n_atoms

            if offset != forces_np.shape[0]:
                raise SCGORuntimeError(
                    f"Forces shape mismatch: expected {offset} total atoms, "
                    f"got {forces_np.shape[0]} forces"
                )

        results: list[tuple[float, Atoms]] = []
        for idx, (energy, relaxed) in enumerate(
            zip(energies, relaxed_atoms, strict=True)
        ):
            # ``state.to_atoms()`` drops tags/constraints/info; restore them from
            # the input so optimize and static share one output contract.
            _finalize_torchsim_atoms(
                relaxed,
                atoms_seq[idx],
                energy,
                forces=forces_list[idx] if forces_list is not None else None,
                relaxation_steps=batch_steps,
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
        """Optimize one or more NEB bands on GPU/CPU using native TorchSim NEB forces.

        Each band is grouped under a contiguous ``SimState.group_idx`` so FIRE
        couples velocity mixing and step sizes across all images of a band while
        :class:`torch_sim.InFlightAutoBatcher` retires converged bands immediately.

        Args:
            bands: Sequence of NEB bands (each ``[reactant, img_1, ..., product]``
                with at least 3 images of identical atom count and numbers).
            fmax: Per-atom NEB force convergence threshold in eV/Å.
            max_steps: Total step budget per band.
            spring_constant: Scalar spring constant in eV/Å².
            climb: Enable climbing image on the highest-energy interior image.
            two_stage: Per-band or scalar flag running a coarse Stage-1 valley
                pre-relaxation (``climb=False``, ``max(fmax, 0.30)``, up to
                ``min(200, max_steps // 4)`` steps) followed by Stage 2
                (``climb=True`` to ``fmax`` for the remaining step budget).
            max_concurrent_bands: Optional cap on how many bands share an active
                batch simultaneously.
            max_batch_atoms: Optional cap on total atoms across all images in an
                active batch simultaneously.

        Returns:
            One ``NebBandRelaxOutput`` per input band, in input order.
        """
        if not bands:
            return []
        if not (math.isfinite(fmax) and fmax > 0):
            raise SCGOValidationError(f"fmax must be finite and positive, got {fmax}")
        if not (math.isfinite(spring_constant) and spring_constant >= 0):
            raise SCGOValidationError(
                f"spring_constant must be finite and >= 0, got {spring_constant}"
            )
        max_steps_i = int(max_steps)
        band_lists = [list(b) for b in bands]
        for band_i, band in enumerate(band_lists):
            if len(band) < 3:
                raise SCGOValidationError(
                    f"NEB band {band_i} requires at least 3 images, got {len(band)}"
                )
            n0 = len(band[0])
            nums0 = band[0].numbers
            for img_i, img in enumerate(band[1:], start=1):
                if len(img) != n0 or not np.array_equal(img.numbers, nums0):
                    raise SCGOValidationError(
                        f"NEB band {band_i} image {img_i} does not match image 0 "
                        "atom count or atomic numbers"
                    )

        if isinstance(two_stage, bool):
            two_flags = [
                bool(two_stage and climb and max_steps_i >= 2) for _ in band_lists
            ]
        else:
            if len(two_stage) != len(band_lists):
                raise SCGOValidationError(
                    f"two_stage length ({len(two_stage)}) must match bands ({len(band_lists)})"
                )
            two_flags = [
                bool(flag and climb and max_steps_i >= 2) for flag in two_stage
            ]

        outputs: list[NebBandRelaxOutput | None] = [None] * len(band_lists)
        single_indices = [i for i, flag in enumerate(two_flags) if not flag]
        two_indices = [i for i, flag in enumerate(two_flags) if flag]

        if single_indices:
            single_outs = self._relax_neb_subset_recovering(
                [band_lists[i] for i in single_indices],
                fmax=float(fmax),
                max_steps=max_steps_i,
                spring_constant=float(spring_constant),
                climb=bool(climb),
                two_stage=False,
                max_concurrent_bands=max_concurrent_bands,
                max_batch_atoms=max_batch_atoms,
                same_batch_retry=True,
            )
            for idx, out in zip(single_indices, single_outs, strict=True):
                outputs[idx] = out

        if two_indices:
            two_outs = self._relax_neb_subset_recovering(
                [band_lists[i] for i in two_indices],
                fmax=float(fmax),
                max_steps=max_steps_i,
                spring_constant=float(spring_constant),
                climb=True,
                two_stage=True,
                max_concurrent_bands=max_concurrent_bands,
                max_batch_atoms=max_batch_atoms,
                same_batch_retry=True,
            )
            for idx, out in zip(two_indices, two_outs, strict=True):
                outputs[idx] = out

        return [out for out in outputs if out is not None]

    def _relax_neb_subset_recovering(
        self,
        bands: list[list[Atoms]],
        **subset_kwargs: Any,
    ) -> list[NebBandRelaxOutput]:
        """Run ``_relax_neb_subset_once`` with GPU cache release, 2-step backoff, and half-split retry."""
        same_batch_retry = bool(subset_kwargs.pop("same_batch_retry", True))
        scaler_backoff_steps = int(subset_kwargs.pop("scaler_backoff_steps", 2))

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
        """Unwrap consecutive periodic NEB images so ``pos[k] - pos[k-1]`` matches MIC.

        TorchSim 0.7.0 ``neb_forces`` computes neighbor image differences in raw
        Cartesian coordinates without ``_minimum_image``, whereas ASE's
        ``NEB.interpolate(..., mic=True)`` leaves ``band[-1]`` wrapped in its
        original cell image. Shifting images by integer periodic lattice vectors
        preserves exact PES energy/force invariance while keeping the NEB chain
        continuous across cell boundaries.
        """
        out = list(band)
        if len(out) < 2 or not any(bool(x) for x in out[0].pbc):
            return out
        cell = np.asarray(out[0].cell.array, dtype=float)
        pbc = np.asarray(out[0].pbc, dtype=bool)
        moiety_breaks_mic = bool(out[-1].info.get("scgo_moiety_breaks_mic"))
        fixed_idx = collect_ase_fixatoms_indices(out[0]) if moiety_breaks_mic else []
        prev_pos = np.asarray(out[0].get_positions(), dtype=float)
        for k in range(1, len(out)):
            curr_pos = np.asarray(out[k].get_positions(), dtype=float)
            if moiety_breaks_mic:
                if not fixed_idx:
                    prev_pos = curr_pos
                    continue
                dr_sub = curr_pos[fixed_idx] - prev_pos[fixed_idx]
                dr_mic, _ = find_mic(dr_sub, cell=cell, pbc=pbc)
                if np.any(np.abs(dr_mic - dr_sub) > 1e-8):
                    new_pos = curr_pos.copy()
                    new_pos[fixed_idx] = prev_pos[fixed_idx] + dr_mic
                    img_copy = copy_atoms(out[k])
                    img_copy.set_positions(new_pos, apply_constraint=False)
                    out[k] = img_copy
                    curr_pos = new_pos
                prev_pos = curr_pos
                continue

            dr_raw = curr_pos - prev_pos
            dr_mic, _ = find_mic(dr_raw, cell=cell, pbc=pbc)
            if np.any(np.abs(dr_mic - dr_raw) > 1e-8):
                new_pos = prev_pos + dr_mic
                img_copy = copy_atoms(out[k])
                img_copy.set_positions(new_pos, apply_constraint=False)
                out[k] = img_copy
                curr_pos = new_pos
            prev_pos = curr_pos
        return out

    def _build_grouped_neb_state(
        self, bands: Sequence[Sequence[Atoms]]
    ) -> tuple[list[Atoms], Any, list[int], list[int]]:
        """Flatten ``bands`` into one grouped ``SimState`` with band ID and role extras."""
        unwrapped_bands = [self._unwrap_periodic_neb_band(band) for band in bands]
        flat_atoms = [img for band in unwrapped_bands for img in band]
        atoms_seq, state = self._prepare_batch_atoms(flat_atoms, always_state=True)
        if state.constraints:
            state.set_constrained_positions(state.positions.clone())
        band_sizes = [len(band) for band in unwrapped_bands]
        band_atoms = [sum(len(img) for img in band) for band in unwrapped_bands]
        band_ids = [b for b, size in enumerate(band_sizes) for _ in range(size)]
        band_roles = [
            -1 if idx == 0 else (1 if idx == size - 1 else 0)
            for size in band_sizes
            for idx in range(size)
        ]
        band_id_t = torch.tensor(band_ids, dtype=torch.long, device=self.device)
        band_role_t = torch.tensor(band_roles, dtype=torch.long, device=self.device)
        state.group_idx = band_id_t.clone()
        state.system_extras["scgo_band_id"] = band_id_t
        state.system_extras["scgo_band_role"] = band_role_t
        return atoms_seq, state, band_sizes, band_atoms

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
        """Execute one ``ts.optimize`` NEB pass and return ``(final_state, band_steps)``."""
        neb_model_cls = _tracked_neb_model_cls()
        neb_model = neb_model_cls(
            self.model,
            n_bands=n_bands,
            spring_constant=spring_constant,
            climb=climb,
        )
        band_caps_t = (
            torch.tensor(list(band_caps), dtype=torch.long, device=self.device)
            if band_caps is not None
            else None
        )

        def _neb_convergence_fn(st: Any, _last_energy: Any = None) -> Any:
            sys_fmax = self._ts.system_wise_max_force(st)
            conv = sys_fmax < float(fmax)
            nonfinite_groups = (
                torch.zeros(st.n_groups, dtype=torch.long, device=st.device).index_add(
                    0, st.group_idx, (~torch.isfinite(sys_fmax)).long()
                )
                > 0
            )
            done = conv | nonfinite_groups[st.group_idx]
            if band_caps_t is not None:
                band_ids = st.system_extras["scgo_band_id"]
                done = done | (neb_model.band_steps[band_ids] >= band_caps_t[band_ids])
            return done

        max_band_atoms = max(band_atoms) if band_atoms else 1
        explicit_atom_cap: int | None = None
        if max_batch_atoms is not None and int(max_batch_atoms) > 0:
            explicit_atom_cap = int(max_batch_atoms)
        if max_concurrent_bands is not None and int(max_concurrent_bands) > 0:
            band_atom_cap = int(max_concurrent_bands) * max_band_atoms
            explicit_atom_cap = (
                band_atom_cap
                if explicit_atom_cap is None
                else min(explicit_atom_cap, band_atom_cap)
            )

        device_type = torch.device(self.device).type
        total_neb_atoms = sum(band_atoms) if band_atoms else max_band_atoms
        probe_cap = min(self._autobatcher_probe_cap(), total_neb_atoms)
        if explicit_atom_cap is not None:
            probe_cap = min(probe_cap, explicit_atom_cap)
        probe_cap = max(probe_cap, max_band_atoms)

        neb_batcher: Any
        if device_type == "cuda" and self.autobatcher is not False:
            cached_scaler: float | None = None
            if (
                self._neb_max_memory_scaler is not None
                and self._neb_scaler_cap_atoms is not None
                and (
                    (
                        explicit_atom_cap is None
                        and self._neb_scaler_cap_atoms >= probe_cap
                    )
                    or self._neb_scaler_cap_atoms == probe_cap
                )
            ):
                cached_scaler = self._neb_max_memory_scaler
            elif self.max_memory_scaler is not None and explicit_atom_cap is None:
                cached_scaler = float(self.max_memory_scaler)
            neb_batcher = self._ts.InFlightAutoBatcher(
                model=neb_model,
                memory_scales_with=cast(Any, self.memory_scales_with),
                cutoff=self.cutoff,
                max_memory_scaler=cached_scaler,
                max_atoms_to_try=probe_cap,
                max_memory_padding=self.max_memory_padding,
            )
        elif explicit_atom_cap is not None:
            neb_batcher = self._ts.InFlightAutoBatcher(
                model=neb_model,
                memory_scales_with="n_atoms",
                cutoff=self.cutoff,
                max_memory_scaler=float(max(explicit_atom_cap, max_band_atoms)),
                max_memory_padding=1.0,
            )
        else:
            neb_batcher = False

        neb_optimizer = (
            self.optimizer
            if self.optimizer
            in {self._ts.Optimizer.fire, self._ts.Optimizer.gradient_descent}
            else self._ts.Optimizer.fire
        )
        run_kw: dict[str, Any] = {}
        if self.init_kwargs and neb_optimizer == self._ts.Optimizer.fire:
            init_kw = {
                k: v
                for k, v in self.init_kwargs.items()
                if k in {"dt_start", "alpha_start"}
            }
            if init_kw:
                run_kw["init_kwargs"] = init_kw
        if self.optimizer_kwargs:
            if neb_optimizer == self.optimizer:
                run_kw.update(self.optimizer_kwargs)
            elif neb_optimizer == self._ts.Optimizer.fire:
                fire_step_keys = {
                    "dt_max",
                    "dt_min",
                    "n_min",
                    "f_inc",
                    "f_dec",
                    "f_alpha",
                    "max_step",
                }
                run_kw.update(
                    {
                        k: v
                        for k, v in self.optimizer_kwargs.items()
                        if k in fire_step_keys
                    }
                )
        sbs = 1
        if (
            band_caps is None
            and self.runner_kwargs
            and "steps_between_swaps" in self.runner_kwargs
        ):
            raw_sbs = max(1, int(self.runner_kwargs["steps_between_swaps"]))
            if int(stage_max_steps) >= raw_sbs and int(stage_max_steps) % raw_sbs == 0:
                sbs = raw_sbs
        run_kw["steps_between_swaps"] = sbs

        def _cache_neb_scaler_from_batcher() -> None:
            if (
                device_type == "cuda"
                and isinstance(neb_batcher, self._ts.InFlightAutoBatcher)
                and neb_batcher.max_memory_scaler is not None
                and (
                    self._neb_scaler_cap_atoms is None
                    or probe_cap >= self._neb_scaler_cap_atoms
                    or (
                        explicit_atom_cap is not None
                        and probe_cap == self._neb_scaler_cap_atoms
                    )
                )
            ):
                self._neb_max_memory_scaler = float(neb_batcher.max_memory_scaler)
                self._neb_scaler_cap_atoms = probe_cap
                self._neb_min_group_scaler = getattr(
                    neb_batcher, "_scgo_min_group_scaler", None
                )

        def _optimize_neb_once() -> Any:
            self._maybe_calibrate_batcher_vram(
                neb_batcher,
                state_in,
                neb_model,
                probe_cap=probe_cap,
            )
            _cache_neb_scaler_from_batcher()
            neb_model.reset_step_tracking()
            return self._ts.optimize(  # type: ignore[call-arg]
                system=state_in,
                model=neb_model,
                optimizer=neb_optimizer,
                convergence_fn=_neb_convergence_fn,
                max_steps=int(stage_max_steps),
                autobatcher=neb_batcher,
                **run_kw,
            )

        try:
            final_state = self._run_with_max_metric_retry(
                "neb",
                _optimize_neb_once,
                max_metric_warning=(
                    "Cached/sticky max_memory_scaler too tight for NEB batch (%s); "
                    "resetting batchers and re-probing GPU memory"
                ),
                batcher_override=neb_batcher,
                probe_cap_override=probe_cap,
            )
        finally:
            self._evict_batcher_cached_states(neb_batcher)

        _cache_neb_scaler_from_batcher()

        steps_taken = [int(v) for v in neb_model.band_steps.detach().cpu().tolist()]
        return final_state, steps_taken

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
        """Optimize a homogeneous stage-mode subset of NEB bands."""
        from torch_sim.workflows.neb import neb_forces  # type: ignore

        atoms_seq, initial_state, band_sizes, band_atoms = (
            self._build_grouped_neb_state(bands)
        )
        n_bands = len(bands)

        if max_steps <= 0:
            sp_results = self._single_point_batch(atoms_seq)
            sp_energies = [float(e) for e, _ in sp_results]
            raw_forces_np = np.vstack([at.arrays["forces"] for _, at in sp_results])
            energy_t = torch.tensor(sp_energies, dtype=self.dtype, device=self.device)
            raw_forces_t = torch.tensor(
                raw_forces_np, dtype=self.dtype, device=self.device
            )
            if initial_state.constraints:
                for con in initial_state.constraints:
                    con.adjust_forces(initial_state, raw_forces_t)
            neb_f = neb_forces(
                initial_state,
                energy_t,
                raw_forces_t,
                spring_constant=spring_constant,
                climb=climb,
            )
            if initial_state.constraints:
                for con in initial_state.constraints:
                    con.adjust_forces(initial_state, neb_f)
            atom_norms = torch.linalg.vector_norm(neb_f, dim=1)
            sys_fmax_t = torch.zeros(
                initial_state.n_systems, dtype=self.dtype, device=self.device
            ).scatter_reduce(
                0,
                initial_state.system_idx,
                atom_norms,
                reduce="amax",
                include_self=True,
            )
            sys_fmax_list = [float(v) for v in sys_fmax_t.detach().cpu().tolist()]
            out_atoms = [at for _, at in sp_results]
            return self._unpack_neb_band_outputs(
                out_atoms=out_atoms,
                atoms_seq=atoms_seq,
                energies=sp_energies,
                sys_fmax_list=sys_fmax_list,
                band_sizes=band_sizes,
                steps_per_band=[0] * n_bands,
                calls_per_band=[1] * n_bands,
                fmax=fmax,
                reattach_metadata=False,
            )

        if not two_stage or max_steps < 2:
            final_state, steps1 = self._run_neb_stage(
                initial_state,
                n_bands=n_bands,
                band_atoms=band_atoms,
                fmax=fmax,
                stage_max_steps=max_steps,
                spring_constant=spring_constant,
                climb=climb,
                band_caps=None,
                max_concurrent_bands=max_concurrent_bands,
                max_batch_atoms=max_batch_atoms,
            )
            calls1 = [s + 1 for s in steps1]
            return self._outputs_from_final_neb_state(
                final_state,
                atoms_seq=atoms_seq,
                band_sizes=band_sizes,
                steps_per_band=steps1,
                calls_per_band=calls1,
                fmax=fmax,
            )

        stage1_cap = (
            max(1, min(200, max_steps // 4))
            if max_steps >= 8
            else max(1, max_steps // 2)
        )
        stage1_fmax = max(float(fmax), 0.30)
        stage1_state, steps1 = self._run_neb_stage(
            initial_state,
            n_bands=n_bands,
            band_atoms=band_atoms,
            fmax=stage1_fmax,
            stage_max_steps=stage1_cap,
            spring_constant=spring_constant,
            climb=False,
            band_caps=None,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
        )
        del initial_state
        calls1 = [s + 1 for s in steps1]
        s1_sys_fmax = [
            float(v)
            for v in self._ts.system_wise_max_force(stage1_state)
            .detach()
            .cpu()
            .tolist()
        ]
        offset = 0
        s1_finite_bands: list[int] = []
        band_sys_ranges: list[tuple[int, int]] = []
        for b, size in enumerate(band_sizes):
            band_sys_ranges.append((offset, offset + size))
            if all(math.isfinite(v) for v in s1_sys_fmax[offset : offset + size]):
                s1_finite_bands.append(b)
            offset += size

        if not s1_finite_bands:
            return self._outputs_from_final_neb_state(
                stage1_state,
                atoms_seq=atoms_seq,
                band_sizes=band_sizes,
                steps_per_band=steps1,
                calls_per_band=calls1,
                fmax=fmax,
            )

        if len(s1_finite_bands) < n_bands:
            # Slice Stage-1 results: preserve failed bands as-is from Stage 1 and
            # continue ONLY surviving finite bands directly into Stage 2 without
            # discarding their Stage-1 progress.
            s1_all_outputs = self._outputs_from_final_neb_state(
                stage1_state,
                atoms_seq=atoms_seq,
                band_sizes=band_sizes,
                steps_per_band=steps1,
                calls_per_band=calls1,
                fmax=fmax,
            )
            s1_atoms_out = stage1_state.to_atoms()
            surviving_bands: list[list[Atoms]] = []
            for b in s1_finite_bands:
                lo, hi = band_sys_ranges[b]
                band_imgs: list[Atoms] = []
                for sys_i in range(lo, hi):
                    src_at = atoms_seq[sys_i]
                    cur_at = copy_atoms(src_at)
                    cur_at.set_positions(
                        s1_atoms_out[sys_i].get_positions(), apply_constraint=False
                    )
                    band_imgs.append(cur_at)
                surviving_bands.append(band_imgs)
            sub_seq, sub_state, sub_sizes, sub_band_atoms = (
                self._build_grouped_neb_state(surviving_bands)
            )
            sub_caps = [max(1, max_steps - steps1[b]) for b in s1_finite_bands]
            sub_final, sub_steps2 = self._run_neb_stage(
                sub_state,
                n_bands=len(s1_finite_bands),
                band_atoms=sub_band_atoms,
                fmax=fmax,
                stage_max_steps=max(sub_caps),
                spring_constant=spring_constant,
                climb=True,
                band_caps=sub_caps,
                max_concurrent_bands=max_concurrent_bands,
                max_batch_atoms=max_batch_atoms,
            )
            sub_total_steps = [
                steps1[b] + s2
                for b, s2 in zip(s1_finite_bands, sub_steps2, strict=True)
            ]
            sub_total_calls = [
                calls1[b] + s2 + 1
                for b, s2 in zip(s1_finite_bands, sub_steps2, strict=True)
            ]
            sub_outputs = self._outputs_from_final_neb_state(
                sub_final,
                atoms_seq=sub_seq,
                band_sizes=sub_sizes,
                steps_per_band=sub_total_steps,
                calls_per_band=sub_total_calls,
                fmax=fmax,
            )
            merged_outputs = list(s1_all_outputs)
            for b, sub_out in zip(s1_finite_bands, sub_outputs, strict=True):
                merged_outputs[b] = sub_out
            return merged_outputs

        stage2_in = self._ts.SimState.from_state(stage1_state)
        del stage1_state
        stage2_caps = [max(1, max_steps - s) for s in steps1]
        final_state, steps2 = self._run_neb_stage(
            stage2_in,
            n_bands=n_bands,
            band_atoms=band_atoms,
            fmax=fmax,
            stage_max_steps=max(stage2_caps),
            spring_constant=spring_constant,
            climb=True,
            band_caps=stage2_caps,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
        )
        total_steps = [s1 + s2 for s1, s2 in zip(steps1, steps2, strict=True)]
        total_calls = [c1 + s2 + 1 for c1, s2 in zip(calls1, steps2, strict=True)]
        return self._outputs_from_final_neb_state(
            final_state,
            atoms_seq=atoms_seq,
            band_sizes=band_sizes,
            steps_per_band=total_steps,
            calls_per_band=total_calls,
            fmax=fmax,
        )

    def _outputs_from_final_neb_state(
        self,
        final_state: Any,
        *,
        atoms_seq: Sequence[Atoms],
        band_sizes: Sequence[int],
        steps_per_band: Sequence[int],
        calls_per_band: Sequence[int],
        fmax: float,
    ) -> list[NebBandRelaxOutput]:
        """Extract per-band ASE ``Atoms``, true PES energies, and NEB convergence."""
        energies_t = getattr(final_state, "energy", None)
        if energies_t is None:
            raise SCGORuntimeError(
                "TorchSim NEB optimize did not return energy information"
            )
        energies = [
            float(val) for val in energies_t.detach().cpu().reshape(-1).tolist()
        ]
        out_atoms = final_state.to_atoms()
        if len(out_atoms) != len(atoms_seq) or len(energies) != len(atoms_seq):
            raise SCGORuntimeError(
                "TorchSim NEB returned mismatched counts for atoms and energies"
            )
        sys_fmax_list = [
            float(val)
            for val in self._ts.system_wise_max_force(final_state)
            .detach()
            .cpu()
            .reshape(-1)
            .tolist()
        ]
        return self._unpack_neb_band_outputs(
            out_atoms=out_atoms,
            atoms_seq=atoms_seq,
            energies=energies,
            sys_fmax_list=sys_fmax_list,
            band_sizes=band_sizes,
            steps_per_band=steps_per_band,
            calls_per_band=calls_per_band,
            fmax=fmax,
            reattach_metadata=True,
        )

    @staticmethod
    def _unpack_neb_band_outputs(
        *,
        out_atoms: Sequence[Atoms],
        atoms_seq: Sequence[Atoms],
        energies: Sequence[float],
        sys_fmax_list: Sequence[float],
        band_sizes: Sequence[int],
        steps_per_band: Sequence[int],
        calls_per_band: Sequence[int],
        fmax: float,
        reattach_metadata: bool,
    ) -> list[NebBandRelaxOutput]:
        """Slice flat image lists into :class:`NebBandRelaxOutput` records."""
        band_outputs: list[NebBandRelaxOutput] = []
        offset = 0
        for b, size in enumerate(band_sizes):
            band_imgs: list[Atoms] = []
            band_e: list[float] = []
            for sys_i in range(offset, offset + size):
                img_out = out_atoms[sys_i]
                energy = float(energies[sys_i])
                if reattach_metadata:
                    _finalize_torchsim_atoms(
                        img_out,
                        atoms_seq[sys_i],
                        energy,
                        reattach_metadata=True,
                    )
                    img_out.calc = SinglePointCalculator(img_out, energy=energy)
                band_imgs.append(img_out)
                band_e.append(energy)
            band_sys_fmax = sys_fmax_list[offset : offset + size]
            offset += size
            steps_b = int(steps_per_band[b])
            calls_b = int(calls_per_band[b])
            non_finite = [v for v in band_sys_fmax if not math.isfinite(v)]
            if non_finite:
                bad_val = non_finite[0]
                band_outputs.append(
                    NebBandRelaxOutput(
                        images=band_imgs,
                        energies=band_e,
                        converged=False,
                        final_fmax=bad_val,
                        steps_taken=steps_b,
                        force_calls=calls_b,
                        failed=True,
                        error=(
                            f"NEB forces are non-finite (fmax={bad_val!r}); "
                            "refusing saddle finalization"
                        ),
                    )
                )
            else:
                band_fmax = float(max(band_sys_fmax)) if band_sys_fmax else 0.0
                converged = band_fmax < float(fmax)
                err = (
                    None
                    if converged
                    else (
                        f"NEB did not converge after {steps_b} steps "
                        f"(final_fmax={band_fmax:.6f}, fmax={float(fmax):.6f})"
                    )
                )
                band_outputs.append(
                    NebBandRelaxOutput(
                        images=band_imgs,
                        energies=band_e,
                        converged=converged,
                        final_fmax=band_fmax,
                        steps_taken=steps_b,
                        force_calls=calls_b,
                        failed=False,
                        error=err,
                    )
                )
        return band_outputs

    def _uses_metatomic_model(self) -> bool:
        if canonical_model_kind(self.model_kind or "mace") == "upet":
            return True
        return self.model is not None and (
            type(self._base_submodel()).__name__ == "MetatomicModel"
        )

    def _uses_fairchem_model(self) -> bool:
        if canonical_model_kind(self.model_kind or "mace") == "fairchem":
            return True
        return self.model is not None and (
            type(self._base_submodel()).__name__ == "FairChemModel"
        )

    def _build_fairchem_charge_spin_extras(
        self, atoms_seq: Sequence[Atoms]
    ) -> tuple[Any, Any] | None:
        """Return ``(charge, spin)`` tensors for FairChem ``SimState.system_extras``.

        ``torch_sim.initialize_state`` ignores ``atoms.info['charge']`` /
        ``atoms.info['spin']``, and ``FairChemModel`` falls back to ``spin=0``
        even for ``task_name='omol'`` where ``FAIRChemCalculator`` defaults spin
        multiplicity to ``1`` (singlet). Populate ``system_extras`` whenever
        ``task_name == 'omol'`` or any input carries ``charge`` / ``spin``.
        """
        if not atoms_seq or not self._uses_fairchem_model():
            return None
        task_raw = getattr(self.model, "task_name", None) or self.fairchem_task_name
        task_str = str(getattr(task_raw, "value", task_raw) or "").strip().lower()
        has_explicit = any("charge" in at.info or "spin" in at.info for at in atoms_seq)
        if task_str != "omol" and not has_explicit:
            return None
        default_spin = 1 if task_str == "omol" else 0
        charges = torch.tensor(
            [int(at.info.get("charge", 0)) for at in atoms_seq],
            dtype=torch.long,
            device=self.device,
        )
        spins = torch.tensor(
            [int(at.info.get("spin", default_spin)) for at in atoms_seq],
            dtype=torch.long,
            device=self.device,
        )
        return charges, spins

    def _sync_device_dtype_from_model(self) -> None:
        """Align SimState device/dtype with the loaded TorchSim model.

        MetatomicModel (UPET) chooses dtype from model capabilities and moves
        weights to ``device``. Mismatched SimState dtypes raise in
        ``MetatomicModel.forward``; syncing here keeps batched GPU relaxations
        on the model device with autobatching.
        """
        model_device = getattr(self.model, "device", None)
        if model_device is not None:
            self.device = model_device
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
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
        """Treat the relaxer as a singleton under ``deepcopy``.

        ``TorchSimBatchRelaxer`` holds a live PyTorch model and caches that are
        not safely picklable (modules, CUDA tensors, runner kwargs with module
        references). Callers typically deepcopy parameter dicts containing the
        relaxer for bookkeeping — short-circuiting to ``self`` gives them a
        usable reference without attempting to clone the model.
        """
        memo[id(self)] = self
        return self
