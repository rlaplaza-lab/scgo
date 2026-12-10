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
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths

from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    DispersionXC,
    _torch_dtype,
    resolve_relaxer_dispersion_xc,
    wrap_model_with_r2scan_d3,
)
from scgo.calculators.torch_device import resolve_torch_device
from scgo.calculators.torchsim_params import (
    build_torchsim_params,
    canonical_model_kind,
)
from scgo.constants import DEFAULT_UPET_VERSION
from scgo.exceptions import (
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

__all__ = [
    "TorchSimBatchRelaxer",
    "build_torchsim_fixatoms_from_ase_batch",
    "build_torchsim_relaxer",
    "collect_ase_fixatoms_indices",
]


#: Constraint type names already reported as dropped (warn once per process).
_WARNED_DROPPED_CONSTRAINTS: set[str] = set()


def _warn_dropped_ase_constraints(names: Sequence[str]) -> None:
    """Warn once per process for each ASE constraint type TorchSim cannot map."""
    new = sorted({name for name in names if name not in _WARNED_DROPPED_CONSTRAINTS})
    if not new:
        return
    _WARNED_DROPPED_CONSTRAINTS.update(new)
    logger.warning(
        "Ignoring ASE constraint(s) that TorchSim cannot represent: %s. "
        "Only FixAtoms and FixBondLengths are mapped to TorchSim; these "
        "constraints are NOT enforced during batched relaxation.",
        ", ".join(new),
    )


def collect_ase_fixatoms_indices(atoms: Atoms) -> list[int]:
    """Return sorted unique indices fixed by ASE :class:`ase.constraints.FixAtoms`.

    Negative indices (ASE allows ``FixAtoms(indices=[-1])``) are normalized to
    their positive equivalents so that batching them into global TorchSim
    indices cannot freeze the wrong atom.

    Other ASE constraint types cannot be represented in TorchSim today; they are
    dropped with a once-per-process warning listing the constraint type names.
    """
    n_atoms = len(atoms)
    if n_atoms == 0:
        if any(isinstance(c, ASEFixAtoms) for c in atoms.constraints):
            logger.warning("Ignoring FixAtoms on an empty Atoms object")
        return []

    out: list[int] = []
    dropped: list[str] = []
    for c in atoms.constraints:
        if isinstance(c, ASEFixBondLengths):
            # FixBondLengths is mapped to a TorchSim bond-length constraint by
            # build_torchsim_fixbondlengths_from_ase_batch, so it is supported.
            continue
        if not isinstance(c, ASEFixAtoms):
            dropped.append(type(c).__name__)
            continue
        out.extend(int(i) % n_atoms for i in c.index)
    if dropped:
        _warn_dropped_ase_constraints(dropped)
    return sorted(set(out))


def _patch_torchsim_model_detach_outputs(model: Any) -> None:
    """Detach ``forward`` outputs unless ``retain_graph`` is set (ModelInterface).

    TorchSim 0.6.2 detaches states in ``_chunked_apply`` before the autobatcher
    split (#590), but ``InFlightAutoBatcher.next_batch`` still ``pop``/splits
    *before* detaching completed states. Graph-carrying forces plus ``FixAtoms``
    then raise ``SplitWithSizesBackward0`` inplace. Honoring the documented
    contract (detached outputs unless ``retain_graph``) keeps later FIRE swaps
    safe without changing constraint implementations.
    """
    if getattr(model, "_scgo_detach_outputs_patch", False):
        return
    orig_forward = getattr(model, "forward", None)
    if not callable(orig_forward):
        return

    @functools.wraps(orig_forward)
    def forward(state: Any, **kwargs: Any) -> Any:
        out = orig_forward(state, **kwargs)
        if getattr(model, "retain_graph", False):
            return out
        if not isinstance(out, dict) or torch is None:
            return out
        return {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in out.items()
        }

    model.forward = forward
    model._scgo_detach_outputs_patch = True


_TORCHSIM_WARNINGS_REGISTERED = False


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
    _TORCHSIM_WARNINGS_REGISTERED = True


def _apply_torchsim_workarounds(model: Any | None = None) -> None:
    """Apply process-global TorchSim warning filters and model output detach."""
    _register_torchsim_warning_filters()
    if model is not None:
        _patch_torchsim_model_detach_outputs(model)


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

    _apply_torchsim_workarounds()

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


def _prepare_atoms_for_metatomic_torchsim(atoms: Atoms) -> Atoms:
    """Return a copy safe for metatomic/vesin when PBC is disabled.

    Metatomic neighbor lists require zero cell vectors along non-periodic
    directions (gas-phase clusters still use a finite ASE box for spacing). For
    partially-periodic systems (e.g. surface slabs with ``pbc=(True, True,
    False)``) only the **lattice vector** (row) of each non-periodic axis must be
    zeroed; the *components* of the periodic directions (columns) are left
    untouched. This matters for rotated slabs or ``surface_normal_axis`` 0/1,
    where a periodic direction carries a non-zero component along the non-periodic
    axis (and vice versa). Zeroing the column as well would corrupt the periodic
    lattice vector.

    The geometry itself lives in the atom positions, so zeroing a non-periodic
    cell vector does not change the physics — it only satisfies the stricter
    validation introduced in metatomic 0.4.1+ (newer than this code was
    originally written against). The original ``reference`` cell is restored onto
    the relaxed structure by :func:`_restore_ase_cell_from_reference`, so this
    mutation only affects the intermediate TorchSim state. Inversions of the
    3x3 (MIC) must complete missing vectors the way ASE ``find_mic`` does
    (``complete_cell``), not invert the singular tensor.
    """
    prepared = atoms.copy()
    if not any(prepared.pbc):
        prepared.cell[:] = 0.0
        return prepared
    cell = prepared.cell.copy()
    for axis in range(3):
        if not prepared.pbc[axis]:
            cell[axis, :] = 0.0
    prepared.cell[:] = cell
    return prepared


def _finalize_torchsim_atoms(
    out: Atoms,
    reference: Atoms,
    energy: float,
    *,
    forces: np.ndarray | None = None,
    relaxation_steps: int | None = None,
    reattach_metadata: bool = False,
    restore_metatomic_cell: bool = False,
) -> Atoms:
    """Apply shared static/optimize result finalization to one Atoms object."""
    if restore_metatomic_cell:
        _restore_ase_cell_from_reference(out, reference)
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


def _restore_ase_cell_from_reference(relaxed: Atoms, reference: Atoms) -> None:
    """Restore SCGO storage cell/PBC after a metatomic TorchSim relaxation."""
    relaxed.cell = reference.cell.copy()
    relaxed.pbc = reference.pbc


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

    from scgo.calculators.upet_helpers import disable_metatomic_nvalchemiops

    # nvalchemiops CUDA NL can fail for non-cubic gas-phase cells (float max_neighbors
    # in metatomic-torchsim); vesin handles these systems reliably.
    disable_metatomic_nvalchemiops()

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
            keep :class:`TorchSimBatchRelaxer`'s default (``torch.float32``).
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
        base.update(_filter_torchsim_params(torchsim_params))
    return TorchSimBatchRelaxer(**base)


def _filter_torchsim_params(torchsim_params: dict[str, Any] | None) -> dict[str, Any]:
    """Drop unknown ``torchsim_params`` keys (stale probe/geometry knobs) with a warning.

    Builds the keep-set from the :class:`TorchSimBatchRelaxer` dataclass fields so
    it stays correct as fields change. Unknown keys (e.g. the removed
    ``probe_atoms`` / ``geometry_tag``) are dropped rather than raising, since
    callers may carry stale presets.
    """
    if not torchsim_params:
        return {}
    known_fields = {f.name for f in dataclasses.fields(TorchSimBatchRelaxer)}
    filtered: dict[str, Any] = {}
    for key, value in torchsim_params.items():
        if key in known_fields:
            filtered[key] = value
        else:
            warnings.warn(
                f"Ignoring unknown torchsim_params key {key!r}; it is not a "
                f"TorchSimBatchRelaxer field and has been dropped.",
                DeprecationWarning,
                stacklevel=2,
            )
    return filtered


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
        dtype: Torch dtype. Defaults to ``torch.float32`` (matching presets and
            the TS path). Pass ``torch.float64`` for ASE MACE wrapper parity.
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
            when estimating peak GPU memory (default: ``1.05``).
        expected_max_atoms: Optional atom count (e.g.
            ``cluster_size * population_size``) used to cap the native
            autobatcher's GPU probe via ``max_atoms_to_try`` (see
            :class:`torch_sim.InFlightAutoBatcher`). Without this cap, the probe
            can geometrically climb to its 500k-atom default and OOM small GPUs.
            Recommended for GA/BH/TS campaigns with known population sizes.
        max_atoms_to_try: Explicit override for the autobatcher's probe cap.
            Defaults to ``expected_max_atoms`` when that is set; otherwise SCGO
            caps the probe at 50,000 atoms (tighter than torch-sim's 500,000
            default). Always pass a tight value on GPUs with limited memory.
        cutoff: Neighbor cutoff (Å). Only forwarded to the batchers when
            ``memory_scales_with == "n_edges"``; for the default
            ``"n_atoms_x_density"`` metric it must NOT be passed (torch-sim
            0.6.x raises ``TypeError``). Safe to overestimate when ``n_edges``
            is enabled.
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
    """

    device: object | None = None
    dtype: object | None = None
    model: object | None = None
    model_kind: str = "mace"  # "mace", "fairchem", or "upet"
    mace_model_name: str = MATPES_R2SCAN_MODEL
    fairchem_model_name: str | None = None
    fairchem_task_name: str | None = None
    upet_model_name: str | None = None
    upet_version: str | None = DEFAULT_UPET_VERSION
    upet_checkpoint_path: str | None = None
    upet_non_conservative: bool = False
    optimizer_name: str = "fire"
    force_tol: float | None = 0.05
    max_steps: int | None = 100
    # Autobatching: None -> enabled on CUDA only (CPU/MPS cannot probe CUDA memory).
    autobatcher: bool | None = None
    memory_scales_with: str = "n_atoms_x_density"
    max_memory_scaler: float | None = None
    max_memory_padding: float = 1.05
    expected_max_atoms: int | None = (
        None  # Probe memory upfront with this atom count (cluster_size * pop_size)
    )
    # Hard cap on the native InFlightAutoBatcher / BinningAutoBatcher GPU probe.
    # None -> fall back to expected_max_atoms (if set) or 50,000.
    max_atoms_to_try: int | None = None
    # Only forwarded to the batchers when memory_scales_with == "n_edges";
    # ignored (and must not be passed) for the default "n_atoms_x_density" metric.
    cutoff: float = 6.0
    init_kwargs: dict | None = None
    optimizer_kwargs: dict | None = None  # forwarded as **optimizer_kwargs to step-fn
    runner_kwargs: dict | None = None
    seed: int | None = None
    dispersion_xc: DispersionXC = DISPERSION_UNSET
    target_point_group: str | None = None
    symmetry_tol: float = 1e-3

    def __post_init__(self) -> None:
        # Lazy import: only require TorchSim when actually instantiating the relaxer.
        import torch_sim as ts  # type: ignore

        self._ts = ts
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
        _apply_torchsim_workarounds(self.model)
        if self.dispersion_xc is not None:
            self.model = wrap_model_with_r2scan_d3(self.model)
            _apply_torchsim_workarounds(self.model)

        device_type = torch.device(self.device).type
        self.last_batch_relax_steps: list[int] = []
        self._runner_kwargs = dict(self.runner_kwargs or {})

        if "autobatcher" not in self._runner_kwargs:
            # Native batchers probe CUDA memory; CPU raises and MPS is not CUDA.
            use_in_flight = device_type == "cuda" and self.autobatcher is not False
            if use_in_flight:
                cap = self._autobatcher_probe_cap()
                kw: dict[str, Any] = {
                    "model": self.model,
                    "memory_scales_with": self.memory_scales_with,
                    "max_memory_scaler": self.max_memory_scaler,  # None -> estimate on first use
                    "max_atoms_to_try": cap,
                    "max_memory_padding": self.max_memory_padding,
                }
                if self.memory_scales_with == "n_edges":
                    kw["cutoff"] = self.cutoff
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
        if self.force_tol is not None and "convergence_fn" not in self._runner_kwargs:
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
            list(atoms_list), steps=steps, same_batch_retry=True
        )

    def _relax_batch_recovering(
        self,
        atoms_list: list[Atoms],
        *,
        steps: int | None,
        same_batch_retry: bool,
    ) -> list[tuple[float, Atoms]]:
        """Relax ``atoms_list``, releasing GPU caches once if the device is full.

        Warp's neighbor-list pool and PyTorch's cache share the card. A long
        run can leave PyTorch holding nearly all of it, so the next pool
        allocation fails even when it only needs the inverse cells of a few
        systems. Dropping the cache and retrying the same batch recovers that
        case. A batch that still does not fit is split in half.
        """
        try:
            return self._relax_batch_once(atoms_list, steps=steps)
        except (MemoryError, RuntimeError) as exc:
            if not is_cuda_oom_error(exc):
                raise
            report = release_gpu_memory(logger=logger)
            if same_batch_retry:
                logger.warning(
                    "TorchSim batch of %d structures ran out of GPU memory (%s). "
                    "%s. Retrying the same batch.",
                    len(atoms_list),
                    exc,
                    report,
                )
                return self._relax_batch_recovering(
                    atoms_list, steps=steps, same_batch_retry=False
                )
            if len(atoms_list) == 1:
                raise SCGORuntimeError(
                    "TorchSim ran out of GPU memory while relaxing one structure "
                    f"({exc}). {report}."
                ) from exc
            mid = len(atoms_list) // 2
            logger.warning(
                "TorchSim batch of %d structures still does not fit after "
                "releasing GPU caches (%s). %s. Retrying as %d and %d.",
                len(atoms_list),
                exc,
                report,
                mid,
                len(atoms_list) - mid,
            )
            left = self._relax_batch_recovering(
                atoms_list[:mid], steps=steps, same_batch_retry=True
            )
            left_steps = list(getattr(self, "last_batch_relax_steps", []))
            right = self._relax_batch_recovering(
                atoms_list[mid:], steps=steps, same_batch_retry=True
            )
            right_steps = list(getattr(self, "last_batch_relax_steps", []))
            self.last_batch_relax_steps = left_steps + right_steps
            return left + right

    def _prepare_batch_atoms(
        self, atoms_list: Sequence[Atoms]
    ) -> tuple[list[Atoms], list[Atoms], object]:
        """Prepare ASE atoms for TorchSim (metatomic cell + optional FixAtoms).

        Returns:
            ``(atoms_seq, reference_atoms, system_in)`` where ``system_in`` is either
            the ASE list or a ``SimState`` with TorchSim ``FixAtoms`` attached.
        """
        atoms_seq = list(atoms_list)
        reference_atoms = list(atoms_list)
        if self._uses_metatomic_model():
            atoms_seq = [
                _prepare_atoms_for_metatomic_torchsim(atoms) for atoms in atoms_seq
            ]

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
        ts_pg = build_torchsim_point_group_from_ase_batch(
            atoms_seq,
            self.target_point_group,
            tol=float(self.symmetry_tol),
            device=dev,
        )
        batch_constraints: list[Any] = [
            c for c in (ts_fix, ts_bond, ts_pg) if c is not None
        ]
        fairchem_extras = self._build_fairchem_charge_spin_extras(atoms_seq)
        system_in: Any
        if batch_constraints or fairchem_extras is not None:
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
        return atoms_seq, reference_atoms, system_in

    def _results_from_static_props(
        self,
        props: Sequence[dict[str, Any]],
        *,
        atoms_seq: Sequence[Atoms],
        reference_atoms: Sequence[Atoms],
    ) -> list[tuple[float, Atoms]]:
        """Map ``ts.static`` property dicts onto ASE ``(energy, atoms)`` results."""
        if len(props) != len(reference_atoms):
            raise SCGORuntimeError(
                "TorchSim static returned mismatched counts for atoms and energies"
            )

        self.last_batch_relax_steps = [0] * len(reference_atoms)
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
                reference_atoms[idx],
                energy,
                forces=forces,
                relaxation_steps=0,
                restore_metatomic_cell=self._uses_metatomic_model(),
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
        atoms_seq, reference_atoms, system_in = self._prepare_batch_atoms(atoms_list)
        logger.debug("Running TorchSim single-point evaluation via static()")
        # Persistent BinningAutoBatcher when native batching was enabled; else False.
        static_batcher = getattr(self, "_static_batcher", None)
        static_arg = static_batcher if static_batcher is not None else False

        def _static_once():
            return self._ts.static(  # type: ignore[call-arg]
                system=system_in,
                model=self.model,
                autobatcher=static_arg,
            )

        props = self._run_with_max_metric_retry(
            "single-point",
            _static_once,
            max_metric_warning=(
                "Cached/sticky max_memory_scaler too tight for this single-point "
                "batch (%s); resetting batchers and re-probing GPU memory"
            ),
        )
        return self._results_from_static_props(
            props, atoms_seq=atoms_seq, reference_atoms=reference_atoms
        )

    def _run_with_max_metric_retry(
        self,
        kind: str,
        fn: Any,
        *,
        max_metric_warning: str,
    ) -> Any:
        """Run ``fn``; on sticky max_metric, release GPU memory and reprobe once.

        A device OOM is not handled here. ``_relax_batch_recovering`` classifies
        it once, releases memory once, and retries or splits the batch.
        """
        try:
            return self._call_torchsim_quiet(kind, fn)
        except ValueError as exc:
            if not self._is_max_metric_value_error(exc):
                raise
            logger.warning(max_metric_warning, exc)
            self._reset_and_reprobe()
            return self._call_torchsim_quiet(kind, fn)

    @staticmethod
    def _is_max_metric_value_error(exc: BaseException) -> bool:
        """True for torch-sim's sticky-scaler overflow (``"max_metric"`` ValueError)."""
        return isinstance(exc, ValueError) and "max_metric" in str(exc)

    def _autobatcher_probe_cap(self) -> int:
        """Atom count cap passed to the native InFlight/Binning probe."""
        return int(self.max_atoms_to_try or self.expected_max_atoms or 50_000)

    def _call_torchsim_quiet(self, kind: str, fn: Any) -> Any:
        """Run ``fn`` while suppressing torch-sim Model Memory Estimation prints.

        Emits one INFO summary the first time the corresponding native batcher
        gains a ``max_memory_scaler``. Captured probe lines are re-logged at DEBUG.
        """
        captured: list[str] = []
        with suppress_matching_stdout(_MODEL_MEMORY_ESTIMATION, captured=captured):
            result = fn()
        self._maybe_announce_autobatcher(kind, captured)
        drain_inductor_filelock_summary(logger)
        return result

    def _announced_kinds(self) -> set[str]:
        """Return per-instance set of announced autobatcher kinds (stub-safe)."""
        try:
            return self._announced_autobatcher_kinds
        except AttributeError:
            self._announced_autobatcher_kinds = set()
            return self._announced_autobatcher_kinds

    def _maybe_announce_autobatcher(self, kind: str, captured: list[str]) -> None:
        """Log a one-line autobatcher summary once per kind/scaler generation."""
        if captured and logger.isEnabledFor(logging.DEBUG):
            for line in captured:
                logger.debug("%s", line.rstrip("\n"))

        batcher_attr = "_optimize_batcher" if kind == "relax" else "_static_batcher"
        batcher = getattr(self, batcher_attr, None)
        if batcher is None:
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
            self._autobatcher_probe_cap(),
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
        for batcher_attr in ("_optimize_batcher", "_static_batcher"):
            batcher = getattr(self, batcher_attr, None)
            if batcher is not None:
                batcher.max_memory_scaler = None
        self._announced_kinds().clear()
        release_gpu_memory(logger=logger)

    def _relax_batch_once(
        self,
        atoms_list: Sequence[Atoms],
        *,
        steps: int | None,
    ) -> list[tuple[float, Atoms]]:
        runner_kwargs = self._runner_kwargs.copy()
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

        _, reference_atoms, system_in = self._prepare_batch_atoms(atoms_list)

        def _optimize_once():
            return self._ts.optimize(  # type: ignore[call-arg]
                system=system_in,
                model=self.model,
                optimizer=self.optimizer,
                **runner_kwargs,
            )

        state = self._run_with_max_metric_retry(
            "relax",
            _optimize_once,
            max_metric_warning=(
                "Cached/sticky max_memory_scaler too tight for this batch (%s); "
                "resetting batchers and re-probing GPU memory"
            ),
        )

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
                reference_atoms[idx],
                energy,
                forces=forces_list[idx] if forces_list is not None else None,
                relaxation_steps=batch_steps,
                reattach_metadata=True,
                restore_metatomic_cell=self._uses_metatomic_model(),
            )
            results.append((energy, relaxed))
        return results

    def _uses_metatomic_model(self) -> bool:
        return canonical_model_kind(self.model_kind or "mace") == "upet"

    def _uses_fairchem_model(self) -> bool:
        return canonical_model_kind(self.model_kind or "mace") == "fairchem"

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
