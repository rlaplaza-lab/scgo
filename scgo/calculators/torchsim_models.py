"""TorchSim model classification, default loaders, wrappers, and analytical Hessians."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from ase import Atoms

from scgo.calculators.dispersion import (
    MATPES_R2SCAN_MODEL,
    add_r2scan_d3_hessian,
    is_r2scan_d3_model,
)
from scgo.calculators.inner_calculator import evaluate_analytical_hessian
from scgo.calculators.torch_device import (
    devices_equivalent,
    resolve_torch_dtype,
    torch,
)
from scgo.calculators.torchsim_params import canonical_model_kind
from scgo.constants import DEFAULT_UMA_MODEL, DEFAULT_UPET_VERSION
from scgo.exceptions import SCGOValidationError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)


def is_model_sequence(submodels: Any) -> bool:
    """Return True if ``submodels`` is a list, tuple, or ``torch.nn.ModuleList``."""
    return isinstance(submodels, (list, tuple)) or (
        torch is not None and isinstance(submodels, torch.nn.ModuleList)
    )


_MAX_SUM_MODEL_DEPTH: int = 8
_SUM_MODEL_CLS_UNSET = object()
_SUM_MODEL_CLS: Any = _SUM_MODEL_CLS_UNSET


def _get_sum_model_cls() -> type[Any] | None:
    global _SUM_MODEL_CLS
    if _SUM_MODEL_CLS is _SUM_MODEL_CLS_UNSET:
        try:
            from torch_sim.models.interface import SumModel
        except ImportError:
            _SUM_MODEL_CLS = None
        else:
            _SUM_MODEL_CLS = SumModel
    return _SUM_MODEL_CLS


def _is_parallel_sum_model(obj: Any) -> bool:
    """Return True only for exact ``torch_sim.models.interface.SumModel`` instances.

    Excludes ``SerialSumModel`` (a ``SumModel`` subclass with sequential
    model-extra coupling) and arbitrary containers that expose a ``.models``
    attribute (e.g. ensembles or weighted wrappers).
    """
    if type(obj).__name__ != "SumModel":
        return False
    sum_cls = _get_sum_model_cls()
    return sum_cls is not None and type(obj) is sum_cls


def _walk_sum_model(model: Any) -> tuple[Any, list[Any]]:
    """Unwrap nested parallel ``SumModel`` wrappers into ``(base_model, extra_submodels)``."""
    seen: set[int] = set()

    def _flatten(obj: Any, depth: int) -> list[Any]:
        if (
            obj is not None
            and id(obj) not in seen
            and depth < _MAX_SUM_MODEL_DEPTH
            and _is_parallel_sum_model(obj)
        ):
            seen.add(id(obj))
            subs = getattr(obj, "models", None)
            if subs is not None and is_model_sequence(subs) and len(subs) > 0:
                out: list[Any] = []
                for sub in subs:
                    out.extend(_flatten(sub, depth + 1))
                return out
        return [obj]

    leaves = _flatten(model, 0)
    return leaves[0], leaves[1:]


def unwrap_torchsim_base_model(model: Any) -> Any:
    """Return the primary model, unwrapping ``SumModel`` wrappers."""
    return _walk_sum_model(model)[0]


def iter_extra_sum_submodels(model: Any) -> list[Any]:
    """Return any extra submodels (index >= 1) nested inside ``SumModel`` wrappers."""
    return _walk_sum_model(model)[1]


def classify_torchsim_model(model: Any) -> str | None:
    """Classify a TorchSim model as ``'mace'``, ``'fairchem'``, ``'upet'``, or ``None``."""
    if model is None:
        return None
    base = unwrap_torchsim_base_model(model)
    mro_names = {c.__name__ for c in type(base).__mro__}
    if "MetatomicModel" in mro_names:
        return "upet"
    if "FairChemModel" in mro_names or "_BorrowedFairChemModel" in mro_names:
        return "fairchem"
    if "MaceModel" in mro_names:
        return "mace"
    return None


def load_default_mace_model(
    *,
    device: Any,
    dtype: Any,
    mace_model_name: str = MATPES_R2SCAN_MODEL,
    compute_forces: bool = True,
    compute_stress: bool = False,
) -> Any:
    """Create a TorchSim MACE model given a canonical model identifier."""
    from scgo.calculators.mace_helpers import (
        MaceUrls,
        torch_load_weights_only_false,
    )

    model_selector = MaceUrls.resolve(mace_model_name)
    with torch_load_weights_only_false():
        from mace.calculators import mace_mp  # type: ignore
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


def ensure_torchsim_mace_wrapper(
    model: object, device: object, dtype: object
) -> object | None:
    """Wrap a raw ASE/MACE ``ScaleShiftMACE`` for :func:`torch_sim.optimize`.

    Deep-copies the live ASE calculator module so ``MaceModel`` does not cast
    or move the caller's calculator in place; returns ``None`` if copying fails
    and the live module does not already match ``device`` and ``dtype``.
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
        target_dtype = (
            resolve_torch_dtype(dtype, label="TorchSim") if dtype is not None else None
        )
        if (
            device is None
            or target_dtype is None
            or not _module_is_on_device_and_dtype(model, device, target_dtype)
        ):
            logger.warning(
                "Could not deep-copy the live MACE module before wrapping it for "
                "TorchSim (%s), and live module does not match target device=%s, "
                "dtype=%s; reloading cleanly instead of mutating the ASE "
                "calculator in place.",
                exc,
                device,
                target_dtype,
            )
            return None
        logger.warning(
            "Could not deep-copy the live MACE module before wrapping it for "
            "TorchSim (%s); sharing the live module at matching device=%s, dtype=%s.",
            exc,
            device,
            target_dtype,
        )
        model_for_wrapper = model

    return MaceModel(  # type: ignore[abstract]
        model=model_for_wrapper,
        device=device,
        dtype=dtype,
        compute_forces=True,
        compute_stress=False,
    )


def load_default_fairchem_model(
    *,
    device: Any,
    dtype: Any,
    fairchem_model_name: str,
    fairchem_task_name: str | None,
    compute_stress: bool = False,
) -> Any:
    """Create a TorchSim FairChem model for UMA checkpoints."""
    from torch_sim.models.fairchem import FairChemModel  # type: ignore

    return FairChemModel(
        model=fairchem_model_name,
        task_name=fairchem_task_name,
        device=device,
        dtype=dtype,
        compute_stress=compute_stress,
    )


_VALID_UPET_SIZES: frozenset[str] = frozenset({"xs", "s", "m", "l", "xl"})


def parse_upet_model_and_size(model_name: str) -> tuple[str, str]:
    """Split a UPET model id (e.g. ``pet-mad-s``) into base model and size."""
    if "-" not in model_name:
        raise SCGOValidationError(
            f"Invalid UPET model_name {model_name!r}; expected form 'pet-mad-s'."
        )
    model, size = model_name.rsplit("-", 1)
    size_norm = size.lower()
    if not model.strip() or size_norm not in _VALID_UPET_SIZES:
        raise SCGOValidationError(
            f"Invalid UPET model_name {model_name!r}; expected '<model>-<size>' with "
            f"size in {sorted(_VALID_UPET_SIZES)} (e.g. 'pet-mad-s')."
        )
    return model, size_norm


def load_default_upet_model(
    *,
    device: Any,
    upet_model_name: str,
    upet_version: str | None,
    upet_checkpoint_path: str | None = None,
    upet_non_conservative: bool = False,
    compute_stress: bool = False,
) -> Any:
    """Create a TorchSim MetatomicModel for UPET checkpoints."""
    from metatomic_torchsim import MetatomicModel  # type: ignore
    from upet import get_upet

    from scgo.calculators.upet_helpers import ensure_metatomic_torchsim_compat

    ensure_metatomic_torchsim_compat()

    if upet_checkpoint_path:
        atomistic = get_upet(checkpoint_path=upet_checkpoint_path)
    else:
        model, size = parse_upet_model_and_size(upet_model_name)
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


def resolve_default_model(relaxer: Any) -> object:
    """Load a TorchSim model for ``relaxer.model_kind`` aliases."""
    mk = canonical_model_kind(str(relaxer.model_kind or "mace"))
    if mk == "mace":
        return load_default_mace_model(
            device=relaxer.device,
            dtype=relaxer.dtype,
            mace_model_name=relaxer.mace_model_name,
        )
    if mk == "fairchem":
        if not relaxer.fairchem_model_name:
            raise SCGOValidationError(
                "TorchSimBatchRelaxer(model_kind='fairchem') requires fairchem_model_name"
            )
        from scgo.calculators.uma_helpers import validate_uma_task

        validate_uma_task(str(relaxer.fairchem_model_name), relaxer.fairchem_task_name)
        return load_default_fairchem_model(
            device=relaxer.device,
            dtype=relaxer.dtype,
            fairchem_model_name=str(relaxer.fairchem_model_name),
            fairchem_task_name=relaxer.fairchem_task_name,
        )
    if mk == "upet":
        if not relaxer.upet_model_name and not relaxer.upet_checkpoint_path:
            raise SCGOValidationError(
                "TorchSimBatchRelaxer(model_kind='upet') requires "
                "upet_model_name or upet_checkpoint_path"
            )
        return load_default_upet_model(
            device=relaxer.device,
            upet_model_name=str(relaxer.upet_model_name or ""),
            upet_version=relaxer.upet_version,
            upet_checkpoint_path=relaxer.upet_checkpoint_path,
            upet_non_conservative=relaxer.upet_non_conservative,
        )
    raise SCGOValidationError(
        f"Unknown model_kind {relaxer.model_kind!r}; "
        "expected 'mace', 'fairchem', or 'upet'"
    )


def _module_is_on_device_and_dtype(module: Any, device: Any, dtype: Any) -> bool:
    """True when ``module`` is an ``nn.Module`` already matching ``device`` and ``dtype``."""
    if torch is None or not isinstance(module, torch.nn.Module):
        return False
    params = list(module.parameters())
    if not params:
        return False
    for tensor in (*params, *module.buffers()):
        if not devices_equivalent(tensor.device, device):
            return False
        if tensor.is_floating_point() and tensor.dtype != dtype:
            return False
    return True


def compute_relaxer_analytical_hessian(relaxer: Any, atoms: Atoms) -> np.ndarray | None:
    """Return analytical ``(3N, 3N)`` Hessian in eV/Å² for MACE, UMA, UPET, or custom models."""
    if len(atoms) == 0:
        return np.zeros((0, 0), dtype=np.float64)
    clean = atoms.copy()
    clean.constraints = []

    model_hess_fn = getattr(relaxer.model, "get_hessian", None)
    if callable(model_hess_fn):
        return evaluate_analytical_hessian(
            lambda: model_hess_fn(clean), len(clean), device=relaxer.device
        )

    # Refuse to unwrap a SumModel whose extra submodels include anything other
    # than SCGO's r2SCAN-D3 term (FD fallback covers the full composite PES).
    base_model, extra_submodels = _walk_sum_model(relaxer.model)
    if len(extra_submodels) > 1 or any(
        not is_r2scan_d3_model(m) for m in extra_submodels
    ):
        return None

    base_hess_fn = getattr(base_model, "get_hessian", None)
    if callable(base_hess_fn):
        h_base = evaluate_analytical_hessian(
            lambda: base_hess_fn(clean), len(clean), device=relaxer.device
        )
        return add_r2scan_d3_hessian(relaxer, clean, h_base)

    detected_kind = classify_torchsim_model(base_model)
    kind = canonical_model_kind(relaxer.model_kind)

    if detected_kind == "upet":
        from scgo.calculators.upet_helpers import compute_metatomic_analytical_hessian

        h_base = compute_metatomic_analytical_hessian(base_model, clean)
        return add_r2scan_d3_hessian(relaxer, clean, h_base)

    if detected_kind == "fairchem" or (
        not relaxer._supplied_model and kind == "fairchem"
    ):
        from scgo.calculators.uma_helpers import (
            build_uma_hessian_calculator,
            compute_uma_analytical_hessian,
        )

        if relaxer._hessian_calc is None:
            if relaxer._supplied_model and relaxer.fairchem_model_name is None:
                inferred_name = getattr(base_model, "model_name", None)
                if not isinstance(inferred_name, str) or not inferred_name.strip():
                    return None
                model_name = inferred_name.strip()
            else:
                model_name = relaxer.fairchem_model_name or DEFAULT_UMA_MODEL
            task_name = relaxer.fairchem_task_name or getattr(
                base_model, "task_name", None
            )
            relaxer._hessian_calc = build_uma_hessian_calculator(
                model_name,
                task_name=task_name,
                device=str(relaxer.device),
            )
        h_base = compute_uma_analytical_hessian(
            relaxer._hessian_calc, clean, device=relaxer.device, _prepared=True
        )
        return add_r2scan_d3_hessian(relaxer, clean, h_base)

    if detected_kind == "mace" or (not relaxer._supplied_model and kind == "mace"):
        raw_mace = getattr(base_model, "model", None)
        reuse_live_f64 = _module_is_on_device_and_dtype(
            raw_mace, relaxer.device, torch.float64
        )
        if reuse_live_f64 or (
            relaxer._supplied_model and not relaxer._explicit_mace_model_name
        ):
            if not isinstance(raw_mace, torch.nn.Module):
                return None
            if relaxer._hessian_calc is None:
                from mace.calculators import MACECalculator  # type: ignore

                if reuse_live_f64:
                    mace_for_hessian = raw_mace
                else:
                    try:
                        mace_for_hessian = copy.deepcopy(raw_mace).to(
                            device=relaxer.device, dtype=torch.float64
                        )
                    except (TypeError, RuntimeError) as exc:
                        logger.warning(
                            "Could not deep-copy the live MACE module to float64 for "
                            "analytical Hessian (%s); falling back.",
                            exc,
                        )
                        return None
                relaxer._hessian_calc = MACECalculator(
                    models=[mace_for_hessian],
                    device=str(relaxer.device),
                    default_dtype="float64",
                )
            from scgo.calculators.mace_helpers import _eval_mace_hessian_with_d3

            return _eval_mace_hessian_with_d3(
                relaxer._hessian_calc,
                clean,
                device=relaxer.device,
                d3_owner=relaxer,
            )

        if relaxer._hessian_calc is None:
            from scgo.calculators.mace_helpers import MACE

            relaxer._hessian_calc = MACE(
                model_name=relaxer.mace_model_name,
                device=str(relaxer.device),
                default_dtype="float64",
                dispersion_xc=relaxer.dispersion_xc,
            )
        return relaxer._hessian_calc.get_hessian(clean)

    return None
