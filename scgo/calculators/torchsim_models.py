"""TorchSim model classification, default loaders, wrappers, and analytical Hessians."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms

from scgo.calculators.dispersion import (
    MATPES_R2SCAN_MODEL,
    make_r2scan_d3_model,
    r2scan_d3_hessian,
)
from scgo.calculators.inner_calculator import evaluate_analytical_hessian
from scgo.calculators.torch_device import (
    devices_equivalent,
    resolve_torch_dtype,
    torch,
)
from scgo.calculators.torchsim_params import (
    build_torchsim_params,
    canonical_model_kind,
)
from scgo.constants import DEFAULT_UMA_MODEL, DEFAULT_UPET_VERSION
from scgo.exceptions import SCGOValidationError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)


def unwrap_torchsim_base_model(model: Any) -> Any:
    """Return the primary model, unwrapping ``SumModel`` wrappers."""
    submodels = getattr(model, "models", None)
    if isinstance(submodels, (list, tuple)) and len(submodels) > 0:
        return submodels[0]
    return model


def classify_torchsim_model(model: Any) -> str | None:
    """Classify a TorchSim model as ``'mace'``, ``'fairchem'``, ``'upet'``, or ``None``."""
    if model is None:
        return None
    base = unwrap_torchsim_base_model(model)
    cls_name = type(base).__name__
    if cls_name == "MetatomicModel":
        return "upet"
    if cls_name in ("FairChemModel", "_BorrowedFairChemModel"):
        return "fairchem"
    if cls_name == "MaceModel":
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


def _module_floating_dtypes(module: object) -> set[Any]:
    """Return the set of floating-point parameter/buffer dtypes on an ``nn.Module``."""
    dtypes: set[Any] = set()
    if torch is not None and isinstance(module, torch.nn.Module):
        for param in module.parameters():
            if param.is_floating_point():
                dtypes.add(param.dtype)
        for buf in module.buffers():
            if buf.is_floating_point():
                dtypes.add(buf.dtype)
    return dtypes


def ensure_torchsim_mace_wrapper(
    model: object, device: object, dtype: object
) -> object | None:
    """Wrap a raw ASE/MACE ``ScaleShiftMACE`` for :func:`torch_sim.optimize`.

    Deep-copies the live ASE calculator module so ``MaceModel`` does not cast
    the caller's calculator in place; returns ``None`` if copying fails and
    ``dtype`` differs from the live module's dtype.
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
        live_dtypes = _module_floating_dtypes(model)
        if target_dtype is not None and any(dt != target_dtype for dt in live_dtypes):
            logger.warning(
                "Could not deep-copy the live MACE module before wrapping it for "
                "TorchSim (%s), and target dtype %s differs from live module "
                "dtype(s) %s; reloading cleanly instead of mutating the ASE "
                "calculator in place.",
                exc,
                target_dtype,
                sorted(str(dt) for dt in live_dtypes),
            )
            return None
        logger.warning(
            "Could not deep-copy the live MACE module before wrapping it for "
            "TorchSim (%s); sharing the live module at matching dtype %s.",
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

    from scgo.calculators.uma_helpers import ensure_fairchem_torchsim_pbc_compat

    ensure_fairchem_torchsim_pbc_compat()

    return FairChemModel(
        model=fairchem_model_name,
        task_name=fairchem_task_name,
        device=device,
        dtype=dtype,
        compute_stress=compute_stress,
    )


def parse_upet_model_and_size(model_name: str) -> tuple[str, str]:
    """Split a UPET model id (e.g. ``pet-mad-s``) into base model and size."""
    if "-" not in model_name:
        raise SCGOValidationError(
            f"Invalid UPET model_name {model_name!r}; expected form 'pet-mad-s'."
        )
    model, size = model_name.rsplit("-", 1)
    return model, size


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


def _load_mace_for_relaxer(relaxer: Any) -> object:
    return load_default_mace_model(
        device=relaxer.device,
        dtype=relaxer.dtype,
        mace_model_name=relaxer.mace_model_name,
    )


def _load_fairchem_for_relaxer(relaxer: Any) -> object:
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


def _load_upet_for_relaxer(relaxer: Any) -> object:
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


_MODEL_KIND_LOADERS: dict[str, Callable[[Any], object]] = {
    "mace": _load_mace_for_relaxer,
    "fairchem": _load_fairchem_for_relaxer,
    "upet": _load_upet_for_relaxer,
}


def resolve_default_model(relaxer: Any) -> object:
    """Load a TorchSim model for ``relaxer.model_kind`` aliases."""
    mk = canonical_model_kind(str(relaxer.model_kind or "mace"))
    loader = _MODEL_KIND_LOADERS.get(mk or "")
    if loader is None:
        raise SCGOValidationError(
            f"Unknown model_kind {relaxer.model_kind!r}; "
            "expected 'mace', 'fairchem', or 'upet'"
        )
    return loader(relaxer)


def relaxer_fields_from_live_calculator(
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


def _module_is_on_device_and_dtype(module: Any, device: Any, dtype: Any) -> bool:
    """True when ``module`` is an ``nn.Module`` already matching ``device`` and ``dtype``."""
    if not isinstance(module, torch.nn.Module):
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


def _add_d3_hessian_if_enabled(
    relaxer: Any, atoms: Atoms, hess: np.ndarray
) -> np.ndarray:
    """Add ``float64`` r²SCAN-D3(BJ) Hessian when ``dispersion_xc`` is active."""
    if relaxer.dispersion_xc is None or len(atoms) == 0:
        return hess
    if relaxer._d3_hessian_model is None:
        relaxer._d3_hessian_model = make_r2scan_d3_model(
            device=relaxer.device,
            dtype="float64",
            compute_stress=False,
        )
    return hess + r2scan_d3_hessian(atoms, relaxer._d3_hessian_model)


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

    base_model = unwrap_torchsim_base_model(relaxer.model)
    base_hess_fn = getattr(base_model, "get_hessian", None)
    if callable(base_hess_fn):
        h_base = evaluate_analytical_hessian(
            lambda: base_hess_fn(clean), len(clean), device=relaxer.device
        )
        return _add_d3_hessian_if_enabled(relaxer, clean, h_base)

    detected_kind = classify_torchsim_model(base_model)
    kind = canonical_model_kind(relaxer.model_kind)

    if detected_kind == "upet":
        from scgo.calculators.upet_helpers import compute_metatomic_analytical_hessian

        return compute_metatomic_analytical_hessian(base_model, clean)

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
        return compute_uma_analytical_hessian(
            relaxer._hessian_calc, clean, device=relaxer.device
        )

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
            hess_calc = relaxer._hessian_calc
            h_mace = evaluate_analytical_hessian(
                lambda: hess_calc.get_hessian(atoms=clean),
                len(clean),
                device=relaxer.device,
                calculator_to_reset=hess_calc,
                modules_to_zero_grad=list(getattr(hess_calc, "models", ()) or ()),
            )
            return _add_d3_hessian_if_enabled(relaxer, clean, h_mace)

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
