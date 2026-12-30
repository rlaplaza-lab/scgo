"""When SCGO may use TorchSim batched NEB/GA paths.

TorchSim can drive multiple model families (e.g., MACE, FairChem/UMA, UPET) via
model wrappers in ``torch_sim.models`` and ``metatomic_torchsim``. Policy helpers
here validate whether TorchSim may be used for a given calculator name and whether
the required stack is installed.

Design note:
- If a caller explicitly requests TorchSim (``use_torchsim=True``), we **fail fast**
  when TorchSim (or the required model support) is missing; we do not
  silently fall back to ASE.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

from ase.calculators.calculator import Calculator

from scgo.constants import normalize_calculator_name
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGOValidationError,
)
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import is_module_available, package_version_at_least

logger = get_logger(__name__)

MIN_TORCHSIM_NEB_VERSION: str = "0.7.0"

_TORCH_OR_MLIP_MODULE_PREFIXES: tuple[str, ...] = (
    "torch",
    "torch_sim",
    "mace",
    "fairchem",
    "metatomic",
    "upet",
    "sevenn",
    "chgnet",
    "orb_models",
    "mattersim",
    "nequip",
    "allegro",
    "scgo.calculators.mace_helpers",
    "scgo.calculators.uma_helpers",
    "scgo.calculators.upet_helpers",
    "scgo.calculators.torchsim_helpers",
    "scgo.calculators.dispersion",
)


_MAX_CALCULATOR_UNWRAP_DEPTH: int = 8


def _iter_wrapped_calculators(
    calculator: Any, *, max_depth: int = _MAX_CALCULATOR_UNWRAP_DEPTH
) -> Iterator[Any]:
    """Yield ``calculator`` and any nested ``_inner`` / ``calculator`` wrappers."""
    seen: set[int] = set()
    cur: Any = calculator
    while cur is not None and id(cur) not in seen and len(seen) < max_depth:
        seen.add(id(cur))
        yield cur
        next_cur = getattr(cur, "_inner", None)
        cur = next_cur if next_cur is not None else getattr(cur, "calculator", None)


def is_gpu_or_torch_calculator(calculator: Calculator) -> bool:
    """Return True when ``calculator`` is GPU- or PyTorch/MLIP-backed."""
    torch_mod = sys.modules.get("torch")
    nn_mod = getattr(torch_mod, "nn", None) if torch_mod is not None else None
    nn_module = getattr(nn_mod, "Module", None) if nn_mod is not None else None
    nn_module_list = getattr(nn_mod, "ModuleList", None) if nn_mod is not None else None
    for cur in _iter_wrapped_calculators(calculator):
        mod = getattr(type(cur), "__module__", "") or ""
        if any(
            mod == prefix or mod.startswith(f"{prefix}.")
            for prefix in _TORCH_OR_MLIP_MODULE_PREFIXES
        ):
            return True
        for attr in ("device", "_device"):
            dev = getattr(cur, attr, None)
            if dev is not None:
                dev_s = str(dev).strip().lower()
                if any(tok in dev_s for tok in ("cuda", "mps", "gpu", "xpu")):
                    return True
        if nn_module is not None:
            for attr in ("model", "predictor"):
                if isinstance(getattr(cur, attr, None), nn_module):
                    return True
            models = getattr(cur, "models", None)
            if (
                models is not None
                and (
                    isinstance(models, (list, tuple))
                    or (
                        nn_module_list is not None
                        and isinstance(models, nn_module_list)
                    )
                )
                and any(isinstance(m, nn_module) for m in models)
            ):
                return True
    return False


def _normalized_name_supports_torchsim_batched_neb(normalized_name: str) -> bool:
    """True when ``normalized_name`` is a TorchSim NEB-capable calculator family."""
    return normalized_name in ("MACE", "UMA", "UPET")


def _require_module(
    module: str, *, feature: str, package: str | None = None, install_hint: str
) -> None:
    if not is_module_available(module):
        pkg = package or module
        raise SCGOConfigurationError(
            f"{feature} was requested but {pkg} is not installed. {install_hint}"
        )


def require_torchsim() -> None:
    """Fail fast when TorchSim is requested but not installed.

    Raises :class:`~scgo.exceptions.SCGOConfigurationError`, matching the
    missing-backend convention in ``scgo.calculators`` helper modules.
    """
    _require_module(
        "torch_sim",
        feature="TorchSim",
        install_hint=(
            "Install the appropriate extra (e.g., pip install 'scgo[uma]', "
            "'scgo[mace]', or 'scgo[upet]')."
        ),
    )


def _require_torchsim_min_version(feature: str, detail: str) -> None:
    require_torchsim()
    version_ok = package_version_at_least(
        "torch-sim-atomistic", MIN_TORCHSIM_NEB_VERSION
    )
    if version_ok is False:
        raise SCGOConfigurationError(
            f"{feature} requires torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION} "
            f"({detail}). Upgrade with: "
            f"pip install 'torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION}'."
        )
    if version_ok is None:
        logger.warning(
            "Could not verify torch-sim-atomistic version metadata for %s; "
            "falling through to module availability checks.",
            feature,
        )


def require_torchsim_neb() -> None:
    """Fail fast when TorchSim NEB is requested on ``torch-sim-atomistic < 0.7.0``."""
    _require_torchsim_min_version("TorchSim NEB", "for torch_sim.workflows.neb")
    _require_module(
        "torch_sim.workflows.neb",
        feature="TorchSim NEB",
        package=f"torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION}",
        install_hint=(
            f"Upgrade with: pip install 'torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION}'."
        ),
    )


def require_torchsim_autobatch() -> Any:
    """Fail fast when TorchSim autobatching helpers require ``torch-sim-atomistic >= 0.7.0``."""
    _require_torchsim_min_version(
        "TorchSim VRAM autobatching", "for torch_sim.autobatching group helpers"
    )
    import importlib

    try:
        mod = importlib.import_module("torch_sim.autobatching")
    except ImportError as exc:
        raise SCGOConfigurationError(
            "TorchSim VRAM autobatching requires torch_sim.autobatching "
            f"(torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION})."
        ) from exc
    missing = [
        name
        for name in (
            "_group_memory_scalers",
            "_group_system_offsets",
            "_systems_of_groups",
        )
        if not hasattr(mod, name)
    ]
    if missing:
        raise SCGOConfigurationError(
            "TorchSim VRAM autobatching requires "
            f"torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION} "
            f"(missing {', '.join(missing)} in torch_sim.autobatching). "
            f"Upgrade with: pip install 'torch-sim-atomistic>={MIN_TORCHSIM_NEB_VERSION}'."
        )
    return mod


def _require_torchsim_mace() -> None:
    require_torchsim()
    _require_module(
        "mace",
        feature="TorchSim MACE support",
        install_hint="Install with: pip install 'scgo[mace]'.",
    )


def require_torchsim_fairchem() -> None:
    require_torchsim()
    # torch_sim.models.fairchem requires fairchem-core; probe fairchem.core
    # rather than the bare fairchem namespace package.
    _require_module(
        "fairchem.core",
        feature="TorchSim FairChem/UMA support",
        package="fairchem-core",
        install_hint="Install with: pip install 'scgo[uma]'.",
    )


def require_torchsim_upet() -> None:
    require_torchsim()
    for module, package in (
        ("upet", "upet"),
        ("metatomic_torchsim", "metatomic-torchsim"),
    ):
        _require_module(
            module,
            feature="TorchSim UPET support",
            package=package,
            install_hint="Install with: pip install 'scgo[upet]'.",
        )


_MLIP_CALCULATOR_CLASS_NAMES = frozenset(
    {"MACECalculator", "MACE", "UMA", "FAIRChemCalculator", "UPET", "UPETCalculator"}
)


def _calculator_class_named(calculator: Calculator | None, *names: str) -> bool:
    """True when ``calculator`` (or a wrapped inner calculator) has a class name in ``names``."""
    return any(
        cur.__class__.__name__ in names for cur in _iter_wrapped_calculators(calculator)
    )


def is_ml_calculator(calculator: Calculator) -> bool:
    """Return True when ``calculator`` is a known MLIP ASE calculator class."""
    return _calculator_class_named(calculator, *_MLIP_CALCULATOR_CLASS_NAMES)


def is_mace_like_calculator(calculator: Calculator | None) -> bool:
    """True for MACE ASE calculator instances (by class name)."""
    return _calculator_class_named(calculator, "MACE", "MACECalculator")


def is_uma_like_calculator(calculator: Calculator | None) -> bool:
    """True for UMA / FAIRChem ASE calculator instances (by class name)."""
    return _calculator_class_named(calculator, "UMA", "FAIRChemCalculator")


def is_upet_like_calculator(calculator: Calculator | None) -> bool:
    """True for UPET ASE calculator instances (by class name)."""
    return _calculator_class_named(calculator, "UPET", "UPETCalculator")


def resolve_ts_torchsim_flags(
    calculator_name: str,
    use_torchsim: bool | None,
    use_parallel_neb: bool | None,
) -> tuple[bool, bool]:
    """Return effective ``(use_torchsim, use_parallel_neb)`` for TS search.

    If TorchSim is **not** requested, returns ``(False, False)``.
    If TorchSim is requested but unavailable/misconfigured, raises
    :exc:`~scgo.exceptions.SCGOConfigurationError` or
    :exc:`~scgo.exceptions.SCGOValidationError`.
    When TorchSim is on and ``use_parallel_neb`` is ``None``, parallel NEB defaults
    to ``True`` (matches presets).
    """
    if not bool(use_torchsim):
        return False, False

    name = normalize_calculator_name(calculator_name)
    if not _normalized_name_supports_torchsim_batched_neb(name):
        raise SCGOValidationError(
            f"Calculator {calculator_name!r} does not support TorchSim NEB."
        )
    if name == "UMA":
        require_torchsim_fairchem()
    elif name == "UPET":
        require_torchsim_upet()
    elif name == "MACE":
        _require_torchsim_mace()

    # None → parallel on (preset default); explicit False stays off.
    return True, True if use_parallel_neb is None else bool(use_parallel_neb)
