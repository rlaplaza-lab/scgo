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

from ase.calculators.calculator import Calculator

from scgo.constants import normalize_calculator_name
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGOValidationError,
)
from scgo.utils.mlip_extras import is_module_available


def _normalized_name_supports_torchsim_batched_neb(normalized_name: str) -> bool:
    """True when ``normalized_name`` is a TorchSim NEB-capable calculator family."""
    return normalized_name in ("MACE", "UMA", "UPET")


def require_torchsim() -> None:
    """Fail fast when TorchSim is requested but not installed.

    Raises :class:`~scgo.exceptions.SCGOConfigurationError`, matching the
    missing-backend convention in ``scgo.calculators`` helper modules.
    """
    if not is_module_available("torch_sim"):
        raise SCGOConfigurationError(
            "TorchSim was requested but torch_sim is not installed. "
            "Install the appropriate extra (e.g., pip install 'scgo[uma]', "
            "'scgo[mace]', or 'scgo[upet]')."
        )


def _require_torchsim_mace() -> None:
    require_torchsim()
    if not is_module_available("mace"):
        raise SCGOConfigurationError(
            "TorchSim MACE support was requested but mace is not installed. "
            "Install with: pip install 'scgo[mace]'."
        )


def require_torchsim_fairchem() -> None:
    require_torchsim()
    # torch_sim.models.fairchem requires fairchem-core; probe fairchem.core
    # rather than the bare fairchem namespace package.
    if not is_module_available("fairchem.core"):
        raise SCGOConfigurationError(
            "TorchSim FairChem/UMA support was requested but fairchem-core is not installed. "
            "Install with: pip install 'scgo[uma]'."
        )


def require_torchsim_upet() -> None:
    require_torchsim()
    if not is_module_available("upet"):
        raise SCGOConfigurationError(
            "TorchSim UPET support was requested but upet is not installed. "
            "Install with: pip install 'scgo[upet]'."
        )
    if not is_module_available("metatomic_torchsim"):
        raise SCGOConfigurationError(
            "TorchSim UPET support was requested but metatomic-torchsim is not installed. "
            "Install with: pip install 'scgo[upet]'."
        )


_MLIP_CALCULATOR_CLASS_NAMES = frozenset(
    {"MACECalculator", "MACE", "UMA", "FAIRChemCalculator", "UPET", "UPETCalculator"}
)


def is_ml_calculator(calculator: Calculator) -> bool:
    """Return True when ``calculator`` is a known MLIP ASE calculator class."""
    return calculator.__class__.__name__ in _MLIP_CALCULATOR_CLASS_NAMES


def _calculator_class_named(calculator: Calculator | None, *names: str) -> bool:
    """True when ``calculator``'s class name is one of ``names``."""
    if calculator is None:
        return False
    return calculator.__class__.__name__ in names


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
