"""UPET (Universal Models for Advanced Atomistic Simulations) calculator."""

from __future__ import annotations

import importlib
import inspect
from typing import Any

from ase.calculators.calculator import Calculator

from scgo.calculators.inner_calculator import InnerDelegatingCalculator
from scgo.calculators.torch_device import resolve_torch_device
from scgo.constants import DEFAULT_UPET_MODEL, DEFAULT_UPET_VERSION
from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_mace_uma_not_both_installed,
    infer_model_name_from_calculator,
)

logger = get_logger(__name__)

_MISSING_UPET_MSG = (
    "upet is not installed. Install with: pip install 'scgo[upet]' "
    "(do not combine with the [mace] or [uma] extras in the same environment)."
)


class UPET(InnerDelegatingCalculator):
    """ASE calculator wrapping UPET checkpoints via ``upet.ase.UPETCalculator``.

    Parameters mirror common SCGO ``calculator_kwargs`` patterns: ``model_name``
    is a UPET model identifier (e.g. ``"pet-mad-s"``); ``version`` selects the
    checkpoint release (default ``"1.6.0"``); ``checkpoint_path`` takes
    precedence over ``model_name`` when set; and ``non_conservative`` enables
    direct force prediction (default ``False``). Device defaults to CUDA when
    available, else CPU.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_UPET_MODEL,
        version: str = DEFAULT_UPET_VERSION,
        device: str | None = None,
        checkpoint_path: str | None = None,
        non_conservative: bool = False,
        **kwargs: Any,
    ) -> None:
        ensure_mace_uma_not_both_installed()
        try:
            from upet.ase import UPETCalculator
        except ImportError:
            try:
                from upet.calculator import UPETCalculator
            except ImportError as e:
                raise SCGOConfigurationError(_MISSING_UPET_MSG) from e

        dev = resolve_torch_device(device, allow_mps=False, backend_name="UPET")

        super().__init__(**kwargs)

        logger.info(
            'Initializing UPET calculator ("%s", version=%s) on device: "%s"',
            model_name,
            version,
            dev,
        )

        self.model_name = model_name
        self.version = version
        self.checkpoint_path = checkpoint_path
        self.non_conservative = non_conservative
        # Store the resolved device so ``try_extract_torchsim_model_from_upet_
        # calculator`` honours an explicit device="cpu" instead of falling back
        # to "CUDA if available".
        self.device = dev
        disable_metatomic_nvalchemiops()
        self._install_inner(
            UPETCalculator(
                model=model_name if checkpoint_path is None else None,
                version=version,
                device=dev,
                checkpoint_path=checkpoint_path,
                non_conservative=non_conservative,
            )
        )


def disable_metatomic_nvalchemiops() -> None:
    """Disable nvalchemiops CUDA NL on metatomic TorchSim and ASE wrappers.

    ``nvalchemiops`` rejects non-cubic gas-phase cells and 2D-PBC slab cells
    whose in-plane perpendicular width is smaller than ``2 * cutoff`` (such as
    HOPG 5×5 graphite under ``pet-mad-s``'s 8 Å neighbor cutoff); ``vesin``
    handles all periodicities cleanly.
    """
    for mod_name in ("metatomic_torchsim._neighbors", "metatomic_ase._neighbors"):
        try:
            mod: Any = importlib.import_module(mod_name)
        except ImportError:
            continue
        if not hasattr(mod, "HAS_NVALCHEMIOPS"):
            logger.warning(
                "%s does not expose HAS_NVALCHEMIOPS; "
                "skipping nvalchemiops disable workaround",
                mod_name,
            )
            continue
        mod.HAS_NVALCHEMIOPS = False


def infer_upet_model_name_from_calculator(calculator: Calculator) -> str | None:
    """Return the UPET model identifier from an ASE calculator, if known."""
    return infer_model_name_from_calculator(
        calculator, prefixes=("UPET-",), strip_version_suffix=True
    )


def _unwrap_metatomic_ase_calculator(calc: object) -> object | None:
    """Return the first calculator in the chain that exposes a ``model``.

    Walks the nested ``calculator`` attributes (e.g. symmetrizer wrappers) and
    returns ``None`` when no calculator in the chain carries a model.
    """
    current: object | None = calc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "model", None) is not None:
            return current
        nested = getattr(current, "calculator", None)
        if nested is None or nested is current:
            break
        current = nested
    return None


def try_extract_torchsim_model_from_upet_calculator(
    calculator: Calculator,
) -> object | None:
    """Reuse the AtomisticModel already loaded on an ASE UPET calculator.

    Returns a TorchSim-ready ``metatomic_torchsim.MetatomicModel`` wrapping the
    live model, or ``None`` if extraction fails (caller falls back to reload).
    """
    try:
        import torch
        from metatomic_torchsim import MetatomicModel  # type: ignore
    except ImportError:
        return None

    disable_metatomic_nvalchemiops()

    inner = getattr(calculator, "_inner", None)
    if inner is None:
        return None

    meta_calc = _unwrap_metatomic_ase_calculator(inner)
    if meta_calc is None:
        return None

    atomistic = getattr(meta_calc, "model", None)
    if inspect.ismethod(atomistic):
        try:
            atomistic = atomistic()
        except TypeError:
            return None
    if atomistic is None:
        return None

    non_conservative = bool(getattr(calculator, "non_conservative", False))
    if not non_conservative:
        non_conservative = bool(getattr(inner, "non_conservative", False))

    try:
        device_raw = getattr(calculator, "device", None)
        if device_raw is None:
            device_raw = getattr(meta_calc, "device", None)
        device = torch.device(
            resolve_torch_device(device_raw, allow_mps=False, backend_name="UPET")
        )

        return MetatomicModel(
            atomistic,
            device=device,
            non_conservative=non_conservative,
            compute_stress=False,
        )
    except (
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        SCGOValidationError,
    ) as exc:
        logger.debug(
            "Could not build a TorchSim MetatomicModel from the live UPET "
            "calculator (%s); TorchSim will reload the checkpoint",
            exc,
        )
        return None
