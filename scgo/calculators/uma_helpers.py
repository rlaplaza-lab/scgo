"""UMA (Universal Models for Atoms) calculator via fairchem-core."""

from __future__ import annotations

from typing import Any

from ase.calculators.calculator import Calculator

from scgo.calculators.inner_calculator import InnerDelegatingCalculator
from scgo.calculators.torch_device import resolve_torch_device
from scgo.constants import DEFAULT_UMA_MODEL, DEFAULT_UMA_TASK
from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_mace_uma_not_both_installed,
    infer_model_name_from_calculator,
)

logger = get_logger(__name__)

# Fine-tunes each expose a single task. The base uma-s-1p2p1 checkpoint keeps
# the full task list (oc25 is the SCGO preset: RPBE+D3 already in the labels).
_UMA_REQUIRED_TASK: dict[str, str] = {
    "uma-s-1p2p1-ft-d4rev": "omol",
    "uma-s-1p2p1-ft-r2scan": "omat",
}

_MISSING_FAIRCHEM_MSG = (
    "fairchem-core is not installed. Install with: pip install 'scgo[uma]' "
    "(do not combine with the [mace] extra in the same environment)."
)


class UMA(InnerDelegatingCalculator):
    """ASE calculator wrapping FAIRChem UMA checkpoints (fairchem-core).

    Parameters mirror common SCGO ``calculator_kwargs`` patterns: ``model_name``
    is a fairchem pretrained name or path; ``task_name`` selects the UMA task
    (default ``"oc25"``; e.g. ``"omat"``, ``"oc20"``, ``"omol"``); and
    ``inference_settings`` controls the fairchem predictor preset (default
    ``"default"``). Device defaults to CUDA when available, else CPU (fairchem
    expects ``"cuda"`` or ``"cpu"``).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_UMA_MODEL,
        task_name: str | None = DEFAULT_UMA_TASK,
        device: str | None = None,
        inference_settings: Any = "default",
        **kwargs: Any,
    ) -> None:
        ensure_mace_uma_not_both_installed()
        try:
            from fairchem.core import FAIRChemCalculator
        except ImportError as e:
            raise SCGOConfigurationError(_MISSING_FAIRCHEM_MSG) from e

        dev = resolve_torch_device(device, allow_mps=False, backend_name="UMA")
        validate_uma_task(model_name, task_name)

        super().__init__(**kwargs)

        logger.info(
            'Initializing UMA calculator ("%s") on device: "%s"', model_name, dev
        )

        self.model_name = model_name
        self.task_name = task_name
        self.inference_settings = inference_settings
        # Store the resolved device so downstream helpers (e.g. TorchSim model
        # extraction) can honour an explicit device="cpu" instead of guessing.
        self.device = dev
        self._install_inner(
            FAIRChemCalculator.from_model_checkpoint(
                model_name,
                task_name=task_name,
                inference_settings=inference_settings,
                device=dev,
            )
        )


def validate_uma_task(model_name: str, task_name: str | None) -> None:
    """Reject a fine-tune loaded with a task it does not have.

    ``uma-s-1p2p1-ft-r2scan`` also warns: SCGO does not attach DFT-D3, and the
    checkpoint is non-magnetic (unsuitable for cohesive energies).
    """
    required = _UMA_REQUIRED_TASK.get(model_name)
    if required is not None and task_name != required:
        raise SCGOValidationError(
            f"UMA model {model_name!r} only supports task_name={required!r}, "
            f"got {task_name!r}."
        )
    if model_name == "uma-s-1p2p1-ft-r2scan":
        logger.warning(
            "uma-s-1p2p1-ft-r2scan is non-magnetic r²SCAN and SCGO does not "
            "attach DFT-D3. It is not for cohesive energies or magnetic systems."
        )


def infer_uma_model_name_from_calculator(calculator: Calculator) -> str | None:
    """Return the UMA/FairChem model name from an ASE calculator, if known."""
    return infer_model_name_from_calculator(calculator, prefixes=("UMA-",))


def _uses_single_system_uma_inference_settings(calculator: object) -> bool:
    """True when ``calculator`` uses single-system Nitro/MOLE-merged inference settings."""
    inf_settings = getattr(calculator, "inference_settings", None)
    if inf_settings is None:
        inner = getattr(calculator, "_inner", None)
        inf_settings = getattr(inner, "inference_settings", None)
    return (
        inf_settings == "default" or getattr(inf_settings, "merge_mole", False) is True
    )


def try_extract_torchsim_model_from_uma_calculator(
    calculator: Calculator,
) -> object | None:
    """Reuse the FairChem predictor already loaded on an ASE UMA calculator.

    ``torch_sim.models.fairchem.FairChemModel`` only accepts a checkpoint name
    or path in its public constructor, so this builds a TorchSim-ready shell
    around the live ``predictor`` instead of reloading weights.

    Returns ``None`` when the shell cannot be built (the caller then lets
    TorchSim reload the checkpoint).
    """
    try:
        import torch
        from torch_sim.models.fairchem import FairChemModel  # type: ignore
    except ImportError:
        return None

    if _uses_single_system_uma_inference_settings(calculator):
        logger.debug(
            "Skipping FairChem predictor reuse for single-system Nitro/merge_mole "
            "inference_settings; TorchSim will load a batched predictor"
        )
        return None

    inner = getattr(calculator, "_inner", None)
    if inner is None:
        return None

    predictor = getattr(inner, "predictor", None)
    if predictor is None:
        return None

    task_name = getattr(calculator, "task_name", None)
    if task_name is None:
        task_name = getattr(inner, "task_name", None)

    try:
        device_raw = getattr(calculator, "device", None)
        if device_raw is None:
            device_raw = getattr(predictor, "device", None)
        device = torch.device(
            resolve_torch_device(device_raw, allow_mps=False, backend_name="UMA")
        )

        model = FairChemModel.__new__(FairChemModel)
        # ``__new__`` skips ``nn.Module.__init__``, so the module bookkeeping
        # dicts are missing and assigning ``predictor`` (an ``nn.Module``)
        # raises "cannot assign module before Module.__init__() call".
        torch.nn.Module.__init__(model)
        # Keep float64 SimState energies/coordinates: FairChem predictors run
        # their neural network at native FP32/AMP speed regardless, while
        # all-electron tasks (omol, r2scan) return ~10^6 eV totals that lose
        # ~0.125 eV resolution if cast down to float32.
        model._dtype = torch.float64
        model._compute_stress = False
        model._compute_forces = True
        model._memory_scales_with = "n_atoms"
        model._device = device
        model.predictor = predictor
        model.task_name = task_name
        model.implemented_properties = ["energy", "forces"]
    except (AttributeError, TypeError, RuntimeError, SCGOValidationError) as exc:
        logger.debug(
            "Could not build a TorchSim FairChemModel shell from the live UMA "
            "calculator (%s); TorchSim will reload the checkpoint",
            exc,
        )
        return None
    return model
