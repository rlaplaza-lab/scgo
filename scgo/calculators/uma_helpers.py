"""UMA (Universal Models for Atoms) calculator via fairchem-core."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator

from scgo.calculators.inner_calculator import (
    InnerDelegatingCalculator,
    evaluate_analytical_hessian,
    prepare_hessian_atoms,
)
from scgo.calculators.torch_device import (
    normalize_torch_dtype_name,
    resolve_calculator_torch_device,
    resolve_torch_device,
    resolve_torch_dtype,
)
from scgo.constants import DEFAULT_UMA_MODEL, DEFAULT_UMA_TASK
from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.cuda import release_gpu_memory
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_mace_uma_not_both_installed,
    infer_model_name_from_calculator,
    missing_mlip_extra_msg,
)

logger = get_logger(__name__)

# Fine-tunes each expose a single task. The base uma-s-1p2p1 checkpoint keeps
# the full task list (oc25 is the SCGO preset: RPBE+D3 already in the labels).
_UMA_REQUIRED_TASK: dict[str, str] = {
    "uma-s-1p2p1-ft-d4rev": "omol",
    "uma-s-1p2p1-ft-r2scan": "omat",
}

_MISSING_FAIRCHEM_MSG = missing_mlip_extra_msg("fairchem-core", "uma")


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
        self._hessian_calc: tuple[str, Any] | None = None
        self._install_inner(
            FAIRChemCalculator.from_model_checkpoint(
                model_name,
                task_name=task_name,
                inference_settings=inference_settings,
                device=dev,
            )
        )

    def reset(self) -> None:
        super().reset()
        if self._hessian_calc is not None:
            _, calc = self._hessian_calc
            if hasattr(calc, "reset"):
                calc.reset()

    def get_hessian(
        self,
        atoms: Atoms | None = None,
        *,
        dtype: str = "float32",
    ) -> np.ndarray:
        """Return analytical UMA backpropagation ``(3N, 3N)`` Hessian in eV/Å².

        Uses FairChem's non-Nitro pure-PyTorch ``eSCN`` second-derivative graph with
        ``tf32=False`` and ``hessian_vmap=False`` (avoiding multi-GiB ``vmap``
        replication on periodic slabs while matching ``float64`` eigenvalues to
        ``< 3e-4 cm^-1``). Pass ``dtype="float64"`` for strict IEEE double precision.
        """
        clean = prepare_hessian_atoms(self, atoms)
        if clean is None:
            return np.zeros((0, 0), dtype=np.float64)
        dtype_key = normalize_torch_dtype_name(dtype, label="UMA Hessian")
        cached = self._hessian_calc
        if cached is not None and cached[0] == dtype_key:
            hess_calc = cached[1]
        else:
            if cached is not None:
                if hasattr(cached[1], "reset"):
                    cached[1].reset()
                cached = None
                self._hessian_calc = None
                release_gpu_memory(device=self.device)
            raw_task = self.task_name or getattr(self._inner, "task_name", None)
            hess_calc = build_uma_hessian_calculator(
                self.model_name,
                task_name=raw_task,
                device=self.device,
                dtype=dtype_key,
            )
            self._hessian_calc = (dtype_key, hess_calc)
        return compute_uma_analytical_hessian(
            hess_calc, clean, device=self.device, _prepared=True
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


def _uses_single_system_uma_inference_settings(calculator: object) -> bool:
    """True when ``calculator`` uses single-system Nitro/MOLE-merged inference settings."""
    from scgo.utils.torchsim_policy import _iter_wrapped_calculators

    for cur in _iter_wrapped_calculators(calculator):
        predictor = getattr(cur, "predictor", None)
        for s in (
            getattr(cur, "inference_settings", None),
            getattr(predictor, "inference_settings", None)
            if predictor is not None
            else None,
        ):
            if s in ("default", "turbo") or getattr(s, "merge_mole", False) is True:
                return True
    return False


@functools.lru_cache(maxsize=4)
def _borrowed_fairchem_model_cls(fairchem_cls: Any) -> type[Any]:
    """Return a cached ``ModelInterface`` + ``fairchem_cls`` subclass."""
    import torch
    from torch_sim.models.interface import ModelInterface  # type: ignore

    class _BorrowedBase(ModelInterface):  # type: ignore[misc]
        """Minimal ``ModelInterface`` subclass delegating to an existing FairChem predictor."""

        def __init__(
            self,
            *,
            predictor: Any,
            task_name: Any,
            device: Any,
            model_name: str | None = None,
        ) -> None:
            # Initialize nn.Module directly so subclassing FairChemModel never
            # invokes its checkpoint-reloading __init__.
            torch.nn.Module.__init__(self)
            # Keep float64 SimState energies/coordinates: FairChem predictors run
            # their neural network at native FP32/AMP speed regardless, while
            # all-electron tasks (omol, r2scan) return ~10^6 eV totals that lose
            # ~0.125 eV resolution if cast down to float32.
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True
            self._memory_scales_with = "n_atoms"
            self._device = device
            self.predictor = predictor
            self.task_name = task_name
            if model_name:
                self.model_name = model_name
            self.implemented_properties = ["energy", "forces"]
            super_forward = getattr(fairchem_cls, "forward", None)
            self._super_forward = (
                super_forward
                if (
                    callable(super_forward)
                    and super_forward is not ModelInterface.forward
                    and super_forward is not torch.nn.Module.forward
                )
                else None
            )

        def _cast_outputs(
            self,
            raw: dict[str, Any],
            n_systems: int,
        ) -> dict[str, Any]:
            out: dict[str, Any] = dict(raw)
            if raw.get("energy") is not None:
                out["energy"] = (
                    raw["energy"]
                    .detach()
                    .reshape(n_systems)
                    .to(device=self._device, dtype=self._dtype)
                )
            if self._compute_forces and raw.get("forces") is not None:
                out["forces"] = (
                    raw["forces"].detach().to(device=self._device, dtype=self._dtype)
                )
            return out

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            if self._super_forward is None:
                raise SCGOConfigurationError(
                    "FairChemModel does not define a usable forward() method "
                    "(requires fairchem-core>=2.27.0)."
                )
            raw = self._super_forward(self, state, **kwargs)
            return (
                self._cast_outputs(raw, state.n_systems)
                if isinstance(raw, dict)
                else raw
            )

    return type("_BorrowedFairChemModel", (_BorrowedBase, fairchem_cls), {})


def try_extract_torchsim_model_from_uma_calculator(
    calculator: Calculator,
    *,
    model_name: str | None = None,
) -> object | None:
    """Reuse the FairChem predictor already loaded on an ASE UMA calculator.

    ``torch_sim.models.fairchem.FairChemModel`` only accepts a checkpoint name
    or path in its public constructor, so this builds a minimal
    :class:`torch_sim.models.interface.ModelInterface` subclass delegating to
    the live ``predictor`` instead of reloading weights.

    Returns ``None`` when the wrapper cannot be built (the caller then lets
    TorchSim reload the checkpoint).
    """
    try:
        from torch_sim.models.fairchem import FairChemModel  # type: ignore
    except ImportError:
        return None

    if _uses_single_system_uma_inference_settings(calculator):
        logger.debug(
            "Skipping FairChem predictor reuse for single-system Nitro/merge_mole "
            "inference_settings; TorchSim will load a batched predictor"
        )
        return None

    from scgo.utils.torchsim_policy import _iter_wrapped_calculators

    predictor = None
    task_name = None
    for cur in _iter_wrapped_calculators(calculator):
        if task_name is None:
            task_name = getattr(cur, "task_name", None)
        if predictor is None:
            predictor = getattr(cur, "predictor", None)
    if predictor is None:
        return None

    raw_name = (
        model_name
        if model_name is not None
        else infer_model_name_from_calculator(calculator, prefixes=("UMA-",))
    )
    resolved_model_name = (
        raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
    )

    try:
        device = resolve_calculator_torch_device(
            calculator, predictor, allow_mps=False, backend_name="UMA"
        )
        return _borrowed_fairchem_model_cls(FairChemModel)(
            predictor=predictor,
            task_name=task_name,
            device=device,
            model_name=resolved_model_name,
        )
    except (AttributeError, TypeError, RuntimeError, SCGOValidationError) as exc:
        logger.debug(
            "Could not build a TorchSim FairChemModel wrapper from the live UMA "
            "calculator (%s); TorchSim will reload the checkpoint",
            exc,
        )
        return None


def _resolve_uma_hessian_task(model_name: str, task_name: Any) -> str:
    raw = task_name
    if raw is None:
        raw = _UMA_REQUIRED_TASK.get(model_name, DEFAULT_UMA_TASK)
    task_str = str(getattr(raw, "value", raw) or "").strip()
    return task_str or DEFAULT_UMA_TASK


def build_uma_hessian_calculator(
    model_name: str = DEFAULT_UMA_MODEL,
    *,
    task_name: Any = DEFAULT_UMA_TASK,
    device: str | None = None,
    dtype: str = "float32",
) -> Any:
    """Build a non-Nitro ``FAIRChemCalculator`` configured for analytical Hessians."""
    try:
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit.api.inference import (  # type: ignore
            InferenceSettings,
        )
    except ImportError as e:
        raise SCGOConfigurationError(_MISSING_FAIRCHEM_MSG) from e

    torch_dt = resolve_torch_dtype(dtype, label="UMA Hessian")
    dev = resolve_torch_device(device, allow_mps=False, backend_name="UMA")
    resolved_task = _resolve_uma_hessian_task(model_name, task_name)
    validate_uma_task(model_name, resolved_task)
    settings = InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=False,
        compile=False,
        wigner_cuda=False,
        external_graph_gen=False,
        base_precision_dtype=torch_dt,
        nitro=False,
        predict_untrained_hessian={resolved_task},
        hessian_vmap=False,
    )
    return FAIRChemCalculator.from_model_checkpoint(
        model_name,
        task_name=resolved_task,
        inference_settings=settings,
        device=dev,
    )


def compute_uma_analytical_hessian(
    hess_calc: Any,
    atoms: Atoms,
    *,
    device: object | None = None,
    _prepared: bool = False,
) -> np.ndarray:
    """Evaluate and clean up an analytical ``(3N, 3N)`` Hessian on ``hess_calc``."""
    clean: Atoms | None
    if _prepared:
        clean = atoms if len(atoms) > 0 else None
    else:
        clean = prepare_hessian_atoms(hess_calc, atoms)
    if clean is None:
        return np.zeros((0, 0), dtype=np.float64)
    n = len(clean)
    predictor = getattr(hess_calc, "predictor", None)
    pred_model = getattr(predictor, "model", None)
    return evaluate_analytical_hessian(
        lambda: hess_calc.get_property("hessian", clean),
        n,
        device=device,
        calculator_to_reset=hess_calc,
        modules_to_zero_grad=(pred_model,) if pred_model is not None else (),
    )
