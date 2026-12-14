"""UMA (Universal Models for Atoms) calculator via fairchem-core."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator

from scgo.calculators.inner_calculator import (
    InnerDelegatingCalculator,
    finalize_analytical_hessian,
    prepare_hessian_atoms,
)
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
        self._hessian_calcs: dict[str, Any] = {}
        self._install_inner(
            FAIRChemCalculator.from_model_checkpoint(
                model_name,
                task_name=task_name,
                inference_settings=inference_settings,
                device=dev,
            )
        )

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
        dtype_key = _normalize_uma_hessian_dtype(dtype)
        hess_calc = self._hessian_calcs.get(dtype_key)
        if hess_calc is None:
            raw_task = self.task_name or getattr(self._inner, "task_name", None)
            hess_calc = build_uma_hessian_calculator(
                self.model_name,
                task_name=raw_task,
                device=self.device,
                dtype=dtype_key,
            )
            self._hessian_calcs[dtype_key] = hess_calc
        return compute_uma_analytical_hessian(hess_calc, clean, device=self.device)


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


def ensure_fairchem_torchsim_pbc_compat() -> bool:
    """Patch ``fairchem-core<=2.26`` for ``torch-sim>=0.7`` per-system ``pbc``.

    Upstream PR ``facebookresearch/fairchem#2421`` updates
    ``_simstate_to_atomicdata_batch`` to read ``sim_state.pbc`` with shape
    ``(n_systems, 3)`` instead of assuming ``(3,)``. Self-disables once
    ``fairchem-core`` ships that change.
    """
    try:
        import fairchem.core.calculate.torchsim_interface as fti  # type: ignore
        import torch
    except ImportError:
        return False

    if getattr(fti, "_scgo_pbc_070_patched", False):
        return True
    orig = getattr(fti, "_simstate_to_atomicdata_batch", None)
    if not callable(orig):
        return False
    try:
        src = inspect.getsource(orig)
    except (OSError, TypeError):
        return False
    if "pbc.unsqueeze(0)" not in src:
        return False

    def _simstate_to_atomicdata_batch_compat(
        sim_state: Any,
        task_name: Any,
        target_dtype: Any = torch.float32,
    ) -> Any:
        positions = sim_state.positions.to(target_dtype)
        atomic_numbers = sim_state.atomic_numbers.long()
        n_atoms_per_system = torch.bincount(sim_state.system_idx)
        n_systems = sim_state.n_systems
        if sim_state.cell is not None:
            cell = sim_state.row_vector_cell.to(target_dtype)
        else:
            cell = (
                torch.eye(3, dtype=target_dtype, device=positions.device)
                .unsqueeze(0)
                .expand(n_systems, -1, -1)
            )
        pbc = sim_state.pbc.bool()
        if pbc.ndim == 1:
            pbc = pbc.unsqueeze(0).expand(n_systems, 3)
        if torch.any(pbc):
            cell_col = cell.transpose(-2, -1)
            positions = fti.pbc_wrap_batched(
                positions, cell_col, sim_state.system_idx, pbc
            )
        charge = (
            sim_state.charge.long()
            if sim_state.has_extras("charge")
            else torch.zeros(n_systems, dtype=torch.long, device=positions.device)
        )
        spin = (
            sim_state.spin.long()
            if sim_state.has_extras("spin")
            else torch.zeros(n_systems, dtype=torch.long, device=positions.device)
        )
        batched_dict: dict[str, Any] = {
            "pos": positions,
            "atomic_numbers": atomic_numbers,
            "cell": cell,
            "pbc": pbc,
            "natoms": n_atoms_per_system,
            "edge_index": torch.empty(
                (2, 0), dtype=torch.long, device=positions.device
            ),
            "cell_offsets": torch.empty(
                (0, 3), dtype=target_dtype, device=positions.device
            ),
            "nedges": torch.zeros(n_systems, dtype=torch.long, device=positions.device),
            "charge": charge,
            "spin": spin,
            "fixed": torch.zeros_like(atomic_numbers, dtype=torch.long),
            "tags": torch.zeros_like(atomic_numbers, dtype=torch.long),
            "batch": sim_state.system_idx.long(),
            "sid": [""] * n_systems,
        }
        if task_name is not None:
            task_str = task_name if isinstance(task_name, str) else task_name.value
            batched_dict["dataset"] = [task_str] * n_systems
        atomic_data_batch = fti.AtomicData.from_dict(batched_dict)
        natoms_list = n_atoms_per_system.tolist()
        n_atoms_cumsum = torch.cumsum(n_atoms_per_system, dim=0).tolist()
        slices: dict[str, list[int]] = {}
        cumsum: dict[str, list[int]] = {}
        cat_dims: dict[str, int] = {}
        for key, value in batched_dict.items():
            if key == "batch" or not isinstance(value, torch.Tensor):
                continue
            cat_dims[key] = atomic_data_batch.__cat_dim__(key, value) or 0
            if "index" in key or key == "cell_offsets":
                slices[key] = [0] * (n_systems + 1)
                cumsum[key] = [0, *n_atoms_cumsum]
            elif key in ("cell", "pbc", "charge", "spin", "natoms", "nedges"):
                slices[key] = list(range(n_systems + 1))
                cumsum[key] = [0] * (n_systems + 1)
            else:
                slices[key] = [0, *n_atoms_cumsum]
                cumsum[key] = [0] * (n_systems + 1)
        atomic_data_batch.assign_batch_stats(slices, cumsum, cat_dims, natoms_list)
        return atomic_data_batch.contiguous()

    fti._simstate_to_atomicdata_batch = _simstate_to_atomicdata_batch_compat
    fti._scgo_pbc_070_patched = True
    return True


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

    ensure_fairchem_torchsim_pbc_compat()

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


def _normalize_uma_hessian_dtype(dtype: object) -> str:
    name = str(dtype).removeprefix("torch.").strip().lower()
    if name not in {"float32", "float64"}:
        raise SCGOValidationError(
            f"Unsupported UMA Hessian dtype {dtype!r}; expected 'float32' or 'float64'."
        )
    return name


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
        import torch
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit.api.inference import (  # type: ignore
            InferenceSettings,
        )
    except ImportError as e:
        raise SCGOConfigurationError(_MISSING_FAIRCHEM_MSG) from e

    dtype_key = _normalize_uma_hessian_dtype(dtype)
    dev = resolve_torch_device(device, allow_mps=False, backend_name="UMA")
    resolved_task = _resolve_uma_hessian_task(model_name, task_name)
    validate_uma_task(model_name, resolved_task)
    torch_dt = torch.float64 if dtype_key == "float64" else torch.float32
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
) -> np.ndarray:
    """Evaluate and clean up an analytical ``(3N, 3N)`` Hessian on ``hess_calc``."""
    n = len(atoms)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if atoms.constraints:
        clean = atoms.copy()
        clean.constraints = []
    else:
        clean = atoms
    raw_h = hess_calc.get_property("hessian", clean)
    predictor = getattr(hess_calc, "predictor", None)
    pred_model = getattr(predictor, "model", None)
    return finalize_analytical_hessian(
        raw_h,
        n,
        device=device,
        results_to_clear=getattr(hess_calc, "results", None),
        modules_to_zero_grad=(pred_model,) if pred_model is not None else (),
    )
