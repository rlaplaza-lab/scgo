"""UMA (Universal Models for Atoms) calculator via fairchem-core."""

from __future__ import annotations

import threading
from types import SimpleNamespace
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
    normalize_pbc_tensor,
    normalize_torch_dtype_name,
    resolve_torch_device,
    resolve_torch_dtype,
)
from scgo.constants import DEFAULT_UMA_MODEL, DEFAULT_UMA_TASK
from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_mace_uma_not_both_installed,
    infer_model_name_from_calculator,
    package_version_at_least,
)

logger = get_logger(__name__)

_FAIRCHEM_PATCH_LOCK = threading.Lock()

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
        dtype_key = normalize_torch_dtype_name(dtype, label="UMA Hessian")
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

    with _FAIRCHEM_PATCH_LOCK:
        return _ensure_fairchem_torchsim_pbc_compat_locked(fti, torch)


def _ensure_fairchem_torchsim_pbc_compat_locked(fti: Any, torch: Any) -> bool:
    if getattr(fti, "_scgo_pbc_070_patched", False):
        return True
    orig = getattr(fti, "_simstate_to_atomicdata_batch", None)
    if not callable(orig):
        return False
    has_file = getattr(fti, "__file__", None) is not None
    if has_file and getattr(fti, "_scgo_pbc_070_checked", False):
        return False
    if has_file and package_version_at_least("fairchem-core", "2.27.0") is True:
        fti._scgo_pbc_070_checked = True
        return False

    probe_cell = (
        torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(2, 3, 3).contiguous()
    )
    probe_pbc = torch.tensor(
        [[False, False, False], [True, True, False]], dtype=torch.bool
    )
    try:
        from torch_sim.state import SimState  # type: ignore

        probe_state: Any = SimState(
            positions=torch.zeros((2, 3), dtype=torch.float32),
            masses=torch.ones(2, dtype=torch.float32),
            cell=probe_cell,
            pbc=probe_pbc,
            atomic_numbers=torch.tensor([1, 1], dtype=torch.long),
            system_idx=torch.tensor([0, 1], dtype=torch.long),
        )
    except ImportError:
        probe_state = SimpleNamespace(
            positions=torch.zeros((2, 3), dtype=torch.float32),
            atomic_numbers=torch.tensor([1, 1], dtype=torch.long),
            system_idx=torch.tensor([0, 1], dtype=torch.long),
            n_systems=2,
            cell=probe_cell,
            row_vector_cell=probe_cell,
            pbc=probe_pbc,
            has_extras=lambda _k: False,
        )

    needs_patch = False
    try:
        res = orig(probe_state, None, torch.float32)
    except (RuntimeError, TypeError, AttributeError, ValueError, KeyError) as exc:
        msg = str(exc).lower()
        if isinstance(exc, RuntimeError) and (
            "expand" in msg or "number of sizes" in msg or "size" in msg
        ):
            needs_patch = True
        elif getattr(fti, "__file__", None) is not None:
            needs_patch = package_version_at_least("fairchem-core", "2.27.0") is False
            if needs_patch:
                logger.warning(
                    "FairChem TorchSim PBC probe failed unexpectedly (%s); "
                    "applying 2D-PBC compatibility patch for fairchem-core < 2.27.0",
                    exc,
                )
            else:
                logger.debug(
                    "FairChem TorchSim PBC probe failed (%s); skipping compat patch",
                    exc,
                )
    else:
        pbc_out = getattr(res, "pbc", None)
        if isinstance(pbc_out, torch.Tensor) and tuple(pbc_out.shape) != (2, 3):
            needs_patch = True
    if not needs_patch:
        if has_file:
            fti._scgo_pbc_070_checked = True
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
        pbc = normalize_pbc_tensor(sim_state.pbc, n_systems, positions.device)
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


def _build_borrowed_fairchem_model(
    *,
    fairchem_cls: Any,
    predictor: Any,
    task_name: Any,
    device: Any,
    model_name: str | None = None,
) -> Any:
    """Instantiate a minimal ``ModelInterface`` wrapper around a live FairChem predictor."""
    import torch
    from torch_sim.models.interface import ModelInterface  # type: ignore

    class _BorrowedFairChemModel(ModelInterface):  # type: ignore[misc]
        """Minimal ``ModelInterface`` subclass delegating to an existing FairChem predictor."""

        def __init__(self) -> None:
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

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            import fairchem.core.calculate.torchsim_interface as fti  # type: ignore

            pred_dtype = getattr(self.predictor, "dtype", None)
            if not isinstance(pred_dtype, torch.dtype):
                pred_dtype = torch.float32
            batch = fti._simstate_to_atomicdata_batch(
                state, self.task_name, target_dtype=pred_dtype
            )
            preds = self.predictor.predict(batch)
            out: dict[str, Any] = {
                "energy": preds["energy"]
                .detach()
                .reshape(state.n_systems)
                .to(device=self._device, dtype=self._dtype),
            }
            if self._compute_forces and "forces" in preds:
                out["forces"] = (
                    preds["forces"].detach().to(device=self._device, dtype=self._dtype)
                )
            return out

    if isinstance(fairchem_cls, type):
        sub_cls = type(
            "_BorrowedFairChemModel",
            (_BorrowedFairChemModel, fairchem_cls),
            {},
        )
        return sub_cls()
    return _BorrowedFairChemModel()


def try_extract_torchsim_model_from_uma_calculator(
    calculator: Calculator,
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

    inner = getattr(calculator, "_inner", None) or calculator
    predictor = getattr(inner, "predictor", None)
    if predictor is None:
        return None

    task_name = getattr(calculator, "task_name", None)
    if task_name is None:
        task_name = getattr(inner, "task_name", None)

    raw_model_name = getattr(calculator, "model_name", None)
    model_name = (
        raw_model_name.strip()
        if isinstance(raw_model_name, str) and raw_model_name.strip()
        else infer_uma_model_name_from_calculator(calculator)
    )

    try:
        device_raw = getattr(calculator, "device", None)
        if device_raw is None:
            device_raw = getattr(predictor, "device", None)
        device = torch.device(
            resolve_torch_device(device_raw, allow_mps=False, backend_name="UMA")
        )
        return _build_borrowed_fairchem_model(
            fairchem_cls=FairChemModel,
            predictor=predictor,
            task_name=task_name,
            device=device,
            model_name=model_name,
        )
    except (AttributeError, TypeError, RuntimeError, SCGOValidationError) as exc:
        logger.debug(
            "Could not build a TorchSim FairChemModel wrapper from the live UMA "
            "calculator (%s); TorchSim will reload the checkpoint",
            exc,
        )
        return None


def _normalize_uma_hessian_dtype(dtype: object) -> str:
    return normalize_torch_dtype_name(dtype, label="UMA Hessian")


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
