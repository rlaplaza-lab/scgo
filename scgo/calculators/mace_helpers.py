"""MACE machine learning potential wrapper for cluster optimization.

This module provides a simplified wrapper around the MACE foundation models
loaded through ``mace_mp``, handling device selection and initialization for
seamless integration with global optimization workflows.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    DispersionXC,
    make_r2scan_d3_model,
    r2scan_d3_energy_forces,
    r2scan_d3_hessian,
    resolve_mace_dispersion_xc,
)
from scgo.calculators.inner_calculator import (
    InnerDelegatingCalculator,
    finalize_analytical_hessian,
    prepare_hessian_atoms,
)
from scgo.calculators.torch_device import resolve_torch_device
from scgo.exceptions import SCGOConfigurationError
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_mace_uma_not_both_installed,
    infer_model_name_from_calculator,
)

torch: Any
try:
    import torch as _torch

    torch = _torch
except ImportError:
    torch = None  # PyTorch unavailable; module still importable.

logger = get_logger(__name__)

_TORCH_LOAD_LOCK = threading.RLock()
_TORCH_LOAD_ACTIVE_DEPTH: dict[int, int] = {}
_TORCH_LOAD_ORIG: Any | None = None


def _scoped_torch_load(*args: Any, **kwargs: Any) -> Any:
    tid = threading.get_ident()
    with _TORCH_LOAD_LOCK:
        orig = _TORCH_LOAD_ORIG
        active = _TORCH_LOAD_ACTIVE_DEPTH.get(tid, 0) > 0
    if active:
        kwargs.setdefault("weights_only", False)
    if orig is None:  # pragma: no cover - defensive fallback
        return torch.load(*args, **kwargs)
    return orig(*args, **kwargs)


@contextmanager
def torch_load_weights_only_false() -> Iterator[None]:
    """Temporarily default ``torch.load(..., weights_only=False)`` on this thread.

    MACE checkpoints and e3nn ``constants.pt`` pickle full graphs / custom
    globals; PyTorch 2.6+ defaults ``weights_only=True`` and rejects them.
    Thread-safe and reentrant: only threads currently inside this context get
    ``weights_only=False`` defaulted, other threads see the unmodified
    ``torch.load`` behavior, and the original function is restored once the last
    active thread exits. SCGO only loads foundation checkpoints from trusted
    sources (same policy as upstream MACE).
    """
    global _TORCH_LOAD_ORIG
    if torch is None:
        yield
        return

    tid = threading.get_ident()
    with _TORCH_LOAD_LOCK:
        if not _TORCH_LOAD_ACTIVE_DEPTH:
            _TORCH_LOAD_ORIG = torch.load
            torch.load = _scoped_torch_load
        _TORCH_LOAD_ACTIVE_DEPTH[tid] = _TORCH_LOAD_ACTIVE_DEPTH.get(tid, 0) + 1
    try:
        yield
    finally:
        with _TORCH_LOAD_LOCK:
            remaining = _TORCH_LOAD_ACTIVE_DEPTH.get(tid, 1) - 1
            if remaining <= 0:
                _TORCH_LOAD_ACTIVE_DEPTH.pop(tid, None)
            else:
                _TORCH_LOAD_ACTIVE_DEPTH[tid] = remaining
            if not _TORCH_LOAD_ACTIVE_DEPTH and _TORCH_LOAD_ORIG is not None:
                torch.load = _TORCH_LOAD_ORIG
                _TORCH_LOAD_ORIG = None


_MISSING_MACE_MSG = (
    "mace-torch is not installed. Install with: pip install 'scgo[mace]' "
    "(do not combine with the [uma] or [upet] extras in the same environment)."
)

# Soft-import so ``import mace_helpers`` works without the [mace] extra
# (``_get_calculators`` / TorchSim helpers). Raise in ``MACE.__init__`` instead.
# e3nn still needs the torch.load patch for the duration of a successful import.
mace_mp: Any | None
try:
    with torch_load_weights_only_false():
        from mace.calculators import mace_mp as _mace_mp
    mace_mp = _mace_mp
except ImportError:
    mace_mp = None


class MaceUrls(StrEnum):
    """Checkpoint download URLs for MACE models."""

    mace_mp_small = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b/mace_agnesi_small.model"
    mace_mpa_medium = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
    mace_off_small = "https://github.com/ACEsuit/mace-off/blob/main/mace_off23/MACE-OFF23_small.model?raw=true"
    mace_matpes_0 = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-r2scan-omat-ft.model"


class MACE(InnerDelegatingCalculator):
    """A wrapper for MACE foundation-model calculators for global optimization.

    This class simplifies the initialization of a MACE calculator, handling
    automatic device selection (CUDA/MPS/CPU) and model loading. It serves as a
    standard ASE-compliant calculator, making it easy to integrate MACE into
    global optimization workflows.

    """

    implemented_properties: list[str] = ["energy", "forces"]

    def __init__(
        self,
        model_name: str = MATPES_R2SCAN_MODEL,
        device: str | None = None,
        default_dtype: str = "float64",
        dispersion_xc: DispersionXC = DISPERSION_UNSET,
        **kwargs,
    ):
        """Initializes the MACE calculator.

        Args:
            model_name: The name of the pretrained MACE model to use. Can be:
                - A MaceUrls enum member name (e.g., "mace_matpes_0")
                - A direct URL to a model file
                - A standard mace_mp model name (e.g., "small", "medium", "large")
                Defaults to "mace_matpes_0" (r2scan variant).
            device: The computing device to run the model on. If None, it will
                auto-detect CUDA or MPS (for Apple Silicon) and fall back to CPU
                if neither is available. Defaults to None.
            default_dtype: The default floating-point precision for calculations.
                "float64" is recommended for stable optimizations.
                Defaults to "float64".
            dispersion_xc: ``"r2scan"`` adds DFT-D3(BJ) on ``mace_matpes_0``
                (the default). ``None`` turns it off. Other checkpoints reject
                ``"r2scan"``.
            kwargs: Additional keyword arguments passed to the base ASE
                Calculator class.
        """
        ensure_mace_uma_not_both_installed()
        if mace_mp is None:
            raise SCGOConfigurationError(_MISSING_MACE_MSG)
        self.dispersion_xc = resolve_mace_dispersion_xc(model_name, dispersion_xc)
        selected_device = resolve_torch_device(
            device, allow_mps=True, backend_name="MACE"
        )

        # Resolve model name to URL if it's a MaceUrls enum member
        if model_name in MaceUrls.__members__:
            model_selector: str = MaceUrls[model_name]
        else:
            model_selector = model_name

        super().__init__(**kwargs)
        self.model_name = model_name
        self.default_dtype = default_dtype
        self._d3_model: Any | None = None
        self._d3_hessian_model: Any | None = None
        # Store the resolved device so downstream helpers (e.g. TorchSim model
        # extraction) can honour an explicit device="cpu" instead of guessing.
        self.device = selected_device

        logger.info(
            'Initializing MACE calculator ("%s" model) on device: "%s"',
            model_name,
            selected_device,
        )

        # Patch torch.load only while loading the checkpoint (PyTorch >=2.6).
        with torch_load_weights_only_false():
            inner = mace_mp(
                model=model_selector,
                device=selected_device,
                default_dtype=default_dtype,
            )
        self._install_inner(inner)
        # D3 only augments energy/forces; do not advertise inner-only properties.
        self.implemented_properties = list(type(self).implemented_properties)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Run MACE via the inner calculator, then add r²SCAN D3 if enabled."""
        if properties is None:
            properties = list(self.implemented_properties)
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        if self.dispersion_xc is None or atoms is None:
            return
        # Augment every energy/force entry populated in ``self.results`` by the
        # inner MACE calculator (which computes both even on single-property
        # ``get_forces()`` / ``get_potential_energy()`` calls) so subsequent
        # cached reads at the same geometry never see un-dispersed values.
        has_forces = self.results.get("forces") is not None
        has_energy = (
            self.results.get("energy") is not None
            or self.results.get("free_energy") is not None
        )
        if not has_energy and not has_forces:
            return

        d3_energy, d3_forces = self._dispersion_energy_forces(atoms)
        results = dict(self.results)
        if results.get("energy") is not None:
            results["energy"] = float(results["energy"]) + d3_energy
        if results.get("free_energy") is not None:
            results["free_energy"] = float(results["free_energy"]) + d3_energy
        if has_forces:
            forces = np.array(results["forces"], dtype=np.float64, copy=True)
            forces += d3_forces
            results["forces"] = forces
        self.results = results

    def _dispersion_energy_forces(self, atoms: Atoms) -> tuple[float, np.ndarray]:
        """r²SCAN DFT-D3(BJ) energy and forces for one structure."""
        if self._d3_model is None:
            self._d3_model = make_r2scan_d3_model(
                device=self.device,
                dtype=self.default_dtype,
                compute_stress=False,
            )
        return r2scan_d3_energy_forces(atoms, self._d3_model)

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical MACE backpropagation (+ r²SCAN-D3) ``(3N, 3N)`` Hessian in eV/Å²."""
        clean = prepare_hessian_atoms(self, atoms)
        if clean is None:
            return np.zeros((0, 0), dtype=np.float64)

        get_hess = getattr(self._inner, "get_hessian", None)
        if not callable(get_hess):
            raise SCGOConfigurationError(
                "Underlying MACECalculator does not implement get_hessian()."
            )
        modules = list(getattr(self._inner, "models", ()) or ())
        single_mod = getattr(self._inner, "model", None)
        if single_mod is not None:
            modules.append(single_mod)
        raw_hess = get_hess(atoms=clean)
        if isinstance(raw_hess, (list, tuple)) and len(raw_hess) > 0:
            raw_hess = np.mean(
                [np.asarray(h, dtype=np.float64) for h in raw_hess], axis=0
            )
        h_mace = finalize_analytical_hessian(
            raw_hess,
            len(clean),
            device=self.device,
            results_to_clear=getattr(self._inner, "results", None),
            calculator_to_reset=self._inner,
            modules_to_zero_grad=modules,
        )
        if self.dispersion_xc is None:
            return h_mace
        if self._d3_hessian_model is None:
            self._d3_hessian_model = make_r2scan_d3_model(
                device=self.device,
                dtype="float64",
                compute_stress=False,
            )
        return h_mace + r2scan_d3_hessian(clean, self._d3_hessian_model)


def infer_mace_model_name_from_calculator(calculator: Calculator) -> str | None:
    """Return the MACE foundation model name from an ASE calculator, if known."""
    return infer_model_name_from_calculator(calculator, prefixes=("MACE-",))


def try_extract_torchsim_model_from_mace_calculator(
    calculator: Calculator,
) -> object | None:
    """Return the raw MACE torch module already loaded on an ASE MACE calculator.

    Accepts either SCGO's :class:`MACE` wrapper (unwrapping ``_inner``) or a
    raw ASE ``MACECalculator`` directly. Returns ``None`` when the calculator
    exposes no module (the caller then lets TorchSim reload the checkpoint);
    TorchSim wraps the module in ``MaceModel`` before use.
    """
    mace_calc = getattr(calculator, "_inner", None) or calculator
    if mace_calc is None:
        return None
    models = getattr(mace_calc, "models", None)
    if models:
        return models[0]
    return getattr(mace_calc, "model", None)
