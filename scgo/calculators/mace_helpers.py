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
from typing import Any, ClassVar

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from scgo.calculators.dispersion import (
    DISPERSION_UNSET,
    MATPES_R2SCAN_MODEL,
    MATPES_R2SCAN_URL,
    DispersionXC,
    add_r2scan_d3_hessian,
    make_r2scan_d3_model,
    r2scan_d3_energy_forces,
    resolve_mace_dispersion_xc,
)
from scgo.calculators.inner_calculator import (
    InnerDelegatingCalculator,
    evaluate_analytical_hessian,
    prepare_hessian_atoms,
)
from scgo.calculators.torch_device import (
    normalize_torch_dtype_name,
    resolve_torch_device,
    torch,
)
from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_mace_uma_not_both_installed,
    missing_mlip_extra_msg,
    suppress_torch_force_no_weights_only_load_env,
)

logger = get_logger(__name__)

_TORCH_LOAD_LOCK = threading.RLock()
_TORCH_LOAD_LOCAL = threading.local()
_TORCH_LOAD_ACTIVE_COUNT = 0
_TORCH_LOAD_ORIG: Any | None = None


def _make_scoped_torch_load(orig: Any) -> Any:
    """Return a wrapper over ``orig`` honoring per-thread ``weights_only=False``."""

    def _scoped_torch_load(*args: Any, **kwargs: Any) -> Any:
        if getattr(_TORCH_LOAD_LOCAL, "depth", 0) > 0:
            kwargs.setdefault("weights_only", False)
        return orig(*args, **kwargs)

    return _scoped_torch_load


@contextmanager
def torch_load_weights_only_false() -> Iterator[None]:
    """Temporarily default ``torch.load(..., weights_only=False)`` on this thread.

    MACE checkpoints and e3nn ``constants.pt`` pickle full graphs / custom
    globals; PyTorch 2.6+ defaults ``weights_only=True`` and rejects them.
    The ``torch.load`` wrapper is thread-scoped and reentrant: only threads
    currently inside this context get ``weights_only=False`` defaulted, other
    threads see the unmodified ``torch.load`` behavior, and the original
    function is restored once the last active thread exits. Note that
    :func:`suppress_torch_force_no_weights_only_load_env` still temporarily
    clears and restores the process-global ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD``
    variable in ``os.environ`` while active. SCGO only loads foundation
    checkpoints from trusted sources (same policy as upstream MACE).
    """
    global _TORCH_LOAD_ACTIVE_COUNT, _TORCH_LOAD_ORIG
    with suppress_torch_force_no_weights_only_load_env():
        if torch is None:
            yield
            return

        with _TORCH_LOAD_LOCK:
            if _TORCH_LOAD_ACTIVE_COUNT == 0:
                _TORCH_LOAD_ORIG = torch.load
                torch.load = _make_scoped_torch_load(_TORCH_LOAD_ORIG)
            _TORCH_LOAD_ACTIVE_COUNT += 1
            _TORCH_LOAD_LOCAL.depth = getattr(_TORCH_LOAD_LOCAL, "depth", 0) + 1
        try:
            yield
        finally:
            with _TORCH_LOAD_LOCK:
                _TORCH_LOAD_LOCAL.depth = max(
                    0, getattr(_TORCH_LOAD_LOCAL, "depth", 1) - 1
                )
                _TORCH_LOAD_ACTIVE_COUNT = max(0, _TORCH_LOAD_ACTIVE_COUNT - 1)
                if _TORCH_LOAD_ACTIVE_COUNT == 0 and _TORCH_LOAD_ORIG is not None:
                    torch.load = _TORCH_LOAD_ORIG
                    _TORCH_LOAD_ORIG = None


_MISSING_MACE_MSG = missing_mlip_extra_msg("mace-torch", "mace")

# Defer importing ``mace``/``e3nn`` until ``MACE.__init__`` so importing
# ``mace_helpers`` stays fast and works without ``[mace]``; keep module-level
# ``mace_mp`` so tests can monkeypatch it directly.
_MACE_MP_UNLOADED = object()
mace_mp: Any = _MACE_MP_UNLOADED


def _resolve_mace_mp() -> Any:
    """Import ``mace.calculators.mace_mp`` lazily (honoring test monkeypatches)."""
    global mace_mp
    if mace_mp is _MACE_MP_UNLOADED:
        try:
            with torch_load_weights_only_false():
                from mace.calculators import mace_mp as _mace_mp
            mace_mp = _mace_mp
        except ImportError:
            mace_mp = None
    if mace_mp is None:
        raise SCGOConfigurationError(_MISSING_MACE_MSG)
    return mace_mp


class MaceUrls(StrEnum):
    """Checkpoint download URLs for MACE models."""

    mace_mp_small = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model"
    mace_mp_0b_small = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b/mace_agnesi_small.model"
    mace_mpa_medium = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
    mace_off_small = "https://github.com/ACEsuit/mace-off/blob/main/mace_off23/MACE-OFF23_small.model?raw=true"
    mace_matpes_0 = MATPES_R2SCAN_URL

    @classmethod
    def resolve(cls, model_name: str) -> str:
        """Resolve a ``MaceUrls`` member name to its URL, else return ``model_name``."""
        return cls[model_name] if model_name in cls.__members__ else model_name


class MACE(InnerDelegatingCalculator):
    """A wrapper for MACE foundation-model calculators for global optimization.

    This class simplifies the initialization of a MACE calculator, handling
    automatic device selection (CUDA/MPS/CPU) and model loading. It serves as a
    standard ASE-compliant calculator, making it easy to integrate MACE into
    global optimization workflows.

    """

    _DEFAULT_IMPLEMENTED_PROPERTIES: ClassVar[tuple[str, ...]] = ("energy", "forces")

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
        mace_mp_fn = _resolve_mace_mp()
        self.dispersion_xc = resolve_mace_dispersion_xc(model_name, dispersion_xc)
        selected_device = resolve_torch_device(
            device, allow_mps=True, backend_name="MACE"
        )
        normalized_dtype = normalize_torch_dtype_name(default_dtype, label="MACE")

        model_selector = MaceUrls.resolve(model_name)

        super().__init__(**kwargs)
        self.model_name = model_name
        self.default_dtype = normalized_dtype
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
            inner = mace_mp_fn(
                model=model_selector,
                device=selected_device,
                default_dtype=normalized_dtype,
            )
        self._install_inner(inner)
        # D3 only augments energy/forces; do not advertise inner-only properties.
        self.implemented_properties = list(self._DEFAULT_IMPLEMENTED_PROPERTIES)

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
        # Keep only D3-augmented properties; drop un-dispersed inner keys
        # (e.g. "stress", "energies") so direct calc.results reads stay consistent.
        results: dict[str, Any] = {}
        if self.results.get("energy") is not None:
            results["energy"] = float(self.results["energy"]) + d3_energy
        if self.results.get("free_energy") is not None:
            results["free_energy"] = float(self.results["free_energy"]) + d3_energy
        if has_forces:
            forces = np.array(self.results["forces"], dtype=np.float64, copy=True)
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
        return _eval_mace_hessian_with_d3(
            self._inner,
            clean,
            device=self.device,
            d3_owner=self,
            reuse_f64_model=(
                normalize_torch_dtype_name(self.default_dtype, label="MACE")
                == "float64"
            ),
        )


def _eval_mace_hessian_with_d3(
    mace_calc: Any,
    clean: Atoms,
    *,
    device: Any,
    d3_owner: Any,
    reuse_f64_model: bool = False,
) -> np.ndarray:
    """Evaluate analytical MACE Hessian and add r²SCAN-D3 contribution when enabled."""
    get_hess = getattr(mace_calc, "get_hessian", None)
    if not callable(get_hess):
        raise NotImplementedError(
            "Underlying MACECalculator does not implement get_hessian()."
        )
    modules = list(getattr(mace_calc, "models", ()) or ())
    single_mod = getattr(mace_calc, "model", None)
    if single_mod is not None and single_mod not in modules:
        modules.append(single_mod)
    h_mace = evaluate_analytical_hessian(
        lambda: get_hess(atoms=clean),
        len(clean),
        device=device,
        calculator_to_reset=mace_calc,
        modules_to_zero_grad=modules,
    )
    return add_r2scan_d3_hessian(
        d3_owner, clean, h_mace, reuse_f64_model=reuse_f64_model
    )


def _extract_mace_models_sequence(mace_calc: object) -> list[object] | None:
    """Return ``mace_calc.models`` as a list when it is a list/tuple/ModuleList."""
    models = getattr(mace_calc, "models", None)
    if isinstance(models, (list, tuple)) or (
        torch is not None and isinstance(models, torch.nn.ModuleList)
    ):
        return list(models)
    return None


def is_mace_committee_calculator(calculator: Calculator) -> bool:
    """Return True if ``calculator`` wraps a multi-model MACE committee."""
    from scgo.utils.torchsim_policy import _iter_wrapped_calculators

    for mace_calc in _iter_wrapped_calculators(calculator):
        models = _extract_mace_models_sequence(mace_calc)
        if models is not None and len(models) > 1:
            return True
    return False


def try_extract_torchsim_model_from_mace_calculator(
    calculator: Calculator,
) -> object | None:
    """Return the raw MACE torch module already loaded on an ASE MACE calculator.

    Accepts either SCGO's :class:`MACE` wrapper (unwrapping ``_inner``) or a
    raw ASE ``MACECalculator`` directly. Returns ``None`` when the calculator
    exposes no module (the caller then lets TorchSim reload the checkpoint);
    TorchSim wraps the module in ``MaceModel`` before use.

    Raises:
        SCGOValidationError: When ``calculator`` is a multi-model MACE
            committee (``len(models) > 1``), which TorchSim ``MaceModel``
            cannot represent without silently dropping ensemble members.
    """
    from scgo.utils.torchsim_policy import _iter_wrapped_calculators

    for mace_calc in _iter_wrapped_calculators(calculator):
        models = _extract_mace_models_sequence(mace_calc)
        if models:
            if len(models) > 1:
                raise SCGOValidationError(
                    f"TorchSim MaceModel only supports a single MACE model, "
                    f"but the supplied MACE calculator holds a {len(models)}-model "
                    f"committee. Disable TorchSim (use_torchsim=False / "
                    f"AseBatchRelaxer) to preserve ensemble averaging."
                )
            return models[0]
        model = getattr(mace_calc, "model", None)
        if model is not None:
            return model
    return None
