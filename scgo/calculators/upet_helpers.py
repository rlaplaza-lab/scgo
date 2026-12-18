"""UPET (Universal Models for Advanced Atomistic Simulations) calculator."""

from __future__ import annotations

import functools
import importlib
import inspect
import itertools
import threading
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


def _patch_metatomic_neighbors_module(mod_name: str) -> None:
    """Backport mixed-PBC vesin routing and contiguous Warp inputs to metatomic."""
    try:
        mod: Any = importlib.import_module(mod_name)
    except ImportError:
        return
    compute_nvalchemi = getattr(mod, "_compute_requested_neighbors_nvalchemi", None)
    orig_nl = getattr(mod, "nvalchemi_neighbor_list", None)
    if (
        callable(orig_nl)
        and callable(compute_nvalchemi)
        and not getattr(mod, "_scgo_contiguous_nvalchemi_compat", False)
    ):
        try:
            nl_src = inspect.getsource(compute_nvalchemi)
        except (OSError, TypeError):
            nl_src = ""
        if "cell.contiguous()" not in nl_src:

            @functools.wraps(orig_nl)
            def _contiguous_nvalchemi_nl(
                positions: Any,
                cutoff: Any,
                *args: Any,
                cell: Any = None,
                pbc: Any = None,
                **kwargs: Any,
            ) -> Any:
                pos_c = (
                    positions.contiguous()
                    if hasattr(positions, "contiguous")
                    else positions
                )
                cell_c = cell.contiguous() if hasattr(cell, "contiguous") else cell
                pbc_c = pbc.contiguous() if hasattr(pbc, "contiguous") else pbc
                return orig_nl(pos_c, cutoff, *args, cell=cell_c, pbc=pbc_c, **kwargs)

            mod.__dict__["nvalchemi_neighbor_list"] = _contiguous_nvalchemi_nl
        mod.__dict__["_scgo_contiguous_nvalchemi_compat"] = True

    calc_cls = getattr(mod, "AllNeighborsCalculator", None)
    if calc_cls is None or getattr(calc_cls, "_scgo_mixed_pbc_compat", False):
        return
    orig_compute = getattr(calc_cls, "compute", None)
    if orig_compute is None:
        return
    try:
        src = inspect.getsource(orig_compute)
    except (OSError, TypeError):
        src = ""
    if "system.pbc" in src:
        calc_cls._scgo_mixed_pbc_compat = True
        return

    has_nvalchemi = bool(getattr(mod, "HAS_NVALCHEMIOPS", False))
    compute_vesin = getattr(mod, "_compute_requested_neighbors_vesin", None)
    if not callable(compute_nvalchemi) or not callable(compute_vesin):
        return

    @functools.wraps(orig_compute)
    def _compat_compute(self: Any, systems: Any) -> Any:
        can_use_nvalchemi = has_nvalchemi and all(
            system.device.type == "cuda"
            and (bool(system.pbc.all()) or not bool(system.pbc.any()))
            for system in systems
        )
        if can_use_nvalchemi:
            systems = compute_nvalchemi(
                systems=systems,
                requested_options=self._full_nl_options,
            )
        else:
            systems = compute_vesin(
                systems=systems,
                calculators=self._full_vesin_calculators,
            )
        return compute_vesin(
            systems=systems,
            calculators=self._half_vesin_calculators,
        )

    calc_cls.compute = _compat_compute
    calc_cls._scgo_mixed_pbc_compat = True


def _patch_metatomic_torchsim_pbc() -> None:
    """Backport per-system ``(n_systems, 3)`` ``SimState.pbc`` to ``metatomic-torchsim < 0.1.9``."""
    try:
        mod: Any = importlib.import_module("metatomic_torchsim._model")
    except ImportError:
        return
    model_cls = getattr(mod, "MetatomicModel", None)
    orig_system = getattr(mod, "System", None)
    if (
        model_cls is None
        or orig_system is None
        or getattr(model_cls, "_scgo_pbc_compat", False)
    ):
        return
    orig_forward = getattr(model_cls, "forward", None)
    if orig_forward is None:
        return
    try:
        src = inspect.getsource(orig_forward)
    except (OSError, TypeError):
        src = ""
    if "pbc.ndim == 1" in src:
        model_cls._scgo_pbc_compat = True
        return

    tls = threading.local()

    def _thread_local_system_shim(*args: Any, **kwargs: Any) -> Any:
        active = getattr(tls, "pbc_state", None)
        if active is None:
            return orig_system(*args, **kwargs)
        pbc_2d, counter = active
        idx = next(counter)
        sys_pbc = pbc_2d[idx]
        kwargs["cell"] = (kwargs["cell"] * sys_pbc.unsqueeze(-1)).contiguous()
        kwargs["pbc"] = sys_pbc.contiguous()
        return orig_system(*args, **kwargs)

    mod.System = _thread_local_system_shim

    @functools.wraps(orig_forward)
    def _compat_forward(self: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
        import torch

        pbc = state.pbc
        if isinstance(pbc, bool):
            pbc_t = torch.tensor(
                [pbc, pbc, pbc], dtype=torch.bool, device=state.cell.device
            )
        elif isinstance(pbc, torch.Tensor):
            pbc_t = pbc.bool()
        else:
            pbc_t = torch.as_tensor(pbc, dtype=torch.bool, device=state.cell.device)
        n_systems = int(state.row_vector_cell.shape[0])
        pbc_2d = pbc_t.expand(n_systems, 3) if pbc_t.ndim == 1 else pbc_t
        prev_state = getattr(tls, "pbc_state", None)
        tls.pbc_state = (pbc_2d, itertools.count())
        try:
            return orig_forward(self, state, *args, **kwargs)
        finally:
            tls.pbc_state = prev_state

    model_cls.forward = _compat_forward
    model_cls._scgo_pbc_compat = True


def ensure_metatomic_torchsim_compat() -> None:
    """Ensure installed ``metatomic-ase`` / ``metatomic-torchsim`` work with TorchSim 0.7.0.

    ``upet==0.3.1`` pins ``metatrain<2026.5`` (``metatensor-learn<0.6``), which
    resolves ``metatomic-ase==0.1.4`` and ``metatomic-torchsim==0.1.7`` alongside
    ``torch-sim-atomistic==0.7.0``. This helper backports the upstream ``0.1.5``
    / ``0.1.9`` per-system ``(n_systems, 3)`` ``SimState.pbc``, non-periodic cell
    row zeroing, and mixed-PBC ``vesin`` neighbor-list routing, and automatically
    becomes a no-op once ``metatomic-ase>=0.1.5`` and ``metatomic-torchsim>=0.1.9``
    are installed.
    """
    _patch_metatomic_neighbors_module("metatomic_ase._neighbors")
    _patch_metatomic_neighbors_module("metatomic_torchsim._neighbors")
    _patch_metatomic_torchsim_pbc()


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
        ensure_metatomic_torchsim_compat()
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
        self._hessian_mm: Any | None = None
        self._install_inner(
            UPETCalculator(
                model=model_name if checkpoint_path is None else None,
                version=version,
                device=dev,
                checkpoint_path=checkpoint_path,
                non_conservative=non_conservative,
            )
        )

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical UPET backpropagation ``(3N, 3N)`` Hessian in eV/Å².

        Reuses the live ``AtomisticModel`` in memory (no checkpoint reload). For
        conservative models (``non_conservative=False``), computes exact second
        derivatives ``d²E / dx_i dx_j``; for ``non_conservative=True`` models,
        computes the symmetrized analytical force Jacobian ``-dF_i / dx_j``.
        """
        clean = prepare_hessian_atoms(self, atoms)
        if clean is None:
            return np.zeros((0, 0), dtype=np.float64)
        if self._hessian_mm is None:
            self._hessian_mm = try_extract_torchsim_model_from_upet_calculator(self)
            if self._hessian_mm is None:
                meta_calc = _unwrap_metatomic_ase_calculator(self._inner)
                atomistic = (
                    getattr(meta_calc, "model", None) if meta_calc is not None else None
                )
                if inspect.ismethod(atomistic):
                    try:
                        atomistic = atomistic()
                    except TypeError:
                        atomistic = None
                if atomistic is not None:
                    req_fn = getattr(atomistic, "requested_inputs", None)
                    extra_reqs = req_fn() if callable(req_fn) else {}
                    if extra_reqs:
                        raise NotImplementedError(
                            "Analytical UPET Hessian is not supported for models "
                            f"requesting extra inputs ({list(extra_reqs)}); "
                            "falling back to central finite differences."
                        )
                raise SCGOConfigurationError(
                    "Could not extract MetatomicModel from UPET calculator for get_hessian()."
                )
        return compute_metatomic_analytical_hessian(self._hessian_mm, clean)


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
    ensure_metatomic_torchsim_compat()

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


def compute_metatomic_analytical_hessian(
    metatomic_model: Any,
    atoms: Atoms,
) -> np.ndarray:
    """Compute analytical ``(3N, 3N)`` Hessian (eV/Å²) directly on a ``MetatomicModel``."""
    try:
        import torch
        from metatomic.torch import System  # type: ignore
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError as e:
        raise SCGOConfigurationError(_MISSING_UPET_MSG) from e

    n = len(atoms)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    ensure_metatomic_torchsim_compat()
    model_device = metatomic_model._device
    model_dtype = metatomic_model._dtype
    pos_t = torch.tensor(
        atoms.get_positions(),
        dtype=model_dtype,
        device=model_device,
        requires_grad=True,
    )
    types_t = torch.tensor(atoms.numbers, dtype=torch.int32, device=model_device)
    pbc_t = torch.tensor(
        [bool(x) for x in atoms.pbc], dtype=torch.bool, device=model_device
    )
    cell_raw = torch.tensor(
        np.asarray(atoms.cell.array), dtype=model_dtype, device=model_device
    )
    cell_t = (cell_raw * pbc_t.unsqueeze(-1)).contiguous()

    # PyTorch Flash/Efficient SDPA kernels do not implement double-backward;
    # SDPBackend.MATH provides exact second derivatives on both CUDA and CPU.
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        sys_obj = System(positions=pos_t, types=types_t, cell=cell_t, pbc=pbc_t)
        [sys_obj] = metatomic_model._nl_calculators.compute(systems=[sys_obj])
        outs = metatomic_model._model(
            systems=[sys_obj],
            options=metatomic_model._evaluation_options,
            check_consistency=False,
        )
        if not bool(getattr(metatomic_model, "_nc_forces", False)):
            e_val = outs[metatomic_model._energy_key].block().values.sum()
            grad1 = torch.autograd.grad(e_val, pos_t, create_graph=True)[0].reshape(-1)
        else:
            f_nc = outs[metatomic_model._nc_forces_key].block().values.reshape(-1, 3)
            f_nc = f_nc - f_nc.mean(dim=0, keepdim=True)
            grad1 = (-f_nc).reshape(-1)
        n_dof = int(grad1.numel())
        rows: list[torch.Tensor] = []
        for idx in range(n_dof):
            g_row = torch.autograd.grad(
                grad1[idx],
                pos_t,
                retain_graph=(idx < n_dof - 1),
                create_graph=False,
            )[0]
            rows.append(g_row.detach().reshape(-1))
        h_raw = torch.stack(rows, dim=0).detach().cpu().numpy()

    del pos_t, sys_obj, outs, grad1, rows
    atomistic_mod = getattr(metatomic_model, "_model", None)
    return finalize_analytical_hessian(
        h_raw,
        n,
        device=model_device,
        modules_to_zero_grad=(atomistic_mod,) if atomistic_mod is not None else (),
    )
