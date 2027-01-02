"""UPET (Universal Models for Advanced Atomistic Simulations) calculator."""

from __future__ import annotations

import functools
import importlib
import inspect
import itertools
import threading
import warnings
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from scgo.calculators.inner_calculator import (
    InnerDelegatingCalculator,
    evaluate_analytical_hessian,
    prepare_hessian_atoms,
)
from scgo.calculators.torch_device import (
    normalize_pbc_tensor,
    resolve_calculator_torch_device,
    resolve_torch_device,
)
from scgo.constants import DEFAULT_UPET_MODEL, DEFAULT_UPET_VERSION
from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.logging import get_logger
from scgo.utils.mlip_extras import (
    ensure_single_mlip_stack_installed,
    missing_mlip_extra_msg,
    package_version_at_least,
)

logger = get_logger(__name__)

_METATOMIC_PATCH_LOCK = threading.Lock()

_MISSING_UPET_MSG = missing_mlip_extra_msg("upet", "upet")


def _patch_metatomic_neighbors_module(mod_name: str) -> None:
    """Backport mixed-PBC vesin routing and contiguous Warp inputs to metatomic."""
    with _METATOMIC_PATCH_LOCK:
        _patch_metatomic_neighbors_module_locked(mod_name)


def _patch_metatomic_neighbors_module_locked(mod_name: str) -> None:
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

        def _as_contig(val: Any) -> Any:
            return val.contiguous() if hasattr(val, "contiguous") else val

        pos_indices: tuple[int, ...] = (0, 2, 3)
        try:
            pos_params = [
                p.name
                for p in inspect.signature(orig_nl).parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            found = tuple(
                i
                for i, name in enumerate(pos_params)
                if name in ("positions", "cell", "pbc")
            )
            if found:
                pos_indices = found
        except (TypeError, ValueError):
            pass

        # Calling .contiguous() on already-contiguous tensors is an O(1) no-op,
        # so wrap unconditionally without per-call Signature.bind overhead;
        # metatomic-torchsim 0.1.9 still passes non-contiguous transposed cells to Warp.
        @functools.wraps(orig_nl)
        def _contiguous_nvalchemi_nl(*args: Any, **kwargs: Any) -> Any:
            args_list = list(args)
            for idx in pos_indices:
                if idx < len(args_list):
                    args_list[idx] = _as_contig(args_list[idx])
            for key in ("positions", "cell", "pbc"):
                if key in kwargs:
                    kwargs[key] = _as_contig(kwargs[key])
            return orig_nl(*args_list, **kwargs)

        mod.__dict__["nvalchemi_neighbor_list"] = _contiguous_nvalchemi_nl
        mod.__dict__["_scgo_contiguous_nvalchemi_compat"] = True

    calc_cls = getattr(mod, "AllNeighborsCalculator", None)
    if getattr(mod, "__file__", None) is not None and (
        (
            mod_name.startswith("metatomic_ase")
            and package_version_at_least("metatomic-ase", "0.1.5") is True
        )
        or (
            mod_name.startswith("metatomic_torchsim")
            and package_version_at_least("metatomic-torchsim", "0.1.9") is True
        )
    ):
        if calc_cls is not None:
            calc_cls._scgo_mixed_pbc_compat = True
        return

    if calc_cls is None or getattr(calc_cls, "_scgo_mixed_pbc_compat", False):
        return
    orig_compute = getattr(calc_cls, "compute", None)
    if not callable(orig_compute):
        return

    has_nvalchemi = bool(getattr(mod, "HAS_NVALCHEMIOPS", False))
    compute_vesin = getattr(mod, "_compute_requested_neighbors_vesin", None)
    if not callable(compute_nvalchemi) or not callable(compute_vesin):
        return

    import torch

    @functools.wraps(orig_compute)
    def _compat_compute(self: Any, systems: Any) -> Any:
        can_use_nvalchemi = has_nvalchemi and all(
            system.device.type == "cuda" for system in systems
        )
        if can_use_nvalchemi and systems:
            if len(systems) == 1:
                pbc = systems[0].pbc
                can_use_nvalchemi = bool((pbc.all() | ~pbc.any()).item())
            else:
                pbcs = torch.stack([system.pbc for system in systems], dim=0)
                can_use_nvalchemi = bool(
                    (pbcs.all(dim=-1) | ~pbcs.any(dim=-1)).all().item()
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
    with _METATOMIC_PATCH_LOCK:
        _patch_metatomic_torchsim_pbc_locked()


def _patch_metatomic_torchsim_pbc_locked() -> None:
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
    if not callable(orig_forward):
        return
    if (
        getattr(mod, "__file__", None) is not None
        and package_version_at_least("metatomic-torchsim", "0.1.9") is True
    ):
        model_cls._scgo_pbc_compat = True
        return

    tls = getattr(mod, "_scgo_pbc_tls", None)
    if tls is None:
        tls = threading.local()
        mod._scgo_pbc_tls = tls

    if not getattr(orig_system, "_scgo_pbc_shim", False):

        def _thread_local_system_shim(*args: Any, **kwargs: Any) -> Any:
            active = getattr(tls, "pbc_state", None)
            if active is None:
                return orig_system(*args, **kwargs)
            pbc_2d, counter = active
            idx = next(counter)
            if idx >= int(pbc_2d.shape[0]):
                return orig_system(*args, **kwargs)
            sys_pbc = pbc_2d[idx]
            if "cell" in kwargs:
                if kwargs["cell"] is not None:
                    kwargs["cell"] = (
                        kwargs["cell"] * sys_pbc.unsqueeze(-1)
                    ).contiguous()
                kwargs["pbc"] = sys_pbc.contiguous()
                return orig_system(*args, **kwargs)
            if len(args) >= 3:
                args_list = list(args)
                if args_list[2] is not None:
                    args_list[2] = (args_list[2] * sys_pbc.unsqueeze(-1)).contiguous()
                if len(args_list) >= 4:
                    args_list[3] = sys_pbc.contiguous()
                else:
                    kwargs["pbc"] = sys_pbc.contiguous()
                return orig_system(*args_list, **kwargs)
            if "pbc" in kwargs:
                kwargs["pbc"] = sys_pbc.contiguous()
            return orig_system(*args, **kwargs)

        _thread_local_system_shim._scgo_pbc_shim = True  # type: ignore[attr-defined]
        mod.System = _thread_local_system_shim

    @functools.wraps(orig_forward)
    def _compat_forward(self: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
        n_systems = int(state.n_systems)
        pbc_dev = (
            state.cell.device if state.cell is not None else state.positions.device
        )
        pbc_2d = normalize_pbc_tensor(state.pbc, n_systems, pbc_dev)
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
        ensure_single_mlip_stack_installed()
        ensure_metatomic_torchsim_compat()
        try:
            from upet.ase import UPETCalculator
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

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        # metatomic_ase unconditionally computes Voigt stress even when
        # "stress" is not requested, emitting a RuntimeWarning on 2D-PBC cells.
        req_props = self.implemented_properties if properties is None else properties
        if "stress" in req_props:
            super().calculate(atoms, properties, system_changes)
            return
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"invalid value encountered in",
                category=RuntimeWarning,
                module=r"metatomic_ase\._calculator",
            )
            super().calculate(atoms, properties, system_changes)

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
                _meta_calc, atomistic = _extract_upet_atomistic_model(self._inner)
                if atomistic is not None:
                    req_fn = getattr(atomistic, "requested_inputs", None)
                    extra_reqs = req_fn() if callable(req_fn) else {}
                    if extra_reqs:
                        raise NotImplementedError(
                            "Analytical UPET Hessian is not supported for models "
                            f"requesting extra inputs ({list(extra_reqs)}); "
                            "falling back to central finite differences."
                        )
                raise NotImplementedError(
                    "Could not extract MetatomicModel from UPET calculator for "
                    "get_hessian(); falling back to central finite differences."
                )
        return compute_metatomic_analytical_hessian(self._hessian_mm, clean)


def _extract_upet_atomistic_model(inner: object) -> tuple[object | None, object | None]:
    """Return ``(meta_calc, atomistic_model)`` from an inner UPET calculator."""
    from scgo.utils.torchsim_policy import _iter_wrapped_calculators

    meta_calc = next(
        (
            cur
            for cur in _iter_wrapped_calculators(inner)
            if getattr(cur, "model", None) is not None
        ),
        None,
    )
    if meta_calc is None:
        return None, None
    atomistic = getattr(meta_calc, "model", None)
    if inspect.ismethod(atomistic):
        try:
            atomistic = atomistic()
        except TypeError:
            return meta_calc, None
    return meta_calc, atomistic


def try_extract_torchsim_model_from_upet_calculator(
    calculator: Calculator,
) -> object | None:
    """Reuse the AtomisticModel already loaded on an ASE UPET calculator.

    Returns a TorchSim-ready ``metatomic_torchsim.MetatomicModel`` wrapping the
    live model, or ``None`` if extraction fails (caller falls back to reload).
    """
    try:
        from metatomic_torchsim import MetatomicModel  # type: ignore
    except ImportError:
        return None
    ensure_metatomic_torchsim_compat()

    inner = getattr(calculator, "_inner", None) or calculator

    meta_calc, atomistic = _extract_upet_atomistic_model(inner)
    if meta_calc is None or atomistic is None:
        return None

    non_conservative = bool(getattr(calculator, "non_conservative", False))
    if not non_conservative:
        non_conservative = bool(getattr(inner, "non_conservative", False))

    try:
        device = resolve_calculator_torch_device(
            calculator, meta_calc, allow_mps=False, backend_name="UPET"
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


def _compute_metatomic_raw_hessian(
    metatomic_model: Any,
    atoms: Atoms,
    *,
    torch_mod: Any,
    system_cls: Any,
    sdp_backend: Any,
    sdpa_kernel_fn: Any,
) -> np.ndarray:
    """Evaluate raw ``(3N, 3N)`` Hessian in its own frame so all GPU tensors drop on return."""
    model_device = metatomic_model._device
    model_dtype = metatomic_model._dtype
    # PyTorch Flash/Efficient SDPA kernels do not implement double-backward;
    # SDPBackend.MATH provides exact second derivatives on both CUDA and CPU.
    # inference_mode(False) ensures positions and graph tensors track autograd
    # even when callers invoke get_hessian() inside a torch.inference_mode() block.
    with (
        torch_mod.inference_mode(False),
        torch_mod.enable_grad(),
        sdpa_kernel_fn(sdp_backend.MATH),
    ):
        pos_t = torch_mod.tensor(
            atoms.get_positions(),
            dtype=model_dtype,
            device=model_device,
            requires_grad=True,
        )
        types_t = torch_mod.tensor(
            atoms.numbers, dtype=torch_mod.int32, device=model_device
        )
        pbc_t = torch_mod.tensor(
            [bool(x) for x in atoms.pbc], dtype=torch_mod.bool, device=model_device
        )
        cell_raw = torch_mod.tensor(
            np.asarray(atoms.cell.array), dtype=model_dtype, device=model_device
        )
        cell_t = (cell_raw * pbc_t.unsqueeze(-1)).contiguous()

        sys_obj = system_cls(positions=pos_t, types=types_t, cell=cell_t, pbc=pbc_t)
        [sys_obj] = metatomic_model._nl_calculators.compute(systems=[sys_obj])
        outs = metatomic_model._model(
            systems=[sys_obj],
            options=metatomic_model._evaluation_options,
            check_consistency=False,
        )
        n_dof = int(pos_t.numel())
        if not bool(getattr(metatomic_model, "_nc_forces", False)):
            e_val = outs[metatomic_model._energy_key].block().values.sum()
            if not e_val.requires_grad:
                logger.warning(
                    "Metatomic analytical Hessian unavailable: energy has no autograd graph; "
                    "falling back to finite differences."
                )
                raise NotImplementedError(
                    "Metatomic analytical Hessian unavailable: energy has no autograd graph"
                )
            (g1,) = torch_mod.autograd.grad(
                e_val, pos_t, create_graph=True, allow_unused=True
            )
            if g1 is None or not g1.requires_grad:
                logger.warning(
                    "Metatomic analytical Hessian unavailable: first derivative is detached "
                    "(double-backward unsupported); falling back to finite differences."
                )
                raise NotImplementedError(
                    "Metatomic analytical Hessian unavailable: first derivative is detached"
                )
            grad1 = g1.reshape(-1)
        else:
            f_nc = outs[metatomic_model._nc_forces_key].block().values.reshape(-1, 3)
            grad1 = (-f_nc).reshape(-1)
            if not grad1.requires_grad:
                logger.warning(
                    "Metatomic analytical Hessian unavailable: non-conservative forces have no "
                    "autograd graph; falling back to finite differences."
                )
                raise NotImplementedError(
                    "Metatomic analytical Hessian unavailable: non-conservative forces detached"
                )
        rows: list[Any] = []
        zero_row = torch_mod.zeros(n_dof, dtype=model_dtype, device=model_device)
        n_none_rows = 0
        for idx in range(n_dof):
            (g_row,) = torch_mod.autograd.grad(
                grad1[idx],
                pos_t,
                retain_graph=(idx < n_dof - 1),
                create_graph=False,
                allow_unused=True,
            )
            if g_row is None:
                n_none_rows += 1
                rows.append(zero_row)
            else:
                rows.append(g_row.detach().reshape(-1))
        if n_dof > 0 and n_none_rows == n_dof:
            logger.warning(
                "Metatomic analytical Hessian unavailable: all %d second-derivative rows "
                "returned None; falling back to finite differences.",
                n_dof,
            )
            raise NotImplementedError(
                "Metatomic analytical Hessian unavailable: all second-derivative rows are None"
            )
        return torch_mod.stack(rows, dim=0).detach().cpu().numpy()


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
    atomistic_mod = getattr(metatomic_model, "_model", None)
    return evaluate_analytical_hessian(
        lambda: _compute_metatomic_raw_hessian(
            metatomic_model,
            atoms,
            torch_mod=torch,
            system_cls=System,
            sdp_backend=SDPBackend,
            sdpa_kernel_fn=sdpa_kernel,
        ),
        n,
        device=metatomic_model._device,
        modules_to_zero_grad=(atomistic_mod,) if atomistic_mod is not None else (),
    )
