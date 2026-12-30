"""Shared lightweight test helpers for ``tests/calculators/``.

Follows ``tests/test_marker_contract.py``: no module-level imports of optional
MLIP stacks (``mace``, ``fairchem``, ``upet``, ``metatomic_*``) or
``scgo.calculators.{mace,uma,upet}_helpers``.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


def make_dummy_torchsim_model(
    *,
    dtype: Any = None,
    device: Any = "cpu",
    cls_name: str = "DummyTorchSimModel",
    base_cls: type[Any] | None = None,
    extra_attrs: dict[str, Any] | None = None,
    forward_fn: Any = None,
) -> Any:
    """Build a minimal ``ModelInterface`` subclass instance for CPU unit tests."""
    import torch
    from torch_sim.models.interface import ModelInterface

    dt = torch.float64 if dtype is None else dtype
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    parent_cls = ModelInterface if base_cls is None else base_cls

    def _init(self: Any) -> None:
        ModelInterface.__init__(self)
        self._device = dev
        self._dtype = dt
        self._compute_forces = True
        self._compute_stress = False
        if extra_attrs:
            for key, val in extra_attrs.items():
                setattr(self, key, val)

    def _forward(self: Any, state: Any, **kwargs: Any) -> dict[str, Any]:
        if forward_fn is not None:
            return forward_fn(self, state, **kwargs)
        return {
            "energy": torch.zeros(state.n_systems, dtype=self._dtype),
            "forces": torch.zeros_like(state.positions, dtype=self._dtype),
        }

    cls = type(cls_name, (parent_cls,), {"__init__": _init, "forward": _forward})
    return cls()


class FakeAutoBatcher:
    """Minimal stand-in for TorchSim's ``InFlightAutoBatcher`` / ``BinningAutoBatcher``."""

    def __init__(
        self,
        max_memory_scaler: float | None = None,
        *,
        memory_scales_with: str = "n_atoms",
        cutoff: float = 6.0,
    ) -> None:
        self.max_memory_scaler: float | None = max_memory_scaler
        self.memory_scales_with = memory_scales_with
        self.cutoff = cutoff
        self._scgo_vram_clamped_groups: int | None = None
        self._scgo_min_group_scaler: float | None = None


def patch_fake_cuda_vram(
    monkeypatch: pytest.MonkeyPatch,
    sim_state: dict[str, int] | None = None,
    *,
    free_bytes_fn: Any = None,
) -> None:
    """Stub ``torch.cuda`` allocator queries for CPU VRAM-calibration unit tests."""
    import torch

    state = sim_state if sim_state is not None else {"peak_bytes": 0}
    mem_info = (
        free_bytes_fn
        if free_bytes_fn is not None
        else (lambda *_a, **_k: (1024**3, 1024**3))
    )
    for attr, fn in (
        ("is_available", lambda: True),
        ("synchronize", lambda *_a, **_k: None),
        ("empty_cache", lambda: None),
        ("memory_allocated", lambda *_a, **_k: 0),
        ("memory_reserved", lambda *_a, **_k: 0),
        ("reset_peak_memory_stats", lambda *_a, **_k: None),
        ("max_memory_allocated", lambda *_a, **_k: state["peak_bytes"]),
        ("max_memory_reserved", lambda *_a, **_k: state["peak_bytes"]),
        ("mem_get_info", mem_info),
    ):
        monkeypatch.setattr(torch.cuda, attr, fn)


def patch_module_tree(
    monkeypatch: pytest.MonkeyPatch,
    specs: Mapping[str, Mapping[str, Any] | ModuleType],
) -> dict[str, ModuleType]:
    """Install fake module hierarchies into ``sys.modules``, creating parent packages."""
    created: dict[str, ModuleType] = {}

    def _ensure_mod(full_name: str) -> ModuleType:
        if full_name in created:
            return created[full_name]
        mod = ModuleType(full_name)
        created[full_name] = mod
        if "." in full_name:
            parent_name, child = full_name.rsplit(".", 1)
            parent = _ensure_mod(parent_name)
            setattr(parent, child, mod)
        return mod

    for full_name, spec in specs.items():
        if isinstance(spec, ModuleType):
            created[full_name] = spec
            if "." in full_name:
                parent_name, child = full_name.rsplit(".", 1)
                setattr(_ensure_mod(parent_name), child, spec)
        else:
            mod = _ensure_mod(full_name)
            for attr, val in spec.items():
                setattr(mod, attr, val)

    for full_name, mod in created.items():
        monkeypatch.setitem(sys.modules, full_name, mod)
    return created


def patch_mps_available(
    monkeypatch: pytest.MonkeyPatch, *, available: bool = True
) -> None:
    """Stub ``torch.backends.mps.is_available()`` across platforms."""
    import torch

    if getattr(torch.backends, "mps", None) is not None:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    else:
        monkeypatch.setattr(
            torch.backends, "mps", SimpleNamespace(is_available=lambda: available)
        )


def patch_release_gpu_memory(
    monkeypatch: pytest.MonkeyPatch,
    target: Any,
    *,
    return_value: str = "before -> after",
) -> list[dict[str, Any]]:
    """Stub ``release_gpu_memory`` on ``target`` (module or dotted path) and record calls."""
    calls: list[dict[str, Any]] = []

    def _fake_release(**kwargs: Any) -> str:
        calls.append(dict(kwargs))
        return return_value

    if isinstance(target, str):
        monkeypatch.setattr(target, _fake_release)
    else:
        monkeypatch.setattr(target, "release_gpu_memory", _fake_release)
    return calls


def make_bare_relaxer(device: str = "cpu", **overrides: Any) -> Any:
    """Construct an uninitialized ``TorchSimBatchRelaxer`` shell with default runtime state."""
    import torch

    from scgo.calculators.torchsim_autobatch import VramBatcherState
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer: Any = TorchSimBatchRelaxer.__new__(TorchSimBatchRelaxer)
    defaults: dict[str, Any] = {
        "device": torch.device(device),
        "dtype": torch.float64,
        "model": object(),
        "optimizer": object(),
        "model_kind": "mace",
        "force_tol": None,
        "max_steps": 100,
        "max_memory_scaler": None,
        "max_atoms_to_try": None,
        "expected_max_atoms": None,
        "memory_scales_with": "n_atoms_x_density",
        "max_memory_padding": 1.0,
        "autobatcher": False,
        "target_point_group": None,
        "symmetry_tol": 1e-3,
        "surface_mode": False,
        "n_slab": 0,
        "adsorbate_definition": None,
        "_ts": None,
        "_real_ts_optimize": None,
        "_optim_registry": None,
        "_workload_probe_cap": None,
        "_explicit_device": False,
        "_explicit_dtype": False,
        "_supplied_model": False,
        "_explicit_mace_model_name": False,
        "_hessian_calc": None,
        "_d3_hessian_model": None,
        "_optimize_batcher": None,
        "_static_batcher": None,
        "_neb_vram_state": VramBatcherState(),
        "_custom_convergence_fn": False,
        "_cached_force_tol": None,
        "_runner_kwargs": {},
        "_announced_autobatcher_kinds": set(),
        "last_batch_relax_steps": [],
        "last_batch_converged": [],
    }
    defaults.update(overrides)
    for key, val in defaults.items():
        setattr(relaxer, key, val)
    return relaxer
