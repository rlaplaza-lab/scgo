"""Shared fixtures for ``tests/param_presets/``."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def _stub_mace_torchsim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow pure-dict MACE preset coercion checks to run on non-MACE CI suites."""
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )


@pytest.fixture
def _stub_default_mace_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub ``load_default_mace_model`` so relaxer presets run without downloading weights."""
    import torch
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators import torchsim_models as tm

    class _DummyMace(ModelInterface):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self._device = torch.device("cpu")
            self._dtype = torch.float64
            self._compute_stress = False
            self._compute_forces = True

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            return {"energy": torch.zeros(state.n_systems)}

    monkeypatch.setattr(tm, "load_default_mace_model", lambda *_a, **_k: _DummyMace())
