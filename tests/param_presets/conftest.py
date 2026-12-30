"""Shared fixtures for ``tests/param_presets/``."""

from __future__ import annotations

import pytest


@pytest.fixture
def _stub_mace_torchsim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow pure-dict MACE preset coercion checks to run on non-MACE CI suites."""
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )
