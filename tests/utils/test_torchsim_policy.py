"""Tests for TorchSim vs ASE NEB policy (MACE + UMA/FairChem + UPET)."""

from __future__ import annotations

import importlib.util

import pytest

from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.param_presets import get_ts_search_params
from scgo.utils.torchsim_policy import (
    is_uma_like_calculator,
    is_upet_like_calculator,
    resolve_ts_torchsim_flags,
)
from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs


@pytest.mark.requires_uma
def test_is_uma_like_calculator():
    from scgo.calculators.uma_helpers import UMA

    assert is_uma_like_calculator(None) is False
    assert is_uma_like_calculator(object.__new__(UMA)) is True


@pytest.mark.requires_upet
def test_is_upet_like_calculator():
    from scgo.calculators.upet_helpers import UPET

    assert is_upet_like_calculator(None) is False
    assert is_upet_like_calculator(object.__new__(UPET)) is True


def _patch_specs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    present: tuple[str, ...] = (),
    missing: tuple[str, ...] = (),
    raising: dict[str, Exception] | None = None,
) -> None:
    real_find_spec = importlib.util.find_spec
    raising = raising or {}

    def _fake(name: str):
        if name in raising:
            raise raising[name]
        if name in present:
            return object()
        if name in missing:
            return None
        return real_find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", _fake)


def test_resolve_ts_torchsim_flags_uma_requires_fairchem_core(monkeypatch):
    _patch_specs(monkeypatch, present=("torch_sim", "fairchem.core"))
    assert resolve_ts_torchsim_flags("UMA", True, True) == (True, True)


def test_resolve_ts_torchsim_flags_uma_rejects_namespace_only_or_import_error(
    monkeypatch,
):
    _patch_specs(
        monkeypatch,
        present=("torch_sim",),
        raising={"fairchem.core": ImportError("no fairchem.core")},
    )
    with pytest.raises(SCGOConfigurationError, match="fairchem-core"):
        resolve_ts_torchsim_flags("UMA", True, True)


def test_resolve_ts_torchsim_flags_emt_rejects_torchsim_request():
    with pytest.raises(SCGOValidationError, match="does not support TorchSim"):
        resolve_ts_torchsim_flags("EMT", True, False)


@pytest.mark.parametrize(
    ("present", "missing", "expected_match"),
    [
        (("torch_sim", "mace"), (), None),
        (("mace",), ("torch_sim",), "TorchSim was requested"),
        (("torch_sim",), ("mace",), "mace is not installed"),
    ],
    ids=["mace_and_torchsim", "no_torchsim", "no_mace"],
)
def test_resolve_ts_mace_requires_torchsim_and_mace(
    present: tuple[str, ...],
    missing: tuple[str, ...],
    expected_match: str | None,
    monkeypatch,
):
    _patch_specs(monkeypatch, present=present, missing=missing)
    if expected_match is None:
        assert resolve_ts_torchsim_flags("MACE", True, True) == (True, True)
    else:
        with pytest.raises(SCGOConfigurationError, match=expected_match):
            resolve_ts_torchsim_flags("MACE", True, True)


def test_get_ts_search_params_uma_has_torchsim_when_available(monkeypatch):
    ts = get_ts_search_params(
        calculator="UMA", calculator_kwargs={}, system_type="gas_cluster"
    )
    assert ts["use_torchsim"] is True
    assert ts["use_parallel_neb"] is True

    _patch_specs(monkeypatch, present=("torch_sim", "fairchem.core"))
    assert resolve_ts_torchsim_flags("UMA", True, True) == (True, True)

    _patch_specs(monkeypatch, present=("torch_sim",), missing=("fairchem.core",))
    with pytest.raises(SCGOConfigurationError, match="fairchem"):
        resolve_ts_torchsim_flags("UMA", True, True)


def test_resolve_ts_torchsim_flags_parallel_defaults_on_when_none(monkeypatch):
    _patch_specs(monkeypatch, present=("torch_sim", "mace"))
    assert resolve_ts_torchsim_flags("MACE", True, None) == (True, True)
    assert resolve_ts_torchsim_flags("MACE", True, False) == (True, False)
    assert resolve_ts_torchsim_flags("MACE", False, None) == (False, False)


@pytest.mark.parametrize(
    ("present", "missing", "expected_match"),
    [
        (("torch_sim", "upet", "metatomic_torchsim"), (), None),
        (("torch_sim", "metatomic_torchsim"), ("upet",), "upet"),
        (("torch_sim", "upet"), ("metatomic_torchsim",), "metatomic"),
    ],
)
def test_resolve_ts_torchsim_flags_upet_requires_stacks(
    present: tuple[str, ...],
    missing: tuple[str, ...],
    expected_match: str | None,
    monkeypatch,
):
    _patch_specs(monkeypatch, present=present, missing=missing)
    if expected_match is None:
        assert resolve_ts_torchsim_flags("UPET", True, True) == (True, True)
    else:
        with pytest.raises(SCGOConfigurationError, match=expected_match):
            resolve_ts_torchsim_flags("UPET", True, True)


def test_coerce_ts_params_upet_sets_model_fields(monkeypatch):
    _patch_specs(monkeypatch, present=("torch_sim", "upet", "metatomic_torchsim"))
    ts = get_ts_search_params(
        calculator="UPET", calculator_kwargs={}, system_type="gas_cluster"
    )
    kw = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kw["use_torchsim"] is True
    tsp = kw["torchsim_params"]
    assert tsp["model_kind"] == "upet"
    assert tsp["upet_model_name"] == "pet-mad-s"
    assert tsp["upet_version"] == "1.6.0"


def test_coerce_ts_params_uma_sets_fairchem_model_fields(monkeypatch):
    _patch_specs(monkeypatch, present=("torch_sim", "fairchem.core"))
    ts = get_ts_search_params(
        calculator="UMA", calculator_kwargs={}, system_type="gas_cluster"
    )
    kw = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kw["use_torchsim"] is True
    assert kw["use_parallel_neb"] is True
    tsp = kw["torchsim_params"]
    assert tsp["model_kind"] == "fairchem"
    assert tsp["fairchem_model_name"] == "uma-s-1p2p1"
    assert tsp["fairchem_task_name"] == "oc25"
