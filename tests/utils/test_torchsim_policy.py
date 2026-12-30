"""Tests for TorchSim vs ASE NEB policy (MACE + UMA/FairChem + UPET)."""

from __future__ import annotations

import importlib.util

import pytest

from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.param_presets import get_ts_search_params
from scgo.utils.torchsim_policy import (
    is_mace_like_calculator,
    is_uma_like_calculator,
    is_upet_like_calculator,
    resolve_ts_torchsim_flags,
)
from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs


def test_mlip_like_calculator_predicates() -> None:
    from ase.calculators.emt import EMT

    from scgo.calculators.mace_helpers import MACE
    from scgo.calculators.uma_helpers import UMA
    from scgo.calculators.upet_helpers import UPET

    assert is_mace_like_calculator(None) is False
    assert is_mace_like_calculator(EMT()) is False
    assert is_mace_like_calculator(object.__new__(MACE)) is True
    assert is_uma_like_calculator(None) is False
    assert is_uma_like_calculator(object.__new__(UMA)) is True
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
    ("calculator", "present", "missing", "expected_match"),
    [
        ("MACE", ("torch_sim", "mace"), (), None),
        ("MACE", ("mace",), ("torch_sim",), "TorchSim was requested"),
        ("MACE", ("torch_sim",), ("mace",), "mace is not installed"),
        ("UPET", ("torch_sim", "upet", "metatomic_torchsim"), (), None),
        ("UPET", ("torch_sim", "metatomic_torchsim"), ("upet",), "upet"),
        ("UPET", ("torch_sim", "upet"), ("metatomic_torchsim",), "metatomic"),
    ],
    ids=[
        "mace_ok",
        "mace_no_torchsim",
        "mace_no_mace",
        "upet_ok",
        "upet_no_upet",
        "upet_no_metatomic",
    ],
)
def test_resolve_ts_torchsim_flags_stack_requirements(
    calculator: str,
    present: tuple[str, ...],
    missing: tuple[str, ...],
    expected_match: str | None,
    monkeypatch,
):
    _patch_specs(monkeypatch, present=present, missing=missing)
    if expected_match is None:
        assert resolve_ts_torchsim_flags(calculator, True, True) == (True, True)
    else:
        with pytest.raises(SCGOConfigurationError, match=expected_match):
            resolve_ts_torchsim_flags(calculator, True, True)


@pytest.mark.parametrize(
    ("calculator", "present", "missing_err_mod", "expected_tsp"),
    [
        (
            "UMA",
            ("torch_sim", "fairchem.core"),
            ("fairchem.core", "fairchem"),
            {
                "model_kind": "fairchem",
                "fairchem_model_name": "uma-s-1p2p1",
                "fairchem_task_name": "oc25",
            },
        ),
        (
            "UPET",
            ("torch_sim", "upet", "metatomic_torchsim"),
            ("upet", "upet"),
            {
                "model_kind": "upet",
                "upet_model_name": "pet-mad-s",
                "upet_version": "1.6.0",
            },
        ),
    ],
    ids=["uma", "upet"],
)
def test_ts_preset_default_torchsim_flags_and_coercion(
    calculator: str,
    present: tuple[str, ...],
    missing_err_mod: tuple[str, str],
    expected_tsp: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ts = get_ts_search_params(
        calculator=calculator, calculator_kwargs={}, system_type="gas_cluster"
    )
    assert ts["calculator"] == calculator
    assert ts["use_torchsim"] is True
    assert ts["use_parallel_neb"] is True

    _patch_specs(monkeypatch, present=present)
    assert resolve_ts_torchsim_flags(calculator, True, True) == (True, True)
    kw = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kw["use_torchsim"] is True
    assert kw["use_parallel_neb"] is True
    for key, val in expected_tsp.items():
        assert kw["torchsim_params"][key] == val

    miss_mod, err_match = missing_err_mod
    _patch_specs(monkeypatch, present=("torch_sim",), missing=(miss_mod,))
    with pytest.raises(SCGOConfigurationError, match=err_match):
        resolve_ts_torchsim_flags(calculator, True, True)


def test_resolve_ts_torchsim_flags_parallel_defaults_on_when_none(monkeypatch):
    _patch_specs(monkeypatch, present=("torch_sim", "mace"))
    assert resolve_ts_torchsim_flags("MACE", True, None) == (True, True)
    assert resolve_ts_torchsim_flags("MACE", True, False) == (True, False)
    assert resolve_ts_torchsim_flags("MACE", False, None) == (False, False)


def test_is_gpu_or_torch_calculator_detects_module_list_and_calculator_wrapper() -> (
    None
):
    torch = pytest.importorskip("torch")
    from ase.calculators.calculator import Calculator
    from ase.calculators.emt import EMT

    from scgo.utils.torchsim_policy import is_gpu_or_torch_calculator

    assert is_gpu_or_torch_calculator(EMT()) is False

    class _SumModelCalc(Calculator):
        def __init__(self) -> None:
            super().__init__()
            self.models = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    class _OuterWrapperCalc(Calculator):
        def __init__(self, inner: Calculator) -> None:
            super().__init__()
            self.calculator = inner

    assert is_gpu_or_torch_calculator(_SumModelCalc()) is True
    assert is_gpu_or_torch_calculator(_OuterWrapperCalc(_SumModelCalc())) is True
    assert is_gpu_or_torch_calculator(_OuterWrapperCalc(EMT())) is False


def test_require_torchsim_autobatch_gates_old_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scgo.exceptions import SCGOConfigurationError
    from scgo.utils import torchsim_policy

    monkeypatch.setattr(torchsim_policy, "require_torchsim", lambda: None)
    monkeypatch.setattr(
        torchsim_policy, "package_version_at_least", lambda _pkg, _ver: False
    )
    with pytest.raises(SCGOConfigurationError, match="0.7.0"):
        torchsim_policy.require_torchsim_autobatch()


def test_require_torchsim_neb_gates_old_version_and_warns_missing_metadata(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from scgo.exceptions import SCGOConfigurationError
    from scgo.utils import torchsim_policy

    monkeypatch.setattr(torchsim_policy, "require_torchsim", lambda: None)
    monkeypatch.setattr(
        torchsim_policy, "package_version_at_least", lambda _pkg, _ver: False
    )
    with pytest.raises(SCGOConfigurationError, match="0.7.0"):
        torchsim_policy.require_torchsim_neb()

    # Missing dist metadata logs a warning and falls through to module availability check.
    monkeypatch.setattr(
        torchsim_policy, "package_version_at_least", lambda _pkg, _ver: None
    )
    monkeypatch.setattr(torchsim_policy, "_require_module", lambda *_a, **_k: None)
    with caplog.at_level(logging.WARNING, logger="scgo.utils.torchsim_policy"):
        torchsim_policy.require_torchsim_neb()
    assert any("version metadata" in r.getMessage() for r in caplog.records)
