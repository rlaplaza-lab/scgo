"""Regression tests for ``params`` handling in transition-state campaigns.

``run_transition_state_campaign`` forwards ``params=params`` **and**
``**ts_kwargs`` to ``run_transition_state_search``. Because
``coerce_ts_params_to_runner_kwargs`` emits a ``"params"`` entry (the calculator
name and kwargs), the public ``run_ts_campaign`` used to raise
``TypeError: ... got multiple values for keyword argument 'params'``.
"""

from __future__ import annotations

from typing import Any

import pytest

from scgo.exceptions import SCGOValidationError
from scgo.param_presets import get_ts_search_params
from scgo.runner_api import run_ts_campaign, run_ts_search
from scgo.ts_search.transition_state_run import run_transition_state_campaign
from tests.helpers import capture_logger_records

SEARCH_TARGET = "scgo.ts_search.transition_state_run.run_transition_state_search"


@pytest.fixture
def captured_search(monkeypatch):
    """Stub ``run_transition_state_search`` and record its keyword arguments."""
    calls: list[dict[str, Any]] = []

    def _fake_search(composition, **kwargs):
        calls.append({"composition": list(composition), **kwargs})
        return []

    monkeypatch.setattr(SEARCH_TARGET, _fake_search)
    return calls


def _emt_ts_params() -> dict[str, Any]:
    return {
        **get_ts_search_params(
            system_type="gas_cluster",
            calculator="EMT",
            calculator_kwargs={},
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
    }


def test_campaign_accepts_params_inside_ts_kwargs(captured_search):
    """``ts_kwargs['params']`` must not collide with the explicit argument."""
    results = run_transition_state_campaign(
        [["Pt", "Pt", "Pt"]],
        "gas_cluster",
        verbosity=0,
        ts_kwargs={"params": {"calculator": "EMT", "calculator_kwargs": {}}},
    )

    assert results == {"Pt3": []}
    assert len(captured_search) == 1
    assert captured_search[0]["params"] == {
        "calculator": "EMT",
        "calculator_kwargs": {},
    }


def test_campaign_explicit_params_wins_over_ts_kwargs(captured_search):
    run_transition_state_campaign(
        [["Pt", "Pt", "Pt"]],
        "gas_cluster",
        params={"calculator": "EMT", "calculator_kwargs": {}},
        verbosity=0,
        ts_kwargs={"params": {"calculator": "MACE"}},
    )

    assert len(captured_search) == 1
    assert captured_search[0]["params"]["calculator"] == "EMT"


def test_campaign_accepts_system_type_inside_ts_kwargs(captured_search):
    run_transition_state_campaign(
        [["Pt", "Pt", "Pt"]],
        "gas_cluster",
        verbosity=0,
        ts_kwargs={"system_type": "gas_cluster"},
    )

    assert len(captured_search) == 1
    assert captured_search[0]["system_type"] == "gas_cluster"


def test_campaign_does_not_mutate_caller_ts_kwargs(captured_search):
    ts_kwargs = {"params": {"calculator": "EMT", "calculator_kwargs": {}}}

    run_transition_state_campaign(
        [["Pt", "Pt", "Pt"]],
        "gas_cluster",
        verbosity=0,
        ts_kwargs=ts_kwargs,
    )

    assert len(captured_search) == 1
    assert ts_kwargs == {"params": {"calculator": "EMT", "calculator_kwargs": {}}}


def test_run_ts_campaign_forwards_calculator_params(captured_search, tmp_path):
    """The public campaign entry point must run and keep the calculator config."""
    results = run_ts_campaign(
        [["Pt", "Pt", "Pt"]],
        ts_params=_emt_ts_params(),
        output_dir=tmp_path,
        verbosity=0,
        system_type="gas_cluster",
    )

    assert results == {"Pt3": []}
    assert len(captured_search) == 1
    assert captured_search[0]["params"]["calculator"] == "EMT"
    assert captured_search[0]["system_type"] == "gas_cluster"


def test_run_ts_campaign_mixed_core_adsorbate_preserves_per_composition_ads_def(
    captured_search, tmp_path
):
    """Mixed-core adsorbate TS campaigns must pass per-composition adsorbate_definition."""
    from ase import Atoms

    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]], pbc=False)
    ts_params = {
        **get_ts_search_params(
            system_type="gas_cluster_adsorbate",
            calculator="EMT",
            calculator_kwargs={},
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
    }

    results = run_ts_campaign(
        ["Pt2", "Pt3"],
        ts_params=ts_params,
        output_dir=tmp_path,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        adsorbates=oh,
    )

    assert len(captured_search) == 2
    assert captured_search[0]["composition"] == ["Pt", "Pt", "O", "H"]
    assert captured_search[0]["adsorbate_definition"].core_symbols == ["Pt", "Pt"]
    assert captured_search[0]["adsorbate_definition"].n_core == 2
    assert captured_search[1]["composition"] == ["Pt", "Pt", "Pt", "O", "H"]
    assert captured_search[1]["adsorbate_definition"].core_symbols == ["Pt", "Pt", "Pt"]
    assert captured_search[1]["adsorbate_definition"].n_core == 3
    assert set(results.keys()) == {"Pt2_OH", "Pt3_OH"}


def test_run_ts_search_respects_ts_params_connectivity_factor(monkeypatch, tmp_path):
    """run_ts_search must honor ts_params['connectivity_factor'] during adsorbate validation."""
    from ase import Atoms

    from scgo.exceptions import SCGOValidationError
    from scgo.runner_api import run_ts_search

    # Stretched O-H (1.35 A): disconnected at default 1.2 (1.2*(0.66+0.31)=1.164 A),
    # connected at connectivity_factor=1.6 (1.6*0.97=1.552 A).
    stretched_oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.35]], pbc=False)
    captured: list[dict[str, Any]] = []

    def _fake_search(composition, **kwargs):
        captured.append({"composition": list(composition), **kwargs})
        return []

    monkeypatch.setattr("scgo.runner_ts._ts_search", _fake_search)

    base_ts = {
        **get_ts_search_params(
            system_type="gas_cluster_adsorbate",
            calculator="EMT",
            calculator_kwargs={},
        ),
        "use_torchsim": False,
        "use_parallel_neb": False,
    }
    with pytest.raises(SCGOValidationError, match="disconnected"):
        run_ts_search(
            "Pt2",
            ts_params=base_ts,
            output_dir=tmp_path,
            verbosity=0,
            system_type="gas_cluster_adsorbate",
            adsorbates=stretched_oh,
        )

    relaxed_ts = {**base_ts, "connectivity_factor": 1.6}
    run_ts_search(
        "Pt2",
        ts_params=relaxed_ts,
        output_dir=tmp_path,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        adsorbates=stretched_oh,
    )
    assert len(captured) == 1
    assert captured[0]["connectivity_factor"] == 1.6


def test_go_ts_pipeline_preserves_ts_cluster_adsorbate_config_and_checks_agreement(
    monkeypatch, tmp_path
):
    """_run_go_ts_pipeline preserves ts cluster_adsorbate_config and rejects conflict."""
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.exceptions import SCGOValidationError
    from scgo.param_presets import get_testing_params
    from scgo.runner_ts import _run_go_ts_pipeline

    monkeypatch.setattr("scgo.runner_ts._run_go_trials", lambda *a, **k: [])
    captured: list[dict[str, Any]] = []

    def _fake_ts_search(*args, **kwargs):
        captured.append(kwargs)
        return []

    monkeypatch.setattr("scgo.runner_ts._ts_search", _fake_ts_search)

    go_params = get_testing_params()
    ts_cfg = ClusterAdsorbateConfig(structure_connectivity_factor=1.5)
    _run_go_ts_pipeline(
        ["Pt", "Pt"],
        "gas_cluster",
        go_params=go_params,
        ts_kwargs={"cluster_adsorbate_config": ts_cfg},
        output_dir=tmp_path,
        verbosity=0,
    )
    assert captured[0]["cluster_adsorbate_config"] == ts_cfg

    go_params_conflict = {
        **go_params,
        "cluster_adsorbate_config": ClusterAdsorbateConfig(
            structure_connectivity_factor=1.3
        ),
    }
    with pytest.raises(SCGOValidationError, match="cluster_adsorbate_config"):
        _run_go_ts_pipeline(
            ["Pt", "Pt"],
            "gas_cluster",
            go_params=go_params_conflict,
            ts_kwargs={"cluster_adsorbate_config": ts_cfg},
            output_dir=tmp_path,
            verbosity=0,
        )


def test_run_go_ts_campaign_scopes_timing_json_by_path_key(monkeypatch, tmp_path):
    """Multi-composition run_go_ts_campaign writes distinct per-path_key timing JSON files."""
    from scgo.param_presets import get_testing_params
    from scgo.runner_api import run_go_ts_campaign

    monkeypatch.setattr("scgo.runner_ts._run_go_trials", lambda *a, **k: [])
    monkeypatch.setattr("scgo.runner_ts._ts_search", lambda *a, **k: [])

    go_params = get_testing_params()
    ts_params = {**_emt_ts_params(), "write_timing_json": True}

    run_go_ts_campaign(
        ["Pt2", "Au2"],
        go_params=go_params,
        ts_params=ts_params,
        output_dir=tmp_path,
        verbosity=0,
        system_type="gas_cluster",
    )

    assert (tmp_path / "Pt2_go_ts_timing.json").is_file()
    assert (tmp_path / "Au2_go_ts_timing.json").is_file()
    assert not (tmp_path / "go_ts_timing.json").exists()


def test_run_ts_campaign_logs_non_none_calculator_config(captured_search, tmp_path):
    """log_ts_configuration must run before popping ts_kwargs['params']."""
    ts_params = {**_emt_ts_params(), "calculator_kwargs": {"tag": "unit"}}
    with capture_logger_records("scgo.utils.run_helpers") as records:
        run_ts_campaign(
            [["Pt", "Pt", "Pt"]],
            ts_params=ts_params,
            output_dir=tmp_path,
            verbosity=1,
            system_type="gas_cluster",
        )

    assert len(captured_search) == 1
    messages = [r.getMessage() for r in records]
    assert any(
        "TS config: calculator=EMT" in msg and "'tag': 'unit'" in msg
        for msg in messages
    ), messages
    assert not any("TS config: calculator=None" in msg for msg in messages)


@pytest.mark.parametrize("bad_verbosity", [99, -1, True])
def test_run_ts_search_and_campaign_reject_invalid_verbosity(tmp_path, bad_verbosity):
    """Invalid verbosity raises SCGOValidationError and logs via scgo.validation."""
    ts_params = _emt_ts_params()

    with (
        capture_logger_records("scgo.validation") as search_records,
        pytest.raises(SCGOValidationError, match="Invalid verbosity level"),
    ):
        run_ts_search(
            ["Pt", "Pt"],
            ts_params=ts_params,
            output_dir=tmp_path,
            verbosity=bad_verbosity,
            system_type="gas_cluster",
        )
    assert any("Invalid verbosity level" in r.getMessage() for r in search_records)

    with (
        capture_logger_records("scgo.validation") as campaign_records,
        pytest.raises(SCGOValidationError, match="Invalid verbosity level"),
    ):
        run_ts_campaign(
            [["Pt", "Pt"]],
            ts_params=ts_params,
            output_dir=tmp_path,
            verbosity=bad_verbosity,
            system_type="gas_cluster",
        )
    assert any("Invalid verbosity level" in r.getMessage() for r in campaign_records)
