"""Tests for ``scgo.runner_params`` prepare/merge helpers and TS campaign params plumbing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms

from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.exceptions import SCGOValidationError
from scgo.param_presets import get_testing_params, get_ts_search_params
from scgo.runner_api import (
    run_go_ts,
    run_go_ts_campaign,
    run_ts_campaign,
    run_ts_search,
)
from scgo.runner_composition import (
    _as_composition,
    build_two_element_compositions,
    parse_composition_arg,
)
from scgo.runner_params import (
    _copy_params,
    _open_system_preamble,
    _optimizer_write_timing_json_enabled,
    _prepare_run_go_context,
    _prepare_run_go_ts_context,
    _prepare_run_ts_search_context,
    _resolve_go_params,
    _run_campaign_loop,
    _validate_go_ts_param_coherence,
    format_completion_details,
    resolve_workflow_seed,
)
from scgo.runner_ts import _run_go_ts_pipeline
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    AdsorbateDefinition,
    SystemType,
    resolve_connectivity_factor,
)
from scgo.system_types.policy import resolve_and_validate_surface_config
from scgo.ts_search.transition_state_run import run_transition_state_campaign
from scgo.utils.validation import as_int_like
from tests.helpers import capture_logger_records, make_pt111_surface_config

SEARCH_TARGET = "scgo.ts_search.transition_state_run.run_transition_state_search"


def _pt111() -> SurfaceSystemConfig:
    return make_pt111_surface_config(size=(2, 2, 1), pbc=True, fix_all_slab_atoms=True)


def _emt_ts_params(
    *,
    system_type: SystemType = "gas_cluster",
    surface_config: SurfaceSystemConfig | None = None,
) -> dict[str, Any]:
    return {
        **get_ts_search_params(
            system_type=system_type,
            surface_config=surface_config,
            calculator="EMT",
            calculator_kwargs={},
        ),
        "use_parallel_neb": False,
        "use_torchsim": False,
    }


@pytest.fixture
def captured_search(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stub ``run_transition_state_search`` and record its keyword arguments."""
    calls: list[dict[str, Any]] = []

    def _fake_search(composition: list[str], **kwargs: Any) -> list[Any]:
        calls.append({"composition": list(composition), **kwargs})
        return []

    monkeypatch.setattr(SEARCH_TARGET, _fake_search)
    return calls


# ---------------------------------------------------------------------------
# runner_params prepare/merge helpers
# ---------------------------------------------------------------------------


def test_copy_params_isolates_optimizer_slots() -> None:
    class _NonCopyable:
        def __deepcopy__(self, _memo: Any) -> Any:
            raise RuntimeError("deepcopy should not clone the relaxer")

    relaxer = _NonCopyable()
    src: dict[str, Any] = {
        "calculator": "EMT",
        "optimizer_params": {
            "ga": {"niter": 2, "relaxer": relaxer},
            "bh": {"niter": 5},
        },
    }
    copied = _copy_params(src)
    assert copied is not src
    assert copied["optimizer_params"] is not src["optimizer_params"]
    assert copied["optimizer_params"]["ga"] is not src["optimizer_params"]["ga"]
    assert copied["optimizer_params"]["ga"]["relaxer"] is relaxer
    copied["optimizer_params"]["ga"]["niter"] = 99
    assert src["optimizer_params"]["ga"]["niter"] == 2
    assert _copy_params(None) == {}

    # surface_config inject must share the relaxer (no deepcopy).
    cfg = _pt111()
    merged = _resolve_go_params(
        {
            "calculator": "EMT",
            "calculator_kwargs": {},
            "optimizer_params": {"ga": {"relaxer": relaxer}},
        },
        surface_config=cfg,
    )
    assert merged["surface_config"] is cfg
    assert merged["optimizer_params"]["ga"]["relaxer"] is relaxer


def test_as_int_like_and_workflow_seed() -> None:
    assert as_int_like("seed", 7) == 7
    assert as_int_like("seed", "7") == 7
    assert as_int_like("seed", 1.0) == 1
    with pytest.raises(SCGOValidationError, match="must be int-like"):
        as_int_like("seed", 1.5)
    with pytest.raises(SCGOValidationError, match="must be int-like"):
        as_int_like("seed", "not_a_seed")
    with pytest.raises(SCGOValidationError, match="must be int-like"):
        as_int_like("seed", {})
    assert resolve_workflow_seed(seed_kw="7") == 7  # type: ignore[arg-type]
    assert resolve_workflow_seed(go_params={"seed": "3"}) == 3
    assert (
        resolve_workflow_seed(seed_kw=1, go_params={"seed": 1}, ts_params={"seed": 1})
        == 1
    )
    with pytest.raises(SCGOValidationError, match="Inconsistent random seeds"):
        resolve_workflow_seed(seed_kw=1, go_params={"seed": 2})


def test_format_completion_details_order_and_omission() -> None:
    assert format_completion_details() == ""
    assert (
        format_completion_details(compositions=2, minima=5, output_dir="/tmp/out")
        == "compositions=2 minima=5 output_dir=/tmp/out"
    )
    assert (
        format_completion_details(successful_nebs=(3, 8), minima=1)
        == "minima=1 successful_nebs=3 of 8"
    )


def test_optimizer_write_timing_json_enabled() -> None:
    assert not _optimizer_write_timing_json_enabled({})
    assert not _optimizer_write_timing_json_enabled(
        {"optimizer_params": {"ga": {"niter": 1}}}
    )
    assert _optimizer_write_timing_json_enabled(
        {"optimizer_params": {"ga": {"write_timing_json": True}}}
    )
    assert _optimizer_write_timing_json_enabled(
        {"optimizer_params": {"bh": {"write_timing_json": True}}}
    )


def test_open_system_preamble_surface_config_validation() -> None:
    cfg = _pt111()
    st, resolved = _open_system_preamble(
        context="run_go",
        system_type="surface_cluster",
        surface_config=cfg,
        go_params={"optimizer_params": {"ga": {}}},
    )
    assert st == "surface_cluster"
    assert resolved is cfg
    other = SurfaceSystemConfig(
        slab=cfg.slab.copy(), fix_all_slab_atoms=True, name="other_surface"
    )
    with pytest.raises(SCGOValidationError, match="disagree"):
        _open_system_preamble(
            context="run_go",
            system_type="surface_cluster",
            surface_config=other,
            go_params={"surface_config": cfg, "optimizer_params": {"ga": {}}},
        )


def test_prepare_run_go_context(tmp_path: Path) -> None:
    params = get_testing_params()
    gas = _prepare_run_go_context(
        ["Pt", "Pt", "Pt"],
        params=params,
        seed=42,
        verbosity=0,
        run_id=None,
        clean=False,
        output_dir=tmp_path,
        calculator_for_global_optimization=None,
        surface_config=None,
        system_type="gas_cluster",
        adsorbates=None,
    )
    assert gas.composition == ["Pt", "Pt", "Pt"]
    assert gas.system_type == "gas_cluster"
    assert gas.seed == 42
    assert gas.output_dir == tmp_path.resolve()
    assert gas.output_summary_dir == str((tmp_path / "Pt3_searches").resolve())

    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]])
    ads_ctx = _prepare_run_go_context(
        ["Pt", "Pt"],
        params=get_testing_params(),
        seed=1,
        verbosity=0,
        run_id=None,
        clean=False,
        output_dir=tmp_path,
        calculator_for_global_optimization=None,
        surface_config=None,
        system_type="gas_cluster_adsorbate",
        adsorbates=oh,
    )
    assert ads_ctx.composition == ["Pt", "Pt", "O", "H"]
    ads = ads_ctx.params.get("adsorbate_definition")
    assert isinstance(ads, AdsorbateDefinition)
    assert ads.core_symbols == ["Pt", "Pt"]
    assert ads.adsorbate_symbols == ["O", "H"]

    # Top-level params['surface_config'] is enough when the run arg is omitted.
    cfg = _pt111()
    surface_params = get_testing_params()
    surface_params["surface_config"] = cfg
    surface_ctx = _prepare_run_go_context(
        ["Pt", "Pt"],
        params=surface_params,
        seed=1,
        verbosity=0,
        run_id=None,
        clean=False,
        output_dir=tmp_path,
        calculator_for_global_optimization=None,
        surface_config=None,
        system_type="surface_cluster",
        adsorbates=None,
    )
    assert surface_ctx.params.get("surface_config") is cfg


def test_prepare_run_go_ts_and_ts_search_context(tmp_path: Path) -> None:
    cfg = _pt111()
    go_ts = _prepare_run_go_ts_context(
        ["Pt", "Pt"],
        go_params=get_testing_params(),
        ts_params=_emt_ts_params(system_type="surface_cluster", surface_config=cfg),
        seed=7,
        verbosity=0,
        output_dir=tmp_path,
        output_root=None,
        output_stem=None,
        surface_config=cfg,
        system_type="surface_cluster",
        adsorbates=None,
    )
    assert go_ts.system_type == "surface_cluster"
    assert go_ts.composition == ["Pt", "Pt"]
    assert go_ts.seed == 7
    assert go_ts.go_params.get("surface_config") is cfg
    assert go_ts.output_dir == tmp_path.resolve()

    go_only = get_testing_params()
    go_only["surface_config"] = cfg
    go_ts_from_params = _prepare_run_go_ts_context(
        ["Pt", "Pt"],
        go_params=go_only,
        ts_params=_emt_ts_params(system_type="surface_cluster", surface_config=cfg),
        seed=7,
        verbosity=0,
        output_dir=tmp_path,
        output_root=None,
        output_stem=None,
        surface_config=None,
        system_type="surface_cluster",
        adsorbates=None,
    )
    assert go_ts_from_params.go_params.get("surface_config") is cfg

    frozen = SurfaceSystemConfig(slab=cfg.slab, fix_all_slab_atoms=True)
    frozen_go = get_testing_params()
    frozen_go["surface_config"] = frozen
    with pytest.raises(SCGOValidationError, match="fix_all_slab_atoms"):
        _prepare_run_go_ts_context(
            [],
            go_params=frozen_go,
            ts_params=None,
            seed=7,
            verbosity=0,
            output_dir=tmp_path,
            output_root=None,
            output_stem=None,
            surface_config=None,
            system_type="surface",
            adsorbates=None,
        )

    ts = _prepare_run_ts_search_context(
        ["Pt", "Pt"],
        ts_params=_emt_ts_params(system_type="gas_cluster"),
        output_dir=tmp_path,
        searches_dir=None,
        seed=3,
        verbosity=0,
        surface_config=None,
        system_type="gas_cluster",
        adsorbates=None,
    )
    assert ts.composition == ["Pt", "Pt"]
    assert ts.system_type == "gas_cluster"
    assert ts.seed == 3
    assert ts.adsorbate_definition is None
    assert ts.output_dir == tmp_path.resolve()


def test_composition_parsing_edge_cases() -> None:
    """Reject comma-only/zero-count strings (including parenthesized); enforce allow_empty."""
    for bad in (",", " , , ", "Pt00Au", "Au00", "Pt(CO)0", "Pt(CO)00"):
        with pytest.raises(
            SCGOValidationError, match="Unable to parse composition string"
        ):
            parse_composition_arg(bad)

    assert _as_composition("", allow_empty=True) == []
    assert _as_composition("   ", allow_empty=True) == []
    with pytest.raises(SCGOValidationError, match="Empty composition string"):
        _as_composition("", allow_empty=False)

    assert _as_composition(Atoms(), allow_empty=True) == []
    with pytest.raises(
        SCGOValidationError, match="composition Atoms must not be empty"
    ):
        _as_composition(Atoms(), allow_empty=False)

    with pytest.raises(
        SCGOValidationError,
        match="composition must contain only string element symbols",
    ):
        _as_composition([78, 78])  # type: ignore[list-item]


def test_resolve_surface_config_rejects_invalid_type() -> None:
    """Non-SurfaceSystemConfig params['surface_config'] must raise SCGOValidationError."""
    with pytest.raises(SCGOValidationError, match="SurfaceSystemConfig"):
        resolve_and_validate_surface_config(
            "surface_cluster",
            [("params['surface_config']", "not_a_config")],
        )
    with pytest.raises(SCGOValidationError, match="SurfaceSystemConfig"):
        resolve_and_validate_surface_config(
            "surface_cluster",
            [("surface_config", _pt111()), ("params['surface_config']", 123)],
        )


@pytest.mark.parametrize(
    ("go_params", "via_run_go_ts", "match"),
    [
        (
            {"calculator": "EMT", "typo_top_level_key": 1},
            True,
            "Unexpected parameter keys",
        ),
        (
            {"calculator": "EMT", "optimizer_params": {"ga": {"rng": 1}}},
            True,
            '"rng" should not be in params',
        ),
        (
            {"calculator": "EMT", "optimizer_params": {"ga": None}},
            False,
            "must be a mapping",
        ),
        ({"calculator": "EMT", "optimizer_params": "bad"}, False, "must be a mapping"),
        (
            {"calculator": "EMT", "optimizer_params": {"pso": {}}},
            False,
            "Unknown optimizer_params slot",
        ),
        (
            {"calculator": "EMT", "optimizer_params": {"ga": {"niter_typo": 5}}},
            False,
            "Unexpected GA algorithm parameters",
        ),
    ],
)
def test_resolve_go_params_validates_top_level_keys_rng_and_slot_mappings(
    tmp_path: Path, go_params: dict[str, Any], via_run_go_ts: bool, match: str
) -> None:
    """run_go_ts / _resolve_go_params reject bad top-level keys, slot rng, and non-Mapping slots."""
    with pytest.raises(SCGOValidationError, match=match):
        if via_run_go_ts:
            run_go_ts(
                "Pt2",
                go_params=go_params,
                ts_params=_emt_ts_params(),
                output_dir=tmp_path,
                verbosity=0,
                system_type="gas_cluster",
            )
        else:
            _resolve_go_params(go_params)


def test_go_ts_pipeline_inherits_connectivity_factor_and_forwards_user_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_go_ts inherits go_params['connectivity_factor'] into TS and forwards _user_params."""
    captured_go: dict[str, Any] = {}
    captured_ts: dict[str, Any] = {}

    def _fake_go_trials(*args: Any, **kwargs: Any) -> list[Any]:
        captured_go.update(kwargs)
        return []

    def _fake_ts_search(*args: Any, **kwargs: Any) -> list[Any]:
        captured_ts.update(kwargs)
        return []

    monkeypatch.setattr("scgo.runner_ts._run_go_trials", _fake_go_trials)
    monkeypatch.setattr("scgo.runner_ts._ts_search", _fake_ts_search)

    user_go = {"calculator": "EMT", "connectivity_factor": 1.45}
    run_go_ts(
        "Pt2",
        go_params=user_go,
        ts_params=_emt_ts_params(),
        output_dir=tmp_path,
        verbosity=0,
        system_type="gas_cluster",
        log_summary=False,
    )
    assert captured_go["_has_user_params"] is True
    assert captured_go["_user_params"] == user_go
    assert captured_ts["connectivity_factor"] == resolve_connectivity_factor(1.45)


def test_run_ts_campaign_exc_info_respects_verbosity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_ts_campaign only attaches exc_info tracebacks when verbosity >= 2."""
    monkeypatch.setattr(
        "scgo.runner_ts._ts_search",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with capture_logger_records("scgo.runner_ts") as rec_v1:
        res_v1 = run_ts_campaign(
            ["Pt2"],
            ts_params=_emt_ts_params(),
            output_dir=tmp_path,
            verbosity=1,
            system_type="gas_cluster",
        )
    assert res_v1 == {"Pt2": []}
    err_v1 = [r for r in rec_v1 if r.levelname == "ERROR"]
    assert err_v1 and not err_v1[0].exc_info

    with capture_logger_records("scgo.runner_ts") as rec_v2:
        run_ts_campaign(
            ["Pt2"],
            ts_params=_emt_ts_params(),
            output_dir=tmp_path,
            verbosity=2,
            system_type="gas_cluster",
        )
    err_v2 = [r for r in rec_v2 if r.levelname == "ERROR"]
    assert err_v2 and bool(err_v2[0].exc_info)


# ---------------------------------------------------------------------------
# TS campaign params handling and runner forwarding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("explicit_params", "ts_kwargs", "expected_calc"),
    [
        pytest.param(
            None,
            {"params": {"calculator": "EMT", "calculator_kwargs": {}}},
            "EMT",
            id="params_in_ts_kwargs",
        ),
        pytest.param(
            {"calculator": "EMT", "calculator_kwargs": {}},
            {"params": {"calculator": "MACE"}},
            "EMT",
            id="explicit_params_wins",
        ),
        pytest.param(
            {"calculator": "EMT", "calculator_kwargs": {}},
            {"system_type": "gas_cluster"},
            "EMT",
            id="system_type_in_ts_kwargs",
        ),
    ],
)
def test_campaign_ts_kwargs_precedence_and_immutability(
    captured_search: list[dict[str, Any]],
    explicit_params: dict[str, Any] | None,
    ts_kwargs: dict[str, Any],
    expected_calc: str,
) -> None:
    """``ts_kwargs`` params/system_type are accepted without mutating caller dict."""
    snapshot = dict(ts_kwargs)
    call_kw: dict[str, Any] = {"verbosity": 0, "ts_kwargs": ts_kwargs}
    if explicit_params is not None:
        call_kw["params"] = explicit_params
    results = run_transition_state_campaign(
        [["Pt", "Pt", "Pt"]], "gas_cluster", **call_kw
    )
    assert results == {"Pt3": []}
    assert len(captured_search) == 1
    assert captured_search[0]["params"]["calculator"] == expected_calc
    assert captured_search[0]["system_type"] == "gas_cluster"
    assert ts_kwargs == snapshot


def test_run_ts_campaign_forwards_calculator_params(
    captured_search: list[dict[str, Any]], tmp_path: Path
) -> None:
    """The public campaign entry point runs and keeps the calculator configuration."""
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
    captured_search: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Mixed-core adsorbate TS campaigns pass per-composition adsorbate_definition."""
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]], pbc=False)
    ts_params = _emt_ts_params(system_type="gas_cluster_adsorbate")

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


def test_run_ts_search_respects_ts_params_connectivity_factor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_ts_search honors ts_params['connectivity_factor'] during adsorbate validation."""
    stretched_oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.35]], pbc=False)
    captured: list[dict[str, Any]] = []

    def _fake_search(composition: list[str], **kwargs: Any) -> list[Any]:
        captured.append({"composition": list(composition), **kwargs})
        return []

    monkeypatch.setattr("scgo.runner_ts._ts_search", _fake_search)

    base_ts = _emt_ts_params(system_type="gas_cluster_adsorbate")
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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_run_go_ts_pipeline preserves ts cluster_adsorbate_config and rejects conflict."""
    monkeypatch.setattr("scgo.runner_ts._run_go_trials", lambda *a, **k: [])
    captured: list[dict[str, Any]] = []

    def _fake_ts_search(*args: Any, **kwargs: Any) -> list[Any]:
        captured.append(kwargs)
        return []

    monkeypatch.setattr("scgo.runner_ts._ts_search", _fake_ts_search)

    go_params = dict(get_testing_params())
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


def test_run_go_ts_campaign_scopes_timing_json_by_path_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Multi-composition run_go_ts_campaign writes distinct per-path_key timing JSON files."""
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


def test_run_ts_campaign_logs_non_none_calculator_config(
    captured_search: list[dict[str, Any]], tmp_path: Path
) -> None:
    """log_ts_configuration runs before popping ts_kwargs['params']."""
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
@pytest.mark.parametrize(
    ("runner_fn", "comp_arg"),
    [(run_ts_search, ["Pt", "Pt"]), (run_ts_campaign, [["Pt", "Pt"]])],
    ids=["search", "campaign"],
)
def test_run_ts_search_and_campaign_reject_invalid_verbosity(
    tmp_path: Path, bad_verbosity: Any, runner_fn: Any, comp_arg: Any
) -> None:
    """Invalid verbosity raises SCGOValidationError and logs via scgo.validation."""
    with (
        capture_logger_records("scgo.validation") as records,
        pytest.raises(SCGOValidationError, match="Invalid verbosity level"),
    ):
        runner_fn(
            comp_arg,
            ts_params=_emt_ts_params(),
            output_dir=tmp_path,
            verbosity=bad_verbosity,
            system_type="gas_cluster",
        )
    assert any("Invalid verbosity level" in r.getMessage() for r in records)


def test_validate_go_ts_param_coherence_slot_none_inherits_top_freeze() -> None:
    """Slot-level freeze_core_geometry=None inherits top-level freeze_core_geometry=True."""
    go_prepared = {
        "freeze_core_geometry": True,
        "go_target_mode": "adsorbate_repositioning",
        "optimizer_params": {
            "ga": {
                "freeze_core_geometry": None,
                "go_target_mode": "nanoparticle_restructuring",
            }
        },
    }
    with pytest.raises(SCGOValidationError, match="freeze_core_geometry"):
        _validate_go_ts_param_coherence(
            go_prepared=go_prepared,
            ts_params={},
            system_type="gas_cluster_adsorbate",
            surface_config=None,
        )


@pytest.mark.parametrize("bad_comp", ["X1", "x1", "X,Pt"])
def test_parse_composition_arg_rejects_dummy_atom_x(bad_comp: str) -> None:
    """Dummy atom 'X' (Z=0) must be rejected across compact and CSV formats."""
    with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
        parse_composition_arg(bad_comp)


def test_build_two_element_compositions_rejects_identical_elements() -> None:
    with pytest.raises(SCGOValidationError, match="must be distinct"):
        build_two_element_compositions("Pt", "Pt", 2, 4)


def test_run_campaign_loop_raises_on_colliding_path_keys() -> None:
    with pytest.raises(SCGOValidationError, match="Duplicate campaign path_key"):
        _run_campaign_loop(
            ["a", "b"],
            key_fn=lambda _i, _item: "Pt2",
            step_fn=lambda _i, _item, _key: [],
            empty_factory=list,
            campaign_name="test_campaign",
            verbosity=0,
            campaign_logger=logging.getLogger("test_campaign"),
        )


@pytest.mark.parametrize(
    ("resolver_kind", "bad_params", "match"),
    [
        (
            "go",
            {"calculator": "EMT", "cluster_adsorbate_config": "bad"},
            "ClusterAdsorbateConfig",
        ),
        (
            "go",
            {"calculator": "EMT", "calculator_kwargs": "bad"},
            "calculator_kwargs.*mapping",
        ),
        (
            "ts",
            {"calculator": "EMT", "cluster_adsorbate_config": 123},
            "ClusterAdsorbateConfig",
        ),
        (
            "ts",
            {"calculator": "EMT", "calculator_kwargs": [1, 2]},
            "calculator_kwargs.*mapping",
        ),
    ],
)
def test_resolve_go_and_ts_params_validate_config_and_kwargs_types(
    resolver_kind: str, bad_params: dict[str, Any], match: str
) -> None:
    from scgo.runner_params import _resolve_ts_params

    with pytest.raises(SCGOValidationError, match=match):
        if resolver_kind == "go":
            _resolve_go_params(bad_params)
        else:
            _resolve_ts_params(bad_params, system_type="gas_cluster")


def test_as_composition_atoms_rejects_dummy_element_x() -> None:
    """Atoms('X2') must fail fast like 'X2' and ['X', 'X']."""
    with pytest.raises(SCGOValidationError, match="unknown element"):
        _as_composition(Atoms("X2"))


def test_copy_params_handles_non_dict_mappings() -> None:
    from types import MappingProxyType

    from scgo.runner_params import _copy_params

    frozen_slot = MappingProxyType({"niter": 5})
    frozen_params = MappingProxyType(
        {
            "calculator": "EMT",
            "optimizer_params": MappingProxyType({"ga": frozen_slot}),
        }
    )
    copied = _copy_params(frozen_params)
    assert isinstance(copied, dict)
    assert isinstance(copied["optimizer_params"], dict)
    assert isinstance(copied["optimizer_params"]["ga"], dict)
    copied["optimizer_params"]["ga"]["niter"] = 9
    assert frozen_slot["niter"] == 5
