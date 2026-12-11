"""Fast tests for benchmark_common profiling helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from benchmark import benchmark_parallel_neb
from benchmark.benchmark_common import (
    apply_ga_benchmark_overrides,
    format_ga_profile_lines,
    get_benchmark_params,
    load_latest_ga_profile,
)
from scgo.runner_params import (
    _prepare_run_go_campaign_context,
    _prepare_run_ts_search_context,
)
from scgo.surface import make_graphite_surface_config
from scgo.utils.output_paths import formula_ts_results_dir
from scgo.utils.timing_report import TIMING_JSON_FILENAME


def test_apply_ga_benchmark_overrides_enables_timing():
    params = {
        "optimizer_params": {
            "ga": {"niter": 1, "population_size": 2, "fmax": 0.05},
        },
    }
    updated = apply_ga_benchmark_overrides(
        params,
        niter=5,
        population_size=10,
    )
    ga = updated["optimizer_params"]["ga"]
    assert ga["write_timing_json"] is True
    assert ga["detailed_timing"] is True
    assert ga["niter"] == 5
    assert ga["population_size"] == 10
    assert ga["fmax"] == 0.05
    assert params["optimizer_params"]["ga"]["niter"] == 1
    assert params["optimizer_params"]["ga"]["population_size"] == 2


def test_format_ga_profile_lines_torchsim():
    profile = {
        "backend": "torchsim_ga",
        "timings_s": {
            "total_wall_s": 100.0,
            "initial_relax_batch_s": 40.0,
            "relax_batch_s": 30.0,
            "db_read_s": 2.0,
        },
    }
    lines = format_ga_profile_lines(profile, detailed=False)
    assert len(lines) == 1
    assert "Profiling (torchsim_ga)" in lines[0]
    assert "relax=70.0s" in lines[0]
    assert "db_io=2.0s" in lines[0]


def test_format_ga_profile_lines_ase_local_relaxation():
    profile = {
        "backend": "ga",
        "timings_s": {
            "total_wall_s": 50.0,
            "local_relaxation_s": 35.0,
        },
    }
    lines = format_ga_profile_lines(profile, detailed=False)
    assert "relax=35.0s" in lines[0]


def test_load_latest_ga_profile_reads_latest_run(tmp_path: Path):
    searches = tmp_path / "Pt5_searches"
    run_old = searches / "run_001"
    run_new = searches / "run_002"
    run_old.mkdir(parents=True)
    run_new.mkdir(parents=True)
    (run_old / TIMING_JSON_FILENAME).write_text(
        json.dumps({"backend": "ga", "timings_s": {"total_wall_s": 1.0}}),
        encoding="utf-8",
    )
    (run_new / TIMING_JSON_FILENAME).write_text(
        json.dumps({"backend": "ga", "timings_s": {"total_wall_s": 9.0}}),
        encoding="utf-8",
    )

    profile = load_latest_ga_profile(tmp_path, "Pt5")
    assert profile is not None
    assert profile["timings_s"]["total_wall_s"] == 9.0


def test_load_latest_ga_profile_warns_when_no_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING)
    assert load_latest_ga_profile(tmp_path, "Pt5") is None
    assert "No run_* directories" in caplog.text


def test_load_latest_ga_profile_warns_when_missing_timing_json(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    searches = tmp_path / "Pt5_searches" / "run_001"
    searches.mkdir(parents=True)
    caplog.set_level(logging.WARNING)
    assert load_latest_ga_profile(tmp_path, "Pt5") is None
    assert TIMING_JSON_FILENAME in caplog.text


@pytest.mark.parametrize(
    ("backend", "expected_calc"),
    [("mace", "MACE"), ("uma", "UMA"), ("upet", "UPET")],
)
def test_get_benchmark_params_enables_timing_and_validates_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
    expected_calc: str,
):
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
        MagicMock(name="StubTorchSimBatchRelaxer"),
    )
    params = get_benchmark_params(42, backend=backend)
    ga = params["optimizer_params"]["ga"]
    assert ga["write_timing_json"] is True
    assert ga["detailed_timing"] is True

    gas_ctx = _prepare_run_go_campaign_context(
        [["Pt"] * 5],
        params=params,
        seed=42,
        verbosity=1,
        run_id=None,
        clean=False,
        output_dir=tmp_path / "gas",
        calculator_for_global_optimization=None,
        surface_config=None,
        system_type="gas_cluster",
        adsorbates=None,
    )
    assert gas_ctx.params["calculator"] == expected_calc

    surface_cfg = make_graphite_surface_config()
    surf_params = apply_ga_benchmark_overrides(
        params,
        niter=6,
        population_size=24,
        surface_config=surface_cfg,
        n_jobs_population_init=-2,
        batch_size=4,
    )
    surf_ctx = _prepare_run_go_campaign_context(
        [["Pt"] * 5],
        params=surf_params,
        seed=42,
        verbosity=1,
        run_id=None,
        clean=False,
        output_dir=tmp_path / "surf",
        calculator_for_global_optimization=None,
        surface_config=surface_cfg,
        system_type="surface_cluster",
        adsorbates=None,
    )
    assert surf_ctx.params["calculator"] == expected_calc
    assert surf_ctx.params["surface_config"] is surface_cfg


def test_benchmark_parallel_neb_validates_serial_and_parallel_ts_contexts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    searches_dir = tmp_path / "Pt5_searches"
    searches_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace",
        lambda: None,
    )
    ts_contexts = []

    def _validate_run_ts_search(composition, **kwargs):
        ctx = _prepare_run_ts_search_context(
            composition,
            ts_params=kwargs.get("ts_params"),
            output_dir=kwargs.get("output_dir"),
            searches_dir=kwargs.get("searches_dir"),
            seed=kwargs.get("seed"),
            verbosity=kwargs.get("verbosity", 1),
            surface_config=kwargs.get("surface_config"),
            system_type=kwargs.get("system_type"),
            adsorbates=kwargs.get("adsorbates"),
            cluster_adsorbate_config=kwargs.get("cluster_adsorbate_config"),
        )
        ts_contexts.append(ctx)
        formula_ts_results_dir(tmp_path, "Pt5").mkdir(parents=True, exist_ok=True)
        return [
            {"status": "success", "neb_elapsed_s": 1.25},
            {"status": "failed", "neb_elapsed_s": 0.5},
        ]

    monkeypatch.setattr(
        benchmark_parallel_neb, "run_ts_search", _validate_run_ts_search
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark_parallel_neb",
            "--searches-dir",
            str(searches_dir),
            "--max-pairs",
            "3",
            "--seed",
            "42",
        ],
    )
    benchmark_parallel_neb.main()

    assert len(ts_contexts) == 2
    serial_ctx, parallel_ctx = ts_contexts
    assert serial_ctx.seed == 42
    assert parallel_ctx.seed == 42
    assert serial_ctx.ts_kwargs["use_torchsim"] is True
    assert parallel_ctx.ts_kwargs["use_torchsim"] is True
    assert serial_ctx.ts_kwargs["use_parallel_neb"] is False
    assert parallel_ctx.ts_kwargs["use_parallel_neb"] is True
    assert serial_ctx.ts_kwargs["max_pairs"] == 3
    assert parallel_ctx.ts_kwargs["max_pairs"] == 3
    assert serial_ctx.ts_kwargs["write_timing_json"] is True
    assert parallel_ctx.ts_kwargs["write_timing_json"] is True
    assert (tmp_path / "Pt5_ts_results_serial").is_dir()
    assert (tmp_path / "Pt5_ts_results_parallel").is_dir()

    summary = json.loads(
        (tmp_path / "parallel_neb_benchmark.json").read_text(encoding="utf-8")
    )
    assert summary["serial"]["use_parallel_neb"] is False
    assert summary["parallel"]["use_parallel_neb"] is True
    assert summary["serial"]["n_success"] == 1
    assert summary["parallel"]["n_success"] == 1
