"""Smoke tests that example scripts match the current run_go / run_go_ts API."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from ase import Atoms

from scgo.runner_params import (
    _prepare_run_go_context,
    _prepare_run_go_ts_context,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import get_system_policy

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE_SCRIPTS = sorted(EXAMPLES_DIR.glob("example_*.py"))

_EXPECTED_OUTPUT_STEMS = {
    "example_pt5_gas.py": "pt5_gas",
    "example_pt5_graphite.py": "pt5_graphite",
    "example_pt5_oh_gas.py": "pt5_oh_gas",
    "example_pt5_2oh_graphite.py": "pt5_2oh_graphite",
    "example_defected_graphite.py": "defected_graphite",
    "example_n_doped_graphite.py": "n_doped_graphite_oh",
    "example_pt5_orr_defected_graphite.py": "pt5_orr_defected_graphite",
}

_GO_ONLY_SCRIPTS = frozenset({"example_pt5_orr_defected_graphite.py"})
_GO_TS_SCRIPTS = [p for p in EXAMPLE_SCRIPTS if p.name not in _GO_ONLY_SCRIPTS]
_GO_ONLY_SCRIPT_PATHS = [p for p in EXAMPLE_SCRIPTS if p.name in _GO_ONLY_SCRIPTS]


def test_every_example_script_is_classified() -> None:
    names = {p.name for p in EXAMPLE_SCRIPTS}
    assert names == set(_EXPECTED_OUTPUT_STEMS)
    assert names >= _GO_ONLY_SCRIPTS
    assert {p.name for p in _GO_TS_SCRIPTS} | _GO_ONLY_SCRIPTS == names


_IDENTITY_KEYS = {
    "system_type",
    "surface_config",
    "adsorbate_definition",
    "adsorbate_fragment_template",
    "cluster_adsorbate_config",
}


def _load_example_module(path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, module)
    spec.loader.exec_module(module)
    return module


def _fake_go_params(**kwargs: Any) -> dict[str, Any]:
    seed = kwargs.get("seed")
    params: dict[str, Any] = {
        "calculator": "MACE",
        "seed": seed,
        "optimizer_params": {"ga": {}},
    }
    if kwargs.get("surface_config") is not None:
        params["surface_config"] = kwargs["surface_config"]
    return params


def _fake_ts_params(**kwargs: Any) -> dict[str, Any]:
    seed = kwargs.get("seed")
    params: dict[str, Any] = {"calculator": "MACE", "seed": seed}
    if kwargs.get("surface_config") is not None:
        params["surface_config"] = kwargs["surface_config"]
    return params


def _fake_surface_config(**_kwargs):
    from ase.build import graphene

    return SurfaceSystemConfig(
        slab=graphene(size=(2, 2, 1), vacuum=8.0),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=None,
        name="fake_surface",
    )


def _patch_surface_makers(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    for maker in (
        "make_graphite_surface_config",
        "make_hopg_5x5_graphite_surface_config",
        "make_defected_graphite_surface_config",
        "make_hopg_5x5_defected_graphite_surface_config",
        "make_n_doped_graphite_surface_config",
    ):
        if hasattr(module, maker):
            monkeypatch.setattr(module, maker, _fake_surface_config)


def _assert_ga_timing_and_identity(params: dict[str, Any]) -> None:
    ga = params["optimizer_params"]["ga"]
    assert _IDENTITY_KEYS.isdisjoint(ga)
    assert ga["write_timing_json"] is True
    assert ga["detailed_timing"] is True


def _fragment_symbols(adsorbates: Atoms | list[Atoms]) -> tuple[str, ...]:
    frag = adsorbates[0] if isinstance(adsorbates, list) else adsorbates
    assert isinstance(frag, Atoms)
    return tuple(frag.get_chemical_symbols())


@pytest.mark.parametrize("script_path", _GO_TS_SCRIPTS, ids=lambda p: p.name)
def test_example_main_calls_run_go_ts_with_current_api(
    monkeypatch: pytest.MonkeyPatch, script_path: Path, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run_go_ts(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"ts_results": []}

    module = _load_example_module(script_path, monkeypatch)
    monkeypatch.setattr(module, "get_low_effort_torchsim_ga_params", _fake_go_params)
    monkeypatch.setattr(module, "get_low_effort_ts_search_params", _fake_ts_params)
    monkeypatch.setattr(module, "run_go_ts", _fake_run_go_ts)
    _patch_surface_makers(module, monkeypatch)
    monkeypatch.setattr(
        module, "DEFAULT_OUTPUT_ROOT", tmp_path / "results", raising=False
    )
    module.main()

    kwargs = captured["kwargs"]
    assert kwargs["go_params"] is not None
    assert kwargs["ts_params"] is not None
    assert kwargs["system_type"] is not None
    assert "system_type" not in kwargs["go_params"]
    assert "system_type" not in kwargs["ts_params"]
    assert kwargs.get("verbosity", 1) >= 1
    assert kwargs["seed"] == kwargs["go_params"]["seed"] == kwargs["ts_params"]["seed"]
    assert "connectivity_factor" not in kwargs["go_params"]
    assert "connectivity_factor" not in kwargs["ts_params"]
    assert "neb_steps" not in kwargs["ts_params"]
    assert kwargs["output_root"] == tmp_path / "results"
    assert kwargs["output_stem"] == _EXPECTED_OUTPUT_STEMS[script_path.name]
    _assert_ga_timing_and_identity(kwargs["go_params"])
    assert kwargs["ts_params"]["write_timing_json"] is True
    if get_system_policy(kwargs["system_type"]).uses_surface:
        assert isinstance(kwargs.get("surface_config"), SurfaceSystemConfig)
        assert kwargs["go_params"]["surface_config"] is kwargs["surface_config"]
        assert kwargs["ts_params"]["surface_config"] is kwargs["surface_config"]
    else:
        assert kwargs.get("surface_config") is None
        assert "surface_config" not in kwargs["go_params"]
        assert "surface_config" not in kwargs["ts_params"]


@pytest.mark.parametrize("script_path", _GO_ONLY_SCRIPT_PATHS, ids=lambda p: p.name)
def test_example_main_calls_run_go_with_current_api(
    monkeypatch: pytest.MonkeyPatch, script_path: Path, tmp_path: Path
) -> None:
    captured_calls: list[dict[str, Any]] = []

    def _fake_run_go(*args, **kwargs):
        captured_calls.append({"args": args, "kwargs": kwargs})
        return []

    module = _load_example_module(script_path, monkeypatch)
    monkeypatch.setattr(module, "get_low_effort_torchsim_ga_params", _fake_go_params)
    monkeypatch.setattr(module, "run_go", _fake_run_go)
    _patch_surface_makers(module, monkeypatch)
    monkeypatch.setattr(
        module, "DEFAULT_OUTPUT_ROOT", tmp_path / "results", raising=False
    )
    module.main()

    assert len(captured_calls) == 4
    stem = _EXPECTED_OUTPUT_STEMS[script_path.name]
    campaign_root = tmp_path / "results" / f"{stem}_mace"
    fragment_symbols: list[tuple[str, ...] | None] = []
    for call in captured_calls:
        kwargs = call["kwargs"]
        assert kwargs["params"] is not None
        assert "system_type" not in kwargs["params"]
        assert kwargs.get("verbosity", 1) >= 1
        assert kwargs["seed"] == kwargs["params"]["seed"]
        assert "connectivity_factor" not in kwargs["params"]
        assert kwargs["params"]["n_jobs"] == -2
        _assert_ga_timing_and_identity(kwargs["params"])
        assert isinstance(kwargs["surface_config"], SurfaceSystemConfig)
        assert kwargs["params"]["surface_config"] is kwargs["surface_config"]
        output_dir = Path(kwargs["output_dir"])
        assert output_dir.parent == campaign_root
        assert output_dir.name.endswith("_searches")
        ads = kwargs.get("adsorbates")
        if ads is None:
            assert kwargs["system_type"] == "surface_cluster"
            assert (
                kwargs["params"].get("freeze_adsorbate_internal_geometry") is not True
            )
            fragment_symbols.append(None)
        else:
            assert kwargs["system_type"] == "surface_cluster_adsorbate"
            assert kwargs["params"]["freeze_adsorbate_internal_geometry"] is True
            fragment_symbols.append(_fragment_symbols(ads))

    assert fragment_symbols == [None, ("O",), ("O", "H"), ("O", "O", "H")]


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_uses_low_effort_presets(script_path: Path) -> None:
    """Examples must build params from the shared low-effort presets.

    The Kaggle GPU matrix in
    ``tests/integration/test_gpu_examples_integration.py`` consumes the same
    GO+TS preset pair; importing them here is what keeps those scripts in sync.
    An example that falls back to ``get_torchsim_ga_params`` /
    ``get_ts_search_params`` would silently run at full production budget.
    GO-only examples use only the GA preset.
    """
    source = script_path.read_text(encoding="utf-8")
    assert "get_low_effort_torchsim_ga_params(" in source
    if script_path.name in _GO_ONLY_SCRIPTS:
        assert "get_low_effort_ts_search_params(" not in source
        assert "run_go_ts(" not in source
        assert "run_go(" in source
        return
    assert "get_low_effort_ts_search_params(" in source


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_real_presets_validate_through_runner_context(
    monkeypatch: pytest.MonkeyPatch, script_path: Path, tmp_path: Path
) -> None:
    """Execute real preset & slab builders and validate via runner context helpers."""
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer",
        MagicMock(name="StubTorchSimBatchRelaxer"),
    )
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace",
        lambda: None,
    )
    module = _load_example_module(script_path, monkeypatch)
    monkeypatch.setattr(
        module, "DEFAULT_OUTPUT_ROOT", tmp_path / "results", raising=False
    )

    if script_path.name in _GO_ONLY_SCRIPTS:
        contexts = []

        def _validate_run_go(composition, **kwargs):
            ctx = _prepare_run_go_context(
                composition,
                params=kwargs.get("params"),
                seed=kwargs.get("seed"),
                verbosity=kwargs.get("verbosity", 1),
                run_id=kwargs.get("run_id"),
                clean=kwargs.get("clean", False),
                output_dir=kwargs.get("output_dir"),
                calculator_for_global_optimization=kwargs.get(
                    "calculator_for_global_optimization"
                ),
                surface_config=kwargs.get("surface_config"),
                system_type=kwargs.get("system_type"),
                adsorbates=kwargs.get("adsorbates"),
            )
            contexts.append(ctx)
            return []

        monkeypatch.setattr(module, "run_go", _validate_run_go)
        module.main()
        assert len(contexts) == 4
        assert [c.system_type for c in contexts] == [
            "surface_cluster",
            "surface_cluster_adsorbate",
            "surface_cluster_adsorbate",
            "surface_cluster_adsorbate",
        ]
        for ctx in contexts:
            _assert_ga_timing_and_identity(ctx.params)
        return

    contexts_ts = []

    def _validate_run_go_ts(composition, **kwargs):
        ctx = _prepare_run_go_ts_context(
            composition,
            go_params=kwargs.get("go_params"),
            ts_params=kwargs.get("ts_params"),
            seed=kwargs.get("seed"),
            verbosity=kwargs.get("verbosity", 1),
            output_dir=kwargs.get("output_dir"),
            output_root=kwargs.get("output_root"),
            output_stem=kwargs.get("output_stem"),
            surface_config=kwargs.get("surface_config"),
            system_type=kwargs.get("system_type"),
            adsorbates=kwargs.get("adsorbates"),
        )
        contexts_ts.append(ctx)
        return {"ts_results": []}

    monkeypatch.setattr(module, "run_go_ts", _validate_run_go_ts)
    module.main()
    assert len(contexts_ts) == 1
    ctx_ts = contexts_ts[0]
    _assert_ga_timing_and_identity(ctx_ts.go_params)
    assert ctx_ts.ts_kwargs["write_timing_json"] is True
    assert ctx_ts.ts_kwargs["use_torchsim"] is True
    assert ctx_ts.ts_kwargs["use_parallel_neb"] is True
    assert ctx_ts.ts_kwargs["neb_steps"] == "auto"


def test_examples_readme_has_no_stale_overrides() -> None:
    """Examples README stays in sync with default connectivity and current NEB API."""
    readme = (EXAMPLES_DIR / "README.md").read_text(encoding="utf-8")
    assert "connectivity_factor=1.8" not in readme
    assert "lattice rotation" not in readme.lower()
