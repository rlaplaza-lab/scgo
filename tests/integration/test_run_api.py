"""Public runner API wiring and validation tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

import scgo.runner_ts as runner_ts_mod
from scgo import parse_composition_arg
from scgo.exceptions import (
    SCGODatabaseError,
    SCGOError,
    SCGOFileError,
    SCGOValidationError,
)
from scgo.param_presets import (
    get_default_params,
    get_testing_params,
    get_ts_search_params,
)
from scgo.runner_api import (
    build_one_element_compositions,
    build_two_element_compositions,
    run_go,
    run_go_campaign,
    run_go_ts,
    run_go_ts_campaign,
    run_ts_campaign,
    run_ts_search,
)
from scgo.runner_go import _run_go_campaign_compositions
from scgo.runner_params import _prepare_run_go_campaign_context
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import AdsorbateDefinition, SystemType, get_system_policy
from scgo.utils.helpers import get_composition_counts
from tests.helpers import (
    adsorbates_oh as _adsorbates_oh,
)
from tests.helpers import (
    capture_logger_records,
    make_pt111_surface_config,
)

CORE_LOGGER_NAME = "scgo.minima_search.core"
DB_TAG_TARGET = "scgo.minima_search.core.mark_final_minima_in_db"


def _emt_ts_kwargs(
    system_type: SystemType, *, surface_config: SurfaceSystemConfig | None = None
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


def _emt_ts_gasc() -> dict[str, Any]:
    return _emt_ts_kwargs("gas_cluster")


def _emt_ts_surf_ads(surface_config: SurfaceSystemConfig) -> dict[str, Any]:
    return _emt_ts_kwargs("surface_cluster_adsorbate", surface_config=surface_config)


@pytest.fixture
def capture_call(monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, Any]]:
    """Stub a runner target and capture its last call arguments."""

    def _install(
        target: str,
        *,
        return_value: Any = None,
        capture_args: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        captured: dict[str, Any] = {}

        def _stub(*args: Any, **kwargs: Any) -> Any:
            captured.clear()
            captured.update(zip(capture_args, args, strict=False))
            captured.update(kwargs)
            return [] if return_value is None else return_value

        monkeypatch.setattr(target, _stub)
        return captured

    return _install


def _prep_campaign(
    compositions: list[Any],
    *,
    system_type: SystemType,
    params: dict[str, Any] | None = None,
    seed: int = 1,
    output_dir: Path | None = None,
    surface_config: SurfaceSystemConfig | None = None,
    adsorbates: Any = None,
) -> Any:
    return _prepare_run_go_campaign_context(
        compositions,
        params=params,
        seed=seed,
        verbosity=0,
        run_id=None,
        clean=False,
        output_dir=output_dir,
        calculator_for_global_optimization=None,
        surface_config=surface_config,
        system_type=system_type,
        adsorbates=adsorbates,
    )


def _surface_cfg() -> SurfaceSystemConfig:
    return make_pt111_surface_config(size=(2, 2, 1), pbc=True, fix_all_slab_atoms=True)


def _slab_search_cfg() -> SurfaceSystemConfig:
    return make_pt111_surface_config(
        size=(2, 2, 2),
        pbc=True,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        name="pt_slab",
    )


@pytest.mark.parametrize(
    "fn,args,error_match",
    [
        pytest.param(
            build_one_element_compositions,
            ("Pt", 0, 3),
            "min_atoms must be a positive integer",
            id="one_element_min_atoms_zero",
        ),
        pytest.param(
            build_one_element_compositions,
            ("Pt", 5, 3),
            "max_atoms must be >= 5",
            id="one_element_min_gt_max",
        ),
        pytest.param(
            build_one_element_compositions,
            ("Pt", True, 3),
            "min_atoms must be a positive integer",
            id="one_element_bool_min_atoms",
        ),
        pytest.param(
            build_one_element_compositions,
            ("X", 1, 2),
            "unknown element",
            id="one_element_dummy_x",
        ),
        pytest.param(
            build_two_element_compositions,
            ("", "Pt", 2, 4),
            "element1 must not contain empty",
            id="two_elements_empty_first_symbol",
        ),
        pytest.param(
            build_two_element_compositions,
            ("Pt", "", 2, 4),
            "element2 must not contain empty",
            id="two_elements_empty_second_symbol",
        ),
        pytest.param(
            build_two_element_compositions,
            ("Pt", "Au", 0, 3),
            "min_atoms must be a positive integer",
            id="two_elements_min_atoms_zero",
        ),
        pytest.param(
            build_two_element_compositions,
            ("Pt", "Au", 5, 3),
            "max_atoms must be >= 5",
            id="two_elements_min_gt_max",
        ),
        pytest.param(
            build_two_element_compositions,
            ("Pt", "Au", 1, True),
            "max_atoms must be a positive integer",
            id="two_elements_bool_max_atoms",
        ),
        pytest.param(
            _run_go_campaign_compositions,
            ([], "gas_cluster"),
            "compositions iterable must not be empty",
            id="arbitrary_compositions_empty",
        ),
    ],
)
def test_run_campaign_invalid_inputs(
    fn: Callable[..., Any], args: tuple[Any, ...], error_match: str
) -> None:
    with pytest.raises(SCGOValidationError, match=error_match):
        fn(*args)


@pytest.mark.parametrize(
    "system_type",
    [
        "gas_cluster",
        "surface_cluster",
        "gas_cluster_adsorbate",
        "surface_cluster_adsorbate",
        "surface",
        "surface_adsorbate",
    ],
)
def test_run_go_system_type_matrix(
    capture_call: Callable[..., dict[str, Any]], system_type: SystemType
) -> None:
    captured = capture_call(
        "scgo.runner_go._run_go_trials", capture_args=("composition",)
    )
    policy = get_system_policy(system_type)
    if policy.slab_is_search_target:
        composition: str | list[str] = []
        surface: SurfaceSystemConfig | None = _slab_search_cfg()
    elif "adsorbate" in system_type:
        composition = ["Pt", "Pt", "Pt"]
        surface = _surface_cfg() if "surface" in system_type else None
    else:
        composition = "Pt3"
        surface = _surface_cfg() if "surface" in system_type else None
    kwargs: dict[str, Any] = {}
    if surface is not None:
        kwargs["surface_config"] = surface
    run_go(
        composition,
        params={"optimizer_params": {"simple": {}, "ga": {}, "bh": {}}},
        verbosity=0,
        system_type=system_type,
        adsorbates=(_adsorbates_oh(n=1) if "adsorbate" in system_type else None),
        **kwargs,
    )
    params = captured["params"]
    # Identity lives on top-level params / run args, not in optimizer slots.
    for algo in ("simple", "ga", "bh"):
        assert "system_type" not in params["optimizer_params"][algo]
        assert "surface_config" not in params["optimizer_params"][algo]
    if surface is not None:
        assert params["surface_config"] == surface
    if policy.slab_is_search_target and not policy.has_adsorbate:
        assert captured["composition"] == []


def test_system_policy_surface_neb_defaults() -> None:
    gas = get_system_policy("gas_cluster")
    bare = get_system_policy("surface_cluster")
    ads = get_system_policy("surface_cluster_adsorbate")
    slab = get_system_policy("surface")
    slab_ads = get_system_policy("surface_adsorbate")
    assert gas.neb_force_mic is False
    assert gas.neb_surface_cell_remap is False
    assert bare.neb_force_mic is True
    assert bare.neb_surface_cell_remap is True
    assert ads.neb_force_mic is True
    assert ads.neb_surface_cell_remap is True
    assert slab.slab_is_search_target is True
    assert slab.neb_force_mic is True
    assert slab_ads.slab_is_search_target is True
    assert slab_ads.has_adsorbate is True
    assert slab_ads.needs_supported_deposit_validation is True


def test_run_go_partial_params_backfills_preset_defaults(
    capture_call: Callable[..., dict[str, Any]], tmp_path: Path
) -> None:
    """Partial ``params`` overrides are merged onto the preset defaults."""
    captured = capture_call("scgo.runner_go.run_trials")

    minima = run_go(
        ["Pt", "Pt", "Pt", "Pt"],
        params={"calculator": "EMT"},
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
    )

    assert minima == []
    defaults = get_default_params()
    ga_defaults = defaults["optimizer_params"]["ga"]
    gok = captured["global_optimizer_kwargs"]
    assert gok["mutation_probability"] == ga_defaults["mutation_probability"]
    assert gok["offspring_fraction"] == ga_defaults["offspring_fraction"]
    assert gok["energy_tolerance"] == ga_defaults["energy_tolerance"]
    assert gok["early_stopping_niter"] == ga_defaults["early_stopping_niter"]
    assert gok["optimizer"] is not None
    assert int(gok["population_size"]) > 0
    assert captured["fmax_threshold"] == defaults["fmax_threshold"]
    assert captured["check_hessian"] == defaults["check_hessian"]


def test_run_go_partial_params_without_calculator_key_is_not_a_key_error(
    capture_call: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A partial ``params`` dict without ``calculator`` must never raise ``KeyError``."""
    captured = capture_call("scgo.runner_go.run_trials")
    monkeypatch.setattr("scgo.runner_go.get_calculator_class", lambda name: EMT)

    minima = run_go(
        ["Pt", "Pt"],
        params={"fmax_threshold": 0.01},
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
    )

    assert minima == []
    assert captured["fmax_threshold"] == 0.01


def test_run_go_partial_params_end_to_end_emt(tmp_path: Path) -> None:
    """End-to-end EMT smoke test for the partial-``params`` entry point."""
    minima = run_go(
        ["Pt", "Pt"],
        params={"calculator": "EMT"},
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
    )

    assert minima
    energy, atoms = minima[0]
    assert np.isfinite(float(energy))
    assert atoms.get_chemical_symbols() == ["Pt", "Pt"]


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: run_go("Pt3", params=None, verbosity=0), id="run_go"),
        pytest.param(
            lambda: run_go_campaign(["Pt2"], params=None, verbosity=0),
            id="run_go_campaign",
        ),
        pytest.param(
            lambda: run_ts_search("Pt2", ts_params=_emt_ts_gasc(), verbosity=0),
            id="run_ts_search",
        ),
        pytest.param(
            lambda: run_ts_campaign(
                [Atoms("Au2"), "Pt"], ts_params=_emt_ts_gasc(), verbosity=0
            ),
            id="run_ts_campaign",
        ),
        pytest.param(
            lambda: run_go_ts_campaign(
                ["H2"], go_params={}, ts_params=_emt_ts_gasc(), verbosity=0
            ),
            id="run_go_ts_campaign",
        ),
    ],
)
def test_public_runners_require_system_type(call: Callable[[], Any]) -> None:
    with pytest.raises(SCGOValidationError, match="system_type is required"):
        call()


def test_run_go_requires_adsorbates_for_adsorbate_system_types() -> None:
    with pytest.raises(SCGOValidationError, match="adsorbates is required"):
        run_go("Pt5", params=None, verbosity=0, system_type="gas_cluster_adsorbate")


def test_run_go_accepts_valid_adsorbates_input(
    capture_call: Callable[..., dict[str, Any]],
) -> None:
    captured = capture_call(
        "scgo.runner_go._run_go_trials", capture_args=("composition",)
    )
    run_go(
        ["Pt", "Pt", "Pt", "Pt", "Pt"],
        params=None,
        verbosity=0,
        system_type="gas_cluster_adsorbate",
        adsorbates=_adsorbates_oh(n=1),
    )
    assert captured["composition"] == ["Pt", "Pt", "Pt", "Pt", "Pt", "O", "H"]


def test_run_go_campaign_normalizes_items(
    capture_call: Callable[..., dict[str, Any]],
) -> None:
    captured = capture_call(
        "scgo.runner_go._run_go_campaign_compositions",
        return_value={},
        capture_args=("compositions",),
    )
    run_go_campaign(
        [Atoms("Au2"), "Pt", ["Cu", "Cu"]],
        params=None,
        verbosity=0,
        system_type="gas_cluster",
    )
    assert captured["compositions"] == [["Au", "Au"], ["Pt"], ["Cu", "Cu"]]


@pytest.mark.parametrize(
    ("formula", "wrong_core", "system_type", "use_surface"),
    [
        pytest.param(
            "HO2Ru9W2",
            ["Ru"] * 10 + ["W", "O"],
            "gas_cluster_adsorbate",
            False,
            id="gas",
        ),
        pytest.param(
            "Pt5O2H",
            ["Pt"] * 4 + ["O"],
            "surface_cluster_adsorbate",
            True,
            id="surface",
        ),
    ],
)
def test_run_go_campaign_reconciles_wrong_preset_core(
    formula: str,
    wrong_core: list[str],
    system_type: SystemType,
    use_surface: bool,
) -> None:
    params = {
        "adsorbate_definition": AdsorbateDefinition(
            core_symbols=wrong_core,
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        "adsorbate_fragment_template": _adsorbates_oh(n=1)[0],
    }
    parsed = parse_composition_arg(formula)
    context = _prep_campaign(
        [parsed if use_surface else formula],
        params=params,
        seed=42,
        surface_config=_surface_cfg() if use_surface else None,
        system_type=system_type,
    )
    assert get_composition_counts(context.compositions[0]) == get_composition_counts(
        parsed
    )
    assert len(context.composition_adsorbate) == 1
    ads_def, _ = context.composition_adsorbate[0]
    assert ads_def is not None
    assert list(ads_def.adsorbate_symbols) == ["O", "H"]
    assert get_composition_counts(
        list(ads_def.core_symbols) + list(ads_def.adsorbate_symbols)
    ) == get_composition_counts(parsed)


def test_run_go_campaign_resolves_adsorbate_per_composition() -> None:
    """Mixed-core adsorbate campaigns keep a distinct definition per composition."""
    oh = _adsorbates_oh(n=1)[0]
    context = _prep_campaign(
        [["Pt", "Pt", "Pt"], ["Pt"] * 5],
        system_type="gas_cluster_adsorbate",
        adsorbates=oh,
    )
    assert len(context.composition_adsorbate) == 2
    ads0, _ = context.composition_adsorbate[0]
    ads1, _ = context.composition_adsorbate[1]
    assert ads0 is not None and ads1 is not None
    assert list(ads0.core_symbols) == ["Pt", "Pt", "Pt"]
    assert list(ads1.core_symbols) == ["Pt"] * 5
    # Shared params must not pin a single last-write-wins adsorbate_definition.
    assert "adsorbate_definition" not in context.params
    assert context.user_params is None


def test_run_go_campaign_empty_raises() -> None:
    with pytest.raises(SCGOValidationError, match="empty"):
        run_go_campaign([], params=None, verbosity=0, system_type="gas_cluster")


def test_run_go_with_supplied_calculator_skips_mace_factory_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_go with an explicit calculator succeeds even if default MACE is unavailable."""

    def _no_mace(name: str) -> Any:
        raise SCGOValidationError(f"Calculator {name} is not available.")

    monkeypatch.setattr("scgo.runner_go.get_calculator_class", _no_mace)
    minima = run_go(
        ["Pt", "Pt"],
        params=None,
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
        calculator_for_global_optimization=EMT(),
    )
    assert minima and len(minima[0][1]) == 2


def test_run_go_campaign_preserves_user_params_provenance(
    capture_call: Callable[..., dict[str, Any]], tmp_path: Path
) -> None:
    """run_go_campaign forwards raw caller params (not surface-injected copy) as _user_params."""
    captured = capture_call(
        "scgo.runner_go._run_go_campaign_compositions", return_value={}
    )
    cfg = _surface_cfg()
    run_go_campaign(
        [["Pt", "Pt"]],
        params={"calculator": "EMT"},
        system_type="surface_cluster",
        surface_config=cfg,
        output_dir=tmp_path,
        verbosity=0,
    )
    assert captured["_has_user_params"] is True
    assert captured["_user_params"] == {"calculator": "EMT"}
    assert captured["params"]["surface_config"] is cfg


def test_run_go_campaign_reuses_supplied_calculator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A caller-supplied calculator is passed to every composition and never built."""
    captured_calcs: list[object] = []
    sentinel = MagicMock()

    def _record(*_a: Any, **kw: Any) -> list[Any]:
        captured_calcs.append(kw["calculator_for_global_optimization"])
        return []

    monkeypatch.setattr("scgo.runner_go._run_go_trials", _record)
    monkeypatch.setattr(
        "scgo.runner_go.get_calculator_class",
        lambda _n: (_ for _ in ()).throw(AssertionError("unexpected factory call")),
    )
    results = run_go_campaign(
        [["Pt", "Pt"], ["Au", "Au"]],
        params=get_testing_params(),
        seed=0,
        verbosity=0,
        system_type="gas_cluster",
        output_dir=tmp_path,
        clean=True,
        calculator_for_global_optimization=sentinel,
    )
    assert captured_calcs == [sentinel, sentinel]
    assert set(results) == {"Pt2", "Au2"}


def test_run_go_campaign_default_builds_one_calculator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a supplied calculator the campaign builds exactly one and reuses it."""
    captured_calcs: list[object] = []
    built: list[MagicMock] = []

    def counting_factory(name: str) -> MagicMock:
        cls = MagicMock(name=f"CalculatorClass-{name}")
        built.append(cls)
        return cls

    def _record(*_a: Any, **kw: Any) -> list[Any]:
        captured_calcs.append(kw["calculator_for_global_optimization"])
        return []

    monkeypatch.setattr("scgo.runner_go._run_go_trials", _record)
    monkeypatch.setattr("scgo.runner_go.get_calculator_class", counting_factory)
    run_go_campaign(
        [["Pt", "Pt"], ["Au", "Au"]],
        params=get_testing_params(),
        seed=0,
        verbosity=0,
        system_type="gas_cluster",
        output_dir=tmp_path,
        clean=True,
    )
    assert len(built) == 1
    assert captured_calcs == [built[0].return_value, built[0].return_value]


def test_run_ts_search_rejects_unknown_keyword_argument() -> None:
    """Public run_ts_search rejects unexpected keyword arguments with TypeError."""
    with pytest.raises(TypeError, match="cluster_adsorbate_config"):
        run_ts_search(  # type: ignore[call-arg]
            "Pt3",
            system_type="gas_cluster",
            cluster_adsorbate_config=None,
        )


def test_run_ts_search_requires_adsorbates_for_adsorbate_system_types() -> None:
    with pytest.raises(SCGOValidationError, match="adsorbates is required"):
        run_ts_search(
            "Pt5",
            ts_params={**_emt_ts_gasc()},
            verbosity=0,
            system_type="gas_cluster_adsorbate",
        )


def test_run_ts_search_passes_system_type(
    capture_call: Callable[..., dict[str, Any]],
) -> None:
    captured = capture_call("scgo.runner_ts._ts_search")
    cfg = _surface_cfg()
    run_ts_search(
        ["Pt", "Pt", "Pt", "Pt", "Pt"],
        ts_params=_emt_ts_surf_ads(cfg),
        verbosity=0,
        surface_config=cfg,
        system_type="surface_cluster_adsorbate",
        adsorbates=_adsorbates_oh(n=2),
    )
    assert captured["system_type"] == "surface_cluster_adsorbate"


def test_run_ts_campaign_derives_distinct_per_composition_seeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Multi-composition run_ts_campaign derives distinct deterministic child seeds."""
    seen_seeds: list[int | None] = []

    def _fake_ts_search(composition: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        seen_seeds.append(kwargs.get("seed"))
        return []

    monkeypatch.setattr(runner_ts_mod, "_ts_search", _fake_ts_search)
    run_ts_campaign(
        ["Pt3", "Pt4"],
        ts_params={"calculator": "EMT", "use_torchsim": False},
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        seed=1234,
        verbosity=0,
    )
    assert len(seen_seeds) == 2
    assert seen_seeds[0] is not None and seen_seeds[1] is not None
    assert seen_seeds[0] != seen_seeds[1]


def test_run_go_ts_campaign_accepts_params_only_surface_config(
    capture_call: Callable[..., dict[str, Any]], tmp_path: Path
) -> None:
    """Campaign APIs resolve top-level surface_config like single-run APIs."""
    cfg = _surface_cfg()
    captured = capture_call(
        "scgo.runner_ts._run_go_ts_pipeline",
        return_value={"formula": "x", "ts_total_count": 0, "ts_success_count": 0},
        capture_args=("composition", "system_type"),
    )
    run_go_ts_campaign(
        [["Pt", "Pt"]],
        go_params={"surface_config": cfg, "optimizer_params": {"ga": {}}},
        ts_params=_emt_ts_kwargs("surface_cluster", surface_config=cfg),
        output_dir=tmp_path / "camp",
        verbosity=0,
        system_type="surface_cluster",
        log_summary=False,
    )
    assert captured["composition"] == ["Pt", "Pt"]
    assert captured["system_type"] == "surface_cluster"


def test_run_go_campaign_allows_empty_surface_composition(tmp_path: Path) -> None:
    ctx = _prep_campaign(
        [[]],
        params={"surface_config": _slab_search_cfg()},
        output_dir=tmp_path / "camp",
        system_type="surface",
    )
    assert ctx.compositions == [[]]
    assert ctx.system_type == "surface"


def test_run_go_ts_campaign_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_pipeline(
        composition: list[str], system_type: str, **kwargs: Any
    ) -> dict[str, Any]:
        calls.append(
            {
                "composition": list(composition),
                "output_dir": kwargs.get("output_dir"),
                "seed": kwargs["seed"],
            }
        )
        return {"formula": "x", "ts_total_count": 0, "ts_success_count": 0}

    monkeypatch.setattr("scgo.runner_ts._run_go_ts_pipeline", _fake_pipeline)
    root = tmp_path / "camp"
    kwargs: dict[str, Any] = {
        "go_params": {},
        "ts_params": _emt_ts_gasc(),
        "seed": 12345,
        "verbosity": 0,
        "system_type": "gas_cluster",
        "log_summary": False,
    }
    run_go_ts_campaign(["Pt2", ["Au", "Au"]], output_dir=root, **kwargs)
    assert len(calls) == 2
    assert calls[0]["composition"] == ["Pt", "Pt"]
    assert calls[0]["output_dir"] == root
    assert calls[1]["composition"] == ["Au", "Au"]
    assert calls[1]["output_dir"] == root
    seeds = [c["seed"] for c in calls]
    assert len(set(seeds)) == 2

    calls.clear()
    run_go_ts_campaign(["Pt2", ["Au", "Au"]], output_dir=tmp_path / "camp2", **kwargs)
    assert [c["seed"] for c in calls] == seeds


def test_run_go_ts_emt_defaults_disable_torchsim_and_parallel_neb(
    capture_call: Callable[..., dict[str, Any]],
) -> None:
    """run_go_ts(..., go_params={'calculator': 'EMT'}, ts_params=None) disables TorchSim/parallel NEB."""
    captured = capture_call(
        "scgo.runner_ts._run_go_ts_pipeline", return_value={"ts_results": []}
    )
    run_go_ts(
        "Pt2",
        go_params={"calculator": "EMT"},
        ts_params=None,
        verbosity=0,
        system_type="gas_cluster",
    )
    assert captured["ts_kwargs"]["params"]["calculator"] == "EMT"
    assert captured["ts_kwargs"]["use_torchsim"] is False
    assert captured["ts_kwargs"]["use_parallel_neb"] is False


def test_run_go_ts_uses_default_go_and_ts_presets_when_missing(
    capture_call: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = capture_call(
        "scgo.runner_ts._run_go_ts_pipeline", return_value={"ts_results": []}
    )
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )
    run_go_ts(
        "Pt2",
        go_params=None,
        ts_params=None,
        verbosity=0,
        system_type="gas_cluster",
    )
    go_params = captured["go_params"]
    ts_kwargs = captured["ts_kwargs"]
    assert go_params["calculator"] == "MACE"
    assert ts_kwargs["params"]["calculator"] == "MACE"
    assert ts_kwargs["system_type"] == "gas_cluster"


@pytest.mark.parametrize(
    ("call", "match"),
    [
        pytest.param(
            lambda: run_go(
                "Pt3",
                params={"system_type": "gas_cluster", "optimizer_params": {"ga": {}}},
                verbosity=0,
                system_type="gas_cluster",
            ),
            "does not allow top-level go_params",
            id="run_go_top_level_system_type",
        ),
        pytest.param(
            lambda: run_go_ts(
                "H2",
                go_params={
                    "system_type": "gas_cluster",
                    "optimizer_params": {"ga": {}},
                },
                ts_params=_emt_ts_gasc(),
                verbosity=0,
                system_type="gas_cluster",
            ),
            "does not allow top-level go_params",
            id="run_go_ts_go_system_type",
        ),
        pytest.param(
            lambda: run_go_ts(
                "H2",
                go_params={"optimizer_params": {"ga": {}}},
                ts_params={
                    **_emt_ts_gasc(),
                    "system_type": "surface_cluster_adsorbate",
                },
                verbosity=0,
                system_type="gas_cluster",
            ),
            r"ts_params\['system_type'\]",
            id="run_go_ts_ts_system_type",
        ),
        pytest.param(
            lambda: run_ts_search(
                "Pt2",
                ts_params={
                    **_emt_ts_gasc(),
                    "system_type": "surface_cluster_adsorbate",
                    "surface_config": _surface_cfg(),
                },
                verbosity=0,
                system_type="gas_cluster",
            ),
            r"ts_params\['system_type'\]",
            id="run_ts_search_ts_system_type",
        ),
    ],
)
def test_runners_reject_forbidden_top_level_system_type(
    call: Callable[[], Any], match: str
) -> None:
    with pytest.raises(SCGOValidationError, match=match):
        call()


@pytest.mark.parametrize(
    "slot_key",
    [
        "system_type",
        "surface_config",
        "adsorbate_definition",
        "adsorbate_fragment_template",
        "cluster_adsorbate_config",
    ],
)
def test_run_go_rejects_optimizer_slot_identity_keys(slot_key: str) -> None:
    value: object
    if slot_key == "system_type":
        value = "gas_cluster"
    elif slot_key == "surface_config":
        value = _surface_cfg()
    elif slot_key == "adsorbate_definition":
        value = {
            "core_symbols": ["Pt", "Pt", "Pt"],
            "adsorbate_symbols": ["O", "H"],
            "adsorbate_fragment_lengths": [2],
        }
    elif slot_key == "adsorbate_fragment_template":
        value = _adsorbates_oh(n=1)[0]
    else:
        value = object()
    with pytest.raises(SCGOValidationError, match="identity keys"):
        run_go(
            "Pt3",
            params={"optimizer_params": {"ga": {slot_key: value}}},
            verbosity=0,
            system_type="gas_cluster",
        )


def test_run_go_ts_rejects_ts_surface_config_for_gas_system() -> None:
    with pytest.raises(SCGOValidationError, match="does not allow surface_config"):
        run_go_ts(
            "Pt2",
            go_params={"optimizer_params": {"ga": {}}},
            ts_params={**_emt_ts_gasc(), "surface_config": _surface_cfg()},
            verbosity=0,
            system_type="gas_cluster",
        )


def test_run_go_ts_rejects_mismatched_seeds() -> None:
    with pytest.raises(SCGOValidationError, match="Inconsistent random seeds"):
        run_go_ts(
            "H2",
            go_params={"seed": 1, "optimizer_params": {"ga": {}}},
            ts_params={**_emt_ts_gasc(), "seed": 2},
            seed=1,
            verbosity=0,
            system_type="gas_cluster",
        )


@pytest.mark.parametrize("mismatch_side", ["go", "ts"])
def test_run_go_ts_rejects_mismatched_run_surface_config(mismatch_side: str) -> None:
    cfg = _surface_cfg()
    cfg_b = make_pt111_surface_config(size=(4, 4, 1), pbc=True, fix_all_slab_atoms=True)
    ts_cfg = cfg if mismatch_side == "go" else cfg_b
    run_cfg = cfg_b if mismatch_side == "go" else cfg
    with pytest.raises(SCGOValidationError, match="surface_config"):
        run_go_ts(
            ["Pt", "Pt", "Pt", "Pt", "Pt"],
            go_params={"surface_config": cfg, "optimizer_params": {"ga": {}}},
            ts_params=_emt_ts_surf_ads(ts_cfg),
            verbosity=0,
            surface_config=run_cfg,
            system_type="surface_cluster_adsorbate",
            adsorbates=_adsorbates_oh(n=2),
        )


def test_run_go_ts_accepts_run_surface_config_without_go_top_level(
    capture_call: Callable[..., dict[str, Any]],
) -> None:
    captured = capture_call(
        "scgo.runner_ts._run_go_ts_pipeline", return_value={"ts_results": []}
    )
    cfg = _surface_cfg()
    run_go_ts(
        ["Pt", "Pt", "Pt", "Pt", "Pt"],
        go_params={"optimizer_params": {"ga": {}}},
        ts_params=_emt_ts_surf_ads(cfg),
        verbosity=0,
        surface_config=cfg,
        system_type="surface_cluster_adsorbate",
        adsorbates=_adsorbates_oh(n=2),
    )
    go_params = captured["go_params"]
    assert go_params["surface_config"] == cfg
    assert "surface_config" not in go_params["optimizer_params"]["ga"]
    assert "system_type" not in go_params["optimizer_params"]["ga"]


# ---------------------------------------------------------------------------
# SCGO database/file error handling in GO runners
# ---------------------------------------------------------------------------


def _raise_factory(exc_type: type[SCGOError]) -> Callable[..., None]:
    def _raise(*args: Any, **kwargs: Any) -> None:
        raise exc_type("simulated database failure")

    return _raise


@pytest.mark.parametrize("exc_type", [SCGODatabaseError, SCGOFileError])
def test_run_trials_logs_scgo_db_errors_from_final_tagging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc_type: type[SCGOError],
) -> None:
    """``run_trials`` catches and logs SCGO DB/file errors before re-raising."""
    monkeypatch.setattr(DB_TAG_TARGET, _raise_factory(exc_type))

    with (
        capture_logger_records(CORE_LOGGER_NAME) as records,
        pytest.raises(exc_type, match="simulated database failure"),
    ):
        run_go(
            ["Pt", "Pt"],
            params={"calculator": "EMT"},
            system_type="gas_cluster",
            verbosity=0,
            output_dir=tmp_path,
            clean=True,
        )

    assert any(
        "Failed to tag final minima in DB" in record.getMessage() for record in records
    ), "SCGO DB errors were not logged by the run_trials handler"


@pytest.mark.parametrize("exc_type", [SCGODatabaseError, SCGOFileError])
def test_run_go_campaign_survives_scgo_db_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc_type: type[SCGOError],
) -> None:
    """A DB tagging failure degrades to an empty result without aborting the campaign."""
    monkeypatch.setattr(DB_TAG_TARGET, _raise_factory(exc_type))

    results = run_go_campaign(
        [["Pt", "Pt"]],
        params={"calculator": "EMT"},
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
        clean=True,
    )

    assert results == {"Pt2": []}


@pytest.mark.parametrize(
    ("exc_type", "use_surface"),
    [
        pytest.param(ValueError, True, id="value_error_surface_path_key"),
        pytest.param(SCGODatabaseError, False, id="db_error_gas"),
        pytest.param(SCGOFileError, False, id="file_error_gas"),
    ],
)
def test_run_go_campaign_continues_after_failed_composition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc_type: type[Exception],
    use_surface: bool,
) -> None:
    """Recoverable per-composition errors map to [] under path_key and continue."""
    called: list[list[str]] = []

    def _fake_trials(
        composition: list[str],
        system_type: str,
        params: dict[str, Any],
        **kwargs: Any,
    ) -> list[tuple[float, Atoms]]:
        called.append(list(composition))
        if list(composition) == ["Pt", "Pt"]:
            raise exc_type("simulated failure")
        return [(0.0, Atoms("Au2"))]

    monkeypatch.setattr("scgo.runner_go._run_go_trials", _fake_trials)
    cfg = _slab_search_cfg() if use_surface else None
    results = run_go_campaign(
        [["Pt", "Pt"], ["Au", "Au"]],
        params={"calculator": "EMT"},
        system_type="surface_cluster" if use_surface else "gas_cluster",
        surface_config=cfg,
        verbosity=0,
        output_dir=tmp_path,
        clean=True,
    )

    assert called == [["Pt", "Pt"], ["Au", "Au"]]
    pt_key = "Pt2_pt_slab" if use_surface else "Pt2"
    au_key = "Au2_pt_slab" if use_surface else "Au2"
    assert results[pt_key] == []
    assert len(results[au_key]) == 1
    if use_surface:
        assert "Pt2" not in results


def test_run_go_ts_campaign_isolates_per_composition_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F16/T6: a failing composition in run_go_ts_campaign does not abort others."""

    def _fake_pipeline(composition: list[str], _system_type: str, **_kw: Any) -> Any:
        if list(composition) == ["Pt", "Pt"]:
            raise RuntimeError("simulated TS failure")
        return {"ts_total_count": 1, "ts_success_count": 1}

    monkeypatch.setattr("scgo.runner_ts._run_go_ts_pipeline", _fake_pipeline)

    results = run_go_ts_campaign(
        [["Pt", "Pt"], ["Au", "Au"]],
        go_params={"calculator": "EMT"},
        ts_params=_emt_ts_gasc(),
        system_type="gas_cluster",
        verbosity=0,
        output_dir=tmp_path,
    )

    assert results["Pt2"] == {}
    assert results["Au2"] == {"ts_total_count": 1, "ts_success_count": 1}


def test_run_go_trials_releases_owned_calc_before_gpu_gc_and_logs_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Owned calculator is dropped before release_gpu_memory; params['seed'] is logged."""
    import gc
    import weakref

    from scgo.runner_go import _run_go_trials

    calc_refs: list[weakref.ref[Any]] = []
    alive_at_release: list[bool] = []
    logged_seeds: list[Any] = []

    class _OwnedCalc(EMT):
        pass

    def _fake_cls(_name: str) -> type:
        def _build(**_kw: Any) -> _OwnedCalc:
            inst = _OwnedCalc()
            calc_refs.append(weakref.ref(inst))
            return inst

        return _build  # type: ignore[return-value]

    def _spy_log(**kw: Any) -> None:
        logged_seeds.append(kw["params"].get("seed"))

    def _spy_release(*_a: Any, **_kw: Any) -> None:
        gc.collect()
        alive_at_release.append(calc_refs[0]() is not None)

    monkeypatch.setattr("scgo.runner_go.get_calculator_class", _fake_cls)
    monkeypatch.setattr("scgo.runner_go.log_configuration", _spy_log)
    monkeypatch.setattr("scgo.runner_go.run_trials", lambda **_kw: [])
    monkeypatch.setattr("scgo.runner_go.release_gpu_memory", _spy_release)

    _run_go_trials(
        ["Pt", "Pt"],
        "gas_cluster",
        params={"calculator": "EMT"},
        seed=77,
        verbosity=0,
        output_dir=tmp_path,
    )
    assert logged_seeds == [77]
    assert alive_at_release == [False]


def test_run_go_campaign_validates_items_before_building_calculator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Duplicate path keys / invalid compositions fail before instantiating MLIP calculator."""

    def _fail_if_called(_name: str) -> Any:
        raise AssertionError("calculator must not be constructed before validation")

    monkeypatch.setattr("scgo.runner_go.get_calculator_class", _fail_if_called)
    with pytest.raises(SCGOValidationError, match="Duplicate campaign path_key"):
        _run_go_campaign_compositions(
            [["Pt", "Pt"], ["Pt", "Pt"]],
            "gas_cluster",
            params={"calculator": "MACE"},
            output_dir=tmp_path,
            verbosity=0,
        )
    with pytest.raises(SCGOValidationError, match="empty"):
        _run_go_campaign_compositions(
            [[]],
            "gas_cluster",
            params={"calculator": "MACE"},
            output_dir=tmp_path,
            verbosity=0,
        )
