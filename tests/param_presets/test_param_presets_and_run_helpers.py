"""Tests for parameter presets, top-level runner param allowlisting, and run-helper utilities."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_FMAX_THRESHOLD,
)
from scgo.exceptions import SCGOValidationError
from scgo.param_presets import (
    get_default_params,
    get_diversity_params,
    get_high_energy_params,
    get_minimal_ga_params,
    get_testing_params,
    get_uma_ga_benchmark_params,
)
from scgo.runner_go import (
    _EXPECTED_TOP_LEVEL_KEYS,
    _EXTRA_ACCEPTED_TOP_LEVEL_KEYS,
    _run_go_trials,
)
from scgo.utils.run_helpers import (
    _VALID_ALGO_PARAMS,
    _get_calculators,
    _normalize_optimizer_class,
    _resolve_fitness_strategy,
    diff_param_overrides,
    get_calculator_class,
    initialize_params,
    initialize_ts_params,
    log_configuration,
    log_params_resolution,
    prepare_algorithm_kwargs,
    resolve_auto_params,
    resolve_diversity_params,
    validate_algorithm_params,
)
from scgo.utils.search_budget import (
    auto_niter_local_relaxation,
    bh_auto_budget,
    ga_auto_budget,
)


def test_get_default_params_structure() -> None:
    """get_default_params should return a dict with expected top-level keys."""
    params = get_default_params()
    for key in [
        "calculator",
        "calculator_kwargs",
        "validate_with_hessian",
        "fmax_threshold",
        "check_hessian",
        "imag_freq_threshold",
        "optimizer_params",
        "enforce_adsorbate_subgraph_integrity",
    ]:
        assert key in params
    assert set(params["optimizer_params"].keys()) == {"simple", "bh", "ga"}
    assert params["optimizer_params"]["bh"]["temperature"] == "auto"
    assert params["optimizer_params"]["bh"]["dr"] == "auto"
    assert params["imag_freq_threshold"] == "auto"
    identity_keys = {
        "system_type",
        "surface_config",
        "adsorbate_definition",
        "adsorbate_fragment_template",
        "cluster_adsorbate_config",
    }
    for algo, slot in params["optimizer_params"].items():
        assert identity_keys.isdisjoint(slot), f"{algo} slot has identity keys"


def test_go_slots_share_uniqueness_defaults() -> None:
    params = get_default_params()
    for algo in ("simple", "bh", "ga"):
        slot = params["optimizer_params"][algo]
        assert slot["energy_tolerance"] == "auto"
        assert slot["comparator_tol"] == pytest.approx(DEFAULT_COMPARATOR_TOL)
        assert slot["comparator_pair_cor_max"] == "auto"
        assert slot["comparator_n_top"] is None


def test_direct_helper_auto_defaults_contract() -> None:
    """Direct helper and algorithm signatures expose 'auto' defaults consistently with presets."""
    from scgo.algorithms.basinhopping_go import bh_go
    from scgo.algorithms.geneticalgorithm_go_torchsim import ga_go
    from scgo.ase_ga_patches.mutations.rattle import (
        AnisotropicRattleMutation,
        RattleMutation,
    )
    from scgo.minima_search.core import run_trials
    from scgo.surface.constraints import attach_slab_constraints
    from scgo.surface.partition import resolve_slab_search_partition
    from scgo.ts_search.transition_state_io import write_final_unique_ts
    from scgo.ts_search.transition_state_run import (
        run_transition_state_search,
        validate_initial_neb_path,
    )
    from scgo.utils.helpers import filter_unique_minima, is_true_minimum

    expected: list[tuple[Any, dict[str, Any]]] = [
        (is_true_minimum, {"imag_freq_threshold": "auto"}),
        (
            filter_unique_minima,
            {"energy_tolerance": "auto", "comparator_pair_cor_max": "auto"},
        ),
        (
            run_trials,
            {"validate_with_hessian": False, "imag_freq_threshold": "auto"},
        ),
        (
            bh_go,
            {"dr": "auto", "temperature": "auto", "energy_tolerance": "auto"},
        ),
        (ga_go, {"energy_tolerance": "auto"}),
        (
            run_transition_state_search,
            {
                "minima_energy_tolerance": "auto",
                "ts_energy_tolerance": "auto",
                "similarity_pair_cor_max": "auto",
            },
        ),
        (
            write_final_unique_ts,
            {"energy_tolerance": "auto", "similarity_pair_cor_max": "auto"},
        ),
        (RattleMutation.__init__, {"rattle_strength": "auto"}),
        (
            AnisotropicRattleMutation.__init__,
            {"in_plane_strength": "auto", "normal_strength": "auto"},
        ),
        (validate_initial_neb_path, {"min_endpoint_displacement": "auto"}),
        (resolve_slab_search_partition, {"layer_cluster_threshold_ang": "auto"}),
        (attach_slab_constraints, {"layer_cluster_threshold_ang": "auto"}),
    ]
    for fn, defaults in expected:
        params = inspect.signature(fn).parameters
        for key, val in defaults.items():
            assert params[key].default == val, f"{fn.__qualname__}.{key}"


@pytest.mark.requires_mace
def test_torchsim_ga_params_stamps_surface_config_top_level_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surface builders put ``surface_config`` on the top-level dict, not in slots."""
    import torch
    from ase.build import fcc111
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators import torchsim_helpers as th
    from scgo.param_presets import get_torchsim_ga_params
    from scgo.surface.config import SurfaceSystemConfig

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

    monkeypatch.setattr(th, "_load_default_mace_model", lambda *_a, **_k: _DummyMace())

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    params = get_torchsim_ga_params(
        system_type="surface_cluster", surface_config=cfg, seed=1
    )
    assert params["surface_config"] is cfg
    for algo in ("simple", "bh", "ga"):
        assert "surface_config" not in params["optimizer_params"][algo]
        assert "system_type" not in params["optimizer_params"][algo]


@pytest.mark.parametrize(
    "builder_name",
    [
        "get_low_effort_torchsim_ga_params",
        "get_low_effort_upet_ga_params",
        "get_low_effort_uma_ga_params",
    ],
)
def test_low_effort_builders_stamp_surface_config_top_level_only(
    monkeypatch: pytest.MonkeyPatch, builder_name: str
) -> None:
    """Low-effort GO builders mirror TorchSim: top-level surface only, no slot identity."""
    from ase.build import fcc111

    import scgo.param_presets as presets
    from scgo.surface.config import SurfaceSystemConfig

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)

    def _fake_torchsim(**kwargs: Any) -> Any:
        p: dict[str, Any] = dict(get_default_params())
        if kwargs.get("surface_config") is not None:
            p["surface_config"] = kwargs["surface_config"]
        return p

    def _fake_build(calculator: str, **kwargs: Any) -> Any:
        p: dict[str, Any] = dict(get_default_params())
        p["calculator"] = calculator
        if kwargs.get("calculator_kwargs") is not None:
            p["calculator_kwargs"] = dict(kwargs["calculator_kwargs"])
        if kwargs.get("model_name") is not None:
            p["calculator_kwargs"]["model_name"] = kwargs["model_name"]
        p["optimizer_params"]["ga"]["relaxer"] = object()
        return p

    monkeypatch.setattr(presets, "get_torchsim_ga_params", _fake_torchsim)
    monkeypatch.setattr(presets, "_build_ga_calculator_params", _fake_build)

    builder = getattr(presets, builder_name)
    kwargs: dict[str, Any] = {
        "system_type": "surface_cluster",
        "surface_config": cfg,
        "seed": 1,
    }
    if builder_name == "get_low_effort_upet_ga_params":
        kwargs["model_name"] = "pet-mad-s"
        kwargs["version"] = "1.6.0"
    elif builder_name == "get_low_effort_uma_ga_params":
        kwargs["model_name"] = "uma-s-1p2p1"
        kwargs["uma_task"] = "oc25"
    params = builder(**kwargs)
    assert params["surface_config"] is cfg
    for algo in ("simple", "bh", "ga"):
        assert "surface_config" not in params["optimizer_params"][algo]
        assert "system_type" not in params["optimizer_params"][algo]


def test_get_minimal_ga_params_merged_with_defaults() -> None:
    """initialize_params should deep-merge minimal GA params with defaults."""
    base = get_default_params()
    minimal = get_minimal_ga_params(seed=42, model_name="mace_mp_small")

    merged = initialize_params(minimal)

    assert merged["validate_with_hessian"] == base["validate_with_hessian"]
    assert merged["calculator"] == "MACE"
    assert merged["seed"] == 42
    assert merged["calculator_kwargs"]["model_name"] == "mace_mp_small"

    default_ga: dict[str, Any] = dict(base["optimizer_params"]["ga"])
    minimal_ga: dict[str, Any] = dict(minimal["optimizer_params"]["ga"])
    merged_ga = merged["optimizer_params"]["ga"]
    for key, default_value in default_ga.items():
        if key in minimal_ga:
            assert merged_ga[key] == minimal_ga[key]
        else:
            assert merged_ga[key] == default_value

    assert merged["n_jobs"] == 1
    assert merged_ga["n_jobs_offspring"] is None


def test_initialize_params_deep_merge_user_overrides() -> None:
    """User overrides should replace only the provided nested keys."""
    user = {
        "calculator": "EMT",
        "optimizer_params": {
            "bh": {
                "niter": 5,
            },
        },
    }
    merged = initialize_params(user)

    assert merged["calculator"] == "EMT"
    assert merged["calculator_kwargs"] == {}

    bh_params = merged["optimizer_params"]["bh"]
    assert bh_params["niter"] == 5
    assert "temperature" in bh_params

    assert "ga" in merged["optimizer_params"]

    uma = initialize_params({"calculator": "UMA"})
    assert uma["calculator_kwargs"] == {
        "model_name": "uma-s-1p2p1",
        "task_name": "oc25",
    }


def test_validate_algorithm_params_accepts_known_keys() -> None:
    """Each algorithm accepts its declared key set without raising."""
    for algo, keys in _VALID_ALGO_PARAMS.items():
        validate_algorithm_params(dict.fromkeys(keys), algo)


def test_validate_algorithm_params_raises_on_unexpected_keys() -> None:
    """validate_algorithm_params should fail on unexpected keys."""
    with pytest.raises(SCGOValidationError, match="Unexpected BH algorithm parameters"):
        validate_algorithm_params({"niter": 10, "unknown_key": 123}, chosen_go="bh")
    with pytest.raises(SCGOValidationError, match="Unexpected GA algorithm parameters"):
        validate_algorithm_params({"not_a_real_algo_key": 1}, chosen_go="ga")


def test_validate_algorithm_params_accepts_offspring_fraction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """GA-specific key `offspring_fraction` should NOT trigger an unexpected-key warning."""
    caplog.set_level("WARNING")
    algo_params = {"offspring_fraction": 0.5}

    validate_algorithm_params(algo_params, chosen_go="ga")

    warnings = [rec.message for rec in caplog.records]
    assert not any("Unexpected GA algorithm parameters" in str(msg) for msg in warnings)


def test_validate_algorithm_params_rejects_surface_config() -> None:
    """``surface_config`` is identity — forbidden in optimizer slots."""
    with pytest.raises(SCGOValidationError, match="Unexpected GA algorithm parameters"):
        validate_algorithm_params({"surface_config": None}, chosen_go="ga")


def test_accepted_top_level_keys_match_defaults_union() -> None:
    """Top-level allowlist equals get_default_params() keys plus the extra accepted keys."""
    expected = {
        "validate_with_hessian",
        "calculator",
        "calculator_kwargs",
        "surface_config",
        "fmax_threshold",
        "check_hessian",
        "imag_freq_threshold",
        "optimizer_params",
        "fitness_strategy",
        "diversity_reference_db",
        "diversity_max_references",
        "diversity_update_interval",
        "tag_final_minima",
        "connectivity_factor",
        "allow_cluster_fragmentation",
        "allow_adsorbate_surface_detachment",
        "enforce_adsorbate_subgraph_integrity",
        "freeze_adsorbate_internal_geometry",
        "adsorbate_definition",
        "adsorbate_fragment_template",
        "cluster_adsorbate_config",
        "n_jobs",
        "validation_n_jobs",
        "seed",
        "target_point_group",
        "symmetry_tol",
        "symmetry_rmsd_max",
        "go_target_mode",
        "freeze_core_geometry",
        "reference_core",
    }
    assert set(get_default_params().keys()) | _EXTRA_ACCEPTED_TOP_LEVEL_KEYS == expected
    assert frozenset(expected) == _EXPECTED_TOP_LEVEL_KEYS


def test_validation_n_jobs_accepted_by_param_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "scgo.runner_go.run_trials", lambda **kwargs: captured.update(kwargs) or []
    )
    params = get_testing_params()
    params["calculator"] = "EMT"
    params["validation_n_jobs"] = 2
    result = _run_go_trials(
        ["Pt", "Pt", "Pt", "Pt"],
        "gas_cluster",
        params=params,
        seed=0,
        verbosity=0,
        output_dir=tmp_path,
    )
    assert result == []
    assert captured["validation_n_jobs"] == 2


def test_unexpected_top_level_param_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scgo.runner_go.run_trials", lambda **_kwargs: [])
    params: dict[str, Any] = dict(get_testing_params())
    params["calculator"] = "EMT"
    params["not_a_real_param"] = 1
    with pytest.raises(SCGOValidationError, match="Unexpected parameter keys"):
        _run_go_trials(
            ["Pt", "Pt", "Pt", "Pt"],
            "gas_cluster",
            params=params,
            seed=0,
            verbosity=0,
            output_dir=tmp_path,
        )


def test_top_level_n_jobs_cascades_to_ga(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Top-level ``n_jobs`` fans out to GA population init and offspring."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "scgo.runner_go.run_trials", lambda **kwargs: captured.update(kwargs) or []
    )
    params = get_testing_params()
    params["calculator"] = "EMT"
    params["optimizer_params"]["ga"]["population_size"] = 4
    params["n_jobs"] = -2
    _run_go_trials(
        ["Pt", "Pt", "Pt", "Pt"],
        "gas_cluster",
        params=params,
        seed=0,
        verbosity=0,
        output_dir=tmp_path,
    )
    ga_kwargs = captured["global_optimizer_kwargs"]
    assert ga_kwargs["n_jobs_population_init"] == -2
    assert ga_kwargs["n_jobs_offspring"] == -2


def test_per_stage_override_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit per-stage key overrides the top-level ``n_jobs`` for that stage."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "scgo.runner_go.run_trials", lambda **kwargs: captured.update(kwargs) or []
    )
    params = get_testing_params()
    params["calculator"] = "EMT"
    params["optimizer_params"]["ga"]["population_size"] = 4
    params["n_jobs"] = -2
    params["optimizer_params"]["ga"]["n_jobs_offspring"] = 1
    _run_go_trials(
        ["Pt", "Pt", "Pt", "Pt"],
        "gas_cluster",
        params=params,
        seed=0,
        verbosity=0,
        output_dir=tmp_path,
    )
    ga_kwargs = captured["global_optimizer_kwargs"]
    assert ga_kwargs["n_jobs_population_init"] == -2  # inherits top-level
    assert ga_kwargs["n_jobs_offspring"] == 1  # explicit override


def test_validation_n_jobs_inherits_top_level_n_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``validation_n_jobs`` inherits top-level ``n_jobs`` when not set directly."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "scgo.runner_go.run_trials", lambda **kwargs: captured.update(kwargs) or []
    )
    params = get_testing_params()
    params["calculator"] = "EMT"
    params["optimizer_params"]["ga"]["population_size"] = 4
    params["n_jobs"] = -2
    _run_go_trials(
        ["Pt", "Pt", "Pt", "Pt"],
        "gas_cluster",
        params=params,
        seed=0,
        verbosity=0,
        output_dir=tmp_path,
    )
    assert captured["validation_n_jobs"] == -2


def test_get_testing_params_is_lightweight() -> None:
    """get_testing_params should favour EMT and very small iteration counts."""
    params = get_testing_params()
    defaults = get_default_params()

    assert params["calculator"] == "EMT"
    assert params["validate_with_hessian"] == defaults["validate_with_hessian"]
    assert params["tag_final_minima"] == defaults["tag_final_minima"]
    bh = params["optimizer_params"]["bh"]
    ga = params["optimizer_params"]["ga"]

    assert isinstance(bh["niter"], int) and bh["niter"] <= 5
    assert isinstance(ga["population_size"], int) and ga["population_size"] <= 10
    assert isinstance(ga["niter"], int) and ga["niter"] <= 5


def test_get_testing_params_merges_like_defaults() -> None:
    """Sparse overrides on get_testing_params still deep-merge with defaults."""
    merged = initialize_params({"calculator": "EMT"})
    testing = get_testing_params()
    assert set(testing.keys()) == set(get_default_params().keys())
    assert (
        merged["optimizer_params"]["ga"]["vacuum"]
        == get_default_params()["optimizer_params"]["ga"]["vacuum"]
    )


def test_initialize_ts_params_sparse_merge() -> None:
    """Sparse TS dicts deep-merge onto get_ts_search_params defaults."""
    merged = initialize_ts_params(
        {"calculator": "EMT", "neb_n_images": 7},
        system_type="gas_cluster",
    )
    base = initialize_ts_params(None, system_type="gas_cluster")
    assert merged["calculator"] == "EMT"
    assert merged["neb_n_images"] == 7
    assert merged["neb_fmax"] == base["neb_fmax"]
    assert merged["energy_gap_threshold"] == base["energy_gap_threshold"]


def test_initialize_ts_params_calculator_kwargs_deep_merge() -> None:
    user = {
        "calculator_kwargs": {"model_name": "mace_mp_small"},
    }
    merged = initialize_ts_params(user, system_type="gas_cluster")
    assert merged["calculator_kwargs"]["model_name"] == "mace_mp_small"

    # Calculator change must replace GO kwargs wholesale (no UMA task_name leak).
    go = {
        "calculator": "UMA",
        "calculator_kwargs": {"model_name": "uma-s-1p2", "task_name": "oc25"},
    }
    switched = initialize_ts_params(
        {"calculator": "MACE", "calculator_kwargs": {"model_name": "mace_mp_small"}},
        system_type="gas_cluster",
        go_params=go,
    )
    assert switched["calculator"] == "MACE"
    assert switched["calculator_kwargs"] == {"model_name": "mace_mp_small"}


def test_diff_param_overrides_nested_paths() -> None:
    base = get_default_params()
    merged = initialize_params({"optimizer_params": {"ga": {"niter": 5}}})
    overrides = diff_param_overrides(base, merged)
    assert "optimizer_params.ga.niter" in overrides
    assert overrides["optimizer_params.ga.niter"] == 5


def test_log_params_resolution_logs_overrides(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    user = {"calculator": "EMT"}
    merged = initialize_params(user)
    log_params_resolution(
        "SCGO",
        source_label="get_default_params()",
        user_params=user,
        merged=merged,
        base=get_default_params(),
        verbosity=1,
    )
    assert any("merged user overrides" in rec.message for rec in caplog.records)
    assert any("calculator" in rec.message for rec in caplog.records)


def test_log_params_resolution_no_user_dict(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    merged = get_default_params()
    log_params_resolution(
        "SCGO",
        source_label="get_default_params()",
        user_params=None,
        merged=merged,
        base=merged,
        verbosity=1,
    )
    assert any("no user overrides" in rec.message for rec in caplog.records)


def test_get_high_energy_params_sets_fitness_strategy() -> None:
    params = get_high_energy_params()
    assert params["fitness_strategy"] == "high_energy"
    assert params["optimizer_params"]["ga"]["population_size"] == "auto"
    assert params["optimizer_params"]["bh"]["temperature"] == pytest.approx(2.0)


def test_get_diversity_params_sets_reference_db() -> None:
    params = get_diversity_params(
        reference_db_glob="Pt*_searches/**/*.db",
        max_references=50,
        update_interval=2,
    )
    assert params["fitness_strategy"] == "diversity"
    assert params["diversity_reference_db"] == "Pt*_searches/**/*.db"
    diversity = resolve_diversity_params(
        dict(params["optimizer_params"]["ga"]), dict(params), "ga"
    )
    assert diversity["diversity_max_references"] == 50
    assert diversity["diversity_update_interval"] == 2


def test_get_uma_ga_benchmark_params_structure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch_sim")
    import torch

    from scgo.calculators import torchsim_helpers as th

    monkeypatch.setattr(
        th, "_load_default_fairchem_model", lambda **_k: torch.nn.Linear(1, 1)
    )
    params = get_uma_ga_benchmark_params(seed=7)
    assert params["calculator"] == "UMA"
    assert params["seed"] == 7
    assert params["optimizer_params"]["ga"]["relaxer"] is not None


class TestResolveAutoParams:
    """Tests for resolve_auto_params function."""

    @pytest.mark.parametrize(
        "key,value,composition_len,chosen_go,expect_missing,expected_fn",
        [
            pytest.param(
                "niter",
                "auto",
                5,
                "bh",
                False,
                lambda comp: bh_auto_budget(comp, system_type="gas_cluster"),
                id="niter_auto_resolves",
            ),
            pytest.param(
                "niter",
                None,
                5,
                "bh",
                False,
                lambda comp: bh_auto_budget(comp, system_type="gas_cluster"),
                id="niter_none_resolves",
            ),
            pytest.param(
                "niter",
                42,
                5,
                "bh",
                False,
                lambda _comp: 42,
                id="niter_explicit_preserved",
            ),
            pytest.param(
                "niter_local_relaxation",
                "auto",
                5,
                "bh",
                False,
                auto_niter_local_relaxation,
                id="niter_local_relaxation_auto_resolves",
            ),
            pytest.param(
                "population_size",
                "auto",
                10,
                "ga",
                False,
                lambda comp: ga_auto_budget(comp, system_type="gas_cluster")[0],
                id="population_size_auto_ga_resolves",
            ),
            pytest.param(
                "population_size",
                "auto",
                10,
                "bh",
                True,
                None,
                id="population_size_ignored_non_ga",
            ),
        ],
    )
    def test_resolve_auto_params_single_key(
        self,
        key: str,
        value: Any,
        composition_len: int,
        chosen_go: str,
        expect_missing: bool,
        expected_fn: Callable[[list[str]], int] | None,
    ) -> None:
        composition = ["Pt"] * composition_len
        resolved = resolve_auto_params({key: value}, composition, chosen_go)

        if expect_missing:
            assert key not in resolved
            return

        assert expected_fn is not None
        assert resolved[key] == expected_fn(composition)

    def test_resolve_auto_params_mixed(self) -> None:
        """Test resolve_auto_params handles multiple auto parameters."""
        composition = ["Pt"] * 8
        algo_params = {
            "niter": "auto",
            "niter_local_relaxation": "auto",
            "population_size": "auto",
        }

        resolved = resolve_auto_params(algo_params, composition, "ga")

        expected_pop, expected_gen = ga_auto_budget(
            composition, system_type="gas_cluster"
        )
        assert resolved == {
            "niter": expected_gen,
            "niter_local_relaxation": auto_niter_local_relaxation(composition),
            "population_size": expected_pop,
        }

    def test_prepare_algorithm_kwargs_surface_ga_floors_niter_local(self) -> None:
        from ase.build import fcc111

        from scgo.constants import SURFACE_GA_MIN_LOCAL_RELAX_STEPS
        from scgo.surface.config import SurfaceSystemConfig

        slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
        cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
        composition = ["Pt"] * 4
        top = {"surface_config": cfg}
        assert (
            prepare_algorithm_kwargs(
                {"niter_local_relaxation": "auto"},
                top,
                composition,
                "ga",
                system_type="surface_cluster",
            )["niter_local_relaxation"]
            >= SURFACE_GA_MIN_LOCAL_RELAX_STEPS
        )
        assert (
            prepare_algorithm_kwargs(
                {"niter_local_relaxation": 40},
                top,
                composition,
                "ga",
                system_type="surface_cluster",
            )["niter_local_relaxation"]
            == SURFACE_GA_MIN_LOCAL_RELAX_STEPS
        )


class TestNormalizeOptimizerClass:
    """Tests for _normalize_optimizer_class helper function."""

    def test_normalize_optimizer_string(self) -> None:
        """Test _normalize_optimizer_class converts optimizer string to class."""
        from ase.optimize import LBFGS

        assert _normalize_optimizer_class("LBFGS") is LBFGS

    def test_normalize_optimizer_class(self) -> None:
        """Test _normalize_optimizer_class preserves optimizer class."""
        from ase.optimize import LBFGS

        optimizer_class = _normalize_optimizer_class(LBFGS)

        assert optimizer_class is LBFGS


class TestResolveFitnessStrategy:
    """Tests for _resolve_fitness_strategy helper function."""

    def test_resolve_fitness_strategy_from_top_level(self) -> None:
        """Test _resolve_fitness_strategy inherits from top-level params."""
        algo_params: dict[str, Any] = {}
        params = {"fitness_strategy": "high_energy"}

        strategy = _resolve_fitness_strategy(algo_params, params)

        assert strategy == "high_energy"

    def test_resolve_fitness_strategy_none_inherits_from_top_level(self) -> None:
        """Preset None in optimizer_params should inherit from top-level."""
        algo_params: dict[str, Any] = {"fitness_strategy": None}
        params = {"fitness_strategy": "high_energy"}

        strategy = _resolve_fitness_strategy(algo_params, params)

        assert strategy == "high_energy"

    def test_resolve_fitness_strategy_algorithm_override(self) -> None:
        """Test _resolve_fitness_strategy uses algorithm-specific override."""
        algo_params = {"fitness_strategy": "diversity"}
        params = {"fitness_strategy": "high_energy"}

        strategy = _resolve_fitness_strategy(algo_params, params)

        assert strategy == "diversity"


class TestResolveDiversityParams:
    """Tests for resolve_diversity_params function."""

    def test_resolve_diversity_params_from_algo_params(self) -> None:
        """Test resolve_diversity_params extracts from algo_params."""
        algo_params = {
            "diversity_reference_db": "test.db",
            "diversity_max_references": 50,
            "diversity_update_interval": 10,
        }
        params: dict[str, Any] = {}

        diversity = resolve_diversity_params(algo_params, params, "ga")

        assert diversity["diversity_reference_db"] == "test.db"
        assert diversity["diversity_max_references"] == 50
        assert diversity["diversity_update_interval"] == 10

    def test_resolve_diversity_params_from_top_level(self) -> None:
        """Test resolve_diversity_params extracts from top-level params."""
        algo_params: dict[str, Any] = {}
        params = {
            "diversity_reference_db": "top_level.db",
            "diversity_max_references": 75,
            "diversity_update_interval": 15,
        }

        diversity = resolve_diversity_params(algo_params, params, "ga")

        assert diversity["diversity_reference_db"] == "top_level.db"
        assert diversity["diversity_max_references"] == 75
        assert diversity["diversity_update_interval"] == 15

    def test_resolve_diversity_params_algo_overrides_top_level(self) -> None:
        """Test algo_params override top-level params."""
        algo_params = {
            "diversity_reference_db": "algo.db",
            "diversity_max_references": 30,
        }
        params = {
            "diversity_reference_db": "top.db",
            "diversity_max_references": 100,
            "diversity_update_interval": 5,
        }

        diversity = resolve_diversity_params(algo_params, params, "ga")

        assert diversity["diversity_reference_db"] == "algo.db"
        assert diversity["diversity_max_references"] == 30
        assert diversity["diversity_update_interval"] == 5

    def test_resolve_diversity_params_defaults(self) -> None:
        """Test resolve_diversity_params uses defaults when not provided."""
        algo_params = {"diversity_reference_db": "test.db"}
        params: dict[str, Any] = {}

        diversity = resolve_diversity_params(algo_params, params, "ga")

        assert diversity["diversity_reference_db"] == "test.db"
        assert diversity["diversity_max_references"] == 100
        assert diversity["diversity_update_interval"] == 5

    def test_resolve_diversity_params_missing_reference_db_raises(self) -> None:
        """Test resolve_diversity_params raises error when reference_db missing."""
        algo_params: dict[str, Any] = {}
        params: dict[str, Any] = {}

        with pytest.raises(
            SCGOValidationError, match="diversity_reference_db is required"
        ):
            resolve_diversity_params(algo_params, params, "ga")

    def test_resolve_diversity_params_error_message_includes_algorithm(self) -> None:
        """Test error message includes algorithm name."""
        algo_params: dict[str, Any] = {}
        params: dict[str, Any] = {}

        with pytest.raises(
            SCGOValidationError, match="diversity_reference_db is required"
        ) as exc_info:
            resolve_diversity_params(algo_params, params, "bh")

        error_msg = str(exc_info.value)
        assert "bh" in error_msg


class TestLogConfiguration:
    """Tests for log_configuration function."""

    def test_log_configuration_output(self, caplog: pytest.LogCaptureFixture) -> None:
        """Test log_configuration logs configuration details."""
        caplog.set_level(logging.INFO)
        params = {
            "calculator": "EMT",
            "validate_with_hessian": False,
            "check_hessian": True,
            "fmax_threshold": DEFAULT_FMAX_THRESHOLD,
            "imag_freq_threshold": "auto",
        }
        optimizer_kwargs = {"niter": 10, "temperature": 0.01}

        log_configuration(
            params=params,
            chosen_go="bh",
            cluster_formula="Pt3",
            n_atoms=3,
            global_optimizer_kwargs=optimizer_kwargs,
            verbosity=1,
        )

        log_output = caplog.text
        assert "Pt3" in log_output
        assert "BH" in log_output or "bh" in log_output
        assert "EMT" in log_output

    def test_log_configuration_quiet_mode(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test log_configuration doesn't log in quiet mode."""
        caplog.set_level(logging.INFO)
        params = {"calculator": "EMT"}
        optimizer_kwargs = {"niter": 10}

        log_configuration(
            params=params,
            chosen_go="bh",
            cluster_formula="Pt3",
            n_atoms=3,
            global_optimizer_kwargs=optimizer_kwargs,
            verbosity=0,
        )

        assert len(caplog.records) == 0

    def test_log_configuration_redacts_relaxer_model_dump(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test log_configuration keeps relaxer logging compact."""
        caplog.set_level(logging.INFO)
        params = {
            "calculator": "EMT",
            "validate_with_hessian": False,
            "check_hessian": True,
            "fmax_threshold": DEFAULT_FMAX_THRESHOLD,
            "imag_freq_threshold": "auto",
        }

        class _VerboseRelaxer:
            def __repr__(self) -> str:
                return "VerboseRelaxer(model=VERY_LONG_MODEL_DUMP)"

        optimizer_kwargs = {"relaxer": _VerboseRelaxer()}

        log_configuration(
            params=params,
            chosen_go="ga",
            cluster_formula="Pt3",
            n_atoms=3,
            global_optimizer_kwargs=optimizer_kwargs,
            verbosity=1,
        )

        log_output = caplog.text
        assert "SCGO optimizer: relaxer=<_VerboseRelaxer>" in log_output
        assert "VERY_LONG_MODEL_DUMP" not in log_output


class TestGetCalculatorClass:
    """Tests for get_calculator_class function."""

    def test_get_calculator_class_valid(self) -> None:
        """Test get_calculator_class returns exact ASE EMT class."""
        from ase.calculators.emt import EMT

        assert get_calculator_class("EMT") is EMT

    def test_get_calculator_class_unknown_raises(self) -> None:
        """Test get_calculator_class raises error for unknown calculator."""
        with pytest.raises(SCGOValidationError, match="Unknown calculator"):
            get_calculator_class("UNKNOWN_CALC")

    def test_get_calculator_class_unavailable_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test get_calculator_class raises error for unavailable calculator."""
        emt = _get_calculators()["EMT"]
        monkeypatch.setattr(
            "scgo.utils.run_helpers._get_calculators",
            lambda: {"EMT": emt, "TEST": None},
        )
        with pytest.raises(SCGOValidationError, match="not available"):
            get_calculator_class("TEST")


@pytest.mark.requires_upet
@pytest.mark.slow
def test_get_low_effort_upet_ga_params_structure() -> None:
    """UPET low-effort GO preset: reduced budget + attached relaxer (no CUDA)."""
    pytest.importorskip("upet")
    from scgo.param_presets import get_low_effort_upet_ga_params

    params = get_low_effort_upet_ga_params(
        system_type="gas_cluster",
        seed=42,
    )
    assert params["calculator"] == "UPET"
    assert params["n_jobs"] == 1
    assert params["calculator_kwargs"] == {
        "model_name": "pet-mad-s",
        "version": "1.6.0",
    }
    ga = params["optimizer_params"]["ga"]
    assert ga["niter"] == 3
    assert ga["population_size"] == 13
    assert ga["niter_local_relaxation"] == 70
    assert params["n_jobs"] == 1
    assert ga["n_jobs_population_init"] is None
    assert ga["early_stopping_niter"] == 0
    assert ga["relaxer"] is not None
    assert ga["relaxer"].upet_model_name == "pet-mad-s"
    assert ga["relaxer"].upet_version == "1.6.0"
    assert ga["relaxer"].max_steps is None


def test_get_low_effort_upet_ga_params_relaxer_matches_nondefault_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-default model_name must reach attach (same PES as ASE calc)."""
    from scgo.param_presets import get_low_effort_upet_ga_params

    captured: dict[str, Any] = {}

    def _fake_attach(
        ga: dict[str, Any], calculator_kwargs: dict[str, Any], **kwargs: Any
    ) -> None:
        captured["calculator_kwargs"] = dict(calculator_kwargs)
        ga["relaxer"] = SimpleNamespace(max_steps=kwargs.get("max_steps"))

    monkeypatch.setattr("scgo.param_presets._attach_torchsim_relaxer", _fake_attach)
    params = get_low_effort_upet_ga_params(
        system_type="gas_cluster",
        model_name="pet-mad-xl",
        version="2.0.0",
    )
    assert captured["calculator_kwargs"] == {
        "model_name": "pet-mad-xl",
        "version": "2.0.0",
    }
    assert params["optimizer_params"]["ga"]["relaxer"].max_steps is None


@pytest.mark.requires_uma
@pytest.mark.slow
def test_get_low_effort_uma_ga_params_structure() -> None:
    """UMA low-effort GO preset: reduced budget + attached default uma-s-1p2p1 relaxer."""
    pytest.importorskip("fairchem")
    from scgo.param_presets import get_low_effort_uma_ga_params

    params = _skip_if_model_unavailable(
        lambda: get_low_effort_uma_ga_params(
            system_type="gas_cluster",
            seed=42,
        )
    )
    assert params["calculator"] == "UMA"
    assert params["calculator_kwargs"] == {
        "model_name": "uma-s-1p2p1",
        "task_name": "oc25",
    }
    ga = params["optimizer_params"]["ga"]
    assert ga["niter"] == 3
    assert ga["population_size"] == 13
    assert ga["niter_local_relaxation"] == 70
    assert params["n_jobs"] == 1
    assert ga["n_jobs_population_init"] is None
    assert ga["early_stopping_niter"] == 0
    assert ga["relaxer"] is not None
    assert ga["relaxer"].fairchem_model_name == "uma-s-1p2p1"


def test_low_effort_ts_search_params_upet_keeps_auto_neb_steps() -> None:
    """UPET TS low-effort path preserves production neb_steps='auto' and caps max_pairs."""
    from scgo.param_presets import (
        _LOW_EFFORT_TS_MAX_PAIRS,
        get_low_effort_ts_search_params,
    )

    mace = get_low_effort_ts_search_params(
        "MACE", None, system_type="gas_cluster", seed=42
    )
    upet = get_low_effort_ts_search_params(
        "UPET",
        {"model_name": "pet-mad-s", "version": "1.6.0"},
        system_type="gas_cluster",
        seed=42,
    )
    assert upet["neb_steps"] == "auto"
    assert upet["neb_steps"] == mace["neb_steps"]
    assert upet["max_pairs"] == _LOW_EFFORT_TS_MAX_PAIRS
    assert upet["calculator"] == "UPET"


def _skip_if_model_unavailable(
    get_params: Callable[[], Any],
) -> Any:
    """Build params; skip only on genuine model-download / gated-HF unavailability."""
    pytest.importorskip("torch")
    try:
        return get_params()
    except ConnectionError as exc:  # pragma: no cover
        pytest.skip(f"TorchSim model load unavailable in this env: {exc}")
    except (OSError, RuntimeError) as exc:  # pragma: no cover
        msg = str(exc).lower()
        if any(
            token in msg
            for token in (
                "huggingface",
                "hf_token",
                "gated",
                "unauthorized",
                "401",
                "403",
                "connection",
                "offline",
                "network",
                "timed out",
            )
        ):
            pytest.skip(f"Model download/auth unavailable in this env: {exc}")
        raise


@pytest.mark.requires_mace
@pytest.mark.slow
def test_get_torchsim_ga_params_relaxer_invariants() -> None:
    """MACE TorchSim preset exposes the expected relaxer invariants."""
    pytest.importorskip("mace")
    from scgo.param_presets import get_torchsim_ga_params

    params = _skip_if_model_unavailable(
        lambda: get_torchsim_ga_params(system_type="gas_cluster", seed=11)
    )
    ga = params["optimizer_params"]["ga"]
    relaxer = ga["relaxer"]
    assert relaxer.model_kind == "mace"
    assert relaxer.autobatcher is True
    assert relaxer.expected_max_atoms is None
    assert relaxer.max_steps is None
    assert ga["niter"] == "auto"
    assert ga["population_size"] == "auto"


@pytest.mark.requires_uma
@pytest.mark.slow
def test_get_uma_ga_benchmark_params_relaxer_invariants() -> None:
    """UMA benchmark preset exposes the expected relaxer invariants."""
    pytest.importorskip("fairchem")
    from scgo.param_presets import get_uma_ga_benchmark_params

    params = _skip_if_model_unavailable(lambda: get_uma_ga_benchmark_params(seed=7))
    ga = params["optimizer_params"]["ga"]
    relaxer = ga["relaxer"]
    assert relaxer.autobatcher is True
    assert relaxer.expected_max_atoms is None
    assert relaxer.max_steps is None


@pytest.mark.requires_uma
@pytest.mark.slow
def test_get_default_uma_params_relaxer_invariants() -> None:
    """UMA default preset exposes the expected relaxer invariants."""
    pytest.importorskip("fairchem")
    from scgo.param_presets import get_default_uma_params

    params = _skip_if_model_unavailable(get_default_uma_params)
    ga = params["optimizer_params"]["ga"]
    relaxer = ga["relaxer"]
    assert relaxer.autobatcher is None
    assert relaxer.expected_max_atoms is None
    assert relaxer.max_steps is None


@pytest.mark.requires_upet
@pytest.mark.slow
def test_get_upet_ga_benchmark_params_relaxer_invariants() -> None:
    """UPET benchmark preset exposes the expected relaxer invariants."""
    pytest.importorskip("upet")
    from scgo.param_presets import get_upet_ga_benchmark_params

    params = _skip_if_model_unavailable(lambda: get_upet_ga_benchmark_params(seed=7))
    ga = params["optimizer_params"]["ga"]
    relaxer = ga["relaxer"]
    assert relaxer.autobatcher is True
    assert relaxer.expected_max_atoms is None
    assert relaxer.max_steps is None


@pytest.mark.requires_upet
@pytest.mark.slow
def test_get_default_upet_params_relaxer_invariants() -> None:
    """UPET default preset exposes the expected relaxer invariants."""
    pytest.importorskip("upet")
    from scgo.param_presets import get_default_upet_params

    params = _skip_if_model_unavailable(get_default_upet_params)
    ga = params["optimizer_params"]["ga"]
    relaxer = ga["relaxer"]
    assert relaxer.autobatcher is None
    assert relaxer.expected_max_atoms is None
    assert relaxer.max_steps is None
