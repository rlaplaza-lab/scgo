"""Tests for TS parameter presets and run-kwargs mapping."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

import scgo.param_presets as param_presets_module
from scgo.constants import DEFAULT_NEB_TANGENT_METHOD, SURFACE_GA_MIN_LOCAL_RELAX_STEPS
from scgo.exceptions import SCGOValidationError
from scgo.pair_selection_defaults import resolve_max_endpoint_mismatch
from scgo.param_presets import (
    AVAILABLE_MACE_MODELS,
    AVAILABLE_UMA_MODELS,
    AVAILABLE_UPET_MODELS,
    TS_DEFAULTS_BY_SYSTEM_TYPE,
    _apply_low_effort_ga_budget,
    _get_base_ga_benchmark_params,
    get_default_params,
    get_diversity_params,
    get_low_effort_torchsim_ga_params,
    get_low_effort_ts_search_params,
    get_minimal_ga_params,
    get_torchsim_ga_params,
    get_ts_defaults,
    get_ts_search_params,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import SYSTEM_TYPE_POLICIES, SystemType, get_system_policy
from scgo.utils.run_helpers import initialize_ts_params, prepare_algorithm_kwargs
from scgo.utils.ts_runner_kwargs import coerce_ts_params_to_runner_kwargs
from tests.constants import TS_FMAX_CONVERGED
from tests.helpers import make_pt111_surface_config


def _surface_config_for_test(*, slab_target: bool = False) -> SurfaceSystemConfig:
    if slab_target:
        return make_pt111_surface_config(
            size=(2, 2, 2),
            pbc=True,
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
        )
    return make_pt111_surface_config(size=(2, 2, 1), pbc=True, fix_all_slab_atoms=True)


def _ts_search_params_for(system_type: SystemType) -> dict[str, Any]:
    policy = get_system_policy(system_type)
    if policy.uses_surface:
        return get_ts_search_params(
            system_type=system_type,
            surface_config=_surface_config_for_test(
                slab_target=policy.slab_is_search_target
            ),
        )
    return get_ts_search_params(system_type=system_type)


def test_available_model_tuples_are_immutable() -> None:
    for models in (AVAILABLE_MACE_MODELS, AVAILABLE_UMA_MODELS, AVAILABLE_UPET_MODELS):
        assert isinstance(models, tuple) and len(models) > 0


def test_ts_defaults_keys_match_system_type_policies() -> None:
    """`TS_DEFAULTS_BY_SYSTEM_TYPE` keys must match `SYSTEM_TYPE_POLICIES`."""
    assert set(TS_DEFAULTS_BY_SYSTEM_TYPE) == set(SYSTEM_TYPE_POLICIES)


@pytest.mark.parametrize(
    ("calculator", "expected_torchsim"),
    [("MACE", True), ("UMA", True), ("UPET", True), ("EMT", False)],
)
def test_get_ts_search_params_torchsim_flags_by_calculator(
    calculator: str, expected_torchsim: bool
) -> None:
    ts = get_ts_search_params(calculator=calculator, system_type="gas_cluster")
    assert ts["use_torchsim"] is expected_torchsim
    assert ts["use_parallel_neb"] is expected_torchsim


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_ts_defaults_and_preset_contract_by_system_type(
    system_type: SystemType, _stub_mace_torchsim: None
) -> None:
    """Per-system TS defaults, preset values, and coerced kwargs stay coherent with SystemPolicy."""
    defaults = get_ts_defaults(system_type)
    policy = SYSTEM_TYPE_POLICIES[system_type]
    shared_fmax = float(param_presets_module.TS_NEB_FMAX)
    assert shared_fmax == TS_FMAX_CONVERGED

    assert defaults["neb_align_endpoints"] is True
    assert defaults["neb_interpolation_mic"] is policy.neb_force_mic
    assert defaults["neb_surface_cell_remap"] is policy.neb_surface_cell_remap
    assert defaults["neb_climb"] is True
    assert defaults["neb_n_images"] == "auto"
    assert defaults["neb_spring_constant"] == "auto"
    assert defaults["neb_steps"] == "auto"
    assert defaults["torchsim_max_steps"] == "auto"
    assert defaults["neb_interpolation_method"] == "idpp"
    assert defaults["neb_tangent_method"] == DEFAULT_NEB_TANGENT_METHOD
    assert defaults["parallel_neb_max_bands"] is None
    assert defaults["parallel_neb_max_batch_atoms"] == "auto"
    assert float(defaults["neb_fmax"]) == shared_fmax
    assert float(defaults["torchsim_fmax"]) == shared_fmax
    assert defaults["binding_penetration_tolerance_a"] == 0.1
    assert defaults["layer_cluster_threshold_ang"] == "auto"
    assert defaults["neb_interpolation_bond_tolerance_a"] == 0.5
    assert defaults["neb_prescreen_clash_distance"] == pytest.approx(0.4)
    expected_barrier = 12.0 if system_type in {"surface", "surface_cluster"} else 8.0
    assert defaults["neb_max_spurious_barrier"] == pytest.approx(expected_barrier)
    assert defaults["max_endpoint_mismatch"] == (
        None if system_type == "gas_cluster" else "auto"
    )

    ts = _ts_search_params_for(system_type)
    for key, expected in defaults.items():
        assert ts[key] == expected, f"{system_type}: ts[{key!r}] != defaults"
    assert ts["use_torchsim"] is True
    assert ts["use_parallel_neb"] is True
    assert "torchsim_batch_size" not in ts
    assert ts["dedupe_minima"] is True
    assert ts["dedupe_ts"] is True
    assert ts["minima_energy_tolerance"] == "auto"
    assert ts["ts_energy_tolerance"] == "auto"
    assert ts["similarity_pair_cor_max"] == "auto"
    assert ts["enforce_adsorbate_subgraph_integrity"] is True
    assert ts["allow_cluster_fragmentation"] is bool(
        policy.slab_is_search_target or system_type == "surface_cluster"
    )
    assert ts["pair_core_rms_max"] == ("auto" if policy.has_adsorbate else None)
    assert ts["pair_score_w_core"] == pytest.approx(
        0.30 if policy.has_adsorbate else 0.0
    )
    expected_gap = (
        4.0 if system_type == "surface" else (0.75 if policy.has_adsorbate else 2.0)
    )
    assert ts["energy_gap_threshold"] == pytest.approx(expected_gap)
    if policy.uses_surface:
        assert isinstance(ts["surface_config"], SurfaceSystemConfig)
    else:
        assert "surface_config" not in ts

    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type=system_type)
    assert kwargs["dedupe_minima"] is True
    assert kwargs["dedupe_ts"] is True
    assert kwargs["minima_energy_tolerance"] == "auto"
    assert kwargs["ts_energy_tolerance"] == "auto"
    assert kwargs["similarity_pair_cor_max"] == "auto"
    assert kwargs["enforce_adsorbate_subgraph_integrity"] is True
    assert kwargs["use_parallel_neb"] is True
    assert kwargs["parallel_neb_max_batch_atoms"] is None
    assert "expected_max_atoms" not in kwargs["torchsim_params"]
    assert "max_atoms_to_try" not in kwargs["torchsim_params"]
    if policy.uses_surface:
        assert kwargs.get("surface_config") is ts["surface_config"]
    else:
        assert kwargs.get("surface_config") is None


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_coerce_sparse_ts_params_falls_back_to_per_system_defaults(
    system_type: SystemType,
) -> None:
    """A sparse `ts_params` flows through with policy-coherent NEB defaults."""
    sparse: dict[str, Any] = {"calculator": "MACE"}
    policy = get_system_policy(system_type)
    if policy.uses_surface:
        sparse["surface_config"] = _surface_config_for_test(
            slab_target=policy.slab_is_search_target
        )
    kwargs = coerce_ts_params_to_runner_kwargs(sparse, system_type=system_type)
    defaults = get_ts_defaults(system_type)
    for key in (
        "neb_align_endpoints",
        "neb_interpolation_mic",
        "neb_n_images",
        "neb_spring_constant",
        "neb_fmax",
        "neb_steps",
        "neb_climb",
        "neb_perturb_sigma",
        "neb_interpolation_method",
        "neb_tangent_method",
        "neb_surface_cell_remap",
        "neb_surface_max_lattice_shift",
        "max_endpoint_mismatch",
    ):
        assert kwargs[key] == defaults[key], f"{system_type}: kwargs[{key!r}]"
    assert kwargs["torchsim_params"]["force_tol"] == defaults["torchsim_fmax"]
    assert kwargs["torchsim_params"]["max_steps"] == defaults["torchsim_max_steps"]
    assert "torchsim_fmax" not in kwargs
    assert "torchsim_max_steps" not in kwargs


def test_initialize_ts_params_then_coerce_matches_full_preset() -> None:
    initialized = initialize_ts_params(
        {"calculator": "EMT"},
        system_type="gas_cluster",
    )
    kwargs = coerce_ts_params_to_runner_kwargs(initialized, system_type="gas_cluster")
    assert kwargs["params"]["calculator"] == "EMT"
    assert kwargs["use_torchsim"] is False
    assert kwargs["use_parallel_neb"] is False


def test_ts_search_params_accepts_seed() -> None:
    ts = get_ts_search_params(system_type="gas_cluster", seed=99)
    assert ts["seed"] == 99


def test_ts_search_params_allow_overrides(_stub_mace_torchsim: None) -> None:
    ts = get_ts_search_params(system_type="gas_cluster")
    ts["dedupe_minima"] = False
    ts["minima_energy_tolerance"] = 0.05
    ts["dedupe_ts"] = False
    ts["ts_energy_tolerance"] = 0.03
    ts["similarity_tolerance"] = 0.02
    ts["similarity_pair_cor_max"] = 0.05
    ts["binding_penetration_tolerance_a"] = 0.3

    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["dedupe_minima"] is False
    assert kwargs["minima_energy_tolerance"] == pytest.approx(0.05)
    assert kwargs["dedupe_ts"] is False
    assert kwargs["ts_energy_tolerance"] == pytest.approx(0.03)
    assert kwargs["similarity_tolerance"] == pytest.approx(0.02)
    assert kwargs["similarity_pair_cor_max"] == pytest.approx(0.05)
    assert kwargs["binding_penetration_tolerance_a"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("budget", "expected_val", "expect_sizing"),
    [
        pytest.param("auto", None, False, id="auto"),
        pytest.param(None, None, False, id="none"),
        pytest.param(6000, 6000, True, id="explicit_int"),
    ],
)
def test_coerce_ts_parallel_neb_max_batch_atoms(
    _stub_mace_torchsim: None,
    budget: Any,
    expected_val: int | None,
    expect_sizing: bool,
) -> None:
    """Explicit atom budget overrides live VRAM calibration; auto/None leave sizing unset."""
    ts = get_ts_search_params(system_type="gas_cluster")
    ts["parallel_neb_max_batch_atoms"] = budget
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["parallel_neb_max_batch_atoms"] == expected_val
    if expect_sizing:
        assert kwargs["torchsim_params"]["expected_max_atoms"] == expected_val
        assert kwargs["torchsim_params"]["max_atoms_to_try"] == expected_val
    else:
        assert "expected_max_atoms" not in kwargs["torchsim_params"]
        assert "max_atoms_to_try" not in kwargs["torchsim_params"]


def test_default_go_and_default_ts_presets_share_mace_model() -> None:
    go_params = get_default_params()
    ts_params = get_ts_search_params(system_type="gas_cluster")

    assert go_params["calculator"] == "MACE"
    assert ts_params["calculator"] == "MACE"
    assert go_params["calculator_kwargs"] == {
        "model_name": "mace_matpes_0",
        "dispersion_xc": "r2scan",
    }
    assert ts_params["calculator_kwargs"] == {
        "model_name": "mace_matpes_0",
        "dispersion_xc": "r2scan",
    }


def test_loaders_default_to_final_unique_minima() -> None:
    """Public loaders should default to final_unique_minimum rows only."""
    from scgo.database.helpers import (
        extract_minima_from_database_file,
        load_previous_run_results,
    )
    from scgo.ts_search.transition_state_io import load_minima_by_composition

    assert (
        inspect.signature(extract_minima_from_database_file)
        .parameters["require_final"]
        .default
        is True
    )
    assert (
        inspect.signature(load_previous_run_results)
        .parameters["prefer_final_unique"]
        .default
        is True
    )
    assert (
        inspect.signature(load_minima_by_composition)
        .parameters["prefer_final_unique"]
        .default
        is True
    )


def _fake_torchsim_go(
    *,
    system_type: str,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
    model_name: str | None = None,
) -> Any:
    p = get_default_params()
    if surface_config is not None:
        p["surface_config"] = surface_config
    if model_name is not None:
        p["calculator_kwargs"]["model_name"] = model_name
    p["seed"] = seed
    return p


def _build_mace_go_ts_like_runner(
    seed: int,
    *,
    niter: int,
    population_size: int,
    max_pairs: int,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
) -> tuple[Any, dict[str, Any]]:
    go_params = param_presets_module.get_torchsim_ga_params(
        system_type=system_type, seed=seed, surface_config=surface_config
    )
    go_params["calculator"] = "MACE"
    ga = go_params["optimizer_params"]["ga"]
    ga["niter"] = niter
    ga["population_size"] = population_size
    if surface_config is not None:
        go_params["surface_config"] = surface_config
    ts_params = get_ts_search_params(
        system_type=system_type,
        surface_config=surface_config,
    )
    ts_params["max_pairs"] = max_pairs
    return go_params, ts_params


def test_production_style_mace_go_ts_gas(
    monkeypatch: pytest.MonkeyPatch, _stub_mace_torchsim: None
) -> None:
    monkeypatch.setattr(
        "scgo.param_presets.get_torchsim_ga_params",
        _fake_torchsim_go,
    )
    go_params, ts_params = _build_mace_go_ts_like_runner(
        7,
        niter=8,
        population_size=18,
        max_pairs=12,
        system_type="gas_cluster",
    )
    ga = go_params["optimizer_params"]["ga"]
    assert ga["niter"] == 8
    assert ga["population_size"] == 18
    assert ts_params["max_pairs"] == 12
    assert "surface_config" not in ts_params
    kw = coerce_ts_params_to_runner_kwargs(ts_params, system_type="gas_cluster")
    assert kw["max_pairs"] == 12


def test_production_style_mace_go_ts_surface_has_surface_config(
    monkeypatch: pytest.MonkeyPatch, _stub_mace_torchsim: None
) -> None:
    monkeypatch.setattr(
        "scgo.param_presets.get_torchsim_ga_params",
        _fake_torchsim_go,
    )
    cfg = _surface_config_for_test()
    go_params, ts_params = _build_mace_go_ts_like_runner(
        7,
        niter=8,
        population_size=18,
        max_pairs=12,
        system_type="surface_cluster",
        surface_config=cfg,
    )
    ga = go_params["optimizer_params"]["ga"]
    assert go_params["surface_config"] is cfg
    assert "surface_config" not in ga
    assert "system_type" not in ga
    prepared = prepare_algorithm_kwargs(
        ga,
        {"fitness_strategy": "low_energy", "surface_config": cfg},
        ["Pt"] * 5,
        "ga",
        system_type="surface_cluster",
    )
    assert prepared["niter_local_relaxation"] >= 400
    assert prepared["surface_config"] is cfg
    assert ts_params["surface_config"] is cfg
    assert (
        coerce_ts_params_to_runner_kwargs(ts_params, system_type="surface_cluster").get(
            "surface_config"
        )
        is cfg
    )


@pytest.mark.requires_mace
def test_get_torchsim_ga_params_relaxer_uses_calculator_mace_model_name(
    _stub_default_mace_model: None,
) -> None:
    """TorchSim relaxer must use the same MACE name as ``calculator_kwargs``."""
    p = get_torchsim_ga_params(
        system_type="gas_cluster", seed=11, model_name="mace_mp_small"
    )
    assert p["calculator_kwargs"]["model_name"] == "mace_mp_small"
    assert "dispersion_xc" not in p["calculator_kwargs"]
    relaxer = p["optimizer_params"]["ga"]["relaxer"]
    assert relaxer.mace_model_name == "mace_mp_small"
    assert relaxer.dispersion_xc is None


@pytest.mark.requires_mace
def test_get_torchsim_ga_params_default_relaxer_matches_default_model(
    _stub_default_mace_model: None,
) -> None:
    p = get_torchsim_ga_params(system_type="gas_cluster", seed=3)
    assert p["calculator_kwargs"].get("model_name") == "mace_matpes_0"
    assert p["calculator_kwargs"].get("dispersion_xc") == "r2scan"
    relaxer = p["optimizer_params"]["ga"]["relaxer"]
    assert relaxer.mace_model_name == "mace_matpes_0"
    assert relaxer.dispersion_xc == "r2scan"


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_low_effort_ts_params_only_shrink_pair_budget(system_type: SystemType) -> None:
    """The low-effort TS preset must cap max_pairs, never NEB convergence physics."""
    production = _ts_search_params_for(system_type)
    policy = get_system_policy(system_type)
    if policy.uses_surface:
        low = get_low_effort_ts_search_params(
            system_type=system_type,
            surface_config=_surface_config_for_test(
                slab_target=policy.slab_is_search_target
            ),
        )
    else:
        low = get_low_effort_ts_search_params(system_type=system_type)

    budget_keys = {"max_pairs", "write_timing_json"}
    for key, expected in production.items():
        if key in budget_keys:
            continue
        assert low[key] == expected, (
            f"{system_type}: low-effort preset changed physics key {key!r}: "
            f"{low[key]!r} != {expected!r}"
        )
    assert low["write_timing_json"] is False
    assert low["max_pairs"] == param_presets_module._LOW_EFFORT_TS_MAX_PAIRS
    assert low["neb_steps"] == "auto"
    assert low["torchsim_max_steps"] == "auto"
    assert get_ts_defaults(system_type)["neb_steps"] == "auto"


def test_low_effort_ts_params_surface_config_required() -> None:
    with pytest.raises(
        SCGOValidationError, match="requires surface_config to be provided"
    ):
        get_low_effort_ts_search_params(system_type="surface_cluster")


@pytest.mark.requires_mace
@pytest.mark.parametrize(
    "system_type", ["gas_cluster", "gas_cluster_adsorbate", "surface_cluster"]
)
def test_low_effort_ga_params_shrink_budget_only(
    system_type: SystemType, _stub_default_mace_model: None
) -> None:
    """The low-effort GA preset must only shrink the search budget."""
    kwargs: dict[str, Any] = {"system_type": system_type, "seed": 7}
    if get_system_policy(system_type).uses_surface:
        kwargs["surface_config"] = _surface_config_for_test()
    production = get_torchsim_ga_params(**kwargs)
    low = get_low_effort_torchsim_ga_params(**kwargs)

    assert low["calculator"] == production["calculator"]
    assert low["calculator_kwargs"] == production["calculator_kwargs"]
    assert low["seed"] == production["seed"]

    ga = low["optimizer_params"]["ga"]
    assert ga["niter"] == param_presets_module._LOW_EFFORT_GA_NITER
    assert ga["population_size"] == param_presets_module._LOW_EFFORT_GA_POPULATION_SIZE
    expected_local = (
        SURFACE_GA_MIN_LOCAL_RELAX_STEPS
        if get_system_policy(system_type).uses_surface
        else (
            param_presets_module._LOW_EFFORT_ADSORBATE_GA_NITER_LOCAL_RELAXATION
            if system_type == "gas_cluster_adsorbate"
            else param_presets_module._LOW_EFFORT_GA_NITER_LOCAL_RELAXATION
        )
    )
    assert ga["niter_local_relaxation"] == expected_local
    assert low["n_jobs"] == 1
    assert ga["n_jobs_population_init"] is None
    assert ga["early_stopping_niter"] == 0
    assert ga["write_timing_json"] is False
    assert ga["detailed_timing"] is False
    # Budget is genuinely below the production benchmark reference.
    base: dict[str, Any] = dict(
        param_presets_module._get_base_ga_benchmark_params(7)["optimizer_params"]["ga"]
    )
    assert isinstance(ga["niter"], int) and ga["niter"] < int(base["niter"])
    assert isinstance(ga["population_size"], int) and ga["population_size"] < int(
        base["population_size"]
    )


def test_gas_presets_reject_surface_config() -> None:
    """Gas system types must reject a non-None surface_config in param presets."""
    cfg = _surface_config_for_test()
    with pytest.raises(SCGOValidationError, match="does not allow surface_config"):
        get_ts_search_params(system_type="gas_cluster", surface_config=cfg)
    with pytest.raises(SCGOValidationError, match="does not allow surface_config"):
        get_torchsim_ga_params(system_type="gas_cluster", surface_config=cfg)


# ---------------------------------------------------------------------------
# coerce_ts_params_to_runner_kwargs allowlist and validation contract
# ---------------------------------------------------------------------------


def _gas_emt_ts_params() -> dict[str, Any]:
    return get_ts_search_params(calculator="EMT", system_type="gas_cluster")


def test_coerce_full_preset_output_passes_strict_allowlist() -> None:
    """The canonical preset dict passes strict-key validation."""
    kwargs = coerce_ts_params_to_runner_kwargs(
        _gas_emt_ts_params(), system_type="gas_cluster"
    )
    assert kwargs["params"]["calculator"] == "EMT"


@pytest.mark.parametrize(
    ("patch", "system_type", "surface_config", "match"),
    [
        pytest.param(
            {"neb_fmx": 1.0},
            "gas_cluster",
            None,
            r"Unexpected ts_params keys.*neb_fmx.*neb_fmax",
            id="unknown_key_neb_fmx",
        ),
        pytest.param(
            {"tag_ts_in_db_typo": 1.0},
            "gas_cluster",
            None,
            r"Unexpected ts_params keys.*tag_ts_in_db_typo",
            id="unknown_key_tag_typo",
        ),
        pytest.param(
            {"spring_constants": 1.0},
            "gas_cluster",
            None,
            r"Unexpected ts_params keys.*spring_constants",
            id="unknown_key_spring",
        ),
        pytest.param(
            {"calculator": None},
            "gas_cluster",
            None,
            "calculator",
            id="missing_calculator",
        ),
        pytest.param(
            {"calculator": "   "},
            "gas_cluster",
            None,
            "calculator",
            id="blank_calculator",
        ),
        pytest.param(
            {},
            "not_a_real_type",
            None,
            "Unknown system_type",
            id="invalid_system_type",
        ),
        pytest.param(
            {},
            "gas_cluster",
            "pt111",
            "does not allow surface_config",
            id="surface_config_on_gas",
        ),
        pytest.param(
            {"parallel_neb_max_batch_atoms": True},
            "gas_cluster",
            None,
            "parallel_neb_max_batch_atoms",
            id="batch_atoms_bool_true",
        ),
        pytest.param(
            {"parallel_neb_max_batch_atoms": False},
            "gas_cluster",
            None,
            "parallel_neb_max_batch_atoms",
            id="batch_atoms_bool_false",
        ),
        pytest.param(
            {"parallel_neb_max_batch_atoms": 1.5},
            "gas_cluster",
            None,
            "parallel_neb_max_batch_atoms",
            id="batch_atoms_float",
        ),
        pytest.param(
            {"parallel_neb_max_batch_atoms": "100"},
            "gas_cluster",
            None,
            "parallel_neb_max_batch_atoms",
            id="batch_atoms_str",
        ),
        pytest.param(
            {"torchsim_params": "not_a_dict"},
            "gas_cluster",
            None,
            "torchsim_params must be a dict",
            id="torchsim_params_str",
        ),
        pytest.param(
            {"torchsim_params": 42},
            "gas_cluster",
            None,
            "torchsim_params must be a dict",
            id="torchsim_params_int",
        ),
        pytest.param(
            {"torchsim_params": [1, 2]},
            "gas_cluster",
            None,
            "torchsim_params must be a dict",
            id="torchsim_params_list",
        ),
    ],
)
def test_coerce_ts_params_validation_errors(
    patch: dict[str, Any],
    system_type: Any,
    surface_config: str | None,
    match: str,
) -> None:
    ts = _gas_emt_ts_params()
    for k, v in patch.items():
        if k == "calculator" and v is None:
            del ts["calculator"]
        else:
            ts[k] = v
    sc = (
        make_pt111_surface_config(size=(2, 2, 2), name="pt111")
        if surface_config == "pt111"
        else None
    )
    with pytest.raises(SCGOValidationError, match=match):
        coerce_ts_params_to_runner_kwargs(
            ts, system_type=system_type, surface_config=sc
        )


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        pytest.param("omit", True, id="default_true"),
        pytest.param(False, False, id="explicit_false"),
        pytest.param(None, True, id="none_coerces_true"),
    ],
)
def test_tag_ts_in_db_coercion(raw_val: Any, expected: bool) -> None:
    ts = _gas_emt_ts_params()
    if raw_val != "omit":
        ts["tag_ts_in_db"] = raw_val
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["tag_ts_in_db"] is expected


def test_presets_leave_slot_knobs_unset_for_top_level_inheritance() -> None:
    minimal = get_minimal_ga_params()
    assert minimal["n_jobs"] == 1
    assert minimal["optimizer_params"]["ga"]["n_jobs_population_init"] is None
    assert minimal["optimizer_params"]["ga"]["n_jobs_offspring"] is None

    low = _get_base_ga_benchmark_params(7)
    _apply_low_effort_ga_budget(low, system_type="gas_cluster")
    assert low["n_jobs"] == 1
    assert low["optimizer_params"]["ga"]["n_jobs_population_init"] is None
    assert low["optimizer_params"]["ga"]["n_jobs_offspring"] is None

    div = get_diversity_params("run_*/ga_go.db")
    assert div["diversity_reference_db"] == "run_*/ga_go.db"
    assert div["optimizer_params"]["ga"]["diversity_reference_db"] is None
    assert div["optimizer_params"]["ga"]["diversity_update_interval"] is None
    assert div["optimizer_params"]["ga"]["diversity_max_references"] is None


def test_initialize_ts_params_merges_partial_calculator_kwargs() -> None:
    ts = initialize_ts_params(
        {"calculator": "MACE", "calculator_kwargs": {"device": "cpu"}},
        system_type="gas_cluster",
    )
    assert ts["calculator_kwargs"]["device"] == "cpu"
    assert "model_name" in ts["calculator_kwargs"]


@pytest.mark.parametrize(
    ("ts_overrides", "go_params", "expected_hop_min", "expected_core_min"),
    [
        pytest.param(
            {"ts_target_mode": "adsorbate_repositioning"},
            None,
            "auto",
            None,
            id="repositioning_activates_auto_hop_min",
        ),
        pytest.param(
            {"ts_target_mode": "adsorbate_repositioning", "pair_ads_hop_min": None},
            None,
            None,
            None,
            id="repositioning_preserves_explicit_none_hop_min",
        ),
        pytest.param(
            {"ts_target_mode": "nanoparticle_restructuring"},
            None,
            None,
            "auto",
            id="restructuring_activates_auto_core_min",
        ),
        pytest.param(
            {"ts_target_mode": "nanoparticle_restructuring", "pair_core_rms_min": None},
            None,
            None,
            None,
            id="restructuring_preserves_explicit_none_core_min",
        ),
        pytest.param(
            None,
            {"calculator": "EMT", "freeze_core_geometry": True},
            "auto",
            None,
            id="go_freeze_core_activates_auto_hop_min",
        ),
    ],
)
def test_targeted_ts_pair_gates_auto_and_explicit_none_opt_out(
    ts_overrides: dict[str, Any] | None,
    go_params: dict[str, Any] | None,
    expected_hop_min: str | None,
    expected_core_min: str | None,
) -> None:
    """Targeted TS modes activate 'auto' min-gates through initialize_ts_params and preserve explicit None."""
    user_ts = (
        {"calculator": "EMT", **ts_overrides} if ts_overrides is not None else None
    )
    initialized = initialize_ts_params(
        user_ts, system_type="gas_cluster_adsorbate", go_params=go_params
    )
    assert initialized["pair_ads_hop_min"] == expected_hop_min
    assert initialized["pair_core_rms_min"] == expected_core_min

    coerced = coerce_ts_params_to_runner_kwargs(
        initialized, system_type="gas_cluster_adsorbate"
    )
    assert coerced["pair_ads_hop_min"] == expected_hop_min
    assert coerced["pair_core_rms_min"] == expected_core_min


def test_get_ts_search_params_forwards_targeted_pair_gate_args() -> None:
    rep = get_ts_search_params(
        "EMT",
        system_type="gas_cluster_adsorbate",
        ts_target_mode="adsorbate_repositioning",
    )
    assert rep["pair_ads_hop_min"] == "auto"
    assert rep["pair_core_rms_max"] == "auto"

    res = get_ts_search_params(
        "EMT",
        system_type="gas_cluster_adsorbate",
        ts_target_mode="nanoparticle_restructuring",
    )
    assert res["pair_core_rms_min"] == "auto"
    assert res["pair_ads_hop_min"] is None

    frozen = get_ts_search_params(
        "EMT",
        system_type="gas_cluster_adsorbate",
        freeze_core_geometry=True,
    )
    assert frozen["pair_ads_hop_min"] == "auto"


def test_resolve_max_endpoint_mismatch_none_system_type() -> None:
    assert resolve_max_endpoint_mismatch("auto", system_type=None) is None


def test_get_ts_search_params_rejects_bool_seed() -> None:
    with pytest.raises(SCGOValidationError):
        get_ts_search_params(system_type="gas_cluster", seed=True)  # type: ignore[arg-type]


def test_coerce_ts_params_omits_absent_passthrough_keys() -> None:
    kwargs = coerce_ts_params_to_runner_kwargs(
        {"calculator": "EMT", "use_torchsim": False},
        system_type="gas_cluster",
    )
    assert "similarity_tolerance" not in kwargs
    assert "n_images" not in kwargs


@pytest.mark.parametrize(
    ("calc_kwargs", "expected"),
    [
        (None, {"model_name": "mace_matpes_0", "dispersion_xc": "r2scan"}),
        ({"model_name": "mace_mp_small"}, {"model_name": "mace_mp_small"}),
        (
            {"model_name": "mace_mp_small", "dispersion_xc": "pbe"},
            {"model_name": "mace_mp_small", "dispersion_xc": "pbe"},
        ),
    ],
)
def test_get_ts_search_params_mace_dispersion_normalization(
    calc_kwargs: dict[str, Any] | None, expected: dict[str, Any]
) -> None:
    """Non-MatPES MACE models drop inherited MatPES dispersion_xc unless explicitly set."""
    ts = get_ts_search_params("MACE", calc_kwargs, system_type="gas_cluster")
    assert ts["calculator_kwargs"] == expected
