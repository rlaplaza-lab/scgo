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
    get_default_params,
    get_diversity_params,
    get_low_effort_torchsim_ga_params,
    get_low_effort_ts_search_params,
    get_torchsim_ga_params,
    get_ts_defaults,
    get_ts_search_params,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import SYSTEM_TYPE_POLICIES, SystemType, get_system_policy
from scgo.utils.run_helpers import initialize_ts_params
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

    from scgo.initialization.initialization_config import (
        BLMIN_RATIO_DEFAULT as PROD_BLMIN_RATIO_DEFAULT,
    )
    from scgo.initialization.initialization_config import (
        CLASH_HARD_CAP_FACTOR as PROD_CLASH_HARD_CAP_FACTOR,
    )
    from scgo.initialization.initializers import _VALID_MODES
    from tests.constants import (
        BLMIN_RATIO_DEFAULT as TEST_BLMIN_RATIO_DEFAULT,
    )
    from tests.constants import (
        INITIALIZATION_MODES,
    )
    from tests.constants import (
        MIN_DISTANCE_FACTOR_DEFAULT as TEST_MIN_DISTANCE_FACTOR_DEFAULT,
    )

    assert PROD_BLMIN_RATIO_DEFAULT == TEST_BLMIN_RATIO_DEFAULT
    assert PROD_CLASH_HARD_CAP_FACTOR == TEST_MIN_DISTANCE_FACTOR_DEFAULT
    assert set(INITIALIZATION_MODES) == _VALID_MODES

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
        4.0
        if system_type in {"surface", "surface_cluster"}
        else (0.75 if policy.has_adsorbate else 2.0)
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


@pytest.mark.parametrize(
    ("system_type", "expected_gap"),
    [
        ("gas_cluster", 2.0),
        ("gas_cluster_adsorbate", 0.75),
        ("surface", 4.0),
        ("surface_adsorbate", 0.75),
        ("surface_cluster", 4.0),
        ("surface_cluster_adsorbate", 0.75),
    ],
)
def test_default_energy_gap_threshold_all_system_types(
    system_type: SystemType, expected_gap: float
) -> None:
    """Pin default_energy_gap_threshold across all 6 system types."""
    from scgo.param_presets import default_energy_gap_threshold

    policy = get_system_policy(system_type)
    assert default_energy_gap_threshold(
        policy.has_adsorbate, system_type=system_type
    ) == pytest.approx(expected_gap)


def test_initialize_ts_params_reconciles_explicit_go_structural_overrides(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Explicit GO structural-validity overrides propagate to TS; default surface divergence logs."""
    from scgo.utils.run_helpers import initialize_ts_params

    # Explicit GO override on gas_cluster propagates when TS does not override it.
    go_relaxed = {
        "calculator": "EMT",
        "allow_cluster_fragmentation": True,
        "allow_adsorbate_surface_detachment": True,
        "enforce_adsorbate_subgraph_integrity": False,
    }
    ts_merged = initialize_ts_params(
        None, system_type="gas_cluster", go_params=go_relaxed
    )
    assert ts_merged["allow_cluster_fragmentation"] is True
    assert ts_merged["allow_adsorbate_surface_detachment"] is True
    assert ts_merged["enforce_adsorbate_subgraph_integrity"] is False

    # Explicit TS override always wins over GO.
    ts_explicit = initialize_ts_params(
        {"allow_cluster_fragmentation": False},
        system_type="gas_cluster",
        go_params=go_relaxed,
    )
    assert ts_explicit["allow_cluster_fragmentation"] is False

    # Surface default divergence (GO=False, TS=True) keeps TS=True and logs once.
    surf_cfg = make_pt111_surface_config()
    with caplog.at_level("INFO", logger="scgo.utils.run_helpers"):
        ts_surf = initialize_ts_params(
            None,
            system_type="surface_cluster",
            surface_config=surf_cfg,
            go_params={
                "calculator": "EMT",
                "surface_config": surf_cfg,
                "allow_cluster_fragmentation": False,
            },
        )
    assert ts_surf["allow_cluster_fragmentation"] is True
    assert any("allow_cluster_fragmentation" in r.getMessage() for r in caplog.records)


def test_optimizer_slot_params_and_valid_algo_params_parity_and_public_exports() -> (
    None
):
    """_VALID_ALGO_PARAMS and OptimizerSlotParams stay in exact sync; scgo.__all__ exports key public symbols."""
    import scgo
    from scgo.exceptions import DatabaseSetupError
    from scgo.system_types.params import OptimizerSlotParams
    from scgo.system_types.policy import SystemType
    from scgo.utils.run_helpers import _VALID_ALGO_PARAMS

    algo_keys = set().union(*_VALID_ALGO_PARAMS.values())
    slot_keys = set(OptimizerSlotParams.__annotations__)
    assert algo_keys == slot_keys

    assert scgo.SystemType is SystemType
    assert scgo.DatabaseSetupError is DatabaseSetupError
    assert "SystemType" in scgo.__all__
    assert "DatabaseSetupError" in scgo.__all__
    for name in scgo.__all__:
        assert hasattr(scgo, name), f"Missing scgo.__all__ export {name!r}"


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


def test_get_torchsim_ga_params_declarative_mace_model_and_dispersion() -> None:
    """TorchSim GA presets stay declarative (no eager GPU relaxer) with matching MACE kwargs."""
    p_small = get_torchsim_ga_params(
        system_type="gas_cluster", seed=11, model_name="mace_mp_small"
    )
    assert p_small["calculator_kwargs"]["model_name"] == "mace_mp_small"
    assert "dispersion_xc" not in p_small["calculator_kwargs"]
    assert p_small["optimizer_params"]["ga"]["relaxer"] is None
    assert p_small["optimizer_params"]["ga"]["torchsim_params"] == {"autobatcher": True}

    p_def = get_torchsim_ga_params(system_type="gas_cluster", seed=3)
    assert p_def["calculator_kwargs"].get("model_name") == "mace_matpes_0"
    assert p_def["calculator_kwargs"].get("dispersion_xc") == "r2scan"
    assert p_def["optimizer_params"]["ga"]["relaxer"] is None
    assert p_def["optimizer_params"]["ga"]["torchsim_params"] == {"autobatcher": True}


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


@pytest.mark.parametrize(
    "system_type", ["gas_cluster", "gas_cluster_adsorbate", "surface_cluster"]
)
def test_low_effort_ga_params_shrink_budget_only(system_type: SystemType) -> None:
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
        get_torchsim_ga_params("MACE", effort="benchmark", **kwargs)[
            "optimizer_params"
        ]["ga"]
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
    low = get_low_effort_torchsim_ga_params("MACE", system_type="gas_cluster", seed=7)
    assert low["n_jobs"] == 1
    assert low["optimizer_params"]["ga"]["n_jobs_population_init"] is None
    assert low["optimizer_params"]["ga"]["n_jobs_offspring"] is None

    bench = get_torchsim_ga_params(
        "MACE", system_type="gas_cluster", seed=7, effort="benchmark"
    )
    assert bench["n_jobs"] == -2
    assert bench["optimizer_params"]["ga"]["n_jobs_population_init"] is None
    assert bench["optimizer_params"]["ga"]["n_jobs_offspring"] is None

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
    if go_params and go_params.get("freeze_core_geometry"):
        assert initialized["freeze_core_geometry"] is True
        assert coerced["freeze_core_geometry"] is True


@pytest.mark.parametrize(
    ("kwargs", "expected_hop", "expected_core"),
    [
        ({"ts_target_mode": "adsorbate_repositioning"}, "auto", None),
        ({"ts_target_mode": "nanoparticle_restructuring"}, None, "auto"),
        ({"freeze_core_geometry": True}, "auto", None),
    ],
)
def test_get_ts_search_params_forwards_targeted_pair_gate_args(
    kwargs: dict[str, Any], expected_hop: str | None, expected_core: str | None
) -> None:
    res = get_ts_search_params("EMT", system_type="gas_cluster_adsorbate", **kwargs)
    for k, v in kwargs.items():
        assert res[k] == v
    assert res["pair_ads_hop_min"] == expected_hop
    assert res["pair_core_rms_min"] == expected_core
    assert res["pair_core_rms_max"] == "auto"


def test_resolve_max_endpoint_mismatch_none_system_type() -> None:
    assert resolve_max_endpoint_mismatch("auto", system_type=None) is None


def test_get_ts_search_params_rejects_bool_seed() -> None:
    with pytest.raises(SCGOValidationError, match="seed"):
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


@pytest.mark.parametrize(
    ("mutations", "go_params", "expected_hop", "expected_core"),
    [
        ({"ts_target_mode": "adsorbate_repositioning"}, None, "auto", None),
        ({"ts_target_mode": "nanoparticle_restructuring"}, None, None, "auto"),
        ({}, {"calculator": "EMT", "freeze_core_geometry": True}, "auto", None),
        (
            {"ts_target_mode": "adsorbate_repositioning", "pair_ads_hop_min": None},
            None,
            None,
            None,
        ),
    ],
)
def test_mutated_ts_preset_upgrades_targeted_gates_and_preserves_explicit_opt_out(
    mutations: dict[str, Any],
    go_params: dict[str, Any] | None,
    expected_hop: str | None,
    expected_core: str | None,
) -> None:
    """Mutating a preset dict upgrades targeted pair gates while honoring explicit None opt-out."""
    preset = get_ts_search_params("EMT", system_type="gas_cluster_adsorbate")
    assert "pair_ads_hop_min" not in preset and "pair_core_rms_min" not in preset
    preset.update(mutations)
    initialized = initialize_ts_params(
        preset, system_type="gas_cluster_adsorbate", go_params=go_params
    )
    assert initialized["pair_ads_hop_min"] == expected_hop
    assert initialized["pair_core_rms_min"] == expected_core
    coerced = coerce_ts_params_to_runner_kwargs(
        initialized if go_params is not None else preset,
        system_type="gas_cluster_adsorbate",
    )
    assert coerced["pair_ads_hop_min"] == expected_hop
    assert coerced["pair_core_rms_min"] == expected_core
    if go_params and go_params.get("freeze_core_geometry"):
        assert initialized["freeze_core_geometry"] is True


@pytest.mark.parametrize("bad_freeze", ["false", 0, "", 1])
def test_get_ts_search_params_rejects_non_bool_freeze_core_geometry(
    bad_freeze: Any,
) -> None:
    with pytest.raises(SCGOValidationError, match="freeze_core_geometry"):
        get_ts_search_params(
            "EMT",
            system_type="gas_cluster_adsorbate",
            freeze_core_geometry=bad_freeze,
        )


def test_neb_run_config_from_resolved_knobs_preserves_saddle_default_and_rejects_extra_keys() -> (
    None
):
    from scgo.utils.ts_runner_kwargs import NebRunConfig, resolve_ts_neb_knobs

    knobs = resolve_ts_neb_knobs("gas_cluster", {})
    cfg = NebRunConfig.from_resolved_knobs(
        knobs,
        require_first_order_saddle=None,
    )
    assert cfg.require_first_order_saddle is True
    assert cfg.neb_tangent_method == knobs["neb_tangent_method"]

    cfg_false = NebRunConfig.from_resolved_knobs(
        knobs, require_first_order_saddle=False, neb_tangent_method="eb"
    )
    assert cfg_false.require_first_order_saddle is False
    assert cfg_false.neb_tangent_method == "eb"

    with pytest.raises(SCGOValidationError, match="neb_tangent_method"):
        NebRunConfig.from_resolved_knobs(knobs, neb_tangent_method="itangent")

    with pytest.raises(SCGOValidationError, match="Unknown NebRunConfig override"):
        NebRunConfig.from_resolved_knobs(knobs, parallel_neb_max_bands=4)


def test_benchmark_common_normalizes_and_validates_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import benchmark.benchmark_common as bc

    seen: list[tuple[str, str | None]] = []

    def _stub_ga_params(
        calculator: str, *_args: Any, effort: str | None = None, **_kwargs: Any
    ) -> dict[str, Any]:
        seen.append((calculator, effort))
        return {"calculator": calculator, "optimizer_params": {"ga": {}}}

    monkeypatch.setattr(bc, "get_torchsim_ga_params", _stub_ga_params)

    assert bc.get_benchmark_params(42, backend=" MACE ")["calculator"] == "MACE"
    assert bc.get_benchmark_params(42, backend="UMA")["calculator"] == "UMA"
    assert bc.get_benchmark_params(42, backend=" upet ")["calculator"] == "UPET"
    assert seen == [("MACE", "benchmark"), ("UMA", "benchmark"), ("UPET", "benchmark")]
    with pytest.raises(SCGOValidationError, match="Unsupported benchmark backend"):
        bc.get_benchmark_params(42, backend="unknown_backend")


def test_ga_calc_builder_validation_ts_mode_switch_and_matpes_inheritance() -> None:
    """Reject unknown calculators/effort, normalize MACE dispersion, preserve explicit GO dispersion_xc, and upgrade switched TS modes."""
    from scgo.utils.run_helpers import initialize_ts_params

    with pytest.raises(SCGOValidationError, match="Unsupported TorchSim calculator"):
        get_torchsim_ga_params("BOGUS", system_type="gas_cluster")
    with pytest.raises(SCGOValidationError, match="Unsupported GA preset effort"):
        get_torchsim_ga_params("MACE", system_type="gas_cluster", effort="turbo")

    p_non_matpes = get_torchsim_ga_params(
        "MACE", {"model_name": "mace_mp_small"}, system_type="gas_cluster"
    )
    assert "dispersion_xc" not in p_non_matpes["calculator_kwargs"]

    ts_matpes = initialize_ts_params(
        {"calculator_kwargs": {"model_name": "mace_matpes_0"}},
        system_type="gas_cluster",
        go_params={
            "calculator": "MACE",
            "calculator_kwargs": {"model_name": "mace_mp_small"},
        },
    )
    assert ts_matpes["calculator_kwargs"]["dispersion_xc"] == "r2scan"

    # Explicit GO dispersion_xc is preserved when ts_params only overrides default_dtype.
    ts_keep_pbe = initialize_ts_params(
        {"calculator_kwargs": {"default_dtype": "float64"}},
        system_type="gas_cluster",
        go_params={
            "calculator": "MACE",
            "calculator_kwargs": {
                "model_name": "mace_mp_small",
                "dispersion_xc": "pbe",
            },
        },
    )
    assert ts_keep_pbe["calculator_kwargs"] == {
        "model_name": "mace_mp_small",
        "dispersion_xc": "pbe",
        "default_dtype": "float64",
    }
    ts_keep_none = initialize_ts_params(
        {"calculator_kwargs": {"default_dtype": "float64"}},
        system_type="gas_cluster",
        go_params={
            "calculator": "MACE",
            "calculator_kwargs": {
                "model_name": "mace_matpes_0",
                "dispersion_xc": None,
            },
        },
    )
    assert ts_keep_none["calculator_kwargs"] == {
        "model_name": "mace_matpes_0",
        "dispersion_xc": None,
        "default_dtype": "float64",
    }

    # Mutating ts_target_mode between targeted presets upgrades the other mode's gate.
    p_ads = get_ts_search_params(
        calculator="EMT",
        system_type="gas_cluster_adsorbate",
        ts_target_mode="adsorbate_repositioning",
    )
    p_ads["ts_target_mode"] = "nanoparticle_restructuring"
    kw_np = coerce_ts_params_to_runner_kwargs(
        p_ads, system_type="gas_cluster_adsorbate"
    )
    assert kw_np["pair_core_rms_min"] == "auto"
    assert kw_np["pair_ads_hop_min"] is None

    p_np = get_ts_search_params(
        calculator="EMT",
        system_type="gas_cluster_adsorbate",
        ts_target_mode="nanoparticle_restructuring",
    )
    p_np["ts_target_mode"] = "adsorbate_repositioning"
    kw_ads = coerce_ts_params_to_runner_kwargs(
        p_np, system_type="gas_cluster_adsorbate"
    )
    assert kw_ads["pair_ads_hop_min"] == "auto"
    assert kw_ads["pair_core_rms_min"] is None
