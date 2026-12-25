"""Tests for TS parameter presets and run-kwargs mapping."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from ase.build import fcc111

import scgo.param_presets as param_presets_module
from scgo.constants import DEFAULT_NEB_TANGENT_METHOD, SURFACE_GA_MIN_LOCAL_RELAX_STEPS
from scgo.exceptions import SCGOValidationError
from scgo.pair_selection_defaults import resolve_max_endpoint_mismatch
from scgo.param_presets import (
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


@pytest.fixture
def _stub_mace_torchsim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow pure-dict MACE preset coercion checks to run on non-MACE CI suites."""
    monkeypatch.setattr(
        "scgo.utils.torchsim_policy._require_torchsim_mace", lambda: None
    )


@pytest.fixture
def _stub_default_mace_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub ``_load_default_mace_model`` so relaxer presets run without downloading weights."""
    import torch
    from torch_sim.models.interface import ModelInterface

    from scgo.calculators import torchsim_helpers as th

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


def _surface_config_for_test(*, slab_target: bool = False) -> SurfaceSystemConfig:
    layers = 2 if slab_target else 1
    slab = fcc111("Pt", size=(2, 2, layers), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    if slab_target:
        return SurfaceSystemConfig(
            slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
        )
    return SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)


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


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_ts_defaults_match_system_policy_align_and_mic(
    system_type: SystemType,
) -> None:
    """`TS_DEFAULTS_BY_SYSTEM_TYPE` must agree with `SystemPolicy` flags."""
    defaults = get_ts_defaults(system_type)
    policy = SYSTEM_TYPE_POLICIES[system_type]
    assert defaults["neb_align_endpoints"] is True
    assert defaults["neb_interpolation_mic"] is policy.neb_force_mic
    assert defaults["neb_surface_cell_remap"] is policy.neb_surface_cell_remap


def test_ts_defaults_keys_match_system_type_policies() -> None:
    """`TS_DEFAULTS_BY_SYSTEM_TYPE` keys must match `SYSTEM_TYPE_POLICIES`."""
    assert set(TS_DEFAULTS_BY_SYSTEM_TYPE) == set(SYSTEM_TYPE_POLICIES)


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_ts_defaults_fmax_matches_shared_constant(system_type: SystemType) -> None:
    """Force-convergence thresholds are shared, not per system type."""
    defaults = get_ts_defaults(system_type)
    shared = float(param_presets_module.TS_NEB_FMAX)
    assert shared == TS_FMAX_CONVERGED, (
        f"Production TS_NEB_FMAX={shared} drifted from pinned "
        f"TS_FMAX_CONVERGED={TS_FMAX_CONVERGED}"
    )
    assert float(defaults["neb_fmax"]) == shared
    assert float(defaults["torchsim_fmax"]) == shared
    assert float(defaults["neb_fmax"]) == float(defaults["torchsim_fmax"])


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_get_ts_search_params_seeds_from_per_system_defaults(
    system_type: SystemType,
) -> None:
    """Each system type's preset reflects its `get_ts_defaults` block."""
    ts = _ts_search_params_for(system_type)
    defaults = get_ts_defaults(system_type)
    for key, expected in defaults.items():
        assert ts[key] == expected, (
            f"{system_type}: ts_params[{key!r}]={ts[key]!r} != defaults[{key!r}]={expected!r}"
        )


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
        expected = defaults[key]
        assert kwargs[key] == expected, (
            f"{system_type}: kwargs[{key!r}]={kwargs[key]!r} != defaults[{key!r}]={expected!r}"
        )
    assert kwargs["torchsim_params"]["force_tol"] == defaults["torchsim_fmax"]
    assert kwargs["torchsim_params"]["max_steps"] == defaults["torchsim_max_steps"]
    assert "torchsim_fmax" not in kwargs
    assert "torchsim_max_steps" not in kwargs


def test_initialize_ts_params_then_coerce_matches_full_preset() -> None:
    initialized = initialize_ts_params(
        {"calculator": "EMT", "use_torchsim": False},
        system_type="gas_cluster",
    )
    kwargs = coerce_ts_params_to_runner_kwargs(initialized, system_type="gas_cluster")
    assert kwargs["params"]["calculator"] == "EMT"
    assert kwargs["use_torchsim"] is False


def test_ts_search_params_accepts_seed() -> None:
    ts = get_ts_search_params(system_type="gas_cluster", seed=99)
    assert ts["seed"] == 99


def test_ts_search_params_expose_dedupe_and_tolerance_defaults(
    _stub_mace_torchsim: None,
) -> None:
    ts = get_ts_search_params(system_type="gas_cluster")

    assert ts.get("dedupe_minima", None) is True
    assert ts.get("dedupe_ts", None) is True
    assert ts.get("minima_energy_tolerance", None) == "auto"
    assert ts.get("ts_energy_tolerance", None) == "auto"

    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["dedupe_minima"] is True
    assert kwargs["minima_energy_tolerance"] == "auto"
    assert kwargs["dedupe_ts"] is True
    assert kwargs["ts_energy_tolerance"] == "auto"
    assert kwargs.get("neb_interpolation_mic") is False
    assert kwargs.get("neb_tangent_method") == DEFAULT_NEB_TANGENT_METHOD
    assert kwargs.get("similarity_pair_cor_max") == "auto"


def test_ts_search_params_expose_adsorbate_subgraph_integrity_default(
    _stub_mace_torchsim: None,
) -> None:
    ts = get_ts_search_params(system_type="gas_cluster_adsorbate")
    assert ts["enforce_adsorbate_subgraph_integrity"] is True
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster_adsorbate")
    assert kwargs["enforce_adsorbate_subgraph_integrity"] is True


def test_ts_defaults_expose_promoted_thresholds() -> None:
    for system_type in TS_DEFAULTS_BY_SYSTEM_TYPE:
        d = get_ts_defaults(system_type)
        assert d["binding_penetration_tolerance_a"] == 0.1
        assert d["layer_cluster_threshold_ang"] == "auto"
        assert d["neb_interpolation_bond_tolerance_a"] == 0.5
        if system_type == "surface":
            assert d["neb_max_spurious_barrier"] == 12.0
            assert d["max_endpoint_mismatch"] == "auto"
            assert d["neb_prescreen_clash_distance"] == pytest.approx(0.4)
        elif system_type == "surface_cluster":
            assert d["neb_max_spurious_barrier"] == 12.0
            assert d["max_endpoint_mismatch"] == "auto"
        elif system_type == "gas_cluster":
            assert d["neb_max_spurious_barrier"] == 8.0
            assert d["max_endpoint_mismatch"] is None
        else:
            assert d["neb_max_spurious_barrier"] == 8.0
            assert d["max_endpoint_mismatch"] == "auto"


def test_ts_search_params_allow_cluster_fragmentation_for_surface_regimes() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    cfg_slab_search = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    assert (
        get_ts_search_params(system_type="gas_cluster")["allow_cluster_fragmentation"]
        is False
    )
    assert (
        get_ts_search_params(system_type="surface_cluster", surface_config=cfg)[
            "allow_cluster_fragmentation"
        ]
        is True
    )
    assert (
        get_ts_search_params(system_type="surface", surface_config=cfg_slab_search)[
            "allow_cluster_fragmentation"
        ]
        is True
    )
    assert (
        get_ts_search_params(
            system_type="surface_cluster_adsorbate", surface_config=cfg
        )["allow_cluster_fragmentation"]
        is False
    )
    assert (
        get_ts_search_params(
            system_type="surface_adsorbate", surface_config=cfg_slab_search
        )["allow_cluster_fragmentation"]
        is True
    )


def test_low_effort_surface_cluster_ts_defaults_match_example_path() -> None:
    """Example ``surface_cluster`` TS must keep production physics, not recover knobs.

    ``example_pt5_graphite`` uses the low-effort preset directly at default
    ``CONNECTIVITY_FACTOR``. Fragmentation, endpoint mismatch, and ``neb_steps``
    must match production so low-effort NEBs converge cleanly without per-example
    overrides.
    """
    cfg = _surface_config_for_test()
    production = get_ts_search_params(system_type="surface_cluster", surface_config=cfg)
    low = get_low_effort_ts_search_params(
        system_type="surface_cluster", surface_config=cfg
    )
    assert low["allow_cluster_fragmentation"] is True
    assert low["max_endpoint_mismatch"] == "auto"
    assert low["neb_max_spurious_barrier"] == pytest.approx(12.0)
    assert (
        low["neb_prescreen_clash_distance"]
        == production["neb_prescreen_clash_distance"]
    )
    assert low["neb_climb"] is True
    assert low["neb_fmax"] == pytest.approx(production["neb_fmax"])
    assert low["neb_n_images"] == production["neb_n_images"]
    assert low["neb_steps"] == "auto"
    assert low["torchsim_max_steps"] == "auto"


def test_adsorbate_ts_presets_enable_climb_and_mismatch_gate() -> None:
    gas = get_ts_search_params(system_type="gas_cluster_adsorbate")
    assert gas["neb_climb"] is True
    assert gas["neb_spring_constant"] == "auto"
    assert gas["neb_fmax"] == pytest.approx(0.05)
    assert gas["torchsim_fmax"] == pytest.approx(0.05)
    assert gas["neb_n_images"] == "auto"
    assert gas["neb_steps"] == "auto"
    assert gas["use_parallel_neb"] is True
    assert gas["max_endpoint_mismatch"] == "auto"
    assert gas["energy_gap_threshold"] == pytest.approx(0.75)
    assert gas["pair_core_rms_max"] == "auto"
    assert gas["pair_score_w_core"] == pytest.approx(0.30)
    assert gas["pair_score_gap_center"] == "auto"

    bare = get_ts_search_params(system_type="gas_cluster")
    assert bare["neb_climb"] is True
    assert bare["use_parallel_neb"] is True
    assert bare["parallel_neb_max_bands"] is None
    assert bare["parallel_neb_max_batch_atoms"] == "auto"
    assert bare["neb_fmax"] == pytest.approx(0.05)
    assert bare["max_endpoint_mismatch"] is None
    assert bare["energy_gap_threshold"] == pytest.approx(2.0)
    assert bare["pair_core_rms_max"] is None
    assert bare["pair_score_w_core"] == pytest.approx(0.0)

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    surf = get_ts_search_params(
        system_type="surface_cluster_adsorbate", surface_config=cfg
    )
    assert surf["neb_climb"] is True
    assert surf["neb_steps"] == "auto"
    assert surf["neb_fmax"] == pytest.approx(0.05)
    assert surf["torchsim_fmax"] == pytest.approx(0.05)
    assert surf["use_parallel_neb"] is True
    assert surf["parallel_neb_max_bands"] is None
    assert surf["parallel_neb_max_batch_atoms"] == "auto"
    assert "torchsim_batch_size" not in surf
    assert surf["max_endpoint_mismatch"] == "auto"
    assert surf["neb_n_images"] == "auto"
    assert surf["energy_gap_threshold"] == pytest.approx(0.75)
    assert surf["pair_core_rms_max"] == "auto"
    assert surf["pair_score_gap_center"] == "auto"
    assert surf["neb_surface_cell_remap"] is True

    slab2 = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    slab2.pbc = [True, True, True]
    cfg_slab_ads = SurfaceSystemConfig(
        slab=slab2, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    bare_ads = get_ts_search_params(
        system_type="surface_adsorbate", surface_config=cfg_slab_ads
    )
    assert bare_ads["max_endpoint_mismatch"] == "auto"
    assert bare_ads["neb_climb"] is True


@pytest.mark.parametrize(
    ("system_type", "expected"),
    [
        ("gas_cluster", None),
        ("surface_cluster", None),
        ("surface", None),
        ("gas_cluster_adsorbate", "auto"),
        ("surface_cluster_adsorbate", "auto"),
        ("surface_adsorbate", "auto"),
    ],
)
def test_pair_core_rms_max_default_matches_regime(
    system_type: SystemType, expected: str | None
) -> None:
    """Core-RMS hard gate defaults to ``'auto'`` for adsorbate regimes and ``None`` for bare."""
    ts = _ts_search_params_for(system_type)
    assert ts["pair_core_rms_max"] == expected


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_ts_force_convergence_and_parallel_neb_are_shared(
    system_type: SystemType,
) -> None:
    """Force tolerance and parallel NEB are defaults for every system type."""
    ts = _ts_search_params_for(system_type)
    assert ts["neb_fmax"] == pytest.approx(0.05)
    assert ts["torchsim_fmax"] == pytest.approx(0.05)
    assert ts["use_parallel_neb"] is True


def test_ts_search_params_allow_overrides(_stub_mace_torchsim: None) -> None:
    ts = get_ts_search_params(system_type="gas_cluster")
    ts["dedupe_minima"] = False
    ts["minima_energy_tolerance"] = 0.05
    ts["dedupe_ts"] = False
    ts["ts_energy_tolerance"] = 0.03
    ts["similarity_tolerance"] = 0.02
    ts["similarity_pair_cor_max"] = 0.05

    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["dedupe_minima"] is False
    assert kwargs["minima_energy_tolerance"] == pytest.approx(0.05)
    assert kwargs["dedupe_ts"] is False
    assert kwargs["ts_energy_tolerance"] == pytest.approx(0.03)
    assert kwargs["similarity_tolerance"] == pytest.approx(0.02)
    assert kwargs["similarity_pair_cor_max"] == pytest.approx(0.05)


def test_ts_search_params_embed_surface_config_for_surface_systems(
    _stub_mace_torchsim: None,
) -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    ts = get_ts_search_params(system_type="surface_cluster", surface_config=cfg)
    assert ts["surface_config"] is cfg
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="surface_cluster")
    assert kwargs.get("surface_config") is cfg


def test_coerce_ts_surface_config_defaults_to_none(_stub_mace_torchsim: None) -> None:
    ts = get_ts_search_params(system_type="gas_cluster")
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs.get("surface_config") is None


def test_coerce_ts_requires_valid_system_type() -> None:
    ts = get_ts_search_params(system_type="gas_cluster")
    with pytest.raises(SCGOValidationError, match="Unknown system_type"):
        coerce_ts_params_to_runner_kwargs(
            ts,
            system_type="not_a_real_type",  # type: ignore[arg-type]
        )


def test_ts_search_surface_regime_mic_and_fmax(_stub_mace_torchsim: None) -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
    ts = get_ts_search_params(system_type="surface_cluster", surface_config=cfg)
    assert ts["neb_interpolation_mic"] is True
    assert ts["neb_n_images"] == "auto"
    assert ts["neb_fmax"] == pytest.approx(0.05)
    assert ts["torchsim_fmax"] == pytest.approx(0.05)
    assert ts["neb_steps"] == "auto"
    assert ts["torchsim_max_steps"] == "auto"
    assert ts["use_parallel_neb"] is True
    assert ts["parallel_neb_max_bands"] is None
    assert ts["parallel_neb_max_batch_atoms"] == "auto"
    assert "torchsim_batch_size" not in ts
    assert ts["neb_climb"] is True
    assert ts["neb_interpolation_method"] == "idpp"
    assert ts["neb_align_endpoints"] is True
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="surface_cluster")
    assert kwargs["neb_interpolation_mic"] is True
    assert kwargs["neb_n_images"] == "auto"
    assert kwargs["neb_climb"] is True
    assert kwargs["neb_fmax"] == pytest.approx(0.05)
    assert kwargs["neb_steps"] == "auto"
    assert kwargs["use_parallel_neb"] is True
    assert kwargs["neb_interpolation_method"] == "idpp"
    assert kwargs["torchsim_params"]["force_tol"] == pytest.approx(0.05)
    assert kwargs["torchsim_params"]["max_steps"] == "auto"
    assert kwargs["neb_align_endpoints"] is True
    assert kwargs["neb_surface_cell_remap"] is True
    assert kwargs["parallel_neb_max_batch_atoms"] is None
    assert "expected_max_atoms" not in kwargs["torchsim_params"]
    assert "max_atoms_to_try" not in kwargs["torchsim_params"]


def test_coerce_ts_gas_relaxer_sized_for_atom_budget(_stub_mace_torchsim: None) -> None:
    """Explicit atom budget overrides live VRAM calibration on gas/surface presets."""
    ts = get_ts_search_params(system_type="gas_cluster")
    auto_kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert auto_kwargs["parallel_neb_max_batch_atoms"] is None
    assert "expected_max_atoms" not in auto_kwargs["torchsim_params"]
    assert "max_atoms_to_try" not in auto_kwargs["torchsim_params"]

    ts["parallel_neb_max_batch_atoms"] = 6000
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["parallel_neb_max_batch_atoms"] == 6000
    assert kwargs["torchsim_params"]["expected_max_atoms"] == 6000
    assert kwargs["torchsim_params"]["max_atoms_to_try"] == 6000


def test_coerce_ts_omits_relaxer_sizing_without_atom_budget(
    _stub_mace_torchsim: None,
) -> None:
    """No atom budget -> no expected_max_atoms cap (torch-sim defaults apply)."""
    ts = get_ts_search_params(system_type="gas_cluster")
    ts["parallel_neb_max_batch_atoms"] = None
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["parallel_neb_max_batch_atoms"] is None
    assert "expected_max_atoms" not in kwargs["torchsim_params"]
    assert "max_atoms_to_try" not in kwargs["torchsim_params"]


def test_ts_search_step_defaults_can_be_auto(_stub_mace_torchsim: None) -> None:
    ts = get_ts_search_params(system_type="gas_cluster")

    assert ts.get("neb_steps") == "auto"
    assert ts.get("torchsim_max_steps") == "auto"

    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["neb_steps"] == "auto"
    assert kwargs["torchsim_params"]["max_steps"] == "auto"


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
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    cfg = SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True)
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


@pytest.mark.parametrize("system_type", sorted(TS_DEFAULTS_BY_SYSTEM_TYPE))
def test_low_effort_ts_params_preserve_n_images(system_type: SystemType) -> None:
    """Low-effort TS presets preserve ``neb_n_images='auto'`` from production."""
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
    assert low["neb_n_images"] == "auto"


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


@pytest.mark.requires_mace
def test_low_effort_ga_params_surface_local_relaxation_is_clamped_up(
    _stub_default_mace_model: None,
) -> None:
    """Surface GO keeps production-strength local relaxation despite the low budget."""
    cfg = _surface_config_for_test()
    params = get_low_effort_torchsim_ga_params(
        system_type="surface_cluster", surface_config=cfg, seed=5
    )

    prepared = prepare_algorithm_kwargs(
        dict(params["optimizer_params"]["ga"]),
        {
            "fitness_strategy": "low_energy",
            "surface_config": params.get("surface_config"),
        },
        ["Pt"] * 5,
        "ga",
        system_type="surface_cluster",
    )
    assert prepared["niter_local_relaxation"] >= 400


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
    ts = get_ts_search_params(calculator="EMT", system_type="gas_cluster")
    ts["use_torchsim"] = False
    return ts


def test_coerce_full_preset_output_passes_strict_allowlist() -> None:
    """The canonical preset dict passes strict-key validation."""
    kwargs = coerce_ts_params_to_runner_kwargs(
        _gas_emt_ts_params(), system_type="gas_cluster"
    )
    assert kwargs["params"]["calculator"] == "EMT"


@pytest.mark.parametrize(
    "typo_key", ["neb_fmx", "tag_ts_in_db_typo", "spring_constants"]
)
def test_coerce_rejects_unknown_keys_listing_them(typo_key: str) -> None:
    ts = _gas_emt_ts_params()
    ts[typo_key] = 1.0
    with pytest.raises(SCGOValidationError) as excinfo:
        coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    message = str(excinfo.value)
    assert typo_key in message
    assert "Unexpected ts_params keys" in message


def test_coerce_error_lists_expected_subset() -> None:
    ts = _gas_emt_ts_params()
    ts["not_a_real_knob"] = True
    with pytest.raises(SCGOValidationError, match="neb_fmax"):
        coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")


def test_tag_ts_in_db_defaults_true_and_flows_false() -> None:
    kwargs = coerce_ts_params_to_runner_kwargs(
        _gas_emt_ts_params(), system_type="gas_cluster"
    )
    assert kwargs["tag_ts_in_db"] is True

    ts = _gas_emt_ts_params()
    ts["tag_ts_in_db"] = False
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["tag_ts_in_db"] is False


def test_binding_penetration_tolerance_forwarded_to_gate() -> None:
    """binding_penetration_tolerance_a is forwarded into the post-NEB gate kwargs."""
    ts = _gas_emt_ts_params()
    ts["binding_penetration_tolerance_a"] = 0.3
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["binding_penetration_tolerance_a"] == pytest.approx(0.3)


def test_tag_ts_in_db_none_coerces_to_true() -> None:
    ts = _gas_emt_ts_params()
    ts["tag_ts_in_db"] = None
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")
    assert kwargs["tag_ts_in_db"] is True


def test_missing_or_empty_calculator_raises_validation_error() -> None:
    ts = _gas_emt_ts_params()
    del ts["calculator"]
    with pytest.raises(SCGOValidationError, match="calculator"):
        coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")

    ts["calculator"] = "   "
    with pytest.raises(SCGOValidationError, match="calculator"):
        coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")


def test_surface_config_rejected_on_non_surface_system_type() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    sc = SurfaceSystemConfig(slab=slab, name="pt111")
    with pytest.raises(SCGOValidationError, match="does not allow surface_config"):
        coerce_ts_params_to_runner_kwargs(
            _gas_emt_ts_params(), system_type="gas_cluster", surface_config=sc
        )


@pytest.mark.parametrize("bad_atoms", [True, False, 1.5, "100"])
def test_parallel_neb_max_batch_atoms_rejects_non_int(bad_atoms: Any) -> None:
    ts = _gas_emt_ts_params()
    ts["parallel_neb_max_batch_atoms"] = bad_atoms
    with pytest.raises(SCGOValidationError, match="parallel_neb_max_batch_atoms"):
        coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")


@pytest.mark.parametrize("bad_tsp", ["not_a_dict", 42, [1, 2]])
def test_torchsim_params_rejects_non_dict(bad_tsp: Any) -> None:
    ts = _gas_emt_ts_params()
    ts["torchsim_params"] = bad_tsp
    with pytest.raises(SCGOValidationError, match="torchsim_params must be a dict"):
        coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster")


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


def test_targeted_ts_mode_preserves_explicit_none_pair_gate() -> None:
    ts = get_ts_search_params(calculator="EMT", system_type="gas_cluster_adsorbate")
    ts["use_torchsim"] = False
    ts["use_parallel_neb"] = False
    ts["ts_target_mode"] = "adsorbate_repositioning"
    ts["pair_ads_hop_max"] = None
    kwargs = coerce_ts_params_to_runner_kwargs(ts, system_type="gas_cluster_adsorbate")
    assert kwargs["pair_ads_hop_max"] is None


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
