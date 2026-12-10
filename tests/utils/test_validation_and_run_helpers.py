"""Focused regression tests for scgo.utils.validation and scgo.utils.run_helpers."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import fcc111

from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import resolve_slab_search_partition
from scgo.utils.helpers import auto_niter_local_relaxation
from scgo.utils.run_helpers import (
    diff_param_overrides,
    initialize_params,
    initialize_ts_params,
    prepare_algorithm_kwargs,
    resolve_auto_params,
    validate_algorithm_params,
)
from scgo.utils.validation import (
    as_int_like,
    validate_composition,
    validate_integer,
    validate_positive,
    validate_surface_normal_axis,
)

# ---------------------------------------------------------------------------
# scgo.utils.validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [True, False, float("nan"), float("inf"), float("-inf"), "1"]
)
@pytest.mark.parametrize("strict", [True, False])
def test_validate_positive_rejects_bool_nan_inf_and_non_numeric(bad, strict):
    with pytest.raises(
        SCGOValidationError, match=r"param must be (a real number|finite)"
    ):
        validate_positive("param", bad, strict=strict)


@pytest.mark.parametrize("strict", [True, False])
def test_validate_integer_rejects_bool(strict):
    for bad in (True, False):
        with pytest.raises(SCGOValidationError, match="must be an integer"):
            validate_integer("param", bad, strict=strict)


@pytest.mark.parametrize("bad", [True, False, 0.0, 1.0, 2.0, -1, 3, "2"])
def test_validate_surface_normal_axis_rejects_non_int_and_bool(bad):
    with pytest.raises(
        SCGOValidationError,
        match=r"surface_normal_axis must be (an integer )?0, 1, or 2",
    ):
        validate_surface_normal_axis(bad)  # type: ignore[arg-type]


def test_validate_surface_normal_axis_returns_int():
    for axis in (0, 1, 2):
        result = validate_surface_normal_axis(axis)
        assert result == axis and type(result) is int
    np_result = validate_surface_normal_axis(np.int64(2))  # type: ignore[arg-type]
    assert np_result == 2 and type(np_result) is int


@pytest.mark.parametrize(
    "bad", [True, False, 3.9, -1.2, float("nan"), float("inf"), "3.9"]
)
def test_as_int_like_rejects_bool_and_non_integral_floats(bad):
    with pytest.raises(SCGOValidationError, match="must be int-like"):
        as_int_like("seed", bad)


def test_as_int_like_accepts_int_integral_float_and_int_str():
    assert as_int_like("seed", 7) == 7
    assert as_int_like("seed", 7.0) == 7
    assert as_int_like("seed", "7") == 7
    assert as_int_like("seed", np.int64(7)) == 7


@pytest.mark.parametrize(
    "bad_comp",
    [
        [""],
        ["  "],
        ["Pt", "../Au"],
        ["Pt/Au"],
        [r"Pt\Au"],
        [".."],
        ["Pt\x00"],
    ],
)
def test_validate_composition_rejects_empty_and_traversal_symbols(bad_comp):
    with pytest.raises(
        SCGOValidationError,
        match=r"composition (must not contain empty|contains unsafe symbol)",
    ):
        validate_composition(bad_comp)


# ---------------------------------------------------------------------------
# scgo.utils.run_helpers
# ---------------------------------------------------------------------------


def test_initialize_params_drops_leaked_mace_dispersion_on_model_switch():
    merged = initialize_params(
        {
            "calculator": "MACE",
            "calculator_kwargs": {"model_name": "mace_mp_0b3"},
        }
    )
    assert merged["calculator_kwargs"]["model_name"] == "mace_mp_0b3"
    assert "dispersion_xc" not in merged["calculator_kwargs"]


def test_initialize_params_preserves_explicit_mace_dispersion():
    merged = initialize_params(
        {
            "calculator": "MACE",
            "calculator_kwargs": {
                "model_name": "mace_mp_0b3",
                "dispersion_xc": "r2scan",
            },
        }
    )
    assert merged["calculator_kwargs"]["dispersion_xc"] == "r2scan"


def test_initialize_ts_params_drops_leaked_mace_dispersion_on_model_switch():
    go_params = initialize_params(None)
    assert go_params["calculator_kwargs"].get("dispersion_xc") == "r2scan"

    merged_ts = initialize_ts_params(
        {"calculator_kwargs": {"model_name": "mace_mp_0b3"}},
        system_type="gas_cluster",
        go_params=go_params,
    )
    assert merged_ts["calculator_kwargs"]["model_name"] == "mace_mp_0b3"
    assert "dispersion_xc" not in merged_ts["calculator_kwargs"]


def test_prepare_algorithm_kwargs_preserves_per_algo_adsorbate_flags():
    params = initialize_params(
        {
            "enforce_adsorbate_subgraph_integrity": True,
            "freeze_adsorbate_internal_geometry": False,
        }
    )
    algo_params = {
        "niter": 5,
        "niter_local_relaxation": 10,
        "population_size": 4,
        "enforce_adsorbate_subgraph_integrity": False,
        "freeze_adsorbate_internal_geometry": True,
    }
    prepared = prepare_algorithm_kwargs(
        algo_params,
        params,
        ["Pt", "Pt", "Pt", "Pt"],
        "ga",
        system_type="gas_cluster",
    )
    assert prepared["enforce_adsorbate_subgraph_integrity"] is False
    assert prepared["freeze_adsorbate_internal_geometry"] is True

    # Absent / None in algo_params inherits top-level defaults.
    inherited = prepare_algorithm_kwargs(
        {
            "niter": 5,
            "niter_local_relaxation": 10,
            "population_size": 4,
            "enforce_adsorbate_subgraph_integrity": None,
        },
        params,
        ["Pt", "Pt", "Pt", "Pt"],
        "ga",
        system_type="gas_cluster",
    )
    assert inherited["enforce_adsorbate_subgraph_integrity"] is True
    assert inherited["freeze_adsorbate_internal_geometry"] is False


def test_validate_algorithm_params_rejects_unknown_algorithm():
    with pytest.raises(SCGOValidationError, match="Unknown algorithm"):
        validate_algorithm_params({}, "bogus_algo")


def test_diff_param_overrides_handles_ndarrays():
    base = {"arr": np.array([1.0, 2.0]), "same": np.array([3.0, 4.0]), "x": 1}
    merged = {"arr": np.array([1.0, 9.0]), "same": np.array([3.0, 4.0]), "x": 1}
    diff = diff_param_overrides(base, merged)
    assert list(diff.keys()) == ["arr"]
    assert np.array_equal(diff["arr"], np.array([1.0, 9.0]))


def test_resolve_auto_params_uses_mobile_slab_composition_for_local_relaxation():
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    mobile_slab = resolve_slab_search_partition(cfg).mobile_slab_symbols
    assert len(mobile_slab) > 0

    resolved = resolve_auto_params(
        {"niter": "auto", "population_size": "auto", "niter_local_relaxation": "auto"},
        [],
        "ga",
        system_type="surface",
        surface_config=cfg,
    )
    assert resolved["niter_local_relaxation"] == auto_niter_local_relaxation(
        mobile_slab
    )
    assert resolved["niter_local_relaxation"] != auto_niter_local_relaxation([])


def test_prepare_algorithm_kwargs_simple_drops_surface_and_adsorbate_keys():
    params = initialize_params(
        {
            "allow_adsorbate_surface_detachment": True,
            "enforce_adsorbate_subgraph_integrity": True,
        }
    )
    prepared = prepare_algorithm_kwargs(
        {"fmax": 0.05, "niter": 1, "niter_local_relaxation": 10},
        params,
        ["Pt", "Pt"],
        "simple",
        system_type="gas_cluster",
    )
    for forbidden in (
        "surface_config",
        "adsorbate_definition",
        "n_slab",
        "cluster_adsorbate_config",
        "allow_adsorbate_surface_detachment",
        "enforce_adsorbate_subgraph_integrity",
    ):
        assert forbidden not in prepared
