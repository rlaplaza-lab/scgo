"""Tests for validation, composition parsing, message templates, optimizer lookup, and run helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.data import atomic_numbers
from ase.optimize import BFGS, FIRE, LBFGS

from scgo import parse_composition_arg
from scgo.exceptions import SCGOValidationError
from scgo.minima_search import core as minima_core
from scgo.runner_go import _run_go_campaign_compositions
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import resolve_slab_search_partition
from scgo.utils.run_helpers import (
    diff_param_overrides,
    get_optimizer_class,
    initialize_params,
    initialize_ts_params,
    prepare_algorithm_kwargs,
    resolve_auto_params,
    validate_algorithm_params,
)
from scgo.utils.search_budget import auto_niter_local_relaxation
from scgo.utils.validation import (
    as_int_like,
    validate_composition,
    validate_int_bounds,
    validate_positive,
    validate_surface_normal_axis,
    validation_context_prefix,
)

# ---------------------------------------------------------------------------
# scgo.utils.validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [True, False, float("nan"), float("inf"), float("-inf"), "1"]
)
@pytest.mark.parametrize("strict", [True, False])
def test_validate_positive_rejects_bool_nan_inf_and_non_numeric(
    bad: Any, strict: bool
) -> None:
    with pytest.raises(
        SCGOValidationError, match=r"param must be (a real number|finite)"
    ):
        validate_positive("param", bad, strict=strict)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), 5.0, "5"])
def test_validate_int_bounds_rejects_bool_and_non_int(bad: Any) -> None:
    with pytest.raises(SCGOValidationError, match="must be an integer"):
        validate_int_bounds("param", bad)


@pytest.mark.parametrize("bad", [True, False, 0.0, 1.0, 2.0, -1, 3, "2"])
def test_validate_surface_normal_axis_rejects_non_int_and_bool(bad: Any) -> None:
    with pytest.raises(
        SCGOValidationError,
        match=r"surface_normal_axis must be (an integer )?0, 1, or 2",
    ):
        validate_surface_normal_axis(bad)


def test_validate_surface_normal_axis_returns_int() -> None:
    for axis in (0, 1, 2):
        result = validate_surface_normal_axis(axis)
        assert result == axis and type(result) is int
    np_result = validate_surface_normal_axis(np.int64(2))  # type: ignore[arg-type]
    assert np_result == 2 and type(np_result) is int


@pytest.mark.parametrize(
    "bad", [True, False, np.bool_(True), 3.9, -1.2, float("nan"), float("inf"), "3.9"]
)
def test_as_int_like_rejects_bool_and_non_integral_floats(bad: Any) -> None:
    with pytest.raises(SCGOValidationError, match="must be int-like"):
        as_int_like("seed", bad)


def test_as_int_like_accepts_int_integral_float_and_int_str() -> None:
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
def test_validate_composition_rejects_empty_and_traversal_symbols(
    bad_comp: list[str],
) -> None:
    with pytest.raises(
        SCGOValidationError,
        match=r"composition (must not contain empty|contains unsafe symbol)",
    ):
        validate_composition(bad_comp)


# ---------------------------------------------------------------------------
# parse_composition_arg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("Pt,Au", ["Pt", "Au"]),
        ("Pt,Pt,Au", ["Pt", "Pt", "Au"]),
        ("Pt,Pt,Pt,Au", ["Pt", "Pt", "Pt", "Au"]),
        ("pt, pt ,Au", ["Pt", "Pt", "Au"]),
        ("pt,AU", ["Pt", "Au"]),
        ("H,O,O", ["H", "O", "O"]),
        (" Pt , Au ", ["Pt", "Au"]),
        ("Pt3Au", ["Pt", "Pt", "Pt", "Au"]),
        ("Pt10", ["Pt"] * 10),
        ("pt3", ["Pt"] * 3),
        ("pt", ["Pt"]),
        ("fe10", ["Fe"] * 10),
        ("na", ["Na"]),
        ("HO2", ["H", "O", "O"]),
        ("H2O", ["H", "H", "O"]),
        ("HO2Ru9W2", ["H", "O", "O"] + ["Ru"] * 9 + ["W", "W"]),
        ("CO2", ["C", "O", "O"]),
        ("SnO2", ["Sn", "O", "O"]),
        (" Ru9W2O ", ["Ru"] * 9 + ["W", "W", "O"]),
        ("Cu", ["Cu"]),
    ],
)
def test_parse_composition_arg_valid(formula: str, expected: list[str]) -> None:
    assert parse_composition_arg(formula) == expected


@pytest.mark.parametrize(
    "comp_str",
    [
        "Qq,Pt",
        "Pt,Qq",
        "Xx,Yy",
        "Pt,H2",
        "pt,zz",
    ],
)
def test_comma_composition_rejects_unknown_element(comp_str: str) -> None:
    with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
        parse_composition_arg(comp_str)


def test_comma_composition_result_is_always_a_real_element() -> None:
    parsed = parse_composition_arg("Pt,Au,Ru,W")
    assert all(symbol in atomic_numbers for symbol in parsed)


@pytest.mark.parametrize(
    "formula",
    [
        "",
        "pt3au",
        "ho2",
        "ho2ru9w2",
        "cu",
        "co2",
        "sn",
        "xyz",
        "Pt0",
        "pt0",
        "pt0au",
        "AuPt0",
        "Pt3au",
        "Pt,,Au",
        "Pt,",
        ",Pt",
        "Pt02",
        "pt02",
        "Pt(CO)02",
    ],
)
def test_parse_composition_arg_rejects_invalid(formula: str) -> None:
    with pytest.raises(SCGOValidationError, match="Unable to parse composition string"):
        parse_composition_arg(formula)


@pytest.mark.parametrize(
    ("formula", "message_fragment"),
    [
        ("ho2", "Ambiguous"),
        ("cu", "Ambiguous"),
        ("co2", "Ambiguous"),
        ("sn", "Ambiguous"),
        ("pt3au", "multiple elements"),
        ("ho2ru9w2", "multiple elements"),
        ("", "Empty composition"),
        ("Pt0", "Zero atom count"),
        ("Pt02", "Leading-zero atom count"),
        ("Pt,,Au", "Empty comma-separated symbol"),
    ],
)
def test_parse_composition_arg_error_detail(
    formula: str, message_fragment: str
) -> None:
    with pytest.raises(SCGOValidationError, match=message_fragment):
        parse_composition_arg(formula)


def test_validation_context_prefix() -> None:
    assert validation_context_prefix(None) == ""
    assert validation_context_prefix("") == ""
    assert validation_context_prefix("run_go") == "run_go: "


# ---------------------------------------------------------------------------
# scgo.utils.optimizer_utils
# ---------------------------------------------------------------------------


class TestGetOptimizerClass:
    """Tests for get_optimizer_class function."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("FIRE", FIRE),
            ("BFGS", BFGS),
            ("LBFGS", LBFGS),
            ("fire", FIRE),
            ("Fire", FIRE),
            ("lbfgs", LBFGS),
            ("  fire  ", FIRE),
            ("\tLBFGS\n", LBFGS),
        ],
    )
    def test_valid_optimizer_names(self, name: str, expected: type) -> None:
        assert get_optimizer_class(name) is expected

    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            (None, "optimizer_name cannot be None"),
            (123, "must be a string"),
            (1.5, "must be a string"),
            (["FIRE"], "must be a string"),
            ("UNKNOWN_OPTIMIZER", "Unknown optimizer"),
            ("", "Unknown optimizer"),
            ("   ", "Unknown optimizer"),
            ("123", "Unknown optimizer"),
        ],
    )
    def test_invalid_optimizer_names_raise(self, bad: Any, match: str) -> None:
        with pytest.raises(SCGOValidationError, match=match):
            get_optimizer_class(bad)

    def test_error_message_suggests_supported_optimizers(self) -> None:
        with pytest.raises(SCGOValidationError, match="Unknown optimizer") as exc_info:
            get_optimizer_class("INVALID")
        error_msg = str(exc_info.value)
        assert all(
            tok in error_msg
            for tok in ("Supported optimizers", "FIRE", "BFGS", "LBFGS")
        )

    def test_optimizer_instance_creation(self) -> None:
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        optimizer = get_optimizer_class("FIRE")(atoms)
        assert isinstance(optimizer, FIRE)
        assert getattr(optimizer, "atoms", None) is atoms


def test_validation_rejects_dummy_x_and_non_int_atom_index() -> None:
    from scgo.utils.validation import normalize_atom_index, validate_composition

    with pytest.raises(SCGOValidationError, match="unknown element"):
        validate_composition(["X"])
    with pytest.raises(SCGOValidationError, match="int-like"):
        normalize_atom_index(True, 3)  # type: ignore[arg-type]
    with pytest.raises(SCGOValidationError, match="int-like"):
        normalize_atom_index(1.5, 3)  # type: ignore[arg-type]


def test_initialize_params_none_calculator_kwargs_uses_defaults() -> None:
    from scgo.param_presets import default_calculator_kwargs

    merged = initialize_params({"calculator_kwargs": None})
    assert merged["calculator_kwargs"] == default_calculator_kwargs(
        str(merged["calculator"])
    )


def test_initialize_ts_params_none_preserves_inherited_freeze_core() -> None:
    go_params = initialize_params({"freeze_core_geometry": True})
    merged = initialize_ts_params(
        {"freeze_core_geometry": None, "ts_target_mode": None},
        system_type="gas_cluster_adsorbate",
        go_params=go_params,
    )
    assert merged["freeze_core_geometry"] is True
    assert merged["ts_target_mode"] == "any"


def test_prepare_algorithm_kwargs_strips_niter_for_simple() -> None:
    from scgo.utils.run_helpers import prepare_algorithm_kwargs

    params = initialize_params({"calculator": "EMT"})
    kw = prepare_algorithm_kwargs(
        {"niter": 3, "optimizer": "FIRE", "fmax": 0.05, "niter_local_relaxation": 50},
        params,
        ["Pt", "Pt"],
        "simple",
        system_type="gas_cluster",
    )
    assert "niter" not in kw


# ---------------------------------------------------------------------------
# scgo.utils.run_helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("calc_kwargs", "expect_disp"),
    [
        ({"model_name": "mace_mp_0b3"}, None),
        ({"model_name": "mace_mp_0b3", "dispersion_xc": "r2scan"}, "r2scan"),
    ],
)
def test_initialize_params_mace_dispersion_normalization(
    calc_kwargs: dict[str, Any], expect_disp: str | None
) -> None:
    merged = initialize_params({"calculator": "MACE", "calculator_kwargs": calc_kwargs})
    assert merged["calculator_kwargs"].get("dispersion_xc") == expect_disp

    go_params = initialize_params(None)
    merged_ts = initialize_ts_params(
        {"calculator_kwargs": calc_kwargs},
        system_type="gas_cluster",
        go_params=go_params,
    )
    assert merged_ts["calculator_kwargs"].get("dispersion_xc") == expect_disp


def test_prepare_algorithm_kwargs_preserves_per_algo_adsorbate_flags() -> None:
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


def test_validate_algorithm_params_rejects_unknown_algorithm() -> None:
    with pytest.raises(SCGOValidationError, match="Unknown algorithm"):
        validate_algorithm_params({}, "bogus_algo")


def test_diff_param_overrides_handles_ndarrays() -> None:
    base = {"arr": np.array([1.0, 2.0]), "same": np.array([3.0, 4.0]), "x": 1}
    merged = {"arr": np.array([1.0, 9.0]), "same": np.array([3.0, 4.0]), "x": 1}
    diff = diff_param_overrides(base, merged)
    assert list(diff.keys()) == ["arr"]
    assert np.array_equal(diff["arr"], np.array([1.0, 9.0]))


def test_resolve_auto_params_uses_mobile_slab_composition_for_local_relaxation() -> (
    None
):
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    mobile_slab = resolve_slab_search_partition(cfg).mobile_slab_symbols
    assert len(mobile_slab) == 4

    resolved = resolve_auto_params(
        {"niter": "auto", "population_size": "auto", "niter_local_relaxation": "auto"},
        [],
        "ga",
        system_type="surface",
        surface_config=cfg,
    )
    expected = auto_niter_local_relaxation(list(mobile_slab), system_type="surface")
    assert resolved["niter_local_relaxation"] == expected == 400
    assert resolved["niter_local_relaxation"] != auto_niter_local_relaxation([])


def test_prepare_algorithm_kwargs_simple_drops_surface_and_adsorbate_keys() -> None:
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


def test_calculator_directory_restored_and_simple_keys_aligned(tmp_path: Path) -> None:
    """_temporary_calculator_directory restores .directory; simple keys match valid params."""
    calc = EMT()
    orig_dir = calc.directory
    with minima_core._temporary_calculator_directory(calc, str(tmp_path / "sub")):
        assert calc.directory == str(tmp_path / "sub")
    assert calc.directory == orig_dir

    prepared = prepare_algorithm_kwargs(
        {
            "optimizer": "FIRE",
            "fmax": 0.05,
            "energy_tolerance": 0.02,
            "comparator_tol": 0.03,
        },
        {"fitness_strategy": "low_energy"},
        ["Pt", "Pt"],
        "simple",
        system_type="gas_cluster",
    )
    assert prepared["energy_tolerance"] == pytest.approx(0.02)
    assert prepared["comparator_tol"] == pytest.approx(0.03)
    for_algo = minima_core._optimizer_kwargs_for_algorithm_call(
        prepared, global_optimizer="simple"
    )
    assert "energy_tolerance" not in for_algo
    assert "comparator_tol" not in for_algo


def test_run_go_campaign_compositions_fails_fast_on_unknown_top_level_key(
    tmp_path: Path,
) -> None:
    """Unknown top-level param keys raise SCGOValidationError before running any composition."""
    with pytest.raises(SCGOValidationError, match="Unexpected parameter keys"):
        _run_go_campaign_compositions(
            [["Pt", "Pt"]],
            "gas_cluster",
            params={"calculator": "EMT", "bogus_top_level_knob": 42},
            output_dir=tmp_path,
            verbosity=0,
        )


def test_validate_safe_path_segment_rejects_leading_and_trailing_whitespace() -> None:
    from scgo.utils.validation import validate_safe_path_segment

    assert validate_safe_path_segment("run_01", "run_id") == "run_01"
    for bad in (" run_01", "run_01 ", "\trun_01", "run_01\n", "  "):
        with pytest.raises(SCGOValidationError, match="safe single basename"):
            validate_safe_path_segment(bad, "run_id")


def test_initialize_params_guards_relaxer_and_ts_inherits_slot_freeze() -> None:
    """Mismatched TorchSimBatchRelaxer raises; TS inherits slot-level GA freeze_core_geometry."""

    class TorchSimBatchRelaxer:
        model_kind = "upet"

    with pytest.raises(SCGOValidationError, match=r"ga\['relaxer'\]"):
        initialize_params(
            {
                "calculator": "MACE",
                "optimizer_params": {"ga": {"relaxer": TorchSimBatchRelaxer()}},
            }
        )

    go_params = initialize_params(
        {
            "calculator": "EMT",
            "optimizer_params": {"ga": {"freeze_core_geometry": True}},
        }
    )
    ts_params = initialize_ts_params(
        None,
        system_type="gas_cluster_adsorbate",
        go_params=go_params,
    )
    assert ts_params["freeze_core_geometry"] is True


def test_campaign_recoverable_errors_membership_boundary() -> None:
    """Pin CAMPAIGN_RECOVERABLE_ERRORS exact recoverable vs fatal error boundary."""
    import sqlite3

    from scgo.exceptions import (
        CAMPAIGN_RECOVERABLE_ERRORS,
        DatabaseSetupError,
        SCGOConfigurationError,
        SCGODatabaseError,
        SCGOFileError,
        SCGORuntimeError,
        SCGOValidationError,
    )

    assert set(CAMPAIGN_RECOVERABLE_ERRORS) == {
        SCGODatabaseError,
        SCGOFileError,
        SCGOValidationError,
        sqlite3.DatabaseError,
        RuntimeError,
        ValueError,
        OSError,
    }
    assert issubclass(SCGORuntimeError, CAMPAIGN_RECOVERABLE_ERRORS)
    assert issubclass(DatabaseSetupError, CAMPAIGN_RECOVERABLE_ERRORS)
    # Configuration errors and programming/interrupt bugs must not be swallowed.
    for fatal in (
        SCGOConfigurationError,
        TypeError,
        KeyError,
        AttributeError,
        KeyboardInterrupt,
    ):
        assert not issubclass(fatal, CAMPAIGN_RECOVERABLE_ERRORS)


def test_safe_path_segment_and_atomic_json_error_wrapping(tmp_path: Path) -> None:
    """validate_safe_path_segment rejects flags/controls/reserved/trailing-dot; atomic_write_json wraps serialization errors."""
    from scgo.exceptions import SCGOFileError
    from scgo.utils.atomic_json import atomic_write_json
    from scgo.utils.validation import validate_safe_path_segment

    for bad in (
        "--calculator",
        "-rf",
        "a\nb",
        "a\x00b",
        "con",
        "AUX",
        "aux.db",
        "nul.txt",
        "run_01.",
    ):
        with pytest.raises(SCGOValidationError, match="Invalid segment|reserved"):
            validate_safe_path_segment(bad, "segment")
    assert validate_safe_path_segment("Pt2_[a]-01", "segment") == "Pt2_[a]-01"
    assert validate_safe_path_segment("*.db", "db_filename") == "*.db"

    bad_json = tmp_path / "bad.json"
    with pytest.raises(SCGOFileError, match="serialize JSON"):
        atomic_write_json(str(bad_json), {"bad": object()})
    with pytest.raises(SCGOFileError, match="serialize JSON"):
        atomic_write_json(str(bad_json), {"nan": float("nan")})
    assert not list(tmp_path.glob(".tmp_*.json"))


def test_run_helpers_validation_xyz_error_and_config_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """fmax validation, XYZ SCGOFileError wrapping, finite_float_or_none, knob names, and log formatting."""
    import logging
    import os

    from ase import Atoms

    import scgo
    from scgo.exceptions import SCGOFileError
    from scgo.param_presets import get_default_params
    from scgo.utils import atomic_json as aj_mod
    from scgo.utils.helpers import finite_float_or_none
    from scgo.utils.parallel_workers import resolve_n_jobs_to_workers
    from scgo.utils.run_helpers import (
        log_configuration,
        prepare_algorithm_kwargs,
        resolve_auto_params,
    )

    for bad_fmax in ("auto", -1.0, 0.0, True):
        with pytest.raises(SCGOValidationError, match="fmax"):
            resolve_auto_params(
                chosen_go="ga",
                algo_params={"fmax": bad_fmax},
                composition=["Pt", "Pt"],
                system_type="gas_cluster",
            )

    monkeypatch.setattr(
        aj_mod,
        "ase_write",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad xyz payload")),
    )
    with pytest.raises(SCGOFileError, match="Failed to serialize XYZ"):
        aj_mod.atomic_write_xyz(str(tmp_path / "out.xyz"), Atoms("H"))

    assert finite_float_or_none("bad") is None and finite_float_or_none(True) is None
    assert finite_float_or_none("1.5") == pytest.approx(1.5)
    with pytest.raises(SCGOValidationError, match="validation_n_jobs"):
        resolve_n_jobs_to_workers(0, name="validation_n_jobs")

    params: dict[str, Any] = dict(get_default_params())
    with caplog.at_level(logging.INFO, logger="scgo.utils.run_helpers"):
        log_configuration(
            params, "bh", "Pt2", 2, {"temperature": 1e-9, "fmax": 1e-7}, verbosity=1
        )
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "1e-09" in joined and "1e-07" in joined and "0.000000" not in joined
    kw = prepare_algorithm_kwargs(
        {"niter": 1, "fmax": 0.05},
        params,
        chosen_go="simple",
        system_type="gas_cluster",
        composition=["Pt", "Pt"],
    )
    assert "niter" not in kw

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("SCGO_SKIP_PYTORCH_CONFIG", "1")
    scgo.configure()
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    monkeypatch.delenv("SCGO_SKIP_PYTORCH_CONFIG")
    scgo.configure()
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
