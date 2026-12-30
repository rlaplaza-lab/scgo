"""Comprehensive tests for validation utilities, optimizer parameters, and cluster geometry."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import LBFGS
from numpy.random import Generator

from scgo.algorithms import ga_go
from scgo.algorithms.basinhopping_go import bh_go
from scgo.exceptions import SCGOValidationError
from scgo.initialization import create_initial_cluster, random_spherical
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.utils.helpers import perform_local_relaxation
from scgo.utils.validation import (
    validate_atoms,
    validate_calculator_attached,
    validate_composition,
    validate_in_choices,
    validate_in_range,
    validate_int_bounds,
    validate_positive,
)
from tests.helpers import MockRelaxer

_TEST_CONNECTIVITY_FACTOR = 1.5

# ============================================================================
# Section 1: Validation Utilities
# ============================================================================


def test_validate_atoms_valid(pt2_atoms: Atoms) -> None:
    validate_atoms(pt2_atoms)


@pytest.mark.parametrize("invalid_value", ["not atoms", None, [1, 2, 3]])
def test_validate_atoms_invalid(invalid_value: Any) -> None:
    with pytest.raises(SCGOValidationError, match="must be an ASE Atoms object"):
        validate_atoms(invalid_value)


def test_validate_calculator_attached_valid(pt2_with_calc: Atoms) -> None:
    assert (
        validate_calculator_attached(pt2_with_calc, "test algorithm")
        is pt2_with_calc.calc
    )


@pytest.mark.parametrize(
    "algorithm", ["test algorithm", "basin hopping", "genetic algorithm"]
)
def test_validate_calculator_attached_missing_raises(
    algorithm: str, pt2_atoms: Atoms
) -> None:
    atoms = pt2_atoms.copy()
    atoms.calc = None
    pattern = rf"(?=.*must have a calculator attached)(?=.*{re.escape(algorithm)})"
    with pytest.raises(SCGOValidationError, match=pattern):
        validate_calculator_attached(atoms, algorithm)


@pytest.mark.parametrize(
    "value,strict,error_msg",
    [
        (1.0, True, None),
        (0.1, True, None),
        (100.0, True, None),
        (0.0, True, "must be positive"),
        (-1.0, True, "must be positive"),
        (0.0, False, None),
        (1.0, False, None),
        (0.1, False, None),
        (-1.0, False, "must be non-negative"),
    ],
)
def test_validate_positive(value: float, strict: bool, error_msg: str | None) -> None:
    if error_msg is None:
        validate_positive("test_param", value, strict=strict)
    else:
        with pytest.raises(
            SCGOValidationError, match=rf"(?=.*test_param)(?=.*{error_msg})"
        ):
            validate_positive("test_param", value, strict=strict)


@pytest.mark.parametrize("value", [5.0, 0.0, 10.0])
def test_validate_in_range_valid(value: float) -> None:
    validate_in_range("test_param", value, 0.0, 10.0)


@pytest.mark.parametrize("value", [-1.0, 11.0])
def test_validate_in_range_invalid(value: float) -> None:
    pattern = (
        rf"(?=.*must be between)(?=.*0\.0)(?=.*10\.0)(?=.*{re.escape(str(value))})"
    )
    with pytest.raises(SCGOValidationError, match=pattern):
        validate_in_range("test_param", value, 0.0, 10.0)


@pytest.mark.parametrize("value", [0, 1, -5, 100])
def test_validate_int_bounds_valid(value: int) -> None:
    assert validate_int_bounds("test_param", value) == value


@pytest.mark.parametrize("value", [5.0, "5", True, False])
def test_validate_int_bounds_invalid(value: Any) -> None:
    with pytest.raises(SCGOValidationError, match="must be an integer"):
        validate_int_bounds("test_param", value)


@pytest.mark.parametrize(
    "value,choices",
    [
        ("option1", ["option1", "option2", "option3"]),
        ("option2", ["option1", "option2", "option3"]),
        ("a", ("a", "b", "c")),
    ],
)
def test_validate_in_choices_valid(value: str, choices: Any) -> None:
    validate_in_choices("test_param", value, choices)


@pytest.mark.parametrize(
    "value,choices",
    [("invalid", ["option1", "option2"]), ("x", ["a", "b", "c"])],
)
def test_validate_in_choices_invalid(value: str, choices: Any) -> None:
    pattern = "(?=.*must be one of)" + "".join(
        f"(?=.*{re.escape(str(c))})" for c in choices
    )
    with pytest.raises(SCGOValidationError, match=pattern):
        validate_in_choices("test_param", value, choices)


@pytest.mark.parametrize(
    "comp,allow_empty,allow_tuple",
    [
        (["Pt", "Pt", "Au"], False, False),
        (["H", "H"], False, False),
        ([], True, False),
        (("Pt", "Pt"), False, True),
    ],
)
def test_validate_composition_valid(
    comp: Any, allow_empty: bool, allow_tuple: bool
) -> None:
    validate_composition(comp, allow_empty=allow_empty, allow_tuple=allow_tuple)


@pytest.mark.parametrize(
    "comp,error_msg",
    [
        (None, "cannot be None"),
        ([], "cannot be empty"),
        (("Pt", "Pt"), "must be a list"),
        (["Pt", 5, "Au"], "must contain only string"),
        (["Pt", None, "Au"], "must contain only string"),
        ("PtPt", "must be a list"),
        ({"Pt": 2}, "must be a list"),
    ],
)
def test_validate_composition_invalid(comp: Any, error_msg: str) -> None:
    with pytest.raises(SCGOValidationError, match=error_msg):
        validate_composition(comp)


# ============================================================================
# Section 2: Optimizer & Helper Parameter Validation
# ============================================================================


@pytest.mark.parametrize(
    "param_name,invalid_value,error_match",
    [
        ("niter", -1, "niter must be a positive integer"),
        ("niter", 0, "niter must be a positive integer"),
        ("niter", "invalid", "niter must be a positive integer"),
        (
            "niter_local_relaxation",
            0,
            "niter_local_relaxation must be a positive integer",
        ),
        (
            "niter_local_relaxation",
            "invalid",
            "niter_local_relaxation must be a positive integer",
        ),
        ("dr", -1.0, "dr must be positive"),
        ("dr", 0.0, "dr must be positive"),
        ("dr", "invalid", "must be a real number"),
    ],
)
def test_bh_go_parameter_validation(
    param_name: str,
    invalid_value: Any,
    error_match: str,
    tmp_path: Path,
    rng: Generator,
) -> None:
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms.calc = EMT()
    with pytest.raises(SCGOValidationError, match=error_match):
        bh_go(
            atoms,
            output_dir=str(tmp_path),
            rng=rng,
            **{param_name: invalid_value},
        )


@pytest.mark.parametrize(
    "param_name,invalid_value,error_match",
    [
        ("population_size", -1, "population_size must be a positive integer"),
        ("population_size", 0, "population_size must be a positive integer"),
        ("population_size", "invalid", "population_size must be a positive integer"),
        (
            "niter_local_relaxation",
            0,
            "niter_local_relaxation must be a positive integer",
        ),
        (
            "niter_local_relaxation",
            "invalid",
            "niter_local_relaxation must be a positive integer",
        ),
        ("batch_size", 0, "batch_size must be a positive integer"),
        ("batch_size", "invalid", "batch_size must be a positive integer"),
        ("mutation_probability", 1.5, "mutation_probability must be between"),
    ],
)
def test_ga_go_parameter_validation(
    param_name: str,
    invalid_value: Any,
    error_match: str,
    tmp_path: Path,
    rng: Generator,
) -> None:
    with pytest.raises(SCGOValidationError, match=error_match):
        ga_go(
            composition=["Pt", "Pt"],
            output_dir=str(tmp_path),
            calculator=EMT(),
            rng=rng,
            niter=1,
            **{param_name: invalid_value},
        )


def test_ga_go_invalid_composition(tmp_path: Path, rng: Generator) -> None:
    with pytest.raises(SCGOValidationError, match="composition"):
        ga_go(
            composition="invalid",  # type: ignore[arg-type]
            calculator=EMT(),
            output_dir=str(tmp_path),
            rng=rng,
            niter=1,
            population_size=20,
        )


def test_bh_go_rejects_unexpected_kwargs() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        bh_go(  # type: ignore[call-arg]
            composition=["Pt", "Pt"],
            calculator_for_global_optimization=EMT(),
        )


def test_ga_offspring_fraction_validation(tmp_path: Path, rng: Generator) -> None:
    calc = EMT()
    for bad_frac, relaxer, sub in (
        (0.0, None, "bad_off_0"),
        (1.1, None, "bad_off_1"),
        (-0.2, MockRelaxer(max_steps=1), "bad_off_ts"),
    ):
        with pytest.raises(SCGOValidationError, match="offspring_fraction"):
            ga_go(
                composition=["Pt", "Pt"],
                output_dir=str(tmp_path / sub),
                calculator=calc,
                rng=rng,
                niter=1,
                population_size=2,
                offspring_fraction=bad_frac,
                niter_local_relaxation=1,
                relaxer=relaxer,  # type: ignore[arg-type]
            )

    minima = ga_go(
        composition=["Pt", "Pt"],
        output_dir=str(tmp_path / "ok_off"),
        calculator=calc,
        rng=rng,
        niter=1,
        population_size=2,
        offspring_fraction=1.0,
        niter_local_relaxation=1,
    )
    assert len(minima) >= 1


def test_perform_local_relaxation_invalid_calc(pt2_atoms: Atoms) -> None:
    with pytest.raises(AttributeError, match="get_forces"):
        perform_local_relaxation(
            pt2_atoms.copy(),
            calculator="invalid",  # type: ignore[arg-type]
            optimizer=LBFGS,
            fmax=0.01,
            steps=100,
        )


# ============================================================================
# Section 3: Initialization Parameter Validation
# ============================================================================


@pytest.mark.parametrize(
    "param_name,value,error_match",
    [
        ("placement_radius_scaling", 0, "positive"),
        ("placement_radius_scaling", -1, "positive"),
        ("min_distance_factor", -0.1, "non-negative"),
        ("cell_side", 0, "positive"),
        ("vacuum", -1.0, "non-negative"),
    ],
)
def test_invalid_init_params_raise(
    param_name: str, value: float, error_match: str, rng: Generator
) -> None:
    if param_name == "cell_side":
        with pytest.raises(SCGOValidationError, match=error_match):
            random_spherical(["Pt", "Pt"], cell_side=value, rng=rng)
    else:
        kwargs: dict[str, Any] = {param_name: value}
        with pytest.raises(SCGOValidationError, match=error_match):
            create_initial_cluster(["Pt", "Pt"], **kwargs, rng=rng)


@pytest.mark.parametrize("invalid_param", ["1.0", "invalid", None])
def test_mixed_or_none_radius_scaling_raises_type_error(invalid_param: Any) -> None:
    with pytest.raises(TypeError, match="not supported between instances of"):
        create_initial_cluster(
            ["Pt", "Pt"],
            rng=None,  # type: ignore[arg-type]
            placement_radius_scaling=invalid_param,
        )


def test_init_composition_and_mode_validation(rng: Generator) -> None:
    empty = create_initial_cluster([], rng=rng)
    assert isinstance(empty, Atoms) and len(empty) == 0

    for bad_comp, match in (
        (None, "cannot be None"),
        ("Pt", "must be a list or tuple"),
        ([1, 2, 3], "must contain only string"),
    ):
        with pytest.raises(SCGOValidationError, match=match):
            create_initial_cluster(bad_comp, rng=rng)  # type: ignore[arg-type]

    with pytest.raises(SCGOValidationError, match="Unsupported mode"):
        create_initial_cluster(["Pt", "Pt"], mode="invalid_mode", rng=rng)

    with pytest.raises(
        SCGOValidationError, match=r"(?i)(placement_radius_scaling|suggestions)"
    ):
        random_spherical(
            ["Pt"] * 20, cell_side=5.0, placement_radius_scaling=0.01, rng=rng
        )


# ============================================================================
# Section 4: Cluster Structure Validation
# ============================================================================


@pytest.mark.parametrize("n_atoms", [0, 1])
def test_empty_or_single_atom_valid(n_atoms: int, single_atom: Atoms) -> None:
    atoms = Atoms() if n_atoms == 0 else single_atom.copy()
    is_valid, msg = validate_cluster_structure(atoms, 0.5, _TEST_CONNECTIVITY_FACTOR)
    assert is_valid is True and msg == ""


def test_valid_clusters_pass(pt2_atoms: Atoms) -> None:
    for atoms in (
        pt2_atoms.copy(),
        Atoms("PtAu", positions=[[0, 0, 0], [2.8, 0, 0]]),
        bulk("Pt", "fcc", a=4.0).repeat((3, 3, 3)),
    ):
        atoms.center()
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, _TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True and msg == ""


def test_clashing_disconnected_and_combined_errors() -> None:
    clash = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])
    is_valid, msg = validate_cluster_structure(clash, 0.5, _TEST_CONNECTIVITY_FACTOR)
    assert not is_valid
    assert "Atomic clashes detected" in msg
    assert "min_distance_factor=0.5" in msg
    assert "Validation failed for Pt2 cluster (2 atoms):" in msg
    assert "Pt(0)-Pt(1):" in msg

    disconn = Atoms("Pt2", positions=[[0, 0, 0], [20, 0, 0]])
    is_valid, msg = validate_cluster_structure(disconn, 0.5, _TEST_CONNECTIVITY_FACTOR)
    assert not is_valid
    assert "Cluster is not connected" in msg
    assert f"connectivity_factor={_TEST_CONNECTIVITY_FACTOR}" in msg

    both = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [1.0, 0, 0], [20, 0, 0], [21, 0, 0]],
    )
    is_valid, msg = validate_cluster_structure(both, 0.5, _TEST_CONNECTIVITY_FACTOR)
    assert not is_valid
    assert "Atomic clashes detected" in msg and "Cluster is not connected" in msg


@pytest.mark.parametrize(
    "check_clashes,check_conn,should_be_valid",
    [(True, False, False), (False, True, True), (False, False, True)],
)
def test_selective_structure_checks(
    check_clashes: bool, check_conn: bool, should_be_valid: bool
) -> None:
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])
    is_valid, _ = validate_cluster_structure(
        atoms,
        0.5,
        _TEST_CONNECTIVITY_FACTOR,
        check_clashes=check_clashes,
        check_connectivity=check_conn,
    )
    assert is_valid is should_be_valid


@pytest.mark.parametrize(
    "min_dist,conn_fact,expected", [(0.8, 1.0, False), (0.3, 2.0, True)]
)
def test_structure_validation_thresholds(
    min_dist: float, conn_fact: float, expected: bool
) -> None:
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.0, 0, 0]])
    is_valid, _ = validate_cluster_structure(atoms, min_dist, conn_fact)
    assert is_valid is expected


def test_initializers_produce_valid_clusters(rng: Generator) -> None:
    for atoms in (
        create_initial_cluster(
            ["Pt", "Pt"],
            rng=rng,
            mode="random_spherical",
            min_distance_factor=0.5,
            connectivity_factor=_TEST_CONNECTIVITY_FACTOR,
        ),
        random_spherical(
            ["Pt", "Pt"],
            cell_side=10.0,
            rng=rng,
            min_distance_factor=0.5,
            connectivity_factor=_TEST_CONNECTIVITY_FACTOR,
        ),
    ):
        assert len(atoms) == 2 and atoms.get_chemical_formula() == "Pt2"
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, _TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True, msg
