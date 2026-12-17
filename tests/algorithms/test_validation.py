"""Comprehensive tests for validation functionality.

This module provides tests for:
- Unit tests for validation utility functions (scgo.utils.validation)
- Integration tests for parameter validation at API level
- Initialization-specific parameter validation
- Cluster structure validation (geometry validation)
"""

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
from scgo.utils.helpers import (
    auto_niter,
    auto_population_size,
    perform_local_relaxation,
)
from scgo.utils.validation import (
    validate_atoms,
    validate_calculator_attached,
    validate_composition,
    validate_in_choices,
    validate_in_range,
    validate_integer,
    validate_positive,
)
from tests.helpers import MockRelaxer

# ============================================================================
# Section 1: Unit Tests for Validation Utilities
# ============================================================================

# Parametrized test cases for atoms validation
ATOMS_INVALID_CASES = [
    ("not atoms", SCGOValidationError),
    (None, SCGOValidationError),
    ([1, 2, 3], SCGOValidationError),
]


class TestValidateAtoms:
    """Tests for validate_atoms function."""

    def test_valid_atoms(self, pt2_atoms: Atoms) -> None:
        """Test validate_atoms accepts valid Atoms object."""
        validate_atoms(pt2_atoms)

    @pytest.mark.parametrize("invalid_value,expected_error", ATOMS_INVALID_CASES)
    def test_invalid_atoms(self, invalid_value: Any, expected_error: Any) -> None:
        """Test validate_atoms raises error for invalid input."""
        with pytest.raises(expected_error, match="must be an ASE Atoms object"):
            validate_atoms(invalid_value)


# Parametrized test cases for calculator validation
CALCULATOR_ALGORITHM_CASES = [
    ("test algorithm", "test algorithm"),
    ("basin hopping", "basin hopping"),
    ("genetic algorithm", "genetic algorithm"),
]


class TestValidateCalculatorAttached:
    """Tests for validate_calculator_attached function."""

    def test_valid_calculator_attached(self, pt2_with_calc: Atoms) -> None:
        """Test validate_calculator_attached accepts atoms with calculator."""
        calc = validate_calculator_attached(pt2_with_calc, "test algorithm")
        assert calc is pt2_with_calc.calc

    def test_none_calculator_raises(self, pt2_atoms: Atoms) -> None:
        """Test validate_calculator_attached raises for None calculator."""
        atoms = pt2_atoms.copy()
        atoms.calc = None

        with pytest.raises(
            SCGOValidationError, match="must have a calculator attached"
        ):
            validate_calculator_attached(atoms, "basin hopping")

    @pytest.mark.parametrize("algorithm", [c[0] for c in CALCULATOR_ALGORITHM_CASES])
    def test_error_message_includes_algorithm(
        self, algorithm: str, pt2_atoms: Atoms
    ) -> None:
        """Test error message includes algorithm name."""
        atoms = pt2_atoms.copy()
        atoms.calc = None

        with pytest.raises(SCGOValidationError, match=re.escape(algorithm)):
            validate_calculator_attached(atoms, algorithm)


# Parametrized test cases for positive validation
POSITIVE_TEST_CASES = [
    # (value, strict, should_pass, expected_error_msg)
    (1.0, True, True, None),
    (0.1, True, True, None),
    (100.0, True, True, None),
    (0.0, True, False, "must be positive"),
    (-1.0, True, False, "must be positive"),
    (0.0, False, True, None),
    (1.0, False, True, None),
    (0.1, False, True, None),
    (-1.0, False, False, "must be non-negative"),
]


class TestValidatePositive:
    """Tests for validate_positive function."""

    @pytest.mark.parametrize("value,strict,should_pass,error_msg", POSITIVE_TEST_CASES)
    def test_validate_positive(
        self, value: float, strict: bool, should_pass: bool, error_msg: str | None
    ) -> None:
        """Test validate_positive with various value/strict combinations."""
        if should_pass:
            validate_positive("test_param", value, strict=strict)
        else:
            assert error_msg is not None
            with pytest.raises(SCGOValidationError, match=error_msg):
                validate_positive("test_param", value, strict=strict)

    def test_error_includes_name(self) -> None:
        """Test error message includes parameter name."""
        with pytest.raises(SCGOValidationError, match="my_param"):
            validate_positive("my_param", -5.0, strict=True)


# Parametrized test cases for range validation
RANGE_VALID_CASES = [(5.0, 0.0, 10.0), (0.0, 0.0, 10.0), (10.0, 0.0, 10.0)]
RANGE_INVALID_CASES = [(-1.0, 0.0, 10.0), (11.0, 0.0, 10.0)]


class TestValidateInRangeValid:
    """Tests for validate_in_range valid cases."""

    @pytest.mark.parametrize("value,min_val,max_val", RANGE_VALID_CASES)
    def test_valid_in_range(self, value: float, min_val: float, max_val: float) -> None:
        """Test validate_in_range accepts values within range."""
        validate_in_range("test_param", value, min_val, max_val)


class TestValidateInRangeInvalid:
    """Tests for validate_in_range invalid cases."""

    @pytest.mark.parametrize("value,min_val,max_val", RANGE_INVALID_CASES)
    def test_invalid_in_range_raises(
        self, value: float, min_val: float, max_val: float
    ) -> None:
        """Test validate_in_range raises error for out-of-range values."""
        with pytest.raises(SCGOValidationError, match="must be between"):
            validate_in_range("test_param", value, min_val, max_val)

    @pytest.mark.parametrize("value,min_val,max_val", RANGE_INVALID_CASES)
    def test_error_includes_range(
        self, value: float, min_val: float, max_val: float
    ) -> None:
        """Test error message includes range values."""
        pattern = (
            f"(?=.*{re.escape(str(min_val))})"
            f"(?=.*{re.escape(str(max_val))})"
            f"(?=.*{re.escape(str(value))})"
        )
        with pytest.raises(SCGOValidationError, match=pattern):
            validate_in_range("test_param", value, min_val, max_val)


# Parametrized test cases for integer validation
INTEGER_VALID_STRICT = [0, 1, -5, 100]
INTEGER_INVALID_STRICT = [(5.0, SCGOValidationError), ("5", SCGOValidationError)]
INTEGER_VALID_NONSTRICT = [(5.0, True), (10.0, True)]
INTEGER_INVALID_NONSTRICT = [(5.5, SCGOValidationError)]


class TestValidateIntegerStrict:
    """Tests for validate_integer strict mode."""

    @pytest.mark.parametrize("value", INTEGER_VALID_STRICT)
    def test_valid_integer_strict(self, value: int) -> None:
        """Test validate_integer accepts integers in strict mode."""
        validate_integer("test_param", value, strict=True)

    def test_error_includes_type(self) -> None:
        """Test error message includes type name."""
        with pytest.raises(SCGOValidationError, match="must be an integer"):
            validate_integer("test_param", "5", strict=True)


class TestValidateIntegerStrictInvalid:
    """Tests for validate_integer strict mode invalid cases."""

    @pytest.mark.parametrize("value,expected_error", INTEGER_INVALID_STRICT)
    def test_invalid_strict_raises(self, value: Any, expected_error: Any) -> None:
        """Test validate_integer raises error for invalid strict values."""
        with pytest.raises(expected_error, match="must be an integer"):
            validate_integer("test_param", value, strict=True)


class TestValidateIntegerNonStrict:
    """Tests for validate_integer non-strict mode."""

    @pytest.mark.parametrize("value,_", INTEGER_VALID_NONSTRICT)
    def test_valid_non_strict(self, value: float, _: bool) -> None:
        """Test validate_integer accepts int-like float in non-strict mode."""
        validate_integer("test_param", value, strict=False)


class TestValidateIntegerNonStrictInvalid:
    """Tests for validate_integer non-strict invalid cases."""

    @pytest.mark.parametrize("value,expected_error", INTEGER_INVALID_NONSTRICT)
    def test_invalid_non_strict_raises(self, value: Any, expected_error: Any) -> None:
        """Test validate_integer raises error for non-int-like float."""
        with pytest.raises(expected_error, match="must be an integer"):
            validate_integer("test_param", value, strict=False)


# Parametrized test cases for choice validation
CHOICES_VALID_CASES = [
    ("option1", ["option1", "option2", "option3"]),
    ("option2", ["option1", "option2", "option3"]),
    ("a", ("a", "b", "c")),
]
CHOICES_INVALID_CASES = [
    ("invalid", ["option1", "option2"]),
    ("x", ["a", "b", "c"]),
]


class TestValidateInChoicesValid:
    """Tests for validate_in_choices valid cases."""

    @pytest.mark.parametrize("value,choices", CHOICES_VALID_CASES)
    def test_valid_choice(self, value: str, choices: Any) -> None:
        """Test validate_in_choices accepts valid choice."""
        validate_in_choices("test_param", value, choices)


class TestValidateInChoicesInvalid:
    """Tests for validate_in_choices invalid cases."""

    @pytest.mark.parametrize("value,choices", CHOICES_INVALID_CASES)
    def test_invalid_choice_raises(self, value: str, choices: Any) -> None:
        """Test validate_in_choices raises error for invalid choice."""
        with pytest.raises(SCGOValidationError, match="must be one of"):
            validate_in_choices("test_param", value, choices)

    @pytest.mark.parametrize("value,choices", CHOICES_INVALID_CASES)
    def test_error_includes_choices(self, value: str, choices: Any) -> None:
        """Test error message includes all valid choices."""
        pattern = "".join(f"(?=.*{re.escape(str(c))})" for c in choices)
        with pytest.raises(SCGOValidationError, match=pattern):
            validate_in_choices("test_param", value, choices)


# Parametrized test cases for composition validation
COMPOSITION_VALID_CASES = [
    (["Pt", "Pt", "Au"], False, False),
    (["H", "H"], False, False),
    ([], True, False),  # allow_empty=True
    (("Pt", "Pt"), False, True),  # allow_tuple=True
]
COMPOSITION_INVALID_CASES = [
    (None, SCGOValidationError, "cannot be None"),
    ([], SCGOValidationError, "cannot be empty"),
    (("Pt", "Pt"), SCGOValidationError, "must be a list"),  # allow_tuple=False
    (["Pt", 5, "Au"], SCGOValidationError, "must contain only string"),
    (["Pt", None, "Au"], SCGOValidationError, "must contain only string"),
    ("PtPt", SCGOValidationError, "must be a list"),
    ({"Pt": 2}, SCGOValidationError, "must be a list"),
]


@pytest.mark.parametrize("comp,allow_empty,allow_tuple", COMPOSITION_VALID_CASES)
class TestValidateCompositionValid:
    """Tests for validate_composition valid cases."""

    def test_valid_composition(
        self, comp: Any, allow_empty: bool, allow_tuple: bool
    ) -> None:
        """Test validate_composition accepts valid input."""
        validate_composition(comp, allow_empty=allow_empty, allow_tuple=allow_tuple)


@pytest.mark.parametrize("comp,expected_error,error_msg", COMPOSITION_INVALID_CASES)
class TestValidateCompositionInvalid:
    """Tests for validate_composition invalid cases."""

    def test_invalid_composition_raises(
        self, comp: Any, expected_error: Any, error_msg: str
    ) -> None:
        """Test validate_composition raises error for invalid input."""
        with pytest.raises(expected_error, match=error_msg):
            validate_composition(comp)


# ============================================================================
# Section 2: Integration Tests - Parameter Validation
# ============================================================================

BH_GO_PARAM_CASES = [
    ("niter", -1, "niter must be positive"),
    ("niter", 0, "niter must be positive"),
    ("niter", "invalid", "must be an integer"),
    ("niter_local_relaxation", 0, "niter_local_relaxation must be positive"),
    ("niter_local_relaxation", "invalid", "must be an integer"),
    ("dr", -1.0, "dr must be positive"),
    ("dr", 0.0, "dr must be positive"),
    ("dr", "invalid", "must be a real number"),
]


@pytest.mark.parametrize("param_name,invalid_value,error_match", BH_GO_PARAM_CASES)
def test_bh_go_parameter_validation(
    param_name: str,
    invalid_value: Any,
    error_match: str,
    tmp_path: Path,
    rng: Generator,
) -> None:
    """Test bh_go raises SCGOValidationError on invalid parameter values."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms.calc = EMT()
    with pytest.raises(SCGOValidationError, match=error_match):
        bh_go(
            atoms,
            output_dir=str(tmp_path),
            rng=rng,
            **{param_name: invalid_value},
        )


GA_GO_PARAM_CASES = [
    ("population_size", -1, "population_size must be positive"),
    ("population_size", 0, "population_size must be positive"),
    ("population_size", "invalid", "must be an integer"),
    ("niter_local_relaxation", 0, "niter_local_relaxation must be positive"),
    ("niter_local_relaxation", "invalid", "must be an integer"),
    ("batch_size", 0, "batch_size must be positive"),
    ("batch_size", "invalid", "must be an integer"),
    ("mutation_probability", 1.5, "mutation_probability must be between"),
]


@pytest.mark.parametrize("param_name,invalid_value,error_match", GA_GO_PARAM_CASES)
def test_ga_go_parameter_validation(
    param_name: str,
    invalid_value: Any,
    error_match: str,
    tmp_path: Path,
    rng: Generator,
) -> None:
    """Test ga_go raises on invalid parameter values."""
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
    """Test ga_go raises on invalid composition."""
    with pytest.raises(SCGOValidationError, match="composition"):
        ga_go(
            composition="invalid",  # type: ignore[arg-type]
            calculator=EMT(),
            output_dir=str(tmp_path),
            rng=rng,
            niter=1,
            population_size=20,
        )


class TestOptimizerUnexpectedKwargs:
    """Tests for unexpected kwargs on optimizer entry points."""

    def test_bh_go_rejects_unexpected_kwargs(self) -> None:
        """bh_go does not accept composition or calculator_for_global_optimization kwargs."""
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            bh_go(  # type: ignore[call-arg]
                composition=["Pt", "Pt"],
                calculator_for_global_optimization=EMT(),
            )


def test_ga_offspring_fraction_validation(tmp_path: Path, rng: Generator) -> None:
    """GA should validate `offspring_fraction` is (0, 1]."""
    calc = EMT()

    # Invalid: zero or negative
    with pytest.raises(SCGOValidationError, match="offspring_fraction"):
        ga_go(
            composition=["Pt", "Pt"],
            output_dir=str(tmp_path / "bad_off_0"),
            calculator=calc,
            rng=rng,
            niter=1,
            population_size=2,
            offspring_fraction=0.0,
            niter_local_relaxation=1,
        )

    # Invalid: > 1
    with pytest.raises(SCGOValidationError, match="offspring_fraction"):
        ga_go(
            composition=["Pt", "Pt"],
            output_dir=str(tmp_path / "bad_off_1"),
            calculator=calc,
            rng=rng,
            niter=1,
            population_size=2,
            offspring_fraction=1.1,
            niter_local_relaxation=1,
        )

    # TorchSim variant should also validate
    with pytest.raises(SCGOValidationError, match="offspring_fraction"):
        ga_go(
            composition=["Pt", "Pt"],
            output_dir=str(tmp_path / "bad_off_ts"),
            calculator=calc,
            rng=rng,
            niter=1,
            population_size=2,
            offspring_fraction=-0.2,
            niter_local_relaxation=1,
            relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
        )

    # Valid edge cases
    ga_go(
        composition=["Pt", "Pt"],
        output_dir=str(tmp_path / "ok_off"),
        calculator=calc,
        rng=rng,
        niter=1,
        population_size=2,
        offspring_fraction=1.0,
        niter_local_relaxation=1,
    )


class TestHelperFunctionValidationIntegration:
    """Tests for helper function parameter validation."""

    def test_auto_niter_none_raises(self) -> None:
        """Test auto_niter with None raises TypeError."""
        with pytest.raises(TypeError, match="object of type 'NoneType' has no len()"):
            auto_niter(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("comp", [["Pt", "Pt"], "string"])
    def test_auto_niter_valid(self, comp: Any) -> None:
        """Test auto_niter with valid inputs."""
        assert auto_niter(comp) > 0

    def test_auto_population_size_none_raises(self) -> None:
        """Test auto_population_size with None raises TypeError."""
        with pytest.raises(TypeError, match="object of type 'NoneType' has no len()"):
            auto_population_size(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("comp", [["Pt", "Pt"], "string"])
    def test_auto_population_size_valid(self, comp: Any) -> None:
        """Test auto_population_size with valid inputs."""
        assert auto_population_size(comp) > 0

    def test_perform_local_relaxation_invalid_calc(self, pt2_atoms: Atoms) -> None:
        """Test perform_local_relaxation with invalid calculator."""
        atoms = pt2_atoms.copy()
        with pytest.raises(AttributeError, match="get_forces"):
            perform_local_relaxation(
                atoms,
                calculator="invalid",  # type: ignore[arg-type]
                optimizer=LBFGS,
                fmax=0.01,
                steps=100,
            )


class TestEdgeCaseValidationIntegration:
    """Tests for edge case parameter validation."""

    def test_extreme_parameter_values(self, rng: Generator) -> None:
        """Test handling of extreme parameter values."""
        result = create_initial_cluster(["Pt", "Pt"], rng=rng)
        assert len(result) == 2

        result = create_initial_cluster(
            ["Pt", "Pt"], rng=rng, placement_radius_scaling=1.5, vacuum=2.0
        )
        assert len(result) == 2

    @pytest.mark.parametrize("invalid_param", ["1.0", "invalid"])
    def test_mixed_type_parameters(self, invalid_param: Any) -> None:
        """Test handling of mixed type parameters."""
        with pytest.raises(TypeError, match="not supported between instances of"):
            create_initial_cluster(
                ["Pt", "Pt"],
                rng=None,  # type: ignore[arg-type]
                placement_radius_scaling=invalid_param,
            )

    def test_none_parameters_raise(self) -> None:
        """Test handling of None parameters."""
        with pytest.raises(SCGOValidationError, match="cannot be None"):
            create_initial_cluster(
                None,  # type: ignore[arg-type]
                rng=None,  # type: ignore[arg-type]
            )

        with pytest.raises(
            TypeError, match="not supported between instances of 'NoneType' and 'int'"
        ):
            create_initial_cluster(
                ["Pt", "Pt"],
                rng=None,  # type: ignore[arg-type]
                placement_radius_scaling=None,  # type: ignore[arg-type]
            )


# ============================================================================
# Section 3: Initialization Parameter Validation
# ============================================================================

# Parametrized test cases for initialization parameters
INIT_PARAM_INVALID_CASES = [
    ("placement_radius_scaling", 0, "positive"),
    ("placement_radius_scaling", -1, "positive"),
    ("min_distance_factor", -0.1, "non-negative"),
    ("cell_side", 0, "positive"),
    ("vacuum", -1.0, "non-negative"),
]


@pytest.mark.parametrize("param_name,value,error_match", INIT_PARAM_INVALID_CASES)
class TestInitializationParameterValidationIntegration:
    """Tests for initialization parameter validation."""

    def test_invalid_init_params_raise(
        self, param_name: str, value: float, error_match: str, rng: Generator
    ) -> None:
        """Test initialization parameter validation."""
        if param_name == "cell_side":
            with pytest.raises(SCGOValidationError, match=error_match):
                random_spherical(["Pt", "Pt"], cell_side=value, rng=rng)
        else:
            kwargs: dict[str, Any] = {param_name: value}
            with pytest.raises(SCGOValidationError, match=error_match):
                create_initial_cluster(["Pt", "Pt"], **kwargs, rng=rng)


class TestInitializationCompositionValidation:
    """Tests for initialization composition validation."""

    def test_empty_composition_returns_empty_atoms(self, rng: Generator) -> None:
        """Test that empty composition returns an empty Atoms object."""
        result = create_initial_cluster([], rng=rng)
        assert len(result) == 0
        assert isinstance(result, Atoms)

    def test_composition_none_raises(self, rng: Generator) -> None:
        """Test composition = None."""
        with pytest.raises(SCGOValidationError, match="cannot be None"):
            create_initial_cluster(None, rng=rng)  # type: ignore[arg-type]

    def test_composition_not_list_raises(self, rng: Generator) -> None:
        """Test composition that is not list/tuple."""
        with pytest.raises(SCGOValidationError, match="must be a list or tuple"):
            create_initial_cluster("Pt", rng=rng)  # type: ignore[arg-type]

    def test_composition_non_string_elements_raises(self, rng: Generator) -> None:
        """Test composition with non-string elements."""
        with pytest.raises(SCGOValidationError, match="must contain only string"):
            create_initial_cluster([1, 2, 3], rng=rng)  # type: ignore[list-item]

    def test_unknown_mode_raises(self, rng: Generator) -> None:
        """Test unknown mode parameter."""
        with pytest.raises(SCGOValidationError, match="Unsupported mode"):
            create_initial_cluster(["Pt", "Pt"], mode="invalid_mode", rng=rng)

    def test_placement_error_message(self, rng: Generator) -> None:
        """Test that placement errors include diagnostic information."""
        comp = ["Pt"] * 20
        with pytest.raises(
            SCGOValidationError,
            match=r"(?i)(placement_radius_scaling|suggestions)",
        ):
            random_spherical(
                comp,
                cell_side=5.0,
                placement_radius_scaling=0.01,
                rng=rng,
            )


# ============================================================================
# Section 4: Cluster Structure Validation
# ============================================================================


class TestClusterStructureValidationUnit:
    """Unit tests for cluster structure validation."""

    TEST_CONNECTIVITY_FACTOR = 1.5

    @pytest.mark.parametrize("n_atoms", [0, 1])
    def test_empty_or_single_atom_valid(self, n_atoms: int, single_atom: Atoms) -> None:
        """Test that empty/single atom clusters are valid."""
        atoms = Atoms() if n_atoms == 0 else single_atom.copy()

        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True
        assert msg == ""

    def test_valid_cluster_passes(self, pt2_atoms: Atoms) -> None:
        """Test that a valid cluster passes validation."""
        atoms = pt2_atoms.copy()
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True
        assert msg == ""

    def test_clashing_atoms_detected(self) -> None:
        """Test that clashing atoms are detected."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is False
        assert "Atomic clashes detected" in msg
        assert "min_distance_factor=0.5" in msg

    def test_disconnected_cluster_detected(self) -> None:
        """Test that disconnected clusters are detected."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [20, 0, 0]])
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is False
        assert "Cluster is not connected" in msg
        assert f"connectivity_factor={self.TEST_CONNECTIVITY_FACTOR}" in msg

    def test_both_errors_reported(self) -> None:
        """Test validation when both clashes and disconnection occur."""
        atoms = Atoms(
            "Pt4",
            positions=[
                [0, 0, 0],
                [1.0, 0, 0],  # Clash
                [20, 0, 0],  # Disconnect
                [21, 0, 0],
            ],
        )
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is False
        assert "Atomic clashes detected" in msg
        assert "Cluster is not connected" in msg

    @pytest.mark.parametrize(
        "check_clashes,check_conn,should_be_valid",
        [(True, False, False), (False, True, True), (False, False, True)],
    )
    def test_selective_checks(
        self, check_clashes: bool, check_conn: bool, should_be_valid: bool
    ) -> None:
        """Test validation with selective checks enabled/disabled."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])

        is_valid, _ = validate_cluster_structure(
            atoms,
            0.5,
            self.TEST_CONNECTIVITY_FACTOR,
            check_clashes=check_clashes,
            check_connectivity=check_conn,
        )
        assert is_valid is should_be_valid

    @pytest.mark.parametrize(
        "min_dist,conn_fact,expected", [(0.8, 1.0, False), (0.3, 2.0, True)]
    )
    def test_different_parameters(
        self, min_dist: float, conn_fact: float, expected: bool
    ) -> None:
        """Test validation with different parameter values."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.0, 0, 0]])
        is_valid, _ = validate_cluster_structure(atoms, min_dist, conn_fact)
        assert is_valid is expected

    def test_error_message_format(self) -> None:
        """Test that error messages contain expected information."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )

        assert is_valid is False
        assert "Validation failed for Pt2 cluster (2 atoms):" in msg
        assert "Pt(0)-Pt(1):" in msg

    def test_large_cluster_performance(self) -> None:
        """Test validation on large clusters."""
        atoms = bulk("Pt", "fcc", a=4.0).repeat((3, 3, 3))
        atoms.center()

        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )

        assert is_valid is True
        assert msg == ""

    def test_mixed_elements_valid(self) -> None:
        """Test validation with mixed element types."""
        atoms = Atoms(
            "PtAu",
            positions=[[0, 0, 0], [2.8, 0, 0]],
        )

        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True
        assert msg == ""


class TestValidationIntegrationFinal:
    """Tests for validation integration with entry points."""

    TEST_CONNECTIVITY_FACTOR = 1.5

    def test_create_initial_cluster_validation(self, rng: Generator) -> None:
        """Test that create_initial_cluster returns a structurally valid cluster."""
        atoms = create_initial_cluster(
            composition=["Pt", "Pt"],
            rng=rng,
            mode="random_spherical",
            min_distance_factor=0.5,
            connectivity_factor=self.TEST_CONNECTIVITY_FACTOR,
        )
        assert len(atoms) == 2
        assert atoms.get_chemical_formula() == "Pt2"
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True, msg

    def test_random_spherical_validation(self, rng: Generator) -> None:
        """Test that random_spherical returns a structurally valid cluster."""
        atoms = random_spherical(
            composition=["Pt", "Pt"],
            cell_side=10.0,
            rng=rng,
            min_distance_factor=0.5,
            connectivity_factor=self.TEST_CONNECTIVITY_FACTOR,
        )
        assert len(atoms) == 2
        assert atoms.get_chemical_formula() == "Pt2"
        is_valid, msg = validate_cluster_structure(
            atoms, 0.5, self.TEST_CONNECTIVITY_FACTOR
        )
        assert is_valid is True, msg
