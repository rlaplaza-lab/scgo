"""Tests for BH and GA optimizer parameter validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from numpy.random import Generator

import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod
from scgo.algorithms import ga_go
from scgo.algorithms.basinhopping_go import bh_go
from scgo.exceptions import SCGOValidationError
from tests.helpers import MockRelaxer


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


@pytest.mark.parametrize(
    ("floor", "ceiling", "error_match"),
    [
        (0, 15, "ga_retry_floor_multiplier"),
        (6, 4, "ga_retry_ceiling_multiplier"),
    ],
)
def test_ga_go_rejects_invalid_retry_multipliers_before_db_setup(
    tmp_path: Path,
    rng: Generator,
    monkeypatch: pytest.MonkeyPatch,
    floor: int,
    ceiling: int,
    error_match: str,
) -> None:
    """Invalid retry multipliers fail validation before DB setup or population init."""

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(
            "setup_database should not be called on invalid retry args"
        )

    monkeypatch.setattr(ga_mod, "setup_database", _forbid)
    with pytest.raises(SCGOValidationError, match=error_match):
        ga_go(
            composition=["Pt", "Pt"],
            output_dir=str(tmp_path / "run"),
            calculator=EMT(),
            rng=rng,
            niter=1,
            population_size=2,
            niter_local_relaxation=1,
            ga_retry_floor_multiplier=floor,
            ga_retry_ceiling_multiplier=ceiling,
        )
    assert list(tmp_path.iterdir()) == []
