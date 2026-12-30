"""Unit tests for fitness strategy implementations."""

import numpy as np
import pytest
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.utils.comparators import PureInteratomicDistanceComparator
from scgo.utils.diversity_scorer import DiversityScorer
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    calculate_fitness,
    get_fitness_from_atoms,
    resolve_fitness_strategy,
    set_fitness_in_atoms,
    validate_fitness_strategy,
)


def test_fitness_strategy_enum_and_validation():
    """Enum members, valid strategies, and invalid strategy rejections."""
    assert len(FitnessStrategy) == 3
    for strategy in ("low_energy", "high_energy", "diversity"):
        assert FitnessStrategy(strategy) == strategy
        validate_fitness_strategy(strategy)
    for bad in ("invalid_strategy", "energy", ""):
        with pytest.raises(SCGOValidationError, match="must be one of"):
            validate_fitness_strategy(bad)


def test_resolve_fitness_strategy_inheritance_and_none():
    assert resolve_fitness_strategy(None, inherit_from="high_energy") == "high_energy"
    assert (
        resolve_fitness_strategy("diversity", inherit_from="low_energy") == "diversity"
    )
    with pytest.raises(SCGOValidationError, match="cannot be None"):
        resolve_fitness_strategy(None, allow_none=False)


def test_calculate_fitness_energy_and_enum():
    """low_energy (-E), high_energy (+E), enum parity, and penalty/NaN guards."""
    from scgo.constants import PENALTY_ENERGY

    atoms = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert calculate_fitness(2.5, atoms, "low_energy") == pytest.approx(-2.5)
    assert calculate_fitness(2.5, atoms, FitnessStrategy.LOW_ENERGY) == pytest.approx(
        -2.5
    )
    assert calculate_fitness(2.5, atoms, "high_energy") == pytest.approx(2.5)
    for bad_e in (PENALTY_ENERGY, float("nan")):
        assert calculate_fitness(bad_e, atoms, "high_energy") == pytest.approx(
            -PENALTY_ENERGY
        )


def test_calculate_fitness_diversity_paths():
    """Diversity fitness: missing scorer, empty references, and populated references."""
    atoms1 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0]])
    atoms2 = Atoms("Pt3", positions=[[0, 0, 0], [3, 0, 0], [0, 3, 0]])
    cand = Atoms("Pt3", positions=[[0, 0, 0], [4, 0, 0], [0, 4, 0]])
    cmp = PureInteratomicDistanceComparator()

    with pytest.raises(SCGOValidationError, match="requires a diversity_scorer"):
        calculate_fitness(1.0, cand, "diversity")

    assert calculate_fitness(
        1.0, cand, "diversity", diversity_scorer=DiversityScorer([], cmp)
    ) == pytest.approx(0.0, abs=1e-8)

    scorer = DiversityScorer([atoms1, atoms2], cmp)
    fitness = calculate_fitness(1.0, cand, "diversity", diversity_scorer=scorer)
    assert np.isfinite(fitness) and fitness > 0.0
    assert fitness == pytest.approx(scorer.score(cand), abs=1e-12)


def test_get_set_fitness_in_atoms():
    """Storing, retrieving, and DB-tag fallback for fitness metadata."""
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert get_fitness_from_atoms(atoms, default=-999) == -999
    set_fitness_in_atoms(atoms, 42.5, "low_energy")
    assert get_fitness_from_atoms(atoms) == pytest.approx(42.5)
    assert atoms.info["fitness_strategy"] == "low_energy"
    assert atoms.info["key_value_pairs"]["fitness"] == pytest.approx(42.5)
    assert atoms.info["key_value_pairs"]["fitness_strategy"] == "low_energy"

    atoms2 = Atoms("Pt2", positions=[[0, 0, 0], [1, 0, 0]])
    assert get_fitness_from_atoms(atoms2) is None
    assert get_fitness_from_atoms(atoms2, default=0.0) == pytest.approx(0.0, abs=1e-8)
    set_tags(atoms2, fitness=-1.25, fitness_strategy="low_energy")
    assert get_fitness_from_atoms(atoms2) == pytest.approx(-1.25)


def test_fitness_storage_persistence():
    """Test that fitness values persist through Atoms operations."""
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    set_fitness_in_atoms(atoms, 10.5, "high_energy")

    # Copy should preserve fitness
    atoms_copy = atoms.copy()
    assert get_fitness_from_atoms(atoms_copy) == pytest.approx(10.5)
    assert atoms_copy.info["fitness_strategy"] == "high_energy"


def test_get_fitness_from_atoms_handles_none_in_info():
    """Explicit None in atoms.info['fitness'] falls back to tags or default."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [1, 0, 0]])
    atoms.info["fitness"] = None
    assert get_fitness_from_atoms(atoms, default=-5.0) == pytest.approx(-5.0)

    set_tags(atoms, fitness=3.25)
    assert get_fitness_from_atoms(atoms, default=-5.0) == pytest.approx(3.25)


@pytest.mark.parametrize("bad_strategy", [None, 123, 3.14])
def test_calculate_fitness_rejects_non_string_strategy(bad_strategy):
    """Non-string invalid strategies raise SCGOValidationError, not AssertionError."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    with pytest.raises(SCGOValidationError, match="must be one of"):
        calculate_fitness(-1.0, atoms, bad_strategy)
