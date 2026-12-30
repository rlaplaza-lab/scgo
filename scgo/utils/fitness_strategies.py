"""Fitness strategy implementations for global optimization.

This module provides different fitness calculation strategies for global
optimization, enabling optimization objectives beyond simple energy minimization.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import TYPE_CHECKING, assert_never

from ase import Atoms

from scgo.constants import PENALTY_ENERGY, is_penalty_energy
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.utils.validation import validate_in_choices

if TYPE_CHECKING:
    from scgo.utils.diversity_scorer import DiversityScorer


class FitnessStrategy(StrEnum):
    """Available fitness strategies for global optimization."""

    LOW_ENERGY = "low_energy"
    HIGH_ENERGY = "high_energy"
    DIVERSITY = "diversity"


def validate_fitness_strategy(strategy: object) -> None:
    """Validate fitness strategy parameter.

    Args:
        strategy: Fitness strategy name to validate.

    Raises:
        SCGOValidationError: If strategy is not a valid choice.
    """
    valid_strategies = [s.value for s in FitnessStrategy]
    validate_in_choices("fitness_strategy", strategy, valid_strategies)


_UNRESOLVED_FITNESS_STRATEGY_MSG = (
    "fitness_strategy cannot be None. "
    "Resolve preset inheritance with prepare_algorithm_kwargs() or "
    "resolve_fitness_strategy()."
)


def resolve_fitness_strategy(
    strategy: str | None,
    *,
    inherit_from: str = "low_energy",
    allow_none: bool = True,
) -> FitnessStrategy:
    """Resolve fitness strategy, honoring preset None = inherit semantics."""
    if strategy is None:
        if allow_none:
            validate_fitness_strategy(inherit_from)
            return FitnessStrategy(inherit_from)
        raise SCGOValidationError(_UNRESOLVED_FITNESS_STRATEGY_MSG)
    validate_fitness_strategy(strategy)
    return FitnessStrategy(strategy)


def calculate_fitness(
    energy: float,
    atoms: Atoms,
    strategy: str | FitnessStrategy,
    diversity_scorer: DiversityScorer | None = None,
) -> float:
    """Return fitness for strategy: low_energy=>-energy, high_energy=>energy, diversity=>diversity_scorer.score(atoms) (requires diversity_scorer)."""
    if not isinstance(strategy, FitnessStrategy):
        validate_fitness_strategy(strategy)
        strategy = FitnessStrategy(strategy)

    if strategy == FitnessStrategy.LOW_ENERGY:
        if not math.isfinite(energy):
            return -PENALTY_ENERGY
        return -energy

    if strategy == FitnessStrategy.HIGH_ENERGY:
        if is_penalty_energy(energy):
            return -PENALTY_ENERGY
        return energy

    if strategy == FitnessStrategy.DIVERSITY:
        if diversity_scorer is None:
            raise SCGOValidationError(
                "diversity fitness strategy requires a diversity_scorer"
            )
        if is_penalty_energy(energy):
            return -PENALTY_ENERGY

        score_fn = getattr(diversity_scorer, "score_or_none", None)
        if callable(score_fn):
            val = score_fn(atoms)
            return -PENALTY_ENERGY if val is None else float(val)
        return float(diversity_scorer.score(atoms))

    assert_never(strategy)


def get_fitness_from_atoms(atoms: Atoms, default: float | None = None) -> float | None:
    """Return fitness from ``atoms.info``, else the persisted ``fitness`` tag."""
    val = atoms.info.get("fitness")
    if val is not None:
        return float(val)
    tagged = get_tag(atoms, "fitness", default=None)
    if tagged is not None:
        return float(tagged)
    return default


def set_fitness_in_atoms(atoms: Atoms, fitness: float, strategy: str) -> None:
    """Store fitness in ``atoms.info`` and structure tags (ASE DB round-trip)."""
    atoms.info["fitness"] = fitness
    atoms.info["fitness_strategy"] = strategy
    set_tags(atoms, fitness=fitness, fitness_strategy=strategy)
