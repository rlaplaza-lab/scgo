"""Edge case tests for SCGO global optimization.

These tests cover boundary conditions and extreme parameters to ensure robust behavior.
"""

import numpy as np
import pytest
from ase.calculators.emt import EMT

import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod
from scgo.algorithms import ga_go
from scgo.constants import PENALTY_ENERGY
from tests.helpers import assert_minima_structurally_valid


def _count_mutation_draws(monkeypatch) -> dict[str, int]:
    """Count ``draw_successful_mutation`` calls. Adaptive mode would ignore the knob."""
    calls = {"n": 0}
    real = ga_mod.draw_successful_mutation

    def _counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(ga_mod, "draw_successful_mutation", _counting)
    return calls


@pytest.mark.slow
@pytest.mark.parametrize(
    ("mutation_probability", "expect_draws"),
    [(0.0, False), (1.0, True)],
    ids=["no_mutations", "always_mutate"],
)
def test_ga_mutation_probability_extremes(
    tmp_path, rng, monkeypatch, mutation_probability: float, expect_draws: bool
) -> None:
    """Test GA mutation_probability extremes: 0 (never) and 1 (always)."""
    comp = ["Pt", "Pt", "Pt"]
    draws = _count_mutation_draws(monkeypatch)

    minima = ga_go(
        composition=comp,
        output_dir=str(tmp_path / f"ga_mut_{int(mutation_probability)}"),
        calculator=EMT(),
        niter=2,
        population_size=4,
        mutation_probability=mutation_probability,
        use_adaptive_mutations=False,
        niter_local_relaxation=2,
        rng=rng,
    )

    assert_minima_structurally_valid(minima, expected_n_atoms=len(comp))
    assert (draws["n"] >= 1) is expect_draws


@pytest.mark.slow
def test_ga_minimum_population_size(tmp_path, rng):
    """Test Genetic Algorithm with population_size = 2 (minimum viable)."""
    comp = ["Pt", "Pt"]
    calc = EMT()

    # Minimum population size should still work
    minima = ga_go(
        composition=comp,
        output_dir=str(tmp_path / "ga_min_pop"),
        calculator=calc,
        niter=2,
        population_size=2,  # Minimum viable
        niter_local_relaxation=2,
        rng=rng,
    )

    assert isinstance(minima, list) and len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=len(comp))
    energies = [float(e) for e, _a in minima]
    assert all(np.isfinite(e) and e < PENALTY_ENERGY for e in energies)
    assert energies == sorted(energies)
