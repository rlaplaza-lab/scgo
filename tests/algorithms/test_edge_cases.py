"""Edge case tests for SCGO global optimization.

These tests cover boundary conditions and extreme parameters to ensure robust behavior.
"""

import numpy as np
import pytest
from ase.calculators.emt import EMT

import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod
from scgo.algorithms import ga_go
from scgo.algorithms.basinhopping_go import bh_go
from scgo.constants import PENALTY_ENERGY
from scgo.initialization import create_initial_cluster
from tests.helpers import assert_minima_structurally_valid


@pytest.mark.slow
@pytest.mark.parametrize(
    ("temperature", "expect_accepted"),
    [(0.0, False), (100.0, True)],
    ids=["zero_temp_rejects_uphill", "high_temp_accepts_uphill"],
)
def test_bh_temperature_uphill_acceptance(
    tmp_path, rng, monkeypatch, temperature: float, expect_accepted: bool
) -> None:
    """BH rejects forced uphill moves at T=0 and accepts them at high T."""
    from scgo.algorithms import basinhopping_go as bh_mod

    comp = ["Pt", "Pt"]
    atoms = create_initial_cluster(comp, rng=rng)
    atoms.calc = EMT()
    calls = {"n": 0}
    real_relax = bh_mod.perform_local_relaxation

    def _uphill_relax(a, *args, **kwargs):
        calls["n"] += 1
        e = real_relax(a, *args, **kwargs)
        return e if calls["n"] == 1 else e + 1.0

    monkeypatch.setattr(bh_mod, "perform_local_relaxation", _uphill_relax)
    timings: list[dict] = []
    minima = bh_go(
        atoms=atoms,
        output_dir=str(tmp_path / f"bh_temp_{temperature}"),
        niter=4,
        temperature=temperature,
        dr=0.2,
        niter_local_relaxation=2,
        timing_collector=timings,
        rng=rng,
    )

    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=len(comp))
    accepted = timings[-1]["counters"]["accepted"]
    assert (accepted >= 1) is expect_accepted
    energies = [float(e) for e, _a in minima]
    assert energies == sorted(energies)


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
