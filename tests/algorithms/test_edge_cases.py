"""Edge case tests for SCGO global optimization.

These tests cover boundary conditions, degenerate geometries, extreme parameters,
and failure modes to ensure robust behavior.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import LBFGS

import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod
from scgo.algorithms import ga_go
from scgo.algorithms.basinhopping_go import bh_go
from scgo.constants import PENALTY_ENERGY
from scgo.initialization import create_initial_cluster
from scgo.metadata.atoms import get_tag
from scgo.utils.helpers import perform_local_relaxation
from tests.helpers import assert_minima_structurally_valid


class MockFailingOptimizer:
    """Mock optimizer that always fails to converge."""

    def __init__(self, atoms, **kwargs):
        self.atoms = atoms
        self.steps = 0

    def run(self, fmax=None, steps=None):
        # Simulate failure by raising an exception
        raise RuntimeError("Mock optimizer failure")


def test_single_atom_optimization():
    """Test optimization of single atom (zero forces, position unchanged)."""
    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    atoms.calc = EMT()
    init_pos = atoms.get_positions().copy()

    energy = perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.01, steps=10)

    assert np.isfinite(energy)
    np.testing.assert_allclose(atoms.get_positions(), init_pos, atol=1e-12)
    assert get_tag(atoms, "raw_score", default=None) == pytest.approx(-energy)


def test_linear_cluster_geometry():
    """Test optimization of linear cluster (degenerate geometry)."""
    # Create a linear Pt3 cluster
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2.5], [0, 0, 5.0]])
    atoms.calc = EMT()
    initial_energy = float(atoms.get_potential_energy())

    # Should still be able to optimize despite linear geometry
    energy = perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.1, steps=20)

    assert np.isfinite(energy)
    assert energy <= initial_energy + 1e-6
    # Check that positions changed (optimization occurred) and stay physical
    final_positions = atoms.get_positions()
    assert np.all(np.isfinite(final_positions))
    assert not np.allclose(final_positions, [[0, 0, 0], [0, 0, 2.5], [0, 0, 5.0]])
    dists = atoms.get_all_distances()
    assert float(np.min(dists[dists > 0])) > 1.5


def test_planar_cluster_geometry(pt3_atoms):
    """Test optimization of planar cluster (degenerate geometry)."""
    # Use fixture Pt3 cluster (already has correct positions)
    atoms = pt3_atoms.copy()
    atoms.calc = EMT()
    initial_energy = float(atoms.get_potential_energy())

    # Should still be able to optimize despite planar geometry
    energy = perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.1, steps=20)

    assert np.isfinite(energy)
    assert energy < 1e5
    assert energy <= initial_energy + 1e-6
    assert np.all(np.isfinite(atoms.get_positions()))


def test_convergence_failure_handling():
    """Test handling of convergence failures in local relaxation."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 1.0]])
    atoms.calc = EMT()

    # Use failing optimizer
    energy = perform_local_relaxation(
        atoms,
        EMT(),
        MockFailingOptimizer,
        fmax=0.01,
        steps=10,
    )

    # Should assign penalty energy
    assert energy == pytest.approx(PENALTY_ENERGY)
    assert get_tag(atoms, "raw_score", default=None) == pytest.approx(-PENALTY_ENERGY)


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


def test_very_close_atoms():
    """Test optimization with atoms initially very close together."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 0.1]])  # Very close
    atoms.calc = EMT()

    energy = perform_local_relaxation(atoms, EMT(), LBFGS, fmax=0.1, steps=20)

    assert np.isfinite(energy)
    assert energy < 1e5
    final_dist = float(np.linalg.norm(atoms.positions[1] - atoms.positions[0]))
    assert final_dist > 1.5
