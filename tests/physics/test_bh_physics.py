"""Basin-hopping physics tests (Metropolis acceptance, energy lowering)."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.optimize import LBFGS

from scgo.algorithms.basinhopping_go import bh_go
from scgo.utils.helpers import perform_local_relaxation
from tests.constants import EMT_PT2_BOND_ANG
from tests.helpers import assert_minima_structurally_valid


@pytest.mark.slow
def test_bh_temperature_zero_rejects_uphill(tmp_path, rng) -> None:
    """At T=0, uphill trials are rejected and never replace the current basin."""
    # Bonded dimer relaxed to its EMT equilibrium so perturbations are uphill.
    atoms = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [EMT_PT2_BOND_ANG, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.center()
    atoms.calc = EMT()
    perform_local_relaxation(atoms, EMT(), LBFGS, fmax=1e-4, steps=50)
    reference_energy = float(atoms.get_potential_energy())

    timings: list[dict] = []
    minima = bh_go(
        atoms=atoms,
        output_dir=str(tmp_path / "bh_zero"),
        niter=5,
        temperature=0.0,
        dr=0.4,
        niter_local_relaxation=1,
        timing_collector=timings,
        rng=rng,
    )
    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=2)
    best_energy = min(float(e) for e, _a in minima)
    assert best_energy <= reference_energy + 1e-5
    # Starting from the converged dimer minimum with 1-step relaxations, every
    # valid displaced trial is uphill and must be rejected at T=0.
    assert timings and timings[-1]["counters"]["accepted"] == 0


@pytest.mark.slow
def test_bh_finds_lower_energy_than_initial(tmp_path, rng) -> None:
    """Starting from a linear Pt3 chain, BH escapes to the lower-energy triangle."""
    atoms = Atoms(
        "Pt3",
        positions=[
            [0.0, 0.0, 0.0],
            [EMT_PT2_BOND_ANG, 0.0, 0.0],
            [2.0 * EMT_PT2_BOND_ANG, 0.0, 0.0],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.center()
    atoms.calc = EMT()
    initial_energy = float(atoms.get_potential_energy())

    trial = atoms.copy()
    trial.calc = EMT()
    minima = bh_go(
        atoms=trial,
        output_dir=str(tmp_path / "bh_pt3"),
        niter=10,
        temperature=0.05,
        dr=0.4,
        niter_local_relaxation=25,
        rng=rng,
    )
    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=3)
    finite_energies = [float(e) for e, _a in minima if float(e) < 1e5]
    assert finite_energies, "BH returned only penalty-energy structures"
    best_energy = min(finite_energies)
    assert best_energy < initial_energy - 0.2
