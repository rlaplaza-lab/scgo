"""Tests for reproducibility of optimization algorithms.

This module verifies that optimization algorithms produce identical results
when run with the same random seed, ensuring deterministic behavior.
"""

import numpy as np
import pytest
from ase.calculators.emt import EMT
from ase.optimize import FIRE, LBFGS
from ase_ga.offspring_creator import OperationSelector

from scgo.algorithms import ga_go
from scgo.algorithms.basinhopping_go import bh_go
from scgo.algorithms.ga_common import (
    apply_adaptive_operator_params,
    apply_unary_exploration,
    compute_mutation_weights,
)
from scgo.database import close_data_connection
from scgo.exceptions import SCGOValidationError
from scgo.initialization import create_initial_cluster
from scgo.param_presets import get_testing_params
from scgo.runner_api import build_one_element_compositions
from scgo.runner_go import _run_go_campaign_compositions
from scgo.utils.run_helpers import prepare_algorithm_kwargs
from tests.constants import REPRODUCIBILITY_ATOL, REPRODUCIBILITY_RTOL
from tests.helpers import (
    MockRelaxer,
    assert_batch_init_reproducible,
    assert_minima_structurally_valid,
    compare_minima_lists,
    create_paired_rngs,
    isolated_workflow_cwd,
    run_algorithm_reproducibility_test,
    seeded_globals,
)


@pytest.mark.parametrize(
    "algorithm,seed,kwargs",
    [
        (
            bh_go,
            123,
            {
                "optimizer": LBFGS,
                "temperature": 0.01,
                "fmax": 0.2,
                "niter": 3,
                "niter_local_relaxation": 8,
                "dr": 0.2,
                "move_fraction": 0.5,
            },
        ),
        pytest.param(
            ga_go,
            456,
            {
                "population_size": 4,
                "niter": 2,
                "niter_local_relaxation": 10,
                "optimizer": LBFGS,
                "fmax": 0.2,
                "vacuum": 5.0,
                "energy_tolerance": 0.1,
                "n_jobs_population_init": 1,
                "n_jobs_offspring": 1,
                "use_adaptive_mutations": False,
                "mutation_probability": 0.2,
            },
        ),
    ],
)
@pytest.mark.slow
@pytest.mark.reproducibility
def test_algorithm_reproducibility(tmp_path, algorithm, seed, kwargs):
    comp = ["Pt", "Pt", "Pt"]

    minima1, minima2 = run_algorithm_reproducibility_test(
        algorithm,
        comp,
        seed,
        tmp_path,
        kwargs,
    )

    assert compare_minima_lists(
        minima1, minima2, rtol=REPRODUCIBILITY_RTOL, atol=REPRODUCIBILITY_ATOL
    )


def test_rng_in_params_raises_error(tmp_path, rng):
    """Verify that putting 'rng' in optimizer_params raises clear error."""
    element = "Pt"
    n_atoms = 3  # Use a small cluster for quick testing
    test_seed = 123

    # Add a dummy rng to the optimizer_params
    params = get_testing_params()
    params["calculator"] = "EMT"  # Use EMT for speed
    params["validate_with_hessian"] = False  # Skip validation for speed

    # This should now raise an error (before any I/O)
    params["optimizer_params"]["bh"]["rng"] = rng

    with pytest.raises(SCGOValidationError, match=r'"rng" should not be in params'):
        _run_go_campaign_compositions(
            build_one_element_compositions(element, n_atoms, n_atoms),
            "gas_cluster",
            params=params,
            seed=test_seed,
            output_dir=str(tmp_path / "campaign"),
        )


def test_ga_mutation_operators_child_rngs_reproducible():
    """Ensure mutation operators receive child RNGs derived deterministically from parent."""
    from ase import Atoms
    from ase_ga.utilities import closest_distances_generator, get_all_atom_types

    from scgo.algorithms.ga_common import create_mutation_operators

    composition = ["Pt", "Pt", "Pt"]
    n_to_optimize = 3
    atoms = Atoms("Pt3")
    all_atom_types = get_all_atom_types(
        atoms, list({int(z) for z in atoms.get_atomic_numbers()})
    )
    blmin = closest_distances_generator(all_atom_types, ratio_of_covalent_radii=0.7)

    parent_seed = 98765
    parent1, parent2 = create_paired_rngs(parent_seed)
    ops1, map1 = create_mutation_operators(
        composition=composition,
        n_to_optimize=n_to_optimize,
        blmin=blmin,
        rng=parent1,
    )
    assert "anisotropic_rattle" in map1

    # Compare a stable operator; factory list grows over time.
    rattle_idx = map1["rattle"]
    draws1 = ops1[rattle_idx].rng.integers(0, 2**31 - 1, size=5).tolist()

    # Repeat with a freshly seeded parent RNG
    ops2, map2 = create_mutation_operators(
        composition=composition,
        n_to_optimize=n_to_optimize,
        blmin=blmin,
        rng=parent2,
    )
    assert "anisotropic_rattle" in map2
    rattle_idx2 = map2["rattle"]
    draws2 = ops2[rattle_idx2].rng.integers(0, 2**31 - 1, size=5).tolist()

    assert draws1 == draws2, "Child RNGs derived from parent RNG should be reproducible"


@pytest.mark.reproducibility
@pytest.mark.requires_multicore
@pytest.mark.parametrize(
    "n_structures,n_atoms,seed,n_jobs_multi",
    [(8, 5, 24680, -2), (2, 3, 789, 2)],
)
def test_initialization_batch_reproducible_single_vs_multi_cpu(
    n_structures, n_atoms, seed, n_jobs_multi
):
    """Batch initialization must be identical for n_jobs=1 vs parallel workers."""
    assert_batch_init_reproducible(
        composition=["Pt"] * n_atoms,
        n_structures=n_structures,
        seed=seed,
        n_jobs_multi=n_jobs_multi,
    )


@pytest.mark.reproducibility
@pytest.mark.requires_multicore
def test_torchsim_ga_reproducible_single_vs_multi_cpu_init_and_genetic(tmp_path):
    """TorchSim GA must match for serial vs parallel population init (serial offspring)."""
    composition = ["Pt"] * 3
    seed = 97531
    kwargs = {
        "composition": composition,
        "calculator": EMT(),
        "relaxer": MockRelaxer(max_steps=1),
        "niter": 1,
        "population_size": 3,
        "offspring_fraction": 0.34,
        "niter_local_relaxation": 1,
        "batch_size": None,
        "verbosity": 0,
        "previous_search_glob": ".__scgo_no_prior_runs__/**/*.db",
        "use_adaptive_mutations": False,
        "mutation_probability": 0.2,
    }

    with seeded_globals(seed), isolated_workflow_cwd(tmp_path / "torchsim_single_cpu"):
        minima_single = ga_go(
            output_dir=str(tmp_path / "torchsim_single_cpu"),
            rng=np.random.default_rng(seed),
            n_jobs_population_init=1,
            n_jobs_offspring=1,
            **kwargs,
        )

    with (
        seeded_globals(seed + 9999),
        isolated_workflow_cwd(tmp_path / "torchsim_multi_cpu"),
    ):
        minima_multi = ga_go(
            output_dir=str(tmp_path / "torchsim_multi_cpu"),
            rng=np.random.default_rng(seed),
            n_jobs_population_init=-2,
            n_jobs_offspring=1,
            **kwargs,
        )

    assert compare_minima_lists(minima_single, minima_multi)


def test_apply_unary_exploration_requires_explicit_rng():
    """apply_unary_exploration must require an explicit RNG argument."""
    from ase import Atoms

    class _StubOp:
        def mutate_few_atom_kick(self, atoms):
            return atoms

    ops = [_StubOp()]
    name_map = {"rattle": 0}
    with pytest.raises(
        TypeError, match="missing 1 required positional argument: 'rng'"
    ):
        apply_unary_exploration(ops, name_map, Atoms("Pt2"))  # type: ignore[call-arg]


def test_mutation_selector_operator_selection_reproducible():
    """OperationSelector built with compute_mutation_weights uses passed RNG deterministically."""
    from scgo.utils.rng_helpers import offspring_rng_triple

    class _StubOp:
        def __init__(self, name):
            self.name = name

        def mutate(self, atoms):
            return atoms

    ops = [_StubOp("a"), _StubOp("b"), _StubOp("c")]
    name_map = {"a": 0, "b": 1, "c": 2}
    adaptive = {
        "operator_weights": {"a": 0.2, "b": 0.3, "c": 0.5},
        "rattle_strength": 0.5,
        "rattle_prop": 0.5,
    }
    task_seed = 424242
    _, _, decision_rng = offspring_rng_triple(task_seed)
    apply_adaptive_operator_params(ops, name_map, adaptive)
    weights = compute_mutation_weights(ops, name_map, adaptive)
    selector = OperationSelector(weights, ops, rng=decision_rng)
    indices = [selector.__get_index__() for _ in range(8)]
    _, _, decision_rng_repeat = offspring_rng_triple(task_seed)
    selector_repeat = OperationSelector(
        compute_mutation_weights(ops, name_map, adaptive),
        ops,
        rng=decision_rng_repeat,
    )
    indices_repeat = [selector_repeat.__get_index__() for _ in range(8)]
    assert indices == indices_repeat
    assert len(set(indices)) > 1, "Expected multiple operators to be selected"


@pytest.mark.slow
def test_bh_go_smoke(tmp_path, rng):
    """Test bh_go returns structurally valid, energetically bounded minima."""
    comp = ["Pt", "Pt", "Pt"]
    atoms = create_initial_cluster(comp, rng=rng)
    atoms.calc = EMT()
    # Capture the starting-cluster energy before the optimizer mutates `atoms`.
    e0 = atoms.get_potential_energy()
    params = get_testing_params()
    optimizer_kwargs = prepare_algorithm_kwargs(
        algo_params=params["optimizer_params"]["bh"],
        params=params,
        composition=comp,
        chosen_go="bh",
        system_type="gas_cluster",
    )
    optimizer_kwargs["optimizer"] = FIRE

    minima = bh_go(
        atoms,
        output_dir=str(tmp_path),
        # Fixed tiny budget: this is a smoke, not an auto_niter budget test.
        niter=2,
        **{k: v for k, v in optimizer_kwargs.items() if k not in ["niter"]},
        rng=rng,
    )

    assert isinstance(minima, list)
    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=len(comp))
    # Optimization must not raise the energy above the starting cluster.
    assert min(e for e, _ in minima) <= e0 + 1e-6


def test_bh_go_single_iteration(tmp_path, rng):
    """bh_go with one iteration returns the relaxed starting structure."""
    atoms = create_initial_cluster(["Pt"], rng=rng)
    atoms.calc = EMT()
    e0 = atoms.get_potential_energy()
    minima = bh_go(atoms, output_dir=str(tmp_path), niter=1, rng=rng)
    assert isinstance(minima, list)
    assert minima, "BH did not return any minima"
    assert_minima_structurally_valid(minima, expected_n_atoms=1)
    # Relaxation must not raise the energy above the starting cluster.
    assert min(e for e, _ in minima) <= e0 + 1e-6


def test_ga_go_single_iteration(tmp_path, rng):
    """ga_go with one iteration returns a relaxed population."""
    comp = ["Pt"]
    calc = EMT()
    minima = ga_go(
        comp,
        output_dir=str(tmp_path),
        calculator=calc,
        niter=1,
        population_size=2,
        niter_local_relaxation=2,
        rng=rng,
    )
    assert isinstance(minima, list)
    assert len(minima) > 0  # Should contain the relaxed initial population
    assert_minima_structurally_valid(minima, expected_n_atoms=len(comp))


def test_rng_state_consistency_across_functions(rng):
    """Test that RNG state is consistent across different function calls."""

    # Generate some numbers
    numbers1 = [rng.integers(0, 1000) for _ in range(5)]

    # Use RNG in different contexts
    comp = ["Pt", "Pt"]
    atoms1 = create_initial_cluster(comp, rng=rng)

    # Generate more numbers
    numbers2 = [rng.integers(0, 1000) for _ in range(5)]

    # Use RNG again
    atoms2 = create_initial_cluster(comp, rng=rng)

    # Generate final numbers
    numbers3 = [rng.integers(0, 1000) for _ in range(5)]

    # All sequences should be different (RNG state advances)
    assert numbers1 != numbers2
    assert numbers2 != numbers3
    assert numbers1 != numbers3

    # Atoms should be different (different random initializations)
    assert not np.allclose(atoms1.get_positions(), atoms2.get_positions())


@pytest.mark.reproducibility
def test_rng_reproducibility_with_same_seed():
    """Test that same seed produces same results across multiple runs."""
    seed = 11111
    comp = ["Pt", "Pt", "Pt"]

    # Run 1
    rng1, _ = create_paired_rngs(seed)
    atoms1 = create_initial_cluster(comp, rng=rng1)

    # Run 2
    _, rng2 = create_paired_rngs(seed)
    atoms2 = create_initial_cluster(comp, rng=rng2)

    # Results should be identical
    assert np.allclose(
        atoms1.get_positions(), atoms2.get_positions(), rtol=1e-12, atol=1e-12
    )
    assert atoms1.get_chemical_symbols() == atoms2.get_chemical_symbols()


@pytest.mark.parametrize("seed1,seed2", [(11111, 22222)])
def test_rng_different_seeds_different_results(seed1, seed2):
    """Test that different seeds produce different results."""
    comp = ["Pt", "Pt", "Pt"]

    # Run with seed 1
    rng1, _ = create_paired_rngs(seed1)
    atoms1 = create_initial_cluster(comp, rng=rng1)

    # Run with seed 2
    _, rng2 = create_paired_rngs(seed2)
    atoms2 = create_initial_cluster(comp, rng=rng2)

    # Results should be different
    assert not np.allclose(atoms1.get_positions(), atoms2.get_positions())
    assert (
        atoms1.get_chemical_symbols() == atoms2.get_chemical_symbols()
    )  # Same composition


@pytest.mark.slow
@pytest.mark.reproducibility
def test_database_persistence_reproducibility(tmp_path):
    """Test that database persistence is deterministic across runs."""
    from scgo.database import get_connection, setup_database
    from scgo.utils.helpers import extract_energy_from_atoms

    comp = ["Pt", "Pt", "Pt"]

    # Create two databases with same initial population
    rng1, rng2 = create_paired_rngs(555)
    atoms1 = create_initial_cluster(comp, rng=rng1)
    atoms1.calc = EMT()

    db_path1 = tmp_path / "run1" / "test.db"
    da1 = setup_database(
        output_dir=str(tmp_path / "run1"),
        db_filename="test.db",
        atoms_template=atoms1,
        initial_candidate=atoms1,
        remove_existing=True,
    )

    # Relax and save
    a = da1.get_an_unrelaxed_candidate()
    a.calc = EMT()
    opt = FIRE(a, logfile=None)
    opt.run(fmax=0.1, steps=50)
    da1.add_relaxed_step(a)
    energy1 = a.get_potential_energy()

    # Second database with same seed - should produce identical results
    atoms2 = create_initial_cluster(comp, rng=rng2)
    atoms2.calc = EMT()

    db_path2 = tmp_path / "run2" / "test.db"
    da2 = setup_database(
        output_dir=str(tmp_path / "run2"),
        db_filename="test.db",
        atoms_template=atoms2,
        initial_candidate=atoms2,
        remove_existing=True,
    )

    # Relax and save
    a2 = da2.get_an_unrelaxed_candidate()
    a2.calc = EMT()
    opt2 = FIRE(a2, logfile=None)
    opt2.run(fmax=0.1, steps=50)
    da2.add_relaxed_step(a2)
    energy2 = a2.get_potential_energy()

    # Energies should be exactly identical
    assert abs(energy1 - energy2) < 1e-10

    # Both databases should exist
    assert db_path1.exists()
    assert db_path2.exists()

    close_data_connection(da1)
    close_data_connection(da2)

    # Reopen both DBs and verify persisted relaxed rows match in energy, positions, and tags.
    with get_connection(db_path1) as conn1, get_connection(db_path2) as conn2:
        rows1 = conn1.get_all_relaxed_candidates()
        rows2 = conn2.get_all_relaxed_candidates()

    assert len(rows1) == len(rows2) >= 1
    for r1, r2 in zip(rows1, rows2, strict=True):
        e1 = extract_energy_from_atoms(r1)
        e2 = extract_energy_from_atoms(r2)
        assert e1 is not None and e2 is not None
        assert e1 == pytest.approx(e2, abs=1e-10)
        assert e1 == pytest.approx(energy1, abs=1e-10)
        np.testing.assert_allclose(
            r1.get_positions(), r2.get_positions(), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_array_equal(r1.get_tags(), r2.get_tags())
        assert r1.get_chemical_symbols() == r2.get_chemical_symbols()


@pytest.mark.slow
@pytest.mark.reproducibility
def test_fixed_seed_exact_reproducibility():
    """Test that fixed seed gives bit-for-bit identical results across runs."""
    comp = ["Pt", "Pt"]
    seed = 12345

    # Run 1
    rng1, rng2 = create_paired_rngs(seed)
    atoms1 = create_initial_cluster(comp, rng=rng1)
    atoms1.calc = EMT()
    opt1 = FIRE(atoms1, logfile=None)
    opt1.run(fmax=0.1, steps=50)
    energy1 = atoms1.get_potential_energy()
    positions1 = atoms1.get_positions().copy()

    # Run 2 with identical seed
    atoms2 = create_initial_cluster(comp, rng=rng2)
    atoms2.calc = EMT()
    opt2 = FIRE(atoms2, logfile=None)
    opt2.run(fmax=0.1, steps=50)
    energy2 = atoms2.get_potential_energy()
    positions2 = atoms2.get_positions().copy()

    # Should be exactly identical (within floating point precision)
    assert np.allclose(positions1, positions2, rtol=1e-12, atol=1e-12)
    assert abs(energy1 - energy2) < 1e-10
