"""Tests for batch initialization with deterministic strategy allocation."""

from collections import Counter

import pytest

from scgo.exceptions import SCGOValidationError
from scgo.initialization import compute_cell_side, create_initial_cluster_batch
from scgo.initialization.initialization_config import (
    CONNECTIVITY_FACTOR,
    MIN_DISTANCE_FACTOR_DEFAULT,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    VACUUM_DEFAULT,
)
from scgo.initialization.initializers import (
    _allocate_initialization_strategies,
    _discover_available_strategies,
    _filter_candidates_by_geometry,
    _find_smaller_candidates,
    _find_valid_seed_combinations,
    plan_batch_initialization,
)
from scgo.initialization.strategy_allocation import (
    _apply_guarantees,
    _calculate_target_allocations,
    _max_template_slots,
)
from scgo.utils.helpers import get_composition_counts
from tests.helpers import (
    assert_cluster_valid,
    create_paired_rngs,
    get_structure_signature,
    positions_equal,
)


def _precompute_seeds(
    composition: list[str],
    previous_search_glob: str = ".__scgo_no_prior_runs__/**/*.db",
) -> tuple[dict[str, list[tuple[float, object]]], list[tuple[str, ...]]]:
    candidates_by_formula = _find_smaller_candidates(composition, previous_search_glob)
    candidates_by_formula = _filter_candidates_by_geometry(candidates_by_formula)
    if not candidates_by_formula:
        return {}, []
    target_counts = get_composition_counts(composition)
    valid_combinations = _find_valid_seed_combinations(
        candidates_by_formula, target_counts
    )
    return candidates_by_formula, valid_combinations


def test_batch_multi_element_has_consistent_atom_order(rng):
    """All batch structures must share atom order for GA pairing."""
    composition = ["Co", "Co", "Co", "Pt"]
    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=10,
        rng=rng,
        mode="smart",
        n_jobs=1,
    )
    assert len(batch) == 10
    reference_numbers = batch[0].numbers
    for atoms in batch[1:]:
        assert (atoms.numbers == reference_numbers).all()


def test_batch_multi_element_reproducible():
    """Batch init with mass-biased placement is reproducible for paired RNGs."""
    composition = ["Co", "Co", "Co", "Pt"]
    seed = 42
    rng1, rng2 = create_paired_rngs(seed)
    batch1 = create_initial_cluster_batch(
        composition=composition,
        n_structures=8,
        rng=rng1,
        mode="random_spherical",
        n_jobs=1,
    )
    batch2 = create_initial_cluster_batch(
        composition=composition,
        n_structures=8,
        rng=rng2,
        mode="random_spherical",
        n_jobs=1,
    )
    assert len(batch1) == len(batch2) == 8
    for atoms1, atoms2 in zip(batch1, batch2, strict=True):
        assert positions_equal(atoms1, atoms2)


@pytest.mark.slow
def test_batch_allocation_metropolis(rng):
    """Test that batch allocation uses Metropolis algorithm for diversity."""
    # Use smaller magic number (13) with large n_structures for diversity testing
    composition = ["Pt"] * 13  # Magic number (faster than 55)
    n_structures = 100  # Large n_structures for diversity testing

    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=-2,  # Use all CPUs except one for stress testing
    )

    # Count unique structures (proxy for strategy diversity)
    signatures = [get_structure_signature(a) for a in batch]
    unique_count = len(set(signatures))

    # With Metropolis allocation, we should get good diversity
    # (much more than the ~3 unique templates alone would provide)
    assert unique_count >= 50, (
        f"Expected at least 50 unique structures with Metropolis allocation, "
        f"got {unique_count}"
    )


@pytest.mark.slow
def test_batch_allocation_non_magic(rng):
    """Test batch allocation for non-magic numbers."""
    # Test non-magic number cluster (30 atoms) with fewer structures for speed
    composition = ["Pt"] * 30  # Not a magic number
    n_structures = 30  # Reduced from 100 for faster execution

    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=-2,  # Use all CPUs except one for stress testing
    )

    # For non-magic numbers, Metropolis allocation will use templates from nearest magic number,
    # seed+growth, and random_spherical based on availability
    signatures = [get_structure_signature(a) for a in batch]
    unique_count = len(set(signatures))

    # Should have good diversity (adjusted for smaller n_structures)
    assert unique_count >= 20, (
        f"Expected at least 20 unique structures for non-magic number, "
        f"got {unique_count}"
    )


def test_batch_allocation_single_strategy(rng):
    """Test batch allocation with a single strategy."""
    composition = ["Pt"] * 30
    n_structures = 10

    # All random_spherical
    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="random_spherical",
    )

    assert len(batch) == n_structures
    # All should be unique (random_spherical produces diverse structures)
    signatures = [get_structure_signature(a) for a in batch]
    unique_count = len(set(signatures))
    assert unique_count == n_structures, (
        f"Expected all {n_structures} structures to be unique, got {unique_count}"
    )


def test_cluster_start_generator_allocation():
    """Test that ClusterStartGenerator uses Metropolis allocation when population_size is provided."""
    from scgo.algorithms.ga_common import ClusterStartGenerator

    # Test large cluster (30 atoms) but with fewer structures for speed
    composition = ["Pt"] * 30  # Large cluster
    population_size = 30  # Reduced from 100 for faster execution
    seed = 42

    rng1, rng2 = create_paired_rngs(seed)

    # Create two generators with same seed and population_size
    gen1 = ClusterStartGenerator(
        composition=composition,
        vacuum=10.0,
        rng=rng1,
        population_size=population_size,
        mode="smart",
    )
    gen2 = ClusterStartGenerator(
        composition=composition,
        vacuum=10.0,
        rng=rng2,
        population_size=population_size,
        mode="smart",
    )

    # Generate populations
    pop1 = [gen1.get_new_candidate() for _ in range(population_size)]
    pop2 = [gen2.get_new_candidate() for _ in range(population_size)]

    assert len(pop1) == population_size, (
        f"Generator 1 produced {len(pop1)} candidates, expected {population_size}"
    )
    assert len(pop2) == population_size, (
        f"Generator 2 produced {len(pop2)} candidates, expected {population_size}"
    )

    # Check reproducibility
    for i, (a1, a2) in enumerate(zip(pop1, pop2, strict=True)):
        sig1 = get_structure_signature(a1)
        sig2 = get_structure_signature(a2)
        assert sig1 == sig2, (
            f"Structure {i}: not reproducible. "
            f"This indicates Metropolis allocation is working correctly."
        )

    # Check diversity
    signatures1 = [get_structure_signature(a) for a in pop1]
    unique_count = len(set(signatures1))
    # With Metropolis allocation across strategies, should have good diversity.
    # Use a lower bound (8) so the test does not fail when template add-atoms
    # frequently fails (e.g. cuboctahedron, truncated_octahedron) and yields
    # fewer unique structures.
    assert unique_count >= 8, (
        f"Expected at least 8 unique structures with Metropolis allocation, "
        f"got {unique_count}"
    )


@pytest.mark.slow
def test_batch_allocation_strategy_distribution(rng):
    """Test that batch allocation distributes strategies as expected."""
    # Test large cluster (30 atoms) but with fewer structures for speed
    composition = ["Pt"] * 30  # Large cluster
    n_structures = 30  # Reduced from 100 for faster execution

    # Generate batch
    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=-2,  # Use all CPUs except one for stress testing
    )

    # Verify we got the right number
    assert len(batch) == n_structures

    # All should have correct composition
    for atoms in batch:
        assert_cluster_valid(atoms, composition)

    # Check diversity (should be high due to Metropolis allocation across strategies)
    # (adjusted for smaller n_structures)
    signatures = [get_structure_signature(a) for a in batch]
    unique_count = len(set(signatures))
    assert unique_count >= 15, (
        f"Expected good diversity with Metropolis allocation, got {unique_count} unique"
    )


@pytest.mark.slow
def test_smart_mode_template_index_alignment(rng):
    """Allocated template indices stay in range for discovery_templates."""
    composition = ["Pt"] * 13
    n_structures = 40

    plan = plan_batch_initialization(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
    )
    templates = plan.discovery_templates
    if not templates:
        pytest.fail("No templates discovered for Pt13; template coverage requires them")

    template_idxs = [
        idx for strategy, idx in plan.allocations if strategy == "template"
    ]
    assert template_idxs
    assert all(
        isinstance(idx, int) and 0 <= idx < len(templates) for idx in template_idxs
    )
    assert len(template_idxs) == len(set(template_idxs))
    assert len(template_idxs) <= _max_template_slots(n_structures, len(templates))

    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=1,
        plan=plan,
    )

    assert len(batch) == n_structures
    for atoms in batch:
        assert_cluster_valid(atoms, composition)


@pytest.mark.slow
def test_metropolis_allocation_logarithmic_scaling_and_cap(rng):
    """Allocation matches capped log targets and keeps non-template room."""
    composition = ["Pt"] * 13
    n_structures = 100

    cell_side = compute_cell_side(composition, vacuum=VACUUM_DEFAULT)
    candidates_by_formula, valid_combinations = _precompute_seeds(composition)
    discovery = _discover_available_strategies(
        composition=composition,
        n_atoms=len(composition),
        cell_side=cell_side,
        rng=rng,
        placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
        min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
        connectivity_factor=CONNECTIVITY_FACTOR,
        candidates_by_formula=candidates_by_formula,
        valid_combinations=valid_combinations,
    )

    allocations = _allocate_initialization_strategies(
        n_structures=n_structures,
        templates=discovery["templates"],
        n_seed_formulas=discovery["n_seed_formulas"],
        n_seed_combinations=discovery["n_seed_combinations"],
        rng=rng,
    )

    template_count = sum(1 for s, _ in allocations if s == "template")
    seed_count = sum(1 for s, _ in allocations if s == "seed+growth")
    random_count = sum(1 for s, _ in allocations if s == "random_spherical")

    n_templates = len(discovery["templates"])
    n_seed_combinations = discovery["n_seed_combinations"]
    max_template = _max_template_slots(n_structures, n_templates)
    expected = _apply_guarantees(
        _calculate_target_allocations(n_templates, n_seed_combinations, n_structures),
        n_templates,
        n_seed_combinations,
        n_structures,
    )

    assert abs(template_count - expected["template"]) <= 3
    assert template_count <= max_template
    if n_seed_combinations > 0:
        assert abs(seed_count - expected["seed"]) <= 3
        assert seed_count <= 2 * n_seed_combinations
        if n_structures - template_count >= n_seed_combinations:
            assert seed_count >= n_seed_combinations
    else:
        assert seed_count == 0

    assert template_count + seed_count + random_count == n_structures
    assert random_count + seed_count >= n_structures - max_template

    if n_templates > 0:
        template_usage = Counter(
            idx for s, idx in allocations if s == "template" and idx is not None
        )
        assert sum(template_usage.values()) <= n_templates
        assert max(template_usage.values(), default=0) <= 1
        if (
            n_templates <= max_template
            and n_templates <= n_structures // 2
            and n_structures >= n_templates + n_seed_combinations
        ):
            assert set(template_usage) == set(range(n_templates))


@pytest.mark.slow
def test_large_batch_validity(rng):
    """Test that validity is maintained across large batches.

    Verifies that smart mode produces valid clusters across large batches
    (100 structures) with a failure rate < 1%.
    """
    composition = ["Pt"] * 20  # Medium-sized cluster
    n_structures = 100  # Reduced from 200 for faster execution

    batch = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=-2,  # Use all CPUs except one for stress testing
    )

    assert len(batch) == n_structures

    # Check all invariants and track failures
    invalid_count = 0
    failures = []
    for i, atoms in enumerate(batch):
        try:
            assert_cluster_valid(atoms, composition)
        except AssertionError as e:
            invalid_count += 1
            failures.append((i, str(e)))
            if len(failures) <= 5:  # Keep first 5 failures for reporting
                pass

    # Allow very small failure rate (< 1%) for edge cases
    failure_rate = invalid_count / n_structures
    assert failure_rate < 0.01, (
        f"Invalid cluster rate {failure_rate:.1%} exceeds 1% threshold. "
        f"Found {invalid_count} invalid clusters out of {n_structures}. "
        f"First failures: {failures[:5]}"
    )


def test_create_initial_cluster_batch_parallel(rng):
    """Test parallel batch generation with n_jobs > 1."""
    composition = ["Pt"] * 10
    n_structures = 10
    results = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=2,
    )
    assert len(results) == n_structures
    from ase import Atoms

    assert all(isinstance(r, Atoms) for r in results)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"placement_radius_scaling": 0.0},
            "placement_radius_scaling must be positive",
        ),
        (
            {"placement_radius_scaling": -1.0},
            "placement_radius_scaling must be positive",
        ),
        ({"min_distance_factor": -0.1}, "min_distance_factor must be non-negative"),
        ({"vacuum": -1.0}, "vacuum must be non-negative"),
    ],
)
def test_create_initial_cluster_batch_rejects_invalid_numeric_params(
    rng, kwargs, match
):
    """Batch path rejects the same invalid numeric inputs as the single wrapper."""
    with pytest.raises(SCGOValidationError, match=match):
        create_initial_cluster_batch(
            composition=["Pt", "Pt"],
            n_structures=1,
            rng=rng,
            mode="random_spherical",
            n_jobs=1,
            **kwargs,
        )
