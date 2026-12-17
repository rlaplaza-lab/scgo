"""Tests for seed combination functionality.

This module tests functions that combine multiple seed structures and grow
them to target compositions in genetic algorithm workflows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from numpy.random import Generator

from scgo.initialization import combine_and_grow, combine_seeds
from scgo.initialization import seed_combiners as seed_combiners_module
from scgo.initialization.geometry_helpers import (
    get_covalent_radius,
    is_cluster_connected,
)
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.initialization.random_spherical import _growth_order_by_composition_balance
from scgo.utils.helpers import get_composition_counts
from tests.helpers import create_paired_rngs


def test_combine_seeds_empty_list(rng: Generator) -> None:
    """Test combining empty seed list."""
    combined = combine_seeds(seeds=[], cell_side=10.0, rng=rng)
    assert combined is not None
    assert len(combined) == 0
    assert np.allclose(combined.get_cell(), [[10, 0, 0], [0, 10, 0], [0, 0, 10]])


def test_combine_seeds(rng: Generator) -> None:
    """Test combining seeds."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Au", positions=[[0, 0, 0]])  # Will be translated by combine_seeds

    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=10.0,
        separation_scaling=2.0,
        rng=rng,
    )
    assert combined is not None
    assert len(combined) == 2
    assert get_composition_counts(
        combined.get_chemical_symbols()
    ) == get_composition_counts(["Pt", "Au"])

    # Check that the positions are not optimized, but are separated
    # The exact positions are hard to predict due to randomness, but we can check
    # that they are not on top of each other and are roughly separated by the scaling.
    # The first atom should be near the center after initial centering.
    # The second atom should be displaced from the first.
    pt_pos = combined.positions[0]
    au_pos = combined.positions[1]
    distance = np.linalg.norm(pt_pos - au_pos)
    # Check that atoms are separated (not on top of each other)
    # The exact separation distance may vary due to the seed combination algorithm
    assert distance > 1.0  # At least some separation
    assert distance < 10.0  # Should not be excessively far apart


def test_combine_seeds_multiple(rng: Generator) -> None:
    """Test combining multiple seeds."""
    seed1 = Atoms("Pt", positions=[[0.1, 0.1, 0.1]])
    seed2 = Atoms("Au", positions=[[0.2, 0.2, 0.2]])
    seed3 = Atoms("Pd", positions=[[0.3, 0.3, 0.3]])

    # Test 1: Combine two seeds
    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=10.0,
        separation_scaling=2.0,
        rng=rng,
    )
    assert combined is not None
    assert len(combined) == 2
    assert get_composition_counts(
        combined.get_chemical_symbols()
    ) == get_composition_counts(["Pt", "Au"])

    # Test 2: Combine multiple seeds with optimization
    combined_opt = combine_seeds(
        seeds=[seed1, seed2, seed3],
        cell_side=15.0,
        separation_scaling=1.0,
        rng=rng,
    )
    assert combined_opt is not None
    assert len(combined_opt) == 3
    assert get_composition_counts(
        combined_opt.get_chemical_symbols()
    ) == get_composition_counts(["Pt", "Au", "Pd"])
    # Positions should be optimized, so they should be closer than just separated
    # This is hard to assert precisely without knowing the exact optimization behavior
    # but we can check that they are not at the exact same initial positions.
    assert not np.allclose(combined_opt.positions[0], combined_opt.positions[1])


def test_combine_and_grow(rng: Generator) -> None:
    """Test combining seeds and growing to target composition."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Au", positions=[[0, 0, 0]])
    target_comp = ["Pt", "Au", "Au", "Au"]  # Combine PtAu, then add 2 Au

    # Test 1: Combine and grow successfully
    final_cluster = combine_and_grow(
        seeds=[seed1, seed2],
        target_composition=target_comp,
        cell_side=15.0,
        vdw_scaling=1.5,
        min_distance_factor=0.5,
        rng=rng,
    )
    assert final_cluster is not None
    assert len(final_cluster) == len(target_comp)
    assert get_composition_counts(
        final_cluster.get_chemical_symbols()
    ) == get_composition_counts(target_comp)


def test_combine_seeds_bond_distance_fix(rng: Generator) -> None:
    """Seed combination places a dimer and monomer within connected bond distance."""
    seed1 = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])  # Pt dimer
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])  # Single Pt atom

    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )

    assert combined is not None, "Seed combination should succeed"
    assert len(combined) == 3, "Should have 3 atoms total"

    # Check connectivity
    assert is_cluster_connected(combined, connectivity_factor=CONNECTIVITY_FACTOR), (
        "Cluster should be connected"
    )

    # Check that distances are reasonable (not 6+ Angstroms)
    positions = combined.get_positions()
    max_distance = 0.0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = float(np.linalg.norm(positions[i] - positions[j]))
            max_distance = max(max_distance, distance)

    # Maximum interatomic distance stays within compact connected bounds
    assert max_distance < 5.0, f"Maximum distance {max_distance:.3f} Å is too large"
    assert max_distance > 1.0, f"Maximum distance {max_distance:.3f} Å is too small"


def test_combine_seeds_connectivity_validation(rng: Generator) -> None:
    """Test that seed combination rejects impossible connectivity below steric floor."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])

    # Extremely strict connectivity factor (0.5) below SEED_CLASH_FACTOR (0.7) cannot be both
    # clash-free and connected -> must return None.
    STRICT_FACTOR = 0.5
    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=0.1,
        connectivity_factor=STRICT_FACTOR,
        rng=rng,
    )
    assert combined is None


def test_combine_seeds_multi_atom_seeds(rng: Generator) -> None:
    """Test combining multi-atom seeds with proper facet placement."""

    # Create larger seeds
    seed1 = Atoms(
        "Pt3", positions=[[0, 0, 0], [2.8, 0, 0], [1.4, 2.4, 0]]
    )  # Pt triangle
    seed2 = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])  # Pt dimer

    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.2,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )

    assert combined is not None, "Multi-atom seed combination should succeed"
    assert len(combined) == 5, "Should have 5 atoms total"
    assert get_composition_counts(
        combined.get_chemical_symbols()
    ) == get_composition_counts(["Pt"] * 5)

    # Check connectivity
    assert is_cluster_connected(combined, connectivity_factor=CONNECTIVITY_FACTOR), (
        "Multi-atom cluster should be connected"
    )

    # Check reasonable distances
    positions = combined.get_positions()
    max_distance = 0.0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            distance = float(np.linalg.norm(positions[i] - positions[j]))
            max_distance = max(max_distance, distance)

    assert max_distance < 6.0, f"Maximum distance {max_distance:.3f} Å is too large"


def test_combine_seeds_different_elements(rng: Generator) -> None:
    """Test combining seeds with different elements."""

    # Create seeds with different elements
    seed1 = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])  # Pt dimer
    seed2 = Atoms("Au", positions=[[0, 0, 0]])  # Single Au atom

    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )

    assert combined is not None, "Different element seed combination should succeed"
    assert len(combined) == 3, "Should have 3 atoms total"
    assert get_composition_counts(
        combined.get_chemical_symbols()
    ) == get_composition_counts(["Pt", "Pt", "Au"])

    # Check connectivity
    assert is_cluster_connected(combined, connectivity_factor=CONNECTIVITY_FACTOR), (
        "Mixed element cluster should be connected"
    )


def test_combine_seeds_separation_scaling() -> None:
    """Test that separation_scaling parameter affects placement distance."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])

    rng1, rng2 = create_paired_rngs(42)
    combined_close = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=0.8,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng1,
    )
    combined_far = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.15,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng2,
    )

    assert combined_close is not None and combined_far is not None

    pos_close = combined_close.get_positions()
    pos_far = combined_far.get_positions()

    distance_close = float(np.linalg.norm(pos_close[0] - pos_close[1]))
    distance_far = float(np.linalg.norm(pos_far[0] - pos_far[1]))

    r_pt = get_covalent_radius("Pt")
    assert distance_close == pytest.approx(2.0 * r_pt * 0.8)
    assert distance_far == pytest.approx(2.0 * r_pt * 1.15)
    assert distance_far > distance_close


def test_combine_seeds_connectivity_factor(rng: Generator) -> None:
    """Test that connectivity_factor parameter affects validation."""
    # Test with different connectivity factors to verify parameter effect
    STRICT_FACTOR = 1.2  # Very strict connectivity requirement
    LENIENT_FACTOR = 2.0  # More lenient connectivity requirement

    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])

    # Test with strict connectivity
    combined_strict = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=STRICT_FACTOR,
        rng=rng,
    )

    _, rng2 = create_paired_rngs(42)  # Same seed for fair comparison
    combined_lenient = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=LENIENT_FACTOR,
        rng=rng2,
    )

    assert combined_strict is not None
    assert is_cluster_connected(combined_strict, connectivity_factor=STRICT_FACTOR)

    assert combined_lenient is not None
    assert is_cluster_connected(combined_lenient, connectivity_factor=LENIENT_FACTOR)


@pytest.mark.reproducibility
def test_combine_seeds_reproducibility() -> None:
    """Test that seed combination is reproducible with same RNG seed."""
    seed1 = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])

    # Test with same RNG seed
    rng1, rng2 = create_paired_rngs(42)

    combined1 = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng1,
    )

    combined2 = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng2,
    )

    assert combined1 is not None and combined2 is not None
    assert np.allclose(combined1.get_positions(), combined2.get_positions())
    assert combined1.get_chemical_symbols() == combined2.get_chemical_symbols()


def test_combine_seeds_edge_cases(rng: Generator) -> None:
    """Test edge cases for seed combination."""
    # Single seed (should just return the rotated/re-celled seed)
    single_seed = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])
    combined = combine_seeds(
        seeds=[single_seed],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )

    assert combined is not None, "Single seed should succeed"
    assert len(combined) == 2, "Should preserve single seed"
    assert get_composition_counts(
        combined.get_chemical_symbols()
    ) == get_composition_counts(["Pt", "Pt"])

    # Empty Atoms() seeds are filtered cleanly
    empty_only = combine_seeds(seeds=[Atoms(), Atoms()], cell_side=12.0, rng=rng)
    assert empty_only is not None
    assert len(empty_only) == 0

    mixed_with_empty = combine_seeds(
        seeds=[Atoms(), single_seed, Atoms(), Atoms("Au", positions=[[0, 0, 0]])],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert mixed_with_empty is not None
    assert len(mixed_with_empty) == 3
    assert get_composition_counts(
        mixed_with_empty.get_chemical_symbols()
    ) == get_composition_counts(["Pt", "Pt", "Au"])


def test_combine_and_grow_rejects_infeasible_composition_before_combining(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """combine_and_grow must check feasibility upfront without invoking combine_seeds."""
    called = False

    def _fail_if_called(*args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)
        nonlocal called
        called = True
        raise AssertionError("combine_seeds should not be called when infeasible")

    monkeypatch.setattr(seed_combiners_module, "combine_seeds", _fail_if_called)

    seed1 = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])
    seed2 = Atoms("Au", positions=[[0, 0, 0]])
    result = combine_and_grow(
        seeds=[seed1, seed2],
        target_composition=["Pt", "Pt"],  # excess Au in seeds
        cell_side=15.0,
        rng=rng,
    )
    assert result is None
    assert called is False


def test_growth_order_by_composition_balance_prioritizes_real_deficits() -> None:
    """Elements with larger deficits relative to base_composition must be placed first."""
    base = ["Pt", "Pt", "Pt"]
    target = ["Pt", "Pt", "Pt", "Pt", "Au", "Au", "Au", "Au", "Cu", "Cu"]
    # Deficits: Au=4, Cu=2, Pt=1
    atoms_to_add = ["Pt", "Cu", "Au", "Cu", "Au", "Au", "Au"]
    rng = np.random.default_rng(7)
    ordered = _growth_order_by_composition_balance(atoms_to_add, base, target, rng)
    assert ordered[:4] == ["Au", "Au", "Au", "Au"]
    assert ordered[4:6] == ["Cu", "Cu"]
    assert ordered[6:] == ["Pt"]
