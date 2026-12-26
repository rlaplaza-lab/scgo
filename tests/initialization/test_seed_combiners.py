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
from scipy.spatial.distance import pdist

from scgo.initialization import combine_and_grow, combine_seeds
from scgo.initialization import seed_combiners as seed_combiners_module
from scgo.initialization.geometry_helpers import get_covalent_radius
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from tests.helpers import assert_cluster_valid, create_paired_rngs


def test_combine_seeds_empty_list(rng: Generator) -> None:
    """Test combining empty seed list."""
    combined = combine_seeds(seeds=[], cell_side=10.0, rng=rng)
    assert combined is not None
    assert len(combined) == 0
    assert np.allclose(combined.get_cell(), [[10, 0, 0], [0, 10, 0], [0, 0, 10]])


def test_combine_seeds_single_atoms(rng: Generator) -> None:
    """Combining 2 or 3 single-atom seeds yields valid connected clusters."""
    seed1 = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    seed2 = Atoms("Au", positions=[[0.0, 0.0, 0.0]])
    seed3 = Atoms("Pd", positions=[[0.3, 0.3, 0.3]])

    combined = combine_seeds(
        seeds=[seed1, seed2], cell_side=10.0, separation_scaling=2.0, rng=rng
    )
    assert combined is not None
    assert_cluster_valid(combined, ["Pt", "Au"])

    combined3 = combine_seeds(
        seeds=[seed1, seed2, seed3], cell_side=15.0, separation_scaling=1.0, rng=rng
    )
    assert combined3 is not None
    assert_cluster_valid(combined3, ["Pt", "Au", "Pd"])


def test_combine_and_grow(rng: Generator) -> None:
    """Test combining seeds and growing to target composition."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Au", positions=[[0, 0, 0]])
    target_comp = ["Pt", "Au", "Au", "Au"]

    final_cluster = combine_and_grow(
        seeds=[seed1, seed2],
        target_composition=target_comp,
        cell_side=15.0,
        vdw_scaling=1.5,
        min_distance_factor=0.5,
        rng=rng,
    )
    assert final_cluster is not None
    assert_cluster_valid(final_cluster, target_comp)


def test_combine_seeds_bond_distance_fix(rng: Generator, pt2_atoms: Atoms) -> None:
    """Seed combination places a dimer and monomer within connected bond distance."""
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])
    combined = combine_seeds(
        seeds=[pt2_atoms, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert combined is not None
    assert_cluster_valid(combined, ["Pt"] * 3, connectivity_factor=CONNECTIVITY_FACTOR)
    max_distance = float(pdist(combined.get_positions()).max())
    assert 1.0 < max_distance < 5.0


def test_combine_seeds_connectivity_validation(rng: Generator) -> None:
    """Seed combination rejects impossible connectivity below steric floor."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])
    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=0.1,
        connectivity_factor=0.5,
        rng=rng,
    )
    assert combined is None


def test_combine_seeds_multi_atom_seeds(
    rng: Generator, pt3_atoms: Atoms, pt2_atoms: Atoms
) -> None:
    """Combining multi-atom seeds yields a compact connected cluster."""
    combined = combine_seeds(
        seeds=[pt3_atoms, pt2_atoms],
        cell_side=20.0,
        separation_scaling=1.2,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert combined is not None
    assert_cluster_valid(combined, ["Pt"] * 5, connectivity_factor=CONNECTIVITY_FACTOR)
    assert float(pdist(combined.get_positions()).max()) < 6.0


def test_combine_seeds_different_elements(rng: Generator, pt2_atoms: Atoms) -> None:
    """Combining seeds with different elements preserves stoichiometry and connectivity."""
    seed2 = Atoms("Au", positions=[[0, 0, 0]])
    combined = combine_seeds(
        seeds=[pt2_atoms, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert combined is not None
    assert_cluster_valid(
        combined, ["Pt", "Pt", "Au"], connectivity_factor=CONNECTIVITY_FACTOR
    )


def test_combine_seeds_separation_scaling() -> None:
    """separation_scaling parameter controls pairwise contact distance."""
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
    distance_close = float(pdist(combined_close.get_positions())[0])
    distance_far = float(pdist(combined_far.get_positions())[0])
    r_pt = get_covalent_radius("Pt")
    assert distance_close == pytest.approx(2.0 * r_pt * 0.8)
    assert distance_far == pytest.approx(2.0 * r_pt * 1.15)


@pytest.mark.parametrize("cf", [1.2, 2.0])
def test_combine_seeds_connectivity_factor(cf: float, rng: Generator) -> None:
    """combine_seeds honors custom connectivity_factor thresholds."""
    seed1 = Atoms("Pt", positions=[[0, 0, 0]])
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])
    combined = combine_seeds(
        seeds=[seed1, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=cf,
        rng=rng,
    )
    assert combined is not None
    assert_cluster_valid(combined, ["Pt", "Pt"], connectivity_factor=cf)


@pytest.mark.reproducibility
def test_combine_seeds_reproducibility(pt2_atoms: Atoms) -> None:
    """Seed combination is reproducible with paired RNG seeds."""
    seed2 = Atoms("Pt", positions=[[0, 0, 0]])
    rng1, rng2 = create_paired_rngs(42)
    combined1 = combine_seeds(
        seeds=[pt2_atoms, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng1,
    )
    combined2 = combine_seeds(
        seeds=[pt2_atoms, seed2],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng2,
    )
    assert combined1 is not None and combined2 is not None
    assert np.allclose(combined1.get_positions(), combined2.get_positions())
    assert combined1.get_chemical_symbols() == combined2.get_chemical_symbols()


def test_combine_seeds_edge_cases(rng: Generator, pt2_atoms: Atoms) -> None:
    """Single seed and empty seed filtering work cleanly."""
    combined = combine_seeds(
        seeds=[pt2_atoms],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert combined is not None
    assert_cluster_valid(combined, ["Pt", "Pt"])

    empty_only = combine_seeds(seeds=[Atoms(), Atoms()], cell_side=12.0, rng=rng)
    assert empty_only is not None and len(empty_only) == 0

    mixed_with_empty = combine_seeds(
        seeds=[Atoms(), pt2_atoms, Atoms(), Atoms("Au", positions=[[0, 0, 0]])],
        cell_side=20.0,
        separation_scaling=1.0,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert mixed_with_empty is not None
    assert_cluster_valid(mixed_with_empty, ["Pt", "Pt", "Au"])


def test_combine_and_grow_rejects_infeasible_composition_before_combining(
    monkeypatch: pytest.MonkeyPatch, rng: Generator, pt2_atoms: Atoms
) -> None:
    """combine_and_grow must check feasibility upfront without invoking combine_seeds."""
    called = False

    def _fail_if_called(*args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)
        nonlocal called
        called = True
        raise AssertionError("combine_seeds should not be called when infeasible")

    monkeypatch.setattr(seed_combiners_module, "combine_seeds", _fail_if_called)

    seed2 = Atoms("Au", positions=[[0, 0, 0]])
    result = combine_and_grow(
        seeds=[pt2_atoms, seed2],
        target_composition=["Pt", "Pt"],  # excess Au in seeds
        cell_side=15.0,
        rng=rng,
    )
    assert result is None
    assert called is False
