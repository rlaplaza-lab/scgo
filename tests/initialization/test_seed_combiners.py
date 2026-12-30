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


@pytest.mark.parametrize(
    ("seed_specs", "expected_comp", "cell_side", "sep_scale", "max_span"),
    [
        (["Pt", "Au"], ["Pt", "Au"], 10.0, 2.0, None),
        (["Pt", "Au", "Pd"], ["Pt", "Au", "Pd"], 15.0, 1.0, None),
        (["pt2", "Pt"], ["Pt"] * 3, 20.0, 1.0, 5.0),
        (["pt3", "pt2"], ["Pt"] * 5, 20.0, 1.2, 6.0),
        (["pt2", "Au"], ["Pt", "Pt", "Au"], 20.0, 1.0, None),
    ],
    ids=[
        "two_monomers",
        "three_monomers",
        "dimer_monomer",
        "trimer_dimer",
        "hetero_dimer_monomer",
    ],
)
def test_combine_seeds_valid_combinations(
    seed_specs: list[str],
    expected_comp: list[str],
    cell_side: float,
    sep_scale: float,
    max_span: float | None,
    rng: Generator,
    pt2_atoms: Atoms,
    pt3_atoms: Atoms,
) -> None:
    """Combining mono- and multi-atom seeds yields compact connected clusters."""
    lookup = {
        "pt2": pt2_atoms,
        "pt3": pt3_atoms,
        "Pt": Atoms("Pt", positions=[[0.0, 0.0, 0.0]]),
        "Au": Atoms("Au", positions=[[0.0, 0.0, 0.0]]),
        "Pd": Atoms("Pd", positions=[[0.3, 0.3, 0.3]]),
    }
    combined = combine_seeds(
        seeds=[lookup[k] for k in seed_specs],
        cell_side=cell_side,
        separation_scaling=sep_scale,
        connectivity_factor=CONNECTIVITY_FACTOR,
        rng=rng,
    )
    assert combined is not None
    assert_cluster_valid(
        combined, expected_comp, connectivity_factor=CONNECTIVITY_FACTOR
    )
    if max_span is not None:
        max_dist = float(pdist(combined.get_positions()).max())
        assert 1.0 < max_dist < max_span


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


def test_ray_cast_dock_seed_succeeds_on_narrow_grazing_interval() -> None:
    """_ray_cast_dock_seed docks cleanly on a narrow grazing bond interval (y=3.2635 < 3.264)."""
    from scgo.initialization.initialization_config import (
        BLMIN_RATIO_DEFAULT,
        BOND_LENGTH_SCALE,
    )
    from scgo.initialization.seed_combiners import _ray_cast_dock_seed
    from scgo.system_types.connectivity_factor import normalize_connectivity_factor

    cf = normalize_connectivity_factor(CONNECTIVITY_FACTOR)
    docked = _ray_cast_dock_seed(
        seed_to_add=Atoms("Pt", positions=[[0.0, 0.0, 0.0]]),
        combined_atoms=Atoms("Pt", positions=[[0.0, 0.0, 0.0]]),
        anchor_point=np.array([0.0, 3.2635, 0.0]),
        direction=np.array([1.0, 0.0, 0.0]),
        separation_scaling=BOND_LENGTH_SCALE,
        cf=cf,
        min_distance_factor=BLMIN_RATIO_DEFAULT,
    )
    assert docked is not None
    dist = float(np.linalg.norm(docked.get_positions()[0]))
    assert 2.0 * get_covalent_radius("Pt") * BLMIN_RATIO_DEFAULT <= dist <= 3.264
