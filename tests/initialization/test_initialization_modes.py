"""Consolidated parametrized tests for all initialization modes.

This module contains unified tests for basic initialization functionality
across all supported modes (random_spherical, seed_growth, smart, template).

Tests are parametrized to run the same test logic on all modes, reducing
redundancy while ensuring consistent behavior across all initialization methods.

This consolidation replaces duplicate basic smoke tests that were scattered
across test_init_*.py files.
"""

from collections import Counter

import numpy as np
import pytest
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.initialization import create_initial_cluster
from scgo.initialization.random_spherical import _growth_order_random
from tests.constants import (
    INITIALIZATION_MODES,
    LARGE_SIZES,
    MEDIUM_SIZES,
    MIXED_COMPOSITIONS,
    REPRODUCIBILITY_SEEDS,
    SMALL_SIZES,
)
from tests.helpers import (
    assert_cluster_valid,
    create_paired_rngs,
    get_structure_signature,
)


class TestInitializationModesBasics:
    """Basic smoke tests that should work for all initialization modes."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize(
        "comp",
        [
            ["Pt"],
            ["Pt", "Au"],
            ["Li", "Li"],
            ["Pt", "Au", "Pt", "Au", "Pd"],
            ["Pt"] * 6,
        ],
        ids=["single", "dimer_alloy", "dimer_li", "mixed_5", "pt6"],
    )
    def test_mode_satisfies_invariants(self, mode, comp, rng):
        """Each mode builds a valid, connected, non-periodic cluster in a positive cell."""
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == len(comp)
        assert_cluster_valid(atoms, comp)
        cell = atoms.get_cell()
        assert cell.shape == (3, 3)
        assert np.all(np.diag(cell) > 0)
        assert not np.any(atoms.get_pbc())

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_diversity_without_seed(self, mode, rng):
        """Test that mode produces diverse structures without fixed seed."""
        comp = ["Pt"] * 4
        unique = {
            get_structure_signature(create_initial_cluster(comp, mode=mode, rng=rng))
            for _ in range(6)
        }
        assert len(unique) >= 2, (
            f"expected >=2 distinct structures for mode {mode}; got {len(unique)}"
        )


class TestInitializationModesParameterSensitivity:
    """Test how parameters affect different modes."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_connectivity_factor_parameter(self, mode, rng):
        """Test that connectivity_factor parameter works for all modes."""
        comp = ["Pt"] * 6
        for cf in (0.8, 1.0, 1.2):
            atoms = create_initial_cluster(
                comp,
                connectivity_factor=cf,
                mode=mode,
                rng=rng,
            )
            assert len(atoms) == 6
            assert_cluster_valid(atoms, comp, connectivity_factor=cf)

        with pytest.raises(SCGOValidationError, match="connectivity_factor"):
            create_initial_cluster(
                comp,
                connectivity_factor=0.5,
                mode=mode,
                rng=rng,
            )

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_placement_radius_scaling_parameter(self, mode, rng):
        """Test that placement_radius_scaling works for all modes and scales random spacing."""
        comp = ["Pt"] * 6
        for prs in [0.5, 0.7, 1.0]:
            atoms = create_initial_cluster(
                comp,
                placement_radius_scaling=prs,
                mode=mode,
                rng=rng,
            )
            assert len(atoms) == 6
            assert_cluster_valid(atoms, comp)
        if mode == "random_spherical":
            compact = create_initial_cluster(
                ["Pt", "Pt"],
                placement_radius_scaling=0.8,
                mode="random_spherical",
                rng=np.random.default_rng(7),
            )
            expanded = create_initial_cluster(
                ["Pt", "Pt"],
                placement_radius_scaling=1.15,
                mode="random_spherical",
                rng=np.random.default_rng(7),
            )
            assert expanded.get_distance(0, 1) > compact.get_distance(0, 1) + 0.3
            with pytest.raises(SCGOValidationError):
                create_initial_cluster(
                    ["Pt", "Pt"],
                    placement_radius_scaling=0.0,
                    mode="random_spherical",
                    rng=np.random.default_rng(7),
                )

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_vacuum_parameter(self, mode, rng):
        """Test that vacuum parameter monotonically grows the cell for all modes."""
        comp = ["Pt"] * 5
        sides: list[float] = []
        for vacuum in [4.0, 6.0, 8.0]:
            atoms = create_initial_cluster(
                comp,
                vacuum=vacuum,
                mode=mode,
                rng=rng,
            )
            assert len(atoms) == 5
            assert_cluster_valid(atoms, comp)
            sides.append(float(atoms.cell.lengths()[0]))
        assert sides[0] < sides[1] < sides[2]


class TestInitializationModesEdgeCases:
    """Test edge cases across all modes."""

    def test_unknown_mode_raises(self, rng):
        """Unsupported initialization mode raises SCGOValidationError."""
        with pytest.raises(
            SCGOValidationError, match='Unsupported mode: "invalid_mode"'
        ):
            create_initial_cluster(["Pt"], mode="invalid_mode", rng=rng)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_empty_composition(self, mode, rng):
        """Empty composition returns empty Atoms for all modes."""
        result = create_initial_cluster([], mode=mode, rng=rng)
        assert isinstance(result, Atoms)
        assert len(result) == 0

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize("composition", MIXED_COMPOSITIONS)
    def test_mode_various_compositions(self, mode, composition, rng):
        """Test mode with various composition types."""
        comp_list = MIXED_COMPOSITIONS[composition](5)
        atoms = create_initial_cluster(comp_list, mode=mode, rng=rng)
        assert_cluster_valid(atoms, comp_list)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize(
        "size",
        [
            *SMALL_SIZES,
            *(pytest.param(s, marks=pytest.mark.slow) for s in MEDIUM_SIZES),
            *(pytest.param(s, marks=pytest.mark.slow) for s in LARGE_SIZES),
        ],
    )
    def test_mode_cluster_sizes(self, mode, size, rng):
        """Test mode across small, medium, and large cluster sizes."""
        comp = ["Pt"] * size
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == size
        assert_cluster_valid(atoms, comp)


class TestInitializationModesReliability:
    """Reliability tests across modes using multiple seeds."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize(
        "comp",
        [["Pt"] * 8, ["Pt", "Au", "Pt", "Au", "Pt"]],
        ids=["single_8", "mixed_5"],
    )
    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:2])
    @pytest.mark.slow
    def test_mode_reliability(self, mode, comp, seed):
        """Each mode produces valid clusters across seeds and compositions."""
        test_rng, _ = create_paired_rngs(seed)
        atoms = create_initial_cluster(comp, mode=mode, rng=test_rng)
        assert_cluster_valid(atoms, comp, check_connectivity=len(atoms) > 2)


def test_growth_order_random_shuffles_atoms_to_add():
    """_growth_order_random shuffles atoms_to_add without mutating input."""
    atoms_to_add = ["Pt"] * 6 + ["Au"] * 6
    snapshot = list(atoms_to_add)
    orders = [
        tuple(_growth_order_random(atoms_to_add, np.random.default_rng(seed)))
        for seed in range(10)
    ]
    assert atoms_to_add == snapshot
    for order in orders:
        assert Counter(order) == Counter(snapshot)
    assert len(set(orders)) >= 5
    assert any(order != tuple(snapshot) for order in orders)
