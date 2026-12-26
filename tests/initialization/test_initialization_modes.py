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
from scgo.initialization import create_initial_cluster, is_cluster_connected
from scgo.initialization.random_spherical import _growth_order_random
from tests.constants import INITIALIZATION_MODES
from tests.helpers import (
    LARGE_SIZES,
    MEDIUM_SIZES,
    MIXED_COMPOSITIONS,
    REPRODUCIBILITY_SEEDS,
    SMALL_SIZES,
    assert_cluster_valid,
    create_paired_rngs,
    get_structure_signature,
)


class TestInitializationModesBasics:
    """Basic smoke tests that should work for all initialization modes."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_produces_valid_cluster(self, mode, rng):
        """Test that mode produces valid cluster structure (smoke test)."""
        comp = ["Pt"] * 6
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert_cluster_valid(atoms, comp, check_connectivity=len(atoms) > 2)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_satisfies_invariants(self, mode, rng):
        """Test that mode satisfies all cluster invariants."""
        comp = ["Li", "Li"]
        atoms = create_initial_cluster(
            comp,
            placement_radius_scaling=0.7,
            vacuum=6.0,
            rng=rng,
            mode=mode,
        )
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 2
        assert_cluster_valid(atoms, comp)
        cell = atoms.get_cell()
        assert cell.volume > 0.0
        assert not np.any(atoms.get_pbc())

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_mixed_composition_exact_match(self, mode, rng):
        """Test that mode produces exact element counts for mixed compositions."""
        comp = ["Pt", "Au", "Pt", "Au", "Pd"]
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert_cluster_valid(atoms, comp)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_produces_connected_cluster(self, mode, rng):
        """Test that mode produces connected clusters for multi-atom clusters."""
        comp = ["Pt"] * 6
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == 6
        assert is_cluster_connected(atoms)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_single_atom(self, mode, rng):
        """Test that mode handles single atom case."""
        comp = ["Pt"]
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == 1
        assert atoms.get_chemical_symbols() == ["Pt"]
        assert_cluster_valid(atoms, comp)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_two_atoms(self, mode, rng):
        """Test that mode handles two-atom case."""
        comp = ["Pt", "Au"]
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == 2
        assert_cluster_valid(atoms, comp)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_cell_properties_consistent(self, mode, rng):
        """Test that mode sets cell properties consistently."""
        comp = ["Pt"] * 5
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        cell = atoms.get_cell()
        assert cell is not None
        assert cell.shape == (3, 3)
        assert np.all(np.diag(cell) > 0)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_diversity_without_seed(self, mode, rng):
        """Test that mode produces diverse structures without fixed seed."""
        comp = ["Pt"] * 4
        sigs = []
        for _ in range(6):
            a = create_initial_cluster(comp, mode=mode, rng=rng)
            sigs.append(get_structure_signature(a))

        unique = set(sigs)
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

        with pytest.raises(SCGOValidationError):
            create_initial_cluster(
                comp,
                connectivity_factor=0.5,
                mode=mode,
                rng=rng,
            )

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    def test_mode_placement_radius_scaling_parameter(self, mode, rng):
        """Test that placement_radius_scaling parameter works for all modes."""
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
    @pytest.mark.parametrize("size", SMALL_SIZES)
    def test_mode_small_clusters(self, mode, size, rng):
        """Test mode on small cluster sizes."""
        comp = ["Pt"] * size
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == size
        assert_cluster_valid(atoms, comp)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize("size", MEDIUM_SIZES)
    @pytest.mark.slow
    def test_mode_medium_clusters(self, mode, size, rng):
        """Test mode on medium cluster sizes."""
        comp = ["Pt"] * size
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == size
        assert_cluster_valid(atoms, comp)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize("size", LARGE_SIZES)
    @pytest.mark.slow
    def test_mode_large_clusters(self, mode, size, rng):
        """Test mode on large cluster sizes."""
        comp = ["Pt"] * size
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert len(atoms) == size
        assert_cluster_valid(atoms, comp)


class TestInitializationModesReliability:
    """Reliability tests across modes using multiple seeds."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS)
    @pytest.mark.slow
    def test_mode_reliability_single_element(self, mode, seed):
        """Test mode reliability with single element across seeds."""
        comp = ["Pt"] * 8
        test_rng, _ = create_paired_rngs(seed)
        atoms = create_initial_cluster(comp, mode=mode, rng=test_rng)
        assert_cluster_valid(atoms, comp, check_connectivity=len(atoms) > 2)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS)
    @pytest.mark.slow
    def test_mode_reliability_mixed_composition(self, mode, seed):
        """Test mode reliability with mixed composition across seeds."""
        comp = ["Pt", "Au", "Pt", "Au", "Pt"]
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
