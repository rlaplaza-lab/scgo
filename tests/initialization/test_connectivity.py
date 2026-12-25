"""Tests for connectivity validation functionality.

This module tests the connectivity checking functions to ensure that
disjointed clusters are properly detected and handled.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from scgo.initialization import is_cluster_connected
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR

# Lenient connectivity factor for testing edge cases and threshold behavior
LENIENT_CONNECTIVITY_FACTOR = 2.0


class TestConnectivityValidation:
    """Test suite for connectivity validation functions."""

    def test_trivial_clusters_connected(
        self, empty_atoms, single_atom, pt2_atoms, pt3_atoms, pt4_tetrahedron
    ):
        """Empty, single-atom, dimer, triangle, and tetrahedron fixtures are connected."""
        for atoms in (empty_atoms, single_atom, pt2_atoms, pt3_atoms, pt4_tetrahedron):
            assert is_cluster_connected(atoms) is True

    @pytest.mark.parametrize(
        ("formula", "positions", "factor", "expected"),
        [
            ("Pt2", [[0, 0, 0], [10, 0, 0]], CONNECTIVITY_FACTOR, False),
            ("Pt3", [[0, 0, 0], [2.5, 0, 0], [5, 0, 0]], CONNECTIVITY_FACTOR, True),
            ("Pt3", [[0, 0, 0], [2.5, 0, 0], [10, 0, 0]], CONNECTIVITY_FACTOR, False),
            ("PtAu", [[0, 0, 0], [2.7, 0, 0]], CONNECTIVITY_FACTOR, True),
            ("PtAu", [[0, 0, 0], [10, 0, 0]], CONNECTIVITY_FACTOR, False),
            # Exact threshold & just beyond (Pt r_cov=1.36 -> 2*1.36*2.0=5.44 Å)
            ("Pt2", [[0, 0, 0], [5.44, 0, 0]], LENIENT_CONNECTIVITY_FACTOR, True),
            ("Pt2", [[0, 0, 0], [5.5, 0, 0]], LENIENT_CONNECTIVITY_FACTOR, False),
            ("Pt2", [[0, 0, 0], [6.0, 0, 0]], LENIENT_CONNECTIVITY_FACTOR, False),
            ("Pt2", [[0, 0, 0], [6.0, 0, 0]], 2.5, True),
            ("Pt2", [[0, 0, 0], [1.0, 0, 0]], 0.5, True),
            ("Pt2", [[0, 0, 0], [20.0, 0, 0]], 10.0, True),
            # Chain vs ring (square)
            (
                "Pt4",
                [[0, 0, 0], [2.5, 0, 0], [5, 0, 0], [7.5, 0, 0]],
                CONNECTIVITY_FACTOR,
                True,
            ),
            (
                "Pt4",
                [[0, 0, 0], [2.5, 0, 0], [2.5, 2.5, 0], [0, 2.5, 0]],
                CONNECTIVITY_FACTOR,
                True,
            ),
        ],
    )
    def test_connectivity_cases(self, formula, positions, factor, expected):
        """Connectivity matches covalent-radius bond threshold across geometries and factors."""
        atoms = Atoms(formula, positions=positions)
        assert is_cluster_connected(atoms, connectivity_factor=factor) is expected

    def test_3d_cubic_clusters_connected_and_disconnected(self):
        """3D cubic lattice is connected; adding a distant sub-cluster disconnects it."""
        positions = [
            [i * 2.5, j * 2.5, k * 2.5]
            for i in range(3)
            for j in range(3)
            for k in range(3)
        ]
        assert is_cluster_connected(Atoms("Pt27", positions=positions)) is True

        positions_disconnected = positions + [
            [i * 2.5 + 20, j * 2.5 + 20, k * 2.5 + 20]
            for i in range(2)
            for j in range(2)
            for k in range(2)
        ]
        assert (
            is_cluster_connected(Atoms("Pt35", positions=positions_disconnected))
            is False
        )

    def test_dict_connectivity_factor_per_pair(self):
        """Per-pair connectivity_factor dict controls specific element pairs."""
        # Pt-Au at 3.8 Å: beyond default 1.2*(1.36+1.36)=3.26 Å, inside 1.5*2.72=4.08 Å
        atoms = Atoms("PtAu", positions=[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]])
        assert is_cluster_connected(atoms, connectivity_factor=1.2) is False
        assert (
            is_cluster_connected(atoms, connectivity_factor={("Pt", "Au"): 1.5}) is True
        )


class TestConnectivityOptimization:
    """Tests for optimized connectivity check with KDTree."""

    def test_connectivity_large_cluster_connected_and_disconnected(self):
        """Large (>50 atom) FCC clusters exercise the KDTree connectivity path."""
        cluster1 = bulk("Pt", "fcc", a=4.0).repeat((4, 4, 4))
        cluster1.center()
        assert len(cluster1) > 50
        assert (
            is_cluster_connected(cluster1, connectivity_factor=CONNECTIVITY_FACTOR)
            is True
        )

        cluster2 = bulk("Pt", "fcc", a=4.0).repeat((4, 4, 4))
        cluster2.translate([50, 0, 0])
        combined = cluster1 + cluster2
        combined.center()
        assert (
            is_cluster_connected(combined, connectivity_factor=CONNECTIVITY_FACTOR)
            is False
        )

    @pytest.mark.parametrize("n", [48, 49, 50, 51, 52])
    def test_connectivity_boundary_small_large(self, n):
        """Connectivity is consistent across the 50-atom KDTree threshold."""
        repeat = int(np.ceil(n ** (1 / 3)))
        atoms = bulk("Pt", "fcc", a=4.0).repeat((repeat, repeat, repeat))[:n]
        atoms.center()
        assert (
            is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR) is True
        )

    @pytest.mark.slow
    def test_large_cluster_performance(self):
        """Large 125-atom FCC bulk cluster is connected."""
        atoms = bulk("Pt", "fcc", a=4.0).repeat((5, 5, 5))
        atoms.center()
        assert len(atoms) >= 100
        assert (
            is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR) is True
        )
