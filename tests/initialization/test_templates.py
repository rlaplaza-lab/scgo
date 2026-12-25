"""Tests for template structure generation, caching, growth, removal, and weights."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.cluster import Icosahedron
from ase.data import atomic_numbers, covalent_radii
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.initialization import initializers as initializers_module
from scgo.initialization import is_cluster_connected
from scgo.initialization import templates as templates_module
from scgo.initialization.geometry_helpers import (
    _cycle_composition_to_length,
    resolve_cluster_extent,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
    MIN_DISTANCE_FACTOR_DEFAULT,
    MULTI_ELEMENT_TEMPLATE_PENALTY,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    SYMMETRY_TEMPLATE_BASE_WEIGHT,
    TEMPLATE_BASE_WEIGHTS,
)
from scgo.initialization.initializers import (
    _apply_template_rotation_and_validate,
    _calculate_template_weight,
    _try_template_generation,
)
from scgo.initialization.templates import (
    _TEMPLATE_ROTATIONS_CACHE_NS,
    _VALID_TEMPLATE_TYPES_CACHE_NS,
    _find_valid_template_types,
    _generate_template_with_atom_adjustment,
    _get_or_create_rotated_variants,
    generate_template_matches,
    generate_template_structure,
    get_nearest_magic_number,
    grow_template_via_facets,
    is_near_magic_number,
    remove_atoms_from_vertices,
)
from scgo.system_types.connectivity_factor import (
    connectivity_factor_cache_key,
    normalize_connectivity_factor,
)
from scgo.utils.cache import get_global_cache
from scgo.utils.helpers import get_composition_counts
from tests.helpers import assert_cluster_valid, create_paired_rngs, positions_equal

# Template generation uses a more lenient connectivity factor
TEMPLATE_GENERATION_FACTOR = 2.5


def _assert_template_ok(
    atoms: Atoms | None, n_atoms: int, composition: Sequence[str] | None = None
) -> None:
    """Universal structural sanity for a generated template.

    Guards against "easy pass" bars that only check ``is not None`` / length:
    the structure must be a finite, correctly sized Atoms object whose symbols
    are a subset of the requested composition.
    """
    assert atoms is not None
    assert isinstance(atoms, Atoms)
    assert len(atoms) == n_atoms
    assert np.all(np.isfinite(atoms.get_positions()))
    if composition is not None:
        assert set(atoms.get_chemical_symbols()) <= set(composition)


class TestMagicNumberDetection:
    """Tests for magic number detection functions."""

    def test_get_nearest_magic_number_exact(self) -> None:
        """Test finding exact magic numbers."""
        assert get_nearest_magic_number(13) == 13
        assert get_nearest_magic_number(55) == 55
        assert get_nearest_magic_number(147) == 147

    def test_get_nearest_magic_number_near(self) -> None:
        """Test finding nearest magic number."""
        assert get_nearest_magic_number(14) == 13  # Closer to 13
        assert get_nearest_magic_number(56) == 55  # Closer to 55
        assert get_nearest_magic_number(20) == 20  # 20 is itself a magic number

    def test_is_near_magic_number_exact(self) -> None:
        """Test detection of exact magic numbers."""
        assert is_near_magic_number(13) is True
        assert is_near_magic_number(55) is True
        assert is_near_magic_number(147) is True

    def test_is_near_magic_number_within_tolerance(self) -> None:
        """Test detection within tolerance."""
        assert is_near_magic_number(14, tolerance=2) is True  # 13 + 1
        assert is_near_magic_number(12, tolerance=2) is True  # 13 - 1
        assert is_near_magic_number(57, tolerance=2) is True  # 55 + 2

    def test_is_near_magic_number_outside_tolerance(self) -> None:
        """Test detection outside tolerance."""
        assert (
            is_near_magic_number(1, tolerance=2) is False
        )  # 1 is distance 3 from 4, outside tolerance of 2
        assert (
            is_near_magic_number(16, tolerance=2) is False
        )  # 16 is distance 3 from 13, outside tolerance of 2
        assert (
            is_near_magic_number(67, tolerance=2) is False
        )  # 67 is distance 3 from 64, outside tolerance of 2
        assert (
            is_near_magic_number(100, tolerance=2) is False
        )  # 100 is distance 5 from 105, outside tolerance of 2


class TestIcosahedronGeneration:
    """Tests for icosahedral structure generation."""

    @pytest.mark.parametrize("n_atoms", [13, 55, 147])
    def test_generate_icosahedron_magic_numbers(
        self, n_atoms: int, rng: Generator
    ) -> None:
        """Test generation of magic number icosahedra."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    def test_generate_icosahedron_near_magic(self, rng: Generator) -> None:
        """Test generation near magic numbers."""
        # Test adding atoms
        atoms = generate_template_structure(
            ["Pt"], 20, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 20)

        # Test removing atoms
        atoms = generate_template_structure(
            ["Pt"], 50, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 50)

    def test_generate_icosahedron_multi_element(self, rng: Generator) -> None:
        """Test generation with multiple elements."""
        atoms = generate_template_structure(
            ["Pt", "Au"], 13, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 13, composition=["Pt", "Au"])
        assert atoms is not None
        symbols = atoms.get_chemical_symbols()
        assert get_composition_counts(symbols) == {"Pt": 7, "Au": 6}

    def test_generate_icosahedron_tuple_composition(self, rng: Generator) -> None:
        """Tuple compositions cycle to list[str] without crashing rng.shuffle."""
        cycled = _cycle_composition_to_length(("Pt", "Au"), 5)
        assert isinstance(cycled, list)
        assert cycled == ["Pt", "Au", "Pt", "Au", "Pt"]

        atoms = generate_template_structure(
            ("Pt", "Au"),  # type: ignore[arg-type]
            13,
            template_type="icosahedron",
            rng=rng,
        )
        _assert_template_ok(atoms, 13, composition=["Pt", "Au"])
        assert atoms is not None
        assert get_composition_counts(atoms.get_chemical_symbols()) == {
            "Pt": 7,
            "Au": 6,
        }

    def test_generate_icosahedron_empty_composition(self, rng: Generator) -> None:
        """Test that empty composition raises SCGOValidationError."""
        with pytest.raises(SCGOValidationError, match="empty composition"):
            generate_template_structure([], 13, template_type="icosahedron", rng=rng)

    def test_generate_icosahedron_zero_atoms(self, rng: Generator) -> None:
        """Test generation with zero atoms."""
        atoms = generate_template_structure(
            ["Pt"], 0, template_type="icosahedron", rng=rng
        )
        assert atoms is None

    def test_generate_icosahedron_reproducible(self) -> None:
        """Test that generation is reproducible with same seed."""
        rng1, rng2 = create_paired_rngs(42)

        atoms1 = generate_template_structure(
            ["Pt"], 20, template_type="icosahedron", rng=rng1
        )
        atoms2 = generate_template_structure(
            ["Pt"], 20, template_type="icosahedron", rng=rng2
        )

        assert atoms1 is not None
        assert atoms2 is not None
        # Positions should be the same (within numerical precision)
        assert np.allclose(atoms1.get_positions(), atoms2.get_positions())


class TestHcpElementTemplates:
    """ASE cluster templates must work for HCP reference-structure elements."""

    @pytest.mark.parametrize(
        "template_type",
        ["icosahedron", "decahedron", "octahedron"],
    )
    def test_ase_templates_work_for_hcp_element(
        self, template_type: str, rng: Generator
    ) -> None:
        atoms = generate_template_structure(
            ["Mg"], 13, template_type=template_type, rng=rng
        )
        _assert_template_ok(atoms, 13, composition=["Mg"])
        assert atoms is not None
        assert all(sym == "Mg" for sym in atoms.get_chemical_symbols())


class TestDecahedronGeneration:
    """Tests for decahedral structure generation."""

    @pytest.mark.parametrize("n_atoms", [7, 13, 23, 39, 55])
    def test_generate_decahedron_common_sizes(
        self, n_atoms: int, rng: Generator
    ) -> None:
        """Test generation of common decahedral sizes."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    def test_generate_decahedron_near_sizes(self, rng: Generator) -> None:
        """Test generation near common sizes."""
        atoms = generate_template_structure(
            ["Pt"], 25, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, 25)

    def test_generate_decahedron_multi_element(self, rng: Generator) -> None:
        """Test generation with multiple elements."""
        atoms = generate_template_structure(
            ["Pt", "Au"], 23, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, 23, composition=["Pt", "Au"])


class TestOctahedronGeneration:
    """Tests for octahedral structure generation."""

    @pytest.mark.parametrize("n_atoms", [6, 19, 44])
    def test_generate_octahedron_common_sizes(
        self, n_atoms: int, rng: Generator
    ) -> None:
        """Test generation of common octahedral sizes."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="octahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    @pytest.mark.parametrize("n_atoms", [18, 21])
    def test_generate_octahedron_near_sizes(self, n_atoms: int, rng: Generator) -> None:
        """Test generation near common octahedral sizes (non-magic)."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="octahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)


class TestTemplateStructureGeneration:
    """Tests for generic template structure generation."""

    @pytest.mark.parametrize("n_atoms", [13, 23])
    def test_generate_template_auto(self, n_atoms: int, rng: Generator) -> None:
        """Test auto-selection of icosahedral/decahedral templates."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="auto", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    @pytest.mark.parametrize(
        ("template_type", "n_atoms"),
        [("icosahedron", 13), ("decahedron", 23), ("octahedron", 19)],
    )
    def test_generate_template_explicit(
        self, template_type: str, n_atoms: int, rng: Generator
    ) -> None:
        """Test explicit polyhedral template selection."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type=template_type, rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    def test_generate_template_unknown_type(self, rng: Generator) -> None:
        """Test unknown template type."""
        atoms = generate_template_structure(
            ["Pt"], 13, template_type="unknown", rng=rng
        )
        assert atoms is None


class TestTemplateStructureProperties:
    """Tests for properties of generated template structures."""

    def test_template_has_correct_composition(self, rng: Generator) -> None:
        """Test that template has correct composition."""
        composition = ["Pt", "Au", "Pt", "Au"]
        n_atoms = 13
        atoms = generate_template_structure(
            composition, n_atoms, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms, composition=composition)
        assert atoms is not None
        # Should cycle through composition
        symbols = atoms.get_chemical_symbols()
        assert all(sym in ["Pt", "Au"] for sym in symbols)

    @pytest.mark.parametrize("n_atoms", [13, 55])
    def test_template_atoms_are_connected(self, n_atoms: int, rng: Generator) -> None:
        """Test that template atoms form a connected structure."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)
        assert atoms is not None
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)

    def test_template_no_clashes(self, rng: Generator) -> None:
        """Test that template has no atomic clashes."""
        atoms = generate_template_structure(
            ["Pt"], 13, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 13)
        assert atoms is not None

        positions = atoms.get_positions()
        symbols = atoms.get_chemical_symbols()

        # Check minimum distances
        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                distance = np.linalg.norm(positions[i] - positions[j])
                r_i = covalent_radii[atomic_numbers[symbols[i]]]
                r_j = covalent_radii[atomic_numbers[symbols[j]]]
                min_allowed = (r_i + r_j) * BLMIN_RATIO_DEFAULT
                assert distance >= min_allowed, (
                    f"Atoms {i} and {j} too close: {distance:.3f} < {min_allowed:.3f}"
                )


class TestTemplateEdgeCases:
    """Tests for edge cases in template generation."""

    def test_single_atom(self, rng: Generator) -> None:
        """Test generation of single atom."""
        atoms = generate_template_structure(["Pt"], 1, template_type="auto", rng=rng)
        assert atoms is not None
        assert len(atoms) == 1

    def test_very_small_cluster(self, rng: Generator) -> None:
        """Test generation of very small 3-atom cluster."""
        atoms = generate_template_structure(["Pt"], 3, template_type="auto", rng=rng)
        _assert_template_ok(atoms, 3, composition=["Pt"])

    def test_large_cluster(self, rng: Generator) -> None:
        """Test generation of large cluster."""
        atoms = generate_template_structure(["Pt"], 200, template_type="auto", rng=rng)
        _assert_template_ok(atoms, 200, composition=["Pt"])

    def test_symmetry_template_empty_or_zero_returns_none(self) -> None:
        """symmetry:<PG> returns None when composition is empty or n_atoms <= 0."""
        assert generate_template_structure([], 13, template_type="symmetry:Oh") is None
        assert (
            generate_template_structure(["Pt"], 0, template_type="symmetry:Oh") is None
        )
        assert (
            generate_template_structure(["Pt"], -3, template_type="symmetry:Oh") is None
        )

    def test_rotated_variants_return_defensive_copies(self) -> None:
        """Mutating a returned rotation variant must not corrupt the cache."""
        base = Atoms(
            "Pt3",
            positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.35, 2.34, 0.0]],
            cell=[20.0, 20.0, 20.0],
        )
        base.center()
        first = _get_or_create_rotated_variants(base, 20.0)
        original_pos = first[0].get_positions().copy()
        first[0].positions += 100.0
        first[0].symbols[0] = "Au"

        second = _get_or_create_rotated_variants(base, 20.0)
        assert np.allclose(second[0].get_positions(), original_pos)
        assert second[0].get_chemical_symbols() == ["Pt", "Pt", "Pt"]

    def test_many_atoms_to_add(self, rng: Generator) -> None:
        """Test adding many atoms to base structure."""
        # Start with 13-atom icosahedron, add 20 atoms
        atoms = generate_template_structure(
            ["Pt"], 33, template_type="icosahedron", rng=rng
        )
        assert atoms is not None
        assert len(atoms) == 33

    def test_many_atoms_to_remove(self, rng: Generator) -> None:
        """Test removing many atoms from base structure."""
        # Start with 55-atom icosahedron, remove 20 atoms
        atoms = generate_template_structure(
            ["Pt"], 35, template_type="icosahedron", rng=rng
        )
        assert atoms is not None
        assert len(atoms) == 35


class TestFindValidTemplateTypes:
    """Tests for finding valid template types."""

    def test_find_valid_types_magic_number(self, rng: Generator) -> None:
        """Test finding valid types for a magic number."""
        valid_types = _find_valid_template_types(13)
        assert isinstance(valid_types, list)
        assert len(valid_types) > 0
        assert "icosahedron" in valid_types
        # Note: cuboctahedron may be rejected if it becomes disconnected after adjustment
        # This is expected behavior with stricter connectivity validation

    def test_find_valid_types_non_magic(self) -> None:
        """Test finding valid types for non-magic number."""
        valid_types = _find_valid_template_types(25)
        assert valid_types == [
            "cuboctahedron",
            "decahedron",
            "icosahedron",
            "octahedron",
        ]

    def test_find_valid_types_zero_atoms(self) -> None:
        """Test finding valid types for zero atoms."""
        valid_types = _find_valid_template_types(0)
        assert valid_types == []

    @pytest.mark.slow
    def test_find_valid_types_very_large(self) -> None:
        """Test finding valid types for very large cluster."""
        valid_types = _find_valid_template_types(600)
        assert valid_types == [
            "cuboctahedron",
            "decahedron",
            "icosahedron",
            "octahedron",
        ]

    def test_find_valid_types_reproducible(self) -> None:
        """Test that finding valid types is reproducible across fresh cache probes."""
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        types1 = _find_valid_template_types(13)
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        types2 = _find_valid_template_types(13)
        assert len(types1) > 0
        assert types1 == types2

    def test_find_valid_types_singleflight_by_n_atoms(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Concurrent same-size requests share one probe computation."""
        call_count = 0
        call_lock = Lock()

        def _fake_generator(
            composition: list[str],
            n_atoms: int,
            rng: np.random.Generator | None = None,
            connectivity_factor: float = CONNECTIVITY_FACTOR,
        ) -> Atoms:
            _ = (composition, rng, connectivity_factor)
            nonlocal call_count
            with call_lock:
                call_count += 1
            return Atoms(symbols=["Pt"] * n_atoms, positions=np.zeros((n_atoms, 3)))

        monkeypatch.setattr(
            templates_module, "_TEMPLATE_GENERATORS", {"fake": _fake_generator}
        )
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        try:
            with ThreadPoolExecutor(max_workers=8) as ex:
                futures = [ex.submit(_find_valid_template_types, 13) for _ in range(24)]
                results = [f.result() for f in futures]

            assert all(r == ["fake"] for r in results)
            assert call_count == 1
        finally:
            get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)


class TestTemplateConnectivity:
    """Connectivity tests for polyhedral and ASE template structures."""

    @pytest.mark.parametrize("n_atoms", [12, 13])
    def test_cuboctahedron_connected(self, n_atoms: int, rng: Generator) -> None:
        """Cuboctahedron for 12 or 13 atoms is connected within connectivity threshold."""
        atoms = generate_template_structure(
            ["Pt"] * n_atoms,
            n_atoms,
            template_type="cuboctahedron",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        _assert_template_ok(atoms, n_atoms)
        assert atoms is not None
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR), (
            f"Cuboctahedron with {n_atoms} atoms should be connected"
        )

    def test_truncated_octahedron_connected(self, rng: Generator) -> None:
        """Truncated octahedron for 24 atoms is connected within connectivity threshold."""
        atoms = generate_template_structure(
            ["Pt"] * 24,
            24,
            template_type="truncated_octahedron",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        _assert_template_ok(atoms, 24)
        assert atoms is not None
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR), (
            "Truncated octahedron with 24 atoms should be connected"
        )

    @pytest.mark.parametrize(
        "template_type,n_atoms",
        [
            ("icosahedron", 13),
            ("icosahedron", 19),
            ("decahedron", 23),
            ("octahedron", 19),
        ],
    )
    def test_ase_templates_connected(
        self, template_type: str, n_atoms: int, rng: Generator
    ) -> None:
        """ASE templates (icosahedron, decahedron, octahedron) are connected after rescale."""
        comp = ["Pt"] * n_atoms
        atoms = generate_template_structure(
            comp,
            n_atoms,
            template_type=template_type,
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        _assert_template_ok(atoms, n_atoms)
        assert atoms is not None
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR), (
            f"{template_type} with {n_atoms} atoms should be connected after rescaling"
        )


class TestGenerateAllExactTemplateMatches:
    """Tests for generating all exact template matches."""

    def test_generate_all_exact_matches_magic_number(self, rng: Generator) -> None:
        """Test generating all exact matches for a magic number."""
        matches = generate_template_matches(
            ["Pt"] * 13, 13, rng, include_exact=True, include_near=False
        )
        assert isinstance(matches, list)
        assert len(matches) > 0
        # Should have multiple template types for 13 atoms
        assert len(matches) >= 2  # At least icosahedron and cuboctahedron
        for atoms in matches:
            _assert_template_ok(atoms, 13)

    def test_generate_all_exact_matches_non_magic(self, rng: Generator) -> None:
        """Non-magic sizes emit no exact polyhedral templates (only symmetry:* if any)."""
        matches = generate_template_matches(
            ["Pt"] * 25, 25, rng, include_exact=True, include_near=False
        )
        assert all(
            str(m.info.get("template_type", "")).startswith("symmetry:")
            for m in matches
        )

    def test_generate_all_exact_matches_zero_atoms(self, rng: Generator) -> None:
        """Test generating all exact matches for zero atoms."""
        matches = generate_template_matches(
            [], 0, rng, include_exact=True, include_near=False
        )
        assert isinstance(matches, list)
        assert len(matches) == 0

    def test_generate_all_exact_matches_multi_element(self, rng: Generator) -> None:
        """Test generating all exact matches with multi-element composition."""
        matches = generate_template_matches(
            ["Pt", "Au"] * 7, 13, rng, include_exact=True, include_near=False
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 13, composition=["Pt", "Au"])
            assert type(atoms) is Atoms

    @pytest.mark.parametrize("n_atoms", [12, 13])
    def test_generate_exact_matches_short_pattern_composition(
        self, n_atoms: int, rng: Generator
    ) -> None:
        """Short pattern ['Pt', 'Au'] with magic n_atoms=12/13 cycles cleanly and never truncates."""
        matches = generate_template_matches(
            ["Pt", "Au"], n_atoms, rng, include_exact=True, include_near=False
        )
        assert len(matches) > 0
        expected_symbols = (["Pt", "Au"] * n_atoms)[:n_atoms]
        for atoms in matches:
            _assert_template_ok(atoms, n_atoms, composition=["Pt", "Au"])
            assert atoms.get_chemical_symbols() == expected_symbols
            assert type(atoms) is Atoms

    def test_generate_all_exact_matches_empty_composition(self, rng: Generator) -> None:
        """Test that empty composition returns empty list (no valid templates)."""
        matches = generate_template_matches(
            [], 13, rng, include_exact=True, include_near=False
        )
        assert matches == []

    def test_generate_all_exact_matches_large_size(self, rng: Generator) -> None:
        """Test generating all exact matches for large size."""
        matches = generate_template_matches(
            ["Pt"] * 147, 147, rng, include_exact=True, include_near=False
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 147)

    def test_generate_all_exact_matches_reproducible(self) -> None:
        """Test that generating all exact matches is reproducible."""
        rng1, rng2 = create_paired_rngs(42)
        matches1 = generate_template_matches(
            ["Pt"] * 13, 13, rng1, include_exact=True, include_near=False
        )
        matches2 = generate_template_matches(
            ["Pt"] * 13, 13, rng2, include_exact=True, include_near=False
        )
        assert len(matches1) == len(matches2)
        assert len(matches1) > 0
        for m1, m2 in zip(matches1, matches2, strict=True):
            assert positions_equal(m1, m2)


class TestGenerateNearMatchTemplates:
    """Tests for generating near-match templates."""

    def test_generate_near_matches_within_tolerance(self, rng: Generator) -> None:
        """Test generating near matches within tolerance (14 is near magic 13, 18 near 19)."""
        for n_atoms in (14, 18):
            matches = generate_template_matches(
                ["Pt"] * n_atoms,
                n_atoms,
                rng=rng,
                connectivity_factor=TEMPLATE_GENERATION_FACTOR,
                include_exact=False,
                include_near=True,
            )
            assert is_near_magic_number(n_atoms)
            assert len(matches) > 0
            for atoms in matches:
                _assert_template_ok(atoms, n_atoms, composition=["Pt"])

    def test_generate_near_matches_outside_tolerance_returns_empty(
        self, rng: Generator
    ) -> None:
        """Sizes far from any magic number must not produce near-match templates."""
        # Nearest magic to 100 is outside MAGIC_NUMBER_TOLERANCE (=2).
        assert is_near_magic_number(100) is False
        matches = generate_template_matches(
            ["Pt"] * 100,
            100,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
            include_exact=False,
            include_near=True,
        )
        assert matches == []

    def test_generate_near_matches_exact_magic(self, rng: Generator) -> None:
        """Exact magic numbers return empty when include_exact=False, include_near=True."""
        for n_atoms in (12, 13):
            matches = generate_template_matches(
                ["Pt"] * n_atoms,
                n_atoms,
                rng=rng,
                connectivity_factor=TEMPLATE_GENERATION_FACTOR,
                include_exact=False,
                include_near=True,
            )
            assert matches == []

    def test_generate_near_matches_no_nearby_magic(self, rng: Generator) -> None:
        """Sizes outside MAGIC_NUMBER_TOLERANCE (e.g. 16) return empty near matches."""
        assert is_near_magic_number(16) is False
        matches = generate_template_matches(
            ["Pt"] * 16,
            16,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
            include_exact=False,
            include_near=True,
        )
        assert matches == []

    def test_generate_near_matches_multi_element(self, rng: Generator) -> None:
        """Test generating near matches with multi-element composition."""
        matches = generate_template_matches(
            ["Pt", "Au"] * 7,
            14,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
            include_exact=False,
            include_near=True,
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 14, composition=["Pt", "Au"])
            assert atoms.get_chemical_symbols() == ["Pt", "Au"] * 7

    def test_generate_near_matches_short_pattern_composition(
        self, rng: Generator
    ) -> None:
        """Short pattern ['Pt', 'Au'] with near-magic n_atoms=14 cycles cleanly."""
        matches = generate_template_matches(
            ["Pt", "Au"],
            14,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
            include_exact=False,
            include_near=True,
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 14, composition=["Pt", "Au"])
            assert atoms.get_chemical_symbols() == ["Pt", "Au"] * 7
            assert type(atoms) is Atoms

    def test_generate_near_matches_connectivity_failure(self, rng: Generator) -> None:
        """Test that connectivity failures are handled gracefully."""
        STRICT_FACTOR = 1.0
        matches = generate_template_matches(
            ["Pt"] * 14,
            14,
            rng=rng,
            connectivity_factor=STRICT_FACTOR,
            include_exact=False,
            include_near=True,
        )
        assert isinstance(matches, list)
        for atoms in matches:
            _assert_template_ok(atoms, 14, composition=["Pt"])
            assert is_cluster_connected(atoms, connectivity_factor=STRICT_FACTOR)

    def test_generate_near_matches_cell_side(self, rng: Generator) -> None:
        """Test generating near matches with custom cell side."""
        matches = generate_template_matches(
            ["Pt"] * 14,
            14,
            rng=rng,
            cell_side=30.0,
            include_exact=False,
            include_near=True,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 14, composition=["Pt"])
            assert np.allclose(atoms.cell.lengths(), [30.0, 30.0, 30.0])


class TestGenerateTemplateWithAtomAdjustment:
    """Tests for template generation with atom adjustment."""

    def test_adjustment_exact_match(self, rng: Generator) -> None:
        """Test adjustment when base and target are the same."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=13,
            composition=["Pt"] * 13,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 13
        assert result.info.get("template_type") == "icosahedron"

    def test_adjustment_add_atoms(self, rng: Generator) -> None:
        """Test adjustment when adding atoms (len(atoms_to_add) == n_diff case)."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=15,
            composition=["Pt"] * 15,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
        )
        assert result is not None, "add-atoms 13->15 Pt should succeed with fixed RNG"
        assert len(result) == 15

    def test_adjustment_remove_atoms(self, rng: Generator) -> None:
        """Test adjustment when removing atoms."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=55,
            target_n_atoms=50,
            composition=["Pt"] * 50,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 50

    def test_adjustment_invalid_template_type(self, rng: Generator) -> None:
        """Test adjustment with invalid template type."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="invalid_type",
            base_n_atoms=13,
            target_n_atoms=13,
            composition=["Pt"] * 13,
            rng=rng,
        )
        assert result is None

    def test_adjustment_base_generation_fails(self, rng: Generator) -> None:
        """Test adjustment when base template generation fails."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="tetrahedron",
            base_n_atoms=1,  # Tetrahedron requires 4 atoms -> base generator returns None
            target_n_atoms=1,
            composition=["Pt"],
            rng=rng,
        )
        assert result is None

    def test_adjustment_many_atoms_to_add(self, rng: Generator) -> None:
        """Test adjustment when adding many atoms."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=30,
            composition=["Pt"] * 30,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
        )
        _assert_template_ok(result, 30, composition=["Pt"])

    def test_adjustment_many_atoms_to_remove(self, rng: Generator) -> None:
        """Test adjustment when removing many atoms."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=55,
            target_n_atoms=50,
            composition=["Pt"] * 50,
            rng=rng,
        )
        _assert_template_ok(result, 50, composition=["Pt"])

    def test_adjustment_multi_element(self, rng: Generator) -> None:
        """Grow icosahedron 13->15 with Pt/Au via grow_template_via_facets."""
        target_composition = ["Pt", "Au"] * 8  # 16 elements, will be truncated to 15
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=15,
            composition=target_composition,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
        )
        expected = target_composition[:15]
        _assert_template_ok(result, 15, composition=expected)
        assert result is not None
        assert get_composition_counts(
            result.get_chemical_symbols()
        ) == get_composition_counts(expected)
        assert is_cluster_connected(
            result, connectivity_factor=TEMPLATE_GENERATION_FACTOR
        )

    def test_adjustment_zero_atoms(self, rng: Generator) -> None:
        """Test adjustment with zero atoms returns None."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=0,
            composition=[],
            rng=rng,
        )
        assert result is None


TRIANGLE_POSITIONS = [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.35, 2.34, 0.0]]
CELL_SIDE = 20.0
STRICT_FACTOR = 0.3
LENIENT_FACTOR = CONNECTIVITY_FACTOR
MULTI_ELEMENT_COMPOSITION_8 = ["Pt"] * 4 + ["Au"] * 4


def _rotation_cache_keys() -> list[Any]:
    """Return the keys currently stored in the template-rotation namespace."""
    cache = get_global_cache()
    return [
        key[1]
        for key in list(cache._cache.keys())
        if key[0] == _TEMPLATE_ROTATIONS_CACHE_NS
    ]


def _rotate(atoms: Atoms, seed: int = 0) -> Atoms | None:
    """Run the cached rotation/validation helper on ``atoms``."""
    return _apply_template_rotation_and_validate(
        atoms,
        CELL_SIDE,
        np.random.default_rng(seed),
        MIN_DISTANCE_FACTOR_DEFAULT,
        CONNECTIVITY_FACTOR,
    )


@pytest.mark.requires_cache_isolation
class TestRotationCacheKey:
    """Distinct compositions use distinct template-rotation cache entries."""

    def test_pt3_and_au3_use_distinct_cache_keys(self) -> None:
        """Identical geometries with different elements get different keys."""
        assert _rotate(Atoms("Pt3", positions=TRIANGLE_POSITIONS)) is not None
        keys_after_pt = _rotation_cache_keys()
        assert len(keys_after_pt) == 1

        assert _rotate(Atoms("Au3", positions=TRIANGLE_POSITIONS)) is not None
        keys_after_au = _rotation_cache_keys()

        assert len(keys_after_au) == 2, (
            "Pt3 and Au3 share a distance signature and collided in the "
            f"rotation cache: {keys_after_au}"
        )
        assert len(set(keys_after_au)) == 2

    def test_cached_rotations_keep_their_composition(self) -> None:
        """A cache hit never swaps the chemical symbols of the template."""
        pt_result = _rotate(Atoms("Pt3", positions=TRIANGLE_POSITIONS))
        au_result = _rotate(Atoms("Au3", positions=TRIANGLE_POSITIONS))

        assert pt_result is not None
        assert au_result is not None
        assert set(pt_result.get_chemical_symbols()) == {"Pt"}
        assert set(au_result.get_chemical_symbols()) == {"Au"}

    def test_same_composition_reuses_cache_entry(self) -> None:
        """Repeating the same template does not add a second cache entry."""
        _rotate(Atoms("Pt3", positions=TRIANGLE_POSITIONS))
        _rotate(Atoms("Pt3", positions=TRIANGLE_POSITIONS), seed=1)

        assert len(_rotation_cache_keys()) == 1

    def test_cell_side_still_part_of_key(self) -> None:
        """The cell side remains part of the cache key."""
        atoms = Atoms("Pt3", positions=TRIANGLE_POSITIONS)
        _apply_template_rotation_and_validate(
            atoms,
            CELL_SIDE,
            np.random.default_rng(0),
            MIN_DISTANCE_FACTOR_DEFAULT,
            CONNECTIVITY_FACTOR,
        )
        _apply_template_rotation_and_validate(
            atoms,
            CELL_SIDE + 5.0,
            np.random.default_rng(0),
            MIN_DISTANCE_FACTOR_DEFAULT,
            CONNECTIVITY_FACTOR,
        )

        assert len(_rotation_cache_keys()) == 2


def _cache_key(n_atoms: int, factor: Any, comp_sig: Any = None) -> tuple[Any, ...]:
    cf_key = connectivity_factor_cache_key(normalize_connectivity_factor(factor))
    if comp_sig is not None:
        return (n_atoms, cf_key, comp_sig)
    return (n_atoms, cf_key)


def _valid_type_cache_keys() -> set[Any]:
    cache = get_global_cache()
    return {
        key[1]
        for key in list(cache._cache.keys())
        if key[0] == _VALID_TEMPLATE_TYPES_CACHE_NS
    }


@pytest.fixture(autouse=False)
def isolated_template_cache() -> Iterator[None]:
    """Give a test a clean valid-template-types cache namespace."""
    cache = get_global_cache()
    cache.clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
    yield
    cache.clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)


@pytest.mark.usefixtures("isolated_template_cache")
class TestConnectivityFactorCacheKey:
    """The valid-template-types cache key distinguishes connectivity factors."""

    def test_cache_key_includes_connectivity_factor(self) -> None:
        """Two factors produce two cache entries, not one."""
        _find_valid_template_types(8, STRICT_FACTOR)
        _find_valid_template_types(8, LENIENT_FACTOR)

        assert _valid_type_cache_keys() == {
            _cache_key(8, STRICT_FACTOR),
            _cache_key(8, LENIENT_FACTOR),
        }

    def test_repeated_calls_reuse_the_same_entry(self) -> None:
        """The same factor hits the cache instead of re-probing."""
        first = _find_valid_template_types(8, STRICT_FACTOR)
        second = _find_valid_template_types(8, STRICT_FACTOR)

        assert first == second
        assert _valid_type_cache_keys() == {_cache_key(8, STRICT_FACTOR)}

    def test_default_factor_matches_explicit_default(self) -> None:
        """Omitting the factor is equivalent to passing the default."""
        implicit = _find_valid_template_types(13)
        explicit = _find_valid_template_types(13, CONNECTIVITY_FACTOR)

        assert implicit == explicit
        assert _valid_type_cache_keys() == {_cache_key(13, CONNECTIVITY_FACTOR)}

    def test_dict_factor_gets_its_own_cache_entry(self) -> None:
        """Element/pair dicts do not collide with a global float key."""
        _find_valid_template_types(8, 1.4)
        _find_valid_template_types(8, {"Pt": 1.4})
        assert _valid_type_cache_keys() == {
            _cache_key(8, 1.4),
            _cache_key(8, {"Pt": 1.4}),
        }

    def test_non_global_factor_probes_with_caller_elements(self) -> None:
        """Per-element dict factors probe with caller elements rather than hardcoded Pt."""
        factor = {"Au": 1.5, "Pt": 0.3}
        au_types = set(_find_valid_template_types(8, factor, composition=["Au"] * 8))
        pt_types = set(_find_valid_template_types(8, factor, composition=["Pt"] * 8))
        assert len(au_types) > len(pt_types)


@pytest.mark.usefixtures("isolated_template_cache")
class TestConnectivityFactorAffectsValidity:
    """Stricter connectivity factors invalidate wider-spaced template types."""

    def test_strict_factor_yields_fewer_valid_types(self) -> None:
        """The strict probe is a strict subset of the lenient probe for 8 atoms."""
        strict = set(_find_valid_template_types(8, STRICT_FACTOR))
        lenient = set(_find_valid_template_types(8, LENIENT_FACTOR))

        assert strict != lenient
        assert strict < lenient

    def test_moderate_factor_difference_is_visible(self) -> None:
        """Two plausible factors give different validity sets for 20 atoms."""
        stricter = set(_find_valid_template_types(20, 0.8))
        default = set(_find_valid_template_types(20, LENIENT_FACTOR))

        assert stricter != default

    def test_cached_strict_result_does_not_leak_to_default(self) -> None:
        """A strict probe cached first does not poison the default probe."""
        strict = _find_valid_template_types(8, STRICT_FACTOR)
        default = _find_valid_template_types(8)

        assert strict != default
        assert len(default) > len(strict)


class TestDictConnectivityFactorOnCustomTemplates:
    """Dict and NormalizedConnectivityFactor work on custom polyhedra."""

    @pytest.mark.parametrize(
        "template_type,n_atoms",
        [
            ("cuboctahedron", 12),
            ("cuboctahedron", 13),
            ("truncated_octahedron", 24),
        ],
    )
    @pytest.mark.parametrize(
        "cf",
        [
            {"Pt": 1.25},
            normalize_connectivity_factor({"Pt": 1.25, "Au": 1.3}),
        ],
    )
    def test_custom_polyhedra_accept_dict_and_normalized_factor(
        self, template_type: str, n_atoms: int, cf: Any, rng: Generator
    ) -> None:
        atoms = generate_template_structure(
            ["Pt"] * n_atoms,
            n_atoms,
            template_type=template_type,
            rng=rng,
            connectivity_factor=cf,
        )
        assert atoms is not None
        assert len(atoms) == n_atoms
        assert is_cluster_connected(atoms, connectivity_factor=cf)


class TestGenerateTemplateMatchesForwardsFactor:
    """``generate_template_matches`` forwards its connectivity factor into the probe."""

    def test_factor_is_forwarded_to_probe(
        self, monkeypatch: pytest.MonkeyPatch, rng: Generator
    ) -> None:
        """The connectivity factor and target symbols reach _find_valid_template_types."""
        seen: list[tuple[Any, ...]] = []

        def _spy(
            n_atoms: int,
            connectivity_factor: Any = CONNECTIVITY_FACTOR,
            composition: Any = None,
        ) -> list[str]:
            seen.append((n_atoms, connectivity_factor, composition))
            return []

        monkeypatch.setattr(templates_module, "_find_valid_template_types", _spy)

        generate_template_matches(
            composition=["Pt"] * 13,
            n_atoms=13,
            rng=rng,
            cell_side=20.0,
            connectivity_factor=2.5,
        )

        assert seen == [(13, 2.5, ["Pt"] * 13)]


def test_grow_template_logs_discovery_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rng: Generator,
) -> None:
    """When template growth cannot generate facet positions, a discovery debug message is logged."""

    def fake_generate_batch_positions_on_convex_hull(
        *args: Any, **kwargs: Any
    ) -> list[np.ndarray]:
        _ = (args, kwargs)
        return []

    monkeypatch.setattr(
        templates_module,
        "_generate_batch_positions_on_convex_hull",
        fake_generate_batch_positions_on_convex_hull,
    )

    base = Icosahedron("Pt", 2)
    base.center()
    base.set_cell([30.0, 30.0, 30.0])
    comp = ["Pt"] * 20

    caplog.set_level(logging.DEBUG)
    result = grow_template_via_facets(
        base,
        comp,
        placement_radius_scaling=templates_module.PLACEMENT_RADIUS_SCALING_DEFAULT,
        cell_side=30.0,
        rng=rng,
        min_distance_factor=templates_module.BLMIN_RATIO_DEFAULT,
        connectivity_factor=templates_module.CONNECTIVITY_FACTOR,
    )

    assert result is None
    assert any("discovery failure" in r.getMessage() for r in caplog.records)


def test_shrink_refuses_large_removal_logs_debug(
    caplog: pytest.LogCaptureFixture, rng: Generator
) -> None:
    """Shrinking by >= 50% of the base template is declined with a DEBUG message."""
    caplog.set_level(logging.DEBUG)
    result = _generate_template_with_atom_adjustment(
        base_template_type="icosahedron",
        base_n_atoms=13,
        target_n_atoms=4,
        composition=["Pt"] * 4,
        rng=rng,
        cell_side=20.0,
    )
    assert result is None
    assert any("Template shrink refused" in r.getMessage() for r in caplog.records)


def test_validate_and_add_template_logs_validation_drop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Validation rejects emit DEBUG with the validation error message."""

    def fake_validate_cluster(*args: Any, **kwargs: Any) -> tuple[Atoms, bool, str]:
        _ = (args, kwargs)
        return Atoms("Pt"), False, "clash detected"

    monkeypatch.setattr(templates_module, "validate_cluster", fake_validate_cluster)
    caplog.set_level(logging.DEBUG)
    results: list[Atoms] = []
    ok = templates_module._validate_and_add_template(
        atoms=Atoms("Pt"),
        results=results,
        template_type="icosahedron",
        template_description="for 1 atoms",
        min_distance_factor=templates_module.BLMIN_RATIO_DEFAULT,
        connectivity_factor=templates_module.CONNECTIVITY_FACTOR,
    )
    assert ok is False
    assert results == []
    assert any(
        "Template validation failed" in r.getMessage()
        and "clash detected" in r.getMessage()
        for r in caplog.records
    )


class TestRemoveAtomsFromVertices:
    """Tests for vertex-based bulk removal."""

    def test_remove_exact_match(self, rng: Generator) -> None:
        """Remove few atoms with target composition (single round)."""
        base = Icosahedron("Pt", 2)  # 13 atoms
        base.center()
        comp = ["Pt"] * 10
        result = remove_atoms_from_vertices(
            base,
            3,
            target_composition=comp,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert_cluster_valid(result, comp)

    def test_remove_with_composition(self, rng: Generator) -> None:
        """Vertex removal preserves exact composition."""
        base = Icosahedron("Pt", 3)  # 55 atoms
        base.center()
        comp = ["Pt"] * 50
        result = remove_atoms_from_vertices(
            base,
            5,
            target_composition=comp,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert_cluster_valid(result, comp)

    def test_remove_multi_round(self, rng: Generator) -> None:
        """Multi-round removal when n_remove exceeds vertices (55 -> 35)."""
        base = Icosahedron("Pt", 3)
        base.center()
        comp = ["Pt"] * 35
        result = remove_atoms_from_vertices(
            base,
            20,
            target_composition=comp,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 35

    def test_remove_no_composition(self, rng: Generator) -> None:
        """Vertex removal without target_composition."""
        base = Icosahedron("Pt", 2)
        base.center()
        result = remove_atoms_from_vertices(
            base,
            3,
            target_composition=None,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 10

    def test_remove_zero_returns_copy(self, rng: Generator) -> None:
        """Removing zero atoms returns copy of cluster."""
        base = Icosahedron("Pt", 2)
        base.center()
        result = remove_atoms_from_vertices(
            base, 0, connectivity_factor=CONNECTIVITY_FACTOR, rng=rng
        )
        assert result is not None
        assert len(result) == len(base)
        assert result is not base

    def test_remove_fewer_than_four_atoms_returns_none(self, rng: Generator) -> None:
        """Cluster with <4 atoms cannot use vertex removal (no hull)."""
        base = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 1.73, 0]])
        result = remove_atoms_from_vertices(
            base,
            1,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            rng=rng,
        )
        assert result is None

    def test_remove_too_many_raises(self, rng: Generator) -> None:
        """Removing >= len(cluster) raises SCGOValidationError."""
        base = Icosahedron("Pt", 2)
        base.center()
        with pytest.raises(SCGOValidationError, match="Cannot remove"):
            remove_atoms_from_vertices(
                base,
                13,
                connectivity_factor=CONNECTIVITY_FACTOR,
                rng=rng,
            )

    def test_remove_checks_all_eligible_vertices_before_slicing(
        self, rng: Generator
    ) -> None:
        """If the first-ranked eligible vertex is an articulation point, another safe vertex is chosen."""
        base = Atoms(
            "Pt4AuPtAu",
            positions=[
                [0.0, 0.0, 0.0],
                [2.7, 0.0, 0.0],
                [1.35, 2.34, 0.0],
                [1.35, 0.78, 2.2],
                [-2.7, 0.0, 0.0],
                [-5.4, 0.0, 0.0],
                [2.7, 2.34, 0.0],
            ],
        )
        target = ["Pt"] * 5 + ["Au"]
        result = remove_atoms_from_vertices(
            base,
            1,
            target_composition=target,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert_cluster_valid(result, target)


class TestGrowTemplateViaFacets:
    """Tests for facet-based bulk template growth."""

    def test_grow_single_round(self, rng: Generator) -> None:
        """Add atoms in single round when facets suffice (13 -> 20)."""
        base = Icosahedron("Pt", 2)
        base.center()
        base.set_cell([30.0, 30.0, 30.0])
        comp = ["Pt"] * 20
        result = grow_template_via_facets(
            base,
            comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert result is not None
        assert_cluster_valid(result, comp)

    def test_grow_multi_round(self, rng: Generator) -> None:
        """Multi-round growth when more atoms than facets (13 -> 30)."""
        base = Icosahedron("Pt", 2)
        base.center()
        base.set_cell([30.0, 30.0, 30.0])
        comp = ["Pt"] * 30
        result = grow_template_via_facets(
            base,
            comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert result is not None
        assert_cluster_valid(result, comp)

    def test_grow_fallback_under_four_atoms(self, rng: Generator) -> None:
        """Seed with <4 atoms falls back to grow_from_seed."""
        base = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])
        base.set_cell([30.0, 30.0, 30.0])
        comp = ["Pt"] * 6
        result = grow_template_via_facets(
            base,
            comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert result is not None
        assert_cluster_valid(result, comp)

    def test_grow_nothing_to_add_returns_base(self, rng: Generator) -> None:
        """When target equals seed composition, return updated base."""
        base = Icosahedron("Pt", 2)
        base.center()
        base.set_cell([30.0, 30.0, 30.0])
        comp = ["Pt"] * 13
        result = grow_template_via_facets(
            base,
            comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert result is not None
        assert len(result) == 13


class TestTemplateWeightNonNegative:
    """Per-template weights stay strictly positive across single and multi-element runs."""

    @pytest.mark.parametrize(
        "template_type", [*sorted(TEMPLATE_BASE_WEIGHTS), "symmetry:Cs", "symmetry:Oh"]
    )
    @pytest.mark.parametrize("total_candidates", [1, 2, 3, 5, 10])
    def test_weight_positive_for_multi_element(
        self, template_type: str, total_candidates: int
    ) -> None:
        """Multi-element runs keep every template type (including symmetry:*) positive."""
        counts = {template_type: total_candidates}
        weight = _calculate_template_weight(
            template_type,
            n_unique_elements=2,
            template_type_counts=counts,
            total_candidates=total_candidates,
        )
        assert weight > 0.0

    def test_low_base_weight_types_stay_positive_and_discounted(self) -> None:
        """Low-base templates (cube, tetrahedron, symmetry:*) stay >0 and discounted."""
        counts = {"cube": 1, "symmetry:Cs": 1, "icosahedron": 1}
        for template_type in ("cube", "symmetry:Cs", "icosahedron"):
            single_w = _calculate_template_weight(
                template_type,
                n_unique_elements=1,
                template_type_counts=counts,
                total_candidates=3,
            )
            multi_w = _calculate_template_weight(
                template_type,
                n_unique_elements=2,
                template_type_counts=counts,
                total_candidates=3,
            )
            assert multi_w > 0.0
            assert multi_w == pytest.approx(single_w * MULTI_ELEMENT_TEMPLATE_PENALTY)

        sym_w = _calculate_template_weight(
            "symmetry:Cs",
            n_unique_elements=2,
            template_type_counts={"symmetry:Cs": 1},
            total_candidates=1,
        )
        assert sym_w == pytest.approx(
            SYMMETRY_TEMPLATE_BASE_WEIGHT * MULTI_ELEMENT_TEMPLATE_PENALTY
        )

    def test_weights_form_valid_probability_vector(self) -> None:
        """Weights from a mixed pool normalize to a valid probability vector."""
        counts = {"cube": 1, "icosahedron": 1}
        weights = [
            _calculate_template_weight(
                template_type,
                n_unique_elements=2,
                template_type_counts=counts,
                total_candidates=2,
            )
            for template_type in ("cube", "icosahedron")
        ]
        total = sum(weights)
        assert total > 0
        probabilities = [w / total for w in weights]

        local_rng = np.random.default_rng(0)
        selected = int(local_rng.choice(len(probabilities), p=probabilities))
        assert 0 <= selected < len(probabilities)

    def test_single_element_weights_unchanged(self) -> None:
        """Single-element runs keep the unpenalized weight."""
        weight = _calculate_template_weight(
            "cube",
            n_unique_elements=1,
            template_type_counts={"cube": 1},
            total_candidates=1,
        )
        assert weight == pytest.approx(TEMPLATE_BASE_WEIGHTS["cube"])


class TestTemplateSelectionWithLowBasePool:
    """End-to-end selection with a pool dominated by low-base template types."""

    def _restricted_candidates(self) -> list[Atoms]:
        """Return a two-template pool containing the low-base ``cube`` type."""
        local_rng = np.random.default_rng(7)
        candidates = generate_template_matches(
            composition=MULTI_ELEMENT_COMPOSITION_8,
            n_atoms=8,
            rng=local_rng,
            cell_side=20.0,
        )
        by_type = {c.info.get("template_type"): c for c in candidates}
        assert "cube" in by_type, "expected a cube template for 8 atoms"
        assert "icosahedron" in by_type, "expected an icosahedron template for 8 atoms"
        return [by_type["cube"], by_type["icosahedron"]]

    def test_multi_element_template_generation_does_not_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Weighted selection succeeds when a low-base template is in the pool."""
        restricted = self._restricted_candidates()

        def _fake_matches(*_args: Any, **_kwargs: Any) -> list[Atoms]:
            return [c.copy() for c in restricted]

        monkeypatch.setattr(
            initializers_module, "generate_template_matches", _fake_matches
        )

        result = _try_template_generation(
            composition=list(MULTI_ELEMENT_COMPOSITION_8),
            n_atoms=8,
            cell_side=20.0,
            rng=np.random.default_rng(3),
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert result is not None
        assert len(result) == 8


def _co_bond() -> float:
    return 2.0 * float(covalent_radii[atomic_numbers["Co"]])


def _planar_co4_square() -> Atoms:
    a = _co_bond()
    s = a / np.sqrt(2.0)
    return Atoms(
        "Co4",
        positions=[
            [0.0, -s, 0.0],
            [0.0, 0.0, -s],
            [0.0, s, 0.0],
            [0.0, 0.0, s],
        ],
        pbc=False,
    )


@pytest.mark.requires_cache_isolation
def test_co4_template_matches_reject_linear(rng: Generator) -> None:
    """Co4 template matches exclude collinear 4-atom structures."""
    matches = generate_template_matches(["Co"] * 4, 4, rng=rng)
    assert matches
    for atoms in matches:
        assert resolve_cluster_extent(atoms.get_positions()).kind != "linear"


@pytest.mark.requires_cache_isolation
def test_planar_shrink_does_not_use_pca_vertices(rng: Generator) -> None:
    """Planar magic shells cannot be shrunk via 2D extent vertices."""
    planar = _planar_co4_square()
    assert remove_atoms_from_vertices(planar, n_remove=1, rng=rng) is None


class TestTemplateRobustnessRegressions:
    """Regression tests for alloy placement, blmin enforcement, tie-breaking, and cache isolation."""

    def test_high_mismatch_alloy_icosahedron_keeps_balanced_surface_placement(
        self, rng: Generator
    ) -> None:
        """La2Ni11 exact icosahedron must keep La on outer shell (not overwritten into center)."""
        from scgo.initialization.atomic_radii import cluster_passes_ga_blmin

        comp = ["La"] * 2 + ["Ni"] * 11
        ico = generate_template_structure(
            comp, 13, template_type="icosahedron", rng=rng
        )
        assert ico is not None
        assert_cluster_valid(ico, comp)
        assert cluster_passes_ga_blmin(ico, 0.7)

        # La atoms must be on the outer shell (farther from COM than the center atom).
        pos = ico.get_positions()
        com = pos.mean(axis=0)
        radii = np.linalg.norm(pos - com, axis=1)
        center_idx = int(np.argmin(radii))
        assert ico.get_chemical_symbols()[center_idx] == "Ni"

        matches = generate_template_matches(
            comp, 13, rng=rng, cell_side=24.0, include_exact=True, include_near=False
        )
        assert any(m.info.get("template_type") == "icosahedron" for m in matches)

    def test_template_matches_enforce_blmin_ratio_under_loose_min_distance_factor(
        self, rng: Generator
    ) -> None:
        """Loose min_distance_factor=0.4 must still enforce GA blmin_ratio=0.7."""
        from scgo.initialization.atomic_radii import cluster_passes_ga_blmin

        comp = ["La"] * 2 + ["Ni"] * 11
        matches = generate_template_matches(
            comp,
            13,
            rng=rng,
            cell_side=24.0,
            min_distance_factor=0.4,
            blmin_ratio=0.7,
        )
        assert matches
        for atoms in matches:
            assert cluster_passes_ga_blmin(atoms, 0.7)

    def test_strict_min_distance_factor_rescales_polyhedra(
        self, rng: Generator
    ) -> None:
        """Strict min_distance_factor=0.85 forwards into polyhedra and rescales cleanly."""
        comp = ["Pt"] * 13
        matches = generate_template_matches(
            comp,
            13,
            rng=rng,
            cell_side=24.0,
            min_distance_factor=0.85,
            include_exact=True,
            include_near=False,
        )
        poly_types = {
            m.info.get("template_type")
            for m in matches
            if not str(m.info.get("template_type", "")).startswith("symmetry:")
        }
        assert "icosahedron" in poly_types
        for atoms in matches:
            assert_cluster_valid(atoms, comp, min_distance_factor=0.85)

    def test_nearest_magic_number_ties_are_deterministic(self) -> None:
        """Equidistant sizes break ties deterministically toward the smaller magic number."""
        assert get_nearest_magic_number(5) == 4
        assert get_nearest_magic_number(9) == 8
        assert get_nearest_magic_number(11) == 10
        assert templates_module._get_nearest_magic_numbers(5) == [4, 6]
        assert templates_module._get_nearest_magic_numbers(9) == [8, 10]

    def test_near_match_alloy_shrink_and_order_independent_growth(
        self, rng: Generator
    ) -> None:
        """Shrinking Pt1Au11 from 13->12 and growing La2Ni12 regardless of symbol order succeed."""
        # Shrink: rare small Pt must not be trapped in interior when padding 12 -> 13
        shrink_res = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=12,
            composition=["Pt"] + ["Au"] * 11,
            rng=rng,
            cell_side=24.0,
        )
        assert shrink_res is not None
        assert_cluster_valid(shrink_res, ["Pt"] + ["Au"] * 11)

        # Growth base composition must be independent of input symbol order
        base_a = templates_module._select_adjustment_base_composition(
            ["Pt"] * 10 + ["Au"] * 4, 13
        )
        base_b = templates_module._select_adjustment_base_composition(
            ["Au"] * 4 + ["Pt"] * 10, 13
        )
        assert get_composition_counts(base_a) == get_composition_counts(base_b)

    def test_rotated_variants_deep_copy_nested_info(self) -> None:
        """Mutating nested info['key_value_pairs'] on a rotated template never pollutes cache."""
        base = Atoms(
            "Pt3",
            positions=TRIANGLE_POSITIONS,
            cell=[21.25, 21.25, 21.25],
        )
        base.center()
        base.info["key_value_pairs"] = {"tag_a": 1}
        v1 = _get_or_create_rotated_variants(base, 21.25)
        v1[0].info["key_value_pairs"]["tag_a"] = 999
        v2 = _get_or_create_rotated_variants(base, 21.25)
        assert v2[0].info["key_value_pairs"]["tag_a"] == 1

    def test_static_polyhedral_param_tables_match_ase_exactly(self) -> None:
        """Static Decahedron/Octahedron/Icosahedron lookup tables match live ASE counts."""
        from ase.cluster import Decahedron, Icosahedron, Octahedron

        from scgo.symmetry.assembly import _ICO_SIZE_TO_SHELLS, _OCTA_SIZE_TO_PARAMS

        deca_ref = tuple(
            (len(Decahedron(symbol="Pt", p=p, q=q, r=r)), (p, q, r))
            for p in range(1, 6)
            for q in range(1, 6)
            for r in (0, 1)
            if p >= 2 or r >= 1 or q == 1
        )
        octa_ref = tuple(
            (
                len(Octahedron(symbol="Pt", length=length, cutoff=cutoff)),
                (length, cutoff),
            )
            for length in range(1, 8)
            for cutoff in range((length - 1) // 2 + 1)
        )
        assert templates_module._decahedron_param_table() == deca_ref
        assert templates_module._octahedron_param_table() == octa_ref
        for n_atoms, (length, cutoff) in _OCTA_SIZE_TO_PARAMS.items():
            assert len(Octahedron("Pt", length=length, cutoff=cutoff)) == n_atoms
        for n_atoms, shells in _ICO_SIZE_TO_SHELLS.items():
            assert len(Icosahedron("Pt", noshells=shells)) == n_atoms

    def test_multi_element_template_ordering_modes_and_homotop_diversity(
        self, rng: Generator
    ) -> None:
        """Multi-element templates default to core_shell and emit validated extra homotops."""
        comp = ["Pt"] * 6 + ["Au"] * 7
        orderings: dict[str, tuple[str, ...]] = {}
        for mode in ("core_shell", "inverted", "janus", "random"):
            base = templates_module.generate_template_structure(
                ["Pt"] * 13,
                13,
                template_type="icosahedron",
                rng=np.random.default_rng(7),
            )
            assert base is not None
            base.set_cell([24.0, 24.0, 24.0])
            base.center()
            templates_module._assign_balanced_composition_if_multi(
                base,
                comp,
                ordering_mode=mode,
                rng=np.random.default_rng(19),
            )
            assert_cluster_valid(base, comp)
            orderings[mode] = tuple(base.get_chemical_symbols())
        # core_shell and inverted must place different species at the high-CN center
        assert orderings["core_shell"] != orderings["inverted"]
        assert len(set(orderings.values())) >= 3

        # Exact template matches for Pt6Au7 should include diversified chemical homotops
        matches = generate_template_matches(
            comp,
            13,
            rng=np.random.default_rng(11),
            cell_side=24.0,
            include_exact=True,
            include_near=False,
        )
        ico_matches = [
            m
            for m in matches
            if str(m.info.get("template_type", "")).startswith("icosahedron")
        ]
        assert len(ico_matches) >= 2
        au_com_shifts: list[float] = []
        for m in ico_matches:
            assert_cluster_valid(m, comp)
            pos = m.get_positions()
            cen = pos.mean(axis=0)
            au_idx = [i for i, s in enumerate(m.get_chemical_symbols()) if s == "Au"]
            au_com_shifts.append(
                round(float(np.linalg.norm(pos[au_idx].mean(axis=0) - cen)), 3)
            )
        # Canonical symbol order is sorted, so distinct homotops differ in spatial Au segregation
        assert len(set(au_com_shifts)) >= 2

    def test_decahedron_n6_is_non_rod_and_table_excludes_1d_rods(
        self, rng: Generator
    ) -> None:
        """Decahedron table excludes degenerate 1D (p=1, r=0) rods and n=6 is 3D."""
        for count, (p, _q, r) in templates_module._decahedron_param_table():
            assert count == 1 or p >= 2 or r >= 1
        assert templates_module._is_exact_template_size("decahedron", 18) is True
        assert templates_module._is_exact_template_size("decahedron", 4) is False

        deca6 = generate_template_structure(
            ["Pt"] * 6, 6, template_type="decahedron", rng=rng
        )
        assert deca6 is not None and len(deca6) == 6
        assert resolve_cluster_extent(deca6.get_positions()).kind != "linear"

    @pytest.mark.requires_cache_isolation
    def test_find_valid_template_types_guards_mdf_above_cf(self) -> None:
        """Exact-size fast path must not accept templates when min_distance_factor > cf."""
        valid = _find_valid_template_types(
            4, connectivity_factor=1.2, min_distance_factor=1.5
        )
        assert valid == []

    def test_mixed_species_batch_hull_placement_matches_lead_symbol(
        self, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mixed-species hull batching only places atoms matching lead_symbol per round."""
        import importlib

        rs_mod = importlib.import_module("scgo.initialization.random_spherical")
        from scgo.initialization.geometry_helpers import _place_hull_batch_round

        seen_symbols: list[str] = []
        orig_round = _place_hull_batch_round

        def _spy_round(atoms, lead_symbol, *args, **kwargs):
            seen_symbols.append(lead_symbol)
            return orig_round(atoms, lead_symbol, *args, **kwargs)

        monkeypatch.setattr(templates_module, "_place_hull_batch_round", _spy_round)
        monkeypatch.setattr(rs_mod, "_place_hull_batch_round", _spy_round)

        seed = generate_template_structure(
            ["Pt"] * 4, 4, template_type="tetrahedron", rng=rng
        )
        assert seed is not None
        target_comp = ["Pt"] * 6 + ["H"] * 4

        grown_tpl = templates_module.grow_template_via_facets(
            seed, target_comp, 1.0, 20.0, rng
        )
        assert grown_tpl is not None
        assert_cluster_valid(grown_tpl, target_comp)
        assert set(seen_symbols) >= {"Pt", "H"}

        seen_symbols.clear()
        grown_rs = rs_mod._add_atoms_to_cluster_iteratively(
            seed,
            ["Pt", "H", "Pt", "H", "H", "H"],
            min_distance_factor=0.7,
            placement_radius_scaling=1.0,
            rng=rng,
        )
        assert grown_rs is not None
        assert_cluster_valid(grown_rs, target_comp)
        assert set(seen_symbols) >= {"Pt", "H"}
