"""Tests for template structure generation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np
import pytest
from ase import Atoms

from scgo.database.cache import get_global_cache
from scgo.initialization import is_cluster_connected
from scgo.initialization import templates as templates_module
from scgo.initialization.geometry_helpers import _cycle_composition_to_length
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.initialization.templates import (
    _VALID_TEMPLATE_TYPES_CACHE_NS,
    _find_valid_template_types,
    _generate_template_with_atom_adjustment,
    _get_or_create_rotated_variants,
    generate_template_matches,
    generate_template_structure,
    get_nearest_magic_number,
    is_near_magic_number,
)
from scgo.utils.helpers import get_composition_counts
from tests.helpers import create_paired_rngs, positions_equal

# Template generation uses a more lenient connectivity factor
TEMPLATE_GENERATION_FACTOR = 2.5


def _assert_template_ok(atoms, n_atoms, composition=None):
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

    def test_get_nearest_magic_number_exact(self):
        """Test finding exact magic numbers."""
        assert get_nearest_magic_number(13) == 13
        assert get_nearest_magic_number(55) == 55
        assert get_nearest_magic_number(147) == 147

    def test_get_nearest_magic_number_near(self):
        """Test finding nearest magic number."""
        assert get_nearest_magic_number(14) == 13  # Closer to 13
        assert get_nearest_magic_number(56) == 55  # Closer to 55
        assert get_nearest_magic_number(20) == 20  # 20 is itself a magic number

    def test_is_near_magic_number_exact(self):
        """Test detection of exact magic numbers."""
        assert is_near_magic_number(13) is True
        assert is_near_magic_number(55) is True
        assert is_near_magic_number(147) is True

    def test_is_near_magic_number_within_tolerance(self):
        """Test detection within tolerance."""
        assert is_near_magic_number(14, tolerance=2) is True  # 13 + 1
        assert is_near_magic_number(12, tolerance=2) is True  # 13 - 1
        assert is_near_magic_number(57, tolerance=2) is True  # 55 + 2

    def test_is_near_magic_number_outside_tolerance(self):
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
    def test_generate_icosahedron_magic_numbers(self, n_atoms, rng):
        """Test generation of magic number icosahedra."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    def test_generate_icosahedron_near_magic(self, rng):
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

    def test_generate_icosahedron_multi_element(self, rng):
        """Test generation with multiple elements."""
        atoms = generate_template_structure(
            ["Pt", "Au"], 13, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 13, composition=["Pt", "Au"])
        symbols = atoms.get_chemical_symbols()
        assert get_composition_counts(symbols) == {"Pt": 7, "Au": 6}

    def test_generate_icosahedron_tuple_composition(self, rng):
        """Tuple compositions cycle to list[str] without crashing rng.shuffle."""
        cycled = _cycle_composition_to_length(("Pt", "Au"), 5)
        assert isinstance(cycled, list)
        assert cycled == ["Pt", "Au", "Pt", "Au", "Pt"]

        atoms = generate_template_structure(
            ("Pt", "Au"), 13, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 13, composition=["Pt", "Au"])
        assert get_composition_counts(atoms.get_chemical_symbols()) == {
            "Pt": 7,
            "Au": 6,
        }

    def test_generate_icosahedron_empty_composition(self, rng):
        """Test that empty composition returns None (error is caught and logged)."""
        # Empty composition causes ValueError which is caught and returns None
        result = generate_template_structure(
            [], 13, template_type="icosahedron", rng=rng
        )
        assert result is None

    def test_generate_icosahedron_zero_atoms(self, rng):
        """Test generation with zero atoms."""
        atoms = generate_template_structure(
            ["Pt"], 0, template_type="icosahedron", rng=rng
        )
        assert atoms is None

    def test_generate_icosahedron_reproducible(self):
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
    def test_ase_templates_work_for_hcp_element(self, template_type, rng):
        atoms = generate_template_structure(
            ["Mg"], 13, template_type=template_type, rng=rng
        )
        _assert_template_ok(atoms, 13, composition=["Mg"])
        assert all(sym == "Mg" for sym in atoms.get_chemical_symbols())


class TestDecahedronGeneration:
    """Tests for decahedral structure generation."""

    @pytest.mark.parametrize("n_atoms", [7, 13, 23, 39, 55])
    def test_generate_decahedron_common_sizes(self, n_atoms, rng):
        """Test generation of common decahedral sizes."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    def test_generate_decahedron_near_sizes(self, rng):
        """Test generation near common sizes."""
        atoms = generate_template_structure(
            ["Pt"], 25, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, 25)

    def test_generate_decahedron_multi_element(self, rng):
        """Test generation with multiple elements."""
        atoms = generate_template_structure(
            ["Pt", "Au"], 23, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, 23, composition=["Pt", "Au"])


class TestOctahedronGeneration:
    """Tests for octahedral structure generation."""

    @pytest.mark.parametrize("n_atoms", [6, 19, 44])
    def test_generate_octahedron_common_sizes(self, n_atoms, rng):
        """Test generation of common octahedral sizes."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="octahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)

    def test_generate_octahedron_near_sizes(self, rng):
        """Test generation near common sizes."""
        atoms = generate_template_structure(
            ["Pt"], 19, template_type="octahedron", rng=rng
        )
        _assert_template_ok(atoms, 19)


class TestTemplateStructureGeneration:
    """Tests for generic template structure generation."""

    def test_generate_template_auto_icosahedron(self, rng):
        """Test auto-selection of icosahedral template."""
        atoms = generate_template_structure(["Pt"], 13, template_type="auto", rng=rng)
        _assert_template_ok(atoms, 13)

    def test_generate_template_auto_decahedron(self, rng):
        """Test auto-selection of decahedral template."""
        atoms = generate_template_structure(["Pt"], 23, template_type="auto", rng=rng)
        _assert_template_ok(atoms, 23)

    def test_generate_template_explicit_icosahedron(self, rng):
        """Test explicit icosahedral template."""
        atoms = generate_template_structure(
            ["Pt"], 13, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 13)

    def test_generate_template_explicit_decahedron(self, rng):
        """Test explicit decahedral template."""
        atoms = generate_template_structure(
            ["Pt"], 23, template_type="decahedron", rng=rng
        )
        _assert_template_ok(atoms, 23)

    def test_generate_template_explicit_octahedron(self, rng):
        """Test explicit octahedral template."""
        atoms = generate_template_structure(
            ["Pt"], 19, template_type="octahedron", rng=rng
        )
        _assert_template_ok(atoms, 19)

    def test_generate_template_unknown_type(self, rng):
        """Test unknown template type."""
        atoms = generate_template_structure(
            ["Pt"], 13, template_type="unknown", rng=rng
        )
        assert atoms is None


class TestTemplateStructureProperties:
    """Tests for properties of generated template structures."""

    def test_template_has_correct_composition(self, rng):
        """Test that template has correct composition."""
        composition = ["Pt", "Au", "Pt", "Au"]
        n_atoms = 13
        atoms = generate_template_structure(
            composition, n_atoms, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms, composition=composition)
        # Should cycle through composition
        symbols = atoms.get_chemical_symbols()
        assert all(sym in ["Pt", "Au"] for sym in symbols)

    @pytest.mark.parametrize("n_atoms", [13, 55])
    def test_template_atoms_are_connected(self, n_atoms, rng):
        """Test that template atoms form a connected structure."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, n_atoms)
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)

    def test_template_no_clashes(self, rng):
        """Test that template has no atomic clashes."""
        from ase.data import atomic_numbers, covalent_radii

        atoms = generate_template_structure(
            ["Pt"], 13, template_type="icosahedron", rng=rng
        )
        _assert_template_ok(atoms, 13)

        positions = atoms.get_positions()
        symbols = atoms.get_chemical_symbols()

        # Check minimum distances
        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                distance = np.linalg.norm(positions[i] - positions[j])
                r_i = covalent_radii[atomic_numbers[symbols[i]]]
                r_j = covalent_radii[atomic_numbers[symbols[j]]]
                min_allowed = (r_i + r_j) * 0.3  # Very lenient
                assert distance >= min_allowed, (
                    f"Atoms {i} and {j} too close: {distance:.3f} < {min_allowed:.3f}"
                )


class TestTemplateEdgeCases:
    """Tests for edge cases in template generation."""

    def test_single_atom(self, rng):
        """Test generation of single atom."""
        atoms = generate_template_structure(["Pt"], 1, template_type="auto", rng=rng)
        assert atoms is not None
        assert len(atoms) == 1

    def test_very_small_cluster(self, rng):
        """Test generation of very small 3-atom cluster."""
        atoms = generate_template_structure(["Pt"], 3, template_type="auto", rng=rng)
        _assert_template_ok(atoms, 3, composition=["Pt"])

    def test_large_cluster(self, rng):
        """Test generation of large cluster."""
        atoms = generate_template_structure(["Pt"], 200, template_type="auto", rng=rng)
        _assert_template_ok(atoms, 200, composition=["Pt"])

    def test_symmetry_template_empty_or_zero_returns_none(self):
        """symmetry:<PG> returns None when composition is empty or n_atoms <= 0."""
        assert generate_template_structure([], 13, template_type="symmetry:Oh") is None
        assert (
            generate_template_structure(["Pt"], 0, template_type="symmetry:Oh") is None
        )
        assert (
            generate_template_structure(["Pt"], -3, template_type="symmetry:Oh") is None
        )

    def test_rotated_variants_return_defensive_copies(self):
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

    def test_many_atoms_to_add(self, rng):
        """Test adding many atoms to base structure."""
        # Start with 13-atom icosahedron, add 20 atoms
        atoms = generate_template_structure(
            ["Pt"], 33, template_type="icosahedron", rng=rng
        )
        assert atoms is not None
        assert len(atoms) == 33

    def test_many_atoms_to_remove(self, rng):
        """Test removing many atoms from base structure."""
        # Start with 55-atom icosahedron, remove 20 atoms
        atoms = generate_template_structure(
            ["Pt"], 35, template_type="icosahedron", rng=rng
        )
        assert atoms is not None
        assert len(atoms) == 35


class TestFindValidTemplateTypes:
    """Tests for finding valid template types."""

    def test_find_valid_types_magic_number(self, rng):
        """Test finding valid types for a magic number."""
        valid_types = _find_valid_template_types(13)
        assert isinstance(valid_types, list)
        assert len(valid_types) > 0
        assert "icosahedron" in valid_types
        # Note: cuboctahedron may be rejected if it becomes disconnected after adjustment
        # This is expected behavior with stricter connectivity validation

    def test_find_valid_types_non_magic(self):
        """Test finding valid types for non-magic number."""
        valid_types = _find_valid_template_types(25)
        assert valid_types == ["cuboctahedron", "decahedron", "icosahedron"]

    def test_find_valid_types_zero_atoms(self):
        """Test finding valid types for zero atoms."""
        valid_types = _find_valid_template_types(0)
        assert valid_types == []

    @pytest.mark.slow
    def test_find_valid_types_very_large(self):
        """Test finding valid types for very large cluster."""
        valid_types = _find_valid_template_types(600)
        assert valid_types == ["cuboctahedron", "decahedron"]

    def test_find_valid_types_reproducible(self):
        """Test that finding valid types is reproducible across fresh cache probes."""
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        types1 = _find_valid_template_types(13)
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        types2 = _find_valid_template_types(13)
        assert len(types1) > 0
        assert types1 == types2

    def test_find_valid_types_singleflight_by_n_atoms(self, monkeypatch):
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
    """Connectivity tests for template structures after polyhedra scaling fixes."""

    @pytest.mark.parametrize("n_atoms", [12, 13])
    def test_cuboctahedron_connected(self, n_atoms, rng):
        """Cuboctahedron for 12 or 13 atoms is connected within connectivity threshold."""
        atoms = generate_template_structure(
            ["Pt"] * n_atoms,
            n_atoms,
            template_type="cuboctahedron",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        _assert_template_ok(atoms, n_atoms)
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR), (
            f"Cuboctahedron with {n_atoms} atoms should be connected"
        )

    def test_truncated_octahedron_connected(self, rng):
        """Truncated octahedron for 24 atoms is connected within connectivity threshold."""
        atoms = generate_template_structure(
            ["Pt"] * 24,
            24,
            template_type="truncated_octahedron",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        _assert_template_ok(atoms, 24)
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
    def test_ase_templates_connected(self, template_type, n_atoms, rng):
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
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR), (
            f"{template_type} with {n_atoms} atoms should be connected after rescaling"
        )


class TestGenerateAllExactTemplateMatches:
    """Tests for generating all exact template matches."""

    def test_generate_all_exact_matches_magic_number(self, rng):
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

    def test_generate_all_exact_matches_non_magic(self, rng):
        """Test generating all exact matches for non-magic number."""
        matches = generate_template_matches(
            ["Pt"] * 25, 25, rng, include_exact=True, include_near=False
        )
        assert matches == []

    def test_generate_all_exact_matches_zero_atoms(self, rng):
        """Test generating all exact matches for zero atoms."""
        matches = generate_template_matches(
            [], 0, rng, include_exact=True, include_near=False
        )
        assert isinstance(matches, list)
        assert len(matches) == 0

    def test_generate_all_exact_matches_multi_element(self, rng):
        """Test generating all exact matches with multi-element composition."""
        matches = generate_template_matches(
            ["Pt", "Au"] * 7, 13, rng, include_exact=True, include_near=False
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 13, composition=["Pt", "Au"])
            assert type(atoms) is Atoms

    @pytest.mark.parametrize("n_atoms", [12, 13])
    def test_generate_exact_matches_short_pattern_composition(self, n_atoms, rng):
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

    def test_generate_all_exact_matches_empty_composition(self, rng):
        """Test that empty composition returns empty list (no valid templates)."""
        matches = generate_template_matches(
            [], 13, rng, include_exact=True, include_near=False
        )
        assert matches == []

    def test_generate_all_exact_matches_large_size(self, rng):
        """Test generating all exact matches for large size."""
        matches = generate_template_matches(
            ["Pt"] * 147, 147, rng, include_exact=True, include_near=False
        )
        assert len(matches) > 0
        for atoms in matches:
            _assert_template_ok(atoms, 147)

    def test_generate_all_exact_matches_reproducible(self):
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

    def test_generate_near_matches_within_tolerance(self, rng):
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

    def test_generate_near_matches_outside_tolerance_returns_empty(self, rng):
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

    def test_generate_near_matches_exact_magic(self, rng):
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

    def test_generate_near_matches_no_nearby_magic(self, rng):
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

    def test_generate_near_matches_multi_element(self, rng):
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

    def test_generate_near_matches_short_pattern_composition(self, rng):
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

    def test_generate_near_matches_connectivity_failure(self, rng):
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

    def test_generate_near_matches_cell_side(self, rng):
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

    def test_adjustment_exact_match(self, rng):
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

    def test_adjustment_add_atoms(self, rng):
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

    def test_adjustment_remove_atoms(self, rng):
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

    def test_adjustment_invalid_template_type(self, rng):
        """Test adjustment with invalid template type."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="invalid_type",
            base_n_atoms=13,
            target_n_atoms=13,
            composition=["Pt"] * 13,
            rng=rng,
        )
        assert result is None

    def test_adjustment_base_generation_fails(self, rng):
        """Test adjustment when base template generation fails."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="tetrahedron",
            base_n_atoms=1,  # Tetrahedron requires 4 atoms -> base generator returns None
            target_n_atoms=1,
            composition=["Pt"],
            rng=rng,
        )
        assert result is None

    def test_adjustment_many_atoms_to_add(self, rng):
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

    def test_adjustment_many_atoms_to_remove(self, rng):
        """Test adjustment when removing many atoms."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=55,
            target_n_atoms=50,
            composition=["Pt"] * 50,
            rng=rng,
        )
        _assert_template_ok(result, 50, composition=["Pt"])

    def test_adjustment_multi_element(self, rng):
        """Grow icosahedron 13→15 with Pt/Au via grow_template_via_facets."""
        from scgo.utils.helpers import get_composition_counts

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
        assert get_composition_counts(
            result.get_chemical_symbols()
        ) == get_composition_counts(expected)
        assert is_cluster_connected(
            result, connectivity_factor=TEMPLATE_GENERATION_FACTOR
        )

    def test_adjustment_zero_atoms(self, rng):
        """Test adjustment with zero atoms returns None."""
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=13,
            target_n_atoms=0,
            composition=[],
            rng=rng,
        )
        assert result is None
