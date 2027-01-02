"""Tests for template structure generation, caching, growth, removal, and weights."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.cluster import Icosahedron
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.initialization import initializers as initializers_module
from scgo.initialization import is_cluster_connected
from scgo.initialization import templates as templates_module
from scgo.initialization.geometry_helpers import (
    _cycle_composition_to_length,
    resolve_cluster_extent,
    validate_cluster_structure,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    BOND_LENGTH_SCALE,
    CONNECTIVITY_FACTOR,
    MULTI_ELEMENT_TEMPLATE_PENALTY,
    SYMMETRY_TEMPLATE_BASE_WEIGHT,
    TEMPLATE_BASE_WEIGHTS,
)
from scgo.initialization.initializers import _try_template_generation
from scgo.initialization.strategy_allocation import _calculate_template_weight
from scgo.initialization.templates import (
    _VALID_TEMPLATE_TYPES_CACHE_NS,
    _find_valid_template_types,
    _generate_template_with_atom_adjustment,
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
from tests.helpers import (
    assert_cluster_valid,
    cluster_passes_ga_blmin,
    create_paired_rngs,
    planar_co4_square,
    positions_equal,
)

# Template generation uses a more lenient connectivity factor
TEMPLATE_GENERATION_FACTOR = 2.5


def _assert_template_ok(
    atoms: Atoms | None,
    n_atoms: int,
    composition: Sequence[str] | None = None,
    *,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
) -> None:
    """Universal structural sanity for a generated template.

    Verifies finite coordinates, exact atom count, exact composition Counter
    (when ``composition`` is supplied), and clash-free interatomic distances.
    """
    assert atoms is not None
    assert isinstance(atoms, Atoms)
    assert len(atoms) == n_atoms
    assert np.all(np.isfinite(atoms.get_positions()))
    if composition is not None:
        expected = _cycle_composition_to_length(composition, n_atoms)
        assert Counter(atoms.get_chemical_symbols()) == Counter(expected)
    if n_atoms > 1:
        is_valid, msg = validate_cluster_structure(
            atoms,
            min_distance_factor=min_distance_factor,
            connectivity_factor=CONNECTIVITY_FACTOR,
            check_clashes=True,
            check_connectivity=False,
        )
        assert is_valid is True, f"Template clash check failed: {msg}"


class TestMagicNumberDetection:
    """Tests for magic number detection functions."""

    @pytest.mark.parametrize(
        ("n_atoms", "expected"),
        [(13, 13), (55, 55), (147, 147), (14, 13), (56, 55), (20, 20)],
    )
    def test_get_nearest_magic_number(self, n_atoms: int, expected: int) -> None:
        assert get_nearest_magic_number(n_atoms) == expected

    @pytest.mark.parametrize(
        ("n_atoms", "expected"),
        [
            (13, True),
            (55, True),
            (147, True),
            (14, True),
            (12, True),
            (57, True),
            (1, False),
            (16, False),
            (67, False),
            (100, False),
        ],
    )
    def test_is_near_magic_number(self, n_atoms: int, expected: bool) -> None:
        assert is_near_magic_number(n_atoms, tolerance=2) is expected


class TestPolyhedronGeneration:
    """Parametrized tests for polyhedral and auto template generation."""

    @pytest.mark.parametrize(
        ("template_type", "n_atoms"),
        [
            ("icosahedron", 13),
            ("icosahedron", 19),
            ("icosahedron", 55),
            ("icosahedron", 147),
            ("icosahedron", 20),
            ("icosahedron", 50),
            ("decahedron", 7),
            ("decahedron", 13),
            ("decahedron", 23),
            ("decahedron", 39),
            ("decahedron", 55),
            ("decahedron", 25),
            ("octahedron", 6),
            ("octahedron", 19),
            ("octahedron", 44),
            ("octahedron", 18),
            ("octahedron", 21),
            ("cuboctahedron", 12),
            ("cuboctahedron", 13),
            ("truncated_octahedron", 24),
            ("auto", 13),
            ("auto", 23),
        ],
    )
    def test_generate_polyhedron_sizes(
        self, template_type: str, n_atoms: int, rng: Generator
    ) -> None:
        """Polyhedral and auto templates succeed, avoid clashes, and stay connected."""
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type=template_type, rng=rng
        )
        _assert_template_ok(atoms, n_atoms, composition=["Pt"])
        assert atoms is not None
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)

    @pytest.mark.parametrize(
        ("template_type", "n_atoms"),
        [("icosahedron", 13), ("decahedron", 23)],
    )
    def test_generate_polyhedron_multi_element(
        self, template_type: str, n_atoms: int, rng: Generator
    ) -> None:
        """Multi-element polyhedral templates preserve cycled exact composition."""
        atoms = generate_template_structure(
            ["Pt", "Au"], n_atoms, template_type=template_type, rng=rng
        )
        _assert_template_ok(atoms, n_atoms, composition=["Pt", "Au"])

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

    def test_generate_template_invalid_inputs(self, rng: Generator) -> None:
        """Empty composition raises; zero atoms and unknown template type return None."""
        with pytest.raises(SCGOValidationError, match="empty composition"):
            generate_template_structure([], 13, template_type="icosahedron", rng=rng)
        assert (
            generate_template_structure(["Pt"], 0, template_type="icosahedron", rng=rng)
            is None
        )
        assert (
            generate_template_structure(["Pt"], 13, template_type="unknown", rng=rng)
            is None
        )

    def test_generate_icosahedron_reproducible(self) -> None:
        """Generation is reproducible with paired RNG seeds."""
        rng1, rng2 = create_paired_rngs(42)
        atoms1 = generate_template_structure(
            ["Pt"], 20, template_type="icosahedron", rng=rng1
        )
        atoms2 = generate_template_structure(
            ["Pt"], 20, template_type="icosahedron", rng=rng2
        )
        _assert_template_ok(atoms1, 20, composition=["Pt"])
        _assert_template_ok(atoms2, 20, composition=["Pt"])
        assert atoms1 is not None and atoms2 is not None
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


class TestTemplateEdgeCases:
    """Tests for edge cases in template generation."""

    @pytest.mark.parametrize(
        ("n_atoms", "template_type"),
        [
            (1, "auto"),
            (3, "auto"),
            (33, "icosahedron"),
            (35, "icosahedron"),
        ],
        ids=["single", "small_3", "add_many_33", "remove_many_35"],
    )
    def test_size_and_adjustment_edges(
        self, n_atoms: int, template_type: str, rng: Generator
    ) -> None:
        atoms = generate_template_structure(
            ["Pt"], n_atoms, template_type=template_type, rng=rng
        )
        if n_atoms == 1:
            assert atoms is not None and len(atoms) == 1
        else:
            _assert_template_ok(atoms, n_atoms, composition=["Pt"])

    @pytest.mark.slow
    def test_large_cluster(self, rng: Generator) -> None:
        """Test generation of large 200-atom cluster."""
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
        """Non-magic sizes exclude exact-only templates such as cuboctahedron."""
        valid_types = _find_valid_template_types(25)
        assert valid_types == [
            "decahedron",
            "icosahedron",
            "octahedron",
        ]

    def test_cuboctahedron_size_guard(self, rng: Generator) -> None:
        """Cuboctahedron generator only accepts exact sizes 12 and 13."""
        for bad_n in (4, 11, 14, 25, 100):
            assert (
                generate_template_structure(
                    ["Pt"] * bad_n, bad_n, template_type="cuboctahedron", rng=rng
                )
                is None
            )
        for ok_n in (12, 13):
            atoms = generate_template_structure(
                ["Pt"] * ok_n, ok_n, template_type="cuboctahedron", rng=rng
            )
            _assert_template_ok(atoms, ok_n)

    def test_find_valid_types_zero_atoms(self) -> None:
        """Test finding valid types for zero atoms."""
        valid_types = _find_valid_template_types(0)
        assert valid_types == []

    @pytest.mark.slow
    def test_find_valid_types_very_large(self) -> None:
        """Test finding valid types for very large cluster."""
        valid_types = _find_valid_template_types(600)
        assert valid_types == [
            "decahedron",
            "icosahedron",
            "octahedron",
        ]

    @pytest.mark.reproducibility
    @pytest.mark.requires_cache_isolation
    def test_find_valid_types_reproducible(self) -> None:
        """Test that finding valid types is reproducible across fresh cache probes."""
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        types1 = _find_valid_template_types(13)
        get_global_cache().clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
        types2 = _find_valid_template_types(13)
        assert len(types1) > 0
        assert types1 == types2

    @pytest.mark.requires_cache_isolation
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
            min_distance_factor: float = BLMIN_RATIO_DEFAULT,
        ) -> Atoms:
            _ = (composition, rng, connectivity_factor, min_distance_factor)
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


class TestGenerateAllExactTemplateMatches:
    """Tests for generating all exact template matches."""

    @pytest.mark.parametrize(
        ("composition", "n_atoms", "min_matches"),
        [
            (["Pt"] * 13, 13, 2),
            (["Pt", "Au"] * 7, 13, 1),
            (["Pt", "Au"], 12, 1),
            (["Pt", "Au"], 13, 1),
            (["Pt"] * 147, 147, 1),
        ],
    )
    def test_generate_exact_matches_valid_cases(
        self,
        composition: list[str],
        n_atoms: int,
        min_matches: int,
        rng: Generator,
    ) -> None:
        matches = generate_template_matches(
            composition, n_atoms, rng, include_exact=True, include_near=False
        )
        assert len(matches) >= min_matches
        expected_symbols = (
            composition
            if len(composition) == n_atoms
            else _cycle_composition_to_length(composition, n_atoms)
        )
        for atoms in matches:
            _assert_template_ok(atoms, n_atoms, composition=expected_symbols)
            assert type(atoms) is Atoms
            if len(composition) <= 2:
                assert atoms.get_chemical_symbols() == expected_symbols

    @pytest.mark.parametrize(("composition", "n_atoms"), [([], 0), ([], 13)])
    def test_generate_exact_matches_empty_inputs(
        self, composition: list[str], n_atoms: int, rng: Generator
    ) -> None:
        assert (
            generate_template_matches(
                composition, n_atoms, rng, include_exact=True, include_near=False
            )
            == []
        )

    def test_generate_all_exact_matches_non_magic(self, rng: Generator) -> None:
        """Non-magic sizes emit no exact polyhedral templates (only symmetry:* if any)."""
        matches = generate_template_matches(
            ["Pt"] * 25, 25, rng, include_exact=True, include_near=False
        )
        assert all(
            str(m.info.get("template_type", "")).startswith("symmetry:")
            for m in matches
        )

    def test_generate_all_exact_matches_reproducible(self) -> None:
        rng1, rng2 = create_paired_rngs(42)
        matches1 = generate_template_matches(
            ["Pt"] * 13, 13, rng1, include_exact=True, include_near=False
        )
        matches2 = generate_template_matches(
            ["Pt"] * 13, 13, rng2, include_exact=True, include_near=False
        )
        assert len(matches1) == len(matches2) > 0
        for m1, m2 in zip(matches1, matches2, strict=True):
            assert positions_equal(m1, m2)


class TestGenerateNearMatchTemplates:
    """Tests for generating near-match templates."""

    @pytest.mark.parametrize(
        ("composition", "n_atoms", "cell_side"),
        [
            (["Pt"] * 14, 14, None),
            (["Pt"] * 18, 18, None),
            (["Pt", "Au"] * 7, 14, None),
            (["Pt", "Au"], 14, None),
            (["Pt"] * 14, 14, 30.0),
        ],
    )
    def test_generate_near_matches_valid_cases(
        self,
        composition: list[str],
        n_atoms: int,
        cell_side: float | None,
        rng: Generator,
    ) -> None:
        assert is_near_magic_number(n_atoms)
        matches = generate_template_matches(
            composition,
            n_atoms,
            rng=rng,
            cell_side=cell_side,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
            include_exact=False,
            include_near=True,
        )
        assert len(matches) > 0
        expected_symbols = (
            composition
            if len(composition) == n_atoms
            else _cycle_composition_to_length(composition, n_atoms)
        )
        for atoms in matches:
            _assert_template_ok(atoms, n_atoms, composition=expected_symbols)
            assert type(atoms) is Atoms
            assert atoms.get_chemical_symbols() == expected_symbols
            if cell_side is not None:
                assert np.allclose(atoms.cell.lengths(), [cell_side] * 3)

    @pytest.mark.parametrize(
        ("n_atoms", "expect_near"),
        [(16, False), (100, False), (12, True), (13, True)],
    )
    def test_generate_near_matches_empty_cases(
        self, n_atoms: int, expect_near: bool, rng: Generator
    ) -> None:
        """Non-near sizes (16, 100) and exact magic sizes (12, 13) emit no near matches."""
        assert is_near_magic_number(n_atoms) is expect_near
        assert (
            generate_template_matches(
                ["Pt"] * n_atoms,
                n_atoms,
                rng=rng,
                connectivity_factor=TEMPLATE_GENERATION_FACTOR,
                include_exact=False,
                include_near=True,
            )
            == []
        )

    def test_generate_near_matches_connectivity_failure(self, rng: Generator) -> None:
        """Tight feasible factor yields connected matches; impossible factor returns []."""
        strict_feasible = 1.0
        matches = generate_template_matches(
            ["Pt"] * 14,
            14,
            rng=rng,
            connectivity_factor=strict_feasible,
            include_exact=False,
            include_near=True,
        )
        assert matches
        for atoms in matches:
            _assert_template_ok(atoms, 14, composition=["Pt"])
            assert is_cluster_connected(atoms, connectivity_factor=strict_feasible)

        assert (
            generate_template_matches(
                ["Pt"] * 14,
                14,
                rng=rng,
                connectivity_factor=0.3,
                include_exact=False,
                include_near=True,
            )
            == []
        )


class TestGenerateTemplateWithAtomAdjustment:
    """Tests for template generation with atom adjustment."""

    @pytest.mark.parametrize(
        ("base_n", "target_n", "composition"),
        [
            (13, 13, ["Pt"] * 13),
            (13, 15, ["Pt"] * 15),
            (55, 50, ["Pt"] * 50),
            (13, 30, ["Pt"] * 30),
            (13, 15, ["Pt", "Au"] * 8),
        ],
    )
    def test_adjustment_valid_cases(
        self, base_n: int, target_n: int, composition: list[str], rng: Generator
    ) -> None:
        result = _generate_template_with_atom_adjustment(
            base_template_type="icosahedron",
            base_n_atoms=base_n,
            target_n_atoms=target_n,
            composition=composition,
            rng=rng,
            connectivity_factor=TEMPLATE_GENERATION_FACTOR,
        )
        expected = composition[:target_n]
        _assert_template_ok(result, target_n, composition=expected)
        assert result is not None
        assert is_cluster_connected(
            result, connectivity_factor=TEMPLATE_GENERATION_FACTOR
        )
        if base_n == target_n:
            assert result.info.get("template_type") == "icosahedron"

    @pytest.mark.parametrize(
        ("template_type", "base_n", "target_n", "composition"),
        [
            ("invalid_type", 13, 13, ["Pt"] * 13),
            ("tetrahedron", 1, 1, ["Pt"]),
            ("icosahedron", 13, 0, []),
        ],
    )
    def test_adjustment_returns_none_for_invalid_cases(
        self,
        template_type: str,
        base_n: int,
        target_n: int,
        composition: list[str],
        rng: Generator,
    ) -> None:
        assert (
            _generate_template_with_atom_adjustment(
                base_template_type=template_type,
                base_n_atoms=base_n,
                target_n_atoms=target_n,
                composition=composition,
                rng=rng,
            )
            is None
        )


STRICT_FACTOR = 0.3
LENIENT_FACTOR = CONNECTIVITY_FACTOR
MULTI_ELEMENT_COMPOSITION_8 = ["Pt"] * 4 + ["Au"] * 4


def _cache_key(
    n_atoms: int,
    factor: Any,
    comp_sig: Any = None,
    mdf: float = BLMIN_RATIO_DEFAULT,
) -> tuple[Any, ...]:
    cf_key = connectivity_factor_cache_key(normalize_connectivity_factor(factor))
    mdf_r = round(float(mdf), 6)
    if comp_sig is not None:
        return (n_atoms, cf_key, comp_sig, mdf_r)
    return (n_atoms, cf_key, mdf_r)


def _valid_type_cache_keys() -> set[Any]:
    cache = get_global_cache()
    return {
        key[1]
        for key in cache._store.snapshot()
        if key[0] == _VALID_TEMPLATE_TYPES_CACHE_NS
    }


@pytest.mark.requires_cache_isolation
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
        assert pt_types == set()
        assert "cube" in au_types


@pytest.mark.requires_cache_isolation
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
            min_distance_factor: float = BLMIN_RATIO_DEFAULT,
        ) -> list[str]:
            _ = min_distance_factor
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

    from scgo.initialization import geometry_helpers as gh_mod

    monkeypatch.setattr(
        gh_mod,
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
        placement_radius_scaling=templates_module.BOND_LENGTH_SCALE,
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

    @pytest.mark.parametrize(
        ("shells", "n_remove"),
        [(2, 3), (3, 5), (3, 20)],
        ids=["13_to_10", "55_to_50", "55_to_35_multi_round"],
    )
    def test_remove_with_target_composition(
        self, shells: int, n_remove: int, rng: Generator
    ) -> None:
        """Single- and multi-round vertex removal preserves composition and validity."""
        base = Icosahedron("Pt", shells)
        base.center()
        comp = ["Pt"] * (len(base) - n_remove)
        result = remove_atoms_from_vertices(
            base,
            n_remove,
            target_composition=comp,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=BLMIN_RATIO_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert_cluster_valid(result, comp)

    def test_remove_no_composition(self, rng: Generator) -> None:
        """Vertex removal without target_composition."""
        base = Icosahedron("Pt", 2)
        base.center()
        result = remove_atoms_from_vertices(
            base,
            3,
            target_composition=None,
            connectivity_factor=CONNECTIVITY_FACTOR,
            min_distance_factor=BLMIN_RATIO_DEFAULT,
            rng=rng,
        )
        _assert_template_ok(result, 10, composition=["Pt"])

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
            min_distance_factor=BLMIN_RATIO_DEFAULT,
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
            min_distance_factor=BLMIN_RATIO_DEFAULT,
            rng=rng,
        )
        assert result is not None
        assert_cluster_valid(result, target)


class TestGrowTemplateViaFacets:
    """Tests for facet-based bulk template growth."""

    @pytest.mark.parametrize(
        "target_n", [20, 30], ids=["single_round_20", "multi_round_30"]
    )
    def test_grow_via_facets(self, target_n: int, rng: Generator) -> None:
        """Single- and multi-round facet growth builds valid clusters."""
        base = Icosahedron("Pt", 2)
        base.center()
        base.set_cell([30.0, 30.0, 30.0])
        comp = ["Pt"] * target_n
        result = grow_template_via_facets(
            base,
            comp,
            placement_radius_scaling=BOND_LENGTH_SCALE,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=BLMIN_RATIO_DEFAULT,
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
            placement_radius_scaling=BOND_LENGTH_SCALE,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=BLMIN_RATIO_DEFAULT,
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
            placement_radius_scaling=BOND_LENGTH_SCALE,
            cell_side=30.0,
            rng=rng,
            min_distance_factor=BLMIN_RATIO_DEFAULT,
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
        other_type = next((t for t in by_type if t and t != "cube"), None)
        assert other_type is not None, "expected a second template type for 8 atoms"
        return [by_type["cube"], by_type[other_type]]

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
            placement_radius_scaling=BOND_LENGTH_SCALE,
            min_distance_factor=BLMIN_RATIO_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert result is not None
        assert len(result) == 8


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
    planar = planar_co4_square()
    assert remove_atoms_from_vertices(planar, n_remove=1, rng=rng) is None


class TestTemplateRobustnessRegressions:
    """Regression tests for alloy placement, blmin enforcement, tie-breaking, and cache isolation."""

    def test_high_mismatch_alloy_icosahedron_keeps_balanced_surface_placement(
        self, rng: Generator
    ) -> None:
        """La2Ni11 exact icosahedron must keep La on outer shell (not overwritten into center)."""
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

    def test_template_adjustment_skips_non_exact_base_for_non_exact_only_spec(
        self, rng: Generator
    ) -> None:
        """icosahedron (exact_only=False) returns None for non-exact base_n_atoms=10."""
        out = templates_module._generate_template_with_atom_adjustment(
            "icosahedron",
            base_n_atoms=10,
            target_n_atoms=11,
            composition=["Pt"] * 11,
            rng=rng,
        )
        assert out is None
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

    def test_static_polyhedral_param_tables_match_ase_exactly(self) -> None:
        """Static Decahedron/Octahedron/Icosahedron lookup tables match live ASE counts."""
        from ase.cluster import Decahedron, Icosahedron, Octahedron

        from scgo.initialization.initialization_config import (
            ICO_SIZE_TO_SHELLS as _ICO_SIZE_TO_SHELLS,
        )
        from scgo.initialization.initialization_config import (
            OCTA_SIZE_TO_PARAMS as _OCTA_SIZE_TO_PARAMS,
        )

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
        assert deca_ref == templates_module._DECAHEDRON_PARAM_TABLE
        assert octa_ref == templates_module._OCTAHEDRON_PARAM_TABLE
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
        for count, (p, _q, r) in templates_module._DECAHEDRON_PARAM_TABLE:
            assert count == 1 or p >= 2 or r >= 1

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

    @pytest.mark.requires_cache_isolation
    def test_find_valid_template_types_excludes_failing_multishell_polyhedra(
        self,
    ) -> None:
        """Strict equal cf=mdf=0.8 excludes multi-shell polyhedra failing validation."""
        valid = _find_valid_template_types(
            55, connectivity_factor=0.8, min_distance_factor=0.8
        )
        assert "icosahedron" not in valid
        assert "decahedron" not in valid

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

    @pytest.mark.parametrize("n_atoms", [4, 13])
    def test_generate_template_matches_applies_cell_side_to_exact_polyhedra(
        self, n_atoms: int, rng: Generator
    ) -> None:
        """generate_template_matches applies cell_side to exact polyhedral templates."""
        matches = generate_template_matches(
            ["Pt"] * n_atoms,
            n_atoms,
            rng=rng,
            cell_side=25.0,
            include_exact=True,
            include_near=False,
        )
        poly_matches = [
            m
            for m in matches
            if not str(m.info.get("template_type", "")).startswith("symmetry:")
        ]
        assert poly_matches
        for atoms in poly_matches:
            assert np.allclose(atoms.cell.lengths(), [25.0, 25.0, 25.0])

    @pytest.mark.parametrize(
        ("n_atoms", "expected_type"),
        [
            (4, "tetrahedron"),
            (6, "octahedron"),
            (8, "cube"),
            (12, "cuboctahedron"),
            (24, "truncated_octahedron"),
            (38, "octahedron"),
        ],
    )
    def test_generate_template_structure_auto_prefers_exact_polyhedra(
        self, n_atoms: int, expected_type: str, rng: Generator
    ) -> None:
        """template_type='auto' tries exact-size polyhedra before shrunk/grown icosahedra."""
        atoms = generate_template_structure(
            ["Pt"] * n_atoms, n_atoms, template_type="auto", rng=rng
        )
        _assert_template_ok(atoms, n_atoms, composition=["Pt"])
        assert atoms is not None
        assert atoms.info.get("template_type") == expected_type

    def test_exact_38_oh_truncated_octahedron_match(self, rng: Generator) -> None:
        """n=38 Oh resolves via exact fcc truncated octahedron ('octahedron') template match."""
        from scgo.initialization.templates import generate_template_matches

        matches = generate_template_matches(
            ["Pt"] * 38, 38, target_point_group="Oh", rng=rng
        )
        assert any(m.info.get("template_type") == "octahedron" for m in matches)

    def test_identify_safe_removal_candidates_max_safe_early_exit(
        self, rng: Generator
    ) -> None:
        """_identify_safe_removal_candidates stops early once max_safe hits."""
        from scgo.initialization.geometry_helpers import (
            _identify_safe_removal_candidates,
        )

        ico = generate_template_structure(["Pt"] * 13, 13, "icosahedron", rng=rng)
        assert ico is not None
        safe_all = _identify_safe_removal_candidates(
            ico, list(range(13)), CONNECTIVITY_FACTOR, max_to_check=13
        )
        safe_capped = _identify_safe_removal_candidates(
            ico, list(range(13)), CONNECTIVITY_FACTOR, max_to_check=13, max_safe=2
        )
        assert len(safe_all) > 2
        assert safe_capped == safe_all[:2]
