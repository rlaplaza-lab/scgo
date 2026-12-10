"""Regression tests for connectivity_factor in template probing (bug 1.3.6).

``_find_valid_template_types`` probed every generator with the *default*
connectivity factor and cached the outcome under ``n_atoms`` alone. Callers that
passed a non-default ``connectivity_factor`` therefore got results computed for a
different factor (or a cached result from an unrelated factor). The factor is now
threaded through the probe and is part of the cache key.
"""

from __future__ import annotations

import pytest

from scgo.database.cache import get_global_cache
from scgo.initialization import is_cluster_connected
from scgo.initialization import templates as templates_module
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.initialization.templates import (
    _VALID_TEMPLATE_TYPES_CACHE_NS,
    _find_valid_template_types,
    generate_template_matches,
    generate_template_structure,
)
from scgo.system_types.connectivity_factor import (
    connectivity_factor_cache_key,
    normalize_connectivity_factor,
)

STRICT_FACTOR = 0.3
LENIENT_FACTOR = CONNECTIVITY_FACTOR


def _cache_key(n_atoms: int, factor, comp_sig=None) -> tuple:
    cf_key = connectivity_factor_cache_key(normalize_connectivity_factor(factor))
    if comp_sig is not None:
        return (n_atoms, cf_key, comp_sig)
    return (n_atoms, cf_key)


def _valid_type_cache_keys() -> set[tuple]:
    cache = get_global_cache()
    return {
        key[1]
        for key in list(cache._cache.keys())
        if key[0] == _VALID_TEMPLATE_TYPES_CACHE_NS
    }


@pytest.fixture
def isolated_template_cache():
    """Give each test a clean valid-template-types cache namespace."""
    cache = get_global_cache()
    cache.clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)
    yield cache
    cache.clear_namespace(_VALID_TEMPLATE_TYPES_CACHE_NS)


class TestConnectivityFactorCacheKey:
    """The cache key must distinguish connectivity factors."""

    def test_cache_key_includes_connectivity_factor(self, isolated_template_cache):
        """Two factors produce two cache entries, not one."""
        _find_valid_template_types(8, STRICT_FACTOR)
        _find_valid_template_types(8, LENIENT_FACTOR)

        assert _valid_type_cache_keys() == {
            _cache_key(8, STRICT_FACTOR),
            _cache_key(8, LENIENT_FACTOR),
        }

    def test_repeated_calls_reuse_the_same_entry(self, isolated_template_cache):
        """The same factor still hits the cache instead of re-probing."""
        first = _find_valid_template_types(8, STRICT_FACTOR)
        second = _find_valid_template_types(8, STRICT_FACTOR)

        assert first == second
        assert _valid_type_cache_keys() == {_cache_key(8, STRICT_FACTOR)}

    def test_default_factor_matches_explicit_default(self, isolated_template_cache):
        """Omitting the factor is equivalent to passing the default."""
        implicit = _find_valid_template_types(13)
        explicit = _find_valid_template_types(13, CONNECTIVITY_FACTOR)

        assert implicit == explicit
        assert _valid_type_cache_keys() == {_cache_key(13, CONNECTIVITY_FACTOR)}

    def test_dict_factor_gets_its_own_cache_entry(self, isolated_template_cache):
        """Element/pair dicts must not collide with a global float key."""
        _find_valid_template_types(8, 1.4)
        _find_valid_template_types(8, {"Pt": 1.4})
        assert _valid_type_cache_keys() == {
            _cache_key(8, 1.4),
            _cache_key(8, {"Pt": 1.4}),
        }

    def test_non_global_factor_probes_with_caller_elements(
        self, isolated_template_cache
    ):
        """Per-element dict factors must probe with caller elements, not hardcoded Pt."""
        # Au has lenient factor 1.5 while Pt is strict 0.3
        factor = {"Au": 1.5, "Pt": 0.3}
        au_types = set(_find_valid_template_types(8, factor, composition=["Au"] * 8))
        pt_types = set(_find_valid_template_types(8, factor, composition=["Pt"] * 8))
        assert len(au_types) > len(pt_types)


class TestConnectivityFactorAffectsValidity:
    """A stricter connectivity factor must be able to invalidate templates."""

    def test_strict_factor_yields_fewer_valid_types(self, isolated_template_cache):
        """The strict probe is a strict subset of the lenient probe for 8 atoms."""
        strict = set(_find_valid_template_types(8, STRICT_FACTOR))
        lenient = set(_find_valid_template_types(8, LENIENT_FACTOR))

        assert strict != lenient
        assert strict < lenient

    def test_moderate_factor_difference_is_visible(self, isolated_template_cache):
        """Two plausible factors give different validity sets for 20 atoms."""
        stricter = set(_find_valid_template_types(20, 0.8))
        default = set(_find_valid_template_types(20, LENIENT_FACTOR))

        assert stricter != default

    def test_cached_strict_result_does_not_leak_to_default(
        self, isolated_template_cache
    ):
        """A strict probe cached first does not poison the default probe."""
        strict = _find_valid_template_types(8, STRICT_FACTOR)
        default = _find_valid_template_types(8)

        assert strict != default
        assert len(default) > len(strict)


class TestDictConnectivityFactorOnCustomTemplates:
    """Dict and NormalizedConnectivityFactor must work on custom polyhedra."""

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
        self, template_type, n_atoms, cf, rng
    ):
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
    """``generate_template_matches`` must pass its factor into the probe."""

    def test_factor_is_forwarded_to_probe(self, monkeypatch, rng):
        """The connectivity factor and target symbols reach _find_valid_template_types."""
        seen: list[tuple] = []

        def _spy(n_atoms, connectivity_factor=CONNECTIVITY_FACTOR, composition=None):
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
