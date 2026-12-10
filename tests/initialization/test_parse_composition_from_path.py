"""Tests for *_searches path composition parsing."""

from __future__ import annotations

from collections import Counter

from scgo.initialization.candidate_discovery import (
    _parse_composition_from_path,
    _symbols_from_formula_segment,
)


def test_parse_packed_adsorbate_metal_formula_accepted():
    """Packed ASE formulas parse as element count Counters."""
    assert _parse_composition_from_path("/tmp/H2O2Pt5_searches/run_001") == Counter(
        {"H": 2, "O": 2, "Pt": 5}
    )


def test_parse_component_path_key_skips_surface_name():
    assert _parse_composition_from_path(
        "/tmp/campaign/Pt5_OH_OH_graphite_searches/run_001"
    ) == Counter({"Pt": 5, "O": 2, "H": 2})


def test_parse_component_path_key_skips_default_slab_name():
    assert _parse_composition_from_path("Pt5_slab_searches") == Counter({"Pt": 5})


def test_parse_bimetallic_cluster_formula():
    assert _parse_composition_from_path("Au2Pt3_searches") == Counter(
        {"Au": 2, "Pt": 3}
    )


def test_parse_unparseable_returns_none():
    assert _parse_composition_from_path("/tmp/results/run_001") is None


def test_parse_skips_non_element_tags_and_dummy_symbols():
    """Non-element tokens like GA, D20261209, and dummy X must not be misparsed."""
    assert _symbols_from_formula_segment("GA") is None
    assert _symbols_from_formula_segment("D20261209") is None
    assert _symbols_from_formula_segment("X5") is None
    assert _symbols_from_formula_segment("Pt0") is None
    assert _parse_composition_from_path("Pt5_GA_searches/run_001") == Counter({"Pt": 5})
    assert _parse_composition_from_path("Pt5_D20261209_searches/run_001") == Counter(
        {"Pt": 5}
    )
    assert _parse_composition_from_path("GA_searches/run_001") is None
    assert _parse_composition_from_path("Pt0_searches/run_001") is None


def test_parse_large_numeric_suffix_does_not_oom():
    """6-digit suffixes stay O(1) as Counter counts; >6-digit date/huge tags are skipped."""
    parsed = _parse_composition_from_path("Pt5_C999999_searches/run_001")
    assert parsed == Counter({"Pt": 5, "C": 999999})
    assert _symbols_from_formula_segment("C20261209") is None
    assert _parse_composition_from_path("Pt5_C20261209_searches/run_001") == Counter(
        {"Pt": 5}
    )


def test_symbols_from_formula_segment_rejects_huge_digit_counts_cleanly():
    """Count strings exceeding Python's 4300-digit int conversion cap return None."""
    huge_digits = "9" * 5000
    assert _symbols_from_formula_segment(f"Pt{huge_digits}") is None
    assert _symbols_from_formula_segment(f"C{'1' * 4500}H4") is None
    assert _parse_composition_from_path(
        f"Pt5_C{huge_digits}_searches/run_001"
    ) == Counter({"Pt": 5})


def test_parse_innermost_searches_dir_wins():
    """When nested *_searches directories exist, the innermost directory wins."""
    assert _parse_composition_from_path(
        "/tmp/Au10_searches/nested/Pt3_searches/run_001/cluster.db"
    ) == Counter({"Pt": 3})
