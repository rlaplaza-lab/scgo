"""Tests for database path pre-filtering during seed candidate discovery."""

from collections import Counter

from scgo.initialization.candidate_discovery import (
    _path_relevance_status,
)
from scgo.utils.helpers import get_composition_counts


def test_rejects_path_when_parsed_count_exceeds_target():
    """Paths hinting at a larger stoichiometry than the target cannot be sub-compositions."""
    target = get_composition_counts(["Pt", "Pt"])
    db_path = "runs/Pt4_searches/run_20250101_120000/cluster.db"
    assert not _path_relevance_status(db_path, target)[0]


def test_accepts_path_when_parsed_is_subset_of_target():
    target = get_composition_counts(["Pt"] * 4)
    db_path = "runs/Pt2_searches/run_20250101_120000/cluster.db"
    assert _path_relevance_status(db_path, target)[0]


def test_rejects_path_when_composition_cannot_be_parsed_from_path():
    target = Counter({"Pt": 2})
    db_path = "some/flat/dir/minima.db"
    assert not _path_relevance_status(db_path, target)[0]


def test_prefilter_handles_algorithm_and_date_tags_without_oom():
    """Algorithm tags (GA), 8-digit date tags (D/C20261209), and huge suffixes prefilter safely."""
    target = Counter({"Pt": 6})
    assert _path_relevance_status(
        "runs/Pt5_GA_searches/run_001/cluster.db", target
    ) == (
        True,
        True,
    )
    assert _path_relevance_status(
        "runs/Pt5_D20261209_searches/run_001/cluster.db", target
    ) == (True, True)
    assert _path_relevance_status(
        "runs/Pt5_C20261209_searches/run_001/cluster.db", target
    ) == (True, True)
    assert _path_relevance_status(
        "runs/Pt5_C999999_searches/run_001/cluster.db", target
    ) == (False, True)
    assert _path_relevance_status(
        f"runs/Pt5_C{'9' * 5000}_searches/run_001/cluster.db", target
    ) == (True, True)
