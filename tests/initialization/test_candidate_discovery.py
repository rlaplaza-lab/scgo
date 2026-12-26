"""Tests for seed candidate discovery, path parsing, pre-filtering, caching, and deduplication."""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase_ga.data import DataConnection
from numpy.random import Generator

from scgo.database import close_data_connection
from scgo.database.helpers import setup_database
from scgo.initialization import candidate_discovery
from scgo.initialization.candidate_discovery import (
    _discover_all_candidates,
    _load_db_candidates,
    _parse_composition_from_path,
    _path_relevance_status,
    _symbols_from_formula_segment,
    deduplicate_seed_candidates,
)
from scgo.utils.helpers import get_composition_counts
from tests.helpers import write_minima_db

pytestmark = pytest.mark.requires_cache_isolation

# raw_score values written to the DB; the discovery energy is -raw_score.
PT2_RAW_SCORES = [-1.0, -5.0, -3.0, -2.0, -4.0]


def _pt2_geometry(index: int) -> Atoms:
    """Return a distinct (non-duplicate) Pt2 geometry."""
    return Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.2 + 0.3 * index, 0.0, 0.0]])


def _write_discovery_db(tmp_path: Path) -> str:
    """Write a discovery database with several distinct Pt2 minima."""
    db_path = tmp_path / "Pt2_searches" / "run_001" / "cluster.db"
    write_minima_db(
        db_path,
        [
            (_pt2_geometry(i), -raw_score, {"gaid": i + 1})
            for i, raw_score in enumerate(PT2_RAW_SCORES)
        ],
    )
    return str(db_path)


class TestSeedCandidateTruncation:
    """Truncation retains the lowest-energy seed candidates."""

    def test_truncation_keeps_lowest_energy_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Arbitrary dedup ordering does not leak into the truncated result."""
        db_path = _write_discovery_db(tmp_path)

        real_dedup = candidate_discovery.deduplicate_seed_candidates

        def _shuffled_dedup(
            entries: list[tuple[float, Atoms]], *args: Any, **kwargs: Any
        ) -> list[tuple[float, Atoms]]:
            """Emulate the unordered dedup contract."""
            deduped = real_dedup(entries, *args, **kwargs)
            return list(reversed(deduped))

        monkeypatch.setattr(
            candidate_discovery, "deduplicate_seed_candidates", _shuffled_dedup
        )
        monkeypatch.setattr(candidate_discovery, "_MAX_CANDIDATES_PER_FORMULA", 2)

        candidates, _ = _discover_all_candidates(
            ["Pt", "Pt", "Pt"], db_path, include_exact=False
        )

        assert "Pt2" in candidates
        energies = [energy for energy, _ in candidates["Pt2"]]
        assert len(energies) == 2

        all_energies = sorted(-score for score in PT2_RAW_SCORES)
        assert energies == pytest.approx(all_energies[:2])

    def test_untruncated_results_are_energy_sorted(self, tmp_path: Path) -> None:
        """Discovery results come back in ascending energy order."""
        db_path = _write_discovery_db(tmp_path)

        candidates, _ = _discover_all_candidates(
            ["Pt", "Pt", "Pt"], db_path, include_exact=False
        )

        energies = [energy for energy, _ in candidates["Pt2"]]
        assert energies == sorted(energies)
        assert energies == pytest.approx(sorted(-score for score in PT2_RAW_SCORES))


class TestDeduplicateSeedCandidates:
    """Contracts for the deduplication helper applied before truncation."""

    def test_dedup_keeps_all_distinct_geometries(self) -> None:
        """Distinct geometries survive deduplication."""
        entries = [
            (float(-score), _pt2_geometry(i)) for i, score in enumerate(PT2_RAW_SCORES)
        ]
        deduped = deduplicate_seed_candidates(entries)
        assert len(deduped) == len(entries)

    def test_dedup_collapses_identical_geometries(self) -> None:
        """Identical geometries in the same energy bin collapse to one entry."""
        entries = [(1.0, _pt2_geometry(0)), (1.0, _pt2_geometry(0))]
        deduped = deduplicate_seed_candidates(entries, energy_bin=0.0)
        assert len(deduped) == 1

    def test_lowest_energy_rows_after_sorting(self, rng: Generator) -> None:
        """Sorting the dedup output by energy keeps the lowest-energy rows."""
        order = rng.permutation(len(PT2_RAW_SCORES))
        entries = [(float(-PT2_RAW_SCORES[i]), _pt2_geometry(int(i))) for i in order]

        deduped = sorted(deduplicate_seed_candidates(entries), key=lambda e: e[0])
        assert [energy for energy, _ in deduped[:2]] == pytest.approx(
            sorted(-score for score in PT2_RAW_SCORES)[:2]
        )

    def test_dedup_preserves_multi_element_homotops(self) -> None:
        """Distinct homotops sharing identical coordinates are not collapsed."""
        coords = [
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [0.0, 2.7, 0.0],
            [0.0, 0.0, 2.9],
        ]
        homotop_a = Atoms(["Pt", "Pt", "Au", "Au"], positions=coords)
        homotop_b = Atoms(["Pt", "Au", "Pt", "Au"], positions=coords)
        assert candidate_discovery.get_structure_signature(
            homotop_a
        ) != candidate_discovery.get_structure_signature(homotop_b)

        deduped = deduplicate_seed_candidates(
            [(1.0, homotop_a), (1.0, homotop_b)], energy_bin=0.0
        )
        assert len(deduped) == 2

    def test_deduplicate_seed_candidates_handles_non_finite_energies(self) -> None:
        a1 = _pt2_geometry(1)
        a2 = _pt2_geometry(3)
        entries = [
            (float("nan"), a1.copy()),
            (float("inf"), a1.copy()),
            (-1.0, a1.copy()),
            (-2.0, a2.copy()),
        ]
        assert len(deduplicate_seed_candidates(entries)) == 3


def test_db_candidate_cache_auto_invalidates_on_update(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Updating a DB file invalidates candidate caches automatically via mtime and size."""
    run_dir = tmp_path / "Pt2_searches" / "run_000"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "ga_go.db"

    da = setup_database(run_dir, "ga_go.db", pt2_atoms, initial_candidate=None)
    try:
        a = pt2_atoms.copy()
        a.info.setdefault("key_value_pairs", {})
        a.info["key_value_pairs"]["raw_score"] = -10.0
        a.info.setdefault("data", {})
        a.info.setdefault("confid", 1)
        da.add_unrelaxed_candidate(a, description="test:insert1")
        da.add_relaxed_step(a)
    finally:
        close_data_connection(da)

    seeds, _ = _discover_all_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=str(db_path), include_exact=False
    )
    assert seeds == {}

    da2 = DataConnection(str(db_path))
    try:
        b = pt2_atoms.copy()
        b.info.setdefault("key_value_pairs", {})
        b.info["key_value_pairs"]["raw_score"] = -9.0
        b.info["key_value_pairs"]["final_unique_minimum"] = True
        b.info.setdefault("data", {})
        b.info.setdefault("confid", 2)
        da2.add_unrelaxed_candidate(b, description="test:insert2")
        da2.add_relaxed_step(b)
    finally:
        close_data_connection(da2)

    now = time.time() + 2.0
    os.utime(db_path, (now, now))

    seeds_after, _ = _discover_all_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=str(db_path), include_exact=False
    )
    assert "Pt2" in seeds_after
    assert len(seeds_after["Pt2"]) >= 1
    energy, atoms = seeds_after["Pt2"][0]
    assert atoms is not None
    assert energy == pytest.approx(9.0)


def test_missing_db_not_pinned_forever_once_created(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Querying a not-yet-created DB path does not pin an empty result once created."""
    run_dir = tmp_path / "Pt2_searches" / "run_001"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "ga_go.db"

    mtime_before, entries_before = _load_db_candidates(str(db_path))
    assert mtime_before == pytest.approx(0.0, abs=1e-8)
    assert entries_before == []

    da = setup_database(run_dir, "ga_go.db", pt2_atoms, initial_candidate=None)
    try:
        a = pt2_atoms.copy()
        a.info.setdefault("key_value_pairs", {})
        a.info["key_value_pairs"]["raw_score"] = -8.5
        a.info["key_value_pairs"]["final_unique_minimum"] = True
        a.info.setdefault("data", {})
        a.info.setdefault("confid", 1)
        da.add_unrelaxed_candidate(a, description="test:created")
        da.add_relaxed_step(a)
    finally:
        close_data_connection(da)

    mtime_after, entries_after = _load_db_candidates(str(db_path))
    assert mtime_after > 0.0
    assert len(entries_after) == 1
    assert entries_after[0][1] == pytest.approx(8.5)


def test_parse_packed_adsorbate_metal_formula_accepted() -> None:
    """Packed ASE formulas parse as element count Counters."""
    assert _parse_composition_from_path("/tmp/H2O2Pt5_searches/run_001") == Counter(
        {"H": 2, "O": 2, "Pt": 5}
    )


def test_parse_component_path_key_skips_surface_name() -> None:
    assert _parse_composition_from_path(
        "/tmp/campaign/Pt5_OH_OH_graphite_searches/run_001"
    ) == Counter({"Pt": 5, "O": 2, "H": 2})


def test_parse_component_path_key_skips_default_slab_name() -> None:
    assert _parse_composition_from_path("Pt5_slab_searches") == Counter({"Pt": 5})


def test_parse_bimetallic_cluster_formula() -> None:
    assert _parse_composition_from_path("Au2Pt3_searches") == Counter(
        {"Au": 2, "Pt": 3}
    )


def test_parse_unparseable_returns_none() -> None:
    assert _parse_composition_from_path("/tmp/results/run_001") is None


def test_parse_skips_non_element_tags_and_dummy_symbols() -> None:
    """Non-element tokens like GA, D20261209, and dummy X are skipped."""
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


def test_parse_large_numeric_suffix_does_not_oom() -> None:
    """6-digit suffixes stay O(1) as Counter counts; >6-digit date/huge tags are skipped."""
    parsed = _parse_composition_from_path("Pt5_C999999_searches/run_001")
    assert parsed == Counter({"Pt": 5, "C": 999999})
    assert _symbols_from_formula_segment("C20261209") is None
    assert _parse_composition_from_path("Pt5_C20261209_searches/run_001") == Counter(
        {"Pt": 5}
    )


def test_symbols_from_formula_segment_rejects_huge_digit_counts_cleanly() -> None:
    """Count strings exceeding Python's 4300-digit int conversion cap return None."""
    huge_digits = "9" * 5000
    assert _symbols_from_formula_segment(f"Pt{huge_digits}") is None
    assert _symbols_from_formula_segment(f"C{'1' * 4500}H4") is None
    assert _parse_composition_from_path(
        f"Pt5_C{huge_digits}_searches/run_001"
    ) == Counter({"Pt": 5})


def test_parse_innermost_searches_dir_wins() -> None:
    """When nested *_searches directories exist, the innermost directory wins."""
    assert _parse_composition_from_path(
        "/tmp/Au10_searches/nested/Pt3_searches/run_001/cluster.db"
    ) == Counter({"Pt": 3})


def test_rejects_path_when_parsed_count_exceeds_target() -> None:
    """Paths hinting at a larger stoichiometry than the target cannot be sub-compositions."""
    target = get_composition_counts(["Pt", "Pt"])
    db_path = "runs/Pt4_searches/run_20250101_120000/cluster.db"
    assert not _path_relevance_status(db_path, target)[0]


def test_accepts_path_when_parsed_is_subset_of_target() -> None:
    target = get_composition_counts(["Pt"] * 4)
    db_path = "runs/Pt2_searches/run_20250101_120000/cluster.db"
    assert _path_relevance_status(db_path, target)[0]


def test_rejects_path_when_composition_cannot_be_parsed_from_path() -> None:
    target = Counter({"Pt": 2})
    db_path = "some/flat/dir/minima.db"
    assert not _path_relevance_status(db_path, target)[0]


def test_prefilter_handles_algorithm_and_date_tags_without_oom() -> None:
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


def test_discover_all_candidates_caches_exact_on_sub_only_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pt2_atoms: Atoms,
    pt3_atoms: Atoms,
) -> None:
    """include_exact=False populates both buckets so a follow-up include_exact=True hits cache."""
    from scgo.utils.cache import get_global_cache
    from tests.helpers import write_minima_db

    sub_db = write_minima_db(
        tmp_path / "Pt2_searches" / "run_001" / "ga_go.db", [(pt2_atoms.copy(), -5.0)]
    )
    exact_db = write_minima_db(
        tmp_path / "Pt3_searches" / "run_001" / "ga_go.db", [(pt3_atoms.copy(), -9.0)]
    )
    assert sub_db.exists() and exact_db.exists()

    get_global_cache().clear_namespace("composition")
    load_calls = 0
    real_load = candidate_discovery._load_db_candidates

    def _spy_load(path: str, *, clone: bool = True):
        nonlocal load_calls
        load_calls += 1
        return real_load(path, clone=clone)

    monkeypatch.setattr(candidate_discovery, "_load_db_candidates", _spy_load)
    glob_pat = str(tmp_path / "**" / "*.db")

    sub1, exact1 = _discover_all_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=glob_pat, include_exact=False
    )
    assert "Pt2" in sub1 and exact1 == {}
    calls_after_first = load_calls
    assert calls_after_first == 2

    sub2, exact2 = _discover_all_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=glob_pat, include_exact=True
    )
    assert "Pt2" in sub2 and "Pt3" in exact2
    assert load_calls == calls_after_first
