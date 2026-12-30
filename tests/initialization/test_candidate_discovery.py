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
from tests.helpers import write_minima_db
from tests.symmetry_fixtures import write_seed_db

pytestmark = pytest.mark.requires_cache_isolation

# raw_score values written to the DB; the discovery energy is -raw_score.
PT2_RAW_SCORES = [-1.0, -5.0, -3.0, -2.0, -4.0]


def _pt2_geometry(index: int) -> Atoms:
    """Return a distinct (non-duplicate) Pt2 geometry."""
    return Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.2 + 0.3 * index, 0.0, 0.0]])


def _write_discovery_db(tmp_path: Path) -> str:
    """Write a discovery database with several distinct Pt2 minima."""
    db_path = tmp_path / "Pt2_searches" / "run_001" / "cluster.db"
    write_seed_db(
        db_path,
        [(-raw_score, _pt2_geometry(i)) for i, raw_score in enumerate(PT2_RAW_SCORES)],
        cell_side=None,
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


def _insert_relaxed_step(
    da: DataConnection,
    atoms: Atoms,
    raw_score: float,
    *,
    confid: int = 1,
    final: bool = True,
    description: str = "test:insert",
) -> None:
    copy = atoms.copy()
    kvp: dict[str, Any] = {"raw_score": raw_score}
    if final:
        kvp["final_unique_minimum"] = True
    copy.info["key_value_pairs"] = kvp
    copy.info["data"] = {}
    copy.info["confid"] = confid
    da.add_unrelaxed_candidate(copy, description=description)
    da.add_relaxed_step(copy)


def test_db_candidate_cache_auto_invalidates_on_update(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Updating a DB file invalidates candidate caches automatically via mtime and size."""
    run_dir = tmp_path / "Pt2_searches" / "run_000"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "ga_go.db"

    da = setup_database(run_dir, "ga_go.db", pt2_atoms, initial_candidate=None)
    try:
        _insert_relaxed_step(da, pt2_atoms, -10.0, confid=1, final=False)
    finally:
        close_data_connection(da)

    seeds, _ = _discover_all_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=str(db_path), include_exact=False
    )
    assert seeds == {}

    da2 = DataConnection(str(db_path))
    try:
        _insert_relaxed_step(da2, pt2_atoms, -9.0, confid=2, final=True)
    finally:
        close_data_connection(da2)

    now = time.time() + 2.0
    os.utime(db_path, (now, now))

    seeds_after, _ = _discover_all_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=str(db_path), include_exact=False
    )
    assert "Pt2" in seeds_after and len(seeds_after["Pt2"]) >= 1
    energy, atoms = seeds_after["Pt2"][0]
    assert atoms is not None and energy == pytest.approx(9.0)


def test_missing_db_not_pinned_forever_once_created(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Querying a not-yet-created DB path does not pin an empty result once created."""
    run_dir = tmp_path / "Pt2_searches" / "run_001"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "ga_go.db"

    mtime_before, entries_before = _load_db_candidates(str(db_path))
    assert mtime_before == pytest.approx(0.0, abs=1e-8) and entries_before == []

    da = setup_database(run_dir, "ga_go.db", pt2_atoms, initial_candidate=None)
    try:
        _insert_relaxed_step(da, pt2_atoms, -8.5, confid=1, final=True)
    finally:
        close_data_connection(da)

    mtime_after, entries_after = _load_db_candidates(str(db_path))
    assert mtime_after > 0.0 and len(entries_after) == 1
    assert entries_after[0][1] == pytest.approx(8.5)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tmp/H2O2Pt5_searches/run_001", Counter({"H": 2, "O": 2, "Pt": 5})),
        (
            "/tmp/campaign/Pt5_OH_OH_graphite_searches/run_001",
            Counter({"Pt": 5, "O": 2, "H": 2}),
        ),
        ("Pt5_slab_searches", Counter({"Pt": 5})),
        ("Au2Pt3_searches", Counter({"Au": 2, "Pt": 3})),
        ("/tmp/results/run_001", None),
        ("Pt5_GA_searches/run_001", Counter({"Pt": 5})),
        ("Pt5_D20261209_searches/run_001", Counter({"Pt": 5})),
        ("GA_searches/run_001", None),
        ("Pt0_searches/run_001", None),
        ("Pt5_C999999_searches/run_001", Counter({"Pt": 5, "C": 999999})),
        ("Pt5_C20261209_searches/run_001", Counter({"Pt": 5})),
        (f"Pt5_C{'9' * 5000}_searches/run_001", Counter({"Pt": 5})),
        (
            "/tmp/Au10_searches/nested/Pt3_searches/run_001/cluster.db",
            Counter({"Pt": 3}),
        ),
    ],
)
def test_parse_composition_from_path(path: str, expected: Counter[str] | None) -> None:
    """Path composition parser handles packed/component formulas, tags, nesting, and huge counts."""
    assert _parse_composition_from_path(path) == expected


@pytest.mark.parametrize(
    "segment",
    [
        "GA",
        "D20261209",
        "C20261209",
        "X5",
        "Pt0",
        f"Pt{'9' * 5000}",
        f"C{'1' * 4500}H4",
    ],
)
def test_symbols_from_formula_segment_rejects_invalid_tokens(segment: str) -> None:
    """Non-element tags, dummy X, zero counts, date tags, and >4300-digit counts return None."""
    assert _symbols_from_formula_segment(segment) is None


@pytest.mark.parametrize(
    ("db_path", "target", "expected"),
    [
        (
            "runs/Pt4_searches/run_20250101_120000/cluster.db",
            Counter({"Pt": 2}),
            (False, True),
        ),
        (
            "runs/Pt2_searches/run_20250101_120000/cluster.db",
            Counter({"Pt": 4}),
            (True, True),
        ),
        ("some/flat/dir/minima.db", Counter({"Pt": 2}), (False, False)),
        ("runs/Pt5_GA_searches/run_001/cluster.db", Counter({"Pt": 6}), (True, True)),
        (
            "runs/Pt5_D20261209_searches/run_001/cluster.db",
            Counter({"Pt": 6}),
            (True, True),
        ),
        (
            "runs/Pt5_C20261209_searches/run_001/cluster.db",
            Counter({"Pt": 6}),
            (True, True),
        ),
        (
            "runs/Pt5_C999999_searches/run_001/cluster.db",
            Counter({"Pt": 6}),
            (False, True),
        ),
        (
            f"runs/Pt5_C{'9' * 5000}_searches/run_001/cluster.db",
            Counter({"Pt": 6}),
            (True, True),
        ),
    ],
)
def test_path_relevance_status(
    db_path: str, target: Counter[str], expected: tuple[bool, bool]
) -> None:
    """Path relevance prefilter accepts subsets and rejects supersets or unparseable paths."""
    assert _path_relevance_status(db_path, target) == expected


def test_discover_all_candidates_caches_exact_on_sub_only_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pt2_atoms: Atoms,
    pt3_atoms: Atoms,
) -> None:
    """include_exact=False populates both buckets so a follow-up include_exact=True hits cache."""
    from scgo.utils.cache import get_global_cache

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
