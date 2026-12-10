"""Tests for automatic mtime/size-based DB candidate cache invalidation."""

from __future__ import annotations

import os
import time

import pytest
from ase_ga.data import DataConnection

from scgo.database import close_data_connection
from scgo.database.helpers import setup_database
from scgo.initialization.candidate_discovery import _load_db_candidates
from scgo.initialization.initializers import _find_smaller_candidates


def test_db_candidate_cache_auto_invalidates_on_update(tmp_path, pt2_atoms):
    """Updating a DB file invalidates candidate caches automatically (no manual clear)."""
    run_dir = tmp_path / "Pt2_searches" / "run_000"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "ga_go.db"

    # Create a SCGO DB and add a single non-final candidate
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

    # First call: should not find any seeds because we only accept final-tagged minima
    seeds = _find_smaller_candidates(["Pt", "Pt", "Pt"], db_glob_pattern=str(db_path))
    assert seeds == {}

    # Add a final-tagged candidate to the DB (changes file size & mtime)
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

    # Ensure file mtime advances even on coarse-grained filesystems
    now = time.time() + 2.0
    os.utime(db_path, (now, now))

    # Re-run finder with NO manual invalidation call: cache must refresh automatically
    seeds_after = _find_smaller_candidates(
        ["Pt", "Pt", "Pt"], db_glob_pattern=str(db_path)
    )
    assert "Pt2" in seeds_after
    assert len(seeds_after["Pt2"]) >= 1
    energy, atoms = seeds_after["Pt2"][0]
    assert atoms is not None
    assert energy == pytest.approx(9.0)


def test_missing_db_not_pinned_forever_once_created(tmp_path, pt2_atoms):
    """Querying a not-yet-created DB path must not pin an empty result forever."""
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
