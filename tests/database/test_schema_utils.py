import contextlib
import sqlite3
from pathlib import Path

import pytest

from scgo.database.connection import get_connection
from scgo.database.discovery import discover_db_files
from scgo.database.helpers import extract_minima_from_database_file
from scgo.database.streaming import iter_relaxed_structures
from scgo.metadata.db_stamp import get_db_stamp, is_scgo_db


def _create_dummy_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        # Minimal table to emulate an ASE DB file (no scgo_metadata)
        conn.execute(
            "CREATE TABLE systems (id INTEGER PRIMARY KEY, energy REAL, key_value_pairs TEXT)"
        )
        conn.commit()


def test_get_db_stamp_returns_empty_for_non_scgo_db(tmp_path: Path):
    run_dir = tmp_path / "run_000"
    db_path = run_dir / "ga_go.db"
    _create_dummy_db(db_path)

    assert get_db_stamp(db_path) == {}
    assert not is_scgo_db(db_path)


def test_stamp_db_invalidates_is_scgo_db_cache(tmp_path: Path):
    from scgo.metadata.db_stamp import stamp_db

    run_dir = tmp_path / "run_000"
    db_path = run_dir / "ga_go.db"
    _create_dummy_db(db_path)

    assert not is_scgo_db(db_path)  # caches False
    stamp_db(db_path)
    assert is_scgo_db(db_path)  # must not keep stale False


def test_find_databases_skips_non_scgo_db(tmp_path: Path):
    run_dir = tmp_path / "run_000"
    db_path = run_dir / "ga_go.db"
    _create_dummy_db(db_path)

    found = discover_db_files(
        tmp_path,
        db_filename="*.db",
        merge_registry=True,
        require_scgo=True,
        nested_under_run=True,
    )
    # Should skip the non-SCGO DB created above
    assert db_path not in found
    assert found == []


def test_extract_minima_and_iter_relaxed_structures_on_non_scgo_db(tmp_path: Path):
    from ase import Atoms
    from ase.db import connect as ase_db_connect

    run_dir = tmp_path / "run_000"
    db_path = run_dir / "ga_go.db"
    _create_dummy_db(db_path)

    # Non-SCGO SQLite file is skipped before opening ASE DataConnection.
    assert extract_minima_from_database_file(db_path, "run_000") == []

    # A valid unstamped ASE DB is also skipped by extract_minima_from_database_file,
    # while iter_relaxed_structures streams its relaxed rows when given an open connection.
    ase_only_path = run_dir / "plain_ase.db"
    with ase_db_connect(str(ase_only_path)) as db:
        db.write(
            Atoms("Pt", positions=[[0.0, 0.0, 0.0]]),
            relaxed=1,
            raw_score=-1.5,
        )
    assert is_scgo_db(ase_only_path) is False
    assert extract_minima_from_database_file(ase_only_path, "run_000") == []
    with get_connection(ase_only_path) as da:
        streamed = list(iter_relaxed_structures(da, ase_only_path))
    assert len(streamed) == 1
    assert streamed[0][0] == pytest.approx(1.5)


def test_setup_database_marks_scgo_db(tmp_path: Path):
    from ase import Atoms

    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database

    run_dir = tmp_path / "run_000"
    template = Atoms(["Pt", "Pt"], positions=[(0, 0, 0), (0, 0, 1)])

    da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)
    try:
        db_path = run_dir / "ga_go.db"
        meta = get_db_stamp(db_path)
        assert meta.get("created_by") == "scgo"
        assert "schema_version" in meta and int(meta["schema_version"]) >= 1
    finally:
        # Ensure resources cleaned up
        close_data_connection(da)


def test_setup_database_raises_when_stamp_fails(tmp_path: Path, monkeypatch):
    from ase import Atoms

    from scgo.database.exceptions import DatabaseSetupError
    from scgo.database.helpers import setup_database

    run_dir = tmp_path / "run_stamp_fail"
    template = Atoms(["Pt", "Pt"], positions=[(0, 0, 0), (0, 0, 1)])

    def _fail_stamp(_conn, **_kwargs):
        raise OSError("simulated stamp failure")

    monkeypatch.setattr("scgo.database.helpers._upsert_scgo_metadata_keys", _fail_stamp)
    monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
    with pytest.raises(DatabaseSetupError, match="Failed to setup database"):
        setup_database(run_dir, "ga_go.db", template, initial_candidate=template)


def test_load_previous_run_results_skips_corrupt_db(tmp_path: Path, monkeypatch):
    """Multi-file load continues when one extract raises SCGODatabaseError."""
    from ase import Atoms

    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import (
        extract_minima_from_database_file,
        load_previous_run_results,
        setup_database,
    )
    from scgo.exceptions import SCGODatabaseError

    good_run = tmp_path / "run_good"
    bad_run = tmp_path / "run_bad"
    template = Atoms(["Pt", "Pt"], positions=[(0, 0, 0), (0, 0, 2.5)])

    for run_dir, run_name in ((good_run, "run_good"), (bad_run, "run_bad")):
        da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)
        try:
            a = template.copy()
            a.info["data"] = {}
            a.info["key_value_pairs"] = {
                "raw_score": -1.0,
                "final_unique_minimum": True,
                "run_id": run_name,
            }
            da.add_relaxed_step(a)
        finally:
            close_data_connection(da)

    real_extract = extract_minima_from_database_file
    bad_calls = {"count": 0}

    def _flaky(db_path, run_id, **kwargs):
        if "run_bad" in str(db_path):
            bad_calls["count"] += 1
            raise SCGODatabaseError("simulated corrupt extract")
        return real_extract(db_path, run_id, **kwargs)

    monkeypatch.setattr(
        "scgo.database.helpers.extract_minima_from_database_file", _flaky
    )
    minima = load_previous_run_results(str(tmp_path), composition=["Pt", "Pt"])
    assert bad_calls["count"] == 1
    assert len(minima) == 1


def test_find_databases_includes_scgo_db(tmp_path: Path):
    from ase import Atoms

    from scgo.database.helpers import setup_database

    run_dir = tmp_path / "run_000"
    template = Atoms(["Pt", "Pt"], positions=[(0, 0, 0), (0, 0, 1)])

    # Create a proper SCGO DB
    da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)
    try:
        found = discover_db_files(
            tmp_path,
            db_filename="*.db",
            merge_registry=True,
            require_scgo=True,
            nested_under_run=True,
        )
        assert (run_dir / "ga_go.db") in found
    finally:
        from scgo.database.connection import close_data_connection

        close_data_connection(da)
