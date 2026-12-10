"""Tests for SQLite DB stamping and bounded stat-validated caching."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scgo.exceptions import SCGODatabaseError
from scgo.metadata import db_stamp
from scgo.metadata.db_stamp import (
    clear_db_stamp_cache,
    get_db_stamp,
    is_scgo_db,
    stamp_db,
)
from scgo.metadata.persist import mark_final_minima_in_db


def test_db_stamp_handles_special_uri_characters_in_path(tmp_path: Path) -> None:
    special_dir = tmp_path / "dir#with?special%20chars"
    special_dir.mkdir()
    db_path = special_dir / "test#1?a=b%20.db"
    sqlite3.connect(str(db_path)).close()

    clear_db_stamp_cache()
    assert get_db_stamp(db_path) == {}
    assert is_scgo_db(db_path) is False

    stamp_db(db_path)
    meta = get_db_stamp(db_path)
    assert meta["created_by"] == "scgo"
    assert is_scgo_db(db_path) is True


def test_is_scgo_db_does_not_cache_transient_sqlite_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "transient.db"
    sqlite3.connect(str(db_path)).close()
    stamp_db(db_path)
    clear_db_stamp_cache()

    real_connect = sqlite3.connect
    calls = {"n": 0}

    def _flaky_connect(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(db_stamp.sqlite3, "connect", _flaky_connect)

    # First call hits transient lock -> returns False without poisoning cache.
    assert is_scgo_db(db_path) is False
    # Second call succeeds and returns True.
    assert is_scgo_db(db_path) is True


def test_is_scgo_db_invalidates_when_file_stat_changes(tmp_path: Path) -> None:
    db_path = tmp_path / "mutated.db"
    sqlite3.connect(str(db_path)).close()
    clear_db_stamp_cache()
    assert is_scgo_db(db_path) is False

    # Stamp via raw sqlite3 without calling clear_db_stamp_cache().
    with sqlite3.connect(str(db_path)) as conn:
        db_stamp._upsert_scgo_metadata_keys(conn, schema_version=2)
        conn.commit()

    # File size / mtime_ns changed -> cache entry must refresh automatically.
    assert is_scgo_db(db_path) is True


def test_is_scgo_db_cache_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_db_stamp_cache()
    monkeypatch.setattr(db_stamp, "_MAX_DB_STAMP_CACHE_SIZE", 2)

    paths = []
    for idx in range(4):
        p = tmp_path / f"db_{idx}.db"
        sqlite3.connect(str(p)).close()
        paths.append(p)
        is_scgo_db(p)

    assert len(db_stamp._scgo_database_cache) <= 2


def test_mark_final_minima_propagates_database_errors(tmp_path: Path) -> None:
    from ase import Atoms

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file at all")

    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(SCGODatabaseError):
        mark_final_minima_in_db(
            [{"atoms": atoms, "final_id": "fid-1", "rank": 1}],
            base_dir=tmp_path,
            db_paths=[corrupt_db],
        )
