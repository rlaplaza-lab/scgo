"""Tests for SQLite DB stamping and bounded stat-validated caching."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scgo.exceptions import SCGODatabaseError
from scgo.metadata import db_stamp
from scgo.metadata.db_stamp import (
    _read_db_stamp,
    clear_db_stamp_cache,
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
    assert _read_db_stamp(db_path) == ({}, True)
    assert is_scgo_db(db_path) is False

    stamp_db(db_path)
    meta, ok = _read_db_stamp(db_path)
    assert ok is True and meta["created_by"] == "scgo"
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
    from contextlib import closing

    with closing(sqlite3.connect(str(db_path))) as conn:
        db_stamp._upsert_scgo_metadata_keys(conn, schema_version=2)
        conn.commit()

    # File size / mtime_ns changed -> cache entry must refresh automatically.
    assert is_scgo_db(db_path) is True


def test_is_scgo_db_cache_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_db_stamp_cache()
    monkeypatch.setattr(db_stamp._scgo_database_cache, "_maxsize", 2)

    paths = []
    for idx in range(4):
        p = tmp_path / f"db_{idx}.db"
        sqlite3.connect(str(p)).close()
        paths.append(p)
        is_scgo_db(p)

    assert len(db_stamp._scgo_database_cache) == 2
    assert list(db_stamp._scgo_database_cache.snapshot()) == [
        str(paths[2].resolve()),
        str(paths[3].resolve()),
    ]

    # Touching paths[2] promotes it to MRU so inserting db_4 evicts paths[3].
    assert is_scgo_db(paths[2]) is False
    p4 = tmp_path / "db_4.db"
    sqlite3.connect(str(p4)).close()
    assert is_scgo_db(p4) is False
    assert len(db_stamp._scgo_database_cache) == 2
    assert list(db_stamp._scgo_database_cache.snapshot()) == [
        str(paths[2].resolve()),
        str(p4.resolve()),
    ]

    # stamp_db invalidates only the stamped path, leaving unrelated entries cached.
    stamp_db(paths[2])
    assert list(db_stamp._scgo_database_cache.snapshot()) == [str(p4.resolve())]
    assert is_scgo_db(paths[2]) is True


def test_is_scgo_db_invalidates_on_wal_only_write_and_is_thread_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    clear_db_stamp_cache()
    wal_db = tmp_path / "wal_only.db"
    with closing(sqlite3.connect(str(wal_db))) as setup_conn:
        setup_conn.execute("PRAGMA journal_mode=WAL;")
        setup_conn.execute("CREATE TABLE dummy (x INTEGER);")
        setup_conn.execute("INSERT INTO dummy VALUES (1);")
        setup_conn.commit()

    # Hold an active read transaction so subsequent writes stay in -wal without
    # checkpointing into the main .db file.
    reader = sqlite3.connect(str(wal_db))
    try:
        reader.execute("BEGIN")
        assert reader.execute("SELECT x FROM dummy").fetchall() == [(1,)]

        assert is_scgo_db(wal_db) is False
        main_stat_before = (wal_db.stat().st_mtime_ns, wal_db.stat().st_size)

        with closing(sqlite3.connect(str(wal_db))) as writer:
            db_stamp._upsert_scgo_metadata_keys(writer, schema_version=2)
            writer.commit()

        main_stat_after = (wal_db.stat().st_mtime_ns, wal_db.stat().st_size)
        assert main_stat_after == main_stat_before
        assert Path(f"{wal_db}-wal").exists()
        assert is_scgo_db(wal_db) is True
    finally:
        reader.rollback()
        reader.close()

    # Exercise concurrent LRU reads/evictions/stamps under lock contention.
    monkeypatch.setattr(db_stamp._scgo_database_cache, "_maxsize", 4)
    pool_dbs = []
    for i in range(12):
        p = tmp_path / f"concurrent_{i}.db"
        sqlite3.connect(str(p)).close()
        if i % 2 == 0:
            stamp_db(p)
        pool_dbs.append(p)

    def _worker(idx: int) -> bool:
        target = pool_dbs[idx % len(pool_dbs)]
        return is_scgo_db(target)

    with ThreadPoolExecutor(max_workers=8) as ex:
        verdicts = list(ex.map(_worker, range(64)))

    assert verdicts == [(i % len(pool_dbs)) % 2 == 0 for i in range(64)]
    assert len(db_stamp._scgo_database_cache) == 4


def test_mark_final_minima_propagates_database_errors(tmp_path: Path) -> None:
    from ase import Atoms

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database file at all")

    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    with pytest.raises(SCGODatabaseError, match="Failed marking final minima"):
        mark_final_minima_in_db(
            [{"atoms": atoms, "final_id": "fid-1", "rank": 1}],
            base_dir=tmp_path,
            db_paths=[corrupt_db],
        )


def test_is_scgo_db_rejects_missing_and_unsupported_schema_versions(
    tmp_path: Path,
) -> None:
    from contextlib import closing

    bad_db = tmp_path / "missing_schema.db"
    with closing(sqlite3.connect(bad_db)) as conn:
        conn.execute("CREATE TABLE scgo_metadata (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute(
            "INSERT INTO scgo_metadata(key, value) VALUES ('created_by', 'scgo')"
        )
        conn.commit()
    clear_db_stamp_cache()
    assert is_scgo_db(bad_db) is False

    for bad_ver in (1, 99):
        ver_db = tmp_path / f"schema_v{bad_ver}.db"
        sqlite3.connect(str(ver_db)).close()
        stamp_db(ver_db, schema_version=bad_ver)
        assert is_scgo_db(ver_db) is False
