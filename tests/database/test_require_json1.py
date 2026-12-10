import sqlite3

import pytest

import scgo.database.connection as conn_mod
from scgo.exceptions import SCGODatabaseError


def test_ensure_sqlite_json1_raises_database_error_when_missing():
    """Real _ensure_sqlite_json1 wraps SQLite OperationalError into SCGODatabaseError."""

    class _NoJson1Conn:
        def execute(self, _sql):
            raise sqlite3.OperationalError("no such function: json_extract")

    with pytest.raises(SCGODatabaseError, match="SQLite JSON1 extension is required"):
        conn_mod._ensure_sqlite_json1(_NoJson1Conn())  # type: ignore[arg-type]


def test_get_connection_propagates_json1_error_and_closes_handle(monkeypatch, tmp_path):
    """get_connection propagates SCGODatabaseError and closes the handle on failure."""
    db_path = tmp_path / "test.db"
    db_path.touch()

    opened: list[object] = []
    real_open = conn_mod.DataConnection

    def _tracking_dc(path):
        da = real_open(path)
        opened.append(da)
        return da

    def _fail_json1(conn):
        raise SCGODatabaseError("SQLite JSON1 extension is required")

    monkeypatch.setattr(conn_mod, "DataConnection", _tracking_dc)
    monkeypatch.setattr(conn_mod, "_ensure_sqlite_json1", _fail_json1)

    with (
        pytest.raises(SCGODatabaseError, match="SQLite JSON1 extension is required"),
        conn_mod.get_connection(db_path),
    ):
        pass

    assert len(opened) == 1
    assert getattr(opened[0].c, "connection", None) is None  # type: ignore[attr-defined]


def test_get_connection_succeeds_when_json1_available(tmp_path):
    # Sanity check using a real connection; should not raise
    db_path = tmp_path / "test_ok.db"
    db_path.touch()
    with conn_mod.get_connection(db_path) as db, db.c.managed_connection() as conn:
        cur = conn.execute("SELECT 1")
        assert cur.fetchone()[0] == 1
