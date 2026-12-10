"""SQLite ``scgo_metadata`` table — DB identity / schema stamp.

Distinct from structure tags (:mod:`scgo.metadata.atoms`) and from the
output-JSON provenance header (:mod:`scgo.metadata.provenance`).
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections import OrderedDict
from pathlib import Path

from scgo.utils.logging import get_logger

logger = get_logger(__name__)

CURRENT_DB_SCHEMA_VERSION = 2

SCGO_METADATA_DDL = """
CREATE TABLE IF NOT EXISTS scgo_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
)
"""

_RO_CONNECT_TIMEOUT_SECONDS = 5.0
_MAX_DB_STAMP_CACHE_SIZE = 1024


def _upsert_scgo_metadata_keys(
    conn: sqlite3.Connection, *, schema_version: int
) -> None:
    conn.execute(SCGO_METADATA_DDL)
    conn.execute(
        "INSERT OR REPLACE INTO scgo_metadata (key, value) VALUES ('created_by', 'scgo')"
    )
    conn.execute(
        "INSERT OR REPLACE INTO scgo_metadata (key, value) VALUES ('schema_version', ?)",
        (str(schema_version),),
    )


def _read_db_stamp(resolved_path: Path) -> tuple[dict[str, str], bool]:
    """Read ``scgo_metadata`` read-only; return ``(metadata, cacheable)``.

    Transient SQLite/OS errors (locks, I/O errors, missing files) return
    ``({}, False)`` so callers never cache a spurious ``False`` verdict.
    """
    uri = f"{resolved_path.as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=_RO_CONNECT_TIMEOUT_SECONDS)
    except (sqlite3.DatabaseError, OSError) as exc:
        logger.debug("Could not open scgo_metadata from %s: %s", resolved_path, exc)
        return {}, False

    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='scgo_metadata'"
        )
        if cur.fetchone() is None:
            return {}, True
        rows = conn.execute("SELECT key, value FROM scgo_metadata").fetchall()
        return {r[0]: r[1] for r in rows}, True
    except (sqlite3.DatabaseError, OSError) as exc:
        logger.debug("Could not read scgo_metadata from %s: %s", resolved_path, exc)
        return {}, False
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()


def get_db_stamp(db_path: str | Path) -> dict[str, str]:
    """Return key/value pairs from the ``scgo_metadata`` table, or {}."""
    meta, _ = _read_db_stamp(Path(db_path).resolve())
    return meta


# Bounded LRU cache mapping resolved path -> (mtime_ns, size, is_scgo).
_scgo_database_cache: OrderedDict[str, tuple[int, int, bool]] = OrderedDict()


def clear_db_stamp_cache() -> None:
    """Clear the :func:`is_scgo_db` memoization cache."""
    _scgo_database_cache.clear()


def is_scgo_db(db_path: str | Path) -> bool:
    """True if ``scgo_metadata.created_by`` is ``scgo``.

    Results are memoized in a bounded LRU cache validated by ``(mtime_ns, size)``.
    Transient open/read failures (e.g. lock contention or missing files) are not
    cached.
    """
    resolved = Path(db_path).resolve()
    try:
        st = resolved.stat()
    except OSError:
        return False

    mtime_ns = st.st_mtime_ns
    size = st.st_size
    key = str(resolved)
    cached = _scgo_database_cache.get(key)
    if cached is not None and cached[0] == mtime_ns and cached[1] == size:
        _scgo_database_cache.move_to_end(key)
        return cached[2]

    meta, cacheable = _read_db_stamp(resolved)
    result = bool(meta) and meta.get("created_by") == "scgo"
    if cacheable:
        _scgo_database_cache[key] = (mtime_ns, size, result)
        _scgo_database_cache.move_to_end(key)
        while len(_scgo_database_cache) > _MAX_DB_STAMP_CACHE_SIZE:
            _scgo_database_cache.popitem(last=False)
    return result


def stamp_db(db_path: str | Path, *, schema_version: int | None = None) -> None:
    """Write ``scgo_metadata`` so :func:`is_scgo_db` accepts this file.

    Called by :func:`~scgo.setup_database`, and by tests and
    tools that build SQLite files directly. Clears the :func:`is_scgo_db` cache.
    """
    # Local import: scgo.database.connection pulls in the scgo.database package,
    # which imports scgo.database.helpers, which imports this module.
    from scgo.database.connection import _run_sqlite

    ver = schema_version if schema_version is not None else CURRENT_DB_SCHEMA_VERSION
    path = str(db_path)

    def _stamp(conn: sqlite3.Connection) -> None:
        _upsert_scgo_metadata_keys(conn, schema_version=ver)

    _run_sqlite(path, _stamp)
    clear_db_stamp_cache()
