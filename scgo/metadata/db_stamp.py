"""SQLite ``scgo_metadata`` table — DB identity / schema stamp.

Distinct from structure tags (:mod:`scgo.metadata.atoms`) and from the
output-JSON provenance header (:mod:`scgo.metadata.provenance`).
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scgo.database.constants import (
    DEFAULT_DB_STAMP_CACHE_MAX_SIZE,
    DEFAULT_SQLITE_TIMEOUT_S,
)
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.logging import get_logger

if TYPE_CHECKING:
    from scgo.database.connection import SqliteFileFingerprint

logger = get_logger(__name__)

CURRENT_DB_SCHEMA_VERSION = 2

SCGO_METADATA_DDL = """
CREATE TABLE IF NOT EXISTS scgo_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
)
"""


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


def log_readonly_db_error(
    resolved_path: Path,
    action: str,
    exc: Exception,
    *,
    target_logger: Any = None,
    fallback_level: int = logging.DEBUG,
) -> None:
    """Log read-only SQLite open/query errors, escalating WAL/readonly failures to WARNING."""
    log = target_logger if target_logger is not None else logger
    if (
        isinstance(exc, sqlite3.OperationalError)
        and resolved_path.is_file()
        and (
            Path(f"{resolved_path}-wal").exists()
            or any(
                tok in str(exc).lower()
                for tok in ("unable to open", "readonly", "read-only")
            )
        )
    ):
        log.warning(
            "Could not %s SQLite database %s read-only (%s). If this is a "
            "WAL-mode database in a read-only directory, checkpoint it "
            "(`sqlite3 %s 'PRAGMA wal_checkpoint(TRUNCATE);'`) or copy it "
            "with its -wal sidecar to a writable directory.",
            action,
            resolved_path,
            exc,
            resolved_path,
        )
    else:
        log.log(
            fallback_level,
            "Could not %s %s: %s",
            action,
            resolved_path,
            exc,
        )


def _read_db_stamp(resolved_path: Path) -> tuple[dict[str, str], bool]:
    """Read ``scgo_metadata`` read-only; return ``(metadata, cacheable)``.

    Transient SQLite/OS errors (locks, I/O errors, missing files) return
    ``({}, False)`` so callers never cache a spurious ``False`` verdict.
    """
    uri = f"{resolved_path.as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=DEFAULT_SQLITE_TIMEOUT_S)
    except (sqlite3.DatabaseError, OSError) as exc:
        log_readonly_db_error(resolved_path, "open", exc)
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
        log_readonly_db_error(resolved_path, "read", exc)
        return {}, False
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()


def get_db_stamp(db_path: str | Path) -> dict[str, str]:
    """Return key/value pairs from the ``scgo_metadata`` table, or {}."""
    meta, _ = _read_db_stamp(Path(db_path).resolve())
    return meta


_StampCacheEntry = tuple["SqliteFileFingerprint", bool]

# Bounded LRU cache mapping resolved path -> (SqliteFileFingerprint, is_scgo).
_scgo_database_cache: BoundedLRUCache[str, _StampCacheEntry] = BoundedLRUCache(
    DEFAULT_DB_STAMP_CACHE_MAX_SIZE
)


def clear_db_stamp_cache() -> None:
    """Clear the :func:`is_scgo_db` memoization cache."""
    _scgo_database_cache.clear()


def _is_valid_db_stamp(meta: dict[str, str], resolved: Path) -> bool:
    """Return True if ``scgo_metadata`` identifies a supported SCGO schema."""
    if not meta or meta.get("created_by") != "scgo":
        return False
    raw_version = meta.get("schema_version")
    if raw_version is None:
        logger.warning(
            "Rejecting SCGO database %s missing required schema_version",
            resolved,
        )
        return False
    try:
        version = int(raw_version)
    except (TypeError, ValueError):
        logger.warning(
            "Rejecting SCGO database %s with non-integer schema_version=%r",
            resolved,
            raw_version,
        )
        return False
    if version != CURRENT_DB_SCHEMA_VERSION:
        logger.warning(
            "Rejecting SCGO database %s with unsupported schema_version=%d "
            "(expected: %d)",
            resolved,
            version,
            CURRENT_DB_SCHEMA_VERSION,
        )
        return False
    return True


def is_scgo_db(db_path: str | Path) -> bool:
    """True if ``scgo_metadata`` marks a supported SCGO database.

    Validates ``created_by == 'scgo'`` and ``schema_version ==
    CURRENT_DB_SCHEMA_VERSION``. Results are memoized in a bounded thread-safe
    LRU cache validated by the main file's ``(mtime_ns, size)`` and any sidecar
    ``-wal`` / ``-journal`` stats. Transient open/read failures (e.g. lock
    contention or missing files) are not cached.
    """
    from scgo.database.connection import stat_sqlite_fingerprint

    fp = stat_sqlite_fingerprint(db_path)
    if fp is None:
        return False

    key = fp[0]
    cached = _scgo_database_cache.get(key)
    if cached is not None and cached[0] == fp:
        return cached[1]

    resolved = Path(key)
    meta, cacheable = _read_db_stamp(resolved)
    result = _is_valid_db_stamp(meta, resolved)
    if cacheable:
        _scgo_database_cache.put(key, (fp, result))
    return result


def invalidate_db_stamp_cache(db_path: str | Path) -> None:
    """Drop any cached :func:`is_scgo_db` verdict for ``db_path``."""
    _scgo_database_cache.pop(str(Path(db_path).resolve()), None)


def stamp_db(db_path: str | Path, *, schema_version: int | None = None) -> None:
    """Write ``scgo_metadata`` so :func:`is_scgo_db` accepts this file.

    Standalone helper for tests and tools that build SQLite files outside
    :func:`~scgo.database.helpers.setup_database` (which stamps via
    ``_upsert_scgo_metadata_keys`` inside its setup transaction).
    Invalidates the cached :func:`is_scgo_db` entry for ``db_path``.
    """
    from scgo.database.connection import _force_close_ase_connection
    from scgo.database.constants import DEFAULT_SQLITE_TIMEOUT_S
    from scgo.database.sync import PRESET_HPC, database_retry
    from scgo.exceptions import SCGOFileError

    path_obj = Path(db_path)
    if not path_obj.is_file():
        raise SCGOFileError(f"Cannot stamp missing database file: {db_path}")

    ver = schema_version if schema_version is not None else CURRENT_DB_SCHEMA_VERSION
    uri = f"{path_obj.resolve().as_uri()}?mode=rw"

    def _stamp() -> None:
        conn = sqlite3.connect(uri, uri=True, timeout=DEFAULT_SQLITE_TIMEOUT_S)
        try:
            _upsert_scgo_metadata_keys(conn, schema_version=ver)
            conn.commit()
        finally:
            _force_close_ase_connection(conn)

    database_retry(
        _stamp,
        config=PRESET_HPC,
        operation_name=f"stamp database {path_obj}",
    )
    invalidate_db_stamp_cache(db_path)
