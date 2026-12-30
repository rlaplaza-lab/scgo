"""Simple transaction helpers for SCGO databases."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Generator
from contextlib import contextmanager

from ase_ga.data import DataConnection

from scgo.database.constants import _SCGO_TX_DEPTH_ATTR
from scgo.exceptions import (
    SCGODatabaseError,
    SCGOValidationError,
)
from scgo.utils.logging import get_logger

logger = get_logger(__name__)


_VALID_ISOLATION_LEVELS = frozenset({"DEFERRED", "IMMEDIATE", "EXCLUSIVE"})


@contextmanager
def database_transaction(
    db: DataConnection,
    isolation_level: str = "IMMEDIATE",
) -> Generator[sqlite3.Connection, None, None]:
    """Context manager for a transaction.

    When the underlying connection already has a transaction open (ASE keeps one
    pending after its own writes), the context manager wraps the nested work in
    a unique SQLite ``SAVEPOINT``: normal exit releases the savepoint into the
    outer transaction (leaving commit to the outer owner), while any exception
    rolls back to and releases the savepoint so retries never duplicate partial
    writes.

    Args:
        db: ASE ``DataConnection`` whose backend (``db.c``) exposes
            ``managed_connection()``.
        isolation_level: ``DEFERRED``, ``IMMEDIATE``, or ``EXCLUSIVE``
            (case-insensitive). Applied only when starting a top-level
            transaction (``not conn.in_transaction``); advisory under nested
            ``SAVEPOINT`` transactions where SQLite inherits the outer
            transaction's lock mode.

    Yields:
        sqlite3.Connection: Raw connection. Commits on success and rolls back on
        error (or releases / rolls back the nested savepoint).

    Raises:
        SCGOValidationError: If ``db`` has no usable connection, or if
            ``isolation_level`` is not a valid SQLite isolation level string.
    """
    if not hasattr(db, "c") or db.c is None:
        raise SCGOValidationError("Invalid database connection")

    if (
        not isinstance(isolation_level, str)
        or isolation_level.upper() not in _VALID_ISOLATION_LEVELS
    ):
        raise SCGOValidationError(
            f"Invalid isolation level: {isolation_level!r}. "
            f"Must be one of {sorted(_VALID_ISOLATION_LEVELS)}"
        )

    level = isolation_level.upper()
    ase_db = db.c
    depth = int(getattr(ase_db, _SCGO_TX_DEPTH_ATTR, 0))
    setattr(ase_db, _SCGO_TX_DEPTH_ATTR, depth + 1)
    try:
        # When ``ase_db.connection`` is None (e.g. an idle DataConnection),
        # ASE's ``managed_connection`` yields an ephemeral handle without
        # assigning ``ase_db.connection``. Bind it for the duration of the outer
        # transaction so inner ``db.c.update(...)`` / nested
        # ``database_transaction`` calls reuse the same SQLite handle (via
        # SAVEPOINT) instead of self-deadlocking on a second connection.
        bound_ephemeral = getattr(ase_db, "connection", None) is None
        with ase_db.managed_connection() as conn:
            if bound_ephemeral:
                ase_db.connection = conn
                if not hasattr(ase_db, "change_count"):
                    ase_db.change_count = 0
            started = False
            savepoint: str | None = None
            savepoint_active = False
            try:
                if not conn.in_transaction:
                    conn.execute(f"BEGIN {level}")
                    started = True
                    logger.debug("Started %s transaction", level)
                else:
                    savepoint = f"scgo_sp_{uuid.uuid4().hex}"
                    conn.execute(f"SAVEPOINT {savepoint}")
                    savepoint_active = True
                    logger.debug(
                        "Started savepoint %s inside an existing transaction",
                        savepoint,
                    )

                yield conn

                if started:
                    conn.commit()
                    logger.debug("Transaction committed")
                elif savepoint_active and savepoint is not None:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                    logger.debug("Released savepoint %s", savepoint)
            except (
                BaseException
            ) as orig_exc:  # broad by design: rollback then re-raise the original error
                if started:
                    try:
                        conn.rollback()
                        logger.debug("Transaction rolled back")
                    except sqlite3.Error as rb_exc:
                        msg = str(rb_exc).lower()
                        if "no transaction is active" in msg or "closed" in msg:
                            logger.debug("Transaction rollback skipped: %s", rb_exc)
                        else:
                            logger.error("Transaction rollback failed: %s", rb_exc)
                            raise SCGODatabaseError(
                                f"Transaction rollback failed: {rb_exc}"
                            ) from orig_exc
                elif savepoint_active and savepoint is not None:
                    try:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                        logger.debug("Rolled back savepoint %s", savepoint)
                    except sqlite3.Error as rb_exc:
                        msg = str(rb_exc).lower()
                        in_tx = bool(getattr(conn, "in_transaction", False))
                        if (
                            "no transaction is active" in msg
                            or "closed" in msg
                            or ("no such savepoint" in msg and not in_tx)
                        ):
                            logger.debug(
                                "Savepoint %s rollback skipped: %s", savepoint, rb_exc
                            )
                        else:
                            logger.error(
                                "Savepoint %s rollback failed (in_transaction=%s): %s",
                                savepoint,
                                in_tx,
                                rb_exc,
                            )
                            raise SCGODatabaseError(
                                f"Failed to roll back savepoint {savepoint}: {rb_exc}"
                            ) from orig_exc
                raise
            finally:
                if bound_ephemeral:
                    ase_db.connection = None
    finally:
        remaining = max(0, int(getattr(ase_db, _SCGO_TX_DEPTH_ATTR, 1)) - 1)
        setattr(ase_db, _SCGO_TX_DEPTH_ATTR, remaining)
