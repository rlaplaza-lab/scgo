"""Memory-efficient streaming iterators for large databases.

Provides generators for iterating over database contents without loading
everything into memory at once.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Generator
from pathlib import Path

from ase import Atoms

from scgo.database.connection import get_connection
from scgo.database.constants import SYSTEMS_JSON_COLUMN
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.metadata.db_stamp import is_scgo_db
from scgo.utils.helpers import extract_energy_from_atoms
from scgo.utils.logging import TRACE, get_logger

logger = get_logger(__name__)

# ASE sqlite ``_select`` projects 26 ``systems`` fields plus ``data``.
_ASE_SYSTEMS_COLUMN_COUNT = 26
_ASE_ROW_VALUE_COUNT = _ASE_SYSTEMS_COLUMN_COUNT + 1


def _yield_candidate(
    row_id: int, candidate: Atoms
) -> Generator[tuple[float, Atoms], None, None]:
    """Attach ``systems_row_id`` and yield ``(energy, candidate)`` if energy exists."""
    energy = extract_energy_from_atoms(candidate)
    if energy is None:
        logger.log(TRACE, "Skipping candidate id=%s: no energy", row_id)
        return
    try:
        set_tags(candidate, systems_row_id=row_id)
    except (TypeError, ValueError) as e:
        logger.debug("Failed to attach systems_row_id tag: %s", e)
    yield (energy, candidate)


def _iter_via_get_atoms(
    conn: sqlite3.Connection,
    da,
    where_sql: str,
    json_col: str,
    chunk_size: int,
) -> Generator[tuple[float, Atoms], None, None]:
    """Fallback streaming path decoding one row id at a time via ``da.get_atoms``."""
    cursor = conn.execute(
        f"SELECT id FROM systems WHERE {where_sql} "
        f"ORDER BY CAST(json_extract({json_col}, '$.raw_score') AS REAL) DESC"
    )
    try:
        while True:
            rows = cursor.fetchmany(chunk_size)
            if not rows:
                break
            for (raw_id,) in rows:
                row_id = int(raw_id)
                try:
                    candidate = da.get_atoms(row_id)
                except (
                    KeyError,
                    IndexError,
                    sqlite3.DatabaseError,
                    ValueError,
                    TypeError,
                ) as row_exc:
                    logger.warning(
                        "Failed to fetch atoms id=%s from chunked stream: %s",
                        row_id,
                        row_exc,
                    )
                    continue
                if candidate is None:
                    continue
                yield from _yield_candidate(row_id, candidate)
    finally:
        with contextlib.suppress(sqlite3.Error):
            cursor.close()


def relaxed_rows_where_clause(
    *,
    require_final_minimum: bool = False,
    exclude_transition_states: bool = False,
) -> str:
    """Build SQL WHERE fragment for relaxed-row streaming filters."""
    col = SYSTEMS_JSON_COLUMN
    clauses = [f"json_extract({col}, '$.relaxed') = 1"]
    if require_final_minimum:
        clauses.append(f"json_extract({col}, '$.final_unique_minimum') = 1")
    if exclude_transition_states:
        clauses.append(f"COALESCE(json_extract({col}, '$.is_transition_state'), 0) = 0")
    return " AND ".join(clauses)


def iter_relaxed_structures(
    da,
    db_path: Path,
    chunk_size: int = 100,
    *,
    require_final_minimum: bool = False,
    exclude_transition_states: bool = False,
) -> Generator[tuple[float, Atoms], None, None]:
    """Yield ``(energy, atoms)`` for relaxed rows via a single projected stream."""
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise SCGOValidationError("chunk_size must be a positive integer")

    where_sql = relaxed_rows_where_clause(
        require_final_minimum=require_final_minimum,
        exclude_transition_states=exclude_transition_states,
    )

    convert = getattr(da.c, "_convert_tuple_to_row", None)
    colnames = getattr(da.c, "columnnames", None)

    with da.c.managed_connection() as conn:
        json_col = SYSTEMS_JSON_COLUMN

        if logger.isEnabledFor(TRACE):
            try:
                cur = conn.execute(f"SELECT COUNT(*) FROM systems WHERE {where_sql}")
                total = int((cur.fetchone() or [0])[0] or 0)
            except (sqlite3.DatabaseError, TypeError, ValueError) as exc:
                logger.debug("COUNT query failed for %s: %s", db_path, exc)
                total = 0
            logger.debug(
                "Streaming %s structures from %s (chunk_size=%s)",
                total,
                db_path,
                chunk_size,
            )

        if (
            convert is not None
            and colnames is not None
            and len(colnames) >= _ASE_ROW_VALUE_COUNT
        ):
            what = ", ".join(
                f"systems.{col}" for col in colnames[:_ASE_ROW_VALUE_COUNT]
            )
            try:
                cursor = conn.execute(
                    f"SELECT {what} FROM systems WHERE {where_sql} "
                    f"ORDER BY CAST(json_extract({json_col}, '$.raw_score') AS REAL) DESC"
                )
            except (
                sqlite3.DatabaseError,
                OSError,
                ValueError,
                TypeError,
                AttributeError,
            ) as exc:
                logger.warning(
                    "Failed projected stream query for %s (%s); "
                    "falling back to per-id get_atoms",
                    db_path,
                    exc,
                )
            else:
                try:
                    while True:
                        rows = cursor.fetchmany(chunk_size)
                        if not rows:
                            break
                        for values in rows:
                            try:
                                row = convert(values)
                                candidate = row.toatoms(add_additional_information=True)
                                row_id = int(row.id)
                            except (
                                KeyError,
                                IndexError,
                                sqlite3.DatabaseError,
                                ValueError,
                                TypeError,
                                AttributeError,
                            ) as exc:
                                raw_id = values[0] if values else None
                                logger.warning(
                                    "Failed to decode atoms id=%s from chunked stream: %s",
                                    raw_id,
                                    exc,
                                )
                                continue
                            if candidate is None:
                                continue
                            yield from _yield_candidate(row_id, candidate)
                finally:
                    with contextlib.suppress(sqlite3.Error):
                        cursor.close()
                return

        yield from _iter_via_get_atoms(conn, da, where_sql, json_col, chunk_size)


def iter_database_minima(
    db_path: str | Path,
    chunk_size: int = 100,
    *,
    require_final_minimum: bool = False,
    exclude_transition_states: bool = False,
) -> Generator[tuple[float, Atoms], None, None]:
    """Iterate over minima from database in memory-efficient chunks."""
    db_path = Path(db_path)

    if not db_path.exists():
        logger.warning("Database does not exist: %s", db_path)
        return

    if not is_scgo_db(db_path):
        logger.debug("Skipping non-SCGO database: %s", db_path)
        return

    with get_connection(str(db_path)) as da:
        yield from iter_relaxed_structures(
            da,
            db_path,
            chunk_size,
            require_final_minimum=require_final_minimum,
            exclude_transition_states=exclude_transition_states,
        )
