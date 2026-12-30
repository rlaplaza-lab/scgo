"""Memory-efficient streaming iterators for large databases.

Provides generators for iterating over database contents without loading
everything into memory at once.
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.db.row import AtomsRow

from scgo.constants import is_penalty_energy
from scgo.database.constants import DEFAULT_STREAM_CHUNK_SIZE, SYSTEMS_JSON_COLUMN
from scgo.database.sync import is_retryable_error
from scgo.metadata.atoms import set_tags
from scgo.utils.helpers import extract_energy_from_atoms
from scgo.utils.logging import TRACE, get_logger
from scgo.utils.validation import validate_int_bounds

logger = get_logger(__name__)

_BLOB_SPECS: tuple[tuple[str, Any, tuple[int, ...] | None], ...] = (
    ("numbers", np.int32, None),
    ("positions", np.float64, (-1, 3)),
    ("cell", np.float64, (3, 3)),
    ("initial_magmoms", np.float64, None),
    ("initial_charges", np.float64, None),
    ("masses", np.float64, None),
    ("tags", np.int32, None),
    ("momenta", np.float64, (-1, 3)),
    ("forces", np.float64, (-1, 3)),
    ("stress", np.float64, None),
    ("dipole", np.float64, None),
    ("magmoms", np.float64, None),
    ("charges", np.float64, None),
)
_SCALAR_COLS: tuple[str, ...] = (
    "id",
    "unique_id",
    "ctime",
    "mtime",
    "username",
    "constraints",
    "calculator",
    "energy",
    "free_energy",
    "magmom",
)
_STREAM_SYSTEMS_COLUMNS: tuple[str, ...] = (
    *_SCALAR_COLS,
    "pbc",
    *(c for c, _, _ in _BLOB_SPECS),
    "calculator_parameters",
    "key_value_pairs",
    "data",
)


def _decode_row_by_name(
    backend: Any,
    row_map: dict[str, Any],
    external_tables: tuple[str, ...],
) -> AtomsRow:
    """Decode column-name-mapped ``systems`` row without private ASE tuple indexing."""
    deblob, decode = backend.deblob, backend.decode
    dct: dict[str, Any] = {
        ("user" if c == "username" else c): row_map[c]
        for c in _SCALAR_COLS
        if row_map.get(c) is not None
    }
    for col, dtype, shape in _BLOB_SPECS:
        if (val := row_map.get(col)) is not None:
            dct[col] = deblob(val, dtype=dtype, shape=shape)
    if (pbc_val := row_map.get("pbc")) is not None:
        dct["pbc"] = (pbc_val & np.array([1, 2, 4])).astype(bool)
    if (cp := row_map.get("calculator_parameters")) is not None:
        dct["calculator_parameters"] = decode(cp)
    if (kvp := row_map.get("key_value_pairs")) not in (None, "{}"):
        dct["key_value_pairs"] = decode(kvp)
    if (data_raw := row_map.get("data")) not in (None, "null"):
        dct["data"] = decode(data_raw, lazy=True)
    for tab in external_tables:
        dct[tab] = backend._read_external_table(tab, dct["id"])
    return AtomsRow(dct)


def _yield_candidate(
    row_id: int,
    candidate: Atoms,
    *,
    include_penalty: bool = False,
) -> Generator[tuple[float, Atoms], None, None]:
    """Attach ``systems_row_id`` and yield ``(energy, candidate)`` if energy is valid."""
    energy = extract_energy_from_atoms(candidate)
    if energy is None or not math.isfinite(energy):
        logger.log(
            TRACE, "Skipping candidate id=%s: missing or non-finite energy", row_id
        )
        return
    if not include_penalty and is_penalty_energy(energy):
        logger.log(
            TRACE, "Skipping candidate id=%s: penalty energy (%s)", row_id, energy
        )
        return
    set_tags(candidate, systems_row_id=row_id)
    yield (energy, candidate)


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
    chunk_size: int = DEFAULT_STREAM_CHUNK_SIZE,
    *,
    require_final_minimum: bool = False,
    exclude_transition_states: bool = False,
    include_penalty: bool = False,
) -> Generator[tuple[float, Atoms], None, None]:
    """Yield ``(energy, atoms)`` for relaxed rows via a single projected stream.

    Note:
        This generator holds a SQLite read transaction open across ``yield``
        points (WAL is disabled by default). Exhaust or close the generator
        before issuing writes to the same database file.
    """
    chunk_size = validate_int_bounds("chunk_size", chunk_size, min_val=1)

    where_sql = relaxed_rows_where_clause(
        require_final_minimum=require_final_minimum,
        exclude_transition_states=exclude_transition_states,
    )

    available_cols = set(getattr(da.c, "columnnames", _STREAM_SYSTEMS_COLUMNS))
    row_columns = tuple(c for c in _STREAM_SYSTEMS_COLUMNS if c in available_cols)
    what = ", ".join(f"systems.{col}" for col in row_columns)
    get_ext = getattr(da.c, "_get_external_table_names", None)
    external_tables: tuple[str, ...] = ()
    if callable(get_ext):
        try:
            external_tables = tuple(get_ext())
        except (sqlite3.DatabaseError, OSError, AttributeError):
            external_tables = ()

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

        cursor = conn.execute(
            f"SELECT {what} FROM systems WHERE {where_sql} "
            f"ORDER BY CAST(json_extract({json_col}, '$.raw_score') AS REAL) DESC, "
            "systems.id ASC"
        )
        try:
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                for values in rows:
                    try:
                        row_map = dict(zip(row_columns, values, strict=True))
                        row = _decode_row_by_name(da.c, row_map, external_tables)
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
                        if isinstance(
                            exc, sqlite3.OperationalError
                        ) and is_retryable_error(exc):
                            raise
                        raw_id = values[0] if values else None
                        logger.warning(
                            "Failed to decode atoms id=%s from chunked stream: %s",
                            raw_id,
                            exc,
                        )
                        continue
                    if candidate is None:
                        continue
                    yield from _yield_candidate(
                        row_id, candidate, include_penalty=include_penalty
                    )
        finally:
            with contextlib.suppress(sqlite3.Error):
                cursor.close()
