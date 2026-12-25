"""SQL helpers that update structure tags stored in ASE ``key_value_pairs``."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scgo.database.constants import DEFAULT_FINAL_ID_BATCH_SIZE, SYSTEMS_JSON_COLUMN
from scgo.exceptions import SCGODatabaseError, SCGOFileError, SCGOValidationError
from scgo.metadata.atoms import _decode_tag_value, _encode_tag_value, get_tag
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_STALE_FINAL_KEYS = ["final_unique_minimum", "final_rank", "final_written"]


def _sql_tag_candidates(key: str, values: Sequence[str]) -> list[str]:
    """Return both raw and ``_encode_tag_value`` forms for SQLite IN matching."""
    out: list[str] = []
    seen: set[str] = set()
    for val in values:
        for cand in (str(val), str(_encode_tag_value(key, val))):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


def _fetch_rows_by_final_ids(
    conn: sqlite3.Connection,
    *,
    kvp: str,
    final_ids: list[str],
) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    """Batch-fetch ``(row_id, {final_id, run_id, relaxed})`` grouped by decoded ``final_id``."""
    by_final_id: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    unique_ids = _sql_tag_candidates("final_id", list(dict.fromkeys(final_ids)))
    if not unique_ids:
        return by_final_id

    for start in range(0, len(unique_ids), DEFAULT_FINAL_ID_BATCH_SIZE):
        chunk = unique_ids[start : start + DEFAULT_FINAL_ID_BATCH_SIZE]
        placeholders = ", ".join("?" for _ in chunk)
        query = (
            f"SELECT id, "
            f"json_extract({kvp}, '$.final_id'), "
            f"json_extract({kvp}, '$.run_id'), "
            f"json_extract({kvp}, '$.relaxed') "
            f"FROM systems "
            f"WHERE CAST(json_extract({kvp}, '$.final_id') AS TEXT) IN ({placeholders}) "
            "ORDER BY rowid ASC"
        )
        for row_id, raw_fid, raw_run_id, raw_relaxed in conn.execute(
            query, chunk
        ).fetchall():
            fid = _decode_tag_value(raw_fid)
            if fid is not None:
                kv_dict = {
                    "final_id": fid,
                    "run_id": _decode_tag_value(raw_run_id)
                    if raw_run_id is not None
                    else None,
                    "relaxed": bool(raw_relaxed),
                }
                by_final_id.setdefault(str(fid), []).append((int(row_id), kv_dict))
    return by_final_id


def _select_matching_row(
    rows: list[tuple[int, dict[str, Any]]],
    run_id: str | None,
) -> int | None:
    """Pick the matching row id for an update (prefer relaxed, respect run_id)."""
    if not rows:
        return None
    if run_id is not None:
        # Never tag a row belonging to a different run_id on final_id collision;
        # allow rows with matching run_id or an unset run_id (e.g. legacy DBs).
        rows = [r for r in rows if r[1].get("run_id") in (None, run_id)]
        if not rows:
            return None
    for row_id, kv_dict in rows:
        if kv_dict.get("relaxed"):
            return row_id
    first_id, first_kv = rows[0]
    logger.warning(
        "No relaxed row matched final_id=%r (run_id=%r; only unrelaxed row id=%d "
        "found); skipping mark_final_minima_in_db tag",
        first_kv.get("final_id"),
        run_id,
        first_id,
    )
    return None


def _needs_mark_transaction(db: Any, db_updates: list[dict[str, Any]]) -> bool:
    """Cheap read-only check before opening an IMMEDIATE write transaction."""
    from scgo.database.sync import database_retry

    final_ids = [u["final_id"] for u in db_updates]

    def _check() -> bool:
        with db.c.managed_connection() as conn:
            kvp = SYSTEMS_JSON_COLUMN
            if (
                conn.execute(
                    f"SELECT 1 FROM systems "
                    f"WHERE json_extract({kvp}, '$.final_unique_minimum') = 1 "
                    "LIMIT 1"
                ).fetchone()
                is not None
            ):
                return True
            if not final_ids:
                return False
            rows_by_fid = _fetch_rows_by_final_ids(conn, kvp=kvp, final_ids=final_ids)
            return any(
                _select_matching_row(rows_by_fid.get(u["final_id"], []), u["run_id"])
                is not None
                for u in db_updates
            )

    return bool(
        database_retry(
            _check,
            operation_name="check pending final minima updates",
        )
    )


def mark_final_minima_in_db(
    final_minima_info: list[dict],
    base_dir: str | Path,
    db_paths: Sequence[str | Path] | None = None,
    clear_db_paths: Sequence[str | Path] | None = None,
) -> dict:
    """Mark final unique minima in database ``systems.key_value_pairs`` JSON rows.

    Rows are matched by ``final_id`` stored at relaxed persist time
    (:func:`scgo.metadata.atoms.ensure_final_id`). Any previously tagged
    ``final_unique_minimum`` rows in touched databases (and in ``clear_db_paths``)
    that are no longer in ``final_minima_info`` have their final-minimum tags
    cleared.

    Args:
        final_minima_info: List of dicts with keys ``atoms`` (Atoms, required),
            ``final_id`` (str, required), ``rank`` (1-based int, optional) and
            ``final_written`` (str filepath or filename, optional). Other keys,
            such as ``energy``, are ignored
        base_dir: Base output directory searched for database files, used only
            when ``db_paths`` is not given
        db_paths: Optional explicit list of database files to search/update
        clear_db_paths: Optional additional database files whose superseded
            ``final_unique_minimum`` tags should be cleared even when they have
            zero rows in ``final_minima_info``

    Returns:
        dict: Summary counts, e.g.
            ``{"dbs_touched": int, "rows_updated": int, "rows_cleared": int, "details": {db_path: rows_updated}, "cleared_details": {db_path: rows_cleared}}``
    """
    # Circular: connection → sync → utils → helpers → metadata.atoms;
    # discovery imports db_stamp / run_dir.
    from scgo.database.connection import get_connection
    from scgo.database.discovery import discover_db_files
    from scgo.database.sync import retry_transaction

    total_rows_updated = 0
    total_rows_cleared = 0
    dbs_touched: set[str] = set()
    details: dict[str, int] = {}
    cleared_details: dict[str, int] = {}

    updates_by_db: dict[str, list[dict[str, Any]]] = {}
    resolved_to_key: dict[str, str] = {}
    db_files_by_run: dict[str | None, list[Path]] = {}
    explicit_db_files: list[Path] | None = None
    if db_paths is not None:
        seen_explicit: set[str] = set()
        explicit_db_files = []
        for p in db_paths:
            path_obj = Path(p)
            if not path_obj.is_file():
                logger.warning(
                    "Skipping non-existent database path in mark_final_minima_in_db: %s",
                    path_obj,
                )
                continue
            res = str(path_obj.resolve())
            if res not in seen_explicit:
                seen_explicit.add(res)
                explicit_db_files.append(path_obj)

    for info in final_minima_info:
        atoms = info.get("atoms")
        rank = info.get("rank")
        final_written = info.get("final_written")
        final_id = info.get("final_id")

        if atoms is None:
            raise SCGOValidationError("Missing atoms entry in mark_final_minima_in_db")

        if final_id is None:
            raise SCGOValidationError("Missing final_id in mark_final_minima_in_db")

        run_id = get_tag(atoms, "run_id")

        if explicit_db_files is not None:
            db_files = explicit_db_files
        else:
            if run_id is None:
                raise SCGOValidationError(
                    "mark_final_minima_in_db requires either a 'run_id' tag on "
                    "each minimum or explicit db_paths to avoid tagging foreign "
                    "runs' databases"
                )
            if run_id not in db_files_by_run:
                db_files_by_run[run_id] = discover_db_files(
                    base_dir,
                    db_filename="*.db",
                    run_id=run_id,
                    merge_registry=True,
                    require_scgo=True,
                    nested_under_run=True,
                )
            db_files = db_files_by_run[run_id]

        if not db_files:
            logger.warning(
                "No databases found for run=%s in mark_final_minima_in_db "
                "— check output layout, registry, or pass db_paths",
                run_id,
            )
            continue

        for db_path in db_files:
            resolved = str(Path(db_path).resolve())
            db_key = resolved_to_key.setdefault(resolved, str(db_path))
            updates_by_db.setdefault(db_key, []).append(
                {
                    "run_id": run_id,
                    "rank": rank,
                    "final_written": final_written,
                    "final_id": str(final_id),
                }
            )

    explicit_clear_resolved: set[str] = set()
    if clear_db_paths:
        for clear_path in clear_db_paths:
            clear_p = Path(clear_path)
            if not clear_p.is_file():
                continue
            resolved = str(clear_p.resolve())
            explicit_clear_resolved.add(resolved)
            if resolved not in resolved_to_key:
                clear_key = str(clear_p)
                resolved_to_key[resolved] = clear_key
                updates_by_db[clear_key] = []

    for db_key, db_updates in updates_by_db.items():
        db_path = Path(db_key)
        if not db_path.is_file():
            continue
        resolved_db = str(db_path.resolve())
        scoped_run_ids: set[str] | None = (
            {str(u["run_id"]) for u in db_updates}
            if (
                resolved_db not in explicit_clear_resolved
                and db_updates
                and all(u["run_id"] is not None for u in db_updates)
            )
            else None
        )
        try:
            with get_connection(db_path) as db:
                if not _needs_mark_transaction(db, db_updates):
                    continue

                def _mark_rows(
                    conn: sqlite3.Connection,
                    updates: list[dict[str, Any]] = db_updates,
                    target_runs: set[str] | None = scoped_run_ids,
                ) -> tuple[int, int]:
                    kvp = SYSTEMS_JSON_COLUMN
                    rows_by_fid = _fetch_rows_by_final_ids(
                        conn,
                        kvp=kvp,
                        final_ids=[u["final_id"] for u in updates],
                    )
                    kept_row_ids: set[int] = set()
                    rows_updated_this_db = 0
                    for update in updates:
                        row_id = _select_matching_row(
                            rows_by_fid.get(update["final_id"], []),
                            update["run_id"],
                        )
                        if row_id is None:
                            continue

                        kept_row_ids.add(row_id)

                        run_id = update["run_id"]
                        rank = update["rank"]
                        final_written = update["final_written"]
                        fid = update["final_id"]

                        fw_val = (
                            os.path.basename(str(final_written))
                            if final_written is not None
                            else None
                        )
                        tag_updates: dict[str, Any] = {
                            "final_unique_minimum": True,
                            "final_id": _encode_tag_value("final_id", fid),
                        }
                        delete_on_keep: list[str] = []
                        if run_id is not None:
                            tag_updates["run_id"] = _encode_tag_value("run_id", run_id)
                        if rank is not None:
                            tag_updates["final_rank"] = int(rank)
                        else:
                            delete_on_keep.append("final_rank")
                        if fw_val is not None:
                            tag_updates["final_written"] = _encode_tag_value(
                                "final_written", fw_val
                            )
                        else:
                            delete_on_keep.append("final_written")

                        if delete_on_keep:
                            db.c.update(
                                row_id, delete_keys=delete_on_keep, **tag_updates
                            )
                        else:
                            db.c.update(row_id, **tag_updates)
                        rows_updated_this_db += 1

                    stale_rows = conn.execute(
                        f"SELECT id, json_extract({kvp}, '$.run_id') FROM systems "
                        f"WHERE json_extract({kvp}, '$.final_unique_minimum') = 1"
                    ).fetchall()
                    rows_cleared_this_db = 0
                    for old_id, old_run_id in stale_rows:
                        old_row_id = int(old_id)
                        if old_row_id in kept_row_ids:
                            continue
                        decoded_old_run = (
                            _decode_tag_value(old_run_id)
                            if old_run_id is not None
                            else None
                        )
                        if (
                            target_runs is not None
                            and decoded_old_run is not None
                            and str(decoded_old_run) not in target_runs
                        ):
                            continue
                        db.c.update(old_row_id, delete_keys=_STALE_FINAL_KEYS)
                        rows_cleared_this_db += 1

                    return rows_updated_this_db, rows_cleared_this_db

                # IMMEDIATE is advisory when ASE already has an open transaction.
                rows_updated_this_db, rows_cleared_this_db = retry_transaction(
                    db,
                    _mark_rows,
                    operation_name="mark_final_minima",
                    isolation_level="IMMEDIATE",
                )
                if rows_updated_this_db > 0:
                    total_rows_updated += rows_updated_this_db
                    dbs_touched.add(db_key)
                    details[db_key] = details.get(db_key, 0) + rows_updated_this_db
                if rows_cleared_this_db > 0:
                    total_rows_cleared += rows_cleared_this_db
                    dbs_touched.add(db_key)
                    cleared_details[db_key] = (
                        cleared_details.get(db_key, 0) + rows_cleared_this_db
                    )
        except sqlite3.DatabaseError as e:
            raise SCGODatabaseError(
                f"Failed marking final minima for {db_path}: {e}"
            ) from e
        except OSError as e:
            raise SCGOFileError(
                f"Failed marking final minima for {db_path}: {e}"
            ) from e

    return {
        "dbs_touched": len(dbs_touched),
        "rows_updated": total_rows_updated,
        "rows_cleared": total_rows_cleared,
        "details": details,
        "cleared_details": cleared_details,
    }
