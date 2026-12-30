"""Database discovery service for SCGO.

Centralizes finding and indexing database files across run directories.
Path lists are not memoized: GO may write a new ``run_*/ga_go.db`` after an
earlier same-process discovery (e.g. loading previous results), and TS must
see that file on reload.
"""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import glob
import logging
import os
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase.data import chemical_symbols

from scgo.database.constants import (
    DEFAULT_FINAL_ID_BATCH_SIZE,
    DEFAULT_SQLITE_TIMEOUT_S,
)
from scgo.database.registry import get_registry, resolve_registry_root
from scgo.database.streaming import relaxed_rows_where_clause
from scgo.database.sync import (
    _is_retryable_os_error,
    database_retry,
    is_retryable_error,
)
from scgo.exceptions import SCGOValidationError
from scgo.metadata.db_stamp import is_scgo_db, log_readonly_db_error
from scgo.metadata.run_dir import (
    RunDirRecord,
    load_run_dir_record,
    resolve_run_id_from_db_path,
)
from scgo.utils.helpers import get_cluster_formula, get_composition_counts
from scgo.utils.logging import get_logger
from scgo.utils.validation import validate_safe_path_segment

if TYPE_CHECKING:
    from ase_ga.data import DataConnection

logger = get_logger(__name__)
_sqlite_connect = sqlite3.connect


def _filter_scgo_databases(db_files: list[Path]) -> list[Path]:
    """Keep only databases marked as SCGO."""
    return [p for p in db_files if is_scgo_db(p)]


def _build_run_glob_pattern(
    run_id: str | None,
    db_filename: str,
    *,
    nested_under_run: bool,
) -> str:
    """Build a glob under ``run_*`` (or a specific run) for *db_filename*."""
    nest = "**/" if nested_under_run else ""
    if run_id is not None:
        return f"{glob.escape(run_id)}/{nest}{db_filename}"
    return f"run_*/{nest}{db_filename}"


def fetch_species_counts_by_ids(
    conn: sqlite3.Connection,
    row_ids: Sequence[int],
    *,
    batch_size: int = DEFAULT_FINAL_ID_BATCH_SIZE,
) -> dict[int, dict[int, int]]:
    """Return ``{row_id: {atomic_number: count}}`` queried in batched ``IN`` chunks."""
    out: dict[int, dict[int, int]] = {}
    unique_ids = list(dict.fromkeys(int(rid) for rid in row_ids))
    for start in range(0, len(unique_ids), batch_size):
        chunk = unique_ids[start : start + batch_size]
        placeholders = ",".join("?" for _ in chunk)
        for rid, z, n in conn.execute(
            f"SELECT id, Z, n FROM species WHERE id IN ({placeholders})",
            chunk,
        ).fetchall():
            out.setdefault(int(rid), {})[int(z)] = out.get(int(rid), {}).get(
                int(z), 0
            ) + int(n)
    return out


def _query_stoichiometry_from_conn(
    conn: sqlite3.Connection,
    where_sql: str,
) -> tuple[Counter[str] | None, int | None]:
    """Query first matching row's stoichiometry from SQLite ``species``.

    Returns ``(counts, fallback_rowid)``: ``(Counter(), None)`` when no matching
    row exists, ``(counts, None)`` when ``species`` populated the stoichiometry,
    or ``(None, rowid)`` when ``species`` lacked entries for ``rowid``.
    """
    row = conn.execute(
        f"SELECT id FROM systems WHERE {where_sql} ORDER BY id ASC LIMIT 1"
    ).fetchone()
    if row is None:
        return Counter(), None
    rowid = int(row[0])
    try:
        z_counts = fetch_species_counts_by_ids(conn, [rowid]).get(rowid)
    except sqlite3.DatabaseError as e:
        if isinstance(e, sqlite3.OperationalError) and is_retryable_error(e):
            raise
        z_counts = None
    if z_counts:
        counts: Counter[str] = Counter()
        for z, n in z_counts.items():
            counts[chemical_symbols[z]] += n
        return counts, None
    # Fallback on the same read-only connection: decode systems.numbers blob.
    try:
        blob_row = conn.execute(
            "SELECT numbers FROM systems WHERE id = ?", (rowid,)
        ).fetchone()
    except sqlite3.DatabaseError as e:
        if isinstance(e, sqlite3.OperationalError) and is_retryable_error(e):
            raise
        blob_row = None
    if blob_row is not None and blob_row[0] is not None:
        raw_blob = blob_row[0]
        if (
            isinstance(raw_blob, (bytes, bytearray, memoryview))
            and len(raw_blob) % 4 == 0
        ):
            nums = np.frombuffer(raw_blob, dtype="<i4")
            if nums.size > 0 and bool(
                np.all((nums >= 0) & (nums < len(chemical_symbols)))
            ):
                counts = Counter()
                for z in nums.tolist():
                    counts[chemical_symbols[int(z)]] += 1
                return counts, None
    return None, rowid


def probe_db_stoichiometry(
    da: DataConnection,
    *,
    require_final_minimum: bool = False,
    exclude_transition_states: bool = False,
    fallback_to_atoms: bool = False,
) -> Counter[str] | None:
    """Return full-system stoichiometry of the first matching relaxed row.

    Queries SQLite ``species`` first to avoid deserializing full ASE ``Atoms``.
    Returns an empty :class:`~collections.Counter` when no matching relaxed row
    exists, or ``None`` if the ``species`` table could not be queried (and
    ``fallback_to_atoms`` is disabled or also fails).
    """
    where_sql = relaxed_rows_where_clause(
        require_final_minimum=require_final_minimum,
        exclude_transition_states=exclude_transition_states,
    )
    try:
        with da.c.managed_connection() as conn:
            counts, fallback_rowid = _query_stoichiometry_from_conn(conn, where_sql)
        if counts is not None:
            return counts
        if fallback_to_atoms and fallback_rowid is not None:
            atoms = da.get_atoms(fallback_rowid)
            if atoms:
                return get_composition_counts(atoms.get_chemical_symbols())
        return None
    except (
        AttributeError,
        IndexError,
        sqlite3.DatabaseError,
        TypeError,
        ValueError,
    ) as e:
        if isinstance(e, sqlite3.OperationalError) and is_retryable_error(e):
            raise
        if fallback_to_atoms:
            logger.warning("Failed relaxed-candidate probe: %s", e)
        return None


_INCONCLUSIVE_STOICHIOMETRY = object()


def _probe_db_stoichiometry_ro(db_path: Path) -> Counter[str] | None | object:
    """Read-only SQLite stoichiometry probe avoiding ASE ``DataConnection`` overhead.

    Returns:
        - ``Counter[str]`` when stoichiometry was probed (empty ``Counter()`` if
          the readable DB has zero relaxed rows),
        - ``None`` when ``db_path`` is missing or definitely not a readable SQLite DB,
        - ``_INCONCLUSIVE_STOICHIOMETRY`` when an existing DB could not be probed
          in read-only mode (e.g. uncheckpointed WAL in a read-only directory).
    """
    if not db_path.is_file():
        return None
    where_sql = relaxed_rows_where_clause(
        require_final_minimum=False,
        exclude_transition_states=False,
    )
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        conn = _sqlite_connect(uri, uri=True, timeout=DEFAULT_SQLITE_TIMEOUT_S)
    except sqlite3.OperationalError as e:
        if is_retryable_error(e):
            raise
        log_readonly_db_error(
            db_path.resolve(),
            "open",
            e,
            target_logger=logger,
            fallback_level=logging.WARNING,
        )
        return _INCONCLUSIVE_STOICHIOMETRY
    except OSError as e:
        if _is_retryable_os_error(e):
            raise
        logger.debug(
            "Skipping unreadable DB during composition probe %s: %s", db_path, e
        )
        return None
    except sqlite3.DatabaseError as e:
        logger.debug(
            "Skipping unreadable DB during composition probe %s: %s", db_path, e
        )
        return None

    try:
        counts, _fallback_rowid = _query_stoichiometry_from_conn(conn, where_sql)
        if counts is not None:
            return counts
    except sqlite3.OperationalError as e:
        if is_retryable_error(e):
            raise
        log_readonly_db_error(
            db_path.resolve(),
            "probe",
            e,
            target_logger=logger,
            fallback_level=logging.WARNING,
        )
        return _INCONCLUSIVE_STOICHIOMETRY
    except (IndexError, sqlite3.DatabaseError, TypeError, ValueError) as e:
        logger.debug(
            "Skipping unreadable DB during composition probe %s: %s", db_path, e
        )
        return None
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()

    return _INCONCLUSIVE_STOICHIOMETRY


def _run_ancestor_dir(db_path: Path, run_id: str) -> Path | None:
    """Return the ancestor directory of ``db_path`` whose name matches ``run_id``."""
    for parent in db_path.resolve().parents:
        if parent.name == run_id:
            return parent
    return None


def _record_has_surface_config(params: object) -> bool:
    """Return True when run-dir ``params`` records a ``surface_config``."""
    if not isinstance(params, dict):
        return False
    if params.get("surface_config"):
        return True
    gok = params.get("global_optimizer_kwargs")
    return isinstance(gok, dict) and bool(gok.get("surface_config"))


def _pure_cluster_formula(record: RunDirRecord | None) -> str | None:
    """Return formula only when *record* provably describes a pure cluster run.

    ``system_type="slab"`` stores ``formula == path_key == surface_config.name``
    with ``composition == []`` and ``surface_config`` in ``params``, so
    ``formula == path_key`` alone is not sufficient to skip SQLite probing.
    """
    if record is None or _record_has_surface_config(record.params):
        return None
    if not isinstance(record.composition, list) or not record.composition:
        return None
    if record.formula is None or record.path_key != record.formula:
        return None
    try:
        comp_formula = get_cluster_formula(record.composition)
    except (TypeError, ValueError):
        return None
    if comp_formula != record.formula:
        return None
    return record.formula


def _filter_by_composition(
    base_dir: Path,
    db_files: list[Path],
    composition: list[str],
) -> list[Path]:
    """Filter database files by composition."""
    if not db_files:
        return []

    target_counts = get_composition_counts(composition)
    target_formula = get_cluster_formula(composition)
    filtered: list[Path] = []
    # Cache pure-cluster formula (or None when SQLite probing is required) per
    # actual run directory path so shared campaign run_ids under different
    # *_searches directories never collide.
    run_record_cache: dict[str, str | None] = {}

    for db_path in db_files:
        try:
            run_id = resolve_run_id_from_db_path(str(db_path), base_dir=str(base_dir))
            if run_id:
                run_dir = _run_ancestor_dir(db_path, run_id) or (base_dir / run_id)
                cache_key = str(run_dir)
                if cache_key not in run_record_cache:
                    try:
                        record = load_run_dir_record(cache_key)
                    except (KeyError, TypeError, OSError) as exc:
                        logger.debug(
                            "Ignoring unreadable run record for %s: %s", cache_key, exc
                        )
                        record = None
                    run_record_cache[cache_key] = _pure_cluster_formula(record)
                pure_formula = run_record_cache[cache_key]
                # Only short-circuit when the run record provably represents a
                # non-surface cluster; surface/slab runs must be probed directly.
                if pure_formula is not None:
                    if pure_formula == target_formula:
                        filtered.append(db_path)
                    continue

            cand_counts = database_retry(
                functools.partial(_probe_db_stoichiometry_ro, db_path),
                operation_name=f"probe composition for {db_path}",
            )
            if cand_counts is _INCONCLUSIVE_STOICHIOMETRY:
                logger.warning(
                    "Composition probe for %s was inconclusive; keeping DB for downstream filtering",
                    db_path,
                )
                filtered.append(db_path)
            elif cand_counts and cand_counts == target_counts:
                filtered.append(db_path)

        except (
            sqlite3.DatabaseError,
            OSError,
            ValueError,
            KeyError,
            AttributeError,
        ) as e:
            logger.warning("Error checking composition for %s: %s", db_path, e)
            continue

    return filtered


def discover_db_files(
    base_dir: str | Path,
    *,
    pattern: str | None = None,
    db_filename: str | None = None,
    run_id: str | None = None,
    composition: list[str] | None = None,
    merge_registry: bool | None = None,
    require_scgo: bool = True,
    nested_under_run: bool = True,
    path_filter: Callable[[Path], bool] | None = None,
    composition_filter: Callable[[list[Path], list[str]], list[Path]] | None = None,
) -> list[Path]:
    """Discover database files under *base_dir*.

    Prefer *pattern* when set; otherwise search ``run_*/`` (optionally nested)
    for *db_filename*. ``merge_registry`` defaults to ``True`` when *pattern* is
    omitted and ``False`` when *pattern* is set; passing ``merge_registry=True``
    together with *pattern* raises :exc:`~scgo.exceptions.SCGOValidationError`.
    """
    if pattern is not None and merge_registry is True:
        raise SCGOValidationError(
            "merge_registry=True cannot be combined with a custom pattern"
        )
    effective_merge = (pattern is None) if merge_registry is None else merge_registry
    if run_id is not None:
        validate_safe_path_segment(run_id, "run_id")

    filename = db_filename if db_filename is not None else "*.db"
    if db_filename is not None:
        validate_safe_path_segment(db_filename, "db_filename")

    root = Path(base_dir)
    root_resolved = root.resolve()
    by_resolved: dict[str, Path] = {}
    seen_glob: set[str] = set()
    effective_comp_filter = (
        composition_filter
        if composition_filter is not None
        else (lambda files, comp: _filter_by_composition(root, files, comp))
    )

    if effective_merge:
        registry_root = resolve_registry_root(root)
        registry = get_registry(registry_root)
        registry_files_all = registry.find_databases(
            composition=composition,
            run_id=run_id,
        )
        registry_files: list[Path] = []
        for reg_path in registry_files_all:
            if not fnmatch.fnmatch(reg_path.name, filename):
                continue
            try:
                reg_resolved = reg_path.resolve()
                rel_parts = reg_resolved.relative_to(root_resolved).parts
            except (OSError, ValueError):
                continue
            if not nested_under_run and len(rel_parts) > 2:
                continue
            if (
                run_id is not None
                and len(rel_parts) >= 2
                and rel_parts[0].startswith("run_")
                and rel_parts[0] != run_id
            ):
                continue
            seen_glob.add(str(reg_resolved))
            registry_files.append(reg_path)
        logger.debug("Registry found %d databases", len(registry_files))
        if path_filter is not None:
            registry_files = [p for p in registry_files if path_filter(p)]
        filtered = (
            _filter_scgo_databases(registry_files) if require_scgo else registry_files
        )
        if require_scgo and len(filtered) != len(registry_files):
            logger.debug(
                "Dropped %d non-SCGO paths from registry results",
                len(registry_files) - len(filtered),
            )
        if composition is not None:
            filtered = effective_comp_filter(filtered, composition)
        for path in filtered:
            by_resolved[str(path.resolve())] = Path(path)

    if pattern is not None:
        glob_pattern = pattern
    else:
        glob_pattern = _build_run_glob_pattern(
            run_id, filename, nested_under_run=nested_under_run
        )

    pattern_path = Path(glob_pattern)
    is_absolute_pattern = pattern is not None and pattern_path.is_absolute()
    if is_absolute_pattern:
        full_pattern = str(pattern_path)
    else:
        full_pattern = os.path.join(glob.escape(str(root)), glob_pattern)

    enforce_containment = not is_absolute_pattern
    glob_files: list[Path] = []
    for raw_match in glob.glob(full_pattern, recursive=True):
        path = Path(raw_match)
        if not path.is_file():
            continue
        try:
            resolved_path = path.resolve()
        except OSError:
            continue
        if enforce_containment and not resolved_path.is_relative_to(root_resolved):
            logger.warning(
                "Skipping discovered path outside base_dir %s: %s",
                root_resolved,
                path,
            )
            continue
        resolved_key = str(resolved_path)
        if resolved_key in by_resolved or resolved_key in seen_glob:
            continue
        seen_glob.add(resolved_key)
        glob_files.append(path)

    logger.debug(
        "Found %d new databases matching pattern: %s", len(glob_files), glob_pattern
    )

    if path_filter is not None:
        glob_files = [p for p in glob_files if path_filter(p)]

    if require_scgo:
        orig_count = len(glob_files)
        glob_files = _filter_scgo_databases(glob_files)
        if len(glob_files) != orig_count:
            logger.debug(
                "Filtered non-SCGO DBs: %d -> %d databases",
                orig_count,
                len(glob_files),
            )

    if composition is not None:
        glob_files = effective_comp_filter(glob_files, composition)
        logger.debug("After composition filter: %d databases remain", len(glob_files))

    for path in glob_files:
        by_resolved[str(path.resolve())] = path

    return list(by_resolved.values())


def list_discovered_db_paths_with_run(
    base_dir: str | Path,
    *,
    composition: list[str] | None = None,
    db_filename: str | None = None,
) -> list[tuple[str, str | None]]:
    """List SCGO DB paths via :func:`discover_db_files` with run parsed from layout.

    Returns tuples ``(absolute_path, run_id)``. ``run_id`` is ``None`` if the path
    is not under a recognizable ``run_*`` directory.
    """
    base_s = os.path.abspath(str(base_dir))
    filename_pattern = db_filename if db_filename else "*.db"
    db_paths = discover_db_files(
        base_s,
        db_filename=filename_pattern,
        composition=composition,
        merge_registry=True,
        require_scgo=True,
        nested_under_run=True,
    )
    out: list[tuple[str, str | None]] = []
    for db_path in db_paths:
        db_path_str = os.path.abspath(str(db_path))
        run_id = resolve_run_id_from_db_path(db_path_str, base_dir=base_s)
        if not run_id:
            logger.warning(
                "Could not resolve run_id for database %s under %s",
                db_path_str,
                base_s,
            )
        out.append((db_path_str, run_id))
    return out
