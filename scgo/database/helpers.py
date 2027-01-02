"""SQLite database setup and helpers for SCGO (ASE ``DataConnection``)."""

from __future__ import annotations

import contextlib
import heapq
import logging
import math
import os
import sqlite3
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ase import Atoms
from ase.db import connect as ase_db_connect
from ase_ga.data import DataConnection

from scgo.constants import DEFAULT_DIVERSITY_MAX_REFERENCES
from scgo.database.connection import (
    SqliteFileFingerprint,
    _open_ase_db_backend,
    apply_sqlite_pragmas,
    close_data_connection,
    get_connection,
    stat_sqlite_fingerprint,
    store_connection_pragma_cfg,
)
from scgo.database.constants import (
    DEFAULT_REF_STRUCTS_CACHE_TTL_S,
    DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
    DEFAULT_SQLITE_CACHE_SIZE_MB,
    DEFAULT_STREAM_CHUNK_SIZE,
    SYSTEMS_JSON_COLUMN,
)
from scgo.database.discovery import (
    discover_db_files,
    list_discovered_db_paths_with_run,
    probe_db_stoichiometry,
)
from scgo.database.registry import get_registry, resolve_registry_root
from scgo.database.streaming import (
    iter_relaxed_structures,
    relaxed_rows_where_clause,
)
from scgo.database.sync import PRESET_HPC, database_retry, is_retryable_error
from scgo.exceptions import (
    DatabaseSetupError,
    SCGODatabaseError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import ensure_final_id, get_tag, set_tags
from scgo.metadata.db_stamp import (
    CURRENT_DB_SCHEMA_VERSION,
    _upsert_scgo_metadata_keys,
    invalidate_db_stamp_cache,
    is_scgo_db,
)
from scgo.metadata.run_dir import resolve_run_id_from_db_path
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.helpers import (
    _assign_penalty_energy,
    get_composition_counts,
)
from scgo.utils.logging import get_logger
from scgo.utils.output_paths import _resolve_child_under
from scgo.utils.validation import validate_int_bounds, validate_safe_path_segment

logger = get_logger(__name__)


class SCGODataConnection:
    """Thin DataConnection wrapper that stamps tags via :mod:`scgo.metadata.atoms`.

    ``add_relaxed_step`` additionally enforces the database stoichiometry and
    guarantees that ``raw_score`` and ``final_id`` tags exist before the write.
    """

    def __init__(self, da_obj: DataConnection, expected_atomic_numbers: list[int]):
        self._da = da_obj
        self._expected_counter = Counter(int(x) for x in expected_atomic_numbers)

    def __getattr__(self, name):
        return getattr(self._da, name)

    def __enter__(self):
        backend = getattr(self._da, "c", None)
        if backend is not None and getattr(backend, "connection", None) is None:
            _open_ase_db_backend(backend)
        return self

    def __exit__(self, exc_type, *_):
        close_data_connection(self._da, rollback=exc_type is not None)

    def add_relaxed_step(self, a, *args, **kwargs):
        actual = Counter(int(x) for x in a.get_atomic_numbers())
        if actual != self._expected_counter:
            raise SCGOValidationError(
                f"Candidate composition {dict(actual)} does not match "
                f"database stoichiometry {dict(self._expected_counter)}"
            )

        # Strip DB-row-specific systems_row_id on re-import so a new row never
        # inherits a foreign DB primary key.
        kvp = a.info.get("key_value_pairs")
        if isinstance(kvp, dict):
            kvp.pop("systems_row_id", None)

        if get_tag(a, "raw_score") is None:
            try:
                energy = float(a.get_potential_energy())
                if not math.isfinite(energy):
                    raise ValueError(f"Non-finite energy {energy!r}")
                set_tags(a, raw_score=-energy)
            except SCGORuntimeError:
                raise
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                if is_cuda_oom_error(exc):
                    release_gpu_memory(logger=logger)
                    raise
                logger.warning(
                    "Candidate has no raw_score and its energy could not be "
                    "computed or was non-finite; assigning PENALTY_ENERGY and continuing"
                )
                _assign_penalty_energy(a)

        ensure_final_id(a, force_recompute=True)
        return self._da.add_relaxed_step(a, *args, **kwargs)

    def add_unrelaxed_candidate(self, a, *args, **kwargs):
        # ASE GA requires key_value_pairs to exist before insert.
        a.info.setdefault("key_value_pairs", {})
        a.info.setdefault("data", {})
        return self._da.add_unrelaxed_candidate(a, *args, **kwargs)


def _create_database_indices_on_conn(
    conn: sqlite3.Connection,
    *,
    db_path: str,
    enable_expression_indexes: bool = True,
) -> None:
    """Create SQLite expression indices on ``systems`` using an already-open connection."""
    if not enable_expression_indexes:
        return
    json_col = SYSTEMS_JSON_COLUMN
    expr_ddls = (
        "CREATE INDEX IF NOT EXISTS idx_systems_relaxed_raw_score_json "
        f"ON systems(json_extract({json_col}, '$.relaxed'), "
        f"CAST(json_extract({json_col}, '$.raw_score') AS REAL) DESC)",
        "CREATE INDEX IF NOT EXISTS idx_systems_final_unique_json "
        f"ON systems(json_extract({json_col}, '$.final_unique_minimum'))",
        "CREATE INDEX IF NOT EXISTS idx_systems_final_id_json "
        f"ON systems(CAST(json_extract({json_col}, '$.final_id') AS TEXT))",
    )
    for ddl in expr_ddls:
        try:
            conn.execute(ddl)
        except sqlite3.OperationalError as exc:
            if is_retryable_error(exc):
                raise
            logger.debug("Could not create index on %s: %s", db_path, exc)
    logger.debug("Database indices created for %s", db_path)


def _register_database_best_effort(
    base_dir: str | Path, db_file: str, atoms_template: Atoms | None, run_id: str | None
) -> None:
    """Best-effort registry registration for ``db_file``.

    Expected registry and filesystem errors are logged, not raised. The entry is
    added to the enclosing ``*_searches`` root when there is one, otherwise to
    ``base_dir`` itself.
    """
    comp_list = (
        atoms_template.get_chemical_symbols() if atoms_template is not None else None
    )

    registry_root: str | Path = base_dir
    try:
        registry_root = resolve_registry_root(base_dir)
        get_registry(registry_root).register_database(
            Path(db_file),
            composition=comp_list,
            run_id=run_id,
        )
        logger.debug(
            "Registered database in registry root %s: %s", registry_root, db_file
        )
    except (ValueError, OSError) as _e:
        logger.debug(
            "Registry registration failed for %s in %s: %s", db_file, registry_root, _e
        )


def setup_database(
    output_dir: str | Path,
    db_filename: str,
    atoms_template: Atoms,
    initial_candidate: Atoms | None = None,
    remove_existing: bool = True,
    remove_aux_files: bool = False,
    enable_wal_mode: bool | None = None,
    enable_expression_indexes: bool = True,
    run_id: str | None = None,
) -> SCGODataConnection:
    """Create or open the ASE database ``db_filename`` inside ``output_dir``.

    The template structure is written first (at most one ``simulation_cell=True``
    row), then indices are created, the file is stamped as an SCGO database
    (raising ``DatabaseSetupError`` on failure), registered in the registry
    (best effort), and the connection is wrapped so writes are validated and
    tagged.

    When ``remove_existing=False`` and the file already exists, a second template
    row is not written. The stored stoichiometry must match ``atoms_template``
    (else :exc:`~scgo.exceptions.SCGOValidationError`). More than one existing
    template row raises ``DatabaseSetupError``.

    Args:
        output_dir: Directory holding the database file (created if missing)
        db_filename: Database file name inside ``output_dir``
        atoms_template: Template structure defining the expected stoichiometry
        initial_candidate: Optional single unrelaxed starting candidate
        remove_existing: Delete an existing database file before writing
        remove_aux_files: Delete leftover ``-shm`` / ``-wal`` / ``-journal`` files
            when the database file does not exist (ignored while preserving an
            existing DB with ``remove_existing=False``)
        enable_wal_mode: Enable SQLite WAL journaling (off by default, since
            SCGO targets shared HPC filesystems)
        enable_expression_indexes: Also create JSON expression indices on
            ``key_value_pairs``
        run_id: Run identifier stored in the registry entry

    Returns:
        A :class:`~scgo.database.helpers.SCGODataConnection` wrapping the ASE ``DataConnection``.

    If the database cannot be opened after all retries, a
    ``DatabaseSetupError`` is raised.
    """
    validate_safe_path_segment(db_filename, "db_filename", disallow_glob_chars=True)
    if not db_filename.endswith(".db") or db_filename == ".db":
        raise SCGOValidationError(
            f"Invalid db_filename: must end with '.db' (SQLite backend), got {db_filename!r}"
        )

    db_file_path = _resolve_child_under(
        Path(str(output_dir)), db_filename, "db_filename"
    )
    db_file_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir_str = str(db_file_path.parent)
    db_file = str(db_file_path)

    all_atom_numbers = [int(num) for num in atoms_template.get_atomic_numbers()]
    if initial_candidate is not None:
        cand_numbers = [int(num) for num in initial_candidate.get_atomic_numbers()]
        if Counter(cand_numbers) != Counter(all_atom_numbers):
            raise SCGOValidationError(
                f"initial_candidate composition {dict(Counter(cand_numbers))} "
                f"does not match atoms_template stoichiometry "
                f"{dict(Counter(all_atom_numbers))}"
            )

    if remove_existing and os.path.exists(db_file):

        def _remove_db() -> None:
            with contextlib.suppress(FileNotFoundError):
                os.remove(db_file)

        try:
            database_retry(
                _remove_db,
                config=PRESET_HPC,
                operation_name=f"remove existing database {db_file}",
            )
        except OSError as e:
            raise DatabaseSetupError(
                f"Failed to remove database {db_file} with remove_existing=True: {e}"
            ) from e

    # Remove SQLite sidecar files only AFTER deleting db_file (when recreating)
    # or when cleaning orphaned sidecars for a non-existent db_file. Never remove
    # live -wal/-shm/-journal files next to a preserved database.
    if remove_existing or (remove_aux_files and not os.path.exists(db_file)):
        for suffix in ("-wal", "-shm", "-journal"):
            aux_file = db_file + suffix
            if os.path.exists(aux_file):
                with contextlib.suppress(OSError):
                    os.remove(aux_file)

    def _prepare_and_stamp() -> tuple[list[int], bool]:
        target_numbers = list(all_atom_numbers)
        wal_active = False
        with ase_db_connect(db_file) as prep_db:
            conn = getattr(prep_db, "connection", None)
            if conn is not None:
                wal_active = apply_sqlite_pragmas(conn, wal_mode=enable_wal_mode)
            template_rows = list(prep_db.select(simulation_cell=True))
            n_templates = len(template_rows)

            if n_templates > 1:
                raise DatabaseSetupError(
                    f"Database {db_file} has {n_templates} simulation_cell template "
                    "rows; expected at most one. Remove the file or pass "
                    "remove_existing=True to recreate it."
                )

            if n_templates == 1:
                stored_row = template_rows[0]
                stored_data = getattr(stored_row, "data", None) or {}
                stored_stoich = stored_data.get("stoichiometry")
                if stored_stoich is None:
                    stored_stoich = [
                        int(n) for n in stored_row.toatoms().get_atomic_numbers()
                    ]
                stored_stoich = [int(n) for n in stored_stoich]
                if Counter(stored_stoich) != Counter(target_numbers):
                    raise SCGOValidationError(
                        f"Reusing database {db_file}: stored stoichiometry "
                        f"{stored_stoich} does not match atoms_template "
                        f"{target_numbers}."
                    )
                resolved_numbers = stored_stoich
            else:
                from scgo.utils.helpers import calculator_detached

                with calculator_detached(atoms_template):
                    prep_db.write(
                        atoms_template,
                        data={"stoichiometry": target_numbers},
                        simulation_cell=True,
                    )

                if initial_candidate is not None:
                    gaid = prep_db.write(
                        initial_candidate,
                        origin="StartingCandidateUnrelaxed",
                        relaxed=0,
                        generation=0,
                        extinct=0,
                    )
                    prep_db.update(gaid, gaid=gaid)
                    initial_candidate.info["confid"] = gaid

                resolved_numbers = target_numbers

            if conn is None:
                raise DatabaseSetupError(
                    f"Expected SQLite connection for {db_file}, got {type(prep_db).__name__}"
                )
            _create_database_indices_on_conn(
                conn,
                db_path=db_file,
                enable_expression_indexes=enable_expression_indexes,
            )
            _upsert_scgo_metadata_keys(conn, schema_version=CURRENT_DB_SCHEMA_VERSION)

            return resolved_numbers, wal_active

    da: DataConnection | None = None
    try:
        all_atom_numbers, wal_active = database_retry(
            _prepare_and_stamp,
            config=PRESET_HPC,
            operation_name=f"setup database {db_file}",
        )
        da = database_retry(
            lambda: DataConnection(db_file),
            config=PRESET_HPC,
            operation_name=f"open database {db_file}",
        )
        if getattr(da, "c", None) is not None:
            store_connection_pragma_cfg(
                da.c,
                busy_timeout=DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
                cache_size_mb=DEFAULT_SQLITE_CACHE_SIZE_MB,
                wal_active=wal_active,
            )
        invalidate_db_stamp_cache(db_file)

        if logger.isEnabledFor(logging.DEBUG):
            db_path_obj = Path(db_file)
            try:
                sz = db_path_obj.stat().st_size if db_path_obj.exists() else 0
            except OSError:
                sz = -1
            logger.debug(
                "Database setup: path=%s size=%s wal=%s",
                db_file,
                sz,
                wal_active,
            )

        _register_database_best_effort(output_dir_str, db_file, atoms_template, run_id)

        return SCGODataConnection(da, all_atom_numbers)
    except (sqlite3.DatabaseError, OSError) as e:
        if da is not None:
            close_data_connection(da, rollback=True)
        raise DatabaseSetupError(f"Failed to setup database {db_file}: {e}") from e
    except BaseException:
        if da is not None:
            close_data_connection(da, rollback=True)
        raise


def extract_minima_from_database_file(
    db_path: str | Path,
    run_id: str,
    *,
    require_final: bool = True,
    source_db_relpath: str | None = None,
) -> list[tuple[float, Atoms]]:
    """Return minima from ``db_path`` annotated with ``run_id``."""
    db_path_str = str(db_path)

    if not os.path.exists(db_path_str):
        return []

    if not is_scgo_db(db_path_str):
        logger.debug("Skipping extract: not an SCGO database %s", db_path_str)
        return []

    def _extract() -> list[tuple[float, Atoms]]:
        with get_connection(db_path_str) as da:
            out: list[tuple[float, Atoms]] = [
                (float(energy), atoms)
                for energy, atoms in iter_relaxed_structures(
                    da,
                    Path(db_path_str),
                    chunk_size=DEFAULT_STREAM_CHUNK_SIZE,
                    require_final_minimum=require_final,
                    exclude_transition_states=True,
                )
            ]

            if require_final and not out:
                has_relaxed = da.c.count("relaxed=1") > 0
                if has_relaxed:
                    logger.warning(
                        "Database %s has relaxed rows but none tagged "
                        "final_unique_minimum=True (require_final=True)",
                        db_path_str,
                    )
                else:
                    logger.debug(
                        "No final_unique_minimum-tagged rows in %s (require_final=True)",
                        db_path_str,
                    )

            base_tags: dict[str, str] = {
                "source_db": os.path.basename(db_path_str),
            }
            if source_db_relpath is not None:
                base_tags["source_db_relpath"] = source_db_relpath
            for _, atoms in out:
                if run_id and not get_tag(atoms, "run_id"):
                    set_tags(atoms, run_id=run_id, **base_tags)
                else:
                    set_tags(atoms, **base_tags)

            return out

    try:
        return database_retry(
            _extract,
            operation_name=f"extract structures from {db_path_str}",
        )
    except (sqlite3.DatabaseError, OSError, ValueError, AttributeError) as e:
        raise SCGODatabaseError(
            f"Failed to extract structures from {db_path_str}: {e}"
        ) from e


def load_previous_run_results(
    base_output_dir: str,
    db_filename: str | None = None,
    composition: list[str] | None = None,
    current_run_id: str | None = None,
    prefer_final_unique: bool = True,
    discovered_entries: Sequence[tuple[str, str | None]] | None = None,
) -> list[tuple[float, Atoms]]:
    """Load minima from previous runs for a composition.

    When ``prefer_final_unique=True`` (default), strictly requires rows tagged
    ``final_unique_minimum=True`` with no silent fallback to untagged rows
    (pass ``prefer_final_unique=False`` to include all relaxed rows). Pass
    ``discovered_entries`` from ``list_discovered_db_paths_with_run`` to
    skip a second discovery scan.
    """
    all_db_files: list[tuple[str, str]] = []

    if not os.path.exists(base_output_dir):
        return []

    if discovered_entries is None:
        discovered_entries = list_discovered_db_paths_with_run(
            base_output_dir,
            composition=composition,
            db_filename=db_filename,
        )

    if discovered_entries:
        # Discovery already filtered by formula-or-atom-probe and warned on unset run_id.
        for db_path_str, run_id in discovered_entries:
            if not run_id or run_id == current_run_id:
                continue
            all_db_files.append((db_path_str, run_id))

    if not all_db_files:
        logger.info("No previous-run databases found in %s", base_output_dir)
        return []

    all_minima: list[tuple[float, Atoms]] = []

    logger.info("Loading %s databases sequentially", len(all_db_files))

    for db_path, run_id in all_db_files:
        try:
            minima = extract_minima_from_database_file(
                db_path, run_id, require_final=prefer_final_unique
            )
        except SCGODatabaseError as e:
            logger.warning(
                "Skipping previous-run database %s: %s",
                db_path,
                e,
            )
            continue
        filtered_minima = _filter_minima_by_composition(minima, composition)
        all_minima.extend(filtered_minima)
        if filtered_minima:
            logger.debug(
                "Loaded %s minima from %s",
                len(filtered_minima),
                os.path.basename(db_path),
            )

    logger.info(
        "Loaded %s total minima from previous runs (excluding %s)",
        len(all_minima),
        current_run_id,
    )
    return all_minima


def _push_top_k_min_energy(
    heap: list[tuple[float, int, Atoms]],
    counter: int,
    energy: float,
    atoms: Atoms,
    max_structures: int,
) -> int:
    """Push ``(energy, atoms)`` into a bounded lowest-energy max-heap."""
    entry = (-energy, counter, atoms)
    if len(heap) < max_structures:
        heapq.heappush(heap, entry)
        return counter + 1
    if energy < -heap[0][0]:
        heapq.heapreplace(heap, entry)
        return counter + 1
    return counter


def load_reference_structures(
    db_glob_pattern: str,
    composition: list[str] | None = None,
    max_structures: int = DEFAULT_DIVERSITY_MAX_REFERENCES,
    base_dir: str | Path | None = None,
    db_files: Sequence[str | Path] | None = None,
) -> list[Atoms]:
    """Load up to ``max_structures`` final minima from databases matching pattern."""
    max_structures = validate_int_bounds("max_structures", max_structures, min_val=0)
    if max_structures == 0:
        return []

    if db_files is None:
        root = (
            Path.cwd()
            if Path(db_glob_pattern).is_absolute()
            else (Path(base_dir) if base_dir is not None else Path.cwd())
        )
        discovered = discover_db_files(
            root,
            pattern=db_glob_pattern,
            merge_registry=False,
            require_scgo=True,
        )
        resolved_db_files = [str(p) for p in discovered]
    else:
        resolved_db_files = [str(p) for p in db_files if is_scgo_db(p)]

    if not resolved_db_files:
        logger.warning(
            "No SCGO database files found matching pattern: %s", db_glob_pattern
        )
        return []

    target_counts = None
    if composition is not None:
        target_counts = get_composition_counts(composition)

    heap: list[tuple[float, int, Atoms]] = []
    counter = 0

    for db_file in resolved_db_files:
        if not Path(db_file).is_file():
            continue
        try:
            resolved_run_id = resolve_run_id_from_db_path(db_file, base_dir=base_dir)
            if not resolved_run_id:
                logger.warning(
                    "Skipping database %s: could not resolve run_id from path layout",
                    db_file,
                )
                continue
            try:
                db_relpath = os.path.relpath(
                    db_file,
                    str(base_dir) if base_dir is not None else os.getcwd(),
                )
            except (OSError, ValueError):
                db_relpath = os.path.basename(db_file)

            worst_heap_energy = -heap[0][0] if len(heap) >= max_structures else None

            def _read_db(
                _db_file: str = db_file,
                _worst_energy: float | None = worst_heap_energy,
            ) -> list[tuple[float, Atoms]]:
                with get_connection(_db_file) as da:
                    if target_counts is not None:
                        probed = probe_db_stoichiometry(
                            da,
                            require_final_minimum=True,
                            exclude_transition_states=True,
                        )
                        if probed is not None and probed != target_counts:
                            return []

                    # Lazily check whether any matching rows lack raw_score
                    # (which sort AFTER scored rows in SQLite DESC order) only
                    # when an early-break condition is actually encountered.
                    has_null_raw_score: bool | None = None

                    def _db_has_null_raw_score() -> bool:
                        nonlocal has_null_raw_score
                        if has_null_raw_score is None:
                            where_sql = relaxed_rows_where_clause(
                                require_final_minimum=True,
                                exclude_transition_states=True,
                            )
                            with da.c.managed_connection() as conn:
                                if target_counts is None:
                                    has_null_raw_score = (
                                        conn.execute(
                                            f"SELECT 1 FROM systems WHERE {where_sql} "
                                            f"AND json_extract({SYSTEMS_JSON_COLUMN}, '$.raw_score') IS NULL "
                                            "LIMIT 1"
                                        ).fetchone()
                                        is not None
                                    )
                                else:
                                    null_ids = [
                                        int(r[0])
                                        for r in conn.execute(
                                            f"SELECT id FROM systems WHERE {where_sql} "
                                            f"AND json_extract({SYSTEMS_JSON_COLUMN}, '$.raw_score') IS NULL"
                                        ).fetchall()
                                    ]
                                    if not null_ids:
                                        has_null_raw_score = False
                                    else:
                                        try:
                                            from ase.data import atomic_numbers

                                            from scgo.database.discovery import (
                                                fetch_species_counts_by_ids,
                                            )

                                            target_z = {
                                                int(atomic_numbers[sym]): int(cnt)
                                                for sym, cnt in target_counts.items()
                                            }
                                            by_id = fetch_species_counts_by_ids(
                                                conn, null_ids
                                            )
                                            has_null_raw_score = any(
                                                (sp := by_id.get(rid)) is None
                                                or sp == target_z
                                                for rid in null_ids
                                            )
                                        except (
                                            sqlite3.DatabaseError,
                                            KeyError,
                                            ValueError,
                                        ):
                                            has_null_raw_score = True
                        return has_null_raw_score

                    local_heap: list[tuple[float, int, Atoms]] = []
                    local_counter = 0
                    for energy, atoms in iter_relaxed_structures(
                        da,
                        Path(_db_file),
                        chunk_size=DEFAULT_STREAM_CHUNK_SIZE,
                        require_final_minimum=True,
                        exclude_transition_states=True,
                    ):
                        if not math.isfinite(energy):
                            continue
                        if target_counts is not None and not _composition_matches(
                            atoms, target_counts
                        ):
                            continue

                        has_raw_score = get_tag(atoms, "raw_score") is not None
                        if (
                            has_raw_score
                            and _worst_energy is not None
                            and energy >= _worst_energy
                        ):
                            if not _db_has_null_raw_score():
                                break
                            continue
                        if (
                            has_raw_score
                            and len(local_heap) >= max_structures
                            and energy >= -local_heap[0][0]
                        ):
                            if not _db_has_null_raw_score():
                                break
                            continue

                        local_counter = _push_top_k_min_energy(
                            local_heap, local_counter, energy, atoms, max_structures
                        )
                    return [(-neg_e, a) for neg_e, _, a in local_heap]

            candidates = database_retry(
                _read_db,
                operation_name=f"load reference structures from {db_file}",
            )

            for energy, atoms in candidates:
                if len(heap) < max_structures or energy < -heap[0][0]:
                    if resolved_run_id and not get_tag(atoms, "run_id"):
                        set_tags(
                            atoms,
                            run_id=resolved_run_id,
                            source_db_relpath=db_relpath,
                        )
                    else:
                        set_tags(atoms, source_db_relpath=db_relpath)
                    counter = _push_top_k_min_energy(
                        heap, counter, energy, atoms, max_structures
                    )
        except (
            SCGODatabaseError,
            sqlite3.DatabaseError,
            OSError,
            ValueError,
            AttributeError,
        ) as e:
            logger.warning("Failed to extract minima from %s: %s", db_file, e)
            continue

    if not heap:
        logger.warning("No final unique minima found in databases matching the pattern")
        return []

    sorted_structures = sorted(heap, key=lambda x: -x[0])
    reference_atoms = [atoms for _, _, atoms in sorted_structures]

    logger.debug(
        "Loaded %s final reference structures for diversity calculation from %s databases",
        len(reference_atoms),
        len(resolved_db_files),
    )

    return reference_atoms


def _composition_matches(atoms: Atoms, target_counts: Counter[str]) -> bool:
    """Return True if *atoms* has the exact stoichiometry in *target_counts*."""
    return get_composition_counts(atoms.get_chemical_symbols()) == target_counts


def _filter_minima_by_composition(
    minima: list[tuple[float, Atoms]],
    composition: list[str] | None = None,
) -> list[tuple[float, Atoms]]:
    """Filter minima by stoichiometric composition."""
    if composition is None:
        return minima

    target_counts = get_composition_counts(composition)
    filtered = []
    for energy, atoms in minima:
        if _composition_matches(atoms, target_counts):
            filtered.append((energy, atoms))

    return filtered


_REF_STRUCTS_CACHE_NS = "db_ref_structs"


def load_reference_structures_cached(
    base_dir: str | Path,
    db_glob_pattern: str,
    *,
    composition: list[str] | None = None,
    max_structures: int = DEFAULT_DIVERSITY_MAX_REFERENCES,
    cache_ttl_seconds: float = DEFAULT_REF_STRUCTS_CACHE_TTL_S,
    force_reload: bool = False,
) -> list[Atoms]:
    """Load reference structures with file-fingerprint + TTL caching in ``get_global_cache()``."""
    from scgo.utils.cache import get_global_cache
    from scgo.utils.helpers import get_cluster_formula

    max_structures_i = validate_int_bounds("max_structures", max_structures, min_val=0)
    if max_structures_i == 0:
        return []
    root = Path(base_dir)
    formula = get_cluster_formula(composition) if composition is not None else None
    cache_key = f"{root.resolve()}:{db_glob_pattern!r}:{formula!r}:{max_structures_i}"
    matched_paths = discover_db_files(
        root,
        pattern=db_glob_pattern,
        merge_registry=False,
        require_scgo=False,
    )

    def _compute_fingerprint() -> tuple[SqliteFileFingerprint, ...]:
        items: list[SqliteFileFingerprint] = []
        for path in matched_paths:
            fp_item = stat_sqlite_fingerprint(path)
            if fp_item is not None:
                items.append(fp_item)
        return tuple(sorted(items))

    fingerprint = _compute_fingerprint()
    cache = get_global_cache()
    if not force_reload:
        entry = cache.get(_REF_STRUCTS_CACHE_NS, cache_key)
        if entry is not None:
            cached_val, fp_stored, ts = entry
            if fp_stored == fingerprint and (time.monotonic() - ts) < cache_ttl_seconds:
                return [copy_atoms(a) for a in cached_val]

    structures = load_reference_structures(
        db_glob_pattern=str(root / db_glob_pattern),
        composition=composition,
        max_structures=max_structures,
        base_dir=root,
        db_files=matched_paths,
    )
    # Re-stat after reading so WAL sidecar transitions during open do not miss next read.
    cache.set(
        _REF_STRUCTS_CACHE_NS,
        cache_key,
        (structures, _compute_fingerprint(), time.monotonic()),
    )
    return [copy_atoms(a) for a in structures]
