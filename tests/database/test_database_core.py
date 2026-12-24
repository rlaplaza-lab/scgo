"""Core database setup, connection management, transactions, sync, streaming, and discovery tests."""

from __future__ import annotations

import contextlib
import errno
import gc
import inspect
import logging
import os
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase_ga.data import DataConnection

import scgo.database.connection as conn_mod
from scgo.database import (
    RetryConfig,
    SCGODatabaseManager,
    close_data_connection,
    database_retry,
    database_transaction,
    get_connection,
    setup_database,
)
from scgo.database.discovery import (
    discover_db_files,
    list_discovered_db_paths_with_run,
)
from scgo.database.exceptions import DatabaseSetupError
from scgo.database.helpers import SCGODataConnection
from scgo.database.streaming import (
    iter_relaxed_structures,
)
from scgo.database.sync import HPC_DATABASE_EXCEPTIONS, retry_transaction
from scgo.exceptions import SCGODatabaseError, SCGOValidationError
from scgo.metadata.atoms import (
    get_tag,
    set_tags,
)
from tests.helpers import assert_run_id_persisted, create_test_atoms, final_minima_kvp


@contextmanager
def _setup_test_db(
    tmp_path: Path,
    filename: str,
    template: Atoms,
    *,
    initial_candidate: Atoms | None,
    **setup_kwargs: Any,
) -> Iterator[tuple[Any, Path]]:
    da = setup_database(
        tmp_path,
        filename,
        template,
        initial_candidate=initial_candidate,
        **setup_kwargs,
    )
    db_file = Path(tmp_path) / filename
    try:
        yield da, db_file
    finally:
        close_data_connection(da)
        gc.collect()


def _register_unrelaxed(
    da: Any, atoms: Atoms, *, description: str = "test:insert"
) -> None:
    atoms.info.setdefault("key_value_pairs", {})
    atoms.info.setdefault("data", {})
    da.add_unrelaxed_candidate(atoms, description=description)


def _build_relaxed_db(tmp_path: Path, filename: str, n_rows: int) -> Path:
    """Create an SCGO db with ``n_rows`` relaxed final minima (raw_score -10-i)."""
    template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(tmp_path, filename, template, initial_candidate=template)
    try:
        for i in range(n_rows):
            a = template.copy()
            a.positions[1][0] += 0.05 * i
            a.info["key_value_pairs"] = final_minima_kvp(-10.0 - i)
            a.info["data"] = {"tag": f"row_{i}"}
            da.add_relaxed_step(a)
    finally:
        close_data_connection(da)
        gc.collect()
    return Path(tmp_path) / filename


class _RecordingConnection:
    """Proxy around a live sqlite3 connection that records ``execute`` calls.

    Statements containing ``fail_on`` raise ``sqlite3.OperationalError`` so the
    caller's error handling can be exercised.
    """

    def __init__(self, real: Any, fail_on: str | None = None) -> None:
        self._real = real
        self._fail_on = fail_on
        self.statements: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        self.statements.append(sql)
        if self._fail_on is not None and self._fail_on in sql:
            raise sqlite3.OperationalError(f"simulated failure for {self._fail_on!r}")
        return self._real.execute(sql, *args, **kwargs)


def _stream_with_recording_connection(
    db_file: Path, *, fail_on: str | None = None, chunk_size: int = 2
) -> tuple[list[tuple[float, Atoms]], list[str]]:
    """Stream ``db_file`` while recording SQL issued on the streaming connection."""
    proxies: list[_RecordingConnection] = []

    with get_connection(db_file) as da:
        real_managed = da.c.managed_connection

        @contextmanager
        def _managed(commit_frequency: int = 5000) -> Iterator[_RecordingConnection]:
            with real_managed(commit_frequency) as real:
                proxy = _RecordingConnection(real, fail_on=fail_on)
                proxies.append(proxy)
                yield proxy

        da.c.managed_connection = _managed
        yielded = list(
            iter_relaxed_structures(da, Path(db_file), chunk_size=chunk_size)
        )

    statements = [sql for proxy in proxies for sql in proxy.statements]
    return yielded, statements


def _count_open_files() -> int:
    """Count number of open file descriptors for current process."""
    try:
        pid = os.getpid()
        fd_dir = f"/proc/{pid}/fd"
        if os.path.exists(fd_dir):
            return len(os.listdir(fd_dir))
    except (OSError, PermissionError):
        pass
    return -1


# Mirrors TorchSim GA batch writes under CI load: production busy_timeout with
# a slightly more patient retry budget than PRESET_AGGRESSIVE (still transient-
# lock only). Two parallel jobs × one GA-sized batch each.
_STRESS_WRITE_RETRY = RetryConfig(
    max_retries=12,
    initial_delay=0.25,
    max_delay=8.0,
    backoff_factor=1.8,
)
_CONCURRENT_STRESS_WORKERS = 2
_CONCURRENT_STRESS_BATCH_SIZE = 5


def _write_to_database(args: tuple[str, int, int]) -> tuple[bool, int]:
    """Helper function for multiprocess database writing."""
    db_path, batch_size, worker_id = args

    # Stagger workers so both processes do not open and write on the same tick.
    time.sleep(0.1 * worker_id)

    atoms_list = []
    for i in range(batch_size):
        atoms = create_test_atoms(
            ["Pt", "Pt"],
            positions=[[0, 0, 0], [2.5 + i * 0.1, 0, 0]],
            raw_score=-10.0 - i * 0.1,
        )
        atoms.info["data"] = {"worker_tag": f"w{worker_id}"}
        atoms_list.append(atoms)

    for atoms in atoms_list:
        with get_connection(db_path, wal_mode=True) as da:

            def _add_unrelaxed(a: Atoms = atoms) -> None:
                da.add_unrelaxed_candidate(
                    a, description=f"concurrent_stress:w{worker_id}"
                )

            def _add_relaxed(a: Atoms = atoms) -> None:
                da.add_relaxed_step(a)

            database_retry(
                _add_unrelaxed,
                config=_STRESS_WRITE_RETRY,
                operation_name=f"concurrent_stress_write:w{worker_id}:unrelaxed",
            )
            database_retry(
                _add_relaxed,
                config=_STRESS_WRITE_RETRY,
                operation_name=f"concurrent_stress_write:w{worker_id}:relaxed",
            )
    return True, worker_id


class TestDatabaseSetupAndFlow:
    """Core database setup and integration workflows."""

    def test_setup_database_schema(self, tmp_path: Path, pt3_atoms: Atoms) -> None:
        """setup_database creates a valid SQLite database schema."""
        with _setup_test_db(
            tmp_path, "test.db", pt3_atoms, initial_candidate=pt3_atoms
        ) as (_, db_file):
            pass

        assert db_file.exists()

        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = {row[0] for row in cursor.fetchall()}
            cursor.close()

        assert "systems" in tables

        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            cursor = conn.execute("PRAGMA table_info(systems);")
            systems_columns = {row[1] for row in cursor.fetchall()}
            cursor.close()

        assert {"id", "energy", "fmax"}.issubset(systems_columns)

        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                )
            }
        assert "idx_systems_relaxed_raw_score_json" in indexes
        assert "idx_systems_final_unique_json" in indexes
        assert "idx_systems_relaxed_json" not in indexes
        assert "idx_systems_raw_score_json" not in indexes

    def test_database_error_handling(self, tmp_path: Path, pt3_atoms: Atoms) -> None:
        """Invalid candidates are handled gracefully."""
        with _setup_test_db(tmp_path, "test.db", pt3_atoms, initial_candidate=None) as (
            da,
            _,
        ):
            invalid_atoms = Atoms(
                "Au3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]]
            )

            # Expect the database to raise a validation error when adding an invalid atom set
            with pytest.raises(SCGOValidationError, match="Candidate composition"):
                da.add_relaxed_step(invalid_atoms)

            # Ensure retrieving candidates still returns an empty list
            assert da.get_all_relaxed_candidates() == []

    @pytest.mark.parametrize(
        "template,candidate,expected_symbols,should_raise",
        [
            pytest.param(
                Atoms(["Pt", "Au"], positions=[[0, 0, 0], [2.5, 0, 0]]),
                Atoms(["Au", "Pt"], positions=[[0, 0, 0], [2.5, 0, 0]]),
                ["Pt", "Au"],
                False,
                id="permuted_atomic_order",
            ),
            pytest.param(
                Atoms(
                    ["Pt", "Au", "Au"],
                    positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0]],
                ),
                Atoms(
                    ["Au", "Pt", "Au"],
                    positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0]],
                ),
                ["Pt", "Au", "Au"],
                False,
                id="permuted_with_duplicates",
            ),
            pytest.param(
                Atoms("Pt2"),
                Atoms("Pt", positions=[[0, 0, 0]]),
                None,
                True,
                id="rejects_different_counts",
            ),
        ],
    )
    def test_add_relaxed_step_atomic_order_and_stoichiometry(
        self,
        tmp_path: Path,
        template: Atoms,
        candidate: Atoms,
        expected_symbols: list[str] | None,
        should_raise: bool,
    ) -> None:
        """Atomic order can be permuted (including duplicates) but stoichiometry cannot."""
        with _setup_test_db(tmp_path, "test.db", template, initial_candidate=None) as (
            da,
            _,
        ):
            if should_raise:
                with pytest.raises(SCGOValidationError, match="Candidate composition"):
                    da.add_relaxed_step(candidate)
                return

            _register_unrelaxed(da, candidate)
            da.add_relaxed_step(candidate)
            rows = da.get_all_relaxed_candidates()
            assert len(rows) == 1
            inserted = rows[0]
            assert expected_symbols is not None
            assert Counter(inserted.get_chemical_symbols()) == Counter(expected_symbols)

    def test_add_relaxed_step_missing_raw_score_assigns_penalty(
        self, tmp_path: Path
    ) -> None:
        """If raw_score is missing and energy can't be computed, add_relaxed_step should
        assign PENALTY_ENERGY and set raw_score so GA runs continue instead of failing."""
        with _setup_test_db(
            tmp_path, "test.db", Atoms("Pt2"), initial_candidate=None
        ) as (da, _):
            a = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
            a.info.pop("key_value_pairs", None)

            def _bad_energy(*_args: Any, **_kwargs: Any) -> float:
                raise RuntimeError("no energy")

            a.get_potential_energy = _bad_energy  # type: ignore[method-assign]

            # Insert as unrelaxed candidate to ensure ASE-assigned identifiers exist
            _register_unrelaxed(da, a)

            # This should NOT raise; adapter will assign a penalty and insert
            da.add_relaxed_step(a)

            candidates = da.get_all_relaxed_candidates()
            assert len(candidates) == 1
            inserted = candidates[0]

            from scgo.constants import PENALTY_ENERGY
            from scgo.utils.helpers import extract_energy_from_atoms

            # Ensure energy extraction sees the penalty energy and raw_score exists
            energy = extract_energy_from_atoms(inserted)
            assert energy == PENALTY_ENERGY
            assert (
                inserted.info.get("key_value_pairs", {}).get("raw_score")
                == -PENALTY_ENERGY
            )

    def test_add_relaxed_step_persists_final_id(self, tmp_path: Path) -> None:
        """Relaxed rows must carry final_id for mark_final_minima_in_db matching."""
        from scgo.metadata.atoms import ensure_final_id
        from scgo.utils.helpers import extract_energy_from_atoms

        with _setup_test_db(
            tmp_path, "test.db", Atoms("Pt2"), initial_candidate=None
        ) as (da, _):
            a = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
            a.calc = EMT()
            _register_unrelaxed(da, a)
            da.add_relaxed_step(a)

            inserted = da.get_all_relaxed_candidates()[0]
            kv = inserted.info.get("key_value_pairs", {})
            assert kv.get("final_id")
            energy = extract_energy_from_atoms(inserted)
            assert kv["final_id"] == ensure_final_id(inserted, energy)

    def test_db_adapter_persists_tags_in_key_value_pairs(self, tmp_path: Path) -> None:
        """SCGODataConnection persists tags into ``key_value_pairs``."""
        outdir = tmp_path / "test_db_adapter"
        db = setup_database(
            output_dir=outdir,
            db_filename="test.db",
            atoms_template=Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 1]]),
            remove_existing=True,
        )
        assert isinstance(db, SCGODataConnection)

        a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 1]])
        a.info["key_value_pairs"] = {
            "run_id": "run_test_123",
            "generation": 1,
            "raw_score": -10.0,
            "user_note": "hello",
        }
        a.info["data"] = {}

        db.add_unrelaxed_candidate(a, description="test:alpha")

        u = db.get_an_unrelaxed_candidate()
        assert u is not None

        assert_run_id_persisted(u, "run_test_123")
        kv = u.info.get("key_value_pairs", {})
        assert kv.get("user_note") == "hello"
        assert "raw_score" in kv

        close_data_connection(db)

    def test_unrelaxed_tags_persisted_for_cross_process_reads(
        self, tmp_path: Path
    ) -> None:
        """Tags on unrelaxed candidates are visible to independent DB readers."""
        outdir = tmp_path / "test_db_adapter_proc"
        db_file = outdir / "test.db"
        db = setup_database(
            output_dir=outdir,
            db_filename="test.db",
            atoms_template=Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 1]]),
            remove_existing=True,
        )
        assert isinstance(db, SCGODataConnection)

        a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 1]])
        set_tags(
            a,
            run_id="run_proc_42",
            trial_id=99,
            confid="c-1",
            raw_score=-5.0,
            user_note="keep-me",
        )
        a.info["data"] = {}
        db.add_unrelaxed_candidate(a, description="test:proc")

        da2 = DataConnection(str(db_file))
        u = da2.get_an_unrelaxed_candidate()
        assert u is not None
        assert_run_id_persisted(u, "run_proc_42")
        kv = u.info.get("key_value_pairs", {})
        assert kv.get("trial_id") == 99
        assert kv.get("confid") == "c-1"
        assert kv.get("user_note") == "keep-me"

        close_data_connection(db)
        close_data_connection(da2)


class TestDatabaseConnections:
    """Connection interfaces."""

    def test_get_database_basic(self, tmp_path: Path, pt2_atoms: Atoms) -> None:
        with _setup_test_db(
            tmp_path, "test.db", pt2_atoms, initial_candidate=pt2_atoms
        ) as (_da, _db_path):
            pass

        with get_connection(tmp_path / "test.db") as db:
            assert db.get_all_relaxed_candidates() == []
            assert db.get_number_of_unrelaxed_candidates() == 1

    def test_wrapped_managed_connection_commits_inside_except_block(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """Ephemeral managed_connection must commit even inside an active except block."""
        from ase_ga.data import DataConnection

        from scgo.database.connection import _patch_ase_managed_connection

        # Patching must be idempotent.
        _patch_ase_managed_connection()

        with _setup_test_db(
            tmp_path, "except_commit.db", pt2_atoms, initial_candidate=None
        ) as (_da, db_path):
            pass

        # Use an unentered DataConnection so managed_connection uses an ephemeral handle.
        da = DataConnection(str(db_path))
        assert da.c.connection is None

        try:
            raise ValueError("outer exception")
        except ValueError:
            with da.c.managed_connection() as conn:
                conn.execute(
                    "INSERT INTO systems (username, numbers, positions, cell) "
                    "VALUES ('inside_except', '[78,78]', '[[0,0,0],[2.5,0,0]]', "
                    "'[[10,0,0],[0,10,0],[0,0,10]]')"
                )

        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            usernames = {row[0] for row in conn.execute("SELECT username FROM systems")}
        assert "inside_except" in usernames

    def test_get_connection_preserves_wal_mode_on_read_and_validates_pragmas(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """Default wal_mode=None preserves WAL; invalid PRAGMA args fail cleanly."""
        with _setup_test_db(
            tmp_path,
            "wal_preserve.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            enable_wal_mode=True,
        ) as (_da, db_path):
            pass

        # Default reader (wal_mode=None) must NOT downgrade WAL to DELETE.
        with get_connection(db_path) as db, db.c.managed_connection() as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert mode.lower() == "wal"

        # Explicit wal_mode=False switches journal_mode to DELETE.
        with (
            get_connection(db_path, wal_mode=False) as db,
            db.c.managed_connection() as conn,
        ):
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert mode.lower() == "delete"

        # Invalid PRAGMA arguments (negative, zero, or bool) raise SCGOValidationError.
        bad_cases: tuple[tuple[dict[str, Any], str], ...] = (
            ({"busy_timeout": -1}, "busy_timeout must be a non-negative integer"),
            ({"busy_timeout": True}, "busy_timeout must be a non-negative integer"),
            ({"cache_size_mb": 0}, "cache_size_mb must be a positive integer"),
            ({"cache_size_mb": -4}, "cache_size_mb must be a positive integer"),
            ({"cache_size_mb": True}, "cache_size_mb must be a positive integer"),
        )
        for bad_kwargs, expected_match in bad_cases:
            with (
                pytest.raises(SCGOValidationError, match=expected_match),
                get_connection(db_path, **bad_kwargs),
            ):
                pass

    def test_get_connection_and_scgo_data_connection_rollback_on_exception(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """Uncommitted writes roll back when exiting get_connection or SCGODataConnection on error."""
        insert_sql = (
            "INSERT INTO systems (username, numbers, positions, cell) "
            "VALUES (?, '[78,78]', '[[0,0,0],[2.5,0,0]]', "
            "'[[10,0,0],[0,10,0],[0,0,10]]')"
        )

        with _setup_test_db(tmp_path, "rb.db", pt2_atoms, initial_candidate=None) as (
            _da,
            db_path,
        ):
            pass

        with (
            pytest.raises(RuntimeError, match="abort_get_conn"),
            get_connection(db_path) as db,
        ):
            db.c.connection.execute(insert_sql, ("should_rollback_gc",))
            raise RuntimeError("abort_get_conn")

        with (
            pytest.raises(RuntimeError, match="abort_scgo_dc"),
            setup_database(
                tmp_path, "rb.db", pt2_atoms, remove_existing=False
            ) as scgo_da,
        ):
            assert scgo_da.c.connection is not None
            cand = pt2_atoms.copy()
            cand.info["key_value_pairs"] = {"raw_score": -1.0}
            cand.info["data"] = {}
            scgo_da.add_unrelaxed_candidate(cand, description="rb:unrelaxed")
            scgo_da.add_relaxed_step(cand)
            scgo_da._da.c.connection.execute(insert_sql, ("should_rollback_scgo",))
            raise RuntimeError("abort_scgo_dc")

        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            usernames = {row[0] for row in conn.execute("SELECT username FROM systems")}
        assert "should_rollback_gc" not in usernames
        assert "should_rollback_scgo" not in usernames
        with get_connection(db_path) as check_db:
            assert check_db.get_all_relaxed_candidates() == []
            assert check_db.get_number_of_unrelaxed_candidates() == 0

    def test_ensure_sqlite_json1_raises_database_error_when_missing(self) -> None:
        """Real _ensure_sqlite_json1 wraps SQLite OperationalError into SCGODatabaseError."""

        class _NoJson1Conn:
            def execute(self, _sql: str) -> Any:
                raise sqlite3.OperationalError("no such function: json_extract")

        with pytest.raises(
            SCGODatabaseError, match="SQLite JSON1 extension is required"
        ):
            conn_mod._ensure_sqlite_json1(_NoJson1Conn())  # type: ignore[arg-type]

    def test_get_connection_propagates_json1_error_and_closes_handle(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """get_connection propagates SCGODatabaseError and closes the handle on failure."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        opened: list[Any] = []
        real_open = conn_mod.DataConnection

        def _tracking_dc(path: str) -> Any:
            da = real_open(path)
            opened.append(da)
            return da

        def _fail_json1(_conn: Any) -> None:
            raise SCGODatabaseError("SQLite JSON1 extension is required")

        monkeypatch.setattr(conn_mod, "DataConnection", _tracking_dc)
        monkeypatch.setattr(conn_mod, "_ensure_sqlite_json1", _fail_json1)

        with (
            pytest.raises(
                SCGODatabaseError, match="SQLite JSON1 extension is required"
            ),
            conn_mod.get_connection(db_path),
        ):
            pass

        assert len(opened) == 1
        assert getattr(opened[0].c, "connection", None) is None

    def test_get_connection_succeeds_when_json1_available(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test_ok.db"
        db_path.touch()
        with (
            conn_mod.get_connection(db_path) as db,
            db.c.managed_connection() as conn,
        ):
            cur = conn.execute("SELECT 1")
            assert cur.fetchone()[0] == 1


class TestTransactions:
    """Transaction management utilities."""

    @pytest.mark.parametrize(
        "raise_inside,expected_delta",
        [
            pytest.param(False, 1, id="commit"),
            pytest.param(True, 0, id="rollback"),
        ],
    )
    def test_transaction_commit_or_rollback(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        raise_inside: bool,
        expected_delta: int,
    ) -> None:
        with _setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        with (
            get_connection(tmp_path / "test.db") as db,
            db.c.managed_connection() as conn,
        ):
            initial = conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0]

        if raise_inside:
            with (
                pytest.raises(SCGOValidationError, match="Test error"),
                get_connection(tmp_path / "test.db") as db,
                database_transaction(db) as conn,
            ):
                conn.execute(
                    "INSERT INTO systems (username, numbers, positions, cell) "
                    "VALUES ('test', '[78,78]', '[[0,0,0],[2.5,0,0]]', "
                    "'[[10,0,0],[0,10,0],[0,0,10]]')"
                )
                raise SCGOValidationError("Test error")
        else:
            with (
                get_connection(tmp_path / "test.db") as db,
                database_transaction(db) as conn,
            ):
                conn.execute(
                    "INSERT INTO systems (username, numbers, positions, cell) "
                    "VALUES ('test', '[78,78]', '[[0,0,0],[2.5,0,0]]', "
                    "'[[10,0,0],[0,10,0],[0,0,10]]')"
                )

        with (
            get_connection(tmp_path / "test.db") as db,
            db.c.managed_connection() as conn,
        ):
            count = conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0]

        assert count == initial + expected_delta

    def test_transaction_joins_already_open_transaction(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """An outer (ASE-owned) transaction must be joined, not re-``BEGIN``-ed."""
        with _setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        insert_sql = (
            "INSERT INTO systems (username, numbers, positions, cell) "
            "VALUES (?, '[78,78]', '[[0,0,0],[2.5,0,0]]', "
            "'[[10,0,0],[0,10,0],[0,0,10]]')"
        )

        with (
            get_connection(tmp_path / "test.db") as db,
            db.c.managed_connection() as conn,
        ):
            initial = conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0]

            # Mimic a pending ASE write: the connection is already in a transaction.
            conn.execute(insert_sql, ("outer",))
            if not conn.in_transaction:
                conn.execute("BEGIN")
            assert conn.in_transaction

            with database_transaction(db) as inner_conn:
                assert inner_conn is conn
                inner_conn.execute(insert_sql, ("inner",))

            # The joined transaction still belongs to the outer writer.
            assert conn.in_transaction
            conn.commit()

        with (
            get_connection(tmp_path / "test.db") as db,
            db.c.managed_connection() as conn,
        ):
            count = conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0]
            usernames = {row[0] for row in conn.execute("SELECT username FROM systems")}

        assert count == initial + 2
        assert {"outer", "inner"}.issubset(usernames)

    def test_retry_transaction_context(self, tmp_path: Path, pt2_atoms: Atoms) -> None:
        with _setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        config = RetryConfig(max_retries=3, initial_delay=0.1)

        def _insert(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO systems (username, numbers, positions, cell) "
                "VALUES ('test', '[78,78]', '[[0,0,0],[2.5,0,0]]', "
                "'[[10,0,0],[0,10,0],[0,0,10]]')"
            )

        with get_connection(tmp_path / "test.db") as db:
            retry_transaction(
                db,
                _insert,
                config=config,
                operation_name="transaction (test)",
            )

        with contextlib.closing(sqlite3.connect(str(tmp_path / "test.db"))) as conn:
            inserted_count = conn.execute(
                "SELECT COUNT(*) FROM systems WHERE username = 'test'"
            ).fetchone()[0]
        assert inserted_count == 1

    def test_retry_transaction_retries_body_operational_error(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Body-raised retryable errors must retry (callable API, not yield CM)."""
        with _setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        attempts = {"n": 0}

        def _flaky(conn: sqlite3.Connection) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            conn.execute(
                "INSERT INTO systems (username, numbers, positions, cell) "
                "VALUES ('retry', '[78,78]', '[[0,0,0],[2.5,0,0]]', "
                "'[[10,0,0],[0,10,0],[0,0,10]]')"
            )
            return "ok"

        with get_connection(tmp_path / "test.db") as db:
            result = retry_transaction(
                db,
                _flaky,
                config=RetryConfig(max_retries=3, initial_delay=0.01),
                operation_name="flaky body",
            )
        assert result == "ok"
        assert attempts["n"] == 2

    def test_retry_transaction_savepoint_prevents_duplicate_writes_in_open_tx(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Nested SAVEPOINT rolls back failed attempt writes without aborting outer tx."""
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        with _setup_test_db(
            tmp_path, "savepoint.db", pt2_atoms, initial_candidate=None
        ) as (_da, db_path):
            pass

        insert_sql = (
            "INSERT INTO systems (username, numbers, positions, cell) "
            "VALUES (?, '[78,78]', '[[0,0,0],[2.5,0,0]]', "
            "'[[10,0,0],[0,10,0],[0,0,10]]')"
        )
        attempts = {"n": 0}

        def _flaky_inner(conn: sqlite3.Connection) -> str:
            attempts["n"] += 1
            conn.execute(insert_sql, (f"inner_attempt_{attempts['n']}",))
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return "done"

        with (
            get_connection(db_path) as db,
            db.c.managed_connection() as conn,
        ):
            conn.execute(insert_sql, ("outer_row",))
            if not conn.in_transaction:
                conn.execute("BEGIN")
            assert conn.in_transaction

            res = retry_transaction(
                db,
                _flaky_inner,
                config=RetryConfig(max_retries=3, initial_delay=0.01),
            )
            assert res == "done"
            assert attempts["n"] == 2
            assert conn.in_transaction
            conn.commit()

        with contextlib.closing(sqlite3.connect(str(db_path))) as raw:
            usernames = [row[0] for row in raw.execute("SELECT username FROM systems")]
        assert "outer_row" in usernames
        assert "inner_attempt_1" not in usernames
        assert "inner_attempt_2" in usernames

    def test_transaction_validates_isolation_level_and_rolls_back_on_base_exception(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """Non-string isolation_level raises SCGOValidationError; BaseException rolls back."""
        with _setup_test_db(
            tmp_path, "base_exc.db", pt2_atoms, initial_candidate=None
        ) as (_da, db_path):
            pass

        with get_connection(db_path) as db:
            with (
                pytest.raises(SCGOValidationError, match="Invalid isolation level"),
                database_transaction(db, isolation_level=123),  # type: ignore[arg-type]
            ):
                pass

            with (
                pytest.raises(KeyboardInterrupt),
                database_transaction(db) as conn,
            ):
                conn.execute(
                    "INSERT INTO systems (username, numbers, positions, cell) "
                    "VALUES ('kb_int', '[78,78]', '[[0,0,0],[2.5,0,0]]', "
                    "'[[10,0,0],[0,10,0],[0,0,10]]')"
                )
                raise KeyboardInterrupt

        with contextlib.closing(sqlite3.connect(str(db_path))) as raw:
            usernames = {row[0] for row in raw.execute("SELECT username FROM systems")}
        assert "kb_int" not in usernames

    def test_transaction_savepoint_and_atomicity_survive_over_5000_steps(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """ASE's commit_frequency auto-commit is suppressed inside database_transaction."""
        with _setup_test_db(
            tmp_path, "sp5000.db", pt2_atoms, initial_candidate=None
        ) as (_da, db_path):
            pass

        insert_sql = (
            "INSERT INTO systems (username, numbers, positions, cell) "
            "VALUES (?, '[78,78]', '[[0,0,0],[2.5,0,0]]', "
            "'[[10,0,0],[0,10,0],[0,0,10]]')"
        )

        # 1. Nested SAVEPOINT survives crossing commit_frequency (both small and default 5000).
        with (
            get_connection(db_path) as db,
            db.c.managed_connection() as conn,
        ):
            conn.execute(insert_sql, ("outer_keep",))
            if not conn.in_transaction:
                conn.execute("BEGIN")
            assert conn.in_transaction

            with database_transaction(db) as sp_conn:
                sp_conn.execute(insert_sql, ("sp_committed",))
                db.c.change_count = 4998
                for _ in range(5):
                    with db.c.managed_connection():
                        pass

            assert db.c.change_count >= 5003
            assert conn.in_transaction

            with (
                pytest.raises(RuntimeError, match="abort_after_5000"),
                database_transaction(db) as sp_fail_conn,
            ):
                sp_fail_conn.execute(insert_sql, ("sp_rolled_back",))
                for _ in range(10):
                    with db.c.managed_connection(commit_frequency=5):
                        pass
                raise RuntimeError("abort_after_5000")

            assert conn.in_transaction
            conn.commit()

        # 2. Top-level database_transaction rolls back atomically across commit_frequency.
        with (
            pytest.raises(RuntimeError, match="top_tx_abort"),
            get_connection(db_path) as db,
            database_transaction(db) as tx_conn,
        ):
            tx_conn.execute(insert_sql, ("top_tx_rolled_back",))
            for _ in range(10):
                with db.c.managed_connection(commit_frequency=5):
                    pass
            raise RuntimeError("top_tx_abort")

        with contextlib.closing(sqlite3.connect(str(db_path))) as raw:
            usernames = {row[0] for row in raw.execute("SELECT username FROM systems")}
        assert "outer_keep" in usernames
        assert "sp_committed" in usernames
        assert "sp_rolled_back" not in usernames
        assert "top_tx_rolled_back" not in usernames


class TestFilesystemSync:
    """Filesystem synchronization utilities."""

    def test_get_connection_retries_on_transient_lock(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """get_connection retries sqlite lock errors when opening."""
        db_path = tmp_path / "test.db"
        db_path.touch()

        attempts = {"n": 0}
        original_dc = conn_mod.DataConnection

        def flaky_data_connection(path: str) -> Any:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise sqlite3.OperationalError("database is locked")
            return original_dc(path)

        monkeypatch.setattr(conn_mod, "DataConnection", flaky_data_connection)
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)

        with get_connection(db_path) as db, db.c.managed_connection() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)

        assert attempts["n"] == 3

    def test_database_retry_skips_non_retryable_operational_error(self) -> None:
        """database_retry must not mask schema or SQL logic failures."""
        attempts = {"n": 0}

        def bad_query() -> None:
            attempts["n"] += 1
            raise sqlite3.OperationalError("no such table: systems")

        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            database_retry(
                bad_query,
                config=RetryConfig(max_retries=5, initial_delay=0.01),
            )

        assert attempts["n"] == 1

    def test_database_retry_retries_transient_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """database_retry retries lock errors that clear on a later attempt."""
        attempts = {"n": 0}

        def flaky_read() -> str:
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)

        result = database_retry(
            flaky_read,
            config=RetryConfig(max_retries=5, initial_delay=0.01),
        )
        assert result == "ok"
        assert attempts["n"] == 3

    def test_database_retry_logs_attempts_and_recovery(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Mid-retry and recovery lines share one message shape at DEBUG."""
        attempts = {"n": 0}

        def flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        with caplog.at_level(logging.DEBUG, logger="scgo.database.sync"):
            assert (
                database_retry(
                    flaky,
                    config=RetryConfig(max_retries=3, initial_delay=0.01),
                    operation_name="unit_op",
                )
                == "ok"
            )
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "unit_op: attempt 1/3 failed" in m and "retrying in" in m for m in messages
        )
        assert any("unit_op: recovered after 1 retries" in m for m in messages)

    def test_retry_transaction_uses_database_retry_logging(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """retry_transaction delegates logging to database_retry (DEBUG, not WARNING)."""
        with _setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None):
            pass

        attempts = {"n": 0}

        def _flaky(_conn: sqlite3.Connection) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        with (
            get_connection(tmp_path / "test.db") as db,
            caplog.at_level(logging.DEBUG, logger="scgo.database.sync"),
        ):
            assert (
                retry_transaction(
                    db,
                    _flaky,
                    config=RetryConfig(max_retries=3, initial_delay=0.01),
                    operation_name="flaky body",
                )
                == "ok"
            )
        assert attempts["n"] == 2
        messages = [r.getMessage() for r in caplog.records]
        assert any("flaky body: attempt 1/3 failed" in m for m in messages)
        assert any("flaky body: recovered after 1 retries" in m for m in messages)
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_database_retry_oserror_exception_types(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        attempts: list[int] = []

        def flaky_operation() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise OSError(errno.EAGAIN, "Transient error")
            return "success"

        result = database_retry(
            flaky_operation,
            config=RetryConfig(max_retries=5, initial_delay=0.01),
            exception_types=(OSError,),
        )
        assert result == "success"
        assert len(attempts) == 3

    def test_database_retry_does_not_retry_oserror_without_errno(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bare OSError with errno=None is treated as permanent and not retried."""
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        attempts = {"n": 0}

        def _fail() -> None:
            attempts["n"] += 1
            raise OSError("permanent")

        with pytest.raises(OSError, match="permanent"):
            database_retry(
                _fail,
                config=RetryConfig(max_retries=4, initial_delay=0.01),
                exception_types=(OSError,),
            )
        assert attempts["n"] == 1

    def test_database_retry_exhaustion(self) -> None:
        """Retryable OperationalError exhausts retry budget and re-raises."""
        attempts = 0

        def _always_locked() -> None:
            nonlocal attempts
            attempts += 1
            raise sqlite3.OperationalError("database is locked")

        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            database_retry(
                _always_locked,
                config=RetryConfig(
                    max_retries=3, initial_delay=0.0, backoff_factor=1.0
                ),
                operation_name="test_exhaust",
            )
        assert attempts == 3

    @pytest.mark.parametrize(
        "exc",
        [
            FileNotFoundError(errno.ENOENT, "no such file"),
            PermissionError(errno.EACCES, "permission denied"),
            IsADirectoryError(errno.EISDIR, "is a directory"),
        ],
    )
    def test_database_retry_skips_permanent_os_errors(
        self, monkeypatch: pytest.MonkeyPatch, exc: OSError
    ) -> None:
        """Permanent filesystem errors must not be retried."""
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        attempts = {"n": 0}

        def _fail() -> None:
            attempts["n"] += 1
            raise exc

        with pytest.raises(type(exc)):
            database_retry(_fail, config=RetryConfig(max_retries=4, initial_delay=0.01))
        assert attempts["n"] == 1

    def test_database_retry_retries_transient_errno_and_busy_and_applies_jitter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Transient errnos and 'busy' sqlite errors retry; get_delay applies jitter."""
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        attempts = {"n": 0}

        def _flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise OSError(errno.EAGAIN, "resource temporarily unavailable")
            if attempts["n"] == 2:
                raise sqlite3.OperationalError("database table is busy")
            return "ok"

        cfg = RetryConfig(max_retries=4, initial_delay=1.0, max_delay=2.0)
        assert database_retry(_flaky, config=cfg) == "ok"
        assert attempts["n"] == 3

        for attempt in range(4):
            cap = min(cfg.initial_delay * (cfg.backoff_factor**attempt), cfg.max_delay)
            delays = [cfg.get_delay(attempt) for _ in range(25)]
            assert all(0.5 * cap <= d <= cap for d in delays)


class TestDiscovery:
    """Database discovery."""

    def test_discovery_find_databases(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run_20260204_120000"
        run_dir.mkdir(parents=True)

        atoms = Atoms("Pt3")
        da = setup_database(run_dir, "ga_go.db", atoms, initial_candidate=atoms)
        close_data_connection(da)
        del da

        db_files = discover_db_files(
            tmp_path,
            merge_registry=True,
            require_scgo=True,
            nested_under_run=True,
        )

        assert [p.resolve() for p in db_files] == [(run_dir / "ga_go.db").resolve()]

    def test_discovery_filter_by_run(self, tmp_path: Path) -> None:
        for run_num in range(2):
            run_dir = tmp_path / f"run_2026020{run_num}_120000"
            run_dir.mkdir(parents=True)

            atoms = Atoms("Pt3")
            da = setup_database(run_dir, "ga_go.db", atoms, initial_candidate=atoms)
            close_data_connection(da)
        del da

        db_files = discover_db_files(
            tmp_path,
            run_id="run_20260200_120000",
            merge_registry=True,
            require_scgo=True,
            nested_under_run=True,
        )

        assert [p.resolve() for p in db_files] == [
            (tmp_path / "run_20260200_120000" / "ga_go.db").resolve()
        ]

    def test_find_databases_uncached(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run_20260204_120000"
        run_dir.mkdir(parents=True)

        atoms = Atoms("Pt3")
        with _setup_test_db(run_dir, "ga_go.db", atoms, initial_candidate=atoms) as (
            _da,
            _db_path,
        ):
            pass

        db_files = discover_db_files(
            tmp_path,
            db_filename="*.db",
            merge_registry=True,
            require_scgo=True,
            nested_under_run=True,
        )
        assert [p.resolve() for p in db_files] == [(run_dir / "ga_go.db").resolve()]

    def test_empty_result_is_not_cached(self, tmp_path: Path) -> None:
        """Discovery must see DBs written after an earlier miss or hit.

        GO may query before any DB exists, then write one; or load prior DBs
        then write the current run. Same-process TS reload must see all of them.
        """
        atoms = Atoms("Pt3")

        def _discover() -> list[Path]:
            return discover_db_files(
                tmp_path,
                merge_registry=True,
                require_scgo=True,
                nested_under_run=True,
            )

        assert _discover() == []

        run1 = tmp_path / "run_20260204_120000"
        run1.mkdir(parents=True)
        da = setup_database(run1, "ga_go.db", atoms, initial_candidate=atoms)
        close_data_connection(da)
        del da

        assert len(_discover()) == 1
        assert len(list_discovered_db_paths_with_run(tmp_path)) == 1

        run2 = tmp_path / "run_20260204_130000"
        run2.mkdir(parents=True)
        da2 = setup_database(run2, "ga_go.db", atoms, initial_candidate=atoms)
        close_data_connection(da2)
        del da2

        found = _discover()
        assert len(found) == 2
        assert {Path(str(p)).parent.name for p in found} == {
            "run_20260204_120000",
            "run_20260204_130000",
        }
        assert len(list_discovered_db_paths_with_run(tmp_path)) == 2


class TestRobustness:
    """Robustness, concurrency, and retry behavior."""

    def test_database_retry_propagates_permanent_os_errors_immediately(self) -> None:
        """Permanent FileNotFoundError/PermissionError do not retry under HPC_DATABASE_EXCEPTIONS."""
        attempts = 0

        def _missing_file() -> None:
            nonlocal attempts
            attempts += 1
            raise FileNotFoundError("no such database directory")

        with pytest.raises(FileNotFoundError):
            database_retry(
                _missing_file,
                config=RetryConfig(max_retries=5, initial_delay=0.001, max_delay=0.005),
                exception_types=HPC_DATABASE_EXCEPTIONS,
                operation_name="open_missing_db",
            )
        assert attempts == 1

    def test_context_manager_exception_cleanup(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        with _setup_test_db(
            tmp_path, "test.db", pt2_atoms, initial_candidate=pt2_atoms
        ) as (_da, _db_path):
            pass

        with (
            pytest.raises(KeyError, match="Test exception"),
            get_connection(tmp_path / "test.db") as db,
        ):
            _ = db.get_all_relaxed_candidates()
            raise KeyError("Test exception")

        with get_connection(tmp_path / "test.db") as db:
            assert db.get_all_relaxed_candidates() == []
            assert db.get_number_of_unrelaxed_candidates() == 1

    @pytest.mark.slow
    def test_no_file_handle_leak_many_connections(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        initial_fd_count = _count_open_files()
        if initial_fd_count < 0:
            pytest.skip("Cannot count file descriptors on this system")

        for i in range(25):
            with _setup_test_db(
                tmp_path,
                f"test_{i}.db",
                pt2_atoms,
                initial_candidate=pt2_atoms,
            ) as (_da, _db_path):
                pass
            with get_connection(tmp_path / f"test_{i}.db") as db:
                _ = db.get_all_relaxed_candidates()

        gc.collect()

        final_fd_count = _count_open_files()
        fd_increase = final_fd_count - initial_fd_count
        assert fd_increase < 5

    @pytest.mark.slow
    def test_add_ts_to_database_no_file_handle_leak(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        from scgo.ts_search.ts_network import add_ts_to_database
        from tests.helpers import mark_test_minima_as_final

        with _setup_test_db(
            tmp_path,
            "ts_leak.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
        ) as (_da, db_path):
            pass

        mark_test_minima_as_final(db_path)

        initial_fd_count = _count_open_files()
        if initial_fd_count < 0:
            pytest.skip("Cannot count file descriptors on this system")

        ts = pt2_atoms.copy()
        ts.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5

        for i in range(25):
            assert add_ts_to_database(
                ts_structure=ts,
                ts_energy=0.5,
                minima_idx_1=0,
                minima_idx_2=1,
                db_file=str(db_path),
                pair_id=f"{i}_1",
                barrier_height=0.1,
            )

        gc.collect()

        fd_increase = _count_open_files() - initial_fd_count
        assert fd_increase < 5

    @pytest.mark.slow
    @pytest.mark.xdist_group(name="no_nested_pool")
    def test_concurrent_write_stress(self, tmp_path: Path, pt2_atoms: Atoms) -> None:
        """Two processes append GA-sized batches using production retry settings."""
        with _setup_test_db(
            tmp_path,
            "concurrent.db",
            pt2_atoms,
            initial_candidate=None,
            enable_wal_mode=True,
        ) as (_da, db_file):
            pass

        n_workers = _CONCURRENT_STRESS_WORKERS
        batch_size = _CONCURRENT_STRESS_BATCH_SIZE

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(_write_to_database, (str(db_file), batch_size, wid))
                for wid in range(n_workers)
            ]

            results = [future.result() for future in as_completed(futures)]

        assert all(r[0] for r in results), f"Worker failures: {results}"

        with get_connection(db_file) as da:
            n_relaxed = len(list(iter_relaxed_structures(da, db_file)))
        assert n_relaxed == n_workers * batch_size

    def test_setup_database_wal_mode(self, tmp_path: Path, pt2_atoms: Atoms) -> None:
        with _setup_test_db(
            tmp_path,
            "test.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            enable_wal_mode=True,
        ) as (_da, _db_path):
            pass

        with contextlib.closing(sqlite3.connect(str(tmp_path / "test.db"))) as conn:
            cur = conn.execute("PRAGMA journal_mode;")
            mode = cur.fetchone()[0]
            cur.close()

        assert mode.lower() == "wal"

    def test_open_data_connection_for_setup_applies_pragmas_then_closes(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        from ase.db import connect as ase_db_connect
        from ase_ga.data import DataConnection

        from scgo.database.connection import (
            _apply_scgo_sqlite_settings,
            open_data_connection_for_setup,
        )

        db_path = tmp_path / "setup_pragmas.db"
        with ase_db_connect(str(db_path)) as prep_db:
            prep_db.write(pt2_atoms, simulation_cell=True)

        # Direct helper path: PRAGMAs are visible on a live connection.
        da_live = DataConnection(str(db_path))
        _apply_scgo_sqlite_settings(
            da_live,
            busy_timeout=99999,
            cache_size_mb=128,
            wal_mode=False,
            close_after=False,
        )
        try:
            conn = da_live.c.connection
            assert conn is not None
            assert conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 99999
            assert conn.execute("PRAGMA cache_size;").fetchone()[0] == -(128 * 1024)
        finally:
            close_data_connection(da_live)

        # Setup opener must leave the ASE backend closed for later ``with da.c:``.
        da = open_data_connection_for_setup(
            db_path, busy_timeout=99999, cache_size_mb=128, wal_mode=False
        )
        try:
            assert da.c.connection is None
        finally:
            close_data_connection(da)

    def test_setup_database_reuse_keeps_single_simulation_cell(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """Resume (remove_existing=False) must not write a second template row."""
        from ase.db import connect as ase_db_connect

        da = setup_database(
            tmp_path,
            "reuse.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            remove_existing=True,
        )
        close_data_connection(da)

        da2 = setup_database(
            tmp_path,
            "reuse.db",
            pt2_atoms,
            remove_existing=False,
        )
        close_data_connection(da2)

        db_file = tmp_path / "reuse.db"
        with ase_db_connect(str(db_file)) as db:
            assert len(list(db.select(simulation_cell=True))) == 1

        other = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        with pytest.raises(SCGOValidationError, match="stoichiometry"):
            setup_database(
                tmp_path,
                "reuse.db",
                other,
                remove_existing=False,
            )

    def test_setup_database_remove_existing_failure_raises(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Failed clean delete must raise DatabaseSetupError, not reopen stale DB."""
        da = setup_database(
            tmp_path,
            "locked.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            remove_existing=True,
        )
        close_data_connection(da)

        def _boom(_path: Any) -> None:
            raise OSError("simulated delete failure")

        monkeypatch.setattr(os, "remove", _boom)
        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)
        with pytest.raises(DatabaseSetupError, match="Failed to remove database"):
            setup_database(
                tmp_path,
                "locked.db",
                pt2_atoms,
                remove_existing=True,
            )

    @pytest.mark.parametrize(
        "bad_name", ["../escape.db", "sub/a.db", r"sub\a.db", ".."]
    )
    def test_setup_database_rejects_path_traversal_filename(
        self, tmp_path: Path, pt2_atoms: Atoms, bad_name: str
    ) -> None:
        with pytest.raises(SCGOValidationError, match="Invalid db_filename"):
            setup_database(tmp_path, bad_name, pt2_atoms)

    def test_setup_database_validates_initial_candidate_stoichiometry(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        wrong_candidate = Atoms("Au2", positions=[[0, 0, 0], [2.5, 0, 0]])
        with pytest.raises(SCGOValidationError, match="initial_candidate composition"):
            setup_database(
                tmp_path,
                "bad_init.db",
                pt2_atoms,
                initial_candidate=wrong_candidate,
            )

    def test_setup_database_aux_file_cleanup_ordering(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Do not delete aux files on reuse; delete aux files AFTER db_file on recreate."""
        da = setup_database(
            tmp_path,
            "aux.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            remove_existing=True,
            enable_wal_mode=True,
        )
        close_data_connection(da)

        db_file = tmp_path / "aux.db"
        wal_file = tmp_path / "aux.db-wal"
        shm_file = tmp_path / "aux.db-shm"
        wal_file.write_bytes(b"simulated-wal")
        shm_file.write_bytes(b"simulated-shm")

        removed: list[str] = []
        real_remove = os.remove

        def _tracking_remove(path: Any, *args: Any, **kwargs: Any) -> None:
            removed.append(str(path))
            real_remove(path, *args, **kwargs)

        monkeypatch.setattr(os, "remove", _tracking_remove)

        # Reusing an existing DB must NOT call os.remove on sidecars even if remove_aux_files=True.
        da_reused = setup_database(
            tmp_path,
            "aux.db",
            pt2_atoms,
            remove_existing=False,
            remove_aux_files=True,
            enable_wal_mode=True,
        )
        close_data_connection(da_reused)
        assert removed == []

        # Recreating with remove_existing=True MUST delete db_file FIRST, then sidecars.
        wal_file.write_bytes(b"simulated-wal")
        shm_file.write_bytes(b"simulated-shm")
        da_recreated = setup_database(
            tmp_path,
            "aux.db",
            pt2_atoms,
            remove_existing=True,
            remove_aux_files=False,
        )
        close_data_connection(da_recreated)
        assert str(db_file.resolve()) in removed
        assert str(wal_file.resolve()) in removed
        assert removed.index(str(db_file.resolve())) < removed.index(
            str(wal_file.resolve())
        )
        assert not wal_file.exists()
        assert not shm_file.exists()


class TestDatabaseStreaming:
    """Test streaming iterators."""

    def test_iter_relaxed_structures(
        self, tmp_path: Path, rng: np.random.Generator
    ) -> None:
        """Test iterating over relaxed structures from database."""
        db_file = tmp_path / "test.db"
        atoms = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])
        da = setup_database(tmp_path, "test.db", atoms, initial_candidate=atoms)

        for i in range(10):
            a = atoms.copy()
            a.positions += rng.random((3, 3)) * 0.1

            set_tags(a, raw_score=-30.0 - i)
            a.info["data"] = {"tag": f"test_{i}"}
            da.add_relaxed_step(a)

        close_data_connection(da)
        del da

        count = 0
        with get_connection(db_file) as conn_da:
            for energy, atoms_obj in iter_relaxed_structures(conn_da, db_file):
                assert isinstance(energy, float)
                assert isinstance(atoms_obj, Atoms)
                count += 1

        assert count == 10

    def test_iter_relaxed_structures_chunked(
        self,
        tmp_path: Path,
        rng: np.random.Generator,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ensure streaming honors chunk_size and does not call get_all_relaxed_candidates."""
        db_file = tmp_path / "test.db"
        atoms = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])
        da = setup_database(tmp_path, "test.db", atoms, initial_candidate=atoms)

        for i in range(10):
            a = atoms.copy()
            a.positions += rng.random((3, 3)) * 0.1
            a.info["key_value_pairs"] = {"raw_score": -30.0 - i}
            a.info["data"] = {"tag": f"test_{i}"}
            da.add_relaxed_step(a)

        close_data_connection(da)
        del da

        # Prevent accidental use of the in-memory loader
        from ase_ga.data import DataConnection

        def _fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(
                "get_all_relaxed_candidates must not be called during streaming"
            )

        monkeypatch.setattr(DataConnection, "get_all_relaxed_candidates", _fail)

        with get_connection(db_file) as conn_da:
            yielded = list(iter_relaxed_structures(conn_da, db_file, chunk_size=3))
        assert len(yielded) == 10
        assert all(isinstance(e, float) for e, _ in yielded)

    def test_iter_relaxed_structures_logs_row_failure_and_continues(
        self,
        tmp_path: Path,
        rng: np.random.Generator,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Row-level failures should be logged and streaming must continue."""
        db_file = tmp_path / "test.db"
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        da = setup_database(tmp_path, "test.db", atoms, initial_candidate=atoms)

        # Add a few relaxed rows
        for i in range(3):
            a = atoms.copy()
            a.positions += rng.random((2, 3)) * 0.1

            set_tags(a, raw_score=-10.0 - i)
            a.info["data"] = {"tag": f"test_{i}"}
            da.add_relaxed_step(a)

        close_data_connection(da)
        del da

        # Make row decoding fail once to simulate a malformed blob row.
        from ase.db.row import AtomsRow

        orig_toatoms = AtomsRow.toatoms
        call = {"n": 0}

        def _maybe_fail(self_row: Any, *args: Any, **kwargs: Any) -> Atoms:
            call["n"] += 1
            if call["n"] == 1:
                raise ValueError("simulated malformed row")
            return orig_toatoms(self_row, *args, **kwargs)

        monkeypatch.setattr(AtomsRow, "toatoms", _maybe_fail)

        caplog.clear()
        with get_connection(db_file) as conn_da:
            items = list(iter_relaxed_structures(conn_da, db_file))

        # Ensure streaming returned remaining rows and skipped the failing one
        assert len(items) == 2
        assert any(
            "Failed to decode atoms id=" in rec.message
            for rec in caplog.records
            if rec.levelname == "WARNING"
        )

    def test_streaming_returns_every_relaxed_row(self, tmp_path: Path) -> None:
        """Every relaxed row is streamed with its energy and systems_row_id tag."""
        n_rows = 5
        db_file = _build_relaxed_db(tmp_path, "stream.db", n_rows)

        yielded, _statements = _stream_with_recording_connection(db_file)

        assert len(yielded) == n_rows
        assert sorted(e for e, _ in yielded) == [10.0 + i for i in range(n_rows)]

        row_ids = []
        for energy, atoms_obj in yielded:
            row_id = get_tag(atoms_obj, "systems_row_id")
            assert isinstance(row_id, int)
            row_ids.append(row_id)
            assert len(atoms_obj) == 2
            assert atoms_obj.get_chemical_symbols() == ["Pt", "Pt"]
            assert get_tag(atoms_obj, "raw_score") == pytest.approx(-energy)
        assert len(set(row_ids)) == n_rows

        with contextlib.closing(sqlite3.connect(db_file)) as raw:
            db_ids = {
                row[0]
                for row in raw.execute(
                    "SELECT id FROM systems "
                    "WHERE json_extract(key_value_pairs, '$.relaxed') = 1"
                )
            }
        assert set(row_ids) == db_ids

    def test_streaming_does_not_issue_bulk_select_star(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Primary query projects ASE columns directly; no ``SELECT *``, ``WHERE id IN``, or N get_atoms."""
        db_file = _build_relaxed_db(tmp_path, "stream_no_bulk.db", 4)
        get_atoms_calls: list[int] = []
        real_get_atoms = DataConnection.get_atoms

        def _counting_get_atoms(self_dc: Any, row_id: int, *a: Any, **k: Any) -> Atoms:
            get_atoms_calls.append(int(row_id))
            return real_get_atoms(self_dc, row_id, *a, **k)

        monkeypatch.setattr(DataConnection, "get_atoms", _counting_get_atoms)

        yielded, statements = _stream_with_recording_connection(db_file)

        assert len(yielded) == 4
        assert not any("SELECT * FROM systems" in s for s in statements)
        assert not any("WHERE ID IN" in s.upper() for s in statements)
        assert any("SELECT systems.id," in s for s in statements)
        assert get_atoms_calls == []

    def test_streaming_survives_failing_projected_query(self, tmp_path: Path) -> None:
        """A failing projected query must fall back to per-id get_atoms cleanly."""
        n_rows = 4
        db_file = _build_relaxed_db(tmp_path, "stream_failure.db", n_rows)

        yielded, _statements = _stream_with_recording_connection(
            db_file, fail_on="systems.positions"
        )

        assert len(yielded) == n_rows
        assert sorted(e for e, _ in yielded) == [10.0 + i for i in range(n_rows)]


class TestRunIdPersistence:
    """Persisting ``run_id`` back into database rows."""

    def test_persisted_run_id_is_queryable_via_ase_select(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``persist=True`` updates ASE key-index tables, skips already-tagged rows, and retries locks."""
        from ase.db import connect as ase_db_connect
        from ase.db.sqlite import SQLite3Database

        from scgo.database.helpers import extract_minima_from_database_file

        monkeypatch.setattr("scgo.database.sync.time.sleep", lambda _: None)

        run_dir = tmp_path / "run_20250101_000000_000000"
        run_dir.mkdir(parents=True)
        n_rows = 3
        db_file = _build_relaxed_db(run_dir, "ga_go.db", n_rows)

        run_id = "run_persist_index"
        update_calls = {"n": 0}
        real_update = SQLite3Database.update

        def _flaky_update(self_db: Any, *args: Any, **kwargs: Any) -> Any:
            update_calls["n"] += 1
            if update_calls["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return real_update(self_db, *args, **kwargs)

        monkeypatch.setattr(SQLite3Database, "update", _flaky_update)

        minima = extract_minima_from_database_file(db_file, run_id, persist=True)
        assert len(minima) == n_rows
        # Attempt 1 failed on first row; attempt 2 updated all 3 rows.
        assert update_calls["n"] == 1 + n_rows

        with ase_db_connect(str(db_file)) as ase_db:
            selected = list(ase_db.select(run_id=run_id))

        assert len(selected) == n_rows
        assert all(row.key_value_pairs.get("run_id") == run_id for row in selected)

        # Second call with same run_id must skip rows already carrying run_id (0 updates).
        update_calls["n"] = 0
        minima2 = extract_minima_from_database_file(db_file, run_id, persist=True)
        assert len(minima2) == n_rows
        assert update_calls["n"] == 0


def test_apply_sqlite_pragmas_refused_wal_skips_synchronous_normal(caplog) -> None:
    """F20: refused WAL logs warning and skips WAL-only synchronous=NORMAL."""
    import logging

    from scgo.database.connection import apply_sqlite_pragmas

    executed: list[str] = []

    class _FakeCursor:
        def __init__(self, row: tuple[object, ...] | None) -> None:
            self._row = row

        def fetchone(self) -> tuple[object, ...] | None:
            return self._row

    class _FakeConn:
        def execute(self, sql: str) -> _FakeCursor:
            executed.append(sql)
            if "journal_mode=WAL" in sql:
                return _FakeCursor(("memory",))
            if "temp_store" in sql:
                raise sqlite3.OperationalError("simulated pragma error")
            return _FakeCursor(None)

    with caplog.at_level(logging.WARNING, logger="scgo.database.connection"):
        apply_sqlite_pragmas(_FakeConn(), wal_mode=True)  # type: ignore[arg-type]

    assert any("PRAGMA journal_mode=WAL;" in s for s in executed)
    assert not any("synchronous=NORMAL" in s for s in executed)
    assert not any("wal_autocheckpoint" in s for s in executed)
    assert any("did not switch to WAL" in r.message for r in caplog.records)
    assert any("simulated pragma error" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (sqlite3.OperationalError("database is locked"), True),
        (sqlite3.OperationalError("database table is locked"), True),
        (sqlite3.OperationalError("SQLITE_BUSY"), True),
        (sqlite3.OperationalError("disk I/O error"), True),
        (sqlite3.OperationalError("attempt to write a readonly database"), False),
        (sqlite3.OperationalError("no such table: systems"), False),
        (sqlite3.IntegrityError("UNIQUE constraint failed"), False),
    ],
)
def test_is_retryable_error_table(exc: Exception, expected: bool) -> None:
    """F21/D9: readonly is permanent (False); locked/busy/disk-I/O are transient."""
    from scgo.database.sync import is_retryable_error

    assert is_retryable_error(exc) is expected


def test_database_transaction_defaults_to_immediate_locking(tmp_path) -> None:
    """F23: database_transaction and retry_transaction default to IMMEDIATE locking."""
    from ase.db import connect as ase_db_connect

    from scgo.database.connection import get_connection

    assert (
        inspect.signature(retry_transaction).parameters["isolation_level"].default
        == "IMMEDIATE"
    )

    db_file = tmp_path / "immediate.db"
    with ase_db_connect(str(db_file)):
        pass

    with get_connection(db_file) as db1, database_transaction(db1) as conn1:
        conn1.execute("CREATE TABLE IF NOT EXISTS t (x INT)")
        # Second connection trying IMMEDIATE while conn1 holds RESERVED lock
        # must hit busy/locked immediately (with busy_timeout=0), proving
        # database_transaction acquired an IMMEDIATE write lock up front.
        conn2 = sqlite3.connect(str(db_file), timeout=0.0, isolation_level=None)
        try:
            conn2.execute("PRAGMA busy_timeout=0")
            with pytest.raises(sqlite3.OperationalError, match="locked|busy"):
                conn2.execute("BEGIN IMMEDIATE")
        finally:
            conn2.close()


def test_stoichiometry_probe_skips_mismatched_and_empty_dbs(tmp_path: Path) -> None:
    """_probe_db_stoichiometry skips mismatched composition and empty DBs cleanly."""
    from scgo.database.helpers import load_reference_structures

    run_mismatch = tmp_path / "run_001"
    run_empty = tmp_path / "run_002"
    run_mismatch.mkdir()
    run_empty.mkdir()

    cu2 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da1 = setup_database(run_mismatch, "ga_go.db", cu2, initial_candidate=cu2)
    row = cu2.copy()
    row.info["data"] = {}
    set_tags(row, relaxed=True, final_unique_minimum=True, raw_score=3.0)
    da1.add_relaxed_step(row)
    close_data_connection(da1)

    da2 = setup_database(run_empty, "ga_go.db", cu2, initial_candidate=cu2)
    close_data_connection(da2)

    refs = load_reference_structures(
        "run_*/*.db",
        composition=["Pt", "Pt"],
        max_structures=5,
        base_dir=tmp_path,
    )
    assert refs == []


def test_db_exit_cleanup_on_retry_and_close_commit_error_propagation(
    tmp_path: Path,
) -> None:
    """Failed ASE __exit__ clears backend.connection for retry; close propagates commit errors."""
    base = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    da = setup_database(tmp_path, "retry_exit.db", base, initial_candidate=base)
    close_data_connection(da)
    attempts = {"n": 0}

    def _op() -> str:
        with da.c:
            attempts["n"] += 1
            if attempts["n"] == 1:
                real_conn = da.c.connection

                class _FlakyExitConn:
                    def commit(self) -> None:
                        raise sqlite3.OperationalError("database is locked")

                    def rollback(self) -> None:
                        if real_conn is not None:
                            real_conn.rollback()

                    def close(self) -> None:
                        if real_conn is not None:
                            real_conn.close()

                da.c.connection = _FlakyExitConn()
            return "ok"

    assert (
        database_retry(
            _op,
            config=RetryConfig(max_retries=2, initial_delay=0.001, max_delay=0.005),
            operation_name="test_retry_exit",
        )
        == "ok"
    )
    assert attempts["n"] == 2
    assert da.c.connection is None

    da2 = setup_database(tmp_path, "commit_err.db", base, initial_candidate=base)

    class _BadCommitConn:
        def commit(self) -> None:
            raise sqlite3.DatabaseError("disk full")

        def rollback(self) -> None:
            pass

        def close(self) -> None:
            pass

    real_conn = da2.c.connection
    da2.c.connection = _BadCommitConn()
    with pytest.raises(sqlite3.DatabaseError, match="disk full"):
        close_data_connection(da2, rollback=False)
    assert da2.c.connection is None
    if real_conn is not None:
        real_conn.close()


def test_decoupled_run_id_backfill_keeps_extracted_data_on_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lock error during run_id backfill still returns extracted minima with run_id tagged."""
    import scgo.database.helpers as db_helpers
    from scgo.database.helpers import extract_minima_from_database_file

    a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    run_dir = tmp_path / "run_002"
    run_dir.mkdir()
    da = setup_database(run_dir, "ga_go.db", a, initial_candidate=a, run_id="run_002")
    row_a = a.copy()
    row_a.info["data"] = {}
    set_tags(row_a, relaxed=True, final_unique_minimum=True, raw_score=5.0)
    da.add_relaxed_step(row_a)
    close_data_connection(da)

    monkeypatch.setattr(
        db_helpers,
        "database_transaction",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            sqlite3.OperationalError("database is locked")
        ),
    )
    extracted = extract_minima_from_database_file(
        run_dir / "ga_go.db", "run_new", require_final=True, persist=True
    )
    assert len(extracted) == 1
    assert get_tag(extracted[0][1], "run_id") == "run_new"


def test_database_transaction_ephemeral_connection_nested_and_rollback(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    with _setup_test_db(
        tmp_path, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms
    ) as (da, _):
        assert getattr(da.c, "connection", None) is None
        cand = pt2_atoms.copy()
        cand.info["data"] = {}
        set_tags(cand, raw_score=-1.0)
        da.add_unrelaxed_candidate(cand, description="mutation: init")
        da.add_relaxed_step(cand)
        row_id = next(da.c.select(relaxed=1)).id

        with database_transaction(da):
            da.c.update(row_id, outer_marker="kept")
            with (
                pytest.raises(RuntimeError, match="abort savepoint"),
                database_transaction(da),
            ):
                da.c.update(row_id, inner_marker="rolled_back")
                raise RuntimeError("abort savepoint")

        assert getattr(da.c, "connection", None) is None
        row = da.c.get(row_id)
        assert row.get("outer_marker") == "kept"
        assert row.get("inner_marker") is None


def test_load_reference_structures_does_not_break_early_on_null_raw_score(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    run_dir = tmp_path / "run_20260101_000000"
    run_dir.mkdir(parents=True)
    with _setup_test_db(
        run_dir, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms
    ) as (da, _):
        # Insert a relaxed final-minimum row with raw_score=None (sorts first in
        # SQLite ASC) followed by a valid scored final-minimum row.
        null_row = pt2_atoms.copy()
        null_row.info["data"] = {}
        null_row.info["key_value_pairs"] = {}
        da.c.write(null_row, relaxed=1, final_unique_minimum=True, gaid=100)

        scored = pt2_atoms.copy()
        scored.info["data"] = {}
        set_tags(scored, raw_score=-2.5, final_unique_minimum=True)
        da.add_unrelaxed_candidate(scored, description="mutation: init")
        da.add_relaxed_step(scored)

    with SCGODatabaseManager(base_dir=str(tmp_path), enable_caching=False) as mgr:
        refs = mgr.load_reference_structures(
            db_glob_pattern="run_*/ga_go.db",
            composition=["Pt", "Pt"],
            max_structures=1,
        )
    assert len(refs) == 1
