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
    close_data_connection,
    database_retry,
    database_transaction,
    get_connection,
    setup_database,
)
from scgo.database.constants import DEFAULT_SQLITE_WAL_AUTOCHECKPOINT
from scgo.database.discovery import (
    discover_db_files,
    list_discovered_db_paths_with_run,
)
from scgo.database.helpers import SCGODataConnection
from scgo.database.streaming import (
    iter_relaxed_structures,
)
from scgo.database.sync import HPC_DATABASE_EXCEPTIONS, retry_transaction
from scgo.exceptions import DatabaseSetupError, SCGOValidationError
from scgo.metadata.atoms import (
    get_tag,
    set_tags,
)
from tests.database.conftest import insert_dummy_system, setup_test_db
from tests.helpers import assert_run_id_persisted, create_test_atoms, write_minima_db


def _register_unrelaxed(
    da: Any, atoms: Atoms, *, description: str = "test:insert"
) -> None:
    atoms.info.setdefault("key_value_pairs", {})
    atoms.info.setdefault("data", {})
    da.add_unrelaxed_candidate(atoms, description=description)


def _build_relaxed_db(tmp_path: Path, filename: str, n_rows: int) -> Path:
    """Create an SCGO db with ``n_rows`` relaxed final minima (energies 10+i)."""
    entries = [
        (
            Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5 + 0.05 * i, 0.0, 0.0]]),
            10.0 + i,
        )
        for i in range(n_rows)
    ]
    return write_minima_db(tmp_path / filename, entries)


class _RecordingConnection:
    """Proxy around a live sqlite3 connection that records ``execute`` calls."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self.statements: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        self.statements.append(sql)
        return self._real.execute(sql, *args, **kwargs)


def _stream_with_recording_connection(
    db_file: Path, *, chunk_size: int = 2
) -> tuple[list[tuple[float, Atoms]], list[str]]:
    """Stream ``db_file`` while recording SQL issued on the streaming connection."""
    proxies: list[_RecordingConnection] = []

    with get_connection(db_file) as da:
        real_managed = da.c.managed_connection

        @contextmanager
        def _managed(commit_frequency: int = 5000) -> Iterator[_RecordingConnection]:
            with real_managed(commit_frequency) as real:
                proxy = _RecordingConnection(real)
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


def _write_to_database(args: tuple[str, int, int]) -> tuple[int, int]:
    """Helper function for multiprocess database writing; returns (rows_written, worker_id)."""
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

    written = 0
    for atoms in atoms_list:
        with get_connection(db_path, wal_mode=True) as da:
            # Use IMMEDIATE transactions (matching production GA/BH writes) so
            # SQLite honors busy_timeout instead of immediately failing a
            # deferred read->write upgrade under WAL contention.
            def _write_pair(_conn: Any, a: Atoms = atoms) -> None:
                da.add_unrelaxed_candidate(
                    a, description=f"concurrent_stress:w{worker_id}"
                )
                da.add_relaxed_step(a)

            retry_transaction(
                da,
                _write_pair,
                config=_STRESS_WRITE_RETRY,
                operation_name=f"concurrent_stress_write:w{worker_id}",
            )
            written += 1
    return written, worker_id


class TestDatabaseSetupAndFlow:
    """Core database setup and integration workflows."""

    def test_setup_database_schema(self, tmp_path: Path, pt3_atoms: Atoms) -> None:
        """setup_database creates a valid SQLite database schema."""
        with setup_test_db(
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
        with setup_test_db(tmp_path, "test.db", pt3_atoms, initial_candidate=None) as (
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
        with setup_test_db(tmp_path, "test.db", template, initial_candidate=None) as (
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
        with setup_test_db(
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

        with setup_test_db(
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
        with setup_test_db(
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

        with setup_test_db(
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
                insert_dummy_system(conn, "inside_except")

        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            usernames = {row[0] for row in conn.execute("SELECT username FROM systems")}
        assert "inside_except" in usernames

    def test_get_connection_preserves_wal_mode_on_read_and_validates_pragmas(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """Default wal_mode=None preserves WAL and applies WAL-tuned PRAGMAs; invalid args fail."""
        with setup_test_db(
            tmp_path,
            "wal_preserve.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            enable_wal_mode=True,
        ) as (_da, db_path):
            pass

        # Default opener (wal_mode=None) preserves WAL and enables synchronous=NORMAL + autocheckpoint.
        with get_connection(db_path) as db, db.c.managed_connection() as conn:
            assert conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
            assert conn.execute("PRAGMA synchronous;").fetchone()[0] == 1
            assert (
                conn.execute("PRAGMA wal_autocheckpoint;").fetchone()[0]
                == DEFAULT_SQLITE_WAL_AUTOCHECKPOINT
            )
            assert conn_mod.apply_sqlite_pragmas(conn, wal_mode=None) is True

        # Explicit wal_mode=False switches journal_mode to DELETE; wal_mode=None returns False on DELETE.
        with (
            get_connection(db_path, wal_mode=False) as db,
            db.c.managed_connection() as conn,
        ):
            assert (
                conn.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "delete"
            )
            assert conn_mod.apply_sqlite_pragmas(conn, wal_mode=None) is False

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
        with setup_test_db(tmp_path, "rb.db", pt2_atoms, initial_candidate=None) as (
            _da,
            db_path,
        ):
            pass

        with (
            pytest.raises(RuntimeError, match="abort_get_conn"),
            get_connection(db_path) as db,
        ):
            insert_dummy_system(db.c.connection, "should_rollback_gc")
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
            insert_dummy_system(scgo_da._da.c.connection, "should_rollback_scgo")
            raise RuntimeError("abort_scgo_dc")

        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            usernames = {row[0] for row in conn.execute("SELECT username FROM systems")}
        assert "should_rollback_gc" not in usernames
        assert "should_rollback_scgo" not in usernames
        with get_connection(db_path) as check_db:
            assert check_db.get_all_relaxed_candidates() == []
            assert check_db.get_number_of_unrelaxed_candidates() == 0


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
        with setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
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
                insert_dummy_system(conn)
                raise SCGOValidationError("Test error")
        else:
            with (
                get_connection(tmp_path / "test.db") as db,
                database_transaction(db) as conn,
            ):
                insert_dummy_system(conn)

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
        with setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        with (
            get_connection(tmp_path / "test.db") as db,
            db.c.managed_connection() as conn,
        ):
            initial = conn.execute("SELECT COUNT(*) FROM systems").fetchone()[0]

            # Mimic a pending ASE write: the connection is already in a transaction.
            insert_dummy_system(conn, "outer")
            if not conn.in_transaction:
                conn.execute("BEGIN")
            assert conn.in_transaction

            with database_transaction(db) as inner_conn:
                assert inner_conn is conn
                insert_dummy_system(inner_conn, "inner")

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
        with setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        config = RetryConfig(max_retries=3, initial_delay=0.1)

        with get_connection(tmp_path / "test.db") as db:
            retry_transaction(
                db,
                insert_dummy_system,
                config=config,
                operation_name="transaction (test)",
            )

        with contextlib.closing(sqlite3.connect(str(tmp_path / "test.db"))) as conn:
            inserted_count = conn.execute(
                "SELECT COUNT(*) FROM systems WHERE username = 'test'"
            ).fetchone()[0]
        assert inserted_count == 1

    @pytest.mark.usefixtures("no_retry_sleep")
    def test_retry_transaction_retries_body_operational_error(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
    ) -> None:
        """Body-raised retryable errors must retry (callable API, not yield CM)."""
        with setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None) as (
            _da,
            _db_path,
        ):
            pass

        attempts = {"n": 0}

        def _flaky(conn: sqlite3.Connection) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            insert_dummy_system(conn, "retry")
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

    @pytest.mark.usefixtures("no_retry_sleep")
    def test_retry_transaction_savepoint_prevents_duplicate_writes_in_open_tx(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
    ) -> None:
        """Nested SAVEPOINT rolls back failed attempt writes without aborting outer tx."""
        with setup_test_db(
            tmp_path, "savepoint.db", pt2_atoms, initial_candidate=None
        ) as (_da, db_path):
            pass

        attempts = {"n": 0}

        def _flaky_inner(conn: sqlite3.Connection) -> str:
            attempts["n"] += 1
            insert_dummy_system(conn, f"inner_attempt_{attempts['n']}")
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return "done"

        with (
            get_connection(db_path) as db,
            db.c.managed_connection() as conn,
        ):
            insert_dummy_system(conn, "outer_row")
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
        with setup_test_db(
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
                insert_dummy_system(conn, "kb_int")
                raise KeyboardInterrupt

        with contextlib.closing(sqlite3.connect(str(db_path))) as raw:
            usernames = {row[0] for row in raw.execute("SELECT username FROM systems")}
        assert "kb_int" not in usernames

    def test_transaction_savepoint_and_atomicity_survive_over_5000_steps(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        """ASE's commit_frequency auto-commit is suppressed inside database_transaction."""
        with setup_test_db(
            tmp_path, "sp5000.db", pt2_atoms, initial_candidate=None
        ) as (_da, db_path):
            pass

        # 1. Nested SAVEPOINT survives crossing commit_frequency (both small and default 5000).
        with (
            get_connection(db_path) as db,
            db.c.managed_connection() as conn,
        ):
            insert_dummy_system(conn, "outer_keep")
            if not conn.in_transaction:
                conn.execute("BEGIN")
            assert conn.in_transaction

            with database_transaction(db) as sp_conn:
                insert_dummy_system(sp_conn, "sp_committed")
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
                insert_dummy_system(sp_fail_conn, "sp_rolled_back")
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
            insert_dummy_system(tx_conn, "top_tx_rolled_back")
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

    @pytest.mark.usefixtures("no_retry_sleep")
    def test_get_connection_retries_on_transient_lock(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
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

        with get_connection(db_path) as db, db.c.managed_connection() as conn:
            assert conn.execute("SELECT 1").fetchone() == (1,)

        assert attempts["n"] == 3

    @pytest.mark.parametrize(
        ("exc", "exc_types_list"),
        [
            pytest.param(
                sqlite3.OperationalError("no such table: systems"),
                (None,),
                id="non_retryable_sql",
            ),
            pytest.param(
                OSError("permanent"),
                ((OSError,),),
                id="bare_oserror_no_errno",
            ),
            pytest.param(
                FileNotFoundError(errno.ENOENT, "no such file"),
                (None, HPC_DATABASE_EXCEPTIONS),
                id="file_not_found",
            ),
            pytest.param(
                PermissionError(errno.EACCES, "permission denied"),
                (None, HPC_DATABASE_EXCEPTIONS),
                id="permission_denied",
            ),
            pytest.param(
                IsADirectoryError(errno.EISDIR, "is a directory"),
                (None, HPC_DATABASE_EXCEPTIONS),
                id="is_a_directory",
            ),
        ],
    )
    @pytest.mark.usefixtures("no_retry_sleep")
    def test_database_retry_skips_permanent_errors(
        self,
        exc: Exception,
        exc_types_list: tuple[Any, ...],
    ) -> None:
        """Permanent SQL and filesystem errors fail immediately without retrying."""
        import re

        for exc_types in exc_types_list:
            attempts = {"n": 0}

            def _fail(counter: dict[str, int] = attempts) -> None:
                counter["n"] += 1
                raise exc

            with pytest.raises(type(exc), match=re.escape(str(exc))):
                database_retry(
                    _fail,
                    config=RetryConfig(max_retries=4, initial_delay=0.01),
                    exception_types=exc_types,
                )
            assert attempts["n"] == 1

    @pytest.mark.parametrize(
        ("errors", "exc_types"),
        [
            pytest.param(
                [
                    sqlite3.OperationalError("database is locked"),
                    sqlite3.OperationalError("database is locked"),
                ],
                None,
                id="sqlite_locked",
            ),
            pytest.param(
                [
                    OSError(errno.EAGAIN, "Transient error"),
                    OSError(errno.EAGAIN, "Transient error"),
                ],
                (OSError,),
                id="oserror_eagain",
            ),
            pytest.param(
                [
                    OSError(errno.EAGAIN, "resource temporarily unavailable"),
                    sqlite3.OperationalError("database table is busy"),
                ],
                None,
                id="mixed_transient_errno_and_busy",
            ),
        ],
    )
    @pytest.mark.usefixtures("no_retry_sleep")
    def test_database_retry_retries_transient_errors_and_applies_jitter(
        self,
        errors: list[Exception],
        exc_types: tuple[type[BaseException], ...] | None,
    ) -> None:
        """Transient SQLite and OS errors retry until recovery; get_delay applies half-jitter."""
        pending = iter(errors)
        attempts = {"n": 0}

        def _flaky() -> str:
            attempts["n"] += 1
            err = next(pending, None)
            if err is not None:
                raise err
            return "ok"

        cfg = RetryConfig(max_retries=5, initial_delay=1.0, max_delay=2.0)
        assert database_retry(_flaky, config=cfg, exception_types=exc_types) == "ok"
        assert attempts["n"] == len(errors) + 1

        for attempt in range(4):
            cap = min(cfg.initial_delay * (cfg.backoff_factor**attempt), cfg.max_delay)
            delays = [cfg.get_delay(attempt) for _ in range(25)]
            assert all(0.5 * cap <= d <= cap for d in delays)

    @pytest.mark.usefixtures("no_retry_sleep")
    def test_database_retry_logs_attempts_and_recovery(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Mid-retry and recovery lines share one message shape at DEBUG."""
        attempts = {"n": 0}

        def flaky() -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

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

    @pytest.mark.usefixtures("no_retry_sleep")
    def test_retry_transaction_uses_database_retry_logging(
        self,
        tmp_path: Path,
        pt2_atoms: Atoms,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """retry_transaction delegates logging to database_retry (DEBUG, not WARNING)."""
        with setup_test_db(tmp_path, "test.db", pt2_atoms, initial_candidate=None):
            pass

        attempts = {"n": 0}

        def _flaky(_conn: sqlite3.Connection) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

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


class TestDiscovery:
    """Database discovery."""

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

    def test_context_manager_exception_cleanup(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        with setup_test_db(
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
        # Warm up lazy imports/file handles before taking the baseline FD count.
        with setup_test_db(
            tmp_path, "warmup.db", pt2_atoms, initial_candidate=pt2_atoms
        ):
            pass
        with get_connection(tmp_path / "warmup.db") as db:
            _ = db.get_all_relaxed_candidates()
        gc.collect()

        initial_fd_count = _count_open_files()
        if initial_fd_count < 0:
            pytest.skip("Cannot count file descriptors on this system")

        for i in range(25):
            with setup_test_db(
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
        assert fd_increase <= 0

    @pytest.mark.slow
    def test_add_ts_to_database_no_file_handle_leak(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        from scgo.ts_search.ts_network import add_ts_to_database
        from tests.helpers import mark_test_minima_as_final

        with setup_test_db(
            tmp_path,
            "ts_leak.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
        ) as (_da, db_path):
            pass

        mark_test_minima_as_final(db_path)

        ts = pt2_atoms.copy()
        ts.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5

        assert add_ts_to_database(
            ts_structure=ts,
            ts_energy=0.5,
            minima_idx_1=0,
            minima_idx_2=1,
            db_file=str(db_path),
            pair_id="warmup_1",
            barrier_height=0.1,
        )
        gc.collect()

        initial_fd_count = _count_open_files()
        if initial_fd_count < 0:
            pytest.skip("Cannot count file descriptors on this system")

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
        assert fd_increase <= 0

    @pytest.mark.slow
    @pytest.mark.xdist_group(name="no_nested_pool")
    def test_concurrent_write_stress(self, tmp_path: Path, pt2_atoms: Atoms) -> None:
        """Two processes append GA-sized batches using production retry settings."""
        with setup_test_db(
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

        assert [r[0] for r in results] == [
            _CONCURRENT_STRESS_BATCH_SIZE
        ] * _CONCURRENT_STRESS_WORKERS, f"Worker failures: {results}"

        with get_connection(db_file) as da:
            n_relaxed = len(list(iter_relaxed_structures(da, db_file)))
        assert n_relaxed == n_workers * batch_size

    def test_open_data_connection_applies_pragmas(
        self, tmp_path: Path, pt2_atoms: Atoms
    ) -> None:
        from ase.db import connect as ase_db_connect

        from scgo.database.connection import _open_data_connection

        db_path = tmp_path / "setup_pragmas.db"
        with ase_db_connect(str(db_path)) as prep_db:
            prep_db.write(pt2_atoms, simulation_cell=True)

        da_live = _open_data_connection(
            db_path,
            busy_timeout=99999,
            cache_size_mb=128,
            wal_mode=False,
        )
        try:
            conn = da_live.c.connection
            assert conn is not None
            assert conn.execute("PRAGMA busy_timeout;").fetchone()[0] == 99999
            assert conn.execute("PRAGMA cache_size;").fetchone()[0] == -(128 * 1024)
        finally:
            close_data_connection(da_live)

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

    @pytest.mark.usefixtures("no_retry_sleep")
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
            "aux_cleanup.db",
            pt2_atoms,
            initial_candidate=pt2_atoms,
            remove_existing=True,
            enable_wal_mode=True,
        )
        close_data_connection(da)

        db_file = tmp_path / "aux_cleanup.db"
        wal_file = tmp_path / "aux_cleanup.db-wal"
        shm_file = tmp_path / "aux_cleanup.db-shm"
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
            "aux_cleanup.db",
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
            "aux_cleanup.db",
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

        fetchmany_calls: list[tuple[int, int]] = []
        from contextlib import contextmanager

        with get_connection(db_file) as conn_da:
            orig_managed = conn_da.c.managed_connection

            @contextmanager
            def _spy_managed() -> Any:
                with orig_managed() as conn:

                    class _SpyCursor:
                        def __init__(self, cur: Any) -> None:
                            self._cur = cur

                        def fetchmany(self, size: int = 1) -> list[Any]:
                            rows = self._cur.fetchmany(size)
                            fetchmany_calls.append((size, len(rows)))
                            return rows

                        def __getattr__(self, name: str) -> Any:
                            return getattr(self._cur, name)

                    class _SpyConn:
                        def execute(self, *e_args: Any, **e_kwargs: Any) -> Any:
                            return _SpyCursor(conn.execute(*e_args, **e_kwargs))

                        def __getattr__(self, name: str) -> Any:
                            return getattr(conn, name)

                    yield _SpyConn()

            monkeypatch.setattr(conn_da.c, "managed_connection", _spy_managed)
            yielded = list(iter_relaxed_structures(conn_da, db_file, chunk_size=3))
        assert len(yielded) == 10
        assert all(isinstance(e, float) for e, _ in yielded)
        assert [size for size, _ in fetchmany_calls] == [3, 3, 3, 3, 3]
        assert [n for _, n in fetchmany_calls] == [3, 3, 3, 1, 0]

    def test_iter_relaxed_structures_require_final_minimum(
        self, tmp_path: Path
    ) -> None:
        """require_final_minimum=True yields only final_unique_minimum=True relaxed rows."""
        db_file = tmp_path / "final_filter.db"
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        da = setup_database(tmp_path, "final_filter.db", atoms, initial_candidate=atoms)
        for score, flag in ((-10.0, True), (-9.0, False), (-8.0, None)):
            a = atoms.copy()
            kvp: dict[str, Any] = {"raw_score": score}
            if flag is not None:
                kvp["final_unique_minimum"] = flag
            a.info["key_value_pairs"] = kvp
            a.info["data"] = {}
            da.add_relaxed_step(a)
        close_data_connection(da)

        with get_connection(db_file) as conn_da:
            final_only = list(
                iter_relaxed_structures(conn_da, db_file, require_final_minimum=True)
            )
            all_relaxed = list(
                iter_relaxed_structures(conn_da, db_file, require_final_minimum=False)
            )
        assert [e for e, _ in final_only] == [pytest.approx(10.0)]
        assert len(all_relaxed) == 3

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


class _FakePragmaCursor:
    def __init__(self, row: tuple[object, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[object, ...] | None:
        return self._row


class _FakePragmaConn:
    def __init__(
        self,
        executed: list[str],
        mode_row: tuple[object, ...] | None = ("wal",),
        *,
        fail_on: str | None = None,
    ) -> None:
        self._executed = executed
        self._mode_row = mode_row
        self._fail_on = fail_on

    def execute(self, sql: str) -> _FakePragmaCursor:
        self._executed.append(sql)
        if self._fail_on is not None and self._fail_on in sql:
            raise sqlite3.OperationalError("simulated pragma error")
        if "journal_mode" in sql:
            return _FakePragmaCursor(self._mode_row)
        return _FakePragmaCursor(None)


def test_apply_sqlite_pragmas_refused_wal_skips_synchronous_normal(caplog) -> None:
    """F20: refused WAL logs warning and skips WAL-only synchronous=NORMAL."""
    import logging

    from scgo.database.connection import apply_sqlite_pragmas

    executed: list[str] = []
    with caplog.at_level(logging.WARNING, logger="scgo.database.connection"):
        apply_sqlite_pragmas(
            _FakePragmaConn(executed, ("memory",), fail_on="temp_store"),  # type: ignore[arg-type]
            wal_mode=True,
        )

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


def test_database_transaction_ephemeral_connection_nested_and_rollback(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    with setup_test_db(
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
    """NULL raw_score rows sort last in DESC order and must still win when lower-energy."""
    from ase.calculators.singlepoint import SinglePointCalculator

    run_dir = tmp_path / "run_20260101_000000"
    run_dir.mkdir(parents=True)
    with setup_test_db(run_dir, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms) as (
        da,
        _,
    ):
        # Two scored rows fill the max_structures=1 heap and hit the early-break
        # check (energy >= -local_heap[0][0]) unless NULL raw_score rows keep
        # streaming alive.
        for score in (2.0, 1.0):
            scored = pt2_atoms.copy()
            scored.info["data"] = {}
            set_tags(scored, raw_score=score, final_unique_minimum=True)
            da.add_unrelaxed_candidate(scored, description="mutation: init")
            da.add_relaxed_step(scored)

        # Lower-energy row (E = -10.0 eV) with raw_score=None (sorts AFTER scored rows).
        null_row = pt2_atoms.copy()
        null_row.calc = SinglePointCalculator(null_row, energy=-10.0)
        null_row.info["data"] = {}
        null_row.info["key_value_pairs"] = {}
        da.c.write(null_row, relaxed=1, final_unique_minimum=True, gaid=100)

    from scgo.database.helpers import load_reference_structures

    refs = load_reference_structures(
        db_glob_pattern=str(tmp_path / "run_*/ga_go.db"),
        composition=["Pt", "Pt"],
        max_structures=1,
        base_dir=tmp_path,
    )
    assert len(refs) == 1
    assert refs[0].get_potential_energy() == pytest.approx(-10.0)


def test_apply_sqlite_pragmas_busy_timeout_before_journal_mode_and_wal_false_fallback(
    caplog,
) -> None:
    """PRAGMA busy_timeout runs before journal_mode; wal_mode=False checks returned mode."""
    import logging

    from scgo.database.connection import apply_sqlite_pragmas

    executed: list[str] = []

    # 1. busy_timeout must precede journal_mode=WAL and appear only once.
    wal_active = apply_sqlite_pragmas(
        _FakePragmaConn(executed, ("wal",)),  # type: ignore[arg-type]
        wal_mode=True,
        busy_timeout=12345,
    )
    assert wal_active is True
    busy_indices = [i for i, s in enumerate(executed) if "busy_timeout=12345" in s]
    jm_indices = [i for i, s in enumerate(executed) if "journal_mode=WAL" in s]
    assert len(busy_indices) == 1 and len(jm_indices) == 1
    assert busy_indices[0] < jm_indices[0]

    # 2. wal_mode=False when SQLite stays in WAL warns and reports wal_active=True.
    executed.clear()
    with caplog.at_level(logging.WARNING, logger="scgo.database.connection"):
        still_wal = apply_sqlite_pragmas(
            _FakePragmaConn(executed, ("wal",)),  # type: ignore[arg-type]
            wal_mode=False,
            busy_timeout=5000,
        )
    assert still_wal is True
    assert any("remained in WAL journal mode" in r.message for r in caplog.records)
    assert any("synchronous=NORMAL" in s for s in executed)
    assert executed[0] == "PRAGMA busy_timeout=5000;"


def test_open_ase_db_backend_closes_connection_on_pragma_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_open_ase_db_backend must close and clear backend.connection if pragma setup raises."""
    import scgo.database.connection as conn_mod

    closed = {"rollback": False, "close": False}

    class _FakeConn:
        def rollback(self) -> None:
            closed["rollback"] = True

        def close(self) -> None:
            closed["close"] = True

    class _FakeBackend:
        connection: _FakeConn | None = None

        def __enter__(self) -> _FakeBackend:
            self.connection = _FakeConn()
            return self

    def _boom(_backend: object, _conn: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(conn_mod, "_apply_stored_connection_pragmas", _boom)

    backend = _FakeBackend()
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        conn_mod._open_ase_db_backend(backend)

    assert backend.connection is None
    assert closed["rollback"] is True
    assert closed["close"] is True


def test_setup_database_reopen_preserves_wal_journal_mode_by_default(
    tmp_path: Path,
) -> None:
    """Reopening an existing WAL DB with default enable_wal_mode=None preserves WAL."""
    from ase import Atoms

    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database

    tmpl = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], cell=[10, 10, 10])
    da1 = setup_database(
        tmp_path, "wal_keep.db", tmpl, remove_existing=True, enable_wal_mode=True
    )
    close_data_connection(da1)

    da2 = setup_database(tmp_path, "wal_keep.db", tmpl, remove_existing=False)
    try:
        conn = sqlite3.connect(str(tmp_path / "wal_keep.db"))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "wal"
    finally:
        close_data_connection(da2)


def test_penalty_streaming_provenance_strip_and_equal_energy_id_tiebreak(
    tmp_path: Path,
) -> None:
    """Penalty energies are excluded by default, XYZ export strips provenance, and ties break by id ASC."""
    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.constants import PENALTY_ENERGY
    from scgo.database.helpers import setup_database
    from scgo.database.streaming import iter_relaxed_structures
    from scgo.metadata.atoms import get_tag, set_tags
    from scgo.utils.helpers import prepare_atoms_for_xyz_export

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    with setup_database(tmp_path, "pen.db", atoms, initial_candidate=None) as da:
        for tag in ("first", "second"):
            good = atoms.copy()
            good.calc = SinglePointCalculator(
                good, energy=-5.0, forces=np.zeros((2, 3))
            )
            set_tags(
                good,
                raw_score=5.0,
                tie_marker=tag,
                final_unique_minimum=True,
                final_rank=1,
                final_written="old.xyz",
                systems_row_id=999,
                run_id="run_active",
            )
            if tag == "first":
                exported = prepare_atoms_for_xyz_export(good)
                assert get_tag(exported, "final_unique_minimum") is None
                assert get_tag(exported, "final_written") is None
                assert get_tag(exported, "systems_row_id") is None
                assert get_tag(exported, "run_id") == "run_active"
            da.add_unrelaxed_candidate(good, description=f"test:{tag}")
            da.add_relaxed_step(good)
            assert get_tag(good, "systems_row_id") is None

        bad = atoms.copy()
        bad.calc = None
        da.add_unrelaxed_candidate(bad, description="test:bad")
        da.add_relaxed_step(bad)
        assert get_tag(bad, "ga_eligible") is False

        streamed = list(iter_relaxed_structures(da, tmp_path / "pen.db"))
        assert [get_tag(a, "tie_marker") for _, a in streamed] == ["first", "second"]
        streamed_all = list(
            iter_relaxed_structures(da, tmp_path / "pen.db", include_penalty=True)
        )
        assert len(streamed_all) == 3
        assert any(e == pytest.approx(PENALTY_ENERGY) for e, _ in streamed_all)


def test_setup_database_extension_cleanup_and_registry_best_effort(
    tmp_path: Path, pt2_atoms: Atoms, monkeypatch: pytest.MonkeyPatch
) -> None:
    """setup_database enforces .db suffix, closes connection on error, and isolates registry OSError."""
    from scgo.database import helpers as db_helpers
    from scgo.exceptions import DatabaseSetupError

    for bad_name in ("out.json", "out.sqlite", "out.DB", "noext", ".db"):
        with pytest.raises(SCGOValidationError, match="must end with '\\.db'"):
            setup_database(tmp_path, bad_name, pt2_atoms)
        assert not (tmp_path / bad_name).exists()

    # resolve_registry_root OSError stays best-effort and does not abort setup_database.
    monkeypatch.setattr(
        db_helpers,
        "resolve_registry_root",
        lambda _p: (_ for _ in ()).throw(OSError("ELOOP")),
    )
    with setup_database(tmp_path, "reg_ok.db", pt2_atoms) as da_ok:
        assert da_ok is not None

    # Error after DataConnection open closes da with rollback=True.
    closed: list[bool] = []
    orig_close = db_helpers.close_data_connection

    def _spy_close(da: Any, **kw: Any) -> None:
        closed.append(bool(kw.get("rollback")))
        orig_close(da, **kw)

    monkeypatch.setattr(db_helpers, "close_data_connection", _spy_close)
    monkeypatch.setattr(
        db_helpers,
        "invalidate_db_stamp_cache",
        lambda _p: (_ for _ in ()).throw(OSError("post-open boom")),
    )
    with pytest.raises(DatabaseSetupError, match="post-open boom"):
        setup_database(tmp_path, "leak_guard.db", pt2_atoms)
    assert closed == [True]


def test_database_transaction_rollback_failure_and_misc_db_guards(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db: Any
) -> None:
    """Failed active rollback raises SCGODatabaseError; db.c=None, pattern+merge_registry, row run_id, batching, clamping."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from scgo.database.discovery import discover_db_files, fetch_species_counts_by_ids
    from scgo.database.helpers import extract_minima_from_database_file
    from scgo.database.registry import get_registry, resolve_registry_root
    from scgo.exceptions import SCGODatabaseError

    with (
        pytest.raises(SCGOValidationError, match="Invalid database connection"),
        database_transaction(SimpleNamespace(c=None)),  # type: ignore[arg-type]
    ):
        pass

    class _FailingRollbackConn:
        in_transaction = False

        def execute(self, sql: str) -> None:
            if sql.startswith("BEGIN"):
                self.in_transaction = True

        def rollback(self) -> None:
            raise sqlite3.OperationalError("disk I/O error during rollback")

    class _FakeAseDb:
        connection = None

        @contextmanager
        def managed_connection(self, commit_comment=None):
            _ = commit_comment
            yield _FailingRollbackConn()

    with (
        pytest.raises(SCGODatabaseError, match="Transaction rollback failed"),
        database_transaction(SimpleNamespace(c=_FakeAseDb())),  # type: ignore[arg-type]
    ):
        raise RuntimeError("body boom")

    # discover_db_files rejects explicit pattern + merge_registry=True.
    with pytest.raises(SCGOValidationError, match="merge_registry=True"):
        discover_db_files(tmp_path, pattern="*.db", merge_registry=True)

    # Row's stored run_id is preserved instead of overwritten by path-derived run_id.
    db_file = stamped_db(
        tmp_path / "run_path" / "ga_go.db",
        [
            (pt2_atoms.copy(), -5.0, {"run_id": "run_orig"}),
            (pt2_atoms.copy(), -4.0, {}),
        ],
    )
    extracted = extract_minima_from_database_file(db_file, "run_path")
    rids = sorted(str(get_tag(a, "run_id")) for _, a in extracted)
    assert rids == ["run_orig", "run_path"]

    # fetch_species_counts_by_ids batches properly across batch_size=1.
    from contextlib import closing

    with closing(sqlite3.connect(str(db_file))) as conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM systems ORDER BY id")]
        assert len(ids) >= 2
        counts = fetch_species_counts_by_ids(conn, ids, batch_size=1)
        assert counts == {rid: {78: 2} for rid in ids}

    # Registry outside base_dir skips safely; resolve_registry_root finds *_searches ancestor.
    base = tmp_path / "Pt2_searches"
    nested = base / "run_1"
    nested.mkdir(parents=True)
    assert resolve_registry_root(nested) == base.resolve()
    reg = get_registry(base)
    inside = nested / "ga_go.db"
    inside.write_bytes(b"")
    outside = tmp_path / "elsewhere.db"
    outside.write_bytes(b"")
    reg.register_database(inside)
    reg.register_database(outside)
    assert [p.resolve() for p in reg.find_databases()] == [inside.resolve()]

    # RetryConfig clamps out-of-range fields.
    clamped = RetryConfig(
        max_retries=0, initial_delay=-1.0, max_delay=-2.0, backoff_factor=0.5
    )
    assert clamped.max_retries == 1
    assert clamped.initial_delay == 0.0
    assert clamped.max_delay >= clamped.initial_delay
    assert clamped.backoff_factor == 1.0

    # #119: exclude_transition_states=True filters is_transition_state rows in SQL streaming.
    from scgo.database.streaming import iter_relaxed_structures

    ts_db = stamped_db(
        tmp_path / "ts_filter.db",
        [
            (pt2_atoms.copy(), -5.0, {"run_id": "r_ts"}),
            (pt2_atoms.copy(), -4.0, {"run_id": "r_ts", "is_transition_state": True}),
        ],
        final=False,
    )
    with get_connection(ts_db) as da_ts:
        only_minima = list(
            iter_relaxed_structures(da_ts, ts_db, exclude_transition_states=True)
        )
        all_rows = list(
            iter_relaxed_structures(da_ts, ts_db, exclude_transition_states=False)
        )
    assert len(only_minima) == 1
    assert only_minima[0][0] == pytest.approx(-5.0)
    assert len(all_rows) == 2


def test_database_glob_guard_ro_probe_retry_and_untagged_index_regressions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """setup_database rejects globs; RO probe works without species rows; retry validates log_level; index & untagged warn."""
    import contextlib
    import logging
    import sqlite3

    from ase import Atoms
    from ase.calculators.emt import EMT

    from scgo.algorithms.basinhopping_go import bh_go
    from scgo.database import discovery as disc
    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import extract_minima_from_database_file, setup_database
    from scgo.database.sync import RetryConfig, database_retry
    from scgo.exceptions import SCGOValidationError

    tmpl = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    for bad_name in ("ga_[1].db", "ga_*.db", "ga_?.db"):
        with pytest.raises(SCGOValidationError, match="db_filename"):
            setup_database(
                output_dir=str(tmp_path), db_filename=bad_name, atoms_template=tmpl
            )

    da = setup_database(
        output_dir=str(tmp_path), db_filename="ro_probe.db", atoms_template=tmpl
    )
    pt2 = tmpl.copy()
    da.add_unrelaxed_candidate(pt2, description="init:seed")
    pt2.info["key_value_pairs"] = {"raw_score": -1.0}
    da.add_relaxed_step(pt2)
    close_data_connection(da, log_errors=False)
    db_path = tmp_path / "ro_probe.db"
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("DELETE FROM species")
        conn.commit()
    assert disc._probe_db_stoichiometry_ro(db_path) == {"Pt": 2}

    for bad_level in (None, "bogus_level"):
        with pytest.raises(SCGOValidationError, match="log_level"):
            database_retry(
                lambda: 42,
                config=RetryConfig(max_retries=1),
                log_level=bad_level,  # type: ignore[arg-type]
            )

    pt2_bh = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    pt2_bh.calc = EMT()
    bh_dir = tmp_path / "bh_idx"
    bh_go(
        pt2_bh,
        output_dir=str(bh_dir),
        niter=1,
        niter_local_relaxation=2,
        verbosity=0,
        rng=np.random.default_rng(0),
    )
    with contextlib.closing(sqlite3.connect(str(bh_dir / "bh_go.db"))) as conn:
        idx_names = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
    assert "idx_systems_final_unique_json" in idx_names
    with caplog.at_level(logging.WARNING, logger="scgo.database.helpers"):
        assert (
            extract_minima_from_database_file(
                bh_dir / "bh_go.db", run_id="r1", require_final=True
            )
            == []
        )
    assert any(
        "none tagged final_unique_minimum=True" in r.getMessage()
        for r in caplog.records
    )
