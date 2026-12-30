"""Shared lightweight helpers for ``tests/database/``."""

from __future__ import annotations

import gc
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms

from scgo.database import close_data_connection, setup_database
from scgo.database.registry import _global_registries, clear_registry, get_registry
from scgo.metadata.db_stamp import clear_db_stamp_cache, stamp_db
from tests.helpers import final_minima_kvp, write_minima_db


@pytest.fixture(autouse=True)
def _isolate_database_globals() -> Iterator[None]:
    """Snapshot and restore global DB registry and stamp caches around each test."""
    saved_registries = _global_registries.snapshot()
    clear_db_stamp_cache()
    try:
        yield
    finally:
        clear_db_stamp_cache()
        clear_registry()
        for key, value in saved_registries.items():
            _global_registries.put(key, value)


@pytest.fixture
def stamped_db() -> Callable[..., Path]:
    """Factory creating a stamped SCGO SQLite DB via ``write_minima_db``."""

    def _make(
        path: Path | str,
        rows: Sequence[tuple[Atoms, float] | tuple[Atoms, float, dict[str, Any]]],
        *,
        final: bool = True,
        run_id: str | None = None,
    ) -> Path:
        return write_minima_db(path, rows, stamp=True, final=final, run_id=run_id)

    return _make


@pytest.fixture
def registry(tmp_path: Path):
    """Fresh cleared ``DatabaseRegistry`` rooted at ``tmp_path``."""
    reg = get_registry(tmp_path)
    reg.clear()
    return reg


_DUMMY_SYSTEM_SQL = (
    "INSERT INTO systems (username, numbers, positions, cell) "
    "VALUES (?, '[78,78]', '[[0,0,0],[2.5,0,0]]', "
    "'[[10,0,0],[0,10,0],[0,0,10]]')"
)


def insert_dummy_system(conn: sqlite3.Connection, username: str = "test") -> None:
    """Insert a minimal ``Pt2`` row directly into ``systems``."""
    conn.execute(_DUMMY_SYSTEM_SQL, (username,))


@contextmanager
def setup_test_db(
    tmp_path: Path,
    filename: str,
    template: Atoms,
    *,
    initial_candidate: Atoms | None = None,
    **setup_kwargs: Any,
) -> Iterator[tuple[Any, Path]]:
    """Create/open a test DB via ``setup_database`` and reliably close it on exit."""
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


def touch_scgo_db(path: Path) -> Path:
    """Create an empty SQLite file stamped as an SCGO database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    stamp_db(path)
    return path


def make_run_with_minima(
    base_dir: Path,
    n_rows: int,
    *,
    run_id: str = "run_20250101_000000_000000",
    db_name: str = "ga_go.db",
    enable_wal_mode: bool = False,
    base_raw_score: float = -10.0,
) -> Path:
    """Create ``base_dir/<run_id>/<db_name>`` holding ``n_rows`` final minima."""
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    with setup_test_db(
        run_dir,
        db_name,
        template,
        initial_candidate=template,
        enable_wal_mode=enable_wal_mode,
    ) as (da, db_path):
        for i in range(n_rows):
            a = template.copy()
            a.positions[1][0] += 0.05 * i
            a.info["key_value_pairs"] = final_minima_kvp(base_raw_score - i)
            a.info["data"] = {"tag": f"row_{i}"}
            da.add_relaxed_step(a)
        return db_path
