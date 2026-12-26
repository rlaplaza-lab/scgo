"""Tests for the unified cache system.

These tests cover basic semantics, eviction, and concurrent get_or_compute
to ensure the double-check logic prevents redundant computations under contention.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest
from ase import Atoms

from scgo.database import (
    SCGODatabaseManager,
    close_data_connection,
    setup_database,
)
from scgo.exceptions import SCGOValidationError
from scgo.utils.cache import UnifiedCache
from tests.helpers import final_minima_kvp


@pytest.mark.parametrize("bad_size", [0, -1, True, 2.5])
def test_unified_cache_max_size_validation(bad_size):
    with pytest.raises(SCGOValidationError, match="max_size"):
        UnifiedCache(max_size=bad_size)


def test_unified_cache_eviction_and_len():
    c = UnifiedCache(max_size=2)
    namespace = "test_ns"

    c.set(namespace, "a", 1)
    c.set(namespace, "b", 2)
    c.set(namespace, "c", 3)

    assert c.get(namespace, "a") is None  # Evicted
    assert c.get(namespace, "b") == 2
    assert c.get(namespace, "c") == 3


def test_unified_cache_get_or_compute_concurrent():
    calls = 0
    lock = threading.Lock()
    start_event = threading.Event()

    def compute():
        nonlocal calls
        # Wait for explicit signal to simulate expensive computation (deterministic)
        start_event.wait(timeout=1)
        with lock:
            calls += 1
        return "computed_value"

    cache = UnifiedCache(max_size=10)
    namespace = "test_ns"

    def worker():
        return cache.get_or_compute(namespace, "key", compute)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(worker) for _ in range(8)]
        # Allow compute to proceed now that workers are ready
        start_event.set()
        results = [f.result() for f in as_completed(futures)]

    assert all(r == "computed_value" for r in results)
    assert calls == 1, f"Compute function called {calls} times (expected 1)"


def test_unified_cache_get_or_compute_cleans_inflight_on_error():
    cache = UnifiedCache(max_size=10)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return "recovered"

    with pytest.raises(RuntimeError, match="boom"):
        cache.get_or_compute("ns", "k", flaky)

    assert ("ns", "k") not in cache._inflight
    assert cache.get_or_compute("ns", "k", flaky) == "recovered"
    assert calls["n"] == 2


def test_unified_cache_namespace_isolation():
    c = UnifiedCache(max_size=20)

    # Set values in different namespaces
    c.set("ns1", "key", "value1")
    c.set("ns2", "key", "value2")

    # Should be isolated
    assert c.get("ns1", "key") == "value1"
    assert c.get("ns2", "key") == "value2"


def test_unified_cache_clear_prefix():
    c = UnifiedCache(max_size=20)
    c.set("db_manager", "/dir_a:k1", 1)
    c.set("db_manager", "/dir_a:k2", 2)
    c.set("db_manager", "/dir_b:k1", 3)
    c.set("other_ns", "/dir_a:k1", 4)

    c.clear_prefix("db_manager", "/dir_a:")

    assert c.get("db_manager", "/dir_a:k1") is None
    assert c.get("db_manager", "/dir_a:k2") is None
    assert c.get("db_manager", "/dir_b:k1") == 3
    assert c.get("other_ns", "/dir_a:k1") == 4


def _make_run_with_minima(
    base_dir: Path,
    n_rows: int,
    *,
    run_id: str = "run_20250101_000000_000000",
    db_name: str = "ga_go.db",
    enable_wal_mode: bool = False,
) -> Path:
    """Create ``base_dir/<run_id>/<db_name>`` holding ``n_rows`` final minima."""
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(
        run_dir,
        db_name,
        template,
        initial_candidate=template,
        enable_wal_mode=enable_wal_mode,
    )
    try:
        for i in range(n_rows):
            a = template.copy()
            a.positions[1][0] += 0.05 * i
            a.info["key_value_pairs"] = final_minima_kvp(-10.0 - i)
            a.info["data"] = {"tag": f"row_{i}"}
            da.add_relaxed_step(a)
    finally:
        close_data_connection(da)
    return run_dir / db_name


@pytest.mark.requires_cache_isolation
def test_manager_reference_cache_isolation_exit_clear_and_cloning(
    tmp_path, monkeypatch
):
    """Per-base_dir isolation, context-exit preservation, scoped clear, cloning, and force_reload."""
    import scgo.database.manager as manager_mod
    from scgo.metadata.atoms import get_tag

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _make_run_with_minima(dir_a, 1)
    _make_run_with_minima(dir_b, 3)

    calls: list[str] = []
    orig_loader = manager_mod.load_reference_structures

    def _spy_loader(*args, **kwargs):
        calls.append(str(kwargs.get("base_dir", "")))
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(manager_mod, "load_reference_structures", _spy_loader)

    with SCGODatabaseManager(base_dir=dir_a, enable_caching=True) as mgr_a:
        res_a1 = mgr_a.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
    with SCGODatabaseManager(base_dir=dir_b, enable_caching=True) as mgr_b:
        res_b1 = mgr_b.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
    assert len(calls) == 2
    assert len(res_a1) == 1 and len(res_b1) == 3
    assert all(get_tag(a, "final_unique_minimum", False) for a in res_b1)

    # Exiting managers preserves cache; second reads hit cache with defensive clones.
    mgr_a2 = SCGODatabaseManager(base_dir=dir_a, enable_caching=True)
    mgr_b2 = SCGODatabaseManager(base_dir=dir_b, enable_caching=True)
    try:
        res_a2 = mgr_a2.load_reference_structures(
            "run_*/*.db", composition=["Pt", "Pt"]
        )
        res_b2 = mgr_b2.load_reference_structures(
            "run_*/*.db", composition=["Pt", "Pt"]
        )
        assert len(calls) == 2
        assert len(res_a2) == 1 and len(res_b2) == 3
        assert res_a2 is not res_a1 and res_a2[0] is not res_a1[0]
        res_a1[0].positions[0, 0] += 99.0
        assert res_a2[0].positions[0, 0] != res_a1[0].positions[0, 0]

        # force_reload bypasses cache.
        res_a_forced = mgr_a2.load_reference_structures(
            "run_*/*.db", composition=["Pt", "Pt"], force_reload=True
        )
        assert len(calls) == 3 and len(res_a_forced) == 1

        # clear_cache on dir_a wipes only dir_a, leaving dir_b intact.
        mgr_a2.clear_cache()
        mgr_a2.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
        assert len(calls) == 4
        mgr_b2.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
        assert len(calls) == 4
    finally:
        mgr_a2.clear_cache()
        mgr_b2.clear_cache()


@pytest.mark.requires_cache_isolation
def test_manager_reference_cache_ttl_and_wal_invalidation(tmp_path, monkeypatch):
    """Cache expires after mocked TTL and invalidates on uncheckpointed WAL writes."""
    import scgo.database.manager as manager_mod
    from scgo.database.connection import get_connection

    db_file = _make_run_with_minima(tmp_path, 1, enable_wal_mode=True)
    now = [1000.0]
    monkeypatch.setattr("scgo.database.manager.time.monotonic", lambda: now[0])

    calls = 0
    orig_loader = manager_mod.load_reference_structures

    def _counting_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(manager_mod, "load_reference_structures", _counting_loader)

    manager = SCGODatabaseManager(
        base_dir=tmp_path, enable_caching=True, cache_ttl_seconds=1
    )
    try:
        r1 = manager.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
        r2 = manager.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
        assert calls == 1 and len(r1) == 1 and r1 is not r2

        now[0] += 2.0
        r3 = manager.load_reference_structures("run_*/*.db", composition=["Pt", "Pt"])
        assert calls == 2 and len(r3) == 1

        # Hold a reader open so a WAL write stays in -wal without checkpointing .db.
        template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
        with get_connection(db_file) as reader_da:
            _ = reader_da.get_all_relaxed_candidates()
            with get_connection(db_file) as writer_da:
                b = template.copy()
                b.info["confid"] = 2
                b.info["key_value_pairs"] = final_minima_kvp(-12.0)
                b.info["data"] = {}
                writer_da.add_relaxed_step(b)
            refreshed = manager.load_reference_structures(
                "run_*/*.db", composition=["Pt", "Pt"]
            )
            assert calls == 3 and len(refreshed) == 2
    finally:
        manager.clear_cache()


@pytest.mark.requires_cache_isolation
def test_manager_reference_cache_concurrent_access(tmp_path):
    """Concurrent calls against the same manager return consistent lengths without errors."""
    _make_run_with_minima(tmp_path, 5)
    manager = SCGODatabaseManager(base_dir=tmp_path, enable_caching=True)
    try:
        with ThreadPoolExecutor(max_workers=5) as ex:
            results = list(
                ex.map(
                    lambda _: len(
                        manager.load_reference_structures(
                            "run_*/*.db", composition=["Pt", "Pt"]
                        )
                    ),
                    range(5),
                )
            )
        assert results == [5] * 5
    finally:
        manager.clear_cache()


def test_load_reference_structures_uses_datetime_run_id(tmp_path):
    """Reference structures inherit run_id from parent run_* directory."""
    from scgo.database.helpers import load_reference_structures
    from scgo.metadata.atoms import get_tag

    run_id = "run_20250124_143022_123456"
    _make_run_with_minima(tmp_path, 1, run_id=run_id)

    refs = load_reference_structures(
        f"{run_id}/ga_go.db",
        composition=["Pt", "Pt"],
        max_structures=10,
        base_dir=tmp_path,
    )
    assert len(refs) == 1
    assert get_tag(refs[0], "run_id") == run_id


def test_load_previous_run_results_multi_run_integration(tmp_path):
    """Loader aggregates minima across multiple run directories."""
    from scgo.database import helpers

    for i in range(4):
        _make_run_with_minima(tmp_path, 3, run_id=f"run_{i:03d}", db_name="test.db")

    minima = helpers.load_previous_run_results(
        base_output_dir=tmp_path,
        composition=["Pt", "Pt"],
        current_run_id="run_999",
    )
    assert len(minima) == 12
    assert all(
        isinstance(e, float) and hasattr(a, "get_chemical_symbols") for e, a in minima
    )


def test_manager_cache_metadata_folded_into_value(tmp_path):
    """Cache metadata lives in the value tuple and is checked atomically."""
    manager = SCGODatabaseManager(
        base_dir=tmp_path, enable_caching=True, cache_ttl_seconds=10
    )
    try:
        assert not hasattr(manager, "_cache_entries")

        key = manager._make_cache_key("ref_structs", "run_*/*.db", "Pt2", 10)
        fp = manager._compute_files_fingerprint([])
        value = [("e", None)]

        manager._store_cached(key, value, fp)
        hit, cached = manager._get_valid_cached(key, fp)
        assert hit is True and cached is value
        assert manager._get_valid_cached(key, (("other", 0, 0, None, None),)) == (
            False,
            None,
        )
        manager.cache_ttl_seconds = -1
        assert manager._get_valid_cached(key, fp) == (False, None)

        manager.cache_ttl_seconds = 10
        manager._store_cached(key, value, fp)
        manager.clear_cache()
        assert manager._get_valid_cached(key, fp) == (False, None)
    finally:
        manager.clear_cache()


def test_load_reference_structures_edge_cases_and_early_exit(tmp_path):
    """Validate max_structures <= 0 and top-K ordering across multiple DBs."""
    from scgo.database.helpers import load_reference_structures

    with pytest.raises(SCGOValidationError, match="max_structures"):
        load_reference_structures("run_*/*.db", max_structures=-1, base_dir=tmp_path)
    with pytest.raises(SCGOValidationError, match="max_structures"):
        load_reference_structures("run_*/*.db", max_structures=True, base_dir=tmp_path)
    assert (
        load_reference_structures("run_*/*.db", max_structures=0, base_dir=tmp_path)
        == []
    )

    # Create two runs with 5 structures each; top-3 lowest energies should come back sorted.
    for run_idx, base_score in ((0, -10.0), (1, -5.0)):
        run_dir = tmp_path / f"run_{run_idx:03d}"
        run_dir.mkdir(parents=True)
        template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)
        try:
            for j in range(5):
                a = template.copy()
                a.positions[1][0] += 0.05 * j
                # raw_score = -energy -> energy = -(base_score - j) = -base_score + j
                a.info["key_value_pairs"] = final_minima_kvp(base_score - j)
                a.info["data"] = {}
                da.add_relaxed_step(a)
        finally:
            close_data_connection(da)

    refs = load_reference_structures(
        "run_*/*.db",
        composition=["Pt", "Pt"],
        max_structures=3,
        base_dir=tmp_path,
    )
    assert len(refs) == 3
    energies = [-a.info["key_value_pairs"]["raw_score"] for a in refs]
    assert energies == [5.0, 6.0, 7.0]
