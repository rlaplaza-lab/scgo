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


def _make_run_with_minima(base_dir: Path, n_rows: int) -> None:
    """Create ``base_dir/run_*/ga_go.db`` holding ``n_rows`` final minima."""
    run_dir = base_dir / "run_20250101_000000_000000"
    run_dir.mkdir(parents=True)
    template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)
    try:
        for i in range(n_rows):
            a = template.copy()
            a.positions[1][0] += 0.05 * i
            a.info["key_value_pairs"] = final_minima_kvp(-10.0 - i)
            a.info["data"] = {"tag": f"row_{i}"}
            da.add_relaxed_step(a)
    finally:
        close_data_connection(da)


@pytest.mark.requires_cache_isolation
def test_database_manager_cache_is_isolated_per_base_dir(tmp_path):
    """Two managers over different base dirs must not poison each other's cache."""
    dir_a = tmp_path / "search_a"
    dir_b = tmp_path / "search_b"
    _make_run_with_minima(dir_a, 1)
    _make_run_with_minima(dir_b, 3)

    manager_a = SCGODatabaseManager(
        base_dir=dir_a, enable_caching=True, cache_ttl_seconds=600
    )
    manager_b = SCGODatabaseManager(
        base_dir=dir_b, enable_caching=True, cache_ttl_seconds=600
    )
    try:
        first_a = manager_a.load_previous_results(
            composition=["Pt", "Pt"], current_run_id="run_current"
        )
        assert len(first_a) == 1

        from_b = manager_b.load_previous_results(
            composition=["Pt", "Pt"], current_run_id="run_current"
        )
        assert len(from_b) == 3

        second_a = manager_a.load_previous_results(
            composition=["Pt", "Pt"], current_run_id="run_current"
        )
        assert len(second_a) == 1, "manager A returned manager B's cached results"
    finally:
        manager_a.close()
        manager_b.close()


@pytest.mark.requires_cache_isolation
class TestDatabaseManagerCaching:
    """Comprehensive tests for enhanced database manager features."""

    def test_caching_behavior(self, tmp_path, rng, monkeypatch):
        """Test result caching and cache invalidation."""
        run_dir = tmp_path / "run_001"
        run_dir.mkdir(parents=True)
        atoms = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])
        da = setup_database(run_dir, "test.db", atoms, initial_candidate=atoms)

        for i in range(5):
            a = atoms.copy()
            a.positions += rng.random((3, 3)) * 0.1
            a.info["key_value_pairs"] = final_minima_kvp(-30.0 - i)
            a.info["data"] = {"tag": f"test_{i}"}
            da.add_relaxed_step(a)

        close_data_connection(da)
        del da

        import scgo.database.manager as manager_mod

        calls = 0
        orig_loader = manager_mod.load_previous_run_results

        def _counting_loader(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_loader(*args, **kwargs)

        monkeypatch.setattr(manager_mod, "load_previous_run_results", _counting_loader)
        manager = SCGODatabaseManager(
            base_dir=tmp_path, enable_caching=True, cache_ttl_seconds=10
        )
        try:
            result1 = manager.load_previous_results(
                composition=["Pt", "Pt", "Pt"],
                current_run_id="run_test",
            )
            assert calls == 1

            result2 = manager.load_previous_results(
                composition=["Pt", "Pt", "Pt"],
                current_run_id="run_test",
            )
            assert calls == 1  # served from cache
            assert len(result1) == len(result2)
            # Defensive cloning prevents cross-call Atoms mutation aliasing.
            assert result1 is not result2
            assert result1[0][1] is not result2[0][1]
            result1[0][1].positions[0, 0] += 99.0
            assert result2[0][1].positions[0, 0] != result1[0][1].positions[0, 0]

            result3 = manager.load_previous_results(
                composition=["Pt", "Pt", "Pt"],
                current_run_id="run_test",
                force_reload=True,
            )
            assert calls == 2
            assert len(result3) == len(result1)

            manager.clear_cache()

            result4 = manager.load_previous_results(
                composition=["Pt", "Pt", "Pt"],
                current_run_id="run_test",
            )
            assert calls == 3
            assert len(result4) == len(result1)
        finally:
            manager.close()

    def test_cache_ttl_expiration(self, tmp_path, rng, monkeypatch):
        """Test that cache expires deterministically after TTL via mocked clock."""
        run_dir = tmp_path / "run_001"
        run_dir.mkdir(parents=True)
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        da = setup_database(run_dir, "test.db", atoms, initial_candidate=atoms)

        for i in range(3):
            a = atoms.copy()
            a.positions += rng.random((2, 3)) * 0.1
            a.info["key_value_pairs"] = final_minima_kvp(-10.0 - i)
            a.info["data"] = {"tag": f"test_{i}"}
            da.add_relaxed_step(a)

        close_data_connection(da)
        del da

        now = [1000.0]
        monkeypatch.setattr("scgo.database.manager.time.monotonic", lambda: now[0])

        import scgo.database.manager as manager_mod

        calls = 0
        orig_loader = manager_mod.load_previous_run_results

        def _counting_loader(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_loader(*args, **kwargs)

        monkeypatch.setattr(manager_mod, "load_previous_run_results", _counting_loader)

        manager = SCGODatabaseManager(
            base_dir=tmp_path,
            enable_caching=True,
            cache_ttl_seconds=1,
        )

        result1 = manager.load_previous_results(
            composition=["Pt", "Pt"],
            current_run_id="run_test",
        )
        assert calls == 1

        result2 = manager.load_previous_results(
            composition=["Pt", "Pt"],
            current_run_id="run_test",
        )
        assert calls == 1  # cache hit
        assert result1 is not result2

        # Advance clock past TTL without manually clearing the cache.
        now[0] += 2.0

        result3 = manager.load_previous_results(
            composition=["Pt", "Pt"],
            current_run_id="run_test",
        )
        assert calls == 2  # reloaded after TTL
        assert len(result3) == 3

        manager.clear_cache()

    def test_concurrent_manager_access(self, tmp_path, rng):
        """Test thread-safe manager operations."""
        run_dir = tmp_path / "run_000"
        run_dir.mkdir(parents=True)
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        da = setup_database(run_dir, "test.db", atoms, initial_candidate=atoms)

        for i in range(10):
            a = atoms.copy()
            a.positions += rng.random((2, 3)) * 0.1
            a.info["key_value_pairs"] = final_minima_kvp(-10.0 - i)
            a.info["data"] = {"tag": f"test_{i}"}
            da.add_relaxed_step(a)

        close_data_connection(da)
        del da

        manager = SCGODatabaseManager(base_dir=tmp_path, enable_caching=True)

        results = []
        errors = []

        def load_data(thread_id):
            try:
                data = manager.load_previous_results(
                    composition=["Pt", "Pt"],
                    current_run_id=f"run_{thread_id}",
                )
                results.append((thread_id, len(data)))
            except Exception as e:
                errors.append((thread_id, e))

        threads = []
        for i in range(5):
            t = threading.Thread(target=load_data, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(results) == 5

        lengths = [length for _, length in results]
        assert all(val == lengths[0] for val in lengths)

        manager.close()

    def test_load_reference_structures_uses_datetime_run_id(self, tmp_path):
        """Reference structures inherit run_id from parent run_* directory."""
        from scgo.database.helpers import load_reference_structures
        from scgo.metadata.atoms import get_tag

        run_id = "run_20250124_143022_123456"
        run_dir = tmp_path / run_id
        run_dir.mkdir(parents=True)

        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        da = setup_database(run_dir, "ga_go.db", atoms, initial_candidate=atoms)
        a = atoms.copy()
        a.info["key_value_pairs"] = final_minima_kvp(-5.0)
        a.info["data"] = {"tag": "test_min"}
        da.add_relaxed_step(a)
        close_data_connection(da)
        del da

        refs = load_reference_structures(
            f"{run_id}/ga_go.db",
            composition=["Pt", "Pt"],
            max_structures=10,
            base_dir=tmp_path,
        )
        assert len(refs) == 1
        assert get_tag(refs[0], "run_id") == run_id

    def test_diversity_references_caching(self, tmp_path, rng, monkeypatch):
        """Test diversity reference loading with caching."""
        for i in range(3):
            run_dir = tmp_path / f"run_{i:03d}"
            run_dir.mkdir(parents=True)

            _ = run_dir / f"ref_{i}.db"
            atoms = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])
            da = setup_database(run_dir, f"ref_{i}.db", atoms, initial_candidate=atoms)

            for j in range(5):
                a = atoms.copy()
                a.positions += rng.random((3, 3)) * 0.1
                a.info["key_value_pairs"] = final_minima_kvp(-30.0 - j)
                a.info["data"] = {"tag": f"test_{j}"}
                da.add_relaxed_step(a)

            close_data_connection(da)
        del da

        manager = SCGODatabaseManager(base_dir=tmp_path, enable_caching=True)

        import scgo.database.manager as manager_mod

        ref_calls = 0
        orig_ref_loader = manager_mod.load_reference_structures

        def _counting_ref_loader(*args, **kwargs):
            nonlocal ref_calls
            ref_calls += 1
            return orig_ref_loader(*args, **kwargs)

        monkeypatch.setattr(
            manager_mod, "load_reference_structures", _counting_ref_loader
        )
        try:
            refs1 = manager.load_reference_structures(
                "run_*/ref_*.db",
                composition=["Pt", "Pt", "Pt"],
                max_structures=20,
            )
            assert ref_calls == 1

            from scgo.metadata.atoms import get_tag

            assert len(refs1) == 15
            assert all(isinstance(a, Atoms) for a in refs1)
            # Ensure only final-unique-minimum tagged structures were loaded
            assert all(get_tag(a, "final_unique_minimum", False) for a in refs1)

            refs2 = manager.load_reference_structures(
                "run_*/ref_*.db",
                composition=["Pt", "Pt", "Pt"],
                max_structures=20,
            )
            assert ref_calls == 1  # cache hit
            assert refs1 is not refs2
            assert refs1[0] is not refs2[0]

            refs3 = manager.load_reference_structures(
                "run_*/ref_*.db",
                composition=["Pt", "Pt", "Pt"],
                max_structures=20,
                force_reload=True,
            )
            assert ref_calls == 2
            assert len(refs3) == 15
        finally:
            manager.clear_cache()

    def test_load_previous_run_results_multi_run_integration(self, tmp_path, rng):
        """Loader aggregates minima across multiple run directories."""
        # Create 4 runs each with a trial containing 3 relaxed structures
        for i in range(4):
            run_dir = tmp_path / f"run_{i:03d}"
            run_dir.mkdir(parents=True)

            atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
            da = setup_database(run_dir, "test.db", atoms, initial_candidate=atoms)

            for j in range(3):
                a = atoms.copy()
                a.positions += rng.random((2, 3)) * 0.1
                a.info["key_value_pairs"] = final_minima_kvp(-10.0 - j)
                a.info["data"] = {"tag": f"test_{j}"}
                da.add_relaxed_step(a)

            close_data_connection(da)
        del da

        from scgo.database import helpers

        minima = helpers.load_previous_run_results(
            base_output_dir=tmp_path,
            composition=["Pt", "Pt"],
            current_run_id="run_999",
        )

        # 4 runs * 3 structures each = 12 minima expected
        assert len(minima) == 12
        assert all(
            isinstance(e, float) and hasattr(a, "get_chemical_symbols")
            for e, a in minima
        )


def test_manager_cache_metadata_folded_into_value(tmp_path):
    """Cache metadata lives in the value tuple and is checked atomically."""
    from scgo.database.manager import SCGODatabaseManager

    manager = SCGODatabaseManager(
        base_dir=tmp_path, enable_caching=True, cache_ttl_seconds=10
    )
    try:
        # The redundant side-car metadata dict is gone.
        assert not hasattr(manager, "_cache_entries")

        key = manager._make_cache_key("prev_results", ("Pt", "Pt"), None, None, True)
        fp = manager._compute_files_fingerprint([])
        value = [("e", None)]

        # Store folds (value, fingerprint, timestamp) into the cache.
        manager._store_cached(key, value, fp)
        # Atomic read returns (True, value) by reference (no copy).
        hit, cached = manager._get_valid_cached(key, fp)
        assert hit is True
        assert cached is value

        # Invalid on fingerprint mismatch.
        assert manager._get_valid_cached(key, (("other", 0, 0, None, None),)) == (
            False,
            None,
        )
        # Invalid after TTL expiry.
        manager.cache_ttl_seconds = -1
        assert manager._get_valid_cached(key, fp) == (False, None)

        # clear_cache wipes only this manager's entries.
        manager.cache_ttl_seconds = 10
        manager._store_cached(key, value, fp)
        manager.clear_cache()
        assert manager._get_valid_cached(key, fp) == (False, None)
    finally:
        manager.clear_cache()


@pytest.mark.requires_cache_isolation
def test_manager_exit_preserves_cache_and_clear_cache_is_scoped(tmp_path, monkeypatch):
    """Exiting SCGODatabaseManager preserves cache; clear_cache only clears its base_dir."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _make_run_with_minima(dir_a, 1)
    _make_run_with_minima(dir_b, 2)

    import scgo.database.manager as manager_mod

    load_calls: list[str] = []
    orig_loader = manager_mod.load_previous_run_results

    def _spy_loader(*args, **kwargs):
        load_calls.append(str(kwargs.get("base_output_dir", "")))
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(manager_mod, "load_previous_run_results", _spy_loader)
    with SCGODatabaseManager(base_dir=dir_a, enable_caching=True) as mgr_a:
        res_a1 = mgr_a.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
    with SCGODatabaseManager(base_dir=dir_b, enable_caching=True) as mgr_b:
        res_b1 = mgr_b.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
    assert len(load_calls) == 2

    # Exiting mgr_b must NOT have wiped mgr_a's (or its own) cached entries.
    mgr_a2 = SCGODatabaseManager(base_dir=dir_a, enable_caching=True)
    mgr_b2 = SCGODatabaseManager(base_dir=dir_b, enable_caching=True)
    try:
        res_a2 = mgr_a2.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
        res_b2 = mgr_b2.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
        assert len(load_calls) == 2  # both hit cache
        assert len(res_a2) == len(res_a1) and res_a2 is not res_a1
        assert len(res_b2) == len(res_b1) and res_b2 is not res_b1

        # clear_cache on dir_a wipes dir_a only, leaving dir_b intact.
        mgr_a2.clear_cache()
        res_a3 = mgr_a2.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
        assert len(load_calls) == 3  # dir_a reloaded
        assert len(res_a3) == len(res_a1)
        res_b3 = mgr_b2.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
        assert len(load_calls) == 3  # dir_b still cached
        assert len(res_b3) == len(res_b1)
    finally:
        mgr_a2.clear_cache()
        mgr_b2.clear_cache()


@pytest.mark.requires_cache_isolation
def test_manager_cache_invalidates_on_wal_write_and_skips_probe_on_hit(
    tmp_path, monkeypatch
):
    """WAL-only writes invalidate cache; clean cache hits skip SQLite probing."""
    import scgo.database.manager as manager_mod
    from scgo.database.connection import get_connection

    run_dir = tmp_path / "run_20250101_000000_000000"
    run_dir.mkdir(parents=True)
    template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(
        run_dir,
        "ga_go.db",
        template,
        initial_candidate=template,
        enable_wal_mode=True,
    )
    try:
        a = template.copy()
        a.info["key_value_pairs"] = final_minima_kvp(-10.0)
        a.info["data"] = {}
        da.add_relaxed_step(a)
    finally:
        close_data_connection(da)

    manager = SCGODatabaseManager(base_dir=tmp_path, enable_caching=True)
    try:
        first = manager.load_previous_results(["Pt", "Pt"], current_run_id="run_cur")
        assert len(first) == 1

        # On a cache hit, full SQLite discovery/composition probing must NOT run.
        def _forbid_probe(*args, **kwargs):
            raise AssertionError("SQLite discovery probe should not run on cache hit")

        with monkeypatch.context() as mp:
            mp.setattr(
                manager_mod.SCGODatabaseManager,
                "_resolve_discovered_entries",
                _forbid_probe,
            )
            second = manager.load_previous_results(
                ["Pt", "Pt"], current_run_id="run_cur"
            )
            assert len(second) == len(first)
            assert second is not first

        # Hold a reader open so a subsequent WAL write stays in the -wal file
        # without checkpointing the main .db file.
        db_file = run_dir / "ga_go.db"
        with get_connection(db_file) as reader_da:
            _ = reader_da.get_all_relaxed_candidates()
            with get_connection(db_file) as writer_da:
                b = template.copy()
                b.positions[1][0] += 0.2
                b.info["key_value_pairs"] = final_minima_kvp(-12.0)
                b.info["data"] = {}
                writer_da.add_relaxed_step(b)
            # While reader is open, -wal carries the new frame -> cache must miss.
            refreshed = manager.load_previous_results(
                ["Pt", "Pt"], current_run_id="run_cur"
            )
            assert refreshed is not first
            assert len(refreshed) == 2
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
