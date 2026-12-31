"""Tests for the unified cache system.

These tests cover basic semantics, eviction, and concurrent get_or_compute
to ensure the double-check logic prevents redundant computations under contention.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest
from ase import Atoms

from scgo.database import load_reference_structures_cached
from scgo.exceptions import SCGOValidationError
from scgo.utils.cache import UnifiedCache
from tests.database.conftest import make_run_with_minima as _make_run_with_minima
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

    # Unrelated set() in another namespace/key must not discard concurrent get_or_compute().
    def _compute_with_side_set() -> str:
        c.set("ns2", "other_key", "side")
        c.set("ns1", "other_key", "same_ns_other")
        return "computed"

    assert c.get_or_compute("ns1", "fresh", _compute_with_side_set) == "computed"
    assert c.get("ns1", "fresh") == "computed"


@pytest.mark.requires_cache_isolation
def test_manager_reference_cache_isolation_exit_clear_and_cloning(
    tmp_path, monkeypatch
):
    """Per-base_dir isolation, context-exit preservation, scoped clear, cloning, and force_reload."""
    from scgo.metadata.atoms import get_tag

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _make_run_with_minima(dir_a, 1)
    _make_run_with_minima(dir_b, 3)

    import scgo.database.helpers as db_helpers_mod
    from scgo.utils.cache import get_global_cache

    calls: list[str] = []
    orig_loader = db_helpers_mod.load_reference_structures

    def _spy_loader(*args, **kwargs):
        calls.append(str(kwargs.get("base_dir", "")))
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(db_helpers_mod, "load_reference_structures", _spy_loader)

    res_a1 = load_reference_structures_cached(
        dir_a, "run_*/*.db", composition=["Pt", "Pt"]
    )
    res_b1 = load_reference_structures_cached(
        dir_b, "run_*/*.db", composition=["Pt", "Pt"]
    )
    assert len(calls) == 2
    assert len(res_a1) == 1 and len(res_b1) == 3
    assert all(get_tag(a, "final_unique_minimum", False) for a in res_b1)

    # Second reads hit cache with defensive clones.
    res_a2 = load_reference_structures_cached(
        dir_a, "run_*/*.db", composition=["Pt", "Pt"]
    )
    res_b2 = load_reference_structures_cached(
        dir_b, "run_*/*.db", composition=["Pt", "Pt"]
    )
    assert len(calls) == 2
    assert len(res_a2) == 1 and len(res_b2) == 3
    assert res_a2 is not res_a1 and res_a2[0] is not res_a1[0]
    res_a1[0].positions[0, 0] += 99.0
    assert res_a2[0].positions[0, 0] != res_a1[0].positions[0, 0]
    from scgo.metadata.atoms import set_tags

    set_tags(res_a1[0], run_id="MUTATED_CALLER_TAG")
    assert get_tag(res_a2[0], "run_id") != "MUTATED_CALLER_TAG"

    # force_reload bypasses cache.
    res_a_forced = load_reference_structures_cached(
        dir_a, "run_*/*.db", composition=["Pt", "Pt"], force_reload=True
    )
    assert len(calls) == 3 and len(res_a_forced) == 1

    # Namespace clear invalidates cached entries.
    get_global_cache().clear_namespace(db_helpers_mod._REF_STRUCTS_CACHE_NS)
    load_reference_structures_cached(dir_a, "run_*/*.db", composition=["Pt", "Pt"])
    assert len(calls) == 4


@pytest.mark.requires_cache_isolation
def test_reference_cache_ttl_and_wal_invalidation(tmp_path, monkeypatch):
    """Cache expires after mocked TTL and invalidates on uncheckpointed WAL writes."""
    import scgo.database.helpers as db_helpers_mod
    from scgo.database.connection import get_connection

    db_file = _make_run_with_minima(tmp_path, 1, enable_wal_mode=True)
    now = [1000.0]
    monkeypatch.setattr("scgo.database.helpers.time.monotonic", lambda: now[0])

    calls = 0
    orig_loader = db_helpers_mod.load_reference_structures

    def _counting_loader(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_loader(*args, **kwargs)

    monkeypatch.setattr(db_helpers_mod, "load_reference_structures", _counting_loader)

    r1 = load_reference_structures_cached(
        tmp_path, "run_*/*.db", composition=["Pt", "Pt"], cache_ttl_seconds=1
    )
    r2 = load_reference_structures_cached(
        tmp_path, "run_*/*.db", composition=["Pt", "Pt"], cache_ttl_seconds=1
    )
    assert calls == 1 and len(r1) == 1 and r1 is not r2

    now[0] += 2.0
    r3 = load_reference_structures_cached(
        tmp_path, "run_*/*.db", composition=["Pt", "Pt"], cache_ttl_seconds=1
    )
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
        refreshed = load_reference_structures_cached(
            tmp_path, "run_*/*.db", composition=["Pt", "Pt"], cache_ttl_seconds=1
        )
        assert calls == 3 and len(refreshed) == 2


@pytest.mark.requires_cache_isolation
def test_reference_cache_concurrent_access(tmp_path):
    """Concurrent calls return consistent lengths without errors."""
    _make_run_with_minima(tmp_path, 5)
    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(
            ex.map(
                lambda _: len(
                    load_reference_structures_cached(
                        tmp_path, "run_*/*.db", composition=["Pt", "Pt"]
                    )
                ),
                range(5),
            )
        )
    assert results == [5] * 5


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
    from scgo.metadata.atoms import get_tag

    filtered = helpers.load_previous_run_results(
        base_output_dir=tmp_path,
        composition=["Pt", "Pt"],
        current_run_id="run_003",
    )
    assert len(filtered) == 9
    assert all(get_tag(a, "run_id") != "run_003" for _, a in filtered)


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
        _make_run_with_minima(
            tmp_path,
            5,
            run_id=f"run_{run_idx:03d}",
            base_raw_score=base_score,
        )

    refs = load_reference_structures(
        "run_*/*.db",
        composition=["Pt", "Pt"],
        max_structures=3,
        base_dir=tmp_path,
    )
    assert len(refs) == 3
    energies = [-a.info["key_value_pairs"]["raw_score"] for a in refs]
    assert energies == [5.0, 6.0, 7.0]


@pytest.mark.requires_cache_isolation
def test_reference_cache_distinguishes_empty_composition_from_none(tmp_path):
    """composition=[] and composition=None must not share a cache key."""
    _make_run_with_minima(tmp_path, 2, run_id="run_001")
    empty_refs = load_reference_structures_cached(
        tmp_path, "run_*/*.db", composition=[]
    )
    all_refs = load_reference_structures_cached(
        tmp_path, "run_*/*.db", composition=None
    )
    assert empty_refs == []
    assert len(all_refs) == 2
