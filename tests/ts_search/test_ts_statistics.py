"""Unit tests for shared TS statistics helpers."""

from __future__ import annotations

from scgo.ts_search.ts_statistics import compute_ts_statistics


def test_compute_ts_statistics_requires_explicit_success_status() -> None:
    """Rows missing ``status`` must not be treated as successful."""
    stats = compute_ts_statistics(
        [
            {"barrier_height": 0.5, "neb_converged": True},
            {"status": "failed", "barrier_height": 0.1},
            {"status": "success", "barrier_height": 0.2, "neb_converged": True},
        ]
    )
    assert stats["successful_ts"] == 1
    assert stats["converged_ts"] == 1
    assert stats["min_barrier"] == 0.2
    assert stats["max_barrier"] == 0.2
    assert stats["avg_barrier"] == 0.2
