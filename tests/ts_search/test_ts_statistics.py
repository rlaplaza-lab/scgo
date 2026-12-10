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


def test_compute_ts_statistics_filters_non_finite_barriers() -> None:
    """Non-finite (NaN / Inf) barriers must not corrupt min/max/avg stats."""
    stats = compute_ts_statistics(
        [
            {
                "status": "success",
                "barrier_height": float("nan"),
                "neb_converged": True,
            },
            {
                "status": "success",
                "barrier_height": float("inf"),
                "neb_converged": True,
            },
            {
                "status": "success",
                "barrier_height": float("-inf"),
                "neb_converged": True,
            },
            {"status": "success", "barrier_height": 0.4, "neb_converged": True},
            {"status": "success", "barrier_height": 0.6, "neb_converged": True},
        ]
    )
    assert stats["successful_ts"] == 5
    assert stats["min_barrier"] == 0.4
    assert stats["max_barrier"] == 0.6
    assert stats["avg_barrier"] == 0.5
