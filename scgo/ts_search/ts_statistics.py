"""Shared transition-state statistics helpers."""

from __future__ import annotations

import math
from typing import Any


def compute_ts_statistics(
    ts_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute consistent success/convergence/barrier statistics."""
    successful_results = [
        result for result in ts_results if result.get("status") == "success"
    ]
    barriers: list[float] = []
    for result in successful_results:
        raw = result.get("barrier_height")
        if raw is None:
            continue
        val = float(raw)
        if math.isfinite(val):
            barriers.append(val)
    successful_count = len(successful_results)
    converged_count = sum(
        1 for result in successful_results if result.get("neb_converged")
    )
    return {
        "total_ts_found": successful_count,
        "converged_ts": converged_count,
        "successful_ts": successful_count,
        "min_barrier": float(min(barriers)) if barriers else None,
        "max_barrier": float(max(barriers)) if barriers else None,
        "avg_barrier": float(sum(barriers) / len(barriers)) if barriers else None,
    }
