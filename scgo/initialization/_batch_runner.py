"""Shared indexed parallel task runner, apportionment, and batch-diagnostics helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import cast

from ase import Atoms

from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.utils.parallel_workers import resolve_n_jobs_for_tasks
from scgo.utils.phase_logging import format_count_summary


def run_indexed_tasks[T, R](
    items: Sequence[T],
    worker: Callable[[int, T], R],
    *,
    n_jobs: int | None,
    thread_name_prefix: str = "scgo_init",
    failure_context: str = "complete task(s)",
    wrap_unexpected: bool = True,
) -> list[R]:
    """Run ``worker(idx, item)`` over ``items`` sequentially or in a thread pool."""
    if not items:
        return []
    workers = resolve_n_jobs_for_tasks(n_jobs, len(items))
    if workers == 1:
        return [worker(idx, item) for idx, item in enumerate(items)]

    ordered_results: list[R | None] = [None] * len(items)
    failures: dict[int, str] = {}
    first_failure: BaseException | None = None
    first_user_error: SCGOValidationError | SCGOConfigurationError | None = None
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix=thread_name_prefix
    ) as ex:
        futures = {ex.submit(worker, idx, item): idx for idx, item in enumerate(items)}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                ordered_results[idx] = future.result()
            except Exception as exc:
                if not wrap_unexpected:
                    raise
                failures[idx] = f"{type(exc).__name__}: {exc}"
                if first_failure is None:
                    first_failure = exc
                if first_user_error is None and isinstance(
                    exc, (SCGOValidationError, SCGOConfigurationError)
                ):
                    first_user_error = exc
    if failures:
        if first_user_error is not None:
            raise first_user_error
        raise SCGORuntimeError(
            f"Failed to {failure_context} ({len(failures)} slot(s), "
            f"indexes {sorted(failures.keys())}): {failures}"
        ) from first_failure
    return cast(list[R], ordered_results)


def apportion_largest_remainder[K](
    keys: Sequence[K],
    weights: dict[K, float],
    total: int,
    *,
    caps: dict[K, int] | None = None,
    tie_key: Callable[[K], object] | None = None,
) -> dict[K, int]:
    """Hamilton / largest-remainder integer apportionment of ``total`` across ``keys``."""
    out: dict[K, int] = dict.fromkeys(keys, 0)
    if total <= 0 or not keys:
        return out
    weight_sum = float(sum(max(0.0, weights[k]) for k in keys))
    if weight_sum <= 0.0:
        return out
    raw = {k: (max(0.0, weights[k]) / weight_sum) * total for k in keys}
    for k in keys:
        whole = math.floor(raw[k])
        if caps is not None:
            whole = min(whole, int(caps[k]))
        out[k] = whole
    rem = total - sum(out.values())
    if rem <= 0:
        return out
    idx_map = {k: idx for idx, k in enumerate(keys)}
    order = sorted(
        keys,
        key=lambda k: (
            -(raw[k] - out[k]),
            tie_key(k) if tie_key is not None else idx_map[k],
        ),
    )
    for k in order:
        if rem <= 0:
            break
        if caps is None or out[k] < int(caps[k]):
            out[k] += 1
            rem -= 1
    if rem > 0 and caps is not None:
        for k in keys:
            if rem <= 0:
                break
            room = max(0, int(caps[k]) - out[k])
            take = min(rem, room)
            out[k] += take
            rem -= take
    return out


def validate_fixed_core_symbols(
    fixed_core: Atoms,
    expected_symbols: Sequence[str],
    *,
    label: str = "fixed_core",
) -> None:
    """Raise ``SCGOValidationError`` if ``fixed_core`` symbols do not match ``expected_symbols``."""
    expected = list(expected_symbols)
    actual = list(fixed_core.get_chemical_symbols())
    if actual != expected:
        raise SCGOValidationError(
            f"{label} symbols {actual} do not match expected core composition {expected}."
        )


def emit_site_init_diagnostics(
    n_structures: int,
    batch_site_counts: dict[str, int] | None,
    *,
    verbosity: int = 1,
) -> None:
    """Emit aggregate init diagnostics with optional formatted site-type summary."""
    from .initializers import emit_init_diagnostics

    site_summary = format_count_summary(batch_site_counts) if batch_site_counts else ""
    emit_init_diagnostics(
        n_structures,
        verbosity=verbosity,
        extra=f"site types {site_summary}" if site_summary else "",
    )
