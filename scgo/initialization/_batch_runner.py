"""Shared indexed parallel task runner, apportionment, and batch-diagnostics helpers."""

from __future__ import annotations

import contextvars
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
from scgo.utils.parallel_workers import resolve_n_jobs, resolve_n_jobs_for_tasks
from scgo.utils.phase_logging import format_count_summary
from scgo.utils.site_counts import record_atoms_site_types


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
        ordered_seq: list[R] = []
        for idx, item in enumerate(items):
            try:
                ordered_seq.append(worker(idx, item))
            except Exception as exc:
                if not wrap_unexpected or isinstance(
                    exc, (SCGOValidationError, SCGOConfigurationError)
                ):
                    raise
                fail_map = {idx: f"{type(exc).__name__}: {exc}"}
                raise SCGORuntimeError(
                    f"Failed to {failure_context} (1 slot(s), "
                    f"indexes [{idx}]): {fail_map}"
                ) from exc
        return ordered_seq

    ordered_results: list[R | None] = [None] * len(items)
    failures: dict[int, tuple[str, Exception]] = {}
    user_errors: dict[int, SCGOValidationError | SCGOConfigurationError] = {}
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix=thread_name_prefix
    ) as ex:
        futures = {
            ex.submit(contextvars.copy_context().run, worker, idx, item): idx
            for idx, item in enumerate(items)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                ordered_results[idx] = future.result()
            except Exception as exc:
                if not wrap_unexpected:
                    for pending in futures:
                        pending.cancel()
                    raise
                failures[idx] = (f"{type(exc).__name__}: {exc}", exc)
                if isinstance(exc, (SCGOValidationError, SCGOConfigurationError)):
                    user_errors[idx] = exc
    if failures:
        if user_errors:
            raise user_errors[min(user_errors)]
        first_idx = min(failures)
        failure_msgs = {idx: failures[idx][0] for idx in sorted(failures)}
        raise SCGORuntimeError(
            f"Failed to {failure_context} ({len(failures)} slot(s), "
            f"indexes {sorted(failures.keys())}): {failure_msgs}"
        ) from failures[first_idx][1]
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


def default_max_extra_cores(n_structures: int) -> int:
    """Default extra-core retry budget for core-seeded batch placement."""
    return max(4, min(32, int(n_structures) * 2))


def run_parallel_site_counted_tasks[T](
    items: Sequence[T],
    worker: Callable[[int, T, dict[str, int] | None, bool], Atoms | None],
    *,
    n_jobs: int | None,
    batch_site_counts: dict[str, int] | None = None,
    thread_name_prefix: str = "scgo_init",
    failure_context: str = "complete task(s)",
) -> list[Atoms | None]:
    """Run indexed ``Atoms`` tasks with thread-safe ``batch_site_counts`` aggregation."""
    eff_jobs = resolve_n_jobs(n_jobs)
    record_in_worker = eff_jobs == 1
    worker_sc = (
        dict(batch_site_counts)
        if (not record_in_worker and batch_site_counts is not None)
        else batch_site_counts
    )
    results = run_indexed_tasks(
        items,
        lambda idx, item: worker(idx, item, worker_sc, record_in_worker),
        n_jobs=eff_jobs,
        thread_name_prefix=thread_name_prefix,
        failure_context=failure_context,
    )
    if not record_in_worker and batch_site_counts is not None:
        for item in results:
            if item is not None:
                record_atoms_site_types(batch_site_counts, item)
    return results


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
