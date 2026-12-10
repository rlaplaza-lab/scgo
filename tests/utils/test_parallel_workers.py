"""Tests for :mod:`scgo.utils.parallel_workers` CPU-parallelism helpers."""

from __future__ import annotations

import os

import pytest

from scgo.exceptions import SCGOValidationError
from scgo.utils import parallel_workers
from scgo.utils.parallel_workers import (
    DEFAULT_N_JOBS,
    inherit_n_jobs,
    resolve_n_jobs_for_tasks,
    resolve_n_jobs_to_workers,
    validate_n_jobs,
)


@pytest.mark.parametrize(
    "stage, top, expected",
    [
        (None, None, None),
        (None, -2, -2),
        (None, 1, 1),
        (1, -2, 1),
        (-2, -2, -2),
        (3, None, 3),
    ],
)
def test_inherit_n_jobs(
    stage: int | None, top: int | None, expected: int | None
) -> None:
    assert inherit_n_jobs(stage, top) == expected


@pytest.mark.parametrize(
    "n_jobs, n_tasks, expected",
    [
        (None, 1, 1),  # None -> default, floor at 1
        (None, 8, DEFAULT_N_JOBS),  # default is 1
        (1, 8, 1),
        (3, 8, 3),
        (3, 2, 2),  # capped at n_tasks
        (-1, 2, 2),  # all CPUs capped at n_tasks
        (-2, 2, 2),
        (-1, 1000, 8),
        (-2, 1000, 7),
    ],
)
def test_resolve_n_jobs_for_tasks(
    monkeypatch: pytest.MonkeyPatch,
    n_jobs: int | None,
    n_tasks: int,
    expected: int,
) -> None:
    monkeypatch.setattr(parallel_workers, "_available_cpu_count", lambda: 8)
    result = resolve_n_jobs_for_tasks(n_jobs, n_tasks)
    assert result == expected
    # Contract: always >= 1 and never more than the number of tasks.
    assert result >= 1
    assert result <= max(1, n_tasks)


@pytest.mark.parametrize("bad_value", [0, -3, True, False, 1.5, 2.0, float("nan"), "2"])
def test_validate_n_jobs_rejects_bad_values(bad_value: object) -> None:
    with pytest.raises(SCGOValidationError, match="n_jobs must be"):
        validate_n_jobs(bad_value)  # type: ignore[arg-type]


def test_resolve_n_jobs_for_tasks_rejects_bad_value() -> None:
    with pytest.raises(SCGOValidationError, match="n_jobs must be -1, -2, or >= 1"):
        resolve_n_jobs_for_tasks(0, 4)


def test_available_cpu_count_prefers_process_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: 4, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert resolve_n_jobs_to_workers(-1) == 4
    assert resolve_n_jobs_to_workers(-2) == 3


def test_available_cpu_count_falls_back_to_sched_getaffinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", None, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert resolve_n_jobs_to_workers(-1) == 3
    assert resolve_n_jobs_to_workers(-2) == 2


def test_available_cpu_count_falls_back_to_os_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", None, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", None, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert resolve_n_jobs_to_workers(-1) == 6
    assert resolve_n_jobs_to_workers(-2) == 5
