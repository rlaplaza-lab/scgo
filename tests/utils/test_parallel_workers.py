"""Tests for :mod:`scgo.utils.parallel_workers` CPU-parallelism helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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


@pytest.mark.parametrize(
    ("proc_cpu", "affinity", "cpu_cnt", "exp_all", "exp_minus_one"),
    [
        (lambda: 4, None, 64, 4, 3),
        (None, lambda _pid: {0, 1, 2}, 64, 3, 2),
        (None, None, 6, 6, 5),
    ],
    ids=["process_cpu_count", "sched_getaffinity", "os_cpu_count"],
)
def test_available_cpu_count_fallback_chain(
    monkeypatch: pytest.MonkeyPatch,
    proc_cpu: Any,
    affinity: Any,
    cpu_cnt: int,
    exp_all: int,
    exp_minus_one: int,
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", proc_cpu, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", affinity, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: cpu_cnt)
    assert resolve_n_jobs_to_workers(-1) == exp_all
    assert resolve_n_jobs_to_workers(-2) == exp_minus_one


def test_read_cgroup_cpu_quota_v2_v1_and_unbounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_read_cgroup_cpu_quota parses cgroup v2 cpu.max, v1 cfs quota/period, and max/missing."""
    from scgo.utils import parallel_workers as pw

    real_path = Path
    fake_proc = tmp_path / "proc_self_cgroup"
    fake_root = tmp_path / "sys_fs_cgroup"
    fake_root.mkdir()

    def _redirect_path(p: str) -> Path:
        if p == "/proc/self/cgroup":
            return fake_proc
        if p == "/sys/fs/cgroup":
            return fake_root
        return real_path(p)

    monkeypatch.setattr(pw, "Path", _redirect_path)

    # Missing proc/cgroup files -> unbounded (None).
    assert pw._read_cgroup_cpu_quota() is None

    # cgroup v2 numeric quota: 250000 / 100000 -> 2 CPUs.
    sub_v2 = fake_root / "job1"
    sub_v2.mkdir()
    (sub_v2 / "cpu.max").write_text("250000 100000\n", encoding="utf-8")
    fake_proc.write_text("0::/job1\n", encoding="utf-8")
    assert pw._read_cgroup_cpu_quota() == 2

    # cgroup v2 "max" -> unbounded (None).
    (sub_v2 / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert pw._read_cgroup_cpu_quota() is None

    # cgroup v1 cfs_quota_us / cfs_period_us: 300000 / 100000 -> 3 CPUs.
    v1_dir = fake_root / "cpu" / "slice1"
    v1_dir.mkdir(parents=True)
    (v1_dir / "cpu.cfs_quota_us").write_text("300000\n", encoding="utf-8")
    (v1_dir / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    fake_proc.write_text("2:cpu:/slice1\n", encoding="utf-8")
    assert pw._read_cgroup_cpu_quota() == 3
