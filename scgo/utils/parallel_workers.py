"""Central knob resolving ``n_jobs`` style parallelism (-1 / -2 / positive).

This module owns the single project-wide parallelism default. Library entry
points take ``n_jobs: int | None = None`` and weave the default in through
:func:`resolve_n_jobs`, instead of repeating a literal default in every
signature, so the default can be changed in exactly one place.

**One knob, several CPU stages.** Runner ``params`` carry a single top-level
``n_jobs`` that every CPU-bound stage inherits: GA population initialization,
GA offspring construction, and post-GO Hessian/force validation. The per-stage
keys (``optimizer_params["ga"]["n_jobs_population_init"]``,
``optimizer_params["ga"]["n_jobs_offspring"]``, and top-level
``validation_n_jobs``) stay available as overrides: ``None`` means "inherit the
top-level ``n_jobs``", any explicit value wins for that stage only. That
cascade is applied with :func:`inherit_n_jobs`. GPU/TorchSim NEB batching
(``use_parallel_neb`` / ``parallel_neb_max_*``) is a separate, unrelated knob.

Call sites that own a pool convert the resolved setting into a concrete worker
count with :func:`resolve_n_jobs_for_tasks`, which also caps the pool at the
number of tasks so small batches never spawn idle workers.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.utils.validation import validate_int_bounds

DEFAULT_N_JOBS = 1
"""Project-wide parallelism default.

Single-threaded unless the user opts in. This mirrors the convention used by
scikit-learn / joblib (``n_jobs=None`` means one worker), so the library never
silently oversubscribes the host by spawning one worker per logical CPU on top of
the internal BLAS / MACE / TorchSIM thread pools. Callers that want parallelism
pass ``-1`` (all CPUs) or ``-2`` (all CPUs except one) explicitly, or set their
own worker count.
"""


def _read_cgroup_cpu_quota() -> int | None:
    """Return integer CPU quota from Linux cgroup v2 or v1, or ``None`` if unbounded."""
    limits: list[int] = []
    v2_paths: list[Path] = []
    v1_dirs: list[Path] = []
    root = Path("/sys/fs/cgroup")
    if (proc := Path("/proc/self/cgroup")).is_file():
        try:
            for line in proc.read_text(encoding="utf-8").splitlines():
                hier, ctrl, rel = (line.split(":", 2) + ["", ""])[:3]
                rel_p = rel.lstrip("/")
                if hier == "0" and not ctrl:
                    cur = root / rel_p if rel_p else root
                    while True:
                        v2_paths.append(cur / "cpu.max")
                        if cur in (root, cur.parent):
                            break
                        cur = cur.parent
                elif "cpu" in ctrl.split(","):
                    v1_dirs.extend(
                        b / rel_p if rel_p else b
                        for b in (root / "cpu", root / "cpu,cpuacct")
                        if b.is_dir()
                    )
        except OSError:
            pass

    for p in v2_paths or [root / "cpu.max"]:
        try:
            toks = p.read_text(encoding="utf-8").split()
            if (
                len(toks) >= 2
                and toks[0] != "max"
                and int(toks[0]) > 0
                and int(toks[1]) > 0
            ):
                limits.append(max(1, math.floor(int(toks[0]) / int(toks[1]))))
        except (OSError, ValueError):
            pass

    if not limits:
        for d in v1_dirs or [root / "cpu"]:
            try:
                q = int((d / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
                per = int((d / "cpu.cfs_period_us").read_text(encoding="utf-8").strip())
                if q > 0 and per > 0:
                    limits.append(max(1, math.floor(q / per)))
            except (OSError, ValueError):
                pass
    return min(limits) if limits else None


def _available_cpu_count() -> int:
    """Return usable CPU count respecting process affinity, cgroup, and SLURM limits."""
    avail: int | None = None
    if (
        callable(pcc := getattr(os, "process_cpu_count", None))
        and isinstance(cnt := pcc(), int)
        and cnt >= 1
    ):
        avail = cnt
    if avail is None and callable(sga := getattr(os, "sched_getaffinity", None)):
        try:
            if aff := sga(0):
                avail = len(aff)
        except OSError:
            pass
    avail = avail or os.cpu_count() or 1
    if (cg := _read_cgroup_cpu_quota()) is not None:
        avail = min(avail, cg)
    try:
        if (slurm := int(os.environ.get("SLURM_CPUS_PER_TASK", "").strip())) >= 1:
            avail = min(avail, slurm)
    except ValueError:
        pass
    return max(1, int(avail))


def validate_n_jobs(n_jobs: int, name: str = "n_jobs") -> None:
    """Reject ``n_jobs`` values outside non-bool integers ``-1``, ``-2``, or ``>= 1``.

    Raises:
        SCGOValidationError: If ``n_jobs`` is not a supported value.
    """
    try:
        value = validate_int_bounds(name, n_jobs)
    except SCGOValidationError as exc:
        raise SCGOValidationError(
            f"{name} must be an integer (-1, -2, or >= 1), got {n_jobs!r}"
        ) from exc
    if value not in (-1, -2) and value < 1:
        raise SCGOValidationError(f"{name} must be -1, -2, or >= 1, got {n_jobs}")


def resolve_n_jobs(n_jobs: int | None, name: str = "n_jobs") -> int:
    """Resolve an optional ``n_jobs`` to a concrete, validated setting.

    ``None`` means "use the project default" (``DEFAULT_N_JOBS``); any
    other value is validated and returned as a Python ``int``.

    Raises:
        SCGOValidationError: If ``n_jobs`` is not ``None``, ``-1``, ``-2``, or
            ``>= 1``.
    """
    if n_jobs is None:
        return DEFAULT_N_JOBS
    validate_n_jobs(n_jobs, name)
    return int(n_jobs)


def resolve_n_jobs_to_workers(n_jobs: int | None, *, name: str = "n_jobs") -> int:
    """Map batch-parallel ``n_jobs`` to a concrete worker count (``>= 1``).

    Semantics match :func:`~scgo.initialization.create_initial_cluster_batch`:

    - ``None``: the project default (``DEFAULT_N_JOBS``).
    - ``1``: sequential (callers using ``max_workers == 1`` stay single-threaded).
    - ``> 1``: use that many workers.
    - ``-1``: all available CPUs (respecting CPU affinity / cgroup limits).
    - ``-2``: all available CPUs except one.

    Raises:
        SCGOValidationError: If ``n_jobs`` is not ``None``, ``-1``, ``-2``, or
            ``>= 1``.
    """
    resolved = resolve_n_jobs(n_jobs, name)
    cpu = _available_cpu_count()
    if resolved == -1:
        return cpu
    if resolved == -2:
        return max(1, cpu - 1)
    return resolved


def inherit_n_jobs(stage_value: int | None, top_level_value: int | None) -> int | None:
    """Apply the per-stage override / top-level ``n_jobs`` inheritance rule.

    Args:
        stage_value: Per-stage setting (e.g. ``n_jobs_population_init``).
            ``None`` means "inherit".
        top_level_value: Top-level ``params["n_jobs"]``, itself possibly ``None``.

    Returns:
        ``stage_value`` when it is set, otherwise ``top_level_value``. The result
        may be ``None``, which downstream :func:`resolve_n_jobs` turns into
        ``DEFAULT_N_JOBS``.
    """
    return stage_value if stage_value is not None else top_level_value


def resolve_n_jobs_for_tasks(
    n_jobs: int | None, n_tasks: int, *, name: str = "n_jobs"
) -> int:
    """Resolve ``n_jobs`` to a worker count for ``n_tasks`` queued tasks.

    Wraps :func:`resolve_n_jobs_to_workers` with the cap every pool owner needs:
    never start more workers than there are tasks, and never fewer than one.

    Args:
        n_jobs: Parallelism setting (``None`` uses ``DEFAULT_N_JOBS``).
        n_tasks: Number of tasks about to be dispatched.
        name: Parameter name reported in validation errors.

    Returns:
        Worker count in ``[1, max(1, n_tasks)]``.

    Raises:
        SCGOValidationError: If ``n_jobs`` is not ``None``, ``-1``, ``-2``, or
            ``>= 1``.
    """
    return max(1, min(resolve_n_jobs_to_workers(n_jobs, name=name), max(1, n_tasks)))
