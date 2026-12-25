"""Intra-generation CPU/GPU overlap for TorchSim GA.

Double-buffers offspring construction with batched relaxation on a dedicated
GPU-owning thread. SQLite / population updates stay on the caller thread.

Enabled from the GA only when ``batch_size`` is set; ``batch_size=None`` keeps
one full ``relax_batch`` so TorchSim InFlight stays packed.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

try:
    import torch
except ImportError:  # PyTorch ships with an MLIP extra; EMT runs do not need it.
    torch = None  # type: ignore[assignment]
from ase import Atoms

from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

TORCHSIM_BATCH_SIZE_MISMATCH = "TorchSim relaxer returned mismatched batch size"


def resolve_pipeline_chunk(n_offspring: int, batch_size: int | None) -> int:
    """Wave size for double-buffering: ``batch_size`` if set, else ``n // 2``."""
    n = max(1, int(n_offspring))
    if batch_size is not None:
        return max(1, min(n, int(batch_size)))
    return max(1, n // 2)


def relaxer_supports_cpu_gpu_pipeline(relaxer: Any) -> bool:
    """True for CUDA :class:`TorchSimBatchRelaxer` (not ASE / CPU)."""
    if not isinstance(relaxer, TorchSimBatchRelaxer):
        return False
    dev = relaxer.device
    if dev is None or torch is None:
        return False
    if isinstance(dev, torch.device):
        return bool(dev.type == "cuda")
    if isinstance(dev, str | int):
        return bool(torch.device(dev).type == "cuda")
    return False


@dataclass
class GpuRelaxJob:
    originals: list[Atoms]
    prepared: list[Atoms]


@dataclass
class GpuRelaxResult:
    originals: list[Atoms]
    relaxed_results: list[tuple[float, Atoms]]
    relax_steps: list[int] = field(default_factory=list)
    error: BaseException | None = None
    relax_s: float = 0.0
    t_start: float = 0.0
    t_end: float = 0.0


class _ConditionDeque(deque):  # type: ignore[type-arg]
    """Deque with Queue-compatible ``empty()`` inspection helper."""

    def empty(self) -> bool:
        return len(self) == 0


class GpuRelaxWorker:
    """Thread that owns ``relaxer.relax_batch`` calls for one GA run."""

    _STOP = object()

    def __init__(self, relaxer: Any, max_pending: int = 2) -> None:
        if (
            isinstance(max_pending, bool)
            or not isinstance(max_pending, int)
            or max_pending < 1
        ):
            raise SCGOValidationError(
                f"max_pending must be a positive integer, got {max_pending!r}"
            )
        self._relaxer = relaxer
        self._max_pending = max_pending
        self._cond = threading.Condition()
        self._jobs: _ConditionDeque = _ConditionDeque()
        self._results: _ConditionDeque = _ConditionDeque()
        self._dead = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._cond:
            if self._thread is not None:
                return
            self._dead = False
            self._thread = threading.Thread(
                target=self._run, name="scgo-ga-gpu-relax", daemon=True
            )
            self._thread.start()

    def submit(self, job: GpuRelaxJob) -> None:
        with self._cond:
            if self._thread is None:
                raise SCGORuntimeError("GpuRelaxWorker.submit called before start()")
            while len(self._jobs) >= self._max_pending:
                if self._dead or not self._thread.is_alive():
                    raise SCGORuntimeError(
                        "GpuRelaxWorker thread exited unexpectedly before accepting job"
                    )
                self._cond.wait()
            if self._dead or not self._thread.is_alive():
                raise SCGORuntimeError(
                    "GpuRelaxWorker thread exited unexpectedly before accepting job"
                )
            self._jobs.append(job)
            self._cond.notify_all()

    def wait_result(self) -> GpuRelaxResult:
        with self._cond:
            while not self._results:
                if self._thread is None or self._dead or not self._thread.is_alive():
                    raise SCGORuntimeError(
                        "GpuRelaxWorker thread exited unexpectedly without "
                        "producing a result"
                    )
                self._cond.wait()
            return self._results.popleft()

    def shutdown(self) -> None:
        with self._cond:
            thread = self._thread
            if thread is None:
                return
            while (
                len(self._jobs) >= self._max_pending
                and not self._dead
                and thread.is_alive()
            ):
                self._cond.wait()
            if not self._dead and thread.is_alive():
                self._jobs.append(self._STOP)
                self._cond.notify_all()
        thread.join()
        with self._cond:
            self._thread = None
            self._jobs.clear()
            self._results.clear()
            self._dead = False

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._jobs:
                        self._cond.wait()
                    job = self._jobs.popleft()
                    self._cond.notify_all()
                if job is self._STOP:
                    break
                t_start = perf_counter()
                originals: list[Atoms] = []
                try:
                    if not isinstance(job, GpuRelaxJob):
                        raise SCGORuntimeError(
                            f"GpuRelaxWorker got unexpected job type {type(job)!r}"
                        )
                    originals = job.originals
                    t_start = perf_counter()
                    relaxed = self._relaxer.relax_batch(job.prepared)
                    t_end = perf_counter()
                    if len(relaxed) != len(originals):
                        raise SCGORuntimeError(TORCHSIM_BATCH_SIZE_MISMATCH)
                    relax_steps = list(
                        getattr(self._relaxer, "last_batch_relax_steps", []) or []
                    )
                    res = GpuRelaxResult(
                        originals=originals,
                        relaxed_results=list(relaxed),
                        relax_steps=relax_steps,
                        relax_s=t_end - t_start,
                        t_start=t_start,
                        t_end=t_end,
                    )
                    with self._cond:
                        self._results.append(res)
                        self._cond.notify_all()
                except BaseException as exc:
                    t_end = perf_counter()
                    res = GpuRelaxResult(
                        originals=originals,
                        relaxed_results=[],
                        error=exc,
                        relax_s=t_end - t_start,
                        t_start=t_start,
                        t_end=t_end,
                    )
                    with self._cond:
                        self._results.append(res)
                        self._cond.notify_all()
                    if not isinstance(exc, Exception):
                        break
        finally:
            with self._cond:
                self._dead = True
                self._cond.notify_all()


def run_double_buffered_with_worker(
    *,
    worker: GpuRelaxWorker,
    produce_wave: Callable[[], list[Atoms] | None],
    prepare_batch: Callable[[list[Atoms]], list[Atoms]],
    commit_result: Callable[[GpuRelaxResult], None],
) -> dict[str, float]:
    """Consume wave N on the GPU while producing wave N+1 on the caller thread.

    ``produce_wave`` returns inserted unrelaxed candidates, or ``None`` when
    production is finished. An empty list means no successes this wave.

    Starts ``worker`` if needed; the caller owns shutdown so the same worker
    can be reused across generations of one GA run.
    """
    timings = {
        "produce_s": 0.0,
        "relax_s": 0.0,
        "commit_s": 0.0,
        "wall_s": 0.0,
        "overlapped_s": 0.0,
    }
    wall0 = perf_counter()
    worker.start()
    t0 = perf_counter()
    current = produce_wave()
    timings["produce_s"] += perf_counter() - t0

    while current is not None:
        if not current:
            t0 = perf_counter()
            current = produce_wave()
            timings["produce_s"] += perf_counter() - t0
            continue

        originals = list(current)
        worker.submit(
            GpuRelaxJob(
                originals=originals,
                prepared=prepare_batch(originals),
            )
        )
        try:
            produce_start = perf_counter()
            nxt = produce_wave()
            produce_end = perf_counter()
            timings["produce_s"] += produce_end - produce_start
        except BaseException:
            # Drain the in-flight GPU job so the worker queue stays aligned
            # before propagating the production failure.
            try:
                worker.wait_result()
            except SCGORuntimeError as drain_exc:
                logger.warning(
                    "Failed to drain in-flight GPU relax job after production "
                    "error: %s",
                    drain_exc,
                )
            raise

        result = worker.wait_result()
        timings["relax_s"] += result.relax_s
        timings["overlapped_s"] += max(
            0.0, min(produce_end, result.t_end) - max(produce_start, result.t_start)
        )
        if result.error is not None:
            raise result.error
        t0 = perf_counter()
        commit_result(result)
        timings["commit_s"] += perf_counter() - t0
        current = nxt

    timings["wall_s"] = perf_counter() - wall0
    return timings
