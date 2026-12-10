"""Intra-generation CPU/GPU overlap for TorchSim GA.

Double-buffers offspring construction with batched relaxation on a dedicated
GPU-owning thread. SQLite / population updates stay on the caller thread.

Enabled from the GA only when ``batch_size`` is set; ``batch_size=None`` keeps
one full ``relax_batch`` so TorchSim InFlight stays packed.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from time import perf_counter
from typing import Any

try:
    import torch
except ImportError:  # PyTorch ships with an MLIP extra; EMT runs do not need it.
    torch = None  # type: ignore[assignment]
from ase import Atoms

from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
from scgo.exceptions import SCGORuntimeError, SCGOValidationError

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
    error: BaseException | None = None
    relax_s: float = 0.0


class GpuRelaxWorker:
    """Thread that owns ``relaxer.relax_batch`` calls for one GA run."""

    _STOP = object()
    _POLL_TIMEOUT_S = 0.5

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
        self._jobs: queue.Queue[Any] = queue.Queue(maxsize=self._max_pending)
        self._results: queue.Queue[GpuRelaxResult] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="scgo-ga-gpu-relax", daemon=True
        )
        self._thread.start()

    def submit(self, job: GpuRelaxJob) -> None:
        if self._thread is None:
            raise SCGORuntimeError("GpuRelaxWorker.submit called before start()")
        while True:
            if not self._thread.is_alive():
                raise SCGORuntimeError(
                    "GpuRelaxWorker thread exited unexpectedly before accepting job"
                )
            try:
                self._jobs.put(job, timeout=self._POLL_TIMEOUT_S)
                return
            except queue.Full:
                continue

    def wait_result(self) -> GpuRelaxResult:
        while True:
            try:
                return self._results.get(timeout=self._POLL_TIMEOUT_S)
            except queue.Empty:
                if self._thread is None or not self._thread.is_alive():
                    try:
                        return self._results.get_nowait()
                    except queue.Empty as exc:
                        raise SCGORuntimeError(
                            "GpuRelaxWorker thread exited unexpectedly without "
                            "producing a result"
                        ) from exc

    def shutdown(self) -> None:
        if self._thread is None:
            return
        while self._thread.is_alive():
            try:
                self._jobs.put(self._STOP, timeout=self._POLL_TIMEOUT_S)
                break
            except queue.Full:
                continue
        self._thread.join()
        self._thread = None
        self._jobs = queue.Queue(maxsize=self._max_pending)
        self._results = queue.Queue()

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is self._STOP:
                break
            t0 = perf_counter()
            originals: list[Atoms] = []
            try:
                if not isinstance(job, GpuRelaxJob):
                    raise SCGORuntimeError(
                        f"GpuRelaxWorker got unexpected job type {type(job)!r}"
                    )
                originals = job.originals
                relaxed = self._relaxer.relax_batch(job.prepared)
                if len(relaxed) != len(originals):
                    raise SCGORuntimeError(TORCHSIM_BATCH_SIZE_MISMATCH)
                self._results.put(
                    GpuRelaxResult(
                        originals=originals,
                        relaxed_results=list(relaxed),
                        relax_s=perf_counter() - t0,
                    )
                )
            except BaseException as exc:
                self._results.put(
                    GpuRelaxResult(
                        originals=originals,
                        relaxed_results=[],
                        error=exc,
                        relax_s=perf_counter() - t0,
                    )
                )
                if not isinstance(exc, Exception):
                    break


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
            t0 = perf_counter()
            nxt = produce_wave()
            produce_s = perf_counter() - t0
            timings["produce_s"] += produce_s
        except BaseException:
            # Drain the in-flight GPU job so the worker queue stays aligned
            # before propagating the production failure.
            with suppress(Exception):
                worker.wait_result()
            raise

        result = worker.wait_result()
        timings["relax_s"] += result.relax_s
        timings["overlapped_s"] += min(result.relax_s, produce_s)
        if result.error is not None:
            raise result.error
        t0 = perf_counter()
        commit_result(result)
        timings["commit_s"] += perf_counter() - t0
        current = nxt

    timings["wall_s"] = perf_counter() - wall0
    return timings
