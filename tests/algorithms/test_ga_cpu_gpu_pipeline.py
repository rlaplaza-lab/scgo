"""Tests for GA CPU/GPU double-buffer pipeline helpers."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from scgo.algorithms import ga_go
from scgo.algorithms.ga_cpu_gpu_pipeline import (
    GpuRelaxJob,
    GpuRelaxWorker,
    relaxer_supports_cpu_gpu_pipeline,
    run_double_buffered_with_worker,
)
from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer
from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
from tests.helpers import MockRelaxer


def test_relaxer_supports_pipeline_gate():
    assert relaxer_supports_cpu_gpu_pipeline(MockRelaxer()) is False
    assert (
        relaxer_supports_cpu_gpu_pipeline(AseBatchRelaxer(calculator=None, max_steps=1))
        is False
    )
    assert relaxer_supports_cpu_gpu_pipeline(SimpleNamespace(device="cuda")) is False

    class _CudaTs(TorchSimBatchRelaxer):
        pass

    obj = object.__new__(_CudaTs)
    obj.device = "cuda"
    assert relaxer_supports_cpu_gpu_pipeline(obj) is True
    obj.device = "cpu"
    assert relaxer_supports_cpu_gpu_pipeline(obj) is False


def test_double_buffer_overlaps_produce_with_relax() -> None:
    import threading

    barrier = threading.Barrier(2, timeout=2.0)

    class _BarrierRelaxer:
        def __init__(self) -> None:
            self.calls = 0

        def relax_batch(self, prepared):
            self.calls += 1
            if self.calls == 1:
                # Blocks until wave-1 produce runs concurrently on the main thread.
                barrier.wait()
                time.sleep(0.02)
            return [(float(i), a.copy()) for i, a in enumerate(prepared)]

    relaxer = _BarrierRelaxer()
    waves = [
        [Atoms("H", positions=[[0, 0, 0]]), Atoms("H", positions=[[1, 0, 0]])],
        [Atoms("H", positions=[[2, 0, 0]]), Atoms("H", positions=[[3, 0, 0]])],
    ]
    idx = {"i": 0}
    committed: list[int] = []

    def produce():
        i = idx["i"]
        if i >= len(waves):
            return None
        idx["i"] = i + 1
        if i == 1:
            barrier.wait()
            time.sleep(0.02)
        return waves[i]

    worker = GpuRelaxWorker(relaxer)
    try:
        timings = run_double_buffered_with_worker(
            worker=worker,
            produce_wave=produce,
            prepare_batch=lambda batch: [a.copy() for a in batch],
            commit_result=lambda result: committed.append(len(result.originals)),
        )
    finally:
        worker.shutdown()
    assert committed == [2, 2]
    assert timings["overlapped_s"] > 0.0


def test_gpu_relax_worker_propagates_errors():
    class _Boom:
        def relax_batch(self, prepared):
            raise RuntimeError("gpu boom")

    worker = GpuRelaxWorker(_Boom())
    worker.start()
    try:
        atoms = Atoms("H", positions=[[0, 0, 0]])
        worker.submit(GpuRelaxJob(originals=[atoms], prepared=[atoms.copy()]))
        result = worker.wait_result()
        assert result.error is not None
        assert "gpu boom" in str(result.error)
    finally:
        worker.shutdown()


def test_ga_go_mock_relaxer_stays_serial(tmp_path, rng):
    out = Path(tmp_path) / "ga_no_pipe"
    with patch(
        "scgo.algorithms.geneticalgorithm_go_torchsim.GpuRelaxWorker",
        side_effect=AssertionError(
            "GpuRelaxWorker must not be instantiated for mock relaxer"
        ),
    ):
        minima = ga_go(
            composition=["Pt", "Pt", "Pt"],
            output_dir=str(out),
            calculator=EMT(),
            relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
            niter=1,
            population_size=4,
            offspring_fraction=0.5,
            niter_local_relaxation=1,
            batch_size=2,
            n_jobs_offspring=1,
            write_timing_json=True,
            detailed_timing=True,
            rng=rng,
        )
    assert len(minima) >= 1
    timing = json.loads(next(out.rglob("timing.json")).read_text())
    assert len(timing["per_generation"]) == 1
    for gen in timing["per_generation"]:
        assert float(gen["timings_s"].get("pipeline_overlapped_s", 0.0)) == 0.0


def test_gpu_relax_worker_base_exception_does_not_deadlock():
    """BaseException in worker enqueues an error result and exits without hanging."""

    class _FatalError(BaseException):
        pass

    class _BaseExcRelaxer:
        def relax_batch(self, prepared):
            raise _FatalError("fatal worker interrupt")

    worker = GpuRelaxWorker(_BaseExcRelaxer())
    worker.start()
    worker_thread = worker._thread
    assert worker_thread is not None
    try:
        atoms = Atoms("H", positions=[[0, 0, 0]])
        worker.submit(GpuRelaxJob(originals=[atoms], prepared=[atoms.copy()]))
        result = worker.wait_result()
        assert isinstance(result.error, _FatalError)
        assert result.relaxed_results == []
    finally:
        worker.shutdown()
    assert worker._thread is None
    assert not worker_thread.is_alive()


def test_double_buffered_drains_in_flight_job_when_produce_wave_raises():
    """If produce_wave raises while a GPU job is in flight, it is drained cleanly."""
    import pytest

    completed = {"n": 0}

    class _SlowRelaxer:
        def relax_batch(self, prepared):
            time.sleep(0.05)
            completed["n"] += 1
            return [(0.0, a.copy()) for a in prepared]

    calls = {"n": 0}

    def flaky_produce():
        calls["n"] += 1
        if calls["n"] == 1:
            return [Atoms("H", positions=[[0, 0, 0]])]
        raise RuntimeError("produce wave exploded")

    worker = GpuRelaxWorker(_SlowRelaxer())
    try:
        with pytest.raises(RuntimeError, match="produce wave exploded"):
            run_double_buffered_with_worker(
                worker=worker,
                produce_wave=flaky_produce,
                prepare_batch=lambda batch: [a.copy() for a in batch],
                commit_result=lambda _res: None,
            )
        # In-flight job finished and was drained, so worker queues are clean.
        assert completed["n"] == 1
        assert not worker._results
    finally:
        worker.shutdown()
    assert not worker._jobs
    assert not worker._results


def test_pipelined_cuda_ga_updates_population_once_per_generation(
    tmp_path, rng
) -> None:
    """Pipelined CUDA GA collects all waves and calls population.update once per generation."""
    from scgo.ase_ga_patches.population import Population

    update_calls: list[int] = []
    real_update = Population.update

    def _spy_update(self, *args, **kwargs):
        if "new_cand" in kwargs:
            update_calls.append(len(kwargs["new_cand"]))
        return real_update(self, *args, **kwargs)

    with (
        patch(
            "scgo.algorithms.geneticalgorithm_go_torchsim.relaxer_supports_cpu_gpu_pipeline",
            return_value=True,
        ),
        patch.object(Population, "update", _spy_update),
    ):
        ga_go(
            composition=["Pt", "Pt", "Pt"],
            output_dir=str(tmp_path / "ga_pipe_parity"),
            calculator=EMT(),
            relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
            niter=2,
            population_size=6,
            offspring_fraction=1.0,  # n_offspring=6 across 3 waves of batch_size=2
            niter_local_relaxation=1,
            batch_size=2,
            n_jobs_offspring=1,
            verbosity=0,
            rng=rng,
        )

    # Exactly 1 population.update per generation (2 generations -> 2 updates),
    # NOT 3 waves × 2 generations = 6 updates.
    assert len(update_calls) == 2
    assert all(count > 2 for count in update_calls)


def test_ga_go_batch_size_none_reports_no_pipeline_overlap(tmp_path, rng):
    """Scaler default (batch_size=None) must stay on the serial full-batch path."""
    out = Path(tmp_path) / "ga_scaler_serial"
    with (
        patch(
            "scgo.algorithms.geneticalgorithm_go_torchsim.relaxer_supports_cpu_gpu_pipeline",
            return_value=True,
        ),
        patch(
            "scgo.algorithms.geneticalgorithm_go_torchsim.GpuRelaxWorker",
            side_effect=AssertionError("batch_size=None must not spawn GpuRelaxWorker"),
        ),
    ):
        minima = ga_go(
            composition=["Pt", "Pt", "Pt"],
            output_dir=str(out),
            calculator=EMT(),
            relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
            niter=1,
            population_size=8,
            offspring_fraction=0.5,
            niter_local_relaxation=1,
            batch_size=None,
            n_jobs_offspring=1,
            write_timing_json=True,
            detailed_timing=True,
            rng=rng,
        )
    assert len(minima) >= 1
    timing = json.loads(next(out.rglob("timing.json")).read_text())
    assert len(timing["per_generation"]) == 1
    for gen in timing["per_generation"]:
        assert float(gen["timings_s"].get("pipeline_overlapped_s", 0.0)) == 0.0


def test_ga_go_logs_pipeline_enabled_when_gated_on(tmp_path, rng, caplog):
    """With batch_size set and CUDA gate true, log the pipeline enable once."""
    with (
        patch(
            "scgo.algorithms.geneticalgorithm_go_torchsim.relaxer_supports_cpu_gpu_pipeline",
            return_value=True,
        ),
        caplog.at_level(
            logging.INFO,
            logger="scgo.algorithms.geneticalgorithm_go_torchsim",
        ),
    ):
        ga_go(
            composition=["Pt", "Pt", "Pt"],
            output_dir=str(tmp_path / "ga_pipe_log"),
            calculator=EMT(),
            relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
            niter=1,
            population_size=4,
            offspring_fraction=0.5,
            niter_local_relaxation=1,
            batch_size=2,
            n_jobs_offspring=1,
            verbosity=1,
            rng=rng,
        )
    assert caplog.text.count("CPU/GPU offspring pipeline enabled (batch_size=2)") == 1


@pytest.mark.parametrize("use_pipeline", [False, True], ids=["serial", "pipeline"])
def test_ga_pipeline_clean_false_flushes_preexisting_unrelaxed_candidates(
    tmp_path, rng, use_pipeline: bool
) -> None:
    """Resuming (clean=False) drains preexisting unrelaxed rows on both serial and pipeline paths."""
    import ase.db

    from scgo.database import close_data_connection
    from scgo.database.helpers import setup_database
    from scgo.metadata.atoms import set_tags

    out = tmp_path / f"ga_resume_{'pipe' if use_pipeline else 'serial'}"
    out.mkdir()
    db_path = out / "ga_go.db"
    template = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]],
        cell=[15.0, 15.0, 15.0],
    )
    da = setup_database(
        output_dir=out,
        db_filename="ga_go.db",
        atoms_template=template,
        remove_existing=True,
        run_id="resume_run",
    )
    try:
        stale = template.copy()
        stale.positions[2, 2] = 0.5
        set_tags(stale, run_id="resume_run", generation=0)
        da.add_unrelaxed_candidate(stale, description="mutation: rattle")
    finally:
        close_data_connection(da)

    with patch(
        "scgo.algorithms.geneticalgorithm_go_torchsim.relaxer_supports_cpu_gpu_pipeline",
        return_value=use_pipeline,
    ):
        ga_go(
            composition=["Pt", "Pt", "Pt"],
            output_dir=str(out),
            calculator=EMT(),
            relaxer=MockRelaxer(max_steps=1),  # type: ignore[arg-type]
            niter=1,
            population_size=4,
            offspring_fraction=0.5,
            niter_local_relaxation=1,
            batch_size=2 if use_pipeline else None,
            n_jobs_offspring=1,
            run_id="resume_run",
            clean=False,
            verbosity=0,
            rng=rng,
        )

    with ase.db.connect(str(db_path)) as conn:
        relaxed_gaids = {r.gaid for r in conn.select(relaxed=1) if hasattr(r, "gaid")}
        pending = [
            r
            for r in conn.select(relaxed=0)
            if getattr(r, "run_id", None) == "resume_run"
            and getattr(r, "extinct", 0) == 0
            and getattr(r, "gaid", None) not in relaxed_gaids
        ]
    assert pending == []
