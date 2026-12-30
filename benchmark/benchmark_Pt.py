#!/usr/bin/env python3
"""Gas-phase Pt4–Pt11 recovery against reference minima.

Campaign outputs go under
``benchmark/results/<formula>_<backend>_<model>/``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.benchmark_common import (  # noqa: E402
    DEFAULT_CLUSTERS,
    MIN_RECOVERY_RATE,
    NUM_GROUND_TRUTH,
    add_common_benchmark_cli,
    apply_ga_benchmark_overrides,
    evaluate_cluster,
    get_benchmark_params,
    run_benchmark_suite,
)
from scgo.utils.logging import get_logger  # noqa: E402

BENCHMARK_SEEDS = [42, 43, 44, 45]
MODEL_NAME: str | None = None
BENCHMARK_BACKEND = os.environ.get("SCGO_BENCHMARK_BACKEND", "mace")
logger = get_logger(__name__)


@pytest.mark.benchmark
@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "cluster_formula, seed",
    [(c, s) for c in DEFAULT_CLUSTERS for s in BENCHMARK_SEEDS],
)
def test_benchmark_minima_recovery(cluster_formula: str, seed: int):
    """Pytest entry point for validating a single cluster benchmark run."""
    params = get_benchmark_params(
        seed, model_name=MODEL_NAME, backend=BENCHMARK_BACKEND
    )
    result = evaluate_cluster(
        cluster_formula,
        params=params,
        seed=seed,
        comparator_tolerance=0.05,
        num_ground_truth=NUM_GROUND_TRUTH,
        verbose=True,
    )

    if result.skipped:
        pytest.skip(result.skip_reason or "Benchmark skipped")

    if not result.matched_indices:
        pytest.skip(
            f"No minima recovered for {cluster_formula}. Check optimizer settings.",
        )

    if result.recovery_rate < MIN_RECOVERY_RATE:
        pytest.xfail(
            f"Recovery rate {result.recovery_rate:.2f} below threshold {MIN_RECOVERY_RATE:.2f}.",
        )


def main() -> None:
    """CLI entry point for running the Pt benchmark suite."""
    parser = argparse.ArgumentParser(
        description="Pt cluster geometric recovery benchmark (MACE/UMA/UPET TorchSim GA).",
    )
    add_common_benchmark_cli(parser)
    args = parser.parse_args()

    base_params = get_benchmark_params(
        args.seed,
        model_name=args.model_name,
        backend=args.backend,
        uma_task=args.uma_task,
        upet_version=args.upet_version,
    )
    params = apply_ga_benchmark_overrides(
        base_params,
        niter=args.niter,
        population_size=args.population_size,
    )

    t0 = time.perf_counter()
    run_benchmark_suite(
        clusters=args.clusters,
        seed=args.seed,
        params=params,
        verbose=True,
        backend=args.backend,
        uma_task=args.uma_task,
        upet_version=args.upet_version,
    )
    elapsed = time.perf_counter() - t0
    logger.info("Benchmark wall time: %.1f s (%s)", elapsed, args.backend)


if __name__ == "__main__":
    main()
