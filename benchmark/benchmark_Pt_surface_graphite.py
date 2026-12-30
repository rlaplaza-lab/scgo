#!/usr/bin/env python3
"""Benchmark Pt cluster search on graphite with top-layer slab relaxation.

Mirrors ``benchmark/benchmark_Pt.py`` for a surface system: sweeps Pt cluster
sizes with one seed, runs SCGO over the range, and logs per-size minima from
the campaign. Outputs live under ``benchmark/results/pt_surface_graphite/`` (flat
campaign root; gas-phase benchmarks add a ``{formula}_{backend}_{model}/``
wrapper before ``{path_key}_searches``). See
``benchmark.benchmark_common.PT_SURFACE_GRAPHITE_RESULTS_DIR``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.benchmark_common import (  # noqa: E402
    DEFAULT_CLUSTERS,
    PT_SURFACE_GRAPHITE_RESULTS_DIR,
    add_common_benchmark_cli,
    apply_ga_benchmark_overrides,
    format_ga_profile_lines,
    get_benchmark_params,
    load_latest_ga_profile,
    parse_atom_count,
)
from scgo.runner_api import run_go_campaign  # noqa: E402
from scgo.surface import (  # noqa: E402
    DEFAULT_GRAPHITE_SLAB_LAYERS,
    DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    make_graphite_surface_config,
)
from scgo.utils.helpers import get_system_path_key  # noqa: E402
from scgo.utils.logging import get_logger  # noqa: E402

DEFAULT_OUTPUT_ROOT = PT_SURFACE_GRAPHITE_RESULTS_DIR.resolve()

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Pt-on-graphite SCGO benchmark sweep with top-layer slab relaxation."
        )
    )
    add_common_benchmark_cli(parser)
    parser.set_defaults(niter=6, population_size=24)
    parser.add_argument("--slab-layers", type=int, default=DEFAULT_GRAPHITE_SLAB_LAYERS)
    parser.add_argument(
        "--slab-repeat-xy",
        type=int,
        default=DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
        help="In-plane supercell repeats; default is large enough for Pt4-Pt11 adsorption.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Optional fixed TorchSim batch size override. Default: None "
            "(use TorchSim VRAM autobatching)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = DEFAULT_OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)
    clusters = args.clusters or DEFAULT_CLUSTERS

    surface_config = make_graphite_surface_config(
        slab_layers=args.slab_layers,
        slab_repeat_xy=args.slab_repeat_xy,
    )

    base_params = get_benchmark_params(
        args.seed,
        model_name=args.model_name,
        backend=args.backend,
        uma_task=args.uma_task,
        upet_version=args.upet_version,
        system_type="surface_cluster",
        surface_config=surface_config,
    )
    params = apply_ga_benchmark_overrides(
        base_params,
        niter=args.niter,
        population_size=args.population_size,
        n_jobs_population_init=-2,
        batch_size=args.batch_size,
    )

    t0 = time.perf_counter()

    logger.info("Per-size summary:")
    total_minima = 0
    for formula in clusters:
        n_atoms = parse_atom_count(formula)
        path_key = get_system_path_key(
            ["Pt"] * n_atoms, surface_name=surface_config.name
        )
        results = run_go_campaign(
            [["Pt"] * n_atoms],
            params=params,
            seed=args.seed,
            output_dir=output_root,
            surface_config=surface_config,
            system_type="surface_cluster",
        )
        minima = results.get(path_key, [])
        n_found = len(minima)
        total_minima += n_found
        if n_found == 0:
            logger.info("  %s: 0 minima", path_key)
            continue
        best_energy = minima[0][0]
        logger.info("  %s: %d minima, best E=%.6f eV", path_key, n_found, best_energy)
        profile = load_latest_ga_profile(output_root, path_key)
        if profile:
            for line in format_ga_profile_lines(profile, detailed=True, max_entries=8):
                logger.info("    %s", line)

    logger.info(
        "Finished benchmark. Total minima saved across formulas: %d under %s",
        total_minima,
        output_root,
    )
    elapsed = time.perf_counter() - t0
    logger.info("Benchmark wall time: %.1f s (%s)", elapsed, args.backend)


if __name__ == "__main__":
    main()
