#!/usr/bin/env python3
"""Pt5+2OH on graphite GO + TS (``surface_cluster_adsorbate``).

Uses ``make_hopg_5x5_graphite_surface_config``.
"""

from __future__ import annotations

import os
from pathlib import Path

from ase import Atoms

from scgo import (
    SurfaceSystemConfig,
    get_low_effort_torchsim_ga_params,
    get_low_effort_ts_search_params,
    make_hopg_5x5_graphite_surface_config,
    run_go_ts,
)
from scgo.system_types import GLOptimizerParams, SystemType

COMPOSITION = "Pt5"
SEED = 42
SYSTEM_TYPE: SystemType = "surface_cluster_adsorbate"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "results"
OUTPUT_STEM = "pt5_2oh_graphite"


def _resolve_output_stem() -> str:
    return (
        os.environ.get("SCGO_EXAMPLE_OUTPUT_STEM", OUTPUT_STEM).strip() or OUTPUT_STEM
    )


# Adsorbate bands are expensive (7 images, two-stage climb); keep the cap
# moderate but high enough that the 8 eV IDPP screen still leaves survivors.
MAX_PAIRS = 8
ADSORBATES = [
    Atoms(symbols=["O", "H"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]),
    Atoms(symbols=["O", "H"], positions=[[2.2, 0.0, 0.0], [2.2, 0.0, 0.96]]),
]


def _build_go_params(surface_config: SurfaceSystemConfig) -> GLOptimizerParams:
    go_params = get_low_effort_torchsim_ga_params(
        system_type=SYSTEM_TYPE,
        surface_config=surface_config,
        seed=SEED,
    )
    go_params["connectivity_factor"] = 1.8
    go_params["optimizer_params"]["ga"].update(
        {
            "write_timing_json": True,
            "detailed_timing": True,
        }
    )
    go_params["n_jobs"] = -2
    go_params["freeze_adsorbate_internal_geometry"] = True
    return go_params


def _build_ts_params(surface_config: SurfaceSystemConfig) -> dict:
    ts_params = get_low_effort_ts_search_params(
        system_type=SYSTEM_TYPE,
        surface_config=surface_config,
        seed=SEED,
    )
    ts_params["max_pairs"] = MAX_PAIRS
    ts_params["connectivity_factor"] = 1.8
    ts_params["write_timing_json"] = True
    return ts_params


def main() -> None:
    surface_config = make_hopg_5x5_graphite_surface_config()
    run_go_ts(
        COMPOSITION,
        go_params=_build_go_params(surface_config),
        ts_params=_build_ts_params(surface_config),
        seed=SEED,
        verbosity=1,
        output_root=DEFAULT_OUTPUT_ROOT,
        output_stem=_resolve_output_stem(),
        surface_config=surface_config,
        system_type=SYSTEM_TYPE,
        adsorbates=ADSORBATES,
    )


if __name__ == "__main__":
    main()
