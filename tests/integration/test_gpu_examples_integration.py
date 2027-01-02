"""GPU integration tests mirroring examples/ for Kaggle/Modal CI (per-suite).

Each base example case is expanded over MACE, UPET, and UMA calculators. Each
suite collects **only its six cases** via ``test_run_go_ts_gpu_example_smoke_*``.

Budgets come from the shared low-effort presets:
``get_low_effort_torchsim_ga_params`` and ``get_low_effort_ts_search_params``
(~25% of production GA, full production ``neb_steps="auto"`` convergence
physics, default ``CONNECTIVITY_FACTOR=1.2`` with automatic Alvarez vdW
stacking on graphite). Per-case deltas are limited to T4-budgeted ``max_pairs``
(the dominant TS cost lever).

Slabs use the shared HOPG 5×5 × 3-layer preset defaults (~12.3 × 10.7 Å in-plane,
~36.7 Å cell height) so clusters do not self-interact across the cell.

Every case enforces strict chemistry and physics invariants:
- Every returned GO minimum is validated through
  ``validate_structure_for_system_type`` at default ``CONNECTIVITY_FACTOR=1.2``
  (clashes, connectivity, fragment integrity, slab contact, and no burrowing
  below the top slab layer), with ascending energy order, immobile fixed slab
  atoms, and intact frozen adsorbate bond lengths.
- ``require_ts_candidates=True``, ``require_ts_success=True``, and
  ``require_saddle_verified=True`` across **all six system types**: every case
  must produce at least one converged (``final_fmax < 0.05``), interior,
  first-order-verified (``n_imaginary_modes == 1``) saddle strictly above both
  endpoints (``E_TS > max(E_R, E_P)``) with a physically bounded barrier and no
  OOM / silently-dropped bands.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from ase import Atoms

from scgo import (
    get_low_effort_torchsim_ga_params,
    get_low_effort_ts_search_params,
    make_defected_graphite_surface_config,
    make_graphite_surface_config,
    make_n_doped_graphite_surface_config,
    run_go_ts,
)
from scgo.constants import (
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    DEFAULT_UPET_MODEL,
    DEFAULT_UPET_VERSION,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    SystemType,
    get_system_policy,
)
from tests.constants import (
    MLIP_BARRIER_EV,
    MLIP_SURFACE_REARRANGEMENT_BARRIER_EV,
)
from tests.helpers import adsorbates_oh as _adsorbates_oh
from tests.helpers import assert_e2e_go_ts_summary, expected_case_formula

SEED = 42


@dataclass(frozen=True)
class GpuExampleCase:
    system_type: SystemType
    composition: list[str] = field(default_factory=lambda: ["Pt"] * 5)
    surface_config: SurfaceSystemConfig | None = None
    adsorbates: list[Atoms] | None = None
    expected_formula: str | None = None
    freeze_adsorbate_internal_geometry: bool = False
    # Dominant TS cost lever, tuned per case for the Kaggle T4 timeout while
    # keeping full production ``neb_steps="auto"`` convergence on every band.
    max_pairs: int = 4
    extra_ts: dict = field(default_factory=dict)
    expected_mobile_atoms: int = 5
    n_core_mobile: int = 5
    adsorbate_fragment_lengths: list[int] | None = None
    check_supported_binding: bool = True
    # Per-regime physical saddle barrier bounds (eV).
    barrier_range: tuple[float, float] = MLIP_BARRIER_EV
    calculator: str = "MACE"
    calculator_kwargs: dict = field(default_factory=dict)
    require_ts_candidates: bool = True
    require_ts_success: bool = True
    require_saddle_verified: bool = True


def _graphite_config() -> SurfaceSystemConfig:
    return make_graphite_surface_config()


def _defected_graphite_config() -> SurfaceSystemConfig:
    return make_defected_graphite_surface_config(seed=SEED)


def _n_doped_graphite_config() -> SurfaceSystemConfig:
    return make_n_doped_graphite_surface_config(n_dopants=2, seed=SEED)


GPU_EXAMPLE_CASES = [
    # example_pt5_gas.py.
    GpuExampleCase(
        system_type="gas_cluster",
        max_pairs=4,
    ),
    # example_pt5_graphite.py. max_pairs=6 (>4) exercises surface band chunking
    # over parallel_neb_max_bands=4 on GPU.
    GpuExampleCase(
        system_type="surface_cluster",
        surface_config=_graphite_config(),
        max_pairs=6,
        barrier_range=MLIP_SURFACE_REARRANGEMENT_BARRIER_EV,
    ),
    # example_pt5_oh_gas.py.
    GpuExampleCase(
        system_type="gas_cluster_adsorbate",
        adsorbates=_adsorbates_oh(n=1),
        freeze_adsorbate_internal_geometry=True,
        max_pairs=4,
        expected_mobile_atoms=7,
        adsorbate_fragment_lengths=[2],
    ),
    # example_pt5_2oh_graphite.py.
    GpuExampleCase(
        system_type="surface_cluster_adsorbate",
        surface_config=_graphite_config(),
        adsorbates=_adsorbates_oh(n=2),
        freeze_adsorbate_internal_geometry=True,
        max_pairs=6,
        expected_mobile_atoms=9,
        adsorbate_fragment_lengths=[2, 2],
    ),
    # example_defected_graphite.py.
    GpuExampleCase(
        system_type="surface",
        composition=[],
        surface_config=_defected_graphite_config(),
        max_pairs=4,
        expected_mobile_atoms=0,
        n_core_mobile=0,
        check_supported_binding=False,
        barrier_range=MLIP_SURFACE_REARRANGEMENT_BARRIER_EV,
    ),
    # example_n_doped_graphite.py.
    GpuExampleCase(
        system_type="surface_adsorbate",
        composition=[],
        surface_config=_n_doped_graphite_config(),
        adsorbates=_adsorbates_oh(n=1),
        expected_formula="HO",
        freeze_adsorbate_internal_geometry=True,
        max_pairs=4,
        expected_mobile_atoms=2,
        n_core_mobile=0,
        adsorbate_fragment_lengths=[2],
    ),
]

# Each base case is expanded over MACE, UPET, and UMA. The MACE path uses the
# shared low-effort TorchSim preset (the same one examples/ use); UPET and UMA
# use their low-effort mirrors. Kaggle/Modal GPU CI jobs filter by
# ``requires_mace`` or ``requires_upet`` (HuggingFace auth is unavailable there),
# while local GPU runs also exercise the full 6-type UMA matrix via
# ``requires_cuda and requires_uma``.
_CALCULATOR_KWARGS: dict[str, dict[str, str]] = {
    "MACE": {},
    "UPET": {"model_name": DEFAULT_UPET_MODEL, "version": DEFAULT_UPET_VERSION},
    "UMA": {"model_name": DEFAULT_UMA_MODEL, "task_name": DEFAULT_UMA_TASK},
}


def _build_go_params(case: GpuExampleCase):
    # Calculator-specific low-effort GO preset (suite installs only one extra).
    go_params = get_low_effort_torchsim_ga_params(
        case.calculator,
        case.calculator_kwargs or None,
        system_type=case.system_type,
        surface_config=case.surface_config,
        seed=SEED,
    )
    if case.freeze_adsorbate_internal_geometry:
        go_params["freeze_adsorbate_internal_geometry"] = True
    return go_params


def _build_ts_params(case: GpuExampleCase) -> dict:
    ts_params = get_low_effort_ts_search_params(
        case.calculator,
        case.calculator_kwargs or None,
        system_type=case.system_type,
        surface_config=case.surface_config,
        seed=SEED,
        max_pairs=case.max_pairs,
    )
    ts_params.update(case.extra_ts)
    return ts_params


@pytest.mark.parametrize(
    "calculator",
    [
        pytest.param("MACE", marks=pytest.mark.requires_mace),
        pytest.param("UPET", marks=pytest.mark.requires_upet),
        pytest.param("UMA", marks=pytest.mark.requires_uma),
    ],
)
@pytest.mark.parametrize("case", GPU_EXAMPLE_CASES, ids=lambda c: c.system_type)
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_cuda
# Heavy surface GO campaigns straddle the suite-default 3600s per-test cap on a
# T4 (observed 1100s-3600s+ for the identical seed across runs: GPU-nondeterministic
# trajectories diverge). Give every example case explicit headroom instead; the
# worst-case suite total stays below the 3h Kaggle kernel cap.
@pytest.mark.timeout(5400)
def test_run_go_ts_gpu_example_gpu(
    tmp_path: Path, calculator: str, case: GpuExampleCase
) -> None:
    """End-to-end GO+TS for each example system type across MACE, UPET, and UMA."""
    resolved = replace(
        case,
        calculator=calculator,
        calculator_kwargs=dict(_CALCULATOR_KWARGS[calculator]),
    )
    output_dir = tmp_path / f"gpu_{resolved.calculator}_{resolved.system_type}"
    go_params = _build_go_params(resolved)
    # Scope prior-search discovery to this isolated tmp_path campaign so local
    # developer runs never pull stale ./examples/results/**/*.db databases.
    go_params["optimizer_params"]["ga"]["previous_search_glob"] = str(
        output_dir / "**" / "*.db"
    )
    summary = run_go_ts(
        resolved.composition,
        go_params=go_params,
        ts_params=_build_ts_params(resolved),
        seed=SEED,
        verbosity=0,
        output_dir=output_dir,
        system_type=resolved.system_type,
        surface_config=resolved.surface_config,
        adsorbates=resolved.adsorbates,
        log_summary=False,
    )

    assert_e2e_go_ts_summary(
        summary,
        expected_formula=expected_case_formula(resolved),
        expected_mobile_atoms=resolved.expected_mobile_atoms,
        output_dir=output_dir,
        system_type=resolved.system_type,
        surface_config=resolved.surface_config,
        n_core_mobile=resolved.n_core_mobile,
        adsorbates=resolved.adsorbates,
        adsorbate_fragment_lengths=resolved.adsorbate_fragment_lengths,
        connectivity_factor=go_params.get("connectivity_factor"),
        freeze_adsorbate_internal_geometry=resolved.freeze_adsorbate_internal_geometry,
        check_supported_binding=(
            resolved.check_supported_binding
            and resolved.surface_config is not None
            and get_system_policy(
                resolved.system_type
            ).needs_supported_deposit_validation
        ),
        require_ts_candidates=resolved.require_ts_candidates,
        barrier_range=resolved.barrier_range,
        require_ts_success=resolved.require_ts_success,
        require_saddle_verified=resolved.require_saddle_verified,
    )
