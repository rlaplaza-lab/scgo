"""Parameter presets for SCGO campaigns."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import cache
from typing import Any, cast

from scgo.calculators.dispersion import (
    MATPES_R2SCAN_MODEL,
    R2SCAN_DISPERSION_XC,
    drop_mace_dispersion_unless_matpes,
)
from scgo.calculators.torchsim_params import build_torchsim_params
from scgo.constants import (
    DEFAULT_BH_MOVE_FRACTION,
    DEFAULT_BINDING_PENETRATION_TOLERANCE_A,
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_DIVERSITY_MAX_REFERENCES,
    DEFAULT_DIVERSITY_UPDATE_INTERVAL,
    DEFAULT_ENERGY_GAP_ADSORBATE_EV,
    DEFAULT_ENERGY_GAP_CLUSTER_EV,
    DEFAULT_ENERGY_GAP_SURFACE_EV,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_GA_AGGRESSIVE_BURST_MULTIPLIER,
    DEFAULT_GA_EARLY_STOPPING_NITER,
    DEFAULT_GA_MAX_MUTATION_PROBABILITY,
    DEFAULT_GA_MUTATION_PROBABILITY,
    DEFAULT_GA_OFFSPRING_FRACTION,
    DEFAULT_GA_STAGNATION_FULL_TRIGGER,
    DEFAULT_GA_STAGNATION_TRIGGER,
    DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    DEFAULT_NEB_INTERPOLATION_BOND_TOLERANCE_A,
    DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    DEFAULT_NEB_TANGENT_METHOD,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    DEFAULT_UPET_MODEL,
    DEFAULT_UPET_VERSION,
    HESSIAN_MAX_MOBILE,
    MAX_SPURIOUS_NEB_BARRIER_EV,
    MAX_SPURIOUS_SURFACE_NEB_BARRIER_EV,
    SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
    normalize_calculator_name,
)
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import SCGOValidationError
from scgo.initialization.initialization_config import (
    CLASH_HARD_CAP_FACTOR,
    VACUUM_DEFAULT,
)
from scgo.pair_selection_defaults import pair_selection_param_defaults
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    CalculatorKwargs,
    GLOptimizerParams,
    OptimizerSlotParams,
    SystemType,
    get_system_policy,
    validate_system_type_settings,
)
from scgo.utils.parallel_workers import DEFAULT_N_JOBS
from scgo.utils.torchsim_policy import _normalized_name_supports_torchsim_batched_neb
from scgo.utils.validation import as_int_like

# Available MACE model names for use in calculator_kwargs["model_name"]
AVAILABLE_MACE_MODELS: tuple[str, ...] = (
    MATPES_R2SCAN_MODEL,  # r2scan variant (default in MACE class)
    "mace_mp_small",  # Small MACE-MP
    "mace_mpa_medium",  # Medium MACE-MPA
    "mace_off_small",  # Small MACE-OFF
)

# Common fairchem pretrained names (see fairchem.core.calculate.pretrained_mlip)
AVAILABLE_UMA_MODELS: tuple[str, ...] = (
    DEFAULT_UMA_MODEL,
    "uma-s-1p2",
    "uma-s-1p1",
    "uma-m-1p1",
    "uma-s-1p2p1-ft-d4rev",  # omol only; dispersion is already in the labels
    "uma-s-1p2p1-ft-r2scan",  # omat only; non-magnetic, no D3 in SCGO
)

# Common UPET model identifiers (see upet.list_upet)
AVAILABLE_UPET_MODELS: tuple[str, ...] = (
    DEFAULT_UPET_MODEL,
    "pet-mad-xs",
    "pet-oam-xl",
    "pet-omat-s",
    "pet-spice-s",
)

__all__ = [
    "AVAILABLE_MACE_MODELS",
    "AVAILABLE_UMA_MODELS",
    "AVAILABLE_UPET_MODELS",
    "HESSIAN_MAX_MOBILE",
    "TS_DEFAULTS_BY_SYSTEM_TYPE",
    "TS_NEB_FMAX",
    "TS_POSTPROCESS_DEFAULTS",
    "default_calculator_kwargs",
    "default_energy_gap_threshold",
    "default_params_top_level_keys",
    "get_default_params",
    "get_default_uma_params",
    "get_default_upet_params",
    "get_diversity_params",
    "get_high_energy_params",
    "get_low_effort_torchsim_ga_params",
    "get_low_effort_ts_search_params",
    "get_low_effort_uma_ga_params",
    "get_low_effort_upet_ga_params",
    "get_minimal_ga_params",
    "get_testing_params",
    "get_torchsim_ga_params",
    "get_ts_defaults",
    "get_ts_search_params",
    "get_uma_ga_benchmark_params",
    "get_upet_ga_benchmark_params",
]


# Shared NEB force tolerance for every system type. Pairing / climb / springs /
# step budgets may differ by type; force convergence must not.
# 0.05 eV/Å matches DEFAULT_FMAX_THRESHOLD and ensures climbing NEB eliminates
# spurious perpendicular negative modes into true first-order saddles.
TS_NEB_FMAX: float = DEFAULT_FMAX_THRESHOLD

# Production benchmark GA budget reference and high-energy BH Metropolis scale.
_BENCHMARK_GA_NITER: int = 10
_BENCHMARK_GA_POPULATION_SIZE: int = 50
_BENCHMARK_GA_NITER_LOCAL_RELAXATION: int = 200
_HIGH_ENERGY_BH_TEMPERATURE_EV: float = 2.0

_RELAXER_KIND_BY_CALCULATOR: dict[str, str] = {
    "MACE": "mace",
    "UMA": "fairchem",
    "UPET": "upet",
}

# --- Low-effort ("~25% of production") preset knobs -------------------------
# Consumed by `get_low_effort_torchsim_ga_params` / `get_low_effort_ts_search_params`.
# These are the single tuning surface for the examples and the Kaggle GPU CI
# matrix, which both build their params from those two functions.

# GA generations / population, scaled from the production benchmark reference
# in `_get_base_ga_benchmark_params` (niter=10, population_size=50).
_LOW_EFFORT_GA_NITER: int = 3
_LOW_EFFORT_GA_POPULATION_SIZE: int = 13
# Local relaxation steps per candidate. Surface system types keep
# `SURFACE_GA_MIN_LOCAL_RELAX_STEPS` (400) explicitly so the preset dict
# reflects the actual runtime relaxation budget. Bare gas clusters converge
# stiff metal bonds within 70 FIRE steps, whereas gas-phase cluster+adsorbate
# systems need 200 steps for soft adsorbate rotational/wagging modes to reach
# stationary minima before NEB.
_LOW_EFFORT_GA_NITER_LOCAL_RELAXATION: int = 70
_LOW_EFFORT_ADSORBATE_GA_NITER_LOCAL_RELAXATION: int = 200

# Default pair cap for low-effort TS searches. Each band keeps production
# ``neb_steps="auto"`` convergence physics; ``max_pairs`` is the principled TS
# budget lever.
_LOW_EFFORT_TS_MAX_PAIRS: int = 6

# Per-system-type NEB defaults consumed by `get_ts_search_params` and
# `coerce_ts_params_to_runner_kwargs`. Keep `neb_interpolation_mic` coherent with
# `SystemPolicy.neb_force_mic` (enforced in tests via
# ``assert defaults["neb_interpolation_mic"] is policy.neb_force_mic``).
# Other knobs (n_images, steps, climb, alignment, pairing gates, ...) are
# independent per type.
# ``neb_fmax`` / ``torchsim_fmax`` are always ``TS_NEB_FMAX`` (enforced in tests).
_GAS_TS_NEB_DEFAULTS: dict[str, Any] = {
    "neb_align_endpoints": True,
    "neb_interpolation_mic": False,
    "neb_surface_cell_remap": False,
    "neb_surface_max_lattice_shift": DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
    "neb_n_images": "auto",
    "neb_spring_constant": "auto",
    "neb_fmax": TS_NEB_FMAX,
    "neb_steps": "auto",
    "neb_climb": True,
    "neb_perturb_sigma": 0.0,
    "neb_interpolation_method": "idpp",
    "neb_tangent_method": DEFAULT_NEB_TANGENT_METHOD,
    "torchsim_fmax": TS_NEB_FMAX,
    "torchsim_max_steps": "auto",
    "max_endpoint_mismatch": None,
    "neb_prescreen_clash_distance": CLASH_HARD_CAP_FACTOR,
    "min_saddle_prominence": DEFAULT_MIN_SADDLE_PROMINENCE_EV,
    "neb_max_spurious_barrier": MAX_SPURIOUS_NEB_BARRIER_EV,
    "binding_penetration_tolerance_a": DEFAULT_BINDING_PENETRATION_TOLERANCE_A,
    "layer_cluster_threshold_ang": "auto",
    "neb_interpolation_bond_tolerance_a": DEFAULT_NEB_INTERPOLATION_BOND_TOLERANCE_A,
    "parallel_neb_max_bands": None,
    "parallel_neb_max_batch_atoms": "auto",
}

_SURFACE_TS_NEB_DEFAULTS: dict[str, Any] = {
    **_GAS_TS_NEB_DEFAULTS,
    "neb_interpolation_mic": True,
    "neb_surface_cell_remap": True,
    "max_endpoint_mismatch": "auto",
}

_SURFACE_REARRANGEMENT_TS_NEB_DEFAULTS: dict[str, Any] = {
    **_SURFACE_TS_NEB_DEFAULTS,
    "neb_max_spurious_barrier": MAX_SPURIOUS_SURFACE_NEB_BARRIER_EV,
}

_GAS_ADSORBATE_TS_NEB_DEFAULTS: dict[str, Any] = {
    **_GAS_TS_NEB_DEFAULTS,
    "max_endpoint_mismatch": "auto",
}

TS_DEFAULTS_BY_SYSTEM_TYPE: dict[SystemType, dict[str, Any]] = {
    "gas_cluster": dict(_GAS_TS_NEB_DEFAULTS),
    "gas_cluster_adsorbate": dict(_GAS_ADSORBATE_TS_NEB_DEFAULTS),
    "surface_cluster": dict(_SURFACE_REARRANGEMENT_TS_NEB_DEFAULTS),
    "surface_cluster_adsorbate": dict(_SURFACE_TS_NEB_DEFAULTS),
    "surface": dict(_SURFACE_REARRANGEMENT_TS_NEB_DEFAULTS),
    "surface_adsorbate": dict(_SURFACE_TS_NEB_DEFAULTS),
}


@cache
def _get_default_params_template() -> GLOptimizerParams:
    """Return the default SCGO parameter dictionary template.

    This is a cached function to avoid recreating the large dict on every call.
    Thread-safe and immutable pattern.
    """
    base_slot: dict[str, Any] = {
        "optimizer": "FIRE",
        "fmax": DEFAULT_FMAX_THRESHOLD,
        "niter_local_relaxation": "auto",
        "energy_tolerance": "auto",
        "comparator_tol": DEFAULT_COMPARATOR_TOL,
        "comparator_pair_cor_max": "auto",
        "comparator_n_top": None,
    }
    fitness_slot: dict[str, Any] = {
        **base_slot,
        "niter": "auto",
        "comparator_component_weights": None,
        "comparator_cross_weight": DEFAULT_CROSS_WEIGHT,
        "fitness_strategy": None,  # None = inherit from top-level
        "diversity_reference_db": None,  # For diversity strategy
        "diversity_max_references": None,  # None = inherit from top-level
        "diversity_update_interval": None,  # None = inherit from top-level
    }
    return {
        "validate_with_hessian": False,
        "calculator": "MACE",
        "seed": None,  # Will be overridden by function parameter
        "calculator_kwargs": cast(CalculatorKwargs, default_calculator_kwargs("MACE")),
        "fmax_threshold": DEFAULT_FMAX_THRESHOLD,
        "check_hessian": True,
        "imag_freq_threshold": "auto",
        "n_jobs": DEFAULT_N_JOBS,  # Single CPU knob (see DEFAULT_N_JOBS); opt in with -1/-2
        "tag_final_minima": True,
        "connectivity_factor": None,  # None -> ClusterAdsorbateConfig -> SurfaceSystemConfig -> 1.2
        "allow_cluster_fragmentation": False,
        "allow_adsorbate_surface_detachment": False,
        "enforce_adsorbate_subgraph_integrity": True,
        "freeze_adsorbate_internal_geometry": False,
        "freeze_core_geometry": False,
        "go_target_mode": "any",
        "target_point_group": None,
        "symmetry_tol": DEFAULT_SYMMETRY_TOL,
        "symmetry_rmsd_max": DEFAULT_SYMMETRY_RMSD_MAX,
        "fitness_strategy": "low_energy",  # Default: minimize energy
        "diversity_reference_db": None,  # For diversity strategy
        "diversity_max_references": DEFAULT_DIVERSITY_MAX_REFERENCES,  # Performance limit
        "diversity_update_interval": DEFAULT_DIVERSITY_UPDATE_INTERVAL,  # Update references every N iterations/generations
        "optimizer_params": {
            "simple": cast(OptimizerSlotParams, {**base_slot, "niter": 1}),
            "bh": cast(
                OptimizerSlotParams,
                {
                    **fitness_slot,
                    "temperature": "auto",
                    "dr": "auto",
                    "move_fraction": DEFAULT_BH_MOVE_FRACTION,
                    "move_strategy": "random",
                    "deduplicate": True,
                },
            ),
            "ga": cast(
                OptimizerSlotParams,
                {
                    **fitness_slot,
                    "population_size": "auto",
                    "mutation_probability": DEFAULT_GA_MUTATION_PROBABILITY,
                    "offspring_fraction": DEFAULT_GA_OFFSPRING_FRACTION,
                    "vacuum": VACUUM_DEFAULT,
                    "use_adaptive_mutations": True,
                    "stagnation_trigger": DEFAULT_GA_STAGNATION_TRIGGER,
                    "stagnation_full_trigger": DEFAULT_GA_STAGNATION_FULL_TRIGGER,
                    "aggressive_burst_multiplier": DEFAULT_GA_AGGRESSIVE_BURST_MULTIPLIER,
                    "max_mutation_probability": DEFAULT_GA_MAX_MUTATION_PROBABILITY,
                    "early_stopping_niter": DEFAULT_GA_EARLY_STOPPING_NITER,
                    "n_jobs_population_init": None,  # None = inherit top-level "n_jobs"
                    "n_jobs_offspring": None,  # None = inherit top-level "n_jobs"
                    "batch_size": None,
                    "relaxer": None,
                },
            ),
        },
    }


def default_calculator_kwargs(calculator: str) -> dict[str, Any]:
    """Return a fresh dict of default ``calculator_kwargs`` for ``calculator``.

    Unknown / non-ML calculators (e.g. EMT) get an empty dict.
    """
    calc_u = normalize_calculator_name(calculator)
    if calc_u == "MACE":
        return {
            "model_name": MATPES_R2SCAN_MODEL,
            "dispersion_xc": R2SCAN_DISPERSION_XC,
        }
    if calc_u == "UMA":
        return {"model_name": DEFAULT_UMA_MODEL, "task_name": DEFAULT_UMA_TASK}
    if calc_u == "UPET":
        return {"model_name": DEFAULT_UPET_MODEL, "version": DEFAULT_UPET_VERSION}
    return {}


def get_ts_defaults(system_type: SystemType) -> dict[str, Any]:
    """Return a fresh copy of NEB knob defaults for one system type.

    Single source of truth read by :func:`~scgo.get_ts_search_params` and
    :func:`~scgo.utils.ts_runner_kwargs.coerce_ts_params_to_runner_kwargs`.
    """
    if system_type not in TS_DEFAULTS_BY_SYSTEM_TYPE:
        raise SCGOValidationError(
            f"Unsupported system_type={system_type!r}; expected one of "
            f"{sorted(TS_DEFAULTS_BY_SYSTEM_TYPE)!r}."
        )
    return dict(TS_DEFAULTS_BY_SYSTEM_TYPE[system_type])


def default_energy_gap_threshold(
    has_adsorbate: bool,
    *,
    system_type: SystemType | None = None,
) -> float:
    """Endpoint energy-gap cap (eV): adsorbate NEBs pair across a tighter window.

    Covalent bare-slab reconstructions (``system_type="surface"``, e.g. separated
    vacancies vs coalesced divacancies) span ~2–4 eV and receive ``4.0`` eV.
    """
    if system_type == "surface":
        return DEFAULT_ENERGY_GAP_SURFACE_EV
    return (
        DEFAULT_ENERGY_GAP_ADSORBATE_EV
        if has_adsorbate
        else DEFAULT_ENERGY_GAP_CLUSTER_EV
    )


TS_POSTPROCESS_DEFAULTS: dict[str, Any] = {
    "dedupe_minima": True,
    "minima_energy_tolerance": "auto",
    "dedupe_ts": True,
    "ts_energy_tolerance": "auto",
    "require_first_order_saddle": True,
    "hessian_max_mobile": HESSIAN_MAX_MOBILE,
}
"""System-type-agnostic TS post-processing defaults (single specification).

Consumed by :func:`get_ts_search_params`,
``scgo.utils.ts_runner_kwargs.coerce_ts_params_to_runner_kwargs``, and
``run_transition_state_search`` (which also defaults to ``"auto"`` directly).
"""


def get_default_params() -> GLOptimizerParams:
    """Return the default SCGO parameter dictionary for global optimization.

    Suitable for ``run_go`` / ``run_go_ts`` as ``params`` / ``go_params``; pass
    as-is or override keys (omitted keys are filled via
    :func:`scgo.utils.run_helpers.initialize_params`).

    CPU parallelism is a single top-level knob: ``params["n_jobs"]`` defaults to
    ``DEFAULT_N_JOBS`` (sequential) and is inherited by GA population init, GA
    offspring construction, and post-GO validation. Set it to ``-2`` (all but one
    CPU) or ``-1`` (all CPUs) to parallelize every CPU stage at once.
    """
    return copy.deepcopy(_get_default_params_template())


@cache
def default_params_top_level_keys() -> frozenset[str]:
    """Top-level keys of :func:`get_default_params` without a full deepcopy."""
    return frozenset(_get_default_params_template().keys())


def get_minimal_ga_params(
    seed: int | None = None,
    model_name: str | None = None,
) -> GLOptimizerParams:
    """Return compact GA-focused parameters derived from defaults.

    Top-level ``n_jobs`` inherits ``DEFAULT_N_JOBS`` (sequential) while
    slot-level ``n_jobs_population_init`` and ``n_jobs_offspring`` remain
    ``None`` so any top-level override propagates cleanly. Pass as-is to
    ``run_*`` or override keys; omitted keys are filled via
    :func:`scgo.utils.run_helpers.initialize_params`.
    """
    params = get_default_params()

    if model_name is not None:
        params["calculator_kwargs"]["model_name"] = model_name
        drop_mace_dispersion_unless_matpes(
            cast(dict[str, Any], params["calculator_kwargs"]),
            model_name,
            explicit=False,
        )

    # Set seed if provided
    if seed is not None:
        params["seed"] = as_int_like("seed", seed)

    return params


def get_testing_params() -> GLOptimizerParams:
    """Return fast, low-cost parameters for tests (EMT, fewer iterations).

    Complete preset based on :func:`get_default_params`; pass as-is to ``run_*``
    or override keys (omitted keys are filled via
    :func:`scgo.utils.run_helpers.initialize_params`).
    """
    params = get_default_params()
    params["calculator"] = "EMT"
    params["calculator_kwargs"] = {}
    params["optimizer_params"]["simple"].update(
        {
            "niter": 1,
            "niter_local_relaxation": 2,
        }
    )
    params["optimizer_params"]["bh"].update(
        {
            "niter": 5,
            "niter_local_relaxation": 2,
        }
    )
    params["optimizer_params"]["ga"].update(
        {
            "population_size": 5,
            "offspring_fraction": DEFAULT_GA_OFFSPRING_FRACTION,
            "niter": 2,
            "niter_local_relaxation": 2,
        }
    )
    return params


def _get_base_ga_benchmark_params(seed: int | None = None) -> GLOptimizerParams:
    """Return GA benchmark parameters derived from defaults."""
    params = get_default_params()
    if seed is not None:
        params["seed"] = as_int_like("seed", seed)
    params["calculator_kwargs"]["default_dtype"] = "float32"
    # HPC: one top-level knob for every CPU stage (slot n_jobs_* remain None).
    params["n_jobs"] = -2

    # Customize GA parameters for benchmarking
    params["optimizer_params"]["ga"].update(
        {
            "fmax": DEFAULT_FMAX_THRESHOLD,
            "niter_local_relaxation": _BENCHMARK_GA_NITER_LOCAL_RELAXATION,
            "niter": _BENCHMARK_GA_NITER,
            "population_size": _BENCHMARK_GA_POPULATION_SIZE,
        },
    )

    return params


def _attach_torchsim_relaxer(
    ga: OptimizerSlotParams | dict[str, Any],
    calculator_kwargs: Mapping[str, Any],
    *,
    relaxer_kind: str,
    seed: int | None = None,
    max_steps: int | None,
    autobatcher: bool | None = None,
    expected_max_atoms: int | None = None,
    dtype: Any | None = None,
) -> None:
    """Set ``ga["relaxer"]`` to a calculator-backed TorchSimBatchRelaxer.

    One parameterized builder for the ``fairchem`` / ``upet`` / ``mace``
    relaxer kinds. ``dtype=None`` lets ``TorchSimBatchRelaxer`` pick its
    backend default (float64 for FairChem, float32 for MACE/UPET) and resolve
    device (CUDA -> MPS -> CPU) consistently.
    """
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    fmax_val = float(ga.get("fmax", DEFAULT_FMAX_THRESHOLD))
    common_kwargs: dict[str, Any] = {
        "force_tol": fmax_val,
        "optimizer_name": "fire",
        "max_steps": max_steps,
        "dtype": dtype,
        "autobatcher": autobatcher,
        "expected_max_atoms": expected_max_atoms,
    }
    if relaxer_kind not in {"fairchem", "upet", "mace"}:
        raise SCGOValidationError(f"Unknown relaxer_kind={relaxer_kind!r}")
    identity = build_torchsim_params(relaxer_kind, calculator_kwargs)
    if relaxer_kind == "mace":
        identity["seed"] = seed
    ga["relaxer"] = TorchSimBatchRelaxer(**identity, **common_kwargs)


def _build_ga_calculator_params(
    calculator: str,
    *,
    effort: str,
    seed: int | None = None,
    model_name: str | None = None,
    calculator_kwargs: dict[str, Any] | None = None,
) -> GLOptimizerParams:
    """Build GA GO params for a calculator variant with a TorchSim relaxer.

    Shared by the UMA/UPET benchmark + default presets and the MACE TorchSim
    preset. ``effort="benchmark"`` starts from ``_get_base_ga_benchmark_params``
    (fixed 200-step local relaxation, ``n_jobs=-2``, float32 default dtype);
    ``effort="default"`` starts from :func:`get_default_params` (``"auto"`` local
    relaxation). The relaxer is attached via :func:`_attach_torchsim_relaxer`
    with ``max_steps=None``; the GA assigns ``relaxer.max_steps`` from
    ``niter_local_relaxation`` at run time.
    """
    relaxer_kind = _RELAXER_KIND_BY_CALCULATOR.get(
        normalize_calculator_name(calculator)
    )
    if relaxer_kind is None:
        raise SCGOValidationError(f"Unsupported TorchSim calculator={calculator!r}")
    if effort == "benchmark":
        params = _get_base_ga_benchmark_params(seed)
    elif effort == "default":
        params = get_default_params()
    else:
        raise SCGOValidationError(f"Unknown effort={effort!r}")

    params["calculator"] = calculator
    merged_calc_kwargs = default_calculator_kwargs(calculator)
    if effort == "benchmark" and relaxer_kind == "mace":
        merged_calc_kwargs["default_dtype"] = "float32"
    if calculator_kwargs is not None:
        merged_calc_kwargs.update(calculator_kwargs)
    params["calculator_kwargs"] = cast(CalculatorKwargs, merged_calc_kwargs)
    if model_name is not None:
        params["calculator_kwargs"]["model_name"] = model_name
        if relaxer_kind == "mace":
            drop_mace_dispersion_unless_matpes(
                cast(dict[str, Any], params["calculator_kwargs"]),
                model_name,
                explicit=(
                    calculator_kwargs is not None
                    and "dispersion_xc" in calculator_kwargs
                ),
            )

    ga = params["optimizer_params"]["ga"]
    autobatcher: bool | None = True if effort == "benchmark" else None

    _attach_torchsim_relaxer(
        ga,
        params["calculator_kwargs"],
        relaxer_kind=relaxer_kind,
        seed=seed,
        max_steps=None,
        autobatcher=autobatcher,
        expected_max_atoms=None,
        dtype=None,
    )

    return params


def get_uma_ga_benchmark_params(
    seed: int,
    *,
    model_name: str = DEFAULT_UMA_MODEL,
    uma_task: str = DEFAULT_UMA_TASK,
) -> GLOptimizerParams:
    """GA benchmark parameters matching ``_get_base_ga_benchmark_params`` but with UMA.

    Tuned for regression and profiling with fixed benchmark budgets from
    ``_get_base_ga_benchmark_params`` (``niter=10``, ``population_size=50``,
    ``niter_local_relaxation=200`` — unlike :func:`get_torchsim_ga_params`,
    which overrides those budgets to ``"auto"``), with autobatching and runtime
    VRAM auto-calibration (``expected_max_atoms=None``). Pass as-is to
    ``run_*`` or override keys. For general UMA runs with default GA ``"auto"``
    local steps, use :func:`get_default_uma_params` instead.
    """
    return _build_ga_calculator_params(
        "UMA",
        effort="benchmark",
        seed=seed,
        model_name=model_name,
        calculator_kwargs={"task_name": uma_task},
    )


def get_default_uma_params() -> GLOptimizerParams:
    """Default SCGO parameters using the UMA calculator (fairchem-core).

    Pass as-is to ``run_*`` or override keys. For typical campaigns with default
    GA settings: ``niter_local_relaxation`` is ``"auto"`` and the TorchSim relaxer
    is attached with ``max_steps=None``, resolved at run time from
    ``niter_local_relaxation``. Autobatcher and memory-probe defaults follow
    :class:`~scgo.calculators.TorchSimBatchRelaxer` (``autobatcher`` None: CUDA on, CPU off). Use
    :func:`get_uma_ga_benchmark_params` when you need the same structure as the MACE
    benchmark preset (fixed benchmark budgets, autobatching, and runtime VRAM
    auto-calibration).
    """
    return _build_ga_calculator_params(
        "UMA",
        effort="default",
    )


def get_upet_ga_benchmark_params(
    seed: int,
    *,
    model_name: str = DEFAULT_UPET_MODEL,
    version: str = DEFAULT_UPET_VERSION,
) -> GLOptimizerParams:
    """GA benchmark parameters using UPET with TorchSim (mirrors UMA benchmark preset).

    Tuned for regression and profiling with fixed benchmark budgets from
    ``_get_base_ga_benchmark_params`` (``niter=10``, ``population_size=50``,
    ``niter_local_relaxation=200``), autobatching, and runtime VRAM
    auto-calibration (``expected_max_atoms=None``). Pass as-is to ``run_*`` or
    override keys. For general UPET runs with default GA ``"auto"`` local
    steps, use :func:`get_default_upet_params` instead.
    """
    return _build_ga_calculator_params(
        "UPET",
        effort="benchmark",
        seed=seed,
        model_name=model_name,
        calculator_kwargs={"version": version},
    )


def get_default_upet_params() -> GLOptimizerParams:
    """Default SCGO parameters using the UPET calculator (metatomic-torchsim).

    Pass as-is to ``run_*`` or override keys. Default model is
    ``DEFAULT_UPET_MODEL`` at ``DEFAULT_UPET_VERSION``.
    For benchmark-style fixed local steps, use :func:`get_upet_ga_benchmark_params`.
    """
    return _build_ga_calculator_params(
        "UPET",
        effort="default",
    )


def _build_system_mlip_ga_params(
    calculator: str,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None,
    seed: int | None,
    model_name: str | None,
    calculator_kwargs: dict[str, Any] | None,
    low_effort: bool = False,
) -> GLOptimizerParams:
    """Validate system settings, build benchmark MLIP GA params, and apply optional budget."""
    validate_system_type_settings(
        system_type=system_type,
        surface_config=surface_config,
    )
    params = _build_ga_calculator_params(
        calculator,
        effort="benchmark",
        seed=seed,
        model_name=model_name,
        calculator_kwargs=calculator_kwargs,
    )
    if surface_config is not None:
        params["surface_config"] = surface_config
    if low_effort:
        return _apply_low_effort_ga_budget(params, system_type=system_type)
    # Keep TorchSim as the explicit relaxer backend, but let campaign scale
    # iteration budget, population size, and local relaxation steps with composition complexity.
    params["optimizer_params"]["ga"].update(
        {
            "niter": "auto",
            "population_size": "auto",
            "niter_local_relaxation": "auto",
        }
    )
    return params


def get_torchsim_ga_params(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
    model_name: str | None = None,
) -> GLOptimizerParams:
    """Return GO params using TorchSim relaxer (requires ``scgo[mace]``).

    Mirrors :func:`get_ts_search_params` call style by requiring ``system_type``
    and accepting ``surface_config`` / ``seed`` explicitly. Pass as-is to ``run_*``
    or override keys.
    When ``model_name`` is set, it is written to ``calculator_kwargs`` and the
    :class:`~scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer` uses the
    same MACE model name as the ASE calculator.
    """
    return _build_system_mlip_ga_params(
        "MACE",
        system_type=system_type,
        surface_config=surface_config,
        seed=seed,
        model_name=model_name,
        calculator_kwargs=None,
        low_effort=False,
    )


def get_diversity_params(
    reference_db_glob: str = DEFAULT_DB_GLOB,
    max_references: int = DEFAULT_DIVERSITY_MAX_REFERENCES,
    update_interval: int = DEFAULT_DIVERSITY_UPDATE_INTERVAL,
) -> GLOptimizerParams:
    """Return params for diversity-based optimization (reference DB, intervals).

    Pass as-is to ``run_*`` or override keys. ``reference_db_glob`` must match at
    least one database with reference structures when you run; there is no runtime
    check that the glob is non-empty. Values are set at top-level while BH/GA
    slot keys remain ``None`` so top-level overrides propagate cleanly.
    """
    params = get_default_params()
    params["fitness_strategy"] = "diversity"
    params["diversity_reference_db"] = reference_db_glob
    params["diversity_max_references"] = max_references
    params["diversity_update_interval"] = update_interval

    return params


def get_high_energy_params() -> GLOptimizerParams:
    """Return params that bias exploration toward high-energy structures.

    Pass as-is to ``run_*`` or override keys. Sets top-level ``fitness_strategy``
    to ``high_energy`` (used by BH and GA). Basin hopping additionally uses a
    higher temperature. GA hyperparameters are otherwise unchanged—override
    ``optimizer_params["ga"]`` if you need stronger exploration there.
    """
    params = get_default_params()
    params["fitness_strategy"] = "high_energy"

    # Elevated fixed Metropolis scale (vs default "auto") for broader uphill acceptance.
    params["optimizer_params"]["bh"]["temperature"] = _HIGH_ENERGY_BH_TEMPERATURE_EV

    return params


def get_ts_search_params(
    calculator: str = "MACE",
    calculator_kwargs: dict[str, Any] | None = None,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """TS-only settings (NEB, calculator, pairing). Not merged with GO defaults.

    Suitable for ``run_ts_search`` / :func:`~scgo.run_go_ts` as ``ts_params``; pass as-is or
    override keys (omitted keys are filled via
    :func:`scgo.utils.run_helpers.initialize_ts_params`).

    ``use_torchsim`` and ``use_parallel_neb`` default to ``True`` for
    TorchSim-capable calculators (MACE, UMA, UPET) and ``False`` otherwise
    (e.g. EMT).
    `system_type` is used to shape technical defaults.
    For surface system types, `surface_config` is required and stored in the
    returned dictionary so TS loading/validation always receives explicit slab
    context (no guessing).
    If ``seed`` is set, it is stored in the returned dict; :func:`~scgo.run_go_ts` / ``run_ts_*``
    require it to be consistent with ``go_params["seed"]`` and the ``seed=`` run argument.
    The ``connectivity_factor`` key sets the global connectivity threshold for cluster
    validation (default 1.2). It accepts a float or a dict of per-element and/or
    per-pair multipliers (see :mod:`scgo.system_types.connectivity_factor`); the
    same spec is used by GO algorithm gates, the ``run_trials`` final gate, and TS.

    NEB endpoint alignment is on by default (``neb_align_endpoints=True``). Surface
    system types also enable ``neb_interpolation_mic``, ``neb_surface_cell_remap``,
    and ``neb_surface_max_lattice_shift`` (default ``1``), with discrete proper
    slab symmetries active during surface alignment. ``surface_cluster`` and bare
    ``surface`` raise ``neb_max_spurious_barrier`` to ``12.0`` eV (others keep
    ``8.0``). ``neb_prescreen_clash_distance`` is ``0.4`` (a covalent scale) for
    every system type.
    """
    policy = get_system_policy(system_type)
    validate_system_type_settings(
        system_type=system_type,
        surface_config=surface_config,
    )

    eff_calc_kwargs = (
        default_calculator_kwargs(calculator)
        if calculator_kwargs is None
        else {**default_calculator_kwargs(calculator), **calculator_kwargs}
    )
    normalized_calc = normalize_calculator_name(calculator)
    if normalized_calc == "MACE":
        drop_mace_dispersion_unless_matpes(
            eff_calc_kwargs,
            str(eff_calc_kwargs.get("model_name", "")),
            explicit=(
                calculator_kwargs is not None and "dispersion_xc" in calculator_kwargs
            ),
        )
    supports_ts = _normalized_name_supports_torchsim_batched_neb(normalized_calc)

    params: dict[str, Any] = {
        "calculator": calculator,
        "calculator_kwargs": eff_calc_kwargs,
        "connectivity_factor": None,
        # Bare-slab search and supported clusters often pass through temporarily
        # fragmented mobile geometries on NEB paths; keep adsorbate metal-cores
        # connected by default.
        "allow_cluster_fragmentation": bool(
            policy.slab_is_search_target or system_type == "surface_cluster"
        ),
        "allow_adsorbate_surface_detachment": False,
        "enforce_adsorbate_subgraph_integrity": True,
        "max_pairs": None,
        # Adsorbate NEBs need closer pairs; bare clusters/surfaces keep wider windows.
        "energy_gap_threshold": default_energy_gap_threshold(
            policy.has_adsorbate,
            system_type=system_type,
        ),
        "similarity_tolerance": DEFAULT_COMPARATOR_TOL,
        "similarity_pair_cor_max": "auto",
        "use_torchsim": supports_ts,
        # Surface OOM safety: parallel NEB auto-calibrates fused atom batches
        # against live VRAM (`parallel_neb_max_batch_atoms="auto"`).
        "use_parallel_neb": supports_ts,
    }
    params.update(TS_POSTPROCESS_DEFAULTS)
    params.update(
        pair_selection_param_defaults(
            adsorbate_aware=policy.has_adsorbate,
        )
    )
    params.update(get_ts_defaults(system_type))

    if surface_config is not None:
        params["surface_config"] = surface_config

    if seed is not None:
        params["seed"] = as_int_like("seed", seed)

    return params


def _apply_low_effort_ga_budget(
    params: GLOptimizerParams, *, system_type: SystemType
) -> GLOptimizerParams:
    """Shrink GA search budget for demos/CI; leave calculator/relaxer untouched."""
    policy = get_system_policy(system_type)
    if policy.uses_surface:
        niter_local: int | str = SURFACE_GA_MIN_LOCAL_RELAX_STEPS
    elif policy.has_adsorbate:
        niter_local = _LOW_EFFORT_ADSORBATE_GA_NITER_LOCAL_RELAXATION
    else:
        niter_local = _LOW_EFFORT_GA_NITER_LOCAL_RELAXATION
    params["n_jobs"] = DEFAULT_N_JOBS
    params["optimizer_params"]["ga"].update(
        {
            "niter": _LOW_EFFORT_GA_NITER,
            "population_size": _LOW_EFFORT_GA_POPULATION_SIZE,
            "niter_local_relaxation": niter_local,
            "offspring_fraction": DEFAULT_GA_OFFSPRING_FRACTION,
            "early_stopping_niter": 0,
            "write_timing_json": False,
            "detailed_timing": False,
        }
    )
    return params


def get_low_effort_torchsim_ga_params(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
    model_name: str | None = None,
) -> GLOptimizerParams:
    """Return reduced-budget GO params (~25% of production) for demos and CI.

    Shares calculator, TorchSim relaxer, autobatcher, ``expected_max_atoms``,
    and float32 dtype with :func:`get_torchsim_ga_params`, shrinking only the
    search budget (``niter``, ``population_size``, ``niter_local_relaxation``,
    ``n_jobs=1``, ``early_stopping_niter=0``, timing JSON off).
    """
    return _build_system_mlip_ga_params(
        "MACE",
        system_type=system_type,
        surface_config=surface_config,
        seed=seed,
        model_name=model_name,
        calculator_kwargs=None,
        low_effort=True,
    )


def get_low_effort_upet_ga_params(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
    model_name: str = DEFAULT_UPET_MODEL,
    version: str = DEFAULT_UPET_VERSION,
) -> GLOptimizerParams:
    """Return reduced-budget GO params (~25%) for UPET demos and CI.

    Same budget as :func:`get_low_effort_torchsim_ga_params`, on the UPET
    calculator. Used by the Kaggle GPU example matrix
    (``tests/integration/test_gpu_examples_integration.py``) so UPET stays in
    lockstep with the MACE low-effort path.
    """
    return _build_system_mlip_ga_params(
        "UPET",
        system_type=system_type,
        surface_config=surface_config,
        seed=seed,
        model_name=model_name,
        calculator_kwargs={"version": version},
        low_effort=True,
    )


def get_low_effort_uma_ga_params(
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
    model_name: str = DEFAULT_UMA_MODEL,
    uma_task: str = DEFAULT_UMA_TASK,
) -> GLOptimizerParams:
    """Return reduced-budget GO params (~25%) for UMA demos and CI.

    Same budget as :func:`get_low_effort_upet_ga_params`, on the UMA calculator.
    Used by the GitHub-Actions UMA smoke. UMA is omitted from the Kaggle GPU
    matrix because HuggingFace auth for fairchem weights is unavailable there.
    """
    return _build_system_mlip_ga_params(
        "UMA",
        system_type=system_type,
        surface_config=surface_config,
        seed=seed,
        model_name=model_name,
        calculator_kwargs={"task_name": uma_task},
        low_effort=True,
    )


def get_low_effort_ts_search_params(
    calculator: str = "MACE",
    calculator_kwargs: dict[str, Any] | None = None,
    *,
    system_type: SystemType,
    surface_config: SurfaceSystemConfig | None = None,
    seed: int | None = None,
    max_pairs: int | None = _LOW_EFFORT_TS_MAX_PAIRS,
) -> dict[str, Any]:
    """Return reduced-budget TS params for demos and CI.

    Thin wrapper over :func:`get_ts_search_params`. Every physics and
    convergence knob is inherited unchanged — ``neb_n_images="auto"``,
    ``neb_steps="auto"``, ``torchsim_max_steps="auto"``, ``neb_climb``,
    ``neb_fmax``, ``neb_spring_constant="auto"``, MIC / cell remap,
    ``max_endpoint_mismatch``, ``energy_gap_threshold``,
    ``pair_core_rms_max`` / ``pair_score_*``, and ``parallel_neb_max_bands`` — so
    every band converges to the same standard as a production run. Only the
    pair budget (``max_pairs``, default ``6``) is capped and timing JSON export
    is off.
    """
    params = get_ts_search_params(
        calculator,
        calculator_kwargs,
        system_type=system_type,
        surface_config=surface_config,
        seed=seed,
    )
    params["max_pairs"] = max_pairs
    params["write_timing_json"] = False
    return params
