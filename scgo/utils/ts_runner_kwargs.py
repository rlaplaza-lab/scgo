"""Flat TS dict → kwargs for :func:`~scgo.ts_search.run_transition_state_search`."""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, get_args

from scgo.calculators.torchsim_params import build_torchsim_params
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.pair_selection_defaults import (
    pair_selection_param_defaults,
    targeted_max_endpoint_mismatch_default,
)
from scgo.param_presets import TS_POSTPROCESS_DEFAULTS, get_ts_defaults
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import (
    ClusterAdsorbateTargetMode,
    ConnectivityFactorInput,
    SystemType,
    get_system_policy,
    validate_cluster_adsorbate_targeting,
    validate_system_type_settings,
)
from scgo.utils.calculator_names import normalize_calculator_name
from scgo.utils.torchsim_policy import resolve_ts_torchsim_flags


@dataclass(frozen=True)
class NebRunConfig:
    """Shared NEB geometry knobs. ``neb_prescreen_clash_distance`` is a covalent scale."""

    neb_n_images: int
    neb_spring_constant: float
    neb_fmax: float
    neb_steps: int | str
    neb_climb: bool
    neb_interpolation_method: str
    neb_align_endpoints: bool
    neb_perturb_sigma: float
    neb_interpolation_mic: bool
    neb_tangent_method: str
    neb_surface_cell_remap: bool
    neb_surface_lattice_rotation: bool
    neb_surface_max_lattice_shift: int
    n_slab: int
    n_core_mobile: int | None
    n_adsorbate_mobile: int | None
    adsorbate_fragment_lengths: list[int] | None
    max_endpoint_mismatch: float | None
    neb_prescreen_clash_distance: float
    min_saddle_prominence: float
    neb_max_spurious_barrier: float
    layer_cluster_threshold_ang: float
    neb_interpolation_bond_tolerance_a: float | None
    adsorbate_definition: Any | None
    connectivity_factor: ConnectivityFactorInput | None
    allow_cluster_fragmentation: bool
    allow_adsorbate_surface_detachment: bool
    enforce_adsorbate_subgraph_integrity: bool
    system_type: SystemType
    surface_config: SurfaceSystemConfig | None
    torchsim_params: dict[str, Any] | None
    # Per-config connectivity factor source (ClusterAdsorbateConfig). When a
    # NebRunConfig is built with connectivity_factor=None, this is honored by the
    # validation gateway (precedence: explicit value → cluster_adsorbate_config →
    # surface_config → module default). Optional for parity with the GO gate.
    cluster_adsorbate_config: Any | None = None
    # Atom budget (sum of n_images * n_atoms) for one fused parallel-NEB force
    # batch. Applied together with ``parallel_neb_max_bands`` (both bounds hold);
    # ``None`` means "no atom budget" (all bands in one batch).
    parallel_neb_max_batch_atoms: int | None = None
    ts_target_mode: ClusterAdsorbateTargetMode = "any"
    freeze_core_geometry: bool = False
    pair_core_rms_min: float | None = None
    pair_core_rms_max: float | None = None
    pair_ads_hop_min: float | None = None
    pair_ads_hop_max: float | None = None


# Keys without per-system defaults: pass through as-is (None when missing is
# fine for the runner).
_TS_PARAM_PASSTHROUGH_KEYS: tuple[str, ...] = (
    "write_timing_json",
    "max_pairs",
    "energy_gap_threshold",
    "similarity_tolerance",
    "similarity_pair_cor_max",
    "ts_target_mode",
    "freeze_core_geometry",
    "pair_core_rms_min",
    "pair_core_rms_max",
    "pair_ads_hop_min",
    "pair_ads_hop_max",
    "pair_score_gap_center",
    "pair_score_gap_width",
    "pair_score_cum_scale",
    "pair_score_mismatch_scale",
    "pair_score_core_rms_scale",
    "pair_score_w_gap",
    "pair_score_w_distinct",
    "pair_score_w_mismatch",
    "pair_score_w_core",
    "connectivity_factor",
    "cluster_adsorbate_config",
    "allow_cluster_fragmentation",
    "allow_adsorbate_surface_detachment",
    "enforce_adsorbate_subgraph_integrity",
)

# NEB knobs that vary per system_type: fall back to the defaults table.
# torchsim_* defaults are consumed only in torchsim_params above; they are
# not valid top-level kwargs for run_transition_state_search.
_TS_PARAM_NEB_KEYS: tuple[str, ...] = (
    "neb_align_endpoints",
    "neb_interpolation_mic",
    "neb_n_images",
    "neb_spring_constant",
    "neb_fmax",
    "neb_steps",
    "neb_climb",
    "neb_perturb_sigma",
    "neb_interpolation_method",
    "neb_tangent_method",
    "neb_surface_cell_remap",
    "neb_surface_lattice_rotation",
    "neb_surface_max_lattice_shift",
    "max_endpoint_mismatch",
    "neb_prescreen_clash_distance",
    "min_saddle_prominence",
    "neb_max_spurious_barrier",
    # Consumed by the post-NEB surface geometry gate, not the NebRunConfig.
    "binding_penetration_tolerance_a",
    "layer_cluster_threshold_ang",
    "neb_interpolation_bond_tolerance_a",
    "parallel_neb_max_bands",
    "parallel_neb_max_batch_atoms",
)

# Generic (system-type-agnostic) defaults: single source in
# ``scgo.param_presets.TS_POSTPROCESS_DEFAULTS``.
_TS_PARAM_GENERIC_DEFAULTS: dict[str, Any] = dict(TS_POSTPROCESS_DEFAULTS)

# Every key ``coerce_ts_params_to_runner_kwargs`` understands: the canonical
# :func:`~scgo.param_presets.get_ts_search_params` output plus the explicit
# runner-only keys. Anything else is a typo and rejected up front.
_TS_PARAM_ALLOWLIST: frozenset[str] = (
    frozenset(_TS_PARAM_PASSTHROUGH_KEYS)
    | frozenset(_TS_PARAM_NEB_KEYS)
    | frozenset(_TS_PARAM_GENERIC_DEFAULTS)
    | {
        "calculator",
        "calculator_kwargs",
        "use_torchsim",
        "use_parallel_neb",
        "torchsim_params",
        "torchsim_fmax",
        "torchsim_max_steps",
        "surface_config",
        "seed",
        "tag_ts_in_db",
    }
)


def ts_config_log_keys() -> tuple[str, ...]:
    """Allowlisted TS keys printed by ``log_ts_configuration``, in allowlist order."""
    ordered = (
        *_TS_PARAM_PASSTHROUGH_KEYS,
        *_TS_PARAM_NEB_KEYS,
        *_TS_PARAM_GENERIC_DEFAULTS,
        "use_torchsim",
        "use_parallel_neb",
    )
    return tuple(dict.fromkeys(ordered))


def coerce_ts_params_to_runner_kwargs(
    ts_params: dict[str, Any] | None,
    *,
    system_type: SystemType,
    surface_config: Any | None = None,
) -> dict[str, Any]:
    """Map initialized :func:`~scgo.get_ts_search_params` output to runner kwargs.

    Expects a fully initialized flat TS dict (see
    :func:`scgo.utils.run_helpers.initialize_ts_params`). Missing NEB knobs still
    fall back to per-system defaults in ``TS_DEFAULTS_BY_SYSTEM_TYPE`` as a safety net.
    """
    if ts_params is None:
        raise SCGOValidationError(
            "ts_params is required. Build with get_ts_search_params(system_type=...)."
        )

    raw_calc = ts_params.get("calculator")
    if not isinstance(raw_calc, str) or not raw_calc.strip():
        raise SCGOValidationError(
            "ts_params must include a non-empty 'calculator' string."
        )
    calc_name = normalize_calculator_name(raw_calc)
    valid_system_types = get_args(SystemType)
    if system_type not in valid_system_types:
        raise SCGOValidationError(
            f"Unsupported system_type={system_type!r}; "
            f"expected one of {valid_system_types!r}."
        )
    unknown_keys = sorted(set(ts_params) - _TS_PARAM_ALLOWLIST)
    if unknown_keys:
        raise SCGOValidationError(
            f"Unexpected ts_params keys: {unknown_keys}. Expected a subset "
            f"of: {sorted(_TS_PARAM_ALLOWLIST)}."
        )
    ts_defaults = get_ts_defaults(system_type)
    use_ts, use_pn = resolve_ts_torchsim_flags(
        calc_name,
        ts_params.get("use_torchsim"),
        ts_params.get("use_parallel_neb"),
    )
    ts_surface_config = ts_params.get("surface_config")
    if (
        surface_config is not None
        and ts_surface_config is not None
        and surface_config != ts_surface_config
    ):
        raise SCGOValidationError(
            "run surface_config and ts_params['surface_config'] disagree."
        )
    resolved_surface_config = (
        surface_config if surface_config is not None else ts_surface_config
    )
    if resolved_surface_config is not None and not isinstance(
        resolved_surface_config, SurfaceSystemConfig
    ):
        raise SCGOValidationError(
            "surface_config must be a SurfaceSystemConfig instance, "
            f"got {type(resolved_surface_config).__name__}."
        )
    validate_system_type_settings(
        system_type=system_type,
        surface_config=resolved_surface_config,
    )

    ts_batch_atoms = ts_params.get(
        "parallel_neb_max_batch_atoms",
        ts_defaults.get("parallel_neb_max_batch_atoms"),
    )
    if ts_batch_atoms is not None:
        if isinstance(ts_batch_atoms, bool) or not isinstance(
            ts_batch_atoms, numbers.Integral
        ):
            raise SCGOValidationError(
                "parallel_neb_max_batch_atoms must be a non-bool integer or None, "
                f"got {ts_batch_atoms!r}."
            )
        ts_batch_atoms = int(ts_batch_atoms)
    kwargs: dict[str, Any] = {
        "params": {
            "calculator": ts_params["calculator"],
            "calculator_kwargs": ts_params.get("calculator_kwargs") or {},
        },
        "system_type": system_type,
        "use_torchsim": use_ts,
        "use_parallel_neb": use_pn,
        "torchsim_params": {
            "force_tol": ts_params.get("torchsim_fmax", ts_defaults["torchsim_fmax"]),
            "max_steps": ts_params.get(
                "torchsim_max_steps", ts_defaults["torchsim_max_steps"]
            ),
        },
    }
    if ts_batch_atoms is not None and ts_batch_atoms > 0:
        # Mirror the GO pattern (geneticalgorithm_go_torchsim sets
        # expected_max_atoms = mobile+fixed x pop_size): size the relaxer for the
        # largest fused NEB force batch so the autobatcher probe stays capped to the
        # real workload (native torch-sim estimation needs no synthetic probe).
        kwargs["torchsim_params"]["expected_max_atoms"] = ts_batch_atoms
        kwargs["torchsim_params"]["max_atoms_to_try"] = ts_batch_atoms
    ck = ts_params.get("calculator_kwargs", {}) or {}
    if calc_name == "UMA":
        if not ck.get("model_name") or not ck.get("task_name"):
            raise SCGOValidationError(
                "UMA transition-state search requires calculator_kwargs with "
                "'model_name' and 'task_name' (set via get_ts_search_params())."
            )
        kwargs["torchsim_params"].update(build_torchsim_params(calc_name, ck))
    elif calc_name == "UPET":
        if not ck.get("model_name") and not ck.get("checkpoint_path"):
            raise SCGOValidationError(
                "UPET transition-state search requires calculator_kwargs with "
                "'model_name' or 'checkpoint_path' (set via get_ts_search_params())."
            )
        kwargs["torchsim_params"].update(build_torchsim_params(calc_name, ck))
    elif calc_name == "MACE":
        kwargs["torchsim_params"]["dispersion_xc"] = build_torchsim_params(
            calc_name, ck
        )["dispersion_xc"]
    user_torchsim = ts_params.get("torchsim_params")
    if user_torchsim is not None:
        if not isinstance(user_torchsim, dict):
            raise SCGOValidationError(
                "torchsim_params must be a dict or None, "
                f"got {type(user_torchsim).__name__}."
            )
        kwargs["torchsim_params"].update(user_torchsim)

    # Keys without per-system defaults: pass through as-is (None when missing
    # is fine for the runner).
    for key in _TS_PARAM_PASSTHROUGH_KEYS:
        kwargs[key] = ts_params.get(key)
    kwargs["surface_config"] = resolved_surface_config

    # NEB knobs that vary per system_type: fall back to the defaults table.
    for key in _TS_PARAM_NEB_KEYS:
        kwargs[key] = ts_params.get(key, ts_defaults[key])
    kwargs["parallel_neb_max_batch_atoms"] = ts_batch_atoms

    # Generic (system-type-agnostic) defaults.
    for key, def_val in _TS_PARAM_GENERIC_DEFAULTS.items():
        kwargs[key] = ts_params.get(key, def_val)

    # Boolean with a runner-side ``True`` default: route it explicitly instead
    # of the None-passthrough loop (a None there would override the default).
    raw_tag = ts_params.get("tag_ts_in_db")
    kwargs["tag_ts_in_db"] = True if raw_tag is None else bool(raw_tag)

    raw_freeze_core = ts_params.get("freeze_core_geometry", False)
    if raw_freeze_core is None:
        raw_freeze_core = False
    resolved_target_mode = validate_cluster_adsorbate_targeting(
        system_type=system_type,
        target_mode=ts_params.get("ts_target_mode"),
        freeze_core_geometry=raw_freeze_core,
        param_prefix="ts",
    )
    freeze_core = bool(raw_freeze_core)
    kwargs["ts_target_mode"] = resolved_target_mode
    kwargs["freeze_core_geometry"] = freeze_core

    # Default TS search (ts_target_mode="any", freeze_core_geometry=False) keeps
    # all unmodified preset values untouched. When an advanced targeted run is
    # requested, transition any pair-selection / endpoint-mismatch knob that
    # still matches the generic "any" preset default to the targeted regime.
    if resolved_target_mode != "any" or freeze_core:
        policy = get_system_policy(system_type)
        any_pair_defaults = pair_selection_param_defaults(
            surface_aware=policy.uses_surface,
            adsorbate_aware=policy.has_adsorbate,
            target_mode="any",
            freeze_core_geometry=False,
        )
        targeted_pair_defaults = pair_selection_param_defaults(
            surface_aware=policy.uses_surface,
            adsorbate_aware=policy.has_adsorbate,
            target_mode=resolved_target_mode,
            freeze_core_geometry=freeze_core,
        )
        for p_key, targ_val in targeted_pair_defaults.items():
            cur_val = kwargs.get(p_key)
            if cur_val is None or cur_val == any_pair_defaults.get(p_key):
                kwargs[p_key] = targ_val
        if kwargs.get("max_endpoint_mismatch") == ts_defaults.get(
            "max_endpoint_mismatch"
        ):
            targ_mismatch = targeted_max_endpoint_mismatch_default(
                surface_aware=policy.uses_surface,
                target_mode=resolved_target_mode,
                freeze_core_geometry=freeze_core,
            )
            if targ_mismatch is not None:
                kwargs["max_endpoint_mismatch"] = targ_mismatch

    return kwargs
