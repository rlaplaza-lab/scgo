"""Flat TS dict → kwargs for :func:`~scgo.ts_search.run_transition_state_search`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from scgo.calculators.torchsim_params import (
    build_torchsim_params,
    canonical_model_kind,
)
from scgo.constants import (
    DEFAULT_BINDING_PENETRATION_TOLERANCE_A,
    HESSIAN_MAX_MOBILE,
    VALID_NEB_TANGENT_METHODS,
    is_auto_sentinel,
    normalize_calculator_name,
)
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
from scgo.pair_selection_defaults import (
    pair_selection_param_defaults,
)
from scgo.param_presets import (
    TS_POSTPROCESS_DEFAULTS,
    get_ts_defaults,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.layers import resolve_layer_cluster_threshold
from scgo.system_types import (
    ClusterAdsorbateTargetMode,
    ConnectivityFactorInput,
    StructureValidationPolicy,
    SystemType,
    get_system_policy,
    validate_cluster_adsorbate_targeting,
)
from scgo.system_types.policy import resolve_and_validate_surface_config
from scgo.utils.comparators import resolve_pair_cor_max
from scgo.utils.torchsim_policy import resolve_ts_torchsim_flags
from scgo.utils.validation import as_int_like, validate_int_bounds

_PAIR_SCORE_WEIGHT_KEYS: tuple[str, ...] = (
    "pair_score_w_gap",
    "pair_score_w_distinct",
    "pair_score_w_mismatch",
    "pair_score_w_core",
)


def resolve_parallel_neb_batch_atoms(
    raw_val: int | str | None,
) -> int | None:
    """Resolve ``parallel_neb_max_batch_atoms`` (``None`` / ``'auto'`` -> live VRAM calibration, or positive int)."""
    if is_auto_sentinel(raw_val, include_none=True):
        return None
    return validate_int_bounds("parallel_neb_max_batch_atoms", raw_val, min_val=1)


def resolve_hessian_max_mobile(raw_val: int | None) -> int | None:
    """Resolve ``hessian_max_mobile`` (``None`` -> unlimited FD Hessian, or non-negative int)."""
    if raw_val is None:
        return None
    return validate_int_bounds("hessian_max_mobile", raw_val, min_val=0)


def resolve_ts_neb_knobs(
    system_type: SystemType,
    overrides: dict[str, Any],
    *,
    unset_token: Any = None,
    nullable_keys: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Resolve per-system NEB knob defaults shared by kwargs coercion and runner entry.

    Keys in ``nullable_keys`` (defaulting to ``_TS_PARAM_NULLABLE_NEB_KEYS``)
    fall back to ``get_ts_defaults(system_type)`` only when absent or equal to
    ``unset_token`` (so an explicit ``None`` disables the gate). All other keys
    in ``_TS_PARAM_NEB_KEYS`` fall back when absent, ``unset_token``, or ``None``.
    """
    eff_nullable = (
        _TS_PARAM_NULLABLE_NEB_KEYS if nullable_keys is None else nullable_keys
    )
    ts_defaults = get_ts_defaults(system_type)
    resolved: dict[str, Any] = {}
    for key in _TS_PARAM_NEB_KEYS:
        if key not in overrides:
            val = ts_defaults[key]
        else:
            raw = overrides[key]
            if raw is unset_token or (raw is None and key not in eff_nullable):
                val = ts_defaults[key]
            else:
                val = raw
        resolved[key] = val

    resolved_layer = resolve_layer_cluster_threshold(
        resolved.get("layer_cluster_threshold_ang")
    )
    resolved["layer_cluster_threshold_ang"] = (
        "auto" if resolved_layer is None else resolved_layer
    )
    resolved["parallel_neb_max_batch_atoms"] = resolve_parallel_neb_batch_atoms(
        resolved.get("parallel_neb_max_batch_atoms")
    )
    raw_max_bands = resolved.get("parallel_neb_max_bands")
    resolved["parallel_neb_max_bands"] = (
        None
        if is_auto_sentinel(raw_max_bands, include_none=True)
        else validate_int_bounds("parallel_neb_max_bands", raw_max_bands, min_val=1)
    )
    resolved["neb_surface_max_lattice_shift"] = validate_int_bounds(
        "neb_surface_max_lattice_shift",
        resolved.get("neb_surface_max_lattice_shift"),
        min_val=0,
    )
    resolved["neb_tangent_method"] = normalize_neb_tangent_method(
        resolved.get("neb_tangent_method")
    )
    return resolved


_NEB_RUN_CONTEXT_EXCLUDED = frozenset(
    {
        "neb_steps",
        "max_endpoint_mismatch",
        "neb_prescreen_clash_distance",
        "min_saddle_prominence",
        "neb_max_spurious_barrier",
        "binding_penetration_tolerance_a",
        "layer_cluster_threshold_ang",
        "neb_interpolation_bond_tolerance_a",
        "parallel_neb_max_bands",
    }
)


def _coerce_optional_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _coerce_int_or_str(val: Any) -> int | str:
    return val if isinstance(val, str) else as_int_like("neb_int_param", val)


def _coerce_float_or_str(val: Any) -> float | str:
    return val if isinstance(val, str) else float(val)


def normalize_neb_interpolation_method(val: Any) -> str:
    """Normalize and validate ``neb_interpolation_method`` (``'idpp'`` or ``'linear'``)."""
    if isinstance(val, str) and (norm := val.strip().lower()) in {"idpp", "linear"}:
        return norm
    raise SCGOValidationError(
        f"neb_interpolation_method must be 'idpp' or 'linear', got {val!r}."
    )


def normalize_neb_tangent_method(val: Any) -> str:
    """Normalize and validate ``neb_tangent_method`` against ASE NEB tangent methods."""
    if (
        isinstance(val, str)
        and (norm := val.strip().lower()) in VALID_NEB_TANGENT_METHODS
    ):
        return norm
    valid = ", ".join(sorted(VALID_NEB_TANGENT_METHODS))
    raise SCGOValidationError(
        f"neb_tangent_method must be one of ({valid}), got {val!r}."
    )


_PES_IDENTITY_KEYS: tuple[str, ...] = (
    "model_name",
    "model_path",
    "model_paths",
    "mace_model_name",
    "uma_model_name",
    "fairchem_model_name",
    "task_name",
    "upet_model_name",
    "upet_version",
    "dispersion",
    "dispersion_xc",
    "default_dtype",
    "charge",
    "spin",
    "xc",
    "basis",
    "method",
)


def calculator_identity_from_params(
    calculator_name: str,
    calculator_kwargs: dict[str, Any] | None = None,
    torchsim_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-safe PES identity dict for NEB resume compatibility checks."""
    ident: dict[str, Any] = {"calculator": normalize_calculator_name(calculator_name)}
    for src in (calculator_kwargs, torchsim_params):
        if not isinstance(src, dict):
            continue
        for key in _PES_IDENTITY_KEYS:
            val = src.get(key)
            if val is not None and isinstance(val, (str, int, float, bool)):
                ident[key] = val
    return ident


_NEB_FIELD_COERCERS: dict[str, Callable[[Any], Any]] = {
    "neb_n_images": _coerce_int_or_str,
    "neb_spring_constant": _coerce_float_or_str,
    "neb_fmax": float,
    "neb_steps": _coerce_int_or_str,
    "neb_climb": bool,
    "neb_interpolation_method": normalize_neb_interpolation_method,
    "neb_align_endpoints": bool,
    "neb_perturb_sigma": float,
    "neb_interpolation_mic": bool,
    "neb_tangent_method": normalize_neb_tangent_method,
    "neb_surface_cell_remap": bool,
    "neb_surface_max_lattice_shift": lambda v: validate_int_bounds(
        "neb_surface_max_lattice_shift", v, min_val=0
    ),
    "neb_prescreen_clash_distance": float,
    "min_saddle_prominence": _coerce_optional_float,
    "neb_max_spurious_barrier": _coerce_optional_float,
    "neb_interpolation_bond_tolerance_a": _coerce_optional_float,
    "binding_penetration_tolerance_a": float,
    "parallel_neb_max_batch_atoms": resolve_parallel_neb_batch_atoms,
}


def _coerce_neb_field(name: str, val: Any) -> Any:
    coercer = _NEB_FIELD_COERCERS.get(name)
    return val if coercer is None else coercer(val)


@dataclass(frozen=True)
class NebRunConfig:
    """Shared NEB geometry knobs. ``neb_prescreen_clash_distance`` is a covalent scale."""

    neb_n_images: int | str
    neb_spring_constant: float | str
    neb_fmax: float
    neb_steps: int | str
    neb_climb: bool
    neb_interpolation_method: str
    neb_align_endpoints: bool
    neb_perturb_sigma: float
    neb_interpolation_mic: bool
    neb_tangent_method: str
    neb_surface_cell_remap: bool
    neb_surface_max_lattice_shift: int
    n_slab: int = 0
    n_core_mobile: int | None = None
    n_adsorbate_mobile: int | None = None
    adsorbate_fragment_lengths: list[int] | None = None
    max_endpoint_mismatch: float | str | None = None
    neb_prescreen_clash_distance: float = CLASH_HARD_CAP_FACTOR
    min_saddle_prominence: float | None = None
    neb_max_spurious_barrier: float | None = None
    layer_cluster_threshold_ang: float | str | None = None
    neb_interpolation_bond_tolerance_a: float | None = None
    adsorbate_definition: Any | None = None
    connectivity_factor: ConnectivityFactorInput | None = None
    allow_cluster_fragmentation: bool = False
    allow_adsorbate_surface_detachment: bool = False
    enforce_adsorbate_subgraph_integrity: bool = True
    system_type: SystemType = "gas_cluster"
    surface_config: SurfaceSystemConfig | None = None
    torchsim_params: dict[str, Any] | None = None
    cluster_adsorbate_config: Any | None = None
    parallel_neb_max_batch_atoms: int | None = None
    ts_target_mode: ClusterAdsorbateTargetMode = "any"
    freeze_core_geometry: bool = False
    pair_core_rms_min: float | str | None = None
    pair_core_rms_max: float | str | None = None
    pair_ads_hop_min: float | str | None = None
    pair_ads_hop_max: float | str | None = None
    require_first_order_saddle: bool = True
    hessian_max_mobile: int | None = HESSIAN_MAX_MOBILE
    binding_penetration_tolerance_a: float = DEFAULT_BINDING_PENETRATION_TOLERANCE_A
    calculator_identity: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "neb_tangent_method",
            normalize_neb_tangent_method(self.neb_tangent_method),
        )

    def to_validation_policy(
        self, *, n_slab_deposit: int | None = None
    ) -> StructureValidationPolicy:
        """Build a ``StructureValidationPolicy`` from this config's validation flags."""
        return StructureValidationPolicy(
            connectivity_factor=self.connectivity_factor,
            cluster_adsorbate_config=self.cluster_adsorbate_config,
            allow_cluster_fragmentation=self.allow_cluster_fragmentation,
            allow_adsorbate_surface_detachment=self.allow_adsorbate_surface_detachment,
            enforce_adsorbate_subgraph_integrity=self.enforce_adsorbate_subgraph_integrity,
            binding_penetration_tolerance_a=self.binding_penetration_tolerance_a,
            n_slab_deposit=n_slab_deposit,
        )

    @classmethod
    def from_resolved_knobs(
        cls,
        knobs: dict[str, Any],
        *,
        neb_spring_constant: float | str | None = None,
        neb_interpolation_mic: bool | None = None,
        neb_surface_cell_remap: bool | None = None,
        **overrides: Any,
    ) -> NebRunConfig:
        """Build a ``NebRunConfig`` directly from ``resolve_ts_neb_knobs`` output."""
        explicit = {
            "neb_spring_constant": neb_spring_constant,
            "neb_interpolation_mic": neb_interpolation_mic,
            "neb_surface_cell_remap": neb_surface_cell_remap,
        }
        field_names = {f.name for f in fields(cls)}
        unknown_overrides = sorted(k for k in overrides if k not in field_names)
        if unknown_overrides:
            raise SCGOValidationError(
                f"Unknown NebRunConfig override key(s): {unknown_overrides}"
            )
        kwargs: dict[str, Any] = {
            k: v for k, v in overrides.items() if k in field_names
        }
        for key in _TS_PARAM_NEB_KEYS:
            if key not in field_names:
                continue
            if explicit.get(key) is not None:
                val = explicit[key]
            elif key in overrides and (
                overrides[key] is not None or key in _TS_PARAM_NULLABLE_NEB_KEYS
            ):
                val = overrides[key]
            else:
                val = knobs[key]
            kwargs[key] = _coerce_neb_field(key, val)
        kwargs["freeze_core_geometry"] = bool(
            overrides.get("freeze_core_geometry", False)
        )
        raw_req_saddle = overrides.get("require_first_order_saddle")
        kwargs["require_first_order_saddle"] = (
            True if raw_req_saddle is None else bool(raw_req_saddle)
        )
        return cls(**kwargs)

    def to_run_context(
        self,
        *,
        calculator_name: str,
        neb_steps_resolved: int,
        use_torchsim: bool,
        use_parallel_neb: bool,
        parallel_neb_max_bands: int | None,
    ) -> dict[str, Any]:
        """Serialize run-level metadata dict stored in ``run_dir/metadata.json``."""
        return {
            "system_type": self.system_type,
            "calculator_name": calculator_name,
            "neb_steps_resolved": int(neb_steps_resolved),
            "neb_backend": "torchsim" if use_torchsim else "ase",
            "use_parallel_neb": use_parallel_neb,
            "parallel_neb_max_bands": parallel_neb_max_bands,
            **{
                k: getattr(self, k)
                for k in _TS_PARAM_NEB_KEYS
                if k not in _NEB_RUN_CONTEXT_EXCLUDED
            },
            "ts_target_mode": self.ts_target_mode,
            "freeze_core_geometry": bool(self.freeze_core_geometry),
            "require_first_order_saddle": bool(self.require_first_order_saddle),
            "hessian_max_mobile": self.hessian_max_mobile,
        }

    def to_mechanism_kwargs(self) -> dict[str, Any]:
        """Forward mechanism-classification kwargs to ``classify_cluster_adsorbate_ts_mechanism``."""
        return {
            **{
                k: getattr(self, k)
                for k in (
                    "system_type",
                    "n_slab",
                    "n_core_mobile",
                    "n_adsorbate_mobile",
                    "ts_target_mode",
                    "pair_core_rms_min",
                    "pair_core_rms_max",
                    "pair_ads_hop_min",
                    "pair_ads_hop_max",
                )
            },
            "use_mic": self.neb_interpolation_mic,
            "max_lattice_shift": self.neb_surface_max_lattice_shift,
            "freeze_core_geometry": bool(self.freeze_core_geometry),
        }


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
    "neb_surface_max_lattice_shift",
    "max_endpoint_mismatch",
    "neb_prescreen_clash_distance",
    "min_saddle_prominence",
    "neb_max_spurious_barrier",
    # Forwarded through NebRunConfig to the post-NEB surface geometry gate.
    "binding_penetration_tolerance_a",
    "layer_cluster_threshold_ang",
    "neb_interpolation_bond_tolerance_a",
    "parallel_neb_max_bands",
    "parallel_neb_max_batch_atoms",
)

# Explicit nullable pair/barrier/bond/batch gates where ``None`` disables the gate
# instead of falling back to per-system defaults.
_TS_PARAM_NULLABLE_NEB_KEYS: frozenset[str] = frozenset(
    {
        "max_endpoint_mismatch",
        "min_saddle_prominence",
        "neb_max_spurious_barrier",
        "neb_interpolation_bond_tolerance_a",
        "parallel_neb_max_bands",
        "parallel_neb_max_batch_atoms",
    }
)

# Every key ``coerce_ts_params_to_runner_kwargs`` understands: the canonical
# :func:`~scgo.param_presets.get_ts_search_params` output plus the explicit
# runner-only keys. Anything else is a typo and rejected up front.
_TS_PARAM_ALLOWLIST: frozenset[str] = (
    frozenset(_TS_PARAM_PASSTHROUGH_KEYS)
    | frozenset(_TS_PARAM_NEB_KEYS)
    | frozenset(TS_POSTPROCESS_DEFAULTS)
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
        *TS_POSTPROCESS_DEFAULTS,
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
    get_system_policy(system_type)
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
    resolved_surface_config = resolve_and_validate_surface_config(
        system_type,
        [
            ("run surface_config", surface_config),
            ("ts_params['surface_config']", ts_params.get("surface_config")),
        ],
    )

    _ts_missing = object()
    resolved_neb = resolve_ts_neb_knobs(
        system_type,
        ts_params,
        unset_token=_ts_missing,
    )
    ts_batch_atoms: int | None = resolved_neb["parallel_neb_max_batch_atoms"]
    raw_ts_fmax = ts_params.get("torchsim_fmax")
    raw_ts_max_steps = ts_params.get("torchsim_max_steps")
    kwargs: dict[str, Any] = {
        "params": {
            "calculator": raw_calc,
            "calculator_kwargs": ts_params.get("calculator_kwargs") or {},
        },
        "system_type": system_type,
        "use_torchsim": use_ts,
        "use_parallel_neb": use_pn,
        "torchsim_params": {
            "force_tol": (
                ts_defaults["torchsim_fmax"] if raw_ts_fmax is None else raw_ts_fmax
            ),
            "max_steps": (
                ts_defaults["torchsim_max_steps"]
                if raw_ts_max_steps is None
                else raw_ts_max_steps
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
    if canonical_model_kind(calc_name) is not None:
        kwargs["torchsim_params"].update(build_torchsim_params(calc_name, ck))
    user_torchsim = ts_params.get("torchsim_params")
    if user_torchsim is not None:
        if not isinstance(user_torchsim, dict):
            raise SCGOValidationError(
                "torchsim_params must be a dict or None, "
                f"got {type(user_torchsim).__name__}."
            )
        kwargs["torchsim_params"].update(user_torchsim)

    # Keys without per-system defaults: forward only keys actually present in
    # ``ts_params`` so omitted keys keep the runner's own defaults rather than
    # overriding them with ``None``.
    for key in _TS_PARAM_PASSTHROUGH_KEYS:
        if key not in ts_params:
            continue
        kwargs[key] = ts_params[key]
    raw_sim_pair_cor = ts_params.get("similarity_pair_cor_max")
    if is_auto_sentinel(raw_sim_pair_cor, include_none=True):
        kwargs["similarity_pair_cor_max"] = "auto"
    else:
        kwargs["similarity_pair_cor_max"] = resolve_pair_cor_max(
            raw_sim_pair_cor, ts_mode=True
        )
    kwargs["surface_config"] = resolved_surface_config

    # NEB knobs that vary per system_type: resolved once above via resolve_ts_neb_knobs.
    kwargs.update(resolved_neb)

    # Generic (system-type-agnostic) defaults.
    for key, def_val in TS_POSTPROCESS_DEFAULTS.items():
        raw_val = ts_params.get(key, def_val)
        if key in ("dedupe_minima", "dedupe_ts", "require_first_order_saddle"):
            kwargs[key] = bool(def_val) if raw_val is None else bool(raw_val)
        else:
            kwargs[key] = raw_val
    kwargs["hessian_max_mobile"] = resolve_hessian_max_mobile(
        kwargs.get("hessian_max_mobile")
    )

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
    # requested (or ts_target_mode is mutated between non-"any" presets), transition
    # any pair-selection knob that still matches any preset regime's default.
    if resolved_target_mode != "any" or freeze_core:
        policy = get_system_policy(system_type)
        preset_regimes = tuple(
            pair_selection_param_defaults(
                adsorbate_aware=policy.has_adsorbate,
                target_mode=mode,
                freeze_core_geometry=fc,
            )
            for mode, fc in (
                ("any", False),
                ("adsorbate_repositioning", False),
                ("nanoparticle_restructuring", False),
            )
        )
        targeted_pair_defaults = pair_selection_param_defaults(
            adsorbate_aware=policy.has_adsorbate,
            target_mode=resolved_target_mode,
            freeze_core_geometry=freeze_core,
        )
        # Only swap the 4 pair-score weights as a unit when all four still
        # match one of the preset defaults (never overwrite partial custom weights).
        weights_unmodified = any(
            all(
                k not in ts_params or kwargs.get(k) == regime[k]
                for k in _PAIR_SCORE_WEIGHT_KEYS
            )
            for regime in preset_regimes
        )
        # Detect a full-block regime transition between non-generic presets (e.g.
        # adsorbate_repositioning -> nanoparticle_restructuring) so None gates
        # from the previous preset upgrade cleanly while single-key user opt-outs
        # from the generic "any" preset stick.
        full_block_matches_other_regime = any(
            regime != targeted_pair_defaults
            and all(
                k in ts_params and kwargs.get(k) == val for k, val in regime.items()
            )
            for regime in preset_regimes[1:]
        )
        for p_key, targ_val in targeted_pair_defaults.items():
            if p_key in _PAIR_SCORE_WEIGHT_KEYS:
                if weights_unmodified:
                    kwargs[p_key] = targ_val
                continue
            preset_vals = {
                regime.get(p_key)
                for regime in preset_regimes
                if regime.get(p_key) is not None
            }
            if (
                p_key not in ts_params
                or full_block_matches_other_regime
                or kwargs.get(p_key) in preset_vals
            ):
                kwargs[p_key] = targ_val

    return kwargs
