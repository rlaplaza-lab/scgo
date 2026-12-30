"""Radii-anchored and quantile-normalized defaults for NEB minima pair selection.

Hard gates and ranking weights used by
``scgo.ts_search.transition_state_io.select_structure_pairs``. Override via
``ts_params`` (see docs ``parameters.rst``). Length gates default to ``"auto"``
and resolve proportionally to the active block's mean covalent bond length
``d_cov`` while always honoring explicit numeric overrides.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from scgo.constants import is_auto_sentinel
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.system_types import SystemType
from scgo.system_types.policy import (
    effective_cluster_adsorbate_target_mode,
    get_system_policy,
)
from scgo.utils.validation import validate_positive

# Endpoint-mismatch & pair-gate covalent-bond-length (d_cov) multipliers.
_MISMATCH_REPOS_SURF = 0.28
_MISMATCH_REPOS_GAS = 0.22
# "any" is intentionally a superset of both repositioning and restructuring
# (repos <= restruct <= any) in both gas and surface regimes.
_MISMATCH_RESTRUCT_SURF = 1.00
_MISMATCH_RESTRUCT_GAS = 0.72
_MISMATCH_GAS_ADS = 0.75
_MISMATCH_SUPPORTED = 1.00
_MISMATCH_SLAB_HOP_MULT = 2.00

_ADS_CORES_D_COV_FALLBACK_CAP_A = 2.0
_CORE_RMS_MAX_DEFAULT_SURF = 0.88
_CORE_RMS_MAX_DEFAULT_GAS = 0.72
_CORE_RMS_MAX_REPOS_FROZEN = 0.14
_CORE_RMS_MAX_REPOS_SURF = 0.22
_CORE_RMS_MAX_REPOS_GAS = 0.18
_CORE_RMS_MIN_RESTRUCT_SURF = 0.20
_CORE_RMS_MIN_RESTRUCT_GAS = 0.18
_ADS_HOP_MIN_REPOS = 0.32

# Shared surface/adsorbate hop-bucket & pair-scoring constants
# (used by transition_state_io & transition_state_run).
PAIR_SCORE_SURF_ADS_D_COV_FLOOR: float = 1.5
PAIR_HOP_BUCKET_SURF_ADS_MIN_MULT: float = 0.55
PAIR_HOP_BUCKET_SURF_ADS_MAX_MULT: float = 1.90
PAIR_HOP_BUCKET_CLUSTER_ANY_MAX_MULT: float = 1.35
PAIR_HOP_BUCKET_REPOS_MAX_MULT: float = 1.25

PAIR_SCORE_GAP_CENTER_ADS: tuple[float, float, float] = (35.0, 0.12, 0.55)
PAIR_SCORE_GAP_CENTER_BARE: tuple[float, float, float] = (40.0, 0.15, 0.75)
PAIR_SCORE_GAP_WIDTH_MIN: float = 0.25
PAIR_SCORE_GAP_WIDTH_STD_MULT: float = 0.50
PAIR_SCORE_GAP_WIDTH_STD_OFFSET: float = 0.20
PAIR_SCORE_CUM_SCALE_SURF_MULT: float = 0.042
PAIR_SCORE_CUM_SCALE_GAS_MULT: float = 0.035
PAIR_SCORE_CUM_SCALE_D_COV_FLOOR: float = 1.80
PAIR_SCORE_CORE_DIST_SURF_MULT: float = 0.18
PAIR_SCORE_CORE_DIST_GAS_MULT: float = 0.14
PAIR_SCORE_CORE_DIST_D_COV_FLOOR: float = 1.90
PAIR_SCORE_RESTRUCT_MM_WIDTH_MIN: float = 0.15
PAIR_SCORE_RESTRUCT_MM_WIDTH_MULT: float = 0.30
PAIR_SCORE_RESTRUCT_CORE_BELL_MULT: float = 0.34
PAIR_SCORE_RESTRUCT_ADS_DAMP_OFFSET_MULT: float = 0.36
PAIR_SCORE_RESTRUCT_ADS_DAMP_MIN: float = 0.30
PAIR_SCORE_RESTRUCT_ADS_DAMP_MULT: float = 0.80
PAIR_SCORE_REPOS_HOP_CENTER_MULT: float = 0.75
PAIR_SCORE_REPOS_HOP_WIDTH_MIN: float = 0.35
PAIR_SCORE_REPOS_HOP_WIDTH_MULT: float = 0.42
PAIR_SCORE_SURF_ADS_HOP_CENTER_MULT: float = 1.25
PAIR_SCORE_SURF_ADS_HOP_WIDTH_MIN: float = 0.55
PAIR_SCORE_SURF_ADS_HOP_WIDTH_MULT: float = 0.60
PAIR_SCORE_ANY_HOP_OVER_MULT: float = 1.25
PAIR_SCORE_ANY_HOP_WIDTH_MIN: float = 0.40
PAIR_SCORE_ANY_HOP_WIDTH_MULT: float = 0.55
PAIR_SCORE_LOW_ENERGY_BONUS: float = 0.10
PAIR_SCORE_LOW_ENERGY_DECAY: float = 2.0


def resolve_max_endpoint_mismatch(
    max_endpoint_mismatch: float | str | None,
    *,
    system_type: SystemType | None = None,
    symbols: Sequence[str] | None = None,
    target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
) -> float | None:
    """Resolve ``max_endpoint_mismatch`` (``None``, explicit float, or ``'auto'`` in units of ``d_cov``)."""
    if max_endpoint_mismatch is None:
        return None
    if not is_auto_sentinel(max_endpoint_mismatch):
        validate_positive(
            "max_endpoint_mismatch",
            cast(float, max_endpoint_mismatch),
            strict=False,
        )
        return float(max_endpoint_mismatch)
    d_cov = mean_covalent_bond_length(symbols or ())
    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )
    surface_aware = (
        get_system_policy(system_type).uses_surface
        if system_type is not None
        else False
    )
    if eff_mode == "adsorbate_repositioning":
        return float(
            (_MISMATCH_REPOS_SURF if surface_aware else _MISMATCH_REPOS_GAS) * d_cov
        )
    if eff_mode == "nanoparticle_restructuring":
        return float(
            (_MISMATCH_RESTRUCT_SURF if surface_aware else _MISMATCH_RESTRUCT_GAS)
            * d_cov
        )
    if system_type is None or system_type == "gas_cluster":
        return None
    if system_type == "gas_cluster_adsorbate":
        return float(_MISMATCH_GAS_ADS * d_cov)
    if system_type in {"surface_cluster", "surface_cluster_adsorbate"}:
        return float(_MISMATCH_SUPPORTED * d_cov)
    # Bare surface / surface_adsorbate: vacancy & slab-registry site hops span ~2 host bond lengths.
    return float(_MISMATCH_SLAB_HOP_MULT * max(d_cov, PAIR_SCORE_SURF_ADS_D_COV_FLOOR))


def resolve_pair_selection_gates(
    *,
    surface_aware: bool,
    adsorbate_aware: bool,
    target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    core_symbols: Sequence[str] | None = None,
    adsorbate_symbols: Sequence[str] | None = None,
    pair_core_rms_min: float | str | None = None,
    pair_core_rms_max: float | str | None = None,
    pair_ads_hop_min: float | str | None = None,
    pair_ads_hop_max: float | str | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Resolve ``(core_rms_min, core_rms_max, ads_hop_min, ads_hop_max)`` in Angstroms."""
    d_core = mean_covalent_bond_length(core_symbols or ())
    d_ads = (
        mean_covalent_bond_length(adsorbate_symbols)
        if adsorbate_symbols
        else min(d_core, _ADS_CORES_D_COV_FALLBACK_CAP_A)
    )
    d_hop_ref = 0.5 * (d_core + d_ads)
    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )

    def _res(
        name: str, raw: float | str | None, auto_val: float | None
    ) -> float | None:
        if raw is None:
            return None
        if is_auto_sentinel(raw):
            return auto_val
        validate_positive(name, raw, strict=False)  # type: ignore[arg-type]
        return float(raw)

    def _validate_bounds(
        cmin: float | None,
        cmax: float | None,
        amin: float | None,
        amax: float | None,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        if cmin is not None and cmax is not None and cmin > cmax:
            raise SCGOValidationError(
                f"pair_core_rms_min ({cmin:.4f}) cannot exceed pair_core_rms_max ({cmax:.4f})."
            )
        if amin is not None and amax is not None and amin > amax:
            raise SCGOValidationError(
                f"pair_ads_hop_min ({amin:.4f}) cannot exceed pair_ads_hop_max ({amax:.4f})."
            )
        return (cmin, cmax, amin, amax)

    if not adsorbate_aware:
        return _validate_bounds(
            _res("pair_core_rms_min", pair_core_rms_min, None),
            _res("pair_core_rms_max", pair_core_rms_max, None),
            _res("pair_ads_hop_min", pair_ads_hop_min, None),
            _res("pair_ads_hop_max", pair_ads_hop_max, None),
        )

    default_core_max = (
        _CORE_RMS_MAX_DEFAULT_SURF if surface_aware else _CORE_RMS_MAX_DEFAULT_GAS
    ) * d_core
    if eff_mode == "adsorbate_repositioning":
        auto_core_max = (
            _CORE_RMS_MAX_REPOS_FROZEN * d_core
            if freeze_core_geometry
            else (
                (_CORE_RMS_MAX_REPOS_SURF if surface_aware else _CORE_RMS_MAX_REPOS_GAS)
                * d_core
            )
        )
        auto_core_min = None
        auto_ads_min = _ADS_HOP_MIN_REPOS * d_hop_ref
    elif eff_mode == "nanoparticle_restructuring":
        auto_core_min = (
            _CORE_RMS_MIN_RESTRUCT_SURF if surface_aware else _CORE_RMS_MIN_RESTRUCT_GAS
        ) * d_core
        auto_core_max = default_core_max
        auto_ads_min = None
    else:
        auto_core_min = None
        auto_core_max = default_core_max
        auto_ads_min = None

    return _validate_bounds(
        _res("pair_core_rms_min", pair_core_rms_min, auto_core_min),
        _res("pair_core_rms_max", pair_core_rms_max, auto_core_max),
        _res("pair_ads_hop_min", pair_ads_hop_min, auto_ads_min),
        _res("pair_ads_hop_max", pair_ads_hop_max, None),
    )


def pair_selection_param_defaults(
    *,
    adsorbate_aware: bool,
    target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
) -> dict[str, Any]:
    """Return default pair-selection knobs for a system regime.

    Scale knobs default to ``"auto"`` (resolved at runtime from empirical pool
    quantiles anchored by covalent radii) while normalized term weights sum to 1.
    """
    base_scales: dict[str, Any] = {
        "pair_score_gap_center": "auto",
        "pair_score_gap_width": "auto",
        "pair_score_cum_scale": "auto",
        "pair_score_mismatch_scale": "auto",
        "pair_score_core_rms_scale": "auto",
        "pair_core_rms_max": None,
    }
    if not adsorbate_aware:
        return {
            **base_scales,
            "pair_score_w_gap": 0.45,
            "pair_score_w_distinct": 0.30,
            "pair_score_w_mismatch": 0.25,
            "pair_score_w_core": 0.0,
        }

    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )
    if eff_mode == "adsorbate_repositioning":
        return {
            **base_scales,
            "pair_score_w_gap": 0.15,
            "pair_score_w_distinct": 0.25,
            "pair_score_w_mismatch": 0.20,
            "pair_score_w_core": 0.40,
            "pair_core_rms_min": None,
            "pair_core_rms_max": "auto",
            "pair_ads_hop_min": "auto",
            "pair_ads_hop_max": None,
        }
    if eff_mode == "nanoparticle_restructuring":
        return {
            **base_scales,
            "pair_score_w_gap": 0.20,
            "pair_score_w_distinct": 0.25,
            "pair_score_w_mismatch": 0.15,
            "pair_score_w_core": 0.40,
            "pair_core_rms_min": "auto",
            "pair_core_rms_max": "auto",
            "pair_ads_hop_min": None,
            "pair_ads_hop_max": None,
        }
    return {
        **base_scales,
        "pair_score_w_gap": 0.25,
        "pair_score_w_distinct": 0.20,
        "pair_score_w_mismatch": 0.25,
        "pair_score_w_core": 0.30,
        "pair_core_rms_max": "auto",
    }
