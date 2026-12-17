"""Radii-anchored and quantile-normalized defaults for NEB minima pair selection.

Hard gates and ranking weights used by
``scgo.ts_search.transition_state_io.select_structure_pairs``. Override via
``ts_params`` (see docs ``parameters.rst``). Length gates default to ``"auto"``
and resolve proportionally to the active block's mean covalent bond length
``d_cov`` while always honoring explicit numeric overrides.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from scgo.constants import is_auto_sentinel
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.system_types import SystemType
from scgo.system_types.policy import effective_cluster_adsorbate_target_mode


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
        return float(max_endpoint_mismatch)
    d_cov = mean_covalent_bond_length(symbols or ())
    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )
    surface_aware = system_type in {
        "surface_cluster",
        "surface_cluster_adsorbate",
        "surface",
        "surface_adsorbate",
    }
    if eff_mode == "adsorbate_repositioning":
        return float((0.28 if surface_aware else 0.22) * d_cov)
    if eff_mode == "nanoparticle_restructuring":
        return float((1.00 if surface_aware else 0.72) * d_cov)
    if system_type == "gas_cluster":
        return None
    if system_type == "gas_cluster_adsorbate":
        return float(0.75 * d_cov)
    if system_type == "surface_cluster_adsorbate":
        return float(1.00 * d_cov)
    if system_type == "surface_cluster":
        return float(1.00 * d_cov)
    # Bare surface / surface_adsorbate: vacancy & slab-registry site hops span ~2 host bond lengths.
    return float(2.00 * max(d_cov, 1.50))


def targeted_max_endpoint_mismatch_default(
    *,
    target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
) -> str | None:
    """Return ``'auto'`` targeted ``max_endpoint_mismatch`` sentinel, or ``None`` for ``'any'``."""
    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )
    if eff_mode in {"adsorbate_repositioning", "nanoparticle_restructuring"}:
        return "auto"
    return None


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
        else min(d_core, 2.0)
    )
    d_hop_ref = 0.5 * (d_core + d_ads)
    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )

    def _res(raw: float | str | None, auto_val: float | None) -> float | None:
        if raw is None:
            return None
        if is_auto_sentinel(raw):
            return auto_val
        return float(raw)

    if not adsorbate_aware:
        return (
            _res(pair_core_rms_min, None),
            _res(pair_core_rms_max, None),
            _res(pair_ads_hop_min, None),
            _res(pair_ads_hop_max, None),
        )

    if eff_mode == "adsorbate_repositioning":
        auto_core_max = (
            0.14 * d_core
            if freeze_core_geometry
            else ((0.22 if surface_aware else 0.18) * d_core)
        )
        auto_core_min = None
        auto_ads_min = 0.32 * d_hop_ref
    elif eff_mode == "nanoparticle_restructuring":
        auto_core_min = (0.20 if surface_aware else 0.18) * d_core
        auto_core_max = (0.88 if surface_aware else 0.72) * d_core
        auto_ads_min = None
    else:
        auto_core_min = None
        auto_core_max = (0.88 if surface_aware else 0.72) * d_core
        auto_ads_min = None

    return (
        _res(pair_core_rms_min, auto_core_min),
        _res(pair_core_rms_max, auto_core_max),
        _res(pair_ads_hop_min, auto_ads_min),
        _res(pair_ads_hop_max, None),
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
    }
    if not adsorbate_aware:
        return {
            **base_scales,
            "pair_score_w_gap": 0.45,
            "pair_score_w_distinct": 0.30,
            "pair_score_w_mismatch": 0.25,
            "pair_score_w_core": 0.0,
            "pair_core_rms_max": None,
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
