"""Tunable defaults for NEB minima pair selection.

Hard gates and ranking scales used by
``scgo.ts_search.transition_state_io.select_structure_pairs``. Override via
``ts_params`` (see docs ``parameters.rst``). Values depend on whether the system
uses a surface and/or an adsorbate.

Regime mapping (deliberate, see ``pair_selection_param_defaults``):

- ``gas_cluster`` / ``surface_cluster`` -> BARE regime: a supported metal
  cluster IS the whole mobile part, so bare distinctness + energy-gap ranking
  applies; there is no separate adsorbate block to gate.
- ``gas_cluster_adsorbate`` / ``surface_cluster_adsorbate`` /
  ``surface_adsorbate`` -> ADSORBATE regime with the core-RMS hard gate. For
  ``surface_adsorbate`` on a searchable top layer the runner infers the mobile
  top-layer block as the "core" (see ``run_transition_state_search``), so
  ``pair_core_rms_max`` bounds top-layer registry drift between paired minima;
  whole-layer registry variants that exceed it are intentionally filtered
  before NEB budget is spent.
"""

from __future__ import annotations

from typing import Any

from scgo.system_types.policy import (
    effective_cluster_adsorbate_target_mode,
)

# Hard gate: max core RMS (Å) for adsorbate+core pairing.
DEFAULT_PAIR_CORE_RMS_MAX_GAS = 1.5
DEFAULT_PAIR_CORE_RMS_MAX_SURFACE = 2.0

# Targeted adsorbate-repositioning gates (Å): keep core in the same isomer/registry
# while requiring genuine site-to-site adsorbate travel.
REPOSITION_PAIR_CORE_RMS_MAX_GAS = 0.45
REPOSITION_PAIR_CORE_RMS_MAX_SURFACE = 0.55
REPOSITION_FROZEN_PAIR_CORE_RMS_MAX = 0.35
REPOSITION_PAIR_ADS_HOP_MIN = 0.65
REPOSITION_MAX_ENDPOINT_MISMATCH_GAS = 0.55
REPOSITION_MAX_ENDPOINT_MISMATCH_SURFACE = 0.70

# Targeted nanoparticle-restructuring gates (Å): require genuine core isomer or
# support-registry rearrangement while bounding complete multi-step scrambles.
RESTRUCTURE_PAIR_CORE_RMS_MIN_GAS = 0.45
RESTRUCTURE_PAIR_CORE_RMS_MIN_SURFACE = 0.50
RESTRUCTURE_PAIR_CORE_RMS_MAX_GAS = 1.8
RESTRUCTURE_PAIR_CORE_RMS_MAX_SURFACE = 2.2
RESTRUCTURE_MAX_ENDPOINT_MISMATCH_GAS = 1.8
RESTRUCTURE_MAX_ENDPOINT_MISMATCH_SURFACE = 2.5

# Soft ranking scales (Å or eV) and weights. Adsorbate path prefers similar
# cores + mid energy gap + some adsorbate site displacement; bare path prefers
# structural distinctness + mid gap.
_ADSORBATE_GAS: dict[str, float] = {
    "pair_score_gap_center": 0.50,
    "pair_score_gap_width": 0.45,
    "pair_score_cum_scale": 0.08,
    "pair_score_mismatch_scale": 0.35,
    "pair_score_core_rms_scale": 0.35,
    "pair_score_w_gap": 0.25,
    "pair_score_w_distinct": 0.20,
    "pair_score_w_mismatch": 0.25,
    "pair_score_w_core": 0.30,
}

_ADSORBATE_SURFACE: dict[str, float] = {
    "pair_score_gap_center": 0.55,
    "pair_score_gap_width": 0.50,
    "pair_score_cum_scale": 0.10,
    "pair_score_mismatch_scale": 0.45,
    "pair_score_core_rms_scale": 0.45,
    "pair_score_w_gap": 0.25,
    "pair_score_w_distinct": 0.20,
    "pair_score_w_mismatch": 0.25,
    "pair_score_w_core": 0.30,
}

_BARE_GAS: dict[str, float] = {
    "pair_score_gap_center": 0.25,
    "pair_score_gap_width": 0.45,
    "pair_score_cum_scale": 0.09,
    "pair_score_mismatch_scale": 0.35,
    "pair_score_core_rms_scale": 0.35,
    "pair_score_w_gap": 0.45,
    "pair_score_w_distinct": 0.30,
    "pair_score_w_mismatch": 0.25,
    "pair_score_w_core": 0.0,
}

_BARE_SURFACE: dict[str, float] = {
    "pair_score_gap_center": 0.30,
    "pair_score_gap_width": 0.55,
    "pair_score_cum_scale": 0.12,
    "pair_score_mismatch_scale": 0.45,
    "pair_score_core_rms_scale": 0.45,
    "pair_score_w_gap": 0.45,
    "pair_score_w_distinct": 0.30,
    "pair_score_w_mismatch": 0.25,
    "pair_score_w_core": 0.0,
}


_REPOSITION_SCORE_OVERRIDES: dict[str, Any] = {
    "pair_score_gap_center": 0.35,
    "pair_score_gap_width": 0.45,
    "pair_score_cum_scale": 0.35,
    "pair_score_mismatch_scale": 0.22,
    "pair_score_core_rms_scale": 0.18,
    "pair_score_w_gap": 0.15,
    "pair_score_w_distinct": 0.25,
    "pair_score_w_mismatch": 0.20,
    "pair_score_w_core": 0.40,
    "pair_core_rms_min": None,
    "pair_ads_hop_min": REPOSITION_PAIR_ADS_HOP_MIN,
    "pair_ads_hop_max": None,
}

_RESTRUCTURE_SCORE_OVERRIDES: dict[str, Any] = {
    "pair_score_gap_center": 0.45,
    "pair_score_gap_width": 0.55,
    "pair_score_cum_scale": 0.20,
    "pair_score_mismatch_scale": 0.85,
    "pair_score_core_rms_scale": 0.55,
    "pair_score_w_gap": 0.20,
    "pair_score_w_distinct": 0.25,
    "pair_score_w_mismatch": 0.15,
    "pair_score_w_core": 0.40,
    "pair_ads_hop_min": None,
    "pair_ads_hop_max": None,
}


def targeted_max_endpoint_mismatch_default(
    *,
    surface_aware: bool,
    target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
) -> float | None:
    """Return targeted ``max_endpoint_mismatch`` override, or ``None`` for ``'any'``."""
    eff_mode = effective_cluster_adsorbate_target_mode(
        target_mode, freeze_core_geometry=freeze_core_geometry
    )
    if eff_mode == "adsorbate_repositioning":
        return (
            REPOSITION_MAX_ENDPOINT_MISMATCH_SURFACE
            if surface_aware
            else REPOSITION_MAX_ENDPOINT_MISMATCH_GAS
        )
    if eff_mode == "nanoparticle_restructuring":
        return (
            RESTRUCTURE_MAX_ENDPOINT_MISMATCH_SURFACE
            if surface_aware
            else RESTRUCTURE_MAX_ENDPOINT_MISMATCH_GAS
        )
    return None


def pair_selection_param_defaults(
    *,
    surface_aware: bool,
    adsorbate_aware: bool,
    target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
) -> dict[str, Any]:
    """Return default pair-selection knobs for a system regime.

    When ``target_mode == "any"`` and ``freeze_core_geometry`` is ``False``,
    returns the exact general-purpose defaults so default TS runs consider any
    mechanism sorted purely by success-chance heuristics.
    """
    if adsorbate_aware:
        eff_mode = effective_cluster_adsorbate_target_mode(
            target_mode, freeze_core_geometry=freeze_core_geometry
        )
        score: dict[str, Any] = dict(
            _ADSORBATE_SURFACE if surface_aware else _ADSORBATE_GAS
        )
        if eff_mode == "adsorbate_repositioning":
            score.update(_REPOSITION_SCORE_OVERRIDES)
            score["pair_core_rms_max"] = (
                REPOSITION_FROZEN_PAIR_CORE_RMS_MAX
                if freeze_core_geometry
                else (
                    REPOSITION_PAIR_CORE_RMS_MAX_SURFACE
                    if surface_aware
                    else REPOSITION_PAIR_CORE_RMS_MAX_GAS
                )
            )
            return score
        if eff_mode == "nanoparticle_restructuring":
            score.update(_RESTRUCTURE_SCORE_OVERRIDES)
            score["pair_core_rms_min"] = (
                RESTRUCTURE_PAIR_CORE_RMS_MIN_SURFACE
                if surface_aware
                else RESTRUCTURE_PAIR_CORE_RMS_MIN_GAS
            )
            score["pair_core_rms_max"] = (
                RESTRUCTURE_PAIR_CORE_RMS_MAX_SURFACE
                if surface_aware
                else RESTRUCTURE_PAIR_CORE_RMS_MAX_GAS
            )
            return score
        score["pair_core_rms_max"] = (
            DEFAULT_PAIR_CORE_RMS_MAX_SURFACE
            if surface_aware
            else DEFAULT_PAIR_CORE_RMS_MAX_GAS
        )
        return score
    score = dict(_BARE_SURFACE if surface_aware else _BARE_GAS)
    score["pair_core_rms_max"] = None
    return score
