"""Adaptive mutation weight calculation for genetic algorithm optimization.

This module provides functions to dynamically adjust mutation operator weights
and parameters based on system type, cluster properties (composition, size), and
optimization stage (generation number).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from scgo.utils.helpers import get_composition_counts

if TYPE_CHECKING:
    from scgo.system_types import AdsorbateDefinition, SystemType


def _renormalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Return normalized non-negative operator weights."""
    non_negative = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(non_negative.values())
    if total <= 0.0:
        n = len(non_negative)
        if n == 0:
            return {}
        return dict.fromkeys(non_negative, 1.0 / n)
    return {k: v / total for k, v in non_negative.items()}


def _apply_go_targeting_weights(
    weights: dict[str, float],
    *,
    freeze_core_geometry: bool,
    freeze_adsorbate_internal_geometry: bool,
    go_target_mode: str,
) -> dict[str, float]:
    """Adjust operator weights for advanced rigid-core or targeted cluster+adsorbate GO.

    Returns ``weights`` unchanged for the default ``go_target_mode="any"`` with
    ``freeze_core_geometry=False``.
    """
    if not freeze_core_geometry and go_target_mode == "any":
        return weights
    updated = dict(weights)
    if freeze_core_geometry:
        # Core-only operators are unregistered under freeze_core_geometry; drop
        # their keys so compute_mutation_weights emits no unmatched-key warning.
        for core_only in (
            "rotational",
            "mirror",
            "permutation",
            "shell_swap",
            "overlap_relief",
        ):
            updated.pop(core_only, None)
        if freeze_adsorbate_internal_geometry:
            updated.pop("flattening", None)
            updated.pop("breathing", None)
        if "fragment_reposition" in updated:
            updated["fragment_reposition"] = max(updated["fragment_reposition"], 0.48)
        return _renormalize_weights(updated)

    if go_target_mode == "adsorbate_repositioning":
        if "fragment_reposition" in updated:
            updated["fragment_reposition"] = max(updated["fragment_reposition"], 0.46)
        for core_heavy in ("flattening", "rotational", "mirror", "shell_swap"):
            if core_heavy in updated:
                updated[core_heavy] *= 0.25
        return _renormalize_weights(updated)

    if go_target_mode == "nanoparticle_restructuring":
        if "fragment_reposition" in updated:
            updated["fragment_reposition"] = min(updated["fragment_reposition"], 0.08)
        for core_op in (
            "flattening",
            "rotational",
            "mirror",
            "anisotropic_rattle",
            "breathing",
            "in_plane_slide",
            "permutation",
            "shell_swap",
        ):
            if core_op in updated:
                updated[core_op] *= 1.45
        return _renormalize_weights(updated)

    return weights


def _drop_overlap_relief_when_frozen(
    weights: dict[str, float],
    *,
    freeze_adsorbate_internal_geometry: bool,
    adsorbate_definition: AdsorbateDefinition | None,
) -> dict[str, float]:
    """Drop ``overlap_relief`` when the GA registry omits it under freeze.

    Frozen tagged adsorbate searches skip that operator; leaving the key in the
    weight table triggers a per-generation unmatched-key warning.
    """
    if (
        not freeze_adsorbate_internal_geometry
        or adsorbate_definition is None
        or not adsorbate_definition.adsorbate_symbols
        or "overlap_relief" not in weights
    ):
        return weights
    trimmed = dict(weights)
    trimmed.pop("overlap_relief")
    return _renormalize_weights(trimmed)


def _compute_stagnation_level(
    generations_without_improvement: int,
    stagnation_trigger: int,
    stagnation_full_trigger: int,
) -> float:
    """Map stagnation count to [0, 1] exploration boost level."""
    if generations_without_improvement < stagnation_trigger:
        return 0.0
    if stagnation_full_trigger <= stagnation_trigger:
        return 1.0
    progress = (generations_without_improvement - stagnation_trigger) / (
        stagnation_full_trigger - stagnation_trigger
    )
    return float(np.clip(progress, 0.0, 1.0))


_STAGNATION_BOOST_MULTIPLIERS: dict[str, float] = {
    "anisotropic_rattle": 1.25,
    "flattening": 1.15,
    "rotational": 1.10,
    "mirror": 1.10,
    # Order-disorder swaps are prime stagnation escapers for alloys.
    "permutation": 1.10,
    "breathing": 1.08,
    "overlap_relief": 1.12,
    "shell_swap": 1.08,
    "fragment_reposition": 1.15,
    "fragment_detach": 1.15,
    "in_plane_slide": 1.12,
    "in_plane_rotate": 1.12,
    "symmetry_fragment": 1.08,
    "symmetry_operator": 1.12,
}


def _apply_stagnation_boost(
    base_weights: dict[str, float],
    level: float,
    burst_multiplier: float,
) -> dict[str, float]:
    """Boost flat-landscape operators under stagnation and renormalize."""
    if level <= 0.0:
        return _renormalize_weights(base_weights)

    boosted = dict(base_weights)
    factor = 1.0 + level * max(0.0, burst_multiplier - 1.0)
    for name, mult in _STAGNATION_BOOST_MULTIPLIERS.items():
        if name in boosted:
            boosted[name] *= factor * mult

    return _renormalize_weights(boosted)


_EXPLORATORY_OPERATORS = frozenset(
    {
        "flattening",
        "rotational",
        "anisotropic_rattle",
        "mirror",
        "shell_swap",
        "fragment_reposition",
        "fragment_detach",
        "in_plane_slide",
        "in_plane_rotate",
        "symmetry_fragment",
        "symmetry_operator",
    }
)
_LOCAL_OPERATORS = frozenset({"rattle", "breathing", "permutation"})

# Carved from fragment_reposition before renormalizing (0.20 -> 0.12, 0.22 -> 0.14).
_FRAGMENT_DETACH_WEIGHT = 0.08


def _with_fragment_detach(
    weights: dict[str, float],
    *,
    enabled: bool,
) -> dict[str, float]:
    """Give ``fragment_detach`` a share of ``fragment_reposition`` when enabled."""
    if not enabled or "fragment_reposition" not in weights:
        return weights
    donor = float(weights["fragment_reposition"])
    if donor <= 2.0 * _FRAGMENT_DETACH_WEIGHT:
        return weights
    updated = dict(weights)
    updated["fragment_reposition"] = donor - _FRAGMENT_DETACH_WEIGHT
    updated["fragment_detach"] = _FRAGMENT_DETACH_WEIGHT
    return updated


def _apply_generation_mix(
    base_weights: dict[str, float],
    progress: float,
) -> dict[str, float]:
    """Favor global moves early and local moves late. Mid-run keeps the table."""
    if progress < 0.3:
        global_factor, local_factor = 1.35, 0.75
    elif progress < 0.7:
        return _renormalize_weights(base_weights)
    else:
        global_factor, local_factor = 0.55, 1.35
    mixed = dict(base_weights)
    for name, weight in mixed.items():
        if name in _EXPLORATORY_OPERATORS:
            mixed[name] = weight * global_factor
        elif name in _LOCAL_OPERATORS:
            mixed[name] = weight * local_factor
    return _renormalize_weights(mixed)


def operator_credit_weight_factor(
    unique: int,
    trials: int,
    *,
    min_trials: int = 4,
) -> float | None:
    """Selection-weight multiplier for one operator, before renormalizing.

    Returns ``None`` when the operator has fewer than ``min_trials`` relaxed
    children, so a short sample does not change how often it is picked.
    """
    if trials < min_trials:
        return None
    # A small prior keeps four early misses from pinning the weight at the floor.
    rate = (float(unique) + 2.0) / (float(trials) + 4.0)
    return float(np.clip(0.35 + 1.25 * rate, 0.35, 1.6))


def scale_weights_by_operator_credit(
    weights: list[float],
    names: list[str | None],
    stats: dict[str, dict[str, int]] | None,
    *,
    min_trials: int = 4,
) -> list[float]:
    """Down-weight operators that rarely yield a unique relaxed child."""
    if not stats or not weights:
        return weights
    adjusted: list[float] = []
    for weight, name in zip(weights, names, strict=True):
        record = stats.get(name) if name else None
        if record is None:
            adjusted.append(weight)
            continue
        trials = int(record.get("trials", 0))
        factor = operator_credit_weight_factor(
            int(record.get("unique", 0)),
            trials,
            min_trials=min_trials,
        )
        if factor is None:
            adjusted.append(weight)
            continue
        adjusted.append(weight * factor)
    total = float(sum(adjusted))
    if total <= 0.0:
        return weights
    return [weight / total for weight in adjusted]


def decay_operator_credit(stats: dict[str, dict[str, int]]) -> None:
    """Halve trial and unique counts so an early streak does not last the run."""
    for record in stats.values():
        record["trials"] = int(record.get("trials", 0)) // 2
        record["unique"] = int(record.get("unique", 0)) // 2


def snapshot_operator_credit(
    stats: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Copy counts so later updates in this generation do not change selection."""
    return {
        name: {
            "trials": int(record.get("trials", 0)),
            "unique": int(record.get("unique", 0)),
        }
        for name, record in stats.items()
    }


@dataclass(frozen=True)
class _WeightProfile:
    """Raw operator weights (``None`` → alloy base); floors/drop after normalize."""

    weights: Mapping[str, float] | None
    use_permutation: bool
    floors: Mapping[str, float] = field(default_factory=dict)
    drop: tuple[str, ...] = ()
    carve_fragment_detach: bool = False


WeightMode = Literal["adaptive", "static"]

# Alloy-only structural bases (majority vs mixed); surface keys enter as floors.
_ALLOY_STRUCTURAL_WEIGHTS: dict[str, dict[str, float]] = {
    "majority": {
        "rattle": 0.14,
        "overlap_relief": 0.14,
        "permutation": 0.18,
        "shell_swap": 0.12,
        "flattening": 0.11,
        "rotational": 0.07,
        "anisotropic_rattle": 0.11,
        "breathing": 0.05,
    },
    "mixed": {
        "rattle": 0.13,
        "overlap_relief": 0.12,
        "permutation": 0.18,
        "shell_swap": 0.14,
        "flattening": 0.10,
        "rotational": 0.07,
        "anisotropic_rattle": 0.10,
        "breathing": 0.04,
    },
}

_SURFACE_ALLOY_DROP = (
    "flattening",
    "rotational",
    "mirror",
    "anisotropic_rattle",
    "breathing",
    "shell_swap",
)

# Key: (system_type, mode, is_alloy). Adaptive and static tables differ on purpose.
_WEIGHT_PROFILES: dict[tuple[str, WeightMode, bool], _WeightProfile] = {
    ("gas_cluster", "adaptive", True): _WeightProfile(None, True),
    ("gas_cluster", "adaptive", False): _WeightProfile(
        {
            "rattle": 0.24,
            "overlap_relief": 0.18,
            "flattening": 0.18,
            "rotational": 0.14,
            "anisotropic_rattle": 0.14,
            "breathing": 0.05,
        },
        False,
    ),
    ("gas_cluster", "static", True): _WeightProfile(
        {
            "rattle": 0.20,
            "overlap_relief": 0.17,
            "permutation": 0.23,
            "shell_swap": 0.17,
            "flattening": 0.08,
            "anisotropic_rattle": 0.10,
            "breathing": 0.03,
        },
        True,
    ),
    ("gas_cluster", "static", False): _WeightProfile(
        {
            "rattle": 0.42,
            "overlap_relief": 0.24,
            "flattening": 0.10,
            "anisotropic_rattle": 0.14,
            "breathing": 0.07,
        },
        False,
    ),
    ("surface_cluster", "adaptive", True): _WeightProfile(
        None,
        True,
        floors={
            "in_plane_slide": 0.10,
            "in_plane_rotate": 0.11,
            "rotational": 0.10,
            "mirror": 0.08,
        },
    ),
    ("surface_cluster", "adaptive", False): _WeightProfile(
        {
            "rattle": 0.16,
            "overlap_relief": 0.14,
            "flattening": 0.12,
            "rotational": 0.12,
            "mirror": 0.08,
            "anisotropic_rattle": 0.12,
            "breathing": 0.05,
            "in_plane_slide": 0.10,
            "in_plane_rotate": 0.11,
        },
        False,
    ),
    ("surface_cluster", "static", True): _WeightProfile(
        {
            "rattle": 0.16,
            "overlap_relief": 0.14,
            "permutation": 0.18,
            "shell_swap": 0.12,
            "flattening": 0.08,
            "anisotropic_rattle": 0.10,
            "in_plane_slide": 0.10,
            "in_plane_rotate": 0.08,
        },
        True,
    ),
    ("surface_cluster", "static", False): _WeightProfile(
        {
            "rattle": 0.30,
            "overlap_relief": 0.20,
            "flattening": 0.10,
            "anisotropic_rattle": 0.12,
            "breathing": 0.06,
            "in_plane_slide": 0.12,
            "in_plane_rotate": 0.10,
        },
        False,
    ),
    ("gas_cluster_adsorbate", "adaptive", False): _WeightProfile(
        {
            "rattle": 0.14,
            "overlap_relief": 0.12,
            "fragment_reposition": 0.25,
            "flattening": 0.10,
            "rotational": 0.08,
            "mirror": 0.05,
            "anisotropic_rattle": 0.12,
            "breathing": 0.04,
        },
        False,
    ),
    ("gas_cluster_adsorbate", "static", False): _WeightProfile(
        {
            "rattle": 0.18,
            "overlap_relief": 0.15,
            "fragment_reposition": 0.28,
            "flattening": 0.10,
            "anisotropic_rattle": 0.14,
            "breathing": 0.05,
        },
        False,
    ),
    ("surface_cluster_adsorbate", "adaptive", False): _WeightProfile(
        {
            "rattle": 0.12,
            "overlap_relief": 0.10,
            "fragment_reposition": 0.20,
            "flattening": 0.08,
            "rotational": 0.06,
            "mirror": 0.05,
            "anisotropic_rattle": 0.10,
            "breathing": 0.04,
            "in_plane_slide": 0.12,
            "in_plane_rotate": 0.08,
        },
        False,
        carve_fragment_detach=True,
    ),
    ("surface_cluster_adsorbate", "static", False): _WeightProfile(
        {
            "rattle": 0.14,
            "overlap_relief": 0.12,
            "fragment_reposition": 0.22,
            "flattening": 0.08,
            "anisotropic_rattle": 0.12,
            "in_plane_slide": 0.14,
            "in_plane_rotate": 0.10,
        },
        False,
        carve_fragment_detach=True,
    ),
    ("surface", "adaptive", True): _WeightProfile(
        None,
        True,
        floors={"in_plane_slide": 0.28, "rattle": 0.22, "overlap_relief": 0.20},
        drop=_SURFACE_ALLOY_DROP,
    ),
    ("surface", "adaptive", False): _WeightProfile(
        {"rattle": 0.35, "overlap_relief": 0.25, "in_plane_slide": 0.40},
        False,
    ),
    ("surface", "static", True): _WeightProfile(
        {
            "rattle": 0.25,
            "overlap_relief": 0.20,
            "permutation": 0.15,
            "in_plane_slide": 0.40,
        },
        True,
    ),
    ("surface", "static", False): _WeightProfile(
        {"rattle": 0.35, "overlap_relief": 0.25, "in_plane_slide": 0.40},
        False,
    ),
    ("surface_adsorbate", "adaptive", False): _WeightProfile(
        {
            "rattle": 0.12,
            "overlap_relief": 0.12,
            "fragment_reposition": 0.38,
            "in_plane_slide": 0.28,
            "in_plane_rotate": 0.10,
        },
        False,
    ),
    ("surface_adsorbate", "static", False): _WeightProfile(
        {
            "rattle": 0.12,
            "overlap_relief": 0.10,
            "fragment_reposition": 0.38,
            "in_plane_slide": 0.28,
            "in_plane_rotate": 0.12,
        },
        False,
    ),
}


def _core_composition_for_weights(
    composition: list[str],
    has_adsorbate: bool,
    adsorbate_definition: AdsorbateDefinition | None,
) -> list[str]:
    """Composition slice used for mono/multi-element alloy weight tables."""
    if has_adsorbate and adsorbate_definition is not None:
        return [str(s) for s in adsorbate_definition.core_symbols]
    return list(composition)


def _alloy_structural_base(core_composition: list[str]) -> dict[str, float]:
    """Raw alloy structural weights chosen by majority fraction of the core."""
    element_counts = get_composition_counts(core_composition)
    total_atoms = len(core_composition)
    sorted_counts = sorted(element_counts.values(), reverse=True)
    majority_fraction = sorted_counts[0] / max(total_atoms, 1)
    key = "majority" if majority_fraction > 0.7 else "mixed"
    return _ALLOY_STRUCTURAL_WEIGHTS[key]


def _resolve_weight_profile(
    system_type: SystemType,
    mode: WeightMode,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    allow_adsorbate_surface_detachment: bool,
) -> tuple[dict[str, float], bool]:
    """Look up and normalize the operator weights for one table row."""
    from scgo.system_types import get_system_policy

    policy = get_system_policy(system_type)
    core_composition = _core_composition_for_weights(
        composition, policy.has_adsorbate, adsorbate_definition
    )
    n_core_elements = len(set(core_composition)) if core_composition else 1
    alloy = n_core_elements > 1 and policy.allow_composition_permutations
    if (system_type, mode, alloy) not in _WEIGHT_PROFILES:
        alloy = False
    profile = _WEIGHT_PROFILES[(system_type, mode, alloy)]

    raw = (
        dict(profile.weights)
        if profile.weights is not None
        else dict(_alloy_structural_base(core_composition))
    )
    # Unconstrained bare-gas AU fragment / subgroup-operator moves.
    if system_type == "gas_cluster":
        raw.setdefault("symmetry_fragment", 0.08)
        raw.setdefault("symmetry_operator", 0.06)
    if profile.carve_fragment_detach:
        raw = _with_fragment_detach(raw, enabled=allow_adsorbate_surface_detachment)
    weights = _renormalize_weights(raw)
    if profile.floors or profile.drop:
        weights = dict(weights)
        for key, floor in profile.floors.items():
            weights[key] = max(weights.get(key, 0.0), floor)
        for key in profile.drop:
            weights.pop(key, None)
        weights = _renormalize_weights(weights)
    return weights, profile.use_permutation


def calculate_system_type_weights(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None = None,
    *,
    allow_adsorbate_surface_detachment: bool = False,
) -> tuple[dict[str, float], bool]:
    """Calculate adaptive operator weights from system type and core composition."""
    return _resolve_weight_profile(
        system_type,
        "adaptive",
        composition,
        adsorbate_definition,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
    )


def _static_weights_for_system_type(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    allow_adsorbate_surface_detachment: bool = False,
) -> tuple[dict[str, float], bool]:
    """Non-adaptive operator weight tables keyed by system type."""
    return _resolve_weight_profile(
        system_type,
        "static",
        composition,
        adsorbate_definition,
        allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
    )


def calculate_size_adjustment(n_atoms: int) -> dict[str, float]:
    """Calculate size-dependent adjustments for mutation parameters."""
    if n_atoms <= 4:
        return {
            "rattle_strength": 1.0,
            "mutation_probability": 0.30,
            "rattle_prop": 0.4,
        }
    if n_atoms <= 10:
        return {
            "rattle_strength": 0.8,
            "mutation_probability": 0.25,
            "rattle_prop": 0.3,
        }
    return {
        "rattle_strength": 0.6,
        "mutation_probability": 0.20,
        "rattle_prop": 0.25,
    }


def calculate_generation_adjustment(
    current_generation: int,
    total_generations: int,
) -> dict[str, float]:
    """Calculate generation-dependent adjustments for mutation parameters."""
    progress = current_generation / max(total_generations, 1)

    if progress < 0.3:
        return {
            "mutation_probability_multiplier": 1.5,
            "rattle_strength_multiplier": 1.2,
        }
    if progress < 0.7:
        return {
            "mutation_probability_multiplier": 1.0,
            "rattle_strength_multiplier": 1.0,
        }
    return {
        "mutation_probability_multiplier": 0.7,
        "rattle_strength_multiplier": 0.8,
    }


_EXACT_GAS_OPERATOR_WEIGHTS = {"rattle": 0.6, "symmetry_fragment": 0.4}


def get_adaptive_mutation_config(
    composition: list[str],
    current_generation: int = 0,
    total_generations: int = 10,
    use_adaptive: bool = True,
    generations_without_improvement: int = 0,
    stagnation_trigger: int = 4,
    stagnation_full_trigger: int = 8,
    aggressive_burst_multiplier: float = 1.8,
    max_mutation_probability: float = 0.65,
    system_type: SystemType = "gas_cluster",
    adsorbate_definition: AdsorbateDefinition | None = None,
    allow_adsorbate_surface_detachment: bool = False,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    go_target_mode: str = "any",
    target_point_group: str | None = None,
) -> dict:
    """Get complete adaptive mutation configuration."""
    from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group

    exact_gas = normalize_point_group(
        target_point_group
    ) is not None and enforce_exact_symmetry(system_type)
    progress = current_generation / max(total_generations, 1)

    def _finalize_targeted(
        weights: dict[str, float],
        perm: bool,
        mut_prob: float,
    ) -> tuple[dict[str, float], bool, float]:
        if exact_gas:
            return weights, perm, mut_prob
        w = _drop_overlap_relief_when_frozen(
            weights,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            adsorbate_definition=adsorbate_definition,
        )
        w = _apply_go_targeting_weights(
            w,
            freeze_core_geometry=freeze_core_geometry,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            go_target_mode=go_target_mode,
        )
        if freeze_core_geometry:
            return w, False, max(float(mut_prob), 0.80)
        if go_target_mode == "adsorbate_repositioning":
            return w, perm, max(float(mut_prob), 0.55)
        return w, perm, float(mut_prob)

    if not use_adaptive:
        if exact_gas:
            operator_weights, use_permutation = dict(_EXACT_GAS_OPERATOR_WEIGHTS), False
        else:
            operator_weights, use_permutation = _static_weights_for_system_type(
                system_type,
                composition,
                adsorbate_definition,
                allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
            )
        operator_weights, use_permutation, static_mut_prob = _finalize_targeted(
            operator_weights, use_permutation, 0.2
        )
        return {
            "operator_weights": operator_weights,
            "use_permutation": use_permutation,
            "mutation_probability": static_mut_prob,
            "rattle_strength": 0.8,
            "rattle_prop": 0.3,
            "anisotropic_in_plane_strength": 1.0,
            "anisotropic_normal_strength": 0.2,
            "anisotropic_rattle_prop": 0.5,
            "exploratory_crossover_probability": 0.2,
            "unary_offspring_fraction": 0.0,
            "permutation_probability": 0.4,
        }

    n_atoms = len(composition)

    if exact_gas:
        operator_weights, use_permutation = dict(_EXACT_GAS_OPERATOR_WEIGHTS), False
    else:
        operator_weights, use_permutation = calculate_system_type_weights(
            system_type,
            composition,
            adsorbate_definition=adsorbate_definition,
            allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        )
        operator_weights = _apply_generation_mix(operator_weights, progress)

    size_params = calculate_size_adjustment(n_atoms)
    gen_adjustments = calculate_generation_adjustment(
        current_generation,
        total_generations,
    )

    final_mutation_prob = (
        size_params["mutation_probability"]
        * gen_adjustments["mutation_probability_multiplier"]
    )
    final_rattle_strength = (
        size_params["rattle_strength"] * gen_adjustments["rattle_strength_multiplier"]
    )
    final_rattle_prop = size_params["rattle_prop"]
    anisotropic_in_plane_strength = float(
        np.clip(final_rattle_strength * 1.25, 0.4, 1.8)
    )
    anisotropic_normal_strength = float(np.clip(final_rattle_strength * 0.35, 0.1, 0.6))
    anisotropic_rattle_prop = float(np.clip(final_rattle_prop * 1.10, 0.1, 0.9))

    final_mutation_prob = float(
        np.clip(final_mutation_prob, 0.1, max_mutation_probability)
    )
    final_rattle_strength = float(np.clip(final_rattle_strength, 0.3, 1.2))
    final_rattle_prop = float(np.clip(final_rattle_prop, 0.1, 0.9))

    level = _compute_stagnation_level(
        generations_without_improvement,
        stagnation_trigger=stagnation_trigger,
        stagnation_full_trigger=stagnation_full_trigger,
    )

    operator_weights = _apply_stagnation_boost(
        operator_weights,
        level=level,
        burst_multiplier=aggressive_burst_multiplier,
    )
    if level > 0.0:
        burst_scale = 1.0 + level * max(0.0, aggressive_burst_multiplier - 1.0)
        final_mutation_prob = float(
            np.clip(
                final_mutation_prob * burst_scale,
                0.1,
                max_mutation_probability,
            )
        )
        final_rattle_strength = float(
            np.clip(final_rattle_strength * burst_scale, 0.3, 1.2)
        )
        final_rattle_prop = float(np.clip(final_rattle_prop * burst_scale, 0.1, 0.9))
        anisotropic_in_plane_strength = float(
            np.clip(
                anisotropic_in_plane_strength * burst_scale,
                0.4,
                2.0,
            )
        )
        anisotropic_normal_strength = float(
            np.clip(
                anisotropic_normal_strength * (1.0 + 0.5 * level),
                0.1,
                0.8,
            )
        )
        anisotropic_rattle_prop = float(
            np.clip(
                anisotropic_rattle_prop * burst_scale,
                0.1,
                0.95,
            )
        )

    if progress < 0.3:
        explore_base = 0.35
        permutation_probability = 0.4
    elif progress < 0.7:
        explore_base = 0.20
        permutation_probability = 0.25
    else:
        explore_base = 0.12
        permutation_probability = float(min(0.4, 2.0 / max(n_atoms, 1)))
    exploratory_crossover_probability = float(
        np.clip(explore_base + level * (0.60 - explore_base), 0.05, 0.60)
    )
    unary_offspring_fraction = float(np.clip(0.40 * level, 0.0, 0.40))
    operator_weights, use_permutation, final_mutation_prob = _finalize_targeted(
        operator_weights, use_permutation, final_mutation_prob
    )

    return {
        "operator_weights": operator_weights,
        "use_permutation": use_permutation,
        "mutation_probability": float(final_mutation_prob),
        "rattle_strength": float(final_rattle_strength),
        "rattle_prop": float(final_rattle_prop),
        "anisotropic_in_plane_strength": float(anisotropic_in_plane_strength),
        "anisotropic_normal_strength": float(anisotropic_normal_strength),
        "anisotropic_rattle_prop": float(anisotropic_rattle_prop),
        "exploratory_crossover_probability": exploratory_crossover_probability,
        "unary_offspring_fraction": unary_offspring_fraction,
        "permutation_probability": float(permutation_probability),
    }
