"""Analytical degree-of-freedom mutation priors, smooth schedules, and discounted bandit credit."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from scgo.constants import (
    DEFAULT_GA_AGGRESSIVE_BURST_MULTIPLIER,
    DEFAULT_GA_FREEZE_CORE_MIN_MUTATION_PROB,
    DEFAULT_GA_MAX_MUTATION_PROBABILITY,
    DEFAULT_GA_MUTATION_PROBABILITY,
    DEFAULT_GA_REPOS_MIN_MUTATION_PROB,
    DEFAULT_GA_STAGNATION_FULL_TRIGGER,
    DEFAULT_GA_STAGNATION_TRIGGER,
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
)
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.system_types.policy import normalize_cluster_adsorbate_target_mode
from scgo.utils.helpers import get_composition_counts
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from scgo.system_types import AdsorbateDefinition, SystemType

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
_STATIC_DEFAULT_MUTATION_PROB: float = 0.2
_ADAPTIVE_MUTATION_PROB_ANCHOR: float = DEFAULT_GA_MUTATION_PROBABILITY

_STAGNATION_BOOST_MULTIPLIERS: dict[str, float] = {
    "anisotropic_rattle": 1.25,
    "flattening": 1.15,
    "rotational": 1.10,
    "mirror": 1.10,
    "permutation": 1.18,
    "breathing": 1.08,
    "shell_swap": 1.12,
    "fragment_reposition": 1.15,
    "fragment_detach": 1.15,
    "in_plane_slide": 1.12,
    "in_plane_rotate": 1.12,
    "symmetry_fragment": 1.10,
    "symmetry_operator": 1.12,
}

_EXACT_GAS_OPERATOR_WEIGHTS = {"rattle": 0.6, "symmetry_fragment": 0.4}
_BANDIT_DISCOUNT_GAMMA: float = 0.85
DEFAULT_OPERATOR_CREDIT_MIN_TRIALS: float = 3.0
_MIN_ADAPTIVE_MUTATION_FLOOR: float = 0.10
_ENTROPY_EPS: float = 1e-9


def _renormalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Return normalized non-negative operator weights."""
    non_negative = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(non_negative.values())
    if total <= 0.0:
        n = len(non_negative)
        if n == 0:
            return {}
        return dict.fromkeys(non_negative, 1.0 / n)
    return {k: v / total for k, v in non_negative.items()}


def normalize_weight_vector(
    weights: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return a non-negative probability vector summing to 1 (or zeros if non-positive)."""
    arr = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    total = float(np.sum(arr))
    if arr.size == 0 or not math.isfinite(total) or total <= 0.0:
        return np.zeros_like(arr, dtype=float)
    return arr / total


def dof_partition_fractions(
    adsorbate_definition: AdsorbateDefinition | None,
) -> tuple[float, float]:
    """DOF-proportional ``(core_frac, ads_frac)`` for ``_core``/``_ads`` operator variants."""
    if adsorbate_definition is None:
        return (1.0, 0.0)
    n_core = max(0, len(adsorbate_definition.core_symbols))
    n_ads = max(0, len(adsorbate_definition.adsorbate_symbols))
    if n_core == 0 or n_ads == 0:
        return (1.0, 0.0) if n_core > 0 or n_ads == 0 else (0.0, 1.0)
    n_frags = len(adsorbate_definition.effective_fragment_lengths)
    d_core = float(3 * n_core)
    d_ads = float(max(1, 3 * max(1, n_ads - max(0, n_frags // 2))))
    c_frac = float(np.clip(d_core / (d_core + d_ads), 0.15, 0.85))
    return (c_frac, 1.0 - c_frac)


def core_composition_for_operators(
    composition: list[str],
    has_adsorbate: bool,
    adsorbate_definition: AdsorbateDefinition | None,
    *,
    slab_is_search_target: bool = False,
) -> list[str]:
    """Composition slice used for core / mobile-slab structural and compositional DOFs."""
    if has_adsorbate and adsorbate_definition is not None:
        if adsorbate_definition.core_symbols:
            return [str(s) for s in adsorbate_definition.core_symbols]
        if slab_is_search_target:
            n_ads = len(adsorbate_definition.adsorbate_symbols)
            n_slab_mob = max(0, len(composition) - n_ads)
            return [str(s) for s in composition[:n_slab_mob]]
        return []
    return [str(s) for s in composition]


def calculate_system_type_weights(
    system_type: SystemType,
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition | None = None,
    *,
    allow_adsorbate_surface_detachment: bool = False,
) -> tuple[dict[str, float], bool]:
    """Calculate DOF-derived operator weights from system type and composition."""
    from scgo.system_types import get_system_policy

    policy = get_system_policy(system_type)
    is_surface = bool(policy.uses_surface)
    is_slab_target = bool(policy.slab_is_search_target)
    has_ads = bool(policy.has_adsorbate and adsorbate_definition is not None)

    core_comp = core_composition_for_operators(
        composition,
        policy.has_adsorbate,
        adsorbate_definition,
        slab_is_search_target=is_slab_target,
    )
    n_core = len(core_comp)
    counts = get_composition_counts(core_comp) if n_core > 1 else {}
    h_comp = (
        -sum((c / n_core) * math.log(c / n_core) for c in counts.values() if c > 0)
        if len(counts) > 1
        else 0.0
    )
    use_permutation = h_comp > _ENTROPY_EPS

    n_frags = (
        len(adsorbate_definition.effective_fragment_lengths)
        if (has_ads and adsorbate_definition is not None)
        else 0
    )
    n_ads_atoms = (
        len(adsorbate_definition.adsorbate_symbols)
        if (has_ads and adsorbate_definition is not None)
        else 0
    )

    # Effective DOF counts by physical channel
    n_eff_core = max(1, min(n_core, 16)) if not is_slab_target else 0
    n_eff_slab_mob = (
        max(1, min(n_core if has_ads else len(composition), 12))
        if is_slab_target and (not has_ads or n_core > 0)
        else 0
    )
    d_core_trans = 3.0 * float(n_eff_core + n_eff_slab_mob)
    d_ads_internal = 1.5 * float(min(n_ads_atoms, 12))
    d_ads_rigid = 6.0 * float(max(1, min(n_frags, 6))) if n_frags > 0 else 0.0
    # Saturating mixing-entropy scale in (0, 1) prevents alloy swaps from
    # starving geometric moves on multinary clusters or lightly doped slabs.
    h_scale = (h_comp / (h_comp + 0.55)) if use_permutation else 0.0
    d_comp = 3.2 * float(max(2, n_eff_core + n_eff_slab_mob)) * h_scale
    d_surf_reg = (0.32 * max(6.0, d_core_trans + d_ads_rigid)) if is_surface else 0.0

    raw: dict[str, float] = {}

    if is_slab_target and not has_ads:
        # Bare surface search: rattle + in-plane anisotropic rattle + sheet slide (+ alloy swaps)
        raw["rattle"] = 0.30 * d_core_trans
        raw["anisotropic_rattle"] = 0.40 * d_core_trans
        raw["in_plane_slide"] = 0.30 * d_core_trans
        if use_permutation:
            raw["permutation"] = 0.50 * d_comp
            raw["shell_swap"] = 0.32 * d_comp
        return _renormalize_weights(raw), use_permutation

    if is_slab_target and has_ads:
        # Adsorbate on search-target slab (+ alloy/dopant swaps scaled to base_ads)
        base_ads = max(6.0, d_ads_rigid + d_ads_internal)
        raw["rattle"] = 0.22 * base_ads
        raw["anisotropic_rattle"] = 0.18 * base_ads
        raw["fragment_reposition"] = 0.62 * base_ads
        raw["in_plane_slide"] = 0.38 * base_ads
        raw["in_plane_rotate"] = 0.20 * base_ads
        if use_permutation:
            raw["permutation"] = 0.45 * base_ads * h_scale
            raw["shell_swap"] = 0.30 * base_ads * h_scale
        return _renormalize_weights(raw), use_permutation

    # Cluster / supported-cluster / cluster+adsorbate systems
    vib_scale = max(3.0, d_core_trans + d_ads_internal)
    raw["rattle"] = 0.34 * vib_scale
    raw["anisotropic_rattle"] = 0.24 * vib_scale
    raw["flattening"] = 0.24 * max(3.0, d_core_trans)
    raw["rotational"] = 0.18 * max(3.0, d_core_trans)
    raw["breathing"] = 0.09 * vib_scale
    if is_surface or has_ads:
        raw["mirror"] = 0.13 * max(3.0, d_core_trans)

    if use_permutation:
        raw["permutation"] = 0.62 * d_comp
        raw["shell_swap"] = 0.44 * d_comp

    if has_ads and n_frags > 0:
        ads_mass = max(0.55 * vib_scale, 0.85 * d_ads_rigid)
        if (
            allow_adsorbate_surface_detachment
            and is_surface
            and not is_slab_target
            and n_core > 0
        ):
            raw["fragment_reposition"] = (2.0 / 3.0) * ads_mass
            raw["fragment_detach"] = (1.0 / 3.0) * ads_mass
        else:
            raw["fragment_reposition"] = ads_mass

    if is_surface:
        raw["in_plane_slide"] = (2.0 / 3.0) * d_surf_reg
        raw["in_plane_rotate"] = (1.0 / 3.0) * d_surf_reg

    if system_type == "gas_cluster":
        sym_share = 0.08 * max(3.0, d_core_trans)
        raw["symmetry_fragment"] = 0.57 * sym_share
        raw["symmetry_operator"] = 0.43 * sym_share

    return _renormalize_weights(raw), use_permutation


def _apply_weight_bound(
    weights: dict[str, float],
    key: str,
    *,
    floor: float | None = None,
    ceiling: float | None = None,
) -> dict[str, float]:
    """Enforce a post-normalization floor or ceiling on ``weights[key]`` while preserving sum == 1."""
    normed = _renormalize_weights(weights)
    if key not in normed:
        return normed
    cur = normed[key]
    target: float | None = None
    if floor is not None and cur < floor:
        target = min(1.0, float(floor))
    elif ceiling is not None and cur > ceiling:
        target = max(0.0, float(ceiling))
    if target is None:
        return normed
    other_keys = [k for k in normed if k != key]
    other_sum = sum(normed[k] for k in other_keys)
    if other_sum <= 0.0:
        return {key: 1.0} if floor is not None else normed
    out = dict(normed)
    out[key] = target
    scale = (1.0 - target) / other_sum
    for k in other_keys:
        out[k] = normed[k] * scale
    return out


def _apply_go_targeting_weights(
    weights: dict[str, float],
    *,
    freeze_core_geometry: bool,
    freeze_adsorbate_internal_geometry: bool,
    go_target_mode: str,
    n_adsorbate_fragments: int | None = None,
) -> dict[str, float]:
    """Adjust operator weights for rigid-core or targeted cluster+adsorbate GO."""
    mode = normalize_cluster_adsorbate_target_mode(
        go_target_mode, param_name="go_target_mode"
    )
    if not freeze_core_geometry and mode == "any":
        return weights
    updated = dict(weights)
    if freeze_core_geometry:
        for core_only in (
            "rotational",
            "mirror",
            "permutation",
            "shell_swap",
        ):
            updated.pop(core_only, None)
        if freeze_adsorbate_internal_geometry or (
            n_adsorbate_fragments is not None and n_adsorbate_fragments < 2
        ):
            updated.pop("flattening", None)
            updated.pop("breathing", None)
        return _apply_weight_bound(updated, "fragment_reposition", floor=0.48)

    if mode == "adsorbate_repositioning":
        for core_heavy in ("flattening", "rotational", "mirror", "shell_swap"):
            if core_heavy in updated:
                updated[core_heavy] *= 0.25
        return _apply_weight_bound(updated, "fragment_reposition", floor=0.46)

    if mode == "nanoparticle_restructuring":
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
        return _apply_weight_bound(updated, "fragment_reposition", ceiling=0.08)

    return weights


def _apply_stagnation_boost(
    base_weights: dict[str, float],
    level: float,
    burst_multiplier: float,
) -> dict[str, float]:
    """Boost barrier-crossing operators smoothly under stagnation and renormalize."""
    if level <= 0.0:
        return _renormalize_weights(base_weights)

    boosted = dict(base_weights)
    factor = 1.0 + level * max(0.0, burst_multiplier - 1.0)
    for name, mult in _STAGNATION_BOOST_MULTIPLIERS.items():
        if name in boosted:
            # Interpolate per-operator multiplier smoothly from 1.0 at level=0 to mult at level=1.
            boosted[name] *= factor * (1.0 + level * (mult - 1.0))

    return _renormalize_weights(boosted)


def operator_credit_weight_factor(
    unique: float,
    trials: float,
    *,
    improved: float = 0.0,
    total_trials: float | None = None,
    min_trials: float = DEFAULT_OPERATOR_CREDIT_MIN_TRIALS,
) -> float | None:
    """Discounted Beta-posterior + UCB exploration multiplier for one operator."""
    t_val = float(trials)
    if t_val < float(min_trials):
        return None
    reward = float(unique) + 0.35 * float(improved)
    posterior_mean = (reward + 2.0) / (t_val + 4.0)
    ucb_bonus = (
        0.15 * math.sqrt(math.log1p(max(t_val, float(total_trials))) / (t_val + 1.0))
        if total_trials is not None
        else 0.0
    )
    return float(np.clip(0.35 + 1.25 * (posterior_mean + ucb_bonus), 0.35, 1.75))


def scale_weights_by_operator_credit(
    weights: list[float],
    names: list[str | None],
    stats: Mapping[str, Mapping[str, float | int]] | None,
    *,
    min_trials: float = DEFAULT_OPERATOR_CREDIT_MIN_TRIALS,
) -> list[float]:
    """Scale prior operator weights by discounted novel + energy-improving bandit credit."""
    if not stats or not weights:
        return weights
    total_trials = sum(float(rec.get("trials", 0.0)) for rec in stats.values())
    adjusted: list[float] = []
    for weight, name in zip(weights, names, strict=True):
        record = stats.get(name) if name else None
        if record is None:
            adjusted.append(weight)
            continue
        trials = float(record.get("trials", 0.0))
        factor = operator_credit_weight_factor(
            float(record.get("unique", 0.0)),
            trials,
            improved=float(record.get("improved", 0.0)),
            total_trials=total_trials,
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


def decay_operator_credit(
    stats: dict[str, dict[str, Any]],
    *,
    gamma: float = _BANDIT_DISCOUNT_GAMMA,
) -> None:
    """Exponentially discount trial and reward counts while preserving raw integer totals."""
    g = float(np.clip(gamma, 0.0, 1.0))
    for rec in stats.values():
        for k in ("trials", "unique", "improved"):
            if k in rec:
                rec[k] = float(rec[k]) * g
        for rk in ("raw_trials", "raw_unique"):
            if rk in rec:
                rec[rk] = int(rec[rk])


def snapshot_operator_credit(
    stats: Mapping[str, Mapping[str, float | int]],
) -> dict[str, dict[str, float | int]]:
    """Copy discounted float credit statistics (and undecayed raw counts) for selection."""
    return {
        name: {
            "trials": float(rec.get("trials", 0.0)),
            "unique": float(rec.get("unique", 0.0)),
            "improved": float(rec.get("improved", 0.0)),
            **{rk: int(rec[rk]) for rk in ("raw_trials", "raw_unique") if rk in rec},
        }
        for name, rec in stats.items()
    }


def calculate_size_adjustment(n_atoms: int) -> dict[str, float]:
    """Continuous power-law size scaling for mutation rate and rattle amplitude."""
    n = float(max(1, int(n_atoms)))
    rattle_strength = float(np.clip(1.26 * (n**-0.24), 0.45, 1.05))
    mutation_prob = float(np.clip(0.38 * (n**-0.22), 0.14, 0.35))
    rattle_prop = float(np.clip(0.52 * (n**-0.25), 0.18, 0.45))
    return {
        "rattle_strength": rattle_strength,
        "mutation_probability": mutation_prob,
        "rattle_prop": rattle_prop,
    }


def _generation_cosine(current_generation: int, total_generations: int) -> float:
    progress = float(
        np.clip(float(current_generation) / float(max(total_generations, 1)), 0.0, 1.0)
    )
    return math.cos(math.pi * progress)


def calculate_generation_adjustment(
    current_generation: int,
    total_generations: int,
) -> dict[str, float]:
    """Smooth cosine generation annealing centered at ``progress = 0.5`` (multiplier 1.0)."""
    cos_val = _generation_cosine(current_generation, total_generations)
    return {
        "mutation_probability_multiplier": 1.0 + 0.40 * cos_val,
        "rattle_strength_multiplier": 1.0 + 0.22 * cos_val,
    }


def get_adaptive_mutation_config(
    composition: Sequence[str] | None = None,
    current_generation: int = 0,
    total_generations: int = 10,
    use_adaptive: bool = True,
    generations_without_improvement: int = 0,
    stagnation_trigger: int = DEFAULT_GA_STAGNATION_TRIGGER,
    stagnation_full_trigger: int = DEFAULT_GA_STAGNATION_FULL_TRIGGER,
    aggressive_burst_multiplier: float = DEFAULT_GA_AGGRESSIVE_BURST_MULTIPLIER,
    max_mutation_probability: float = DEFAULT_GA_MAX_MUTATION_PROBABILITY,
    system_type: SystemType = "gas_cluster",
    adsorbate_definition: AdsorbateDefinition | None = None,
    allow_adsorbate_surface_detachment: bool = False,
    freeze_adsorbate_internal_geometry: bool = False,
    freeze_core_geometry: bool = False,
    go_target_mode: str = "any",
    target_point_group: str | None = None,
    base_mutation_probability: float | None = None,
) -> dict[str, Any]:
    """Get complete adaptive mutation configuration."""
    from scgo.symmetry.policy import (
        enforce_exact_symmetry,
        resolve_active_point_group,
    )

    go_target_mode = normalize_cluster_adsorbate_target_mode(
        go_target_mode, param_name="go_target_mode"
    )

    comp_list = [str(s) for s in composition] if composition is not None else []
    bond_scale = (
        mean_covalent_bond_length(comp_list) / DEFAULT_REFERENCE_BOND_DIAMETER_A
        if comp_list
        else 1.0
    )
    exact_gas = resolve_active_point_group(
        target_point_group
    ) is not None and enforce_exact_symmetry(system_type)
    core_frac, ads_frac = dof_partition_fractions(adsorbate_definition)

    explicit_zero_mut = (
        base_mutation_probability is not None
        and float(base_mutation_probability) <= 0.0
    )

    n_ads_frags = (
        len(adsorbate_definition.effective_fragment_lengths)
        if adsorbate_definition is not None
        else None
    )

    def _finalize_targeted(
        weights: dict[str, float],
        perm: bool,
        mut_prob: float,
    ) -> tuple[dict[str, float], bool, float]:
        if exact_gas:
            return weights, perm, mut_prob
        w = _apply_go_targeting_weights(
            weights,
            freeze_core_geometry=freeze_core_geometry,
            freeze_adsorbate_internal_geometry=freeze_adsorbate_internal_geometry,
            go_target_mode=go_target_mode,
            n_adsorbate_fragments=n_ads_frags,
        )
        if explicit_zero_mut:
            return w, (False if freeze_core_geometry else perm), 0.0
        if freeze_core_geometry:
            return (
                w,
                False,
                max(float(mut_prob), DEFAULT_GA_FREEZE_CORE_MIN_MUTATION_PROB),
            )
        if go_target_mode == "adsorbate_repositioning":
            return w, perm, max(float(mut_prob), DEFAULT_GA_REPOS_MIN_MUTATION_PROB)
        return w, perm, float(mut_prob)

    if exact_gas:
        operator_weights, use_permutation = dict(_EXACT_GAS_OPERATOR_WEIGHTS), False
    else:
        operator_weights, use_permutation = calculate_system_type_weights(
            system_type,
            comp_list,
            adsorbate_definition=adsorbate_definition,
            allow_adsorbate_surface_detachment=allow_adsorbate_surface_detachment,
        )

    if not use_adaptive:
        default_prob = (
            _STATIC_DEFAULT_MUTATION_PROB
            if base_mutation_probability is None
            else float(base_mutation_probability)
        )
        prob_floor = 0.0
        mut_prob = float(np.clip(default_prob, 0.0, 1.0))
        rattle_s, rattle_p = 0.8, 0.3
        aniso_ip, aniso_n, aniso_p = 1.0, 0.2, 0.5
        explore_cross, unary_frac, perm_prob = 0.2, 0.0, 0.4
    else:
        cos_val = _generation_cosine(current_generation, total_generations)
        size_params = calculate_size_adjustment(len(comp_list))
        gen_adj = calculate_generation_adjustment(current_generation, total_generations)
        if not exact_gas:
            global_factor = gen_adj["mutation_probability_multiplier"]
            local_factor = 1.0 - 0.30 * cos_val
            operator_weights = _renormalize_weights(
                {
                    name: weight
                    * (
                        global_factor
                        if name in _EXPLORATORY_OPERATORS
                        else local_factor
                        if name in _LOCAL_OPERATORS
                        else 1.0
                    )
                    for name, weight in operator_weights.items()
                }
            )
        caller_scale = (
            1.0
            if base_mutation_probability is None
            else max(
                0.0, float(base_mutation_probability) / _ADAPTIVE_MUTATION_PROB_ANCHOR
            )
        )
        prob_floor = (
            0.0
            if explicit_zero_mut
            else min(_MIN_ADAPTIVE_MUTATION_FLOOR, max_mutation_probability)
        )
        mut_prob = float(
            np.clip(
                size_params["mutation_probability"]
                * gen_adj["mutation_probability_multiplier"]
                * caller_scale,
                prob_floor,
                max_mutation_probability,
            )
        )
        rattle_s = float(
            np.clip(
                size_params["rattle_strength"] * gen_adj["rattle_strength_multiplier"],
                0.3,
                1.2,
            )
        )
        rattle_p = float(np.clip(size_params["rattle_prop"], 0.1, 0.9))
        aniso_ip = float(np.clip(rattle_s * 1.25, 0.4, 1.8))
        aniso_n = float(np.clip(rattle_s * 0.35, 0.1, 0.6))
        aniso_p = float(np.clip(rattle_p * 1.10, 0.1, 0.9))

        if generations_without_improvement < stagnation_trigger:
            level = 0.0
        elif stagnation_full_trigger <= stagnation_trigger:
            level = 1.0
        else:
            level = float(
                np.clip(
                    (generations_without_improvement - stagnation_trigger)
                    / (stagnation_full_trigger - stagnation_trigger),
                    0.0,
                    1.0,
                )
            )
        if not exact_gas:
            operator_weights = _apply_stagnation_boost(
                operator_weights,
                level=level,
                burst_multiplier=aggressive_burst_multiplier,
            )
        if level > 0.0:
            burst = max(0.0, aggressive_burst_multiplier - 1.0)
            mut_prob = float(
                np.clip(
                    mut_prob * (1.0 + level * burst),
                    prob_floor,
                    max_mutation_probability,
                )
            )
            s_scale = 1.0 + 0.35 * level * burst
            rattle_s = float(np.clip(rattle_s * s_scale, 0.3, 1.4))
            aniso_ip = float(np.clip(aniso_ip * s_scale, 0.4, 2.0))

        explore_cross = float(
            np.clip(0.225 + 0.125 * cos_val + 0.30 * level, 0.05, 0.65)
        )
        unary_frac = float(np.clip(0.35 * level, 0.0, 0.35))
        perm_prob = float(np.clip(0.35 + 0.10 * cos_val + 0.25 * level, 0.20, 0.75))

    operator_weights, use_permutation, mut_prob = _finalize_targeted(
        operator_weights, use_permutation, mut_prob
    )
    if mut_prob > max_mutation_probability:
        logger.warning(
            "Mutation probability (%.2f) exceeds max_mutation_probability=%.2f; "
            "capping at max_mutation_probability.",
            mut_prob,
            max_mutation_probability,
        )
    mut_prob = float(
        np.clip(
            mut_prob,
            min(prob_floor, max_mutation_probability),
            max_mutation_probability,
        )
    )

    return {
        "operator_weights": operator_weights,
        "use_permutation": use_permutation,
        "mutation_probability": mut_prob,
        "rattle_strength": float(rattle_s * bond_scale),
        "rattle_prop": float(rattle_p),
        "anisotropic_in_plane_strength": float(aniso_ip * bond_scale),
        "anisotropic_normal_strength": float(aniso_n * bond_scale),
        "anisotropic_rattle_prop": float(aniso_p),
        "exploratory_crossover_probability": float(explore_cross),
        "unary_offspring_fraction": float(unary_frac),
        "permutation_probability": float(perm_prob),
        "partition_core_fraction": core_frac,
        "partition_ads_fraction": ads_frac,
    }
