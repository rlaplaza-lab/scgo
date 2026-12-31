"""Strategy allocation logic for cluster initialization.

This module determines how to distribute requested structure counts across
different initialization strategies (templates, seeds, random placement).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np
from ase import Atoms

from scgo.utils.logging import get_logger, log_info_v

from ._batch_runner import apportion_largest_remainder
from .initialization_config import (
    EXACT_BASE_PCT,
    EXACT_PREFACTOR,
    MULTI_ELEMENT_TEMPLATE_PENALTY,
    NON_TEMPLATE_MIN_FRACTION,
    RANDOM_MIN_FRACTION,
    SEED_BASE_PCT,
    SEED_PREFACTOR,
    SYMMETRY_TEMPLATE_BASE_WEIGHT,
    TEMPLATE_BASE_PCT,
    TEMPLATE_BASE_WEIGHTS,
    TEMPLATE_DIVERSITY_BOOST_FACTOR,
    TEMPLATE_PREFACTOR,
)

logger = get_logger(__name__)


def _get_template_type(atoms: Atoms) -> str:
    """Extract template type from atoms info, defaulting to ``"unknown"``."""
    return atoms.info.get("template_type", "unknown")


def _calculate_template_weight(
    template_type: str,
    n_unique_elements: int,
    template_type_counts: dict[str, int],
    total_candidates: int,
) -> float:
    """Calculate weight for a template type based on quality and diversity.

    Weights favor:
    - High-quality template types (from TEMPLATE_BASE_WEIGHTS)
    - Less common template types (diversity boost)
    - Templates suitable for the composition (multiplicative penalty for multi-element)

    Args:
        template_type: Type of template (e.g., "icosahedron")
        n_unique_elements: Number of unique elements in composition
        template_type_counts: Dictionary counting occurrences of each template type
        total_candidates: Total number of template candidates

    Returns:
        Weight for this template type; always non-negative so the weights can be
        normalized into a probability vector for ``rng.choice``.
    """
    if template_type.startswith("symmetry:"):
        base_weight = SYMMETRY_TEMPLATE_BASE_WEIGHT
    else:
        base_weight = TEMPLATE_BASE_WEIGHTS.get(template_type, 1.0)

    # Boost less common template types for diversity
    type_count = template_type_counts.get(template_type, 0)
    diversity_boost = (
        TEMPLATE_DIVERSITY_BOOST_FACTOR * (1.0 - type_count / total_candidates)
        if total_candidates > 0
        else 0.0
    )

    weight = base_weight + diversity_boost
    if n_unique_elements > 1:
        # Multiplicative penalty keeps low-base templates (cube/tetrahedron/symmetry:*)
        # strictly positive while discounting high-symmetry motifs for alloys.
        weight *= MULTI_ELEMENT_TEMPLATE_PENALTY

    return max(0.0, weight)


def _template_selection_probabilities(
    templates: Sequence[Atoms],
    *,
    n_unique_elements: int | None = None,
) -> np.ndarray | None:
    """Return normalized quality/diversity probabilities for ``templates``, or ``None``."""
    total = len(templates)
    if total == 0:
        return None
    if n_unique_elements is None:
        first = templates[0]
        n_unique = len(set(first.get_chemical_symbols())) if len(first) > 0 else 1
    else:
        n_unique = int(n_unique_elements)

    template_types = [_get_template_type(c) for c in templates]
    type_counts = Counter(template_types)
    type_weights = {
        t: _calculate_template_weight(t, n_unique, type_counts, total)
        for t in type_counts
    }
    weights = np.array([type_weights[t] for t in template_types], dtype=float)
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        return None
    return weights / weight_sum


def _non_template_reserve(n_structures: int) -> int:
    """Slots reserved for seed / exact / random so templates cannot fill the pop."""
    if n_structures <= 1:
        return 0
    return max(1, math.ceil(n_structures * NON_TEMPLATE_MIN_FRACTION))


def _max_template_slots(n_structures: int, n_templates: int) -> int:
    """Upper bound on template slots given the non-template floor."""
    if n_templates <= 0 or n_structures <= 0:
        return 0
    return min(n_templates, n_structures - _non_template_reserve(n_structures))


def _calculate_target_allocations(
    n_templates: int,
    n_seed_combinations: int,
    n_structures: int,
    n_exact: int = 0,
) -> dict[str, int]:
    """Calculate integer target counts for each strategy based on logarithmic scaling."""
    w = _strategy_log_weights(n_templates, n_seed_combinations, n_exact)
    return {
        "template": min(
            int(n_structures * w["template"]),
            n_structures,
            _max_template_slots(n_structures, n_templates),
        )
        if n_templates > 0
        else 0,
        "seed": min(
            int(n_structures * w["seed"]), 2 * n_seed_combinations, n_structures
        )
        if n_seed_combinations > 0
        else 0,
        "exact": min(int(n_structures * w["exact"]), 2 * n_exact, n_structures)
        if n_exact > 0
        else 0,
    }


def _apportion_bounded_targets(
    desired: dict[str, float],
    floors: dict[str, int],
    caps: dict[str, int],
    budget: int,
) -> dict[str, int]:
    """Single-pass Largest-Remainder (Hamilton) integer apportionment within [floors, caps]."""
    keys = ("template", "seed", "exact")
    clamped_floors = {k: max(0, min(int(floors[k]), int(caps[k]))) for k in keys}
    floor_sum = sum(clamped_floors.values())

    if budget <= 0:
        return dict.fromkeys(keys, 0)
    if floor_sum > budget:
        return apportion_largest_remainder(
            keys,
            {k: float(clamped_floors[k]) for k in keys},
            budget,
            caps=caps,
        )

    clipped = {k: float(min(caps[k], max(clamped_floors[k], desired[k]))) for k in keys}
    target_total = min(budget, round(sum(clipped.values())))
    avail = max(0, target_total - floor_sum)
    excess = {k: max(0.0, clipped[k] - clamped_floors[k]) for k in keys}
    room_caps = {k: max(0, int(caps[k]) - clamped_floors[k]) for k in keys}
    added = apportion_largest_remainder(keys, excess, avail, caps=room_caps)
    return {k: clamped_floors[k] + added[k] for k in keys}


def _strategy_log_weights(
    n_templates: int,
    n_seed_combinations: int,
    n_exact: int = 0,
) -> dict[str, float]:
    """Continuous, monotone logarithmic target fractions for each structured pool."""
    return {
        "template": (
            min(
                1.0 - NON_TEMPLATE_MIN_FRACTION,
                TEMPLATE_BASE_PCT * math.log(1.0 + n_templates * TEMPLATE_PREFACTOR),
            )
            if n_templates > 0
            else 0.0
        ),
        "seed": (
            SEED_BASE_PCT * math.log(1.0 + n_seed_combinations * SEED_PREFACTOR)
            if n_seed_combinations > 0
            else 0.0
        ),
        "exact": (
            EXACT_BASE_PCT * math.log(1.0 + n_exact * EXACT_PREFACTOR)
            if n_exact > 0
            else 0.0
        ),
    }


def _apply_guarantees(
    targets: dict[str, int],
    n_templates: int,
    n_seed_combinations: int,
    n_structures: int,
    n_exact: int = 0,
) -> dict[str, int]:
    """Apply monotone floors/caps and Hamilton apportionment with a random reserve."""
    if n_structures <= 0:
        return {"template": 0, "seed": 0, "exact": 0}
    random_reserve = (
        max(1, math.floor(n_structures * RANDOM_MIN_FRACTION))
        if n_structures >= 2
        else 0
    )
    structured_budget = max(0, n_structures - random_reserve)
    max_template = min(
        _max_template_slots(n_structures, n_templates), structured_budget
    )
    caps = {
        "template": max_template,
        "seed": min(2 * max(0, n_seed_combinations), structured_budget),
        "exact": min(2 * max(0, n_exact), structured_budget),
    }
    floors = {
        "template": 1 if (n_templates > 0 and max_template > 0) else 0,
        "seed": 1 if (n_seed_combinations > 0 and caps["seed"] > 0) else 0,
        "exact": 1 if (n_exact > 0 and caps["exact"] > 0) else 0,
    }
    if sum(floors.values()) > structured_budget:
        # Tiny budgets (e.g., n_structures <= 3): keep floors in priority order.
        rem = structured_budget
        for k in ("exact", "template", "seed"):
            take = min(floors[k], rem)
            floors[k] = take
            rem -= take

    weights = _strategy_log_weights(n_templates, n_seed_combinations, n_exact)
    desired = {
        "template": float(
            max(
                targets.get("template", 0),
                n_structures * weights["template"],
                floors["template"],
            )
        ),
        "seed": float(
            max(targets.get("seed", 0), n_structures * weights["seed"], floors["seed"])
        ),
        "exact": float(
            max(
                targets.get("exact", 0),
                n_structures * weights["exact"],
                floors["exact"],
            )
        ),
    }
    return _apportion_bounded_targets(desired, floors, caps, structured_budget)


def _allocate_single_structure(
    templates: list[Atoms],
    n_seed_combinations: int,
    n_exact: int,
    rng: np.random.Generator,
    *,
    n_unique_elements: int | None = None,
) -> list[tuple[str, int | None]]:
    """Probabilistically select one strategy for a single-structure smart call.

    Uses the same logarithmic scaling as batch allocation, keeping selection
    strictly monotonic in template / seed / exact availability while retaining
    random exploration.
    """
    n_templates = len(templates)
    log_w = _strategy_log_weights(n_templates, n_seed_combinations, n_exact)
    weighted: list[tuple[str, float]] = []
    if n_templates > 0:
        weighted.append(("template", log_w["template"]))
    if n_seed_combinations > 0:
        weighted.append(("seed+growth", log_w["seed"]))
    if n_exact > 0:
        weighted.append(("exact", log_w["exact"]))

    non_random_total = sum(w for _, w in weighted)
    max_non_random = 1.0 - NON_TEMPLATE_MIN_FRACTION
    if non_random_total > max_non_random and non_random_total > 0.0:
        scale = max_non_random / non_random_total
        weighted = [(name, w * scale) for name, w in weighted]
        w_random = NON_TEMPLATE_MIN_FRACTION
    else:
        w_random = max(NON_TEMPLATE_MIN_FRACTION, 1.0 - non_random_total)
    weighted.append(("random_spherical", w_random))

    total_weight = sum(w for _, w in weighted)
    probs = [w / total_weight for _, w in weighted]
    chosen_strategy = weighted[int(rng.choice(len(weighted), p=probs))][0]
    if chosen_strategy == "template":
        tmpl_probs = _template_selection_probabilities(
            templates, n_unique_elements=n_unique_elements
        )
        chosen_idx = (
            int(rng.choice(n_templates, p=tmpl_probs))
            if tmpl_probs is not None
            else int(rng.integers(0, n_templates))
        )
        return [("template", chosen_idx)]
    return [(chosen_strategy, None)]


def _generate_allocations_list(
    targets: dict[str, int],
    n_structures: int,
    templates: list[Atoms],
    rng: np.random.Generator,
    *,
    n_unique_elements: int | None = None,
) -> list[tuple[str, int | None]]:
    """Generate the list of allocation tuples from target counts."""
    allocations: list[tuple[str, int | None]] = []
    n_templates = len(templates)

    n_template_slots = min(targets["template"], n_templates, n_structures)
    if n_template_slots > 0:
        tmpl_probs = _template_selection_probabilities(
            templates, n_unique_elements=n_unique_elements
        )
        use_probs = (
            tmpl_probs
            if (
                tmpl_probs is not None
                and int(np.count_nonzero(tmpl_probs > 0.0)) >= n_template_slots
            )
            else None
        )
        chosen = rng.choice(
            n_templates, size=n_template_slots, replace=False, p=use_probs
        )
        for idx in np.atleast_1d(chosen):
            allocations.append(("template", int(idx)))

    remaining = n_structures - len(allocations)
    seed_count = min(targets["seed"], remaining)
    allocations.extend([("seed+growth", None)] * seed_count)

    remaining = n_structures - len(allocations)
    exact_count = min(targets["exact"], remaining)
    allocations.extend([("exact", None)] * exact_count)

    remaining = n_structures - len(allocations)
    allocations.extend([("random_spherical", None)] * remaining)

    return allocations


def _allocate_initialization_strategies(
    n_structures: int,
    templates: list[Atoms],
    n_seed_formulas: int,
    n_seed_combinations: int,
    rng: np.random.Generator,
    n_atoms: int = 0,
    n_exact: int = 0,
    verbosity: int = 1,
    *,
    n_unique_elements: int | None = None,
) -> list[tuple[str, int | None]]:
    """Allocate structures across strategies using logarithmic scaling with caps."""
    n_templates = len(templates)

    if n_structures <= 0:
        allocations: list[tuple[str, int | None]] = []
    elif n_structures == 1:
        allocations = _allocate_single_structure(
            templates,
            n_seed_combinations,
            n_exact,
            rng,
            n_unique_elements=n_unique_elements,
        )
    else:
        targets = _calculate_target_allocations(
            n_templates, n_seed_combinations, n_structures, n_exact
        )
        targets = _apply_guarantees(
            targets, n_templates, n_seed_combinations, n_structures, n_exact
        )
        allocations = _generate_allocations_list(
            targets,
            n_structures,
            templates,
            rng,
            n_unique_elements=n_unique_elements,
        )

    template_count = sum(1 for s, _ in allocations if s == "template")
    seed_count = sum(1 for s, _ in allocations if s == "seed+growth")
    exact_count = sum(1 for s, _ in allocations if s == "exact")
    random_count = sum(1 for s, _ in allocations if s == "random_spherical")

    log_info_v(
        logger,
        "Initialization for %d-atom clusters: %d template(s), %d seed formula(s), "
        "%d seed combination(s), %d exact match(es) available",
        n_atoms,
        n_templates,
        n_seed_formulas,
        n_seed_combinations,
        n_exact,
        verbosity=verbosity,
    )
    log_info_v(
        logger,
        "Strategy allocation (%d structure(s)): %d template, %d seed+growth, "
        "%d exact, %d random",
        len(allocations),
        template_count,
        seed_count,
        exact_count,
        random_count,
        verbosity=verbosity,
    )

    return allocations
