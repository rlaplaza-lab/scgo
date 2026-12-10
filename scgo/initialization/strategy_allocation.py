"""Strategy allocation logic for cluster initialization.

This module determines how to distribute requested structure counts across
different initialization strategies (templates, seeds, random placement).
"""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms

from scgo.utils.logging import get_logger

from .initialization_config import (
    EXACT_BASE_PCT,
    EXACT_PREFACTOR,
    NON_TEMPLATE_MIN_FRACTION,
    SEED_BASE_PCT,
    SEED_PREFACTOR,
    TEMPLATE_BASE_PCT,
    TEMPLATE_PREFACTOR,
)

logger = get_logger(__name__)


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
    """Calculate target counts for each strategy based on logarithmic scaling."""
    targets = {"template": 0, "seed": 0, "exact": 0}

    if n_templates > 0:
        template_scaling = TEMPLATE_BASE_PCT * np.log(
            1 + n_templates * TEMPLATE_PREFACTOR
        )
        target_template_raw = int(n_structures * template_scaling)
        targets["template"] = min(
            target_template_raw,
            n_structures,
            _max_template_slots(n_structures, n_templates),
        )

    if n_seed_combinations > 0:
        seed_scaling = SEED_BASE_PCT * np.log(1 + n_seed_combinations * SEED_PREFACTOR)
        target_seed_raw = int(n_structures * seed_scaling)
        targets["seed"] = min(
            target_seed_raw,
            2 * n_seed_combinations,
            n_structures,
        )

    if n_exact > 0:
        exact_scaling = EXACT_BASE_PCT * np.log(1 + n_exact * EXACT_PREFACTOR)
        target_exact_raw = int(n_structures * exact_scaling)
        targets["exact"] = min(
            target_exact_raw,
            2 * n_exact,
            n_structures,
        )

    return targets


def _distribute_remaining(
    targets: dict[str, int],
    remaining: int,
    n_templates: int,
    n_seed_combinations: int,
    n_structures: int,
    n_exact: int = 0,
) -> dict[str, int]:
    """Distribute remaining slots to templates, seeds and exact up to caps."""
    if remaining <= 0:
        return targets

    # Prefer filling up to caps (templates first, then seeds, then exact).
    if n_templates > 0:
        template_cap = _max_template_slots(n_structures, n_templates)
        if targets["template"] < template_cap:
            add = min(remaining, template_cap - targets["template"])
            targets["template"] += add
            remaining -= add

    if remaining > 0 and n_seed_combinations > 0:
        seed_cap = 2 * n_seed_combinations
        if targets["seed"] < seed_cap:
            add = min(remaining, seed_cap - targets["seed"])
            targets["seed"] += add
            remaining -= add

    if remaining > 0 and n_exact > 0:
        exact_cap = 2 * n_exact
        if targets["exact"] < exact_cap:
            add = min(remaining, exact_cap - targets["exact"])
            targets["exact"] += add
            remaining -= add

    return targets


def _apply_guarantees(
    targets: dict[str, int],
    n_templates: int,
    n_seed_combinations: int,
    n_structures: int,
    n_exact: int = 0,
) -> dict[str, int]:
    """Apply minimum guarantees when structures >= options.

    One-of-each template coverage applies only to compact sets (at most half
    the population and under the non-template floor). Larger catalogs stay on
    the log-scaled target.
    """
    max_template = _max_template_slots(n_structures, n_templates)
    targets["template"] = min(targets["template"], max_template)

    min_template = 0
    min_seed = 0
    min_exact = 0

    full_coverage_fits = (
        n_templates > 0
        and n_templates <= max_template
        and n_templates <= n_structures // 2
        and n_structures >= n_templates + n_seed_combinations + n_exact
    )
    if full_coverage_fits:
        min_template = n_templates
        min_seed = n_seed_combinations
        min_exact = n_exact
        targets["template"] = max(targets["template"], min_template)
        targets["seed"] = max(targets["seed"], min_seed)
        targets["exact"] = max(targets["exact"], min_exact)
    else:
        non_template_budget = n_structures - targets["template"]
        if n_seed_combinations > 0 and non_template_budget >= n_seed_combinations:
            min_seed = n_seed_combinations
            targets["seed"] = max(targets["seed"], min_seed)

    total_requested = targets["template"] + targets["seed"] + targets["exact"]

    if total_requested > n_structures:
        guaranteed = min_template + min_seed + min_exact
        if guaranteed > 0 and guaranteed <= n_structures:
            excess_template = targets["template"] - min_template
            excess_seed = targets["seed"] - min_seed
            excess_exact = targets["exact"] - min_exact
            excess_total = excess_template + excess_seed + excess_exact
            if excess_total > 0:
                available = n_structures - guaranteed
                scale = available / excess_total
                targets["template"] = min_template + int(excess_template * scale)
                targets["seed"] = min_seed + int(excess_seed * scale)
                targets["exact"] = min_exact + int(excess_exact * scale)

        # Fallback scale-down when there were no (or too many) guaranteed slots.
        if targets["template"] + targets["seed"] + targets["exact"] > n_structures:
            scale = n_structures / total_requested
            targets["template"] = int(targets["template"] * scale)
            targets["seed"] = int(targets["seed"] * scale)
            targets["exact"] = int(targets["exact"] * scale)

        current_total = targets["template"] + targets["seed"] + targets["exact"]
        if current_total < n_structures:
            targets = _distribute_remaining(
                targets,
                n_structures - current_total,
                n_templates,
                n_seed_combinations,
                n_structures,
                n_exact,
            )

    # Exact reuse is a bounded enrichment tier; steal one slot if templates/seeds
    # would otherwise leave it at zero.
    if n_exact > 0 and targets["exact"] == 0 and n_structures > 0:
        if targets["template"] + targets["seed"] >= n_structures:
            if targets["template"] > 0:
                targets["template"] -= 1
            elif targets["seed"] > 0:
                targets["seed"] -= 1
        targets["exact"] = 1

    targets["template"] = min(targets["template"], max_template)
    return targets


def _allocate_single_structure(
    templates: list[Atoms],
    n_seed_combinations: int,
    n_exact: int,
    rng: np.random.Generator,
) -> list[tuple[str, int | None]]:
    """Probabilistically select one strategy for a single-structure smart call.

    Uses the same logarithmic scaling as batch allocation, keeping selection
    strictly monotonic in template / seed / exact availability while retaining
    random exploration.
    """
    n_templates = len(templates)
    weighted: list[tuple[str, float]] = []
    if n_templates > 0:
        w_template = min(
            1.0 - NON_TEMPLATE_MIN_FRACTION,
            TEMPLATE_BASE_PCT * math.log(1.0 + n_templates * TEMPLATE_PREFACTOR),
        )
        weighted.append(("template", w_template))
    if n_seed_combinations > 0:
        w_seed = SEED_BASE_PCT * math.log(1.0 + n_seed_combinations * SEED_PREFACTOR)
        weighted.append(("seed+growth", w_seed))
    if n_exact > 0:
        w_exact = EXACT_BASE_PCT * math.log(1.0 + n_exact * EXACT_PREFACTOR)
        weighted.append(("exact", w_exact))

    non_random_total = sum(w for _, w in weighted)
    w_random = max(NON_TEMPLATE_MIN_FRACTION, 1.0 - non_random_total)
    weighted.append(("random_spherical", w_random))

    total_weight = sum(w for _, w in weighted)
    probs = [w / total_weight for _, w in weighted]
    chosen_strategy = weighted[int(rng.choice(len(weighted), p=probs))][0]
    if chosen_strategy == "template":
        return [("template", int(rng.integers(0, n_templates)))]
    return [(chosen_strategy, None)]


def _generate_allocations_list(
    targets: dict[str, int],
    n_structures: int,
    templates: list[Atoms],
    rng: np.random.Generator,
) -> list[tuple[str, int | None]]:
    """Generate the list of allocation tuples from target counts."""
    allocations: list[tuple[str, int | None]] = []
    n_templates = len(templates)

    n_template_slots = min(targets["template"], n_templates, n_structures)
    if n_template_slots > 0:
        chosen = rng.choice(n_templates, size=n_template_slots, replace=False)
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
) -> list[tuple[str, int | None]]:
    """Allocate structures across strategies using logarithmic scaling with caps."""
    n_templates = len(templates)

    if n_structures <= 0:
        allocations: list[tuple[str, int | None]] = []
    elif n_structures == 1:
        allocations = _allocate_single_structure(
            templates, n_seed_combinations, n_exact, rng
        )
    else:
        targets = _calculate_target_allocations(
            n_templates, n_seed_combinations, n_structures, n_exact
        )
        targets = _apply_guarantees(
            targets, n_templates, n_seed_combinations, n_structures, n_exact
        )
        allocations = _generate_allocations_list(targets, n_structures, templates, rng)

    template_count = sum(1 for s, _ in allocations if s == "template")
    seed_count = sum(1 for s, _ in allocations if s == "seed+growth")
    exact_count = sum(1 for s, _ in allocations if s == "exact")
    random_count = sum(1 for s, _ in allocations if s == "random_spherical")

    logger.info(
        "Initialization for %d-atom clusters: %d template(s), %d seed formula(s), "
        "%d seed combination(s), %d exact match(es) available",
        n_atoms,
        n_templates,
        n_seed_formulas,
        n_seed_combinations,
        n_exact,
    )
    logger.info(
        "Strategy allocation (%d structure(s)): %d template, %d seed+growth, "
        "%d exact, %d random",
        len(allocations),
        template_count,
        seed_count,
        exact_count,
        random_count,
    )

    return allocations
