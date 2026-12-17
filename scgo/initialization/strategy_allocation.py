"""Strategy allocation logic for cluster initialization.

This module determines how to distribute requested structure counts across
different initialization strategies (templates, seeds, random placement).
"""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms

from scgo.utils.logging import get_logger, log_info_v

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
        # Proportional Hamilton apportionment of the floors themselves within budget.
        raw = {k: (clamped_floors[k] / floor_sum) * budget for k in keys}
        base = {k: math.floor(raw[k]) for k in keys}
        rem = budget - sum(base.values())
        order = sorted(keys, key=lambda k: (-(raw[k] - base[k]), keys.index(k)))
        for k in order:
            if rem <= 0:
                break
            if base[k] < caps[k]:
                base[k] += 1
                rem -= 1
        return base

    clipped = {k: float(min(caps[k], max(clamped_floors[k], desired[k]))) for k in keys}
    if sum(clipped.values()) <= budget:
        return {k: round(clipped[k]) for k in keys}

    avail = budget - floor_sum
    excess = {k: max(0.0, clipped[k] - clamped_floors[k]) for k in keys}
    excess_sum = sum(excess.values())
    out = dict(clamped_floors)
    if avail <= 0 or excess_sum <= 0.0:
        return out

    scaled = {k: (excess[k] / excess_sum) * avail for k in keys}
    rems: list[tuple[float, int, str]] = []
    for idx, k in enumerate(keys):
        whole = min(caps[k] - out[k], math.floor(scaled[k]))
        out[k] += whole
        rems.append((scaled[k] - whole, -idx, k))

    leftover = budget - sum(out.values())
    for _frac, _neg_idx, k in sorted(rems, reverse=True):
        if leftover <= 0:
            break
        if out[k] < caps[k]:
            out[k] += 1
            leftover -= 1

    # Distribute any remaining unallocated excess capacity in priority order.
    if leftover > 0:
        for k in keys:
            if leftover <= 0:
                break
            room = max(0, caps[k] - out[k])
            take = min(leftover, room)
            out[k] += take
            leftover -= take
    return out


def _apply_guarantees(
    targets: dict[str, int],
    n_templates: int,
    n_seed_combinations: int,
    n_structures: int,
    n_exact: int = 0,
) -> dict[str, int]:
    """Apply minimum guarantees and bound total slots via Hamilton apportionment."""
    max_template = _max_template_slots(n_structures, n_templates)
    caps = {
        "template": max_template,
        "seed": min(2 * max(0, n_seed_combinations), max(0, n_structures)),
        "exact": min(2 * max(0, n_exact), max(0, n_structures)),
    }
    floors = {
        "template": 0,
        "seed": 0,
        "exact": 1 if (n_exact > 0 and n_structures > 0) else 0,
    }

    full_coverage_fits = (
        n_templates > 0
        and n_templates <= max_template
        and n_templates <= n_structures // 2
        and n_structures >= n_templates + n_seed_combinations + n_exact
    )
    if full_coverage_fits:
        floors["template"] = n_templates
        floors["seed"] = n_seed_combinations
        floors["exact"] = max(floors["exact"], n_exact)
    else:
        non_template_budget = n_structures - min(targets["template"], max_template)
        if n_seed_combinations > 0 and non_template_budget >= n_seed_combinations:
            floors["seed"] = n_seed_combinations

    desired = {
        "template": float(
            max(min(targets["template"], max_template), floors["template"])
        ),
        "seed": float(max(targets["seed"], floors["seed"])),
        "exact": float(max(targets["exact"], floors["exact"])),
    }
    return _apportion_bounded_targets(desired, floors, caps, n_structures)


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
    verbosity: int = 1,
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
