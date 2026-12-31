"""Tests for template caps and non-template floors in strategy allocation.

Covers the template-count cap and the non-template floor that keeps seed /
exact / random slots when many Wyckoff templates are available.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from numpy.random import Generator

from scgo.initialization.strategy_allocation import (
    _allocate_initialization_strategies,
    _apportion_bounded_targets,
    _calculate_target_allocations,
    _max_template_slots,
    _non_template_reserve,
)


def _make_templates(n_templates: int) -> list[Atoms]:
    """Build ``n_templates`` distinct dummy template clusters."""
    return [
        Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5 + 0.1 * i, 0.0, 0.0]])
        for i in range(n_templates)
    ]


class TestTemplateTargetCap:
    """Target counts must never exceed the number of available templates."""

    def test_target_allocation_capped_by_n_templates(self) -> None:
        """A large structure budget cannot request more templates than exist."""
        targets = _calculate_target_allocations(
            n_templates=5, n_seed_combinations=0, n_structures=100
        )
        assert targets["template"] == 5

    def test_target_allocation_scales_below_cap(self) -> None:
        """Small structure budgets are limited by _max_template_slots."""
        targets = _calculate_target_allocations(
            n_templates=5, n_seed_combinations=0, n_structures=2
        )
        assert targets["template"] <= _max_template_slots(2, 5) == 1

    def test_target_allocation_respects_non_template_floor(self) -> None:
        """Log targets leave room for the non-template reserve."""
        n_templates = 24
        n_structures = 36
        targets = _calculate_target_allocations(
            n_templates=n_templates, n_seed_combinations=0, n_structures=n_structures
        )
        assert targets["template"] <= _max_template_slots(n_structures, n_templates)
        assert n_structures - targets["template"] >= _non_template_reserve(n_structures)


class TestAllocateInitializationStrategies:
    """End-to-end allocation behaviour with plentiful templates."""

    def test_template_allocations_respect_template_count(self, rng: Generator) -> None:
        """Template allocations never exceed the number of templates available."""
        n_templates = 5
        n_structures = 100
        templates = _make_templates(n_templates)

        allocations = _allocate_initialization_strategies(
            n_structures=n_structures,
            templates=templates,
            n_seed_formulas=0,
            n_seed_combinations=0,
            rng=rng,
            n_atoms=2,
        )

        template_allocations = [a for a in allocations if a[0] == "template"]
        assert len(template_allocations) <= n_templates

        usage = Counter(idx for _, idx in template_allocations)
        assert set(usage) == set(range(n_templates))
        assert max(usage.values()) == 1
        assert len(allocations) == n_structures

    def test_allocation_with_seeds_still_capped(self, rng: Generator) -> None:
        """The template cap holds when seed combinations are also available."""
        n_templates = 4
        n_structures = 60
        templates = _make_templates(n_templates)

        allocations = _allocate_initialization_strategies(
            n_structures=n_structures,
            templates=templates,
            n_seed_formulas=2,
            n_seed_combinations=3,
            rng=rng,
            n_atoms=2,
        )

        template_count = sum(1 for s, _ in allocations if s == "template")
        assert template_count <= n_templates
        assert len(allocations) == n_structures

    def test_fewer_structures_than_templates(self, rng: Generator) -> None:
        """With fewer structures than templates the budget is still respected."""
        templates = _make_templates(10)

        allocations = _allocate_initialization_strategies(
            n_structures=3,
            templates=templates,
            n_seed_formulas=0,
            n_seed_combinations=0,
            rng=rng,
            n_atoms=2,
        )

        template_count = sum(1 for s, _ in allocations if s == "template")
        assert 1 <= template_count <= _max_template_slots(3, 10)
        assert 3 - template_count >= _non_template_reserve(3)
        assert len(allocations) == 3

    def test_exact_reserved_when_many_templates(self, rng: Generator) -> None:
        """Exact reuse keeps one slot even when templates outnumber structures."""
        templates = _make_templates(24)

        allocations = _allocate_initialization_strategies(
            n_structures=10,
            templates=templates,
            n_seed_formulas=0,
            n_seed_combinations=0,
            rng=rng,
            n_atoms=5,
            n_exact=1,
        )

        assert any(s == "exact" for s, _ in allocations)
        assert len(allocations) == 10

    def test_many_templates_leave_non_template_slots(self, rng: Generator) -> None:
        """Wyckoff-heavy sets must not consume the entire mid-size population."""
        n_templates = 24
        n_structures = 36
        templates = _make_templates(n_templates)

        allocations = _allocate_initialization_strategies(
            n_structures=n_structures,
            templates=templates,
            n_seed_formulas=0,
            n_seed_combinations=0,
            rng=rng,
            n_atoms=5,
            n_exact=1,
        )

        counts = Counter(s for s, _ in allocations)
        template_count = counts["template"]
        non_template = n_structures - template_count

        assert template_count <= _max_template_slots(n_structures, n_templates)
        assert template_count < n_templates
        assert template_count <= n_structures // 2
        assert non_template >= _non_template_reserve(n_structures)
        assert counts["exact"] >= 1
        assert counts["random_spherical"] >= 1
        assert len(allocations) == n_structures

    def test_small_template_set_still_gets_full_coverage(self, rng: Generator) -> None:
        """Classic small polyhedra sets still receive one-of-each when they fit."""
        n_templates = 5
        n_structures = 40
        templates = _make_templates(n_templates)

        allocations = _allocate_initialization_strategies(
            n_structures=n_structures,
            templates=templates,
            n_seed_formulas=0,
            n_seed_combinations=0,
            rng=rng,
            n_atoms=13,
        )

        template_allocations = [a for a in allocations if a[0] == "template"]
        usage = Counter(idx for _, idx in template_allocations)
        assert set(usage) == set(range(n_templates))
        assert sum(1 for s, _ in allocations if s == "random_spherical") >= 1

    def test_exact_slot_not_wiped_out_by_seed_combinations(
        self, rng: Generator
    ) -> None:
        """Exact slot stolen by _apply_guarantees survives _generate_allocations_list."""
        allocations = _allocate_initialization_strategies(
            n_structures=5,
            templates=[],
            n_seed_formulas=3,
            n_seed_combinations=5,
            rng=rng,
            n_atoms=6,
            n_exact=1,
        )
        counts = Counter(s for s, _ in allocations)
        assert len(allocations) == 5
        assert counts["exact"] >= 1
        assert counts["seed+growth"] >= 1
        assert counts["random_spherical"] >= 1

    @pytest.mark.parametrize("n_structures", [2, 4, 5, 10, 20])
    def test_strategy_allocation_monotone_in_seed_maturity(
        self, n_structures: int
    ) -> None:
        """More available seed combinations must never decrease allocated seed slots."""
        prev = 0
        for n_combos in range(31):
            alloc = _allocate_initialization_strategies(
                n_structures=n_structures,
                templates=[],
                n_seed_formulas=min(n_combos, 5),
                n_seed_combinations=n_combos,
                rng=np.random.default_rng(0),
                n_atoms=6,
            )
            counts = Counter(s for s, _ in alloc)
            assert len(alloc) == n_structures
            assert counts["seed+growth"] >= prev
            assert counts["random_spherical"] >= 1
            if n_combos > 0:
                assert counts["seed+growth"] >= 1
            prev = counts["seed+growth"]

    def test_single_structure_allocates_templates_and_scales_monotonically(
        self,
    ) -> None:
        """n_structures == 1 samples templates when available and is monotonic in seeds."""
        templates = _make_templates(5)
        n_trials = 400
        rng_t = np.random.default_rng(123)
        template_hits = sum(
            1
            for _ in range(n_trials)
            if _allocate_initialization_strategies(
                n_structures=1,
                templates=templates,
                n_seed_formulas=0,
                n_seed_combinations=0,
                rng=rng_t,
                n_atoms=6,
            )[0][0]
            == "template"
        )
        assert template_hits > 0
        assert template_hits < n_trials

        # Monotonicity: more seed combinations must not drop seed selection to zero.
        seed_rates = []
        for n_combos in (1, 2, 10):
            rng_s = np.random.default_rng(456)
            hits = sum(
                1
                for _ in range(n_trials)
                if _allocate_initialization_strategies(
                    n_structures=1,
                    templates=[],
                    n_seed_formulas=2,
                    n_seed_combinations=n_combos,
                    rng=rng_s,
                    n_atoms=6,
                )[0][0]
                == "seed+growth"
            )
            seed_rates.append(hits / n_trials)
        assert seed_rates[0] > 0.0
        assert seed_rates[1] > 0.0
        assert seed_rates[2] >= seed_rates[0]


def test_apportion_bounded_targets_fractional_weights_never_exceed_budget() -> None:
    """Fractional desired weights summing <= budget must not round past budget."""
    floors = {"template": 0, "seed": 0, "exact": 0}
    caps = {"template": 5, "seed": 5, "exact": 5}

    out1 = _apportion_bounded_targets(
        {"template": 0.6, "seed": 0.6, "exact": 0.6}, floors, caps, budget=2
    )
    assert sum(out1.values()) == 2
    assert all(0 <= v <= 1 for v in out1.values())

    out2 = _apportion_bounded_targets(
        {"template": 0.51, "seed": 0.51, "exact": 0.98}, floors, caps, budget=2
    )
    assert sum(out2.values()) == 2
    assert out2["exact"] == 1

    out3 = _apportion_bounded_targets(
        {"template": 0.4, "seed": 0.4, "exact": 0.4}, floors, caps, budget=2
    )
    assert sum(out3.values()) <= 2


def test_apply_guarantees_subtracts_exact_floor_so_template_not_zeroed() -> None:
    """When n_exact > 0, seed floor leaves room for template slots instead of zeroing templates."""
    from scgo.initialization.strategy_allocation import _apply_guarantees

    alloc = _apply_guarantees(
        targets={"template": 1, "seed": 1, "exact": 1},
        n_templates=3,
        n_seed_combinations=3,
        n_structures=4,
        n_exact=1,
    )
    assert alloc["exact"] >= 1
    assert alloc["template"] >= 1
    assert sum(alloc.values()) <= 4


def test_single_structure_allocation_preserves_random_min_fraction_after_normalization() -> (
    None
):
    """Single-structure random probability stays >= NON_TEMPLATE_MIN_FRACTION for large pools."""
    from scgo.initialization.initialization_config import NON_TEMPLATE_MIN_FRACTION
    from scgo.initialization.strategy_allocation import _allocate_single_structure

    captured_probs: list[float] = []
    real_rng = np.random.default_rng(0)

    class _SpyRng:
        def choice(self, n: Any, p: Any = None, **kw: Any) -> Any:
            if p is not None:
                captured_probs.extend(float(v) for v in p)
            return real_rng.choice(n, p=p, **kw)

        def integers(self, *args: Any, **kw: Any) -> Any:
            return real_rng.integers(*args, **kw)

    templates = [Atoms("Pt4")] * 20
    _allocate_single_structure(
        templates,
        n_seed_combinations=50,
        n_exact=20,
        rng=_SpyRng(),  # type: ignore[arg-type]
    )
    assert captured_probs
    assert sum(captured_probs) == pytest.approx(1.0)
    # random_spherical is the last strategy in weighted
    assert captured_probs[-1] >= NON_TEMPLATE_MIN_FRACTION - 1e-12
