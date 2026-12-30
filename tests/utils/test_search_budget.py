"""Tests for automatic global-search budgets."""

from __future__ import annotations

import pytest
from ase.build import fcc111

from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import resolve_slab_search_partition
from scgo.system_types import AdsorbateDefinition, SystemType
from scgo.utils.run_helpers import resolve_auto_params
from scgo.utils.search_budget import (
    _moving_atom_count,
    _split_slots,
    auto_niter_local_relaxation,
    auto_niter_ts,
    bh_auto_budget,
    estimate_search_complexity,
    ga_auto_budget,
)


class TestGaBudget:
    """Search slots follow the animal count; generations stay on the atom-count curve."""

    def test_population_follows_the_size_parameters(self):
        assert _moving_atom_count(10) == 86
        assert ga_auto_budget(["Pt"] * 10) == (86, 86)
        gas = estimate_search_complexity(["Pt"] * 10)
        assert gas.evaluations == pytest.approx(7396.0)

    @pytest.mark.parametrize("n_atoms", [4, 10, 11, 13, 20, 30])
    def test_generations_stay_on_the_moving_atom_count(self, n_atoms):
        floor = _moving_atom_count(n_atoms)
        population, generations = ga_auto_budget(["Pt"] * n_atoms)
        assert generations == floor
        assert population >= floor
        assert population <= 1000

    @pytest.mark.parametrize(
        ("composition", "system_type", "population", "generations"),
        [
            (["Pt"] * 10, "gas_cluster", 86, 86),
            (["Pt"] * 10, "surface_cluster", 91, 86),
            (["Pt"] * 38, "gas_cluster", 336, 131),
            (["Pt"] * 55, "gas_cluster", 908, 143),
            (["Pt"] * 55, "surface_cluster", 958, 143),
            (["Pt"] * 5 + ["Co"] * 5, "gas_cluster", 102, 86),
        ],
    )
    def test_documented_examples(
        self,
        composition: list[str],
        system_type: SystemType,
        population: int,
        generations: int,
    ):
        """Pairs quoted on the search-effort page."""
        assert ga_auto_budget(composition, system_type=system_type) == (
            population,
            generations,
        )
        assert generations == _moving_atom_count(len(composition))

    def test_population_cap_raises_generations_only_after_1000(self):
        population, generations, raised = _split_slots(1000 * 200, floor=80)
        assert (population, generations) == (1000, 200)
        assert raised

        population, generations, raised = _split_slots(1000 * 5000, floor=80)
        assert (population, generations) == (1000, 1000)
        assert raised

        population, generations = ga_auto_budget(["Pt"] * 75)
        assert population == 1000
        assert generations > _moving_atom_count(75)

    def test_mixed_core_widens_the_population(self):
        composition = [
            "Pt",
            "Pt",
            "Co",
            "Co",
            "Co",
            "Co",
            "Co",
            "Co",
            "Pd",
            "Pd",
            "Pd",
            "Pd",
        ]
        pure_population, pure_generations = ga_auto_budget(["Pt"] * 12)
        mixed_population, mixed_generations = ga_auto_budget(composition)
        assert (pure_population, pure_generations) == (92, 92)
        assert (mixed_population, mixed_generations) == (122, 92)
        mixed = estimate_search_complexity(composition)
        assert mixed.evaluations == pytest.approx(11182.8111, rel=1e-4)

    @pytest.mark.parametrize("n_atoms", [10, 12, 20, 40, 55])
    def test_supported_ratio_is_the_symmetry_factor(self, n_atoms):
        """Same animal growth; only the in-plane rotation group differs."""
        gas = estimate_search_complexity(["Pt"] * n_atoms, system_type="gas_cluster")
        supported = estimate_search_complexity(
            ["Pt"] * n_atoms,
            system_type="surface_cluster",
        )
        assert gas.dimension == 3
        assert supported.dimension == 2
        assert supported.log_core > gas.log_core
        assert supported.evaluations / gas.evaluations == pytest.approx(
            7804.4345 / 7396.0, rel=1e-4
        )

    def test_budgets_stay_inside_hard_caps(self):
        composition = ["Pt", "Co", "Pd", "Au"] * 40
        population, generations = ga_auto_budget(composition)
        assert 3 <= population <= 1000
        assert 3 <= generations <= 1000


class TestAdsorbates:
    """Adsorbate atoms are sites, not extra core atoms."""

    def test_one_fragment_barely_changes_the_core_budget(self):
        core = ["Pt"] * 10
        definition = AdsorbateDefinition(
            core_symbols=list(core),
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        )
        bare = estimate_search_complexity(core, system_type="gas_cluster")
        placed = estimate_search_complexity(
            [*core, "O", "H"],
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=definition,
        )
        assert placed.n_core == bare.n_core == 10
        assert placed.log_sites > 0.0
        assert placed.n_mobile == 12
        assert placed.evaluations == pytest.approx(7761.8635, rel=1e-4)
        assert placed.evaluations > bare.evaluations

    def test_several_fragments_raise_the_budget_above_the_bare_core(self):
        core = ["Pt"] * 20
        definition = AdsorbateDefinition(
            core_symbols=list(core),
            adsorbate_symbols=["H", "H", "H"],
            adsorbate_fragment_lengths=[1, 1, 1],
        )
        bare = estimate_search_complexity(core, system_type="gas_cluster")
        placed = estimate_search_complexity(
            [*core, "H", "H", "H"],
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=definition,
        )
        assert placed.n_core == 20
        assert placed.log_sites > bare.log_sites
        assert placed.evaluations == pytest.approx(15553.3837, rel=1e-4)
        assert placed.evaluations > bare.evaluations

    def test_supported_sites_follow_the_exposed_area(self):
        core = ["Pt"] * 20
        definition = AdsorbateDefinition(
            core_symbols=list(core),
            adsorbate_symbols=["H", "H", "H"],
            adsorbate_fragment_lengths=[1, 1, 1],
        )
        composition = [*core, "H", "H", "H"]
        gas = estimate_search_complexity(
            composition,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=definition,
        )
        supported = estimate_search_complexity(
            composition,
            system_type="surface_cluster_adsorbate",
            adsorbate_definition=definition,
        )
        assert supported.log_sites == pytest.approx(gas.log_sites)
        assert supported.log_sites > 0.0
        assert supported.evaluations == pytest.approx(16412.2991, rel=1e-4)


class TestBasinHopping:
    """A unary three-atom basin-hopping run uses the atom-count hop count."""

    def test_three_atom_hop_count_matches_the_size_curve(self):
        assert bh_auto_budget(["Pt", "Pt", "Pt"]) == _moving_atom_count(3)

    def test_larger_cluster_gets_more_hops_without_passing_the_cap(self):
        small = bh_auto_budget(["Pt"] * 3)
        large = bh_auto_budget(["Pt"] * 30)
        assert small < large <= 1000
        assert large == 285

    def test_empty_core_uses_the_atom_count_not_the_slot_square(self):
        """A molecule with no core is not a 1000-hop search."""
        composition = ["O", "H", "H"]
        definition = AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=list(composition),
            adsorbate_fragment_lengths=[3],
        )
        hops = bh_auto_budget(
            composition,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=definition,
        )
        assert hops == _moving_atom_count(len(composition))


class TestSlabSearch:
    """Bare slabs use the mobile top layer, not an empty formula."""

    def test_empty_formula_uses_the_mobile_top_layer(self):
        slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
        config = SurfaceSystemConfig(
            slab=slab,
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
        )
        n_mobile = len(resolve_slab_search_partition(config).mobile_slab_symbols)
        assert n_mobile > 1
        population, generations = ga_auto_budget(
            [],
            system_type="surface",
            surface_config=config,
        )
        expected = _moving_atom_count(n_mobile)
        assert (population, generations) == (expected, expected)
        assert expected != _moving_atom_count(0)
        assert (
            bh_auto_budget([], system_type="surface", surface_config=config) == expected
        )

    def test_adsorbates_scale_hops_from_the_atom_count_not_the_slot_square(self):
        """Slab hops are ``ceil(M Ω_sites^α)``; GA slots stay on ``M² Ω_sites^α``."""
        slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
        config = SurfaceSystemConfig(
            slab=slab,
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
        )
        definition = AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=["H", "H", "H"],
            adsorbate_fragment_lengths=[1, 1, 1],
        )
        composition = ["H", "H", "H"]
        kwargs = {
            "system_type": "surface_adsorbate",
            "surface_config": config,
            "adsorbate_definition": definition,
        }
        bare_hops = bh_auto_budget([], system_type="surface", surface_config=config)
        estimate = estimate_search_complexity(composition, **kwargs)
        assert estimate.log_sites > 0.0
        hops = bh_auto_budget(composition, **kwargs)
        assert hops == 79
        assert bare_hops < hops
        population, generations = ga_auto_budget(composition, **kwargs)
        assert (population, generations) == (79, 75)
        assert hops < population * generations


def test_estimate_search_complexity_validates_reference_atoms() -> None:
    """reference_atoms requires reference_slots and must be a positive non-bool int."""
    from scgo.exceptions import SCGOValidationError

    with pytest.raises(SCGOValidationError, match="requires reference_slots"):
        estimate_search_complexity(["Pt"] * 4, reference_atoms=3)
    for bad in (0, -2, True, 2.5, "3"):
        with pytest.raises(SCGOValidationError, match="reference_atoms"):
            estimate_search_complexity(
                ["Pt"] * 4,
                reference_slots=10.0,
                reference_atoms=bad,  # type: ignore[arg-type]
            )


class TestResolver:
    """Automatic GA and BH settings go through the search budget."""

    def test_explicit_integers_win(self):
        resolved = resolve_auto_params(
            {"niter": 7, "population_size": 9},
            ["Pt"] * 10,
            "ga",
        )
        assert resolved["niter"] == 7
        assert resolved["population_size"] == 9

    def test_simple_optimizer_resolves_only_local_relaxation_budget(self):
        composition = ["Pt"] * 2
        resolved = resolve_auto_params(
            {"niter": 1, "niter_local_relaxation": "auto"}, composition, "simple"
        )
        assert "niter" not in resolved
        assert resolved["niter_local_relaxation"] == auto_niter_local_relaxation(
            composition
        )


class TestAutoNiterCurves:
    """Pinned scaling, monotonicity, and clamping for local relaxation and TS step budgets."""

    @pytest.mark.parametrize(
        ("n_atoms", "expected_local", "expected_ts"),
        [
            (1, 84, 174),
            (2, 104, 247),
            (5, 139, 372),
            (6, 147, 400),
            (10, 169, 481),
            (20, 202, 598),
            (50, 246, 757),
        ],
    )
    def test_pinned_scaling(
        self, n_atoms: int, expected_local: int, expected_ts: int
    ) -> None:
        comp = ["Pt"] * n_atoms
        assert auto_niter_local_relaxation(comp) == expected_local
        assert auto_niter_ts(comp) == expected_ts

    def test_monotonic_and_clamped(self) -> None:
        local_vals = [
            auto_niter_local_relaxation(["Pt"] * k) for k in (1, 2, 5, 10, 20, 50)
        ]
        ts_vals = [auto_niter_ts(["Pt"] * k) for k in (1, 6, 10, 20)]
        assert local_vals == sorted(local_vals)
        assert all(a < b for a, b in zip(ts_vals[:-1], ts_vals[1:], strict=True))
        assert auto_niter_local_relaxation(["Pt"], min_steps=120) == 120
        assert auto_niter_local_relaxation(["Pt"] * 10, max_steps=100) == 100
        assert auto_niter_ts(["Pt"], min_steps=200) == 200
        assert auto_niter_ts(["Pt"] * 10, max_steps=300) == 300


def test_bh_auto_budget_handles_huge_log_sites_without_overflow(monkeypatch):
    from scgo.utils import search_budget

    huge = search_budget.ComplexityEstimate(
        n_core=0,
        n_mobile=4,
        dimension=None,
        log_core=0.0,
        log_sites=1e6,
        evaluations=1000.0,
    )
    monkeypatch.setattr(
        search_budget, "estimate_search_complexity", lambda *_a, **_k: huge
    )
    assert bh_auto_budget([], system_type="surface_adsorbate") == 1000


@pytest.mark.parametrize("bad_slots", [0, -5, float("nan"), float("inf"), True])
def test_estimate_search_complexity_rejects_invalid_reference_slots(bad_slots):
    with pytest.raises(SCGOValidationError, match="reference_slots"):
        estimate_search_complexity(["Pt"] * 4, reference_slots=bad_slots)


def test_split_slots_epsilon_avoids_spurious_generation_bump():
    # Exact multiple with tiny float noise above 1000 * 200 should not bump to 201.
    population, generations, raised = _split_slots(1000 * 200 + 1e-7, floor=80)
    assert (population, generations) == (1000, 200)
    assert raised is True


def test_estimate_search_complexity_resolves_slab_partition_once(monkeypatch):
    from scgo.surface import partition as part_mod

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    config = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    definition = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["H", "H"],
        adsorbate_fragment_lengths=[1, 1],
    )
    calls = 0
    real = part_mod.resolve_slab_search_partition

    def counting(cfg, **kw):
        nonlocal calls
        calls += 1
        return real(cfg, **kw)

    monkeypatch.setattr(part_mod, "resolve_slab_search_partition", counting)
    estimate_search_complexity(
        ["H", "H"],
        system_type="surface_adsorbate",
        surface_config=config,
        adsorbate_definition=definition,
    )
    assert calls == 1
