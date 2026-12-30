"""Tests for adaptive mutation weight calculation."""

import pytest

from scgo.system_types import AdsorbateDefinition
from scgo.utils.mutation_weights import (
    calculate_generation_adjustment,
    calculate_size_adjustment,
    calculate_system_type_weights,
    decay_operator_credit,
    get_adaptive_mutation_config,
    scale_weights_by_operator_credit,
    snapshot_operator_credit,
)


def test_calculate_size_and_generation_adjustments():
    """Size adjustments decrease smoothly without cliffs; generation multipliers decay."""
    small = calculate_size_adjustment(3)
    med = calculate_size_adjustment(7)
    large = calculate_size_adjustment(15)
    assert 0.85 <= small["rattle_strength"] <= 1.05 and "rattle_prop" in small
    assert 0.25 <= small["mutation_probability"] <= 0.35
    assert 0.65 <= med["rattle_strength"] < small["rattle_strength"]
    assert 0.20 <= med["mutation_probability"] < small["mutation_probability"]
    assert 0.45 <= large["rattle_strength"] < med["rattle_strength"]
    assert 0.14 <= large["mutation_probability"] < med["mutation_probability"]
    assert (
        calculate_size_adjustment(4)["rattle_strength"]
        > calculate_size_adjustment(5)["rattle_strength"]
    )
    assert (
        calculate_size_adjustment(10)["rattle_strength"]
        > calculate_size_adjustment(11)["rattle_strength"]
    )

    early = calculate_generation_adjustment(0, 10)
    mid = calculate_generation_adjustment(5, 10)
    late = calculate_generation_adjustment(9, 10)
    assert early["mutation_probability_multiplier"] > 1.0
    assert early["rattle_strength_multiplier"] > 1.0
    assert mid["mutation_probability_multiplier"] == pytest.approx(1.0)
    assert mid["rattle_strength_multiplier"] == pytest.approx(1.0)
    assert late["mutation_probability_multiplier"] < 1.0
    assert late["rattle_strength_multiplier"] < 1.0

    # prob_floor must respect max_mutation_probability < 0.1 without np.clip inversion.
    cfg = get_adaptive_mutation_config(
        ["Pt", "Pt", "Pt"], system_type="gas_cluster", max_mutation_probability=0.05
    )
    assert 0.0 <= cfg["mutation_probability"] <= 0.05


def test_get_adaptive_mutation_config_adaptive():
    """Test full adaptive configuration."""
    composition = ["Pt", "Pt", "Pt", "Pt"]
    config = get_adaptive_mutation_config(
        composition,
        current_generation=0,
        total_generations=10,
        use_adaptive=True,
    )

    assert "operator_weights" in config
    assert "use_permutation" in config
    assert "mutation_probability" in config
    assert "rattle_strength" in config
    assert "rattle_prop" in config

    # Check that values are in reasonable ranges
    assert 0.1 <= config["mutation_probability"] <= 0.65
    assert 0.3 <= config["rattle_strength"] <= 1.2
    assert abs(sum(config["operator_weights"].values()) - 1.0) < 1e-6
    assert "anisotropic_in_plane_strength" in config
    assert "anisotropic_normal_strength" in config
    assert "anisotropic_rattle_prop" in config


def test_get_adaptive_mutation_config_non_adaptive():
    """Test that non-adaptive mode returns default configuration."""
    composition = ["Pt", "Pt", "Pt", "Pt"]
    config = get_adaptive_mutation_config(composition, use_adaptive=False)

    # Should match the original default configuration
    assert config["use_permutation"] is False
    assert config["mutation_probability"] == pytest.approx(0.2)
    assert config["rattle_strength"] == pytest.approx(0.8)


def test_adaptive_config_evolution():
    """Test that configuration changes across generations."""
    composition = ["Pt", "Pt", "Pt", "Pt"]

    config_early = get_adaptive_mutation_config(
        composition,
        current_generation=0,
        total_generations=10,
    )
    config_late = get_adaptive_mutation_config(
        composition,
        current_generation=9,
        total_generations=10,
    )

    # Mutation probability should decrease over generations
    assert config_early["mutation_probability"] > config_late["mutation_probability"]

    # Rattle strength should decrease over generations
    assert config_early["rattle_strength"] > config_late["rattle_strength"]


def test_composition_effect_on_permutation():
    """Test that permutation weight varies with composition mixing."""
    # Pure cluster - no permutation
    config_pure = get_adaptive_mutation_config(["Pt"] * 4)
    assert not config_pure["use_permutation"]

    # Well-mixed cluster - high permutation weight
    config_mixed = get_adaptive_mutation_config(["Au", "Au", "Pt", "Pt"])
    assert config_mixed["use_permutation"]
    assert (
        config_mixed["operator_weights"]["permutation"]
        >= config_mixed["operator_weights"]["rattle"]
    )

    # Core-shell cluster - moderate permutation weight
    config_core_shell = get_adaptive_mutation_config(["Au"] + ["Pt"] * 5)
    assert config_core_shell["use_permutation"]


def test_size_effect_on_mutation_probability():
    """Test that mutation probability decreases with cluster size."""
    small_config = get_adaptive_mutation_config(["Pt"] * 3)
    medium_config = get_adaptive_mutation_config(["Pt"] * 7)
    large_config = get_adaptive_mutation_config(["Pt"] * 15)

    assert (
        small_config["mutation_probability"]
        > medium_config["mutation_probability"]
        > large_config["mutation_probability"]
    )


def test_stagnation_boost_increases_exploration_pressure():
    """Stagnation should increase mutation probability and flat operators."""
    composition = ["Pt", "Pt", "Pt", "Pt"]
    baseline = get_adaptive_mutation_config(
        composition,
        current_generation=3,
        total_generations=10,
        generations_without_improvement=0,
    )
    stalled = get_adaptive_mutation_config(
        composition,
        current_generation=3,
        total_generations=10,
        generations_without_improvement=8,
        stagnation_trigger=4,
        stagnation_full_trigger=8,
        aggressive_burst_multiplier=1.8,
        max_mutation_probability=0.65,
    )

    assert stalled["mutation_probability"] >= baseline["mutation_probability"]
    assert (
        stalled["operator_weights"]["anisotropic_rattle"]
        >= baseline["operator_weights"]["anisotropic_rattle"]
    )


def test_stagnation_boost_respects_max_probability_cap():
    """Mutation probability should never exceed configured cap."""
    composition = ["Pt", "Pt", "Pt", "Pt"]
    config = get_adaptive_mutation_config(
        composition,
        current_generation=0,
        total_generations=10,
        generations_without_improvement=100,
        stagnation_trigger=1,
        stagnation_full_trigger=2,
        aggressive_burst_multiplier=3.0,
        max_mutation_probability=0.55,
    )
    assert config["mutation_probability"] <= 0.55 + 1e-12


def test_gas_cluster_adaptive_omits_in_plane_slide() -> None:
    weights, use_perm = calculate_system_type_weights(
        "gas_cluster",
        ["Pt", "Pt", "Pt"],
    )
    assert not use_perm
    assert "in_plane_slide" not in weights
    assert "fragment_reposition" not in weights


def test_adsorbate_weights_use_core_composition_not_adsorbate_elements() -> None:
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    weights, use_perm = calculate_system_type_weights(
        "gas_cluster_adsorbate",
        comp,
        adsorbate_definition=ads,
    )
    assert not use_perm
    assert "permutation" not in weights
    assert weights["fragment_reposition"] > weights.get("rotational", 0.0)


def test_surface_cluster_adaptive_includes_orientation_ops() -> None:
    weights, _ = calculate_system_type_weights("surface_cluster", ["Pt", "Pt", "Pt"])
    assert weights["in_plane_slide"] > 0.05
    assert weights["in_plane_rotate"] > 0.05


def test_surface_cluster_adsorbate_prioritizes_fragment_reposition() -> None:
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    weights, _ = calculate_system_type_weights(
        "surface_cluster_adsorbate",
        comp,
        adsorbate_definition=ads,
    )
    assert weights["fragment_reposition"] >= 0.18
    assert weights["in_plane_rotate"] > 0.0


def test_stagnation_boost_increases_permutation_for_alloys() -> None:
    """Order-disorder swaps must gain mass under stagnation."""
    from scgo.utils.mutation_weights import _apply_stagnation_boost

    base, _ = calculate_system_type_weights("gas_cluster", ["Au", "Au", "Pt", "Pt"])
    boosted = _apply_stagnation_boost(base, level=1.0, burst_multiplier=1.8)
    assert boosted["permutation"] > base["permutation"]
    assert abs(sum(boosted.values()) - 1.0) < 1e-6


def test_gas_alloy_table_lists_only_gas_registered_operators() -> None:
    """DOF-derived gas alloy weights list only gas-registered operators and scale with entropy."""
    weights, use_perm = calculate_system_type_weights(
        "gas_cluster", ["Au", "Au", "Pt", "Pt"]
    )
    assert use_perm is True
    assert "mirror" not in weights
    assert "in_plane_slide" not in weights
    assert "overlap_relief" not in weights
    expected_keys = {
        "rattle",
        "permutation",
        "shell_swap",
        "flattening",
        "rotational",
        "anisotropic_rattle",
        "breathing",
        "symmetry_fragment",
        "symmetry_operator",
    }
    assert set(weights) == expected_keys
    assert sum(weights.values()) == pytest.approx(1.0)
    # Equimolar alloy has higher compositional entropy than 1:7 dilute alloy
    dilute_weights, _ = calculate_system_type_weights(
        "gas_cluster", ["Au"] + ["Pt"] * 7
    )
    assert weights["permutation"] > dilute_weights["permutation"]


def test_early_generations_favor_global_operators() -> None:
    early = get_adaptive_mutation_config(
        ["Pt"] * 10, current_generation=0, total_generations=10
    )
    late = get_adaptive_mutation_config(
        ["Pt"] * 10, current_generation=9, total_generations=10
    )
    assert (
        early["operator_weights"]["flattening"] > late["operator_weights"]["flattening"]
    )
    assert early["operator_weights"]["rattle"] < late["operator_weights"]["rattle"]
    assert (
        early["operator_weights"]["symmetry_fragment"]
        > late["operator_weights"]["symmetry_fragment"]
    )
    assert (
        early["operator_weights"]["symmetry_operator"]
        > late["operator_weights"]["symmetry_operator"]
    )
    assert (
        early["exploratory_crossover_probability"]
        > late["exploratory_crossover_probability"]
    )
    assert late["permutation_probability"] < early["permutation_probability"]


def test_stagnation_raises_exploratory_crossover_and_unary_fraction() -> None:
    calm = get_adaptive_mutation_config(
        ["Pt", "Au"] * 5,
        current_generation=3,
        total_generations=10,
        generations_without_improvement=0,
    )
    stagnant = get_adaptive_mutation_config(
        ["Pt", "Au"] * 5,
        current_generation=3,
        total_generations=10,
        generations_without_improvement=8,
    )
    assert (
        stagnant["exploratory_crossover_probability"]
        > calm["exploratory_crossover_probability"]
    )
    assert calm["unary_offspring_fraction"] == 0.0
    assert stagnant["unary_offspring_fraction"] > 0.0


def test_operator_credit_downweights_duplicates() -> None:
    scaled = scale_weights_by_operator_credit(
        [0.5, 0.5],
        ["dead", "live"],
        {
            "dead": {"trials": 10, "unique": 0},
            "live": {"trials": 10, "unique": 8},
        },
    )
    assert scaled[0] < scaled[1]
    assert sum(scaled) == pytest.approx(1.0)


def test_credit_prior_keeps_a_short_losing_streak_above_the_floor() -> None:
    scaled = scale_weights_by_operator_credit(
        [0.5, 0.5],
        ["cold", "idle"],
        {"cold": {"trials": 4, "unique": 0}},
    )
    assert scaled[0] > 0.3
    assert scaled[0] < scaled[1]


def test_operator_credit_snapshot_is_independent_of_later_decay() -> None:
    stats = {"rattle": {"trials": 8.0, "unique": 4.0, "improved": 2.0}}
    decay_operator_credit(stats, gamma=0.85)
    assert stats["rattle"]["trials"] == pytest.approx(6.8)
    assert stats["rattle"]["unique"] == pytest.approx(3.4)
    assert stats["rattle"]["improved"] == pytest.approx(1.7)
    frozen = snapshot_operator_credit(stats)
    stats["rattle"]["trials"] = 99.0
    assert frozen["rattle"]["trials"] == pytest.approx(6.8)


def test_base_mutation_probability_anchors_adaptive_schedule() -> None:
    low = get_adaptive_mutation_config(
        ["Pt"] * 5,
        current_generation=2,
        total_generations=10,
        base_mutation_probability=0.2,
    )
    high = get_adaptive_mutation_config(
        ["Pt"] * 5,
        current_generation=2,
        total_generations=10,
        base_mutation_probability=0.6,
    )
    zero = get_adaptive_mutation_config(
        ["Pt"] * 5,
        current_generation=2,
        total_generations=10,
        base_mutation_probability=0.0,
    )
    assert high["mutation_probability"] > low["mutation_probability"]
    assert zero["mutation_probability"] == pytest.approx(0.0)


def test_scale_weights_by_operator_credit_missing_trials_key() -> None:
    scaled = scale_weights_by_operator_credit(
        [0.5, 0.5],
        ["partial", "missing"],
        {"partial": {"unique": 2}},
    )
    assert scaled == pytest.approx([0.5, 0.5])


def test_get_adaptive_mutation_config_returns_native_python_floats() -> None:
    for stagnant in (0, 8):
        config = get_adaptive_mutation_config(
            ["Pt"] * 6,
            current_generation=2,
            total_generations=10,
            generations_without_improvement=stagnant,
        )
        for key in (
            "mutation_probability",
            "rattle_strength",
            "rattle_prop",
            "anisotropic_in_plane_strength",
            "anisotropic_normal_strength",
            "anisotropic_rattle_prop",
            "exploratory_crossover_probability",
            "unary_offspring_fraction",
            "permutation_probability",
        ):
            assert type(config[key]) is float, f"{key} was {type(config[key])}"


def test_mutation_probability_static_clipping_and_targeted_zero_opt_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clipped_hi = get_adaptive_mutation_config(
        ["Pt"] * 4,
        use_adaptive=False,
        base_mutation_probability=2.5,
        max_mutation_probability=1.0,
    )
    clipped_lo = get_adaptive_mutation_config(
        ["Pt"] * 4, use_adaptive=False, base_mutation_probability=-0.5
    )
    assert clipped_hi["mutation_probability"] == pytest.approx(1.0)
    assert clipped_lo["mutation_probability"] == pytest.approx(0.0)

    # Non-adaptive mode enforces max_mutation_probability consistently with adaptive mode.
    caplog.clear()
    with caplog.at_level("WARNING", logger="scgo.utils.mutation_weights"):
        capped = get_adaptive_mutation_config(
            ["Pt", "Pt", "O", "H"],
            use_adaptive=False,
            max_mutation_probability=0.2,
            freeze_core_geometry=True,
        )
    assert capped["mutation_probability"] == pytest.approx(0.2)
    assert any("max_mutation_probability" in r.message for r in caplog.records)

    for kw in (
        {"freeze_core_geometry": True},
        {"go_target_mode": "adsorbate_repositioning"},
    ):
        for adaptive in (False, True):
            cfg = get_adaptive_mutation_config(
                ["Pt", "Pt", "O", "H"],
                use_adaptive=adaptive,
                base_mutation_probability=0.0,
                **kw,
            )
            assert cfg["mutation_probability"] == pytest.approx(0.0)


def test_single_fragment_frozen_core_drops_flattening_and_breathing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Single-fragment freeze_core_geometry=True omits flattening/breathing without cap warnings."""
    from scgo.constants import DEFAULT_GA_MAX_MUTATION_PROBABILITY

    single_ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["C", "O"],
        adsorbate_fragment_lengths=[2],
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="scgo.utils.mutation_weights"):
        cfg_single = get_adaptive_mutation_config(
            ["Pt", "Pt", "Pt", "C", "O"],
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=single_ads,
            freeze_core_geometry=True,
        )
    assert not caplog.records
    assert cfg_single["mutation_probability"] == pytest.approx(
        DEFAULT_GA_MAX_MUTATION_PROBABILITY
    )
    assert "flattening" not in cfg_single["operator_weights"]
    assert "breathing" not in cfg_single["operator_weights"]
    assert cfg_single["operator_weights"]["fragment_reposition"] >= 0.48
    assert sum(cfg_single["operator_weights"].values()) == pytest.approx(1.0)

    multi_ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["C", "O", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    cfg_multi = get_adaptive_mutation_config(
        ["Pt", "Pt", "Pt", "C", "O", "O", "H"],
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=multi_ads,
        freeze_core_geometry=True,
        freeze_adsorbate_internal_geometry=False,
    )
    assert "flattening" in cfg_multi["operator_weights"]
    assert "breathing" in cfg_multi["operator_weights"]


def test_alloy_swap_share_bounded_and_slab_search_includes_anisotropic_rattle() -> None:
    """Bounded entropy prevents alloy swaps from starving geometry; slab search gets anisotropic_rattle."""
    w_tern, use_perm = calculate_system_type_weights(
        "gas_cluster", ["La"] + ["Pt"] * 5 + ["Cu"] * 7
    )
    assert use_perm is True
    assert w_tern["permutation"] + w_tern["shell_swap"] < 0.45

    ads_slab = AdsorbateDefinition(
        core_symbols=[], adsorbate_symbols=["O", "H"], adsorbate_fragment_lengths=[2]
    )
    w_doped, use_perm_doped = calculate_system_type_weights(
        "surface_adsorbate",
        ["C"] * 16 + ["N"] * 2 + ["O", "H"],
        adsorbate_definition=ads_slab,
    )
    assert use_perm_doped is True
    assert w_doped["fragment_reposition"] > w_doped["permutation"]
    assert w_doped["anisotropic_rattle"] > 0.0

    w_bare, _ = calculate_system_type_weights("surface", ["C"] * 18)
    assert w_bare["anisotropic_rattle"] >= w_bare["in_plane_slide"]
    assert sum(w_bare.values()) == pytest.approx(1.0)


def test_go_targeting_floors_hold_after_renormalization_and_rejects_invalid_mode() -> (
    None
):
    """Post-normalization floors (>=0.48 freeze_core, >=0.46 reposition) hold on surface systems; typos raise."""
    from scgo.exceptions import SCGOValidationError
    from scgo.system_types import AdsorbateDefinition

    ads = AdsorbateDefinition(
        core_symbols=["Pt"] * 4,
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    cfg_freeze = get_adaptive_mutation_config(
        ["Pt"] * 4 + ["O", "H", "O", "H"],
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads,
        freeze_core_geometry=True,
        freeze_adsorbate_internal_geometry=False,
    )
    assert cfg_freeze["operator_weights"]["fragment_reposition"] >= 0.48 - 1e-12
    assert sum(cfg_freeze["operator_weights"].values()) == pytest.approx(1.0)

    cfg_repos = get_adaptive_mutation_config(
        ["Pt", "Pt", "Au", "Au", "O", "H"],
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=["Pt", "Pt", "Au", "Au"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        allow_adsorbate_surface_detachment=True,
        go_target_mode="adsorbate_repositioning",
    )
    assert cfg_repos["operator_weights"]["fragment_reposition"] >= 0.46 - 1e-12
    assert sum(cfg_repos["operator_weights"].values()) == pytest.approx(1.0)

    with pytest.raises(SCGOValidationError, match="go_target_mode"):
        get_adaptive_mutation_config(
            ["Pt", "Pt", "O", "H"],
            go_target_mode="adsorbate_reposition",
        )
