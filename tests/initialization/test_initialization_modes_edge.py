"""Mode-specific initialization edge cases.

Cross-mode smoke, composition, connectivity, and parameter sweeps live in
``test_initialization_modes.py``. This module keeps seed-growth, template,
GA blmin, retry, and logging behavior those parametrized tests do not cover.
"""

import logging
from collections import defaultdict

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import (
    atoms_too_close,
    closest_distances_generator,
    get_all_atom_types,
)

from scgo.database import close_data_connection
from scgo.database.helpers import setup_database
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization import (
    combine_and_grow,
    combine_seeds,
    create_initial_cluster,
    create_initial_cluster_batch,
    grow_from_seed,
    is_cluster_connected,
    random_spherical,
    validate_cluster_structure,
)
from scgo.initialization.atomic_radii import cluster_passes_ga_blmin
from scgo.initialization.geometry_helpers import (
    _get_positions_hash,
    analyze_disconnection,
    format_composition_counts_short,
    format_placement_error_message,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
    MIN_DISTANCE_FACTOR_DEFAULT,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
)
from scgo.initialization.initializers import (
    _find_smaller_candidates,
    _sample_suitable_seed,
    _SeedSamplingLogCollector,
    _try_strategies_in_order,
    compute_cell_side,
)
from scgo.initialization.templates import (
    generate_template_matches,
    generate_template_structure,
)
from scgo.utils.helpers import get_cluster_formula, get_composition_counts
from tests.constants import INITIALIZATION_MODES_SMART_FIRST
from tests.helpers import (
    DIVERSITY_TEST_SAMPLES_LARGE,
    DIVERSITY_TEST_SAMPLES_MEDIUM,
    DIVERSITY_TEST_SAMPLES_SMALL,
    DIVERSITY_THRESHOLD_DEFAULT,
    DIVERSITY_THRESHOLD_MIN,
    REPRODUCIBILITY_SEEDS,
    assert_cluster_valid,
    create_paired_rngs,
    get_structure_signature,
    validate_structure_with_diagnostics,
)


def _assert_init_mode_diversity(
    composition: list[str],
    *,
    rng,
    n_samples: int,
    threshold: float,
    **create_kwargs,
) -> None:
    signatures = []
    for _ in range(n_samples):
        atoms = create_initial_cluster(composition, rng=rng, **create_kwargs)
        assert_cluster_valid(atoms, composition)
        signatures.append(get_structure_signature(atoms))
    unique = len(set(signatures))
    ratio = unique / n_samples
    assert ratio >= threshold, (
        f"Insufficient diversity for {composition}: {unique}/{n_samples} "
        f"({ratio:.1%}) unique (expected >= {threshold:.0%})"
    )


def _write_final_seed_db(tmp_path, clusters: list[Atoms]) -> str:
    """Write final-tagged minima under ``{Formula}_searches/``; return abs glob."""
    by_formula: dict[str, list[Atoms]] = defaultdict(list)
    for atoms in clusters:
        by_formula[get_cluster_formula(list(atoms.get_chemical_symbols()))].append(
            atoms
        )

    for formula, group in by_formula.items():
        run_dir = tmp_path / f"{formula}_searches" / "run_000"
        run_dir.mkdir(parents=True, exist_ok=True)
        da = setup_database(run_dir, f"{formula}.db", group[0], initial_candidate=None)
        try:
            for i, atoms in enumerate(group):
                a = atoms.copy()
                a.info.setdefault("key_value_pairs", {})
                a.info["key_value_pairs"]["raw_score"] = -float(i + 1)
                a.info["key_value_pairs"]["final_unique_minimum"] = True
                a.info.setdefault("data", {})
                a.info["confid"] = i + 1
                da.add_unrelaxed_candidate(a, description=f"test:seed{i}")
                da.add_relaxed_step(a)
        finally:
            close_data_connection(da)

    return str(tmp_path / "**" / "*.db")


def _seed_clusters(composition: list[str], n: int, rng) -> list[Atoms]:
    out: list[Atoms] = []
    for _ in range(n):
        atoms = random_spherical(
            composition=composition,
            cell_side=compute_cell_side(composition),
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)
        out.append(atoms)
    return out


class TestSmartModeInitialization:
    """Tests for smart mode initialization."""

    def test_smart_mode_magic_number(self, rng):
        """Test smart mode with magic number (may use template)."""
        comp = ["Pt"] * 13  # Magic number
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 13

    def test_smart_mode_near_magic_number(self, rng):
        """Test smart mode near magic number."""
        comp = ["Pt"] * 14  # Near 13
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 14

    def test_smart_mode_non_magic(self, rng):
        """Test smart mode with non-magic number (uses templates from nearest magic number, seed+growth, or random)."""
        comp = ["Pt"] * 7  # Not a magic number
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 7

    @pytest.mark.slow
    def test_smart_mode_diversity(self, rng):
        """Test that smart mode generates diverse structures for various cluster sizes.

        This test verifies actual diversity (not just structure counts) by checking
        that multiple initializations produce different geometric structures.
        """
        test_cases = [
            (["Pt"] * 13, 10),  # Magic number with multiple exact matches
            (["Pt"] * 12, 8),  # Near magic number 13
            (
                ["Pt"] * 7,
                8,
            ),  # Non-magic number (uses templates from nearest magic number, seed+growth, or random)
        ]

        for comp, n_samples in test_cases:
            _assert_init_mode_diversity(
                comp,
                rng=rng,
                n_samples=n_samples,
                threshold=DIVERSITY_THRESHOLD_MIN,
                mode="smart",
                connectivity_factor=CONNECTIVITY_FACTOR,
            )

    def test_smart_mode_fallback_when_templates_fail(self, rng):
        """Test that smart mode falls back when template generation fails."""
        # Use a size that may not have templates
        comp = ["Pt"] * 3
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 3

    def test_smart_mode_composition_matching(self, rng):
        """Test that smart mode maintains exact composition."""
        comp = ["Pt", "Au"] * 6 + ["Pt"]  # 13 atoms
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert len(atoms) == 13
        symbols = atoms.get_chemical_symbols()
        # Should have both Pt and Au
        assert "Pt" in symbols
        assert "Au" in symbols
        # Count should match
        pt_count = symbols.count("Pt")
        au_count = symbols.count("Au")
        assert pt_count + au_count == 13

    def test_smart_mode_connectivity_handling(self, rng):
        """Test that smart mode handles connectivity issues gracefully."""
        comp = ["Pt"] * 12  # Near magic number
        atoms = create_initial_cluster(
            comp, mode="smart", rng=rng, connectivity_factor=CONNECTIVITY_FACTOR
        )
        # Should still produce valid structure (may fall back to seed+growth)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 12


class TestDefaultInitializationStrictness:
    """Strict tests for default initialization settings.

    These tests ensure that default initialization settings consistently produce
    diverse, valid clusters with exact compositions, connectivity, and no clashes.
    """

    @pytest.mark.slow
    def test_default_settings_diverse_clusters_single_element(self, rng):
        """Test that default settings generate diverse clusters for single-element compositions."""
        _assert_init_mode_diversity(
            ["Pt"] * 6,
            rng=rng,
            n_samples=DIVERSITY_TEST_SAMPLES_LARGE,
            threshold=DIVERSITY_THRESHOLD_DEFAULT,
        )

    def test_default_settings_diverse_clusters_bimetallic(self, rng):
        """Test that default settings generate diverse clusters for bimetallic compositions."""
        _assert_init_mode_diversity(
            ["Pt", "Au", "Pt", "Au", "Pt", "Au"],
            rng=rng,
            n_samples=DIVERSITY_TEST_SAMPLES_MEDIUM,
            threshold=DIVERSITY_THRESHOLD_DEFAULT,
        )

    def test_default_settings_all_invariants_batch(self, rng):
        """Test that default settings produce valid clusters for various compositions."""
        test_compositions = [
            ["Pt"] * 3,
            ["Pt"] * 5,
            ["Pt"] * 8,
            ["Pt", "Au", "Pt"],
            ["Pt", "Au", "Pt", "Au"],
            ["Pt", "Au", "Pd", "Pt", "Au"],
            ["Cu", "Cu", "Cu", "Cu", "Cu"],
        ]

        for comp in test_compositions:
            atoms = create_initial_cluster(comp, rng=rng)
            # Verify all invariants using helper
            assert_cluster_valid(atoms, comp, check_connectivity=len(atoms) > 1)

    @pytest.mark.slow
    def test_default_settings_large_cluster_robustness(self, rng):
        """Test that default settings handle larger clusters robustly."""
        comp = ["Pt"] * 12
        n_samples = DIVERSITY_TEST_SAMPLES_SMALL

        for i in range(n_samples):
            atoms = create_initial_cluster(comp, rng=rng)
            # Verify all invariants using helper
            try:
                assert_cluster_valid(atoms, comp)
            except AssertionError as e:
                raise AssertionError(f"Sample {i}: {e}") from e

    def test_default_settings_exact_composition_strict(self, rng):
        """Test that default settings maintain exact composition for complex cases."""
        test_cases = [
            (["Pt", "Au"], {"Pt": 1, "Au": 1}),
            (["Pt", "Pt", "Au"], {"Pt": 2, "Au": 1}),
            (["Pt", "Au", "Pt", "Au", "Pt"], {"Pt": 3, "Au": 2}),
            (["Cu", "Pt", "Au", "Cu", "Pt"], {"Cu": 2, "Pt": 2, "Au": 1}),
        ]

        for comp, expected_counts_dict in test_cases:
            atoms = create_initial_cluster(comp, rng=rng)
            actual_counts = get_composition_counts(atoms.get_chemical_symbols())
            assert dict(actual_counts) == expected_counts_dict, (
                f"Composition mismatch for {comp}: "
                f"expected {expected_counts_dict}, got {actual_counts}"
            )
            # Also verify total count
            assert len(atoms) == len(comp), (
                f"Total atom count mismatch for {comp}: "
                f"expected {len(comp)}, got {len(atoms)}"
            )

    def test_default_settings_no_clashes(self, rng):
        """Test that default settings produce no atomic clashes at the default factor."""
        comp = ["Pt"] * 7
        n_samples = DIVERSITY_TEST_SAMPLES_MEDIUM

        for i in range(n_samples):
            atoms = create_initial_cluster(comp, rng=rng)
            positions = atoms.get_positions()
            # Check all pairwise distances
            for j in range(len(positions)):
                for k in range(j + 1, len(positions)):
                    distance = np.linalg.norm(positions[j] - positions[k])
                    # Minimum distance should be reasonable (at least 0.1 Å)
                    assert distance > 0.1, (
                        f"Sample {i}: Atoms {j} and {k} too close: {distance:.6f} Å"
                    )
            # Also verify with validation function
            is_valid, msg = validate_cluster_structure(
                atoms,
                min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
                connectivity_factor=CONNECTIVITY_FACTOR,
                check_clashes=True,
                check_connectivity=True,
            )
            assert is_valid is True, f"Sample {i}: Validation failed: {msg}"

    def test_default_settings_connectivity_strict(self, rng):
        """Test that default settings ensure connectivity with strict factor."""
        comp = ["Pt"] * 9
        n_samples = 15

        for i in range(n_samples):
            atoms = create_initial_cluster(comp, rng=rng)
            # Verify connectivity with default factor
            assert is_cluster_connected(
                atoms, connectivity_factor=CONNECTIVITY_FACTOR
            ), (
                f"Sample {i}: Cluster not connected with connectivity_factor={CONNECTIVITY_FACTOR}"
            )
            # Verify with validation function
            is_valid, msg = validate_cluster_structure(
                atoms,
                min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
                connectivity_factor=CONNECTIVITY_FACTOR,
                check_clashes=True,
                check_connectivity=True,
            )
            assert is_valid is True, (
                f"Sample {i}: Connectivity validation failed: {msg}"
            )


class TestSingleConnectivityFactor:
    """Tests to verify only connectivity factor 1.2 is used (no CONNECTIVITY_FACTOR_GROWTH)."""

    def test_connectivity_factor_growth_removed(self):
        """Test that CONNECTIVITY_FACTOR_GROWTH has been removed from config."""
        # Try to import - should fail since it's been removed
        import scgo.initialization.initialization_config as config

        # Verify it's not in the module
        assert not hasattr(config, "CONNECTIVITY_FACTOR_GROWTH"), (
            "CONNECTIVITY_FACTOR_GROWTH should have been removed"
        )
        # Verify CONNECTIVITY_FACTOR exists
        assert hasattr(config, "CONNECTIVITY_FACTOR")
        assert pytest.approx(1.2) == config.CONNECTIVITY_FACTOR

    @pytest.mark.parametrize("mode", ["random_spherical", "template", "seed+growth"])
    def test_connectivity_factor_consistency_all_modes(self, mode, rng):
        """Test that all modes use connectivity_factor consistently."""
        # Use appropriate composition size for each mode
        composition = ["Pt"] * 13 if mode == "template" else ["Pt"] * 10

        atoms = create_initial_cluster(
            composition,
            mode=mode,
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        if atoms is not None:
            # Should be connected with the same factor
            assert (
                is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)
                is True
            )
            # Validation should pass with the same factor
            is_valid, _ = validate_cluster_structure(
                atoms,
                min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
                connectivity_factor=CONNECTIVITY_FACTOR,
            )
            assert is_valid is True


class TestEdgeCases:
    """Tests for edge cases in smart initialization."""

    def test_two_atoms(self, rng):
        """Test two atom cluster."""
        composition = ["Pt", "Au"]
        atoms = create_initial_cluster(composition, mode="smart", rng=rng)
        assert len(atoms) == 2
        assert get_composition_counts(
            atoms.get_chemical_symbols()
        ) == get_composition_counts(composition)

    def test_multi_element_exact_counts_large(self, rng):
        """Test exact composition counts for large multi-element cluster."""
        pattern = ["Pt", "Au", "Pd"] * 10  # 30 atoms: 10 each
        atoms = create_initial_cluster(pattern, mode="smart", rng=rng)

        expected_counts = get_composition_counts(pattern)
        actual_counts = get_composition_counts(atoms.get_chemical_symbols())
        assert actual_counts == expected_counts


class TestDisconnectionPrevention:
    """Tests to verify disconnection prevention during atom removal."""

    def test_template_removal_preserves_connectivity(self, rng):
        """Test that template atom removal doesn't disconnect cluster."""
        # Remove atoms from 13-atom template to get smaller size
        target_composition = ["Pt"] * 10
        atoms = create_initial_cluster(target_composition, mode="template", rng=rng)
        if atoms is not None:
            assert (
                is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)
                is True
            )

            # Verify no clashes
            is_valid, _ = validate_cluster_structure(
                atoms,
                min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
                connectivity_factor=CONNECTIVITY_FACTOR,
            )
            assert is_valid is True

    def test_seed_combination_maintains_connectivity(self, rng):
        """Test that seed combination maintains connectivity."""
        composition = ["Pt"] * 20
        atoms = create_initial_cluster(composition, mode="seed+growth", rng=rng)
        if atoms is not None:
            assert (
                is_cluster_connected(atoms, connectivity_factor=CONNECTIVITY_FACTOR)
                is True
            )


class TestNoClashes:
    """Tests to verify no atomic clashes in generated structures."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES_SMART_FIRST)
    def test_all_modes_no_clashes(self, mode, rng):
        """Test that all modes produce structures without clashes."""
        composition = ["Pt", "Au"] * 5

        atoms = create_initial_cluster(composition, mode=mode, rng=rng)
        if atoms is not None:
            is_valid, error_msg = validate_cluster_structure(
                atoms,
                min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
                connectivity_factor=CONNECTIVITY_FACTOR,
                check_clashes=True,
                check_connectivity=True,
            )
            assert is_valid is True, (
                f"Mode {mode} produced invalid structure: {error_msg}"
            )


class TestRandomSphericalInitialization:
    """Tests for random spherical cluster initialization.

    Note: Basic smoke tests (empty, single atom, two atoms) have been consolidated
    into parametrized tests in test_initialization_modes.py to reduce redundancy.
    This class now focuses on mode-specific edge cases and stress tests.
    """

    def test_random_spherical_count_and_bounds(self, rng):
        """Test random spherical produces correct number of atoms in bounds and satisfies invariants."""
        comp = ["Pt"] * 5
        side = 30.0
        atoms = random_spherical(
            comp,
            placement_radius_scaling=1.2,
            cell_side=side,
            rng=rng,
        )
        # Verify atom count
        assert len(atoms) == len(comp)
        # Verify all invariants using helper
        assert_cluster_valid(atoms, comp)
        # cell is cubic and set
        c = atoms.get_cell()
        assert np.allclose(c[0, 0], side)
        assert np.allclose(c[1, 1], side)
        assert np.allclose(c[2, 2], side)
        # Cluster COM should lie near the cell center for cubic placement.
        com = atoms.get_center_of_mass()
        half = side / 2.0
        assert np.allclose(com, [half, half, half], atol=0.5)

    def test_random_spherical_placement_failure(self, rng):
        """Test that placement failure raises appropriate error."""
        # Try to place many atoms in a very small space, should result in a ValueError.
        comp = ["H"] * 20  # Many small atoms
        side = 5.0  # Very small cell
        with pytest.raises(SCGOValidationError, match="place all"):
            random_spherical(
                comp, placement_radius_scaling=0.1, cell_side=side, rng=rng
            )


class TestBoundaryValues:
    """Tests for boundary value parameters."""

    def test_very_small_placement_radius(self, rng):
        """Very small placement_radius_scaling is accepted and yields a valid 2-atom cluster."""
        atoms = random_spherical(
            ["Pt", "Pt"], cell_side=20.0, placement_radius_scaling=0.01, rng=rng
        )
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 2
        assert np.all(np.isfinite(atoms.get_positions()))
        assert is_cluster_connected(atoms)

    def test_very_large_placement_radius(self, rng):
        """Very large placement_radius_scaling is accepted and yields a valid 2-atom cluster."""
        atoms = random_spherical(
            ["Pt", "Pt"], cell_side=20.0, placement_radius_scaling=100.0, rng=rng
        )
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 2
        assert np.all(np.isfinite(atoms.get_positions()))

    def test_min_distance_factor_zero(self, rng):
        """Test with min_distance_factor = 0."""
        atoms = random_spherical(
            ["Pt", "Pt"],
            cell_side=20.0,
            min_distance_factor=0.0,
            blmin_ratio=None,
            rng=rng,
        )
        # Should work (allows overlap)
        assert len(atoms) == 2

    def test_min_distance_factor_very_large(self, rng):
        """A very large min_distance_factor violates the GA steric floor and must be rejected."""
        with pytest.raises((ValueError, SCGOValidationError)):
            random_spherical(
                ["Pt", "Pt"], cell_side=10.0, min_distance_factor=10.0, rng=rng
            )

    def test_connectivity_factor_very_small(self, rng):
        """A connectivity_factor below the GA steric floor must be rejected."""
        VERY_STRICT_FACTOR = 0.1  # Very strict for testing boundary conditions
        with pytest.raises((ValueError, SCGOValidationError)):
            random_spherical(
                ["Pt", "Pt"],
                cell_side=20.0,
                connectivity_factor=VERY_STRICT_FACTOR,
                rng=rng,
            )

    def test_connectivity_factor_very_large(self, rng):
        """Test with very large connectivity_factor."""
        VERY_LARGE_FACTOR = 100.0  # Very large for testing boundary conditions
        atoms = random_spherical(
            ["Pt", "Pt"], cell_side=20.0, connectivity_factor=VERY_LARGE_FACTOR, rng=rng
        )
        # Should always work
        assert len(atoms) == 2


class TestGaBlminCompatibility:
    """random_spherical outputs must satisfy GA operator steric floors."""

    def test_pt55_prototypical_seed_satisfies_ga_blmin(self, rng) -> None:
        composition = ["Pt"] * 55
        atoms = random_spherical(
            composition,
            cell_side=30.0,
            rng=rng,
        )
        assert cluster_passes_ga_blmin(atoms, BLMIN_RATIO_DEFAULT)
        blmin = closest_distances_generator(
            get_all_atom_types(atoms, range(len(atoms))),
            ratio_of_covalent_radii=BLMIN_RATIO_DEFAULT,
        )
        assert not atoms_too_close(atoms, blmin, use_tags=False)


class TestRetryDiversity:
    """Tests for retry logic diversity."""

    def test_retry_logic_maintains_diversity(self, rng):
        """Verify that retry attempts produce diverse structures."""
        # Test random_spherical which uses retry logic
        comp = ["Pt"] * 8
        structures = []

        # Stress test: generate multiple clusters to verify diversity
        for _ in range(10):
            atoms = random_spherical(
                comp,
                placement_radius_scaling=1.2,
                cell_side=20.0,
                rng=rng,
            )
            structures.append(atoms)

        signatures = [get_structure_signature(s, precision=4) for s in structures]
        unique = set(signatures)
        # Should have diversity
        assert len(unique) >= 3, "Retry logic should maintain diversity"

    def test_connectivity_retries_diverse(self, rng):
        """Verify connectivity retries don't always produce identical structures."""
        comp = ["Pt"] * 6
        structures = []

        # Stress test: generate multiple clusters to verify diversity
        for _ in range(8):
            atoms = random_spherical(
                comp,
                placement_radius_scaling=1.2,
                cell_side=20.0,
                rng=rng,
            )
            structures.append(atoms)

        signatures = [get_structure_signature(s, precision=4) for s in structures]
        unique = set(signatures)
        # Should have diversity
        assert len(unique) >= 2, "Connectivity retries should maintain diversity"


# Reliability tests have been consolidated into TestReliabilityAllModes in test_init_common.py
# Large cluster connectivity tests have been consolidated into TestLargeClusterConnectivityAllModes in test_init_common.py


class TestRandomSphericalStressAndPerformance:
    """Stress and performance tests for random_spherical mode."""

    def test_retry_exhaustion_error_message(self, rng):
        """Test that retry exhaustion provides helpful error message."""
        # Try to place many atoms in very small space
        comp = ["H"] * 50  # Many small atoms
        with pytest.raises(SCGOValidationError) as exc_info:
            random_spherical(
                comp, cell_side=5.0, placement_radius_scaling=0.01, rng=rng
            )
        # Error message should include suggestions
        error_msg = str(exc_info.value)
        assert "placement_radius_scaling" in error_msg or "cell_side" in error_msg

    def test_connectivity_retry_exhaustion(self, rng):
        """Test connectivity retry exhaustion."""
        # Use very strict connectivity that might cause failures
        STRICT_FACTOR = 0.5  # Very strict for testing retry exhaustion
        comp = ["Pt"] * 10
        try:
            atoms = random_spherical(
                comp,
                cell_side=10.0,
                placement_radius_scaling=0.5,
                connectivity_factor=STRICT_FACTOR,
                rng=rng,
            )
            # If it succeeds, should be valid
            if atoms is not None:
                assert is_cluster_connected(atoms, connectivity_factor=STRICT_FACTOR)
        except (ValueError, SCGOValidationError) as e:
            # Error should mention connectivity, clashes, or validation failure
            # (strict parameters can cause either type of failure)
            error_msg = str(e).lower()
            assert (
                "connectivity" in error_msg
                or "connected" in error_msg
                or "clash" in error_msg
                or "validation failed" in error_msg
            )


class TestSeedGrowthInitialization:
    """Tests for seed+growth initialization mode."""

    def test_grow_from_seed_preserves_composition(self, rng):
        """Test that grow_from_seed preserves target composition."""
        # seed: one Pt and one Au at reasonable separation
        seed = Atoms(["Pt", "Au"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])

        # target composition: add one Pt (total: 2 Pt, 3 Au, 1 Pd)
        target_comp = ["Pt", "Pt", "Au", "Au", "Au", "Pd"]

        placement_radius_scaling = 0.9
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        out = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=placement_radius_scaling,
            cell_side=cell_side,
            rng=rng,
        )

        assert out is not None, "grow_from_seed returned None"
        assert_cluster_valid(out, target_comp)

    def test_grow_from_seed_no_additional_needed(self, rng):
        """Test grow_from_seed when no additional atoms are needed."""
        seed = Atoms(["Pt", "Au"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
        target = ["Pt", "Au"]
        side = compute_cell_side(target, vacuum=8.0)
        out = grow_from_seed(
            seed_atoms=seed,
            target_composition=target,
            placement_radius_scaling=0.9,
            cell_side=side,
            rng=rng,
        )
        assert out is not None
        assert_cluster_valid(out, target)

    def test_grow_from_seed_empty_seed(self, rng):
        """Test grow_from_seed with empty seed behaves like random_spherical."""
        # Should behave like random_spherical if seed is empty
        seed = Atoms()
        target_comp = ["Pt", "Pt"]
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        out = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=cell_side,
            rng=rng,
        )
        assert out is not None
        assert_cluster_valid(out, target_comp)

    def test_grow_from_seed_empty_target_composition(self, rng):
        """Test grow_from_seed with empty target returns seed."""
        # Should return the seed if target is empty
        seed = Atoms("Pt", positions=[[0, 0, 0]])
        target_comp = []
        cell_side = compute_cell_side(seed.get_chemical_symbols(), vacuum=8.0)

        out = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=cell_side,
            rng=rng,
        )
        assert out is not None
        assert len(out) == len(seed)
        assert get_composition_counts(
            out.get_chemical_symbols()
        ) == get_composition_counts(seed.get_chemical_symbols())

    def test_grow_from_seed_failure_to_grow(self, rng):
        """Test grow_from_seed failure when constraints are too tight."""
        # Try to grow in a very constrained space, should fail to add all atoms
        seed = Atoms("Pt", positions=[[0, 0, 0]])
        target_comp = ["Pt"] * 5  # Try to add 4 more Pt atoms
        cell_side = compute_cell_side(target_comp, vacuum=1.0)  # Very small vacuum

        out = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=0.1,  # Very small scaling
            cell_side=cell_side,
            rng=rng,
        )
        assert out is None or len(out) < len(
            target_comp,
        )  # Should fail to add all or return None

    def test_grow_from_seed_connectivity(self, rng):
        """Test that grow_from_seed produces connected clusters."""
        # Create a connected seed
        seed = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        target_comp = ["Pt", "Pt", "Au", "Au"]
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        result = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=cell_side,
            connectivity_factor=CONNECTIVITY_FACTOR,  # Use default value
            rng=rng,
        )

        assert result is not None
        assert_cluster_valid(result, target_comp)

    def test_grow_from_seed_connected_under_growth_threshold(self, rng):
        """Regression: grown clusters should be connected under growth connectivity factor.

        This test ensures that the incremental growth algorithm places each new atom
        close enough to at least one existing atom so that the final cluster is
        connected when evaluated with the connectivity factor.
        """
        from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR

        # Start from a small but connected metallic seed
        seed = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.2, 0]])
        target_comp = ["Pt"] * 10  # Grow to a modestly larger Pt cluster
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        result = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=cell_side,
            rng=rng,
        )

        assert result is not None
        assert len(result) == len(target_comp)
        assert get_composition_counts(
            result.get_chemical_symbols()
        ) == get_composition_counts(target_comp)
        assert is_cluster_connected(result, connectivity_factor=CONNECTIVITY_FACTOR)

        assert_cluster_valid(
            result,
            target_comp,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )


class TestThresholdRelaxationLegitimacy:
    """Tests verifying threshold relaxation only occurs when needed."""

    def test_relaxation_produces_valid_clusters(self, rng):
        """Verify that when relaxation occurs, it produces valid clusters."""
        # Test with parameters that may trigger relaxation
        comp = ["Pt"] * 15
        # Use parameters that might need relaxation but should still produce valid clusters
        atoms = create_initial_cluster(
            comp,
            rng=rng,
            placement_radius_scaling=1.0,
            min_distance_factor=0.4,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert len(atoms) == len(comp)
        assert is_cluster_connected(atoms)
        # Verify no clashes
        is_valid, msg = validate_cluster_structure(
            atoms,
            min_distance_factor=0.4,
            connectivity_factor=CONNECTIVITY_FACTOR,
            check_clashes=True,
            check_connectivity=True,
        )
        assert is_valid is True, f"Relaxation should produce valid clusters: {msg}"

    def test_relaxation_bounds_safe(self, rng):
        """Verify relaxation doesn't go below safe thresholds."""
        # Test with various min_distance_factor values
        comp = ["Pt"] * 10
        for min_dist in [0.3, 0.4, 0.5]:
            atoms = create_initial_cluster(
                comp,
                rng=rng,
                min_distance_factor=min_dist,
                connectivity_factor=CONNECTIVITY_FACTOR,
            )

            assert len(atoms) == len(comp)
            # Verify no clashes even with relaxed parameters
            is_valid, msg = validate_cluster_structure(
                atoms,
                min_distance_factor=min_dist,
                connectivity_factor=CONNECTIVITY_FACTOR,
                check_clashes=True,
                check_connectivity=True,
            )
            assert is_valid is True, f"Relaxation bounds should be safe: {msg}"


class TestLargeClusterConnectivitySeedGrowth:
    """Stringent tests for seed+growth mode with 50-60 atom clusters.

    Note: Basic connectivity tests for single/bimetallic compositions
    have been consolidated into TestLargeClusterConnectivityAllModes in test_init_common.py.
    This class now only contains unique seed growth tests (combine_and_grow) and batch/reproducibility tests.
    """

    @pytest.mark.parametrize("n_atoms", [50, 52, 55, 58, 60])
    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS)
    def test_combine_and_grow_connectivity_single_element(self, n_atoms, seed):
        """Test that combine_and_grow produces connected clusters from multiple seeds."""
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * n_atoms

        # Create multiple smaller seeds
        seed_sizes = [8, 10, 12]
        seeds = []
        for size in seed_sizes:
            seed_comp = ["Pt"] * size
            seed_cell_side = compute_cell_side(seed_comp)
            seed_atoms = random_spherical(
                composition=seed_comp,
                cell_side=seed_cell_side,
                rng=rng,
                connectivity_factor=CONNECTIVITY_FACTOR,
            )
            assert is_cluster_connected(
                seed_atoms, connectivity_factor=CONNECTIVITY_FACTOR
            ), f"Seed of size {size} is not connected"
            seeds.append(seed_atoms)

        # seed_sizes sum to 30; n_atoms is always >= 50 so growth is required.
        assert sum(len(s) for s in seeds) < n_atoms

        target_comp = comp
        cell_side = compute_cell_side(target_comp)
        atoms = combine_and_grow(
            seeds=seeds,
            target_composition=target_comp,
            cell_side=cell_side,
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert atoms is not None, (
            f"combine_and_grow returned None for n_atoms={n_atoms}, seed={seed}"
        )

        # Verify composition & geometry using centralized helper (connectivity checked separately below)
        assert_cluster_valid(atoms, comp, check_connectivity=False)

        # Stringent connectivity check
        is_connected = is_cluster_connected(
            atoms, connectivity_factor=CONNECTIVITY_FACTOR
        )
        if not is_connected:
            (
                suggested_factor,
                analysis_msg,
            ) = analyze_disconnection(atoms, CONNECTIVITY_FACTOR)
            pytest.fail(
                f"Combine and grow produced disconnected cluster "
                f"(n_atoms={n_atoms}, seed={seed}, seed_sizes={seed_sizes}). "
                f"Connectivity factor: {CONNECTIVITY_FACTOR}. "
                f"Analysis: {analysis_msg}. "
                f"Suggested factor: {suggested_factor:.2f}."
            )


class TestSeedGrowthReliability:
    """Tests for grow_from_seed reliability."""

    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS)
    @pytest.mark.parametrize("growth_amount", [2, 4, 6])
    def test_grow_from_small_seed(self, seed, growth_amount):
        """Test growth from a small connected seed."""
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)

        # Create a small connected seed
        seed_atoms = Atoms(
            "Pt3",
            positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]],
        )
        seed_atoms.set_cell([20, 20, 20])
        seed_atoms.center()

        target_n = len(seed_atoms) + growth_amount
        target_comp = ["Pt"] * target_n
        cell_side = compute_cell_side(target_comp)

        result = grow_from_seed(
            seed_atoms=seed_atoms,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=cell_side,
            rng=rng,
        )

        assert result is not None, f"grow_from_seed returned None for seed={seed}"
        assert_cluster_valid(result, target_comp)

        validate_structure_with_diagnostics(
            result, context=f"seed={seed}, growth_amount={growth_amount}"
        )

    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:5])
    def test_grow_mixed_composition(self, seed):
        """Test growth with mixed composition."""
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)

        # Create a small PtAu seed
        seed_atoms = Atoms(
            "PtAu",
            positions=[[0, 0, 0], [2.6, 0, 0]],  # Pt-Au typical distance
        )
        seed_atoms.set_cell([20, 20, 20])
        seed_atoms.center()

        target_comp = ["Pt", "Au", "Pt", "Au", "Pt"]  # 5 atoms
        cell_side = compute_cell_side(target_comp)

        result = grow_from_seed(
            seed_atoms=seed_atoms,
            target_composition=target_comp,
            placement_radius_scaling=1.0,
            cell_side=cell_side,
            rng=rng,
        )

        assert result is not None
        assert_cluster_valid(result, target_comp)

        validate_structure_with_diagnostics(
            result, context=f"seed={seed}, mixed composition PtAu"
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:3])
    @pytest.mark.parametrize("target_size", [20, 30, 40])
    def test_grow_to_larger_sizes(self, seed, target_size):
        """Test growth to larger target sizes (slow)."""
        LARGE_CLUSTER_FACTOR = 2.0  # More lenient for large clusters (20+ atoms)
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)

        # Create a tetrahedron seed
        seed_atoms = Atoms(
            "Pt4",
            positions=[
                [0, 0, 0],
                [2.5, 0, 0],
                [1.25, 2.165, 0],
                [1.25, 0.721, 2.357],
            ],
        )
        seed_atoms.set_cell([30, 30, 30])
        seed_atoms.center()

        target_comp = ["Pt"] * target_size
        cell_side = compute_cell_side(target_comp)

        result = grow_from_seed(
            seed_atoms=seed_atoms,
            target_composition=target_comp,
            placement_radius_scaling=1.2,
            cell_side=cell_side,
            rng=rng,
            min_distance_factor=0.4,
            connectivity_factor=LARGE_CLUSTER_FACTOR,
        )

        assert result is not None
        assert len(result) == target_size

        validate_structure_with_diagnostics(
            result,
            min_distance_factor=0.4,
            connectivity_factor=LARGE_CLUSTER_FACTOR,
            context=f"seed={seed}, target_size={target_size}",
        )


class TestRefactoredSeedGrowth:
    """Tests for refactored seed growth functions."""

    def test_filter_candidates_by_geometry(self):
        """Test geometry filtering helper function."""
        from scgo.initialization.initializers import _filter_candidates_by_geometry

        # Create test candidates - use 3D structures that should pass filter
        # Planar structure (may or may not pass depending on classification)
        planar = Atoms("Pt3", positions=[[0, 0, 0], [1, 0, 0], [0.5, 0.866, 0]])
        # 3D structure (should definitely pass)
        three_d = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [1, 0, 0], [0.5, 0.866, 0], [0.5, 0.289, 0.816]],
        )

        candidates = {
            "Pt3": [(-10.0, planar)],
            "Pt4": [(-15.0, three_d)],
        }

        filtered = _filter_candidates_by_geometry(candidates)
        # At least the 3D structure should be in filtered results
        assert "Pt4" in filtered
        # Pt3 may or may not be included depending on geometry classification
        assert len(filtered) > 0

    def test_seed_sampling_strategies(self, rng):
        """Test seed sampling strategy selection."""
        from scgo.initialization.initializers import _sample_seed_with_strategy

        # Create test candidates with same composition (required for Boltzmann sampling)
        # Sorted by energy (lowest first)
        candidates = [
            (-15.0, Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])),
            (-10.0, Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])),
            (-5.0, Atoms("Pt3", positions=[[0, 0, 0], [3.0, 0, 0], [1.5, 2.5, 0]])),
        ]

        # Test each strategy
        for strategy in range(5):
            result = _sample_seed_with_strategy(candidates, strategy, rng)
            assert result is not None
            energy, atoms = result
            assert isinstance(energy, float)
            assert isinstance(atoms, Atoms)
            assert len(atoms) == 3  # All candidates are Pt3
            # Verify result is from candidates
            assert any(
                abs(e - energy) < 1e-6 and len(a) == len(atoms) for e, a in candidates
            )

        with pytest.raises(SCGOValidationError, match="Invalid seed sampling strategy"):
            _sample_seed_with_strategy(candidates, 99, rng)


class TestSeedGrowthDiversity:
    """Seed+growth diversity from constructed final-tagged seeds (not CWD leftovers)."""

    @pytest.mark.slow
    def test_seed_growth_diversity_with_available_seeds(self, rng, tmp_path):
        db_glob = _write_final_seed_db(
            tmp_path,
            _seed_clusters(["Pt"] * 3, 4, rng) + _seed_clusters(["Pt"] * 5, 4, rng),
        )
        comp = ["Pt"] * 8
        assert _find_smaller_candidates(comp, db_glob)
        _assert_init_mode_diversity(
            comp,
            rng=rng,
            n_samples=DIVERSITY_TEST_SAMPLES_MEDIUM,
            threshold=DIVERSITY_THRESHOLD_DEFAULT,
            mode="seed+growth",
            previous_search_glob=db_glob,
        )

    @pytest.mark.slow
    def test_seed_growth_diversity_bimetallic_with_seeds(self, rng, tmp_path):
        db_glob = _write_final_seed_db(
            tmp_path, _seed_clusters(["Pt", "Au", "Pt", "Au"], 6, rng)
        )
        comp = ["Pt", "Au"] * 4
        assert _find_smaller_candidates(comp, db_glob)
        _assert_init_mode_diversity(
            comp,
            rng=rng,
            n_samples=DIVERSITY_TEST_SAMPLES_MEDIUM,
            threshold=DIVERSITY_THRESHOLD_DEFAULT,
            mode="seed+growth",
            previous_search_glob=db_glob,
        )


class TestSeedGrowthFallbackChain:
    """Regression tests for coherent seed+growth fallback behaviour."""

    def test_partial_combo_does_not_call_combine_and_grow(self, monkeypatch, rng):
        """If any formula in a combo fails sampling, discard the whole attempt."""
        from scgo.initialization import initializers as init_mod

        seed_a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        seed_b = Atoms(
            "Pt3", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.2, 0.0]]
        )
        candidates_by_formula = {
            "Pt2": [(0.0, seed_a)],
            "Pt3": [(0.0, seed_b)],
        }
        valid_combinations = [("Pt2", "Pt3")]
        call_sizes: list[int] = []

        def fake_sample(
            candidates,
            _strategy,
            _tried_positions,
            _existing_geometries,
            _rng,
            _max_attempts=10,
        ):
            # First formula succeeds; second fails → previously caused a partial combine.
            if len(candidates) == 1 and len(candidates[0][1]) == 2:
                return seed_a.copy(), None
            return None, "forced failure"

        def fake_combine_and_grow(*, seeds, **kwargs):
            call_sizes.append(len(seeds))
            return None

        random_calls = {"n": 0}

        def fake_grow_from_random_seed(**kwargs):
            random_calls["n"] += 1
            return Atoms("Pt5", positions=[[i * 2.5, 0.0, 0.0] for i in range(5)])

        monkeypatch.setattr(init_mod, "_sample_suitable_seed", fake_sample)
        monkeypatch.setattr(init_mod, "combine_and_grow", fake_combine_and_grow)
        monkeypatch.setattr(
            init_mod, "_grow_from_random_seed", fake_grow_from_random_seed
        )

        out = init_mod._try_seed_growth(
            composition=["Pt"] * 5,
            cell_side=20.0,
            rng=rng,
            placement_radius_scaling=1.2,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
            candidates_by_formula=candidates_by_formula,
            valid_combinations=valid_combinations,
        )

        assert call_sizes == []
        assert random_calls["n"] == 1
        assert out is not None
        assert len(out) == 5

    def test_db_combo_exhaustion_tries_random_seed_growth(
        self, monkeypatch, rng, caplog
    ):
        """When DB combos exist but all fail, still attempt random-seed growth."""
        import logging

        from scgo.initialization import initializers as init_mod

        seed = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        candidates_by_formula = {"Pt2": [(0.0, seed)]}
        valid_combinations = [("Pt2",)]

        monkeypatch.setattr(
            init_mod,
            "_sample_suitable_seed",
            lambda *args, **kwargs: (seed.copy(), None),
        )
        monkeypatch.setattr(init_mod, "combine_and_grow", lambda **kwargs: None)

        random_calls = {"n": 0}

        def fake_grow_from_random_seed(**kwargs):
            random_calls["n"] += 1
            return Atoms("Pt5", positions=[[i * 2.5, 0.0, 0.0] for i in range(5)])

        monkeypatch.setattr(
            init_mod, "_grow_from_random_seed", fake_grow_from_random_seed
        )

        caplog.set_level(logging.INFO, logger="scgo.initialization.initializers")
        out = init_mod._try_seed_growth(
            composition=["Pt"] * 5,
            cell_side=20.0,
            rng=rng,
            placement_radius_scaling=1.2,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
            candidates_by_formula=candidates_by_formula,
            valid_combinations=valid_combinations,
        )

        assert random_calls["n"] == 1
        assert out is not None
        assert "DB combinations exhausted; trying random-seed growth" in caplog.text


class TestTemplateModeInitialization:
    """Tests for template mode initialization."""

    def test_template_mode_icosahedron(self, rng):
        """Test template mode with icosahedral magic number."""
        comp = ["Pt"] * 13
        atoms = create_initial_cluster(comp, mode="template", rng=rng)
        assert len(atoms) == 13
        assert_cluster_valid(atoms, comp)

    def test_template_mode_decahedron(self, rng):
        """Test template mode with decahedral size."""
        comp = ["Pt"] * 23
        atoms = create_initial_cluster(
            comp,
            mode="template",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
            placement_radius_scaling=1.3,
        )
        assert len(atoms) == 23
        assert_cluster_valid(atoms, comp)

    def test_template_mode_near_magic(self, rng):
        """Test template mode near magic number (adds/removes atoms)."""
        comp = ["Pt"] * 20  # Near 13 or 23
        atoms = create_initial_cluster(
            comp,
            mode="template",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
            placement_radius_scaling=1.3,
        )
        assert len(atoms) == 20
        assert_cluster_valid(atoms, comp)

    def test_template_mode_fallback(self, rng):
        """Test template mode fallback when generation fails."""
        # Very small size that may not have template
        comp = ["Pt"] * 2
        atoms = create_initial_cluster(comp, mode="template", rng=rng)
        # Should fall back to random_spherical and still be valid
        assert len(atoms) == 2
        assert_cluster_valid(atoms, comp)

    def test_template_mode_multi_element(self, rng):
        """Test template mode with multiple elements."""
        comp = ["Pt", "Au"] * 6 + ["Pt"]  # 13 atoms total
        atoms = create_initial_cluster(comp, mode="template", rng=rng)
        assert len(atoms) == 13
        assert_cluster_valid(atoms, comp)
        symbols = atoms.get_chemical_symbols()
        assert "Pt" in symbols
        assert "Au" in symbols


class TestTemplateRemovalSafety:
    """Tests for template generation with atom removal.

    These tests verify that template generation either produces valid
    connected structures or cleanly returns None (without producing
    disconnected clusters).
    """

    # Sizes just below magic numbers where removal is needed
    NEAR_MAGIC_SIZES = [
        (12, 13),  # 12 atoms from 13-atom icosahedron
        (11, 13),  # 11 atoms from 13-atom icosahedron
        (52, 55),  # 52 atoms from 55-atom icosahedron
        (50, 55),  # 50 atoms from 55-atom icosahedron
    ]

    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:5])
    @pytest.mark.parametrize(
        "target_n,magic_n", NEAR_MAGIC_SIZES[:2]
    )  # Just the smaller ones
    def test_near_match_templates_valid_or_none(self, seed, target_n, magic_n):
        """Test that near-match templates are either valid or cleanly skipped.

        When generating templates that require atom removal, the result should
        either be a valid connected structure or None (if removal would disconnect).
        """
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * target_n
        cell_side = compute_cell_side(comp)

        templates = generate_template_matches(
            composition=comp,
            n_atoms=target_n,
            rng=rng,
            cell_side=cell_side,
            include_exact=False,
            include_near=True,
        )

        # Each returned template must be valid
        for template in templates:
            assert len(template) == target_n, (
                f"Template has wrong size: {len(template)} != {target_n}"
            )

            validate_structure_with_diagnostics(
                template,
                context=f"seed={seed}, target_n={target_n}, magic_n={magic_n}",
            )

    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:5])
    @pytest.mark.parametrize(
        "template_type", ["icosahedron", "decahedron", "octahedron"]
    )
    def test_template_structure_valid_or_none(self, seed, template_type):
        """Test that generate_template_structure returns valid or None."""
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)
        n_atoms = 10  # Not a magic number, requires adjustment
        comp = ["Pt"] * n_atoms

        result = generate_template_structure(
            composition=comp,
            n_atoms=n_atoms,
            template_type=template_type,
            rng=rng,
        )

        if result is not None:
            assert len(result) == n_atoms
            validate_structure_with_diagnostics(
                result,
                context=f"seed={seed}, template_type={template_type}, n_atoms={n_atoms}",
            )

    @pytest.mark.slow
    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:2])
    @pytest.mark.parametrize("target_n,magic_n", NEAR_MAGIC_SIZES)
    def test_near_match_templates_larger_sizes(self, seed, target_n, magic_n):
        """Test near-match templates with larger sizes (slow)."""
        LARGE_CLUSTER_FACTOR = 2.0  # More lenient for larger structures
        # Manual RNG creation needed for parametrized test with specific seeds
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * target_n
        cell_side = compute_cell_side(comp)

        templates = generate_template_matches(
            composition=comp,
            n_atoms=target_n,
            rng=rng,
            cell_side=cell_side,
            connectivity_factor=LARGE_CLUSTER_FACTOR,
            include_exact=False,
            include_near=True,
        )

        for template in templates:
            assert len(template) == target_n
            validate_structure_with_diagnostics(
                template,
                connectivity_factor=LARGE_CLUSTER_FACTOR,
                context=f"seed={seed}, target_n={target_n}",
            )


class TestConvexHullPlacementReliability:
    """Tests verifying convex hull placement works reliably for normal cases."""

    def test_convex_hull_placement_always_works(self, rng):
        """Verify convex hull placement works reliably for normal cases (no fallbacks needed)."""
        # Test seed+growth which uses convex hull placement
        seed = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.2, 0]])
        target_comp = ["Pt"] * 10
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        # Should work with default parameters - convex hull placement should be reliable
        result = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=cell_side,
            rng=rng,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert result is not None, "Convex hull placement should work for normal cases"
        assert len(result) == len(target_comp)
        assert get_composition_counts(
            result.get_chemical_symbols()
        ) == get_composition_counts(target_comp)
        assert is_cluster_connected(result, connectivity_factor=CONNECTIVITY_FACTOR)

    def test_seed_growth_convex_hull_reliable(self, rng):
        """Verify seed+growth convex hull placement works reliably for normal cases."""
        # Test various sizes that should work with convex hull placement
        seed = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        sizes = [5, 8, 12, 15]

        for size in sizes:
            target_comp = ["Pt"] * size
            cell_side = compute_cell_side(target_comp, vacuum=8.0)

            result = grow_from_seed(
                seed_atoms=seed,
                target_composition=target_comp,
                placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
                cell_side=cell_side,
                rng=rng,
            )

            assert result is not None, (
                f"Seed+growth convex hull placement should work for {size} atoms"
            )
            assert len(result) == size
            assert is_cluster_connected(result)

    def test_seed_combination_convex_hull_reliable(self, rng):
        """Verify seed combination convex hull placement works reliably."""
        seed1 = Atoms("Pt", positions=[[0, 0, 0]])
        seed2 = Atoms("Au", positions=[[0, 0, 0]])

        # Should work with default parameters
        combined = combine_seeds(
            seeds=[seed1, seed2],
            cell_side=10.0,
            separation_scaling=1.0,
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert combined is not None, "Seed combination should work reliably"
        assert len(combined) == 2
        assert get_composition_counts(
            combined.get_chemical_symbols()
        ) == get_composition_counts(["Pt", "Au"])

    def test_default_parameters_sufficient_convex_hull(self, rng):
        """Verify default parameters work for convex hull placement (shouldn't need relaxation)."""
        seed = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.2, 0]])
        target_comp = ["Pt"] * 8
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        # Use default parameters - should work without relaxation
        result = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=cell_side,
            rng=rng,
            min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )

        assert result is not None, (
            "Default parameters should be sufficient for convex hull placement"
        )
        assert len(result) == len(target_comp)
        assert is_cluster_connected(result)

    def test_large_clusters_convex_hull_works(self, rng):
        """Verify large clusters work with convex hull placement using default parameters."""
        seed = Atoms(
            "Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.2, 0], [1.25, 0.73, 1.8]]
        )
        target_comp = ["Pt"] * 20
        cell_side = compute_cell_side(target_comp, vacuum=8.0)

        # Large clusters should work with convex hull placement
        result = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=cell_side,
            rng=rng,
        )

        assert result is not None, (
            "Large clusters should work with convex hull placement"
        )
        assert len(result) == len(target_comp)
        assert is_cluster_connected(result)


class TestTemplateGenerationOptimization:
    """Tests for template generation optimizations."""

    def test_exact_match_avoids_near_match_redundancy(self, rng):
        """Test that exact magic number matches don't redundantly generate near matches."""
        # Use exact magic number (13)
        comp = ["Pt"] * 13

        # Should work without redundant template generation
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert len(atoms) == 13
        assert get_composition_counts(
            atoms.get_chemical_symbols()
        ) == get_composition_counts(comp)


@pytest.mark.parametrize(
    "composition",
    [["H", "H", "Pt", "Pt", "Pt"], ["H", "Li", "Pt", "Au"] * 2],
)
def test_edge_case_mixed_compositions(composition, rng):
    """Edge cases: extreme size differences, magic numbers, strict connectivity."""
    atoms = create_initial_cluster(composition, rng=rng)
    assert_cluster_valid(atoms, composition)


@pytest.mark.parametrize(
    "composition", [["Pt", "Au"] * 6 + ["Pt"], ["Pt", "Au", "Pd"] * 4 + ["Pt"]]
)
def test_magic_number_and_strict_connectivity(composition, rng):
    atoms = create_initial_cluster(
        composition,
        mode="smart",
        rng=rng,
        connectivity_factor=CONNECTIVITY_FACTOR,
        min_distance_factor=0.5,
    )
    assert_cluster_valid(atoms, composition)


def test_create_initial_cluster_batch_logs_and_returns_population(caplog, rng):
    composition = ["Pt"] * 4
    n_structures = 59
    caplog.set_level(logging.INFO)
    population = create_initial_cluster_batch(
        composition=composition,
        n_structures=n_structures,
        rng=rng,
        mode="smart",
        n_jobs=1,
    )

    assert isinstance(population, list)
    assert len(population) == n_structures
    # Ensure expected initialization log messages were emitted
    assert "Initialization for 4-atom clusters" in caplog.text
    assert "Strategy allocation" in caplog.text
    assert caplog.text.count("Population initialization:") == 1
    assert "Fallbacks: template->random=" not in caplog.text


def test_batch_init_fallback_summary_emitted_once(caplog, rng):
    """Multi-structure batch should emit one init summary, not per-structure fallbacks."""
    caplog.set_level(logging.DEBUG)
    create_initial_cluster_batch(
        composition=["Pt"] * 4,
        n_structures=10,
        rng=rng,
        mode="smart",
        n_jobs=1,
    )
    assert caplog.text.count("Population initialization:") == 1
    assert caplog.text.count("Fallbacks: template->random=") == 0


def test_format_placement_error_message_is_compact_and_consistent():
    msg = format_placement_error_message(
        context="complete batch placement (4/15 placed, 11 remaining, 500 attempts)",
        composition=None,
        n_atoms=None,
        placement_radius_scaling=1.2,
        min_distance_factor=0.7,
        connectivity_factor=1.4,
        additional_info="remaining: Ptx11",
    )

    assert msg.startswith(
        "Could not complete batch placement (4/15 placed, 11 remaining, 500 attempts)"
    )
    assert "  parameters: placement_radius_scaling=1.20" in msg
    assert "  remaining: Ptx11" in msg
    assert "  suggestions: placement_radius_scaling→1.80" in msg
    assert "Parameters:" not in msg
    assert "Diagnostics:" not in msg


def test_format_composition_counts_short():
    assert format_composition_counts_short({"Pt": 11}) == "Ptx11"
    assert format_composition_counts_short({"Au": 2, "Pt": 3}) == "Aux2, Ptx3"


def test_seed_sampling_log_collector_groups_failures(caplog):
    caplog.set_level(logging.INFO)

    _SeedSamplingLogCollector.reset()
    for _ in range(3):
        _SeedSamplingLogCollector.record("Pt5", "unsuitable linear geometry")
    for _ in range(2):
        _SeedSamplingLogCollector.record("Pt6", "need mixed seed geometries")
    _SeedSamplingLogCollector.emit_summary_if_any()

    assert caplog.text.count("no suitable seed") == 1
    assert "Pt5: 3 (unsuitable linear geometry)" in caplog.text
    assert "Pt6: 2 (need mixed seed geometries)" in caplog.text


def test_sample_suitable_seed_reports_specific_failure_reason(rng):
    linear_seed = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2.5], [0, 0, 5.0]])
    candidates = [(0.0, linear_seed)]

    seed, reason = _sample_suitable_seed(
        candidates,
        strategy=0,
        tried_positions=set(),
        existing_geometries=[],
        rng=rng,
    )

    assert seed is None
    assert reason is not None
    assert "linear" in reason


def test_sample_suitable_seed_uses_stable_sha256_position_digest(rng):
    atoms = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
    )
    tried: set[str] = set()
    seed, reason = _sample_suitable_seed(
        [(0.0, atoms)],
        strategy=0,
        tried_positions=tried,
        existing_geometries=[],
        rng=rng,
    )
    assert seed is not None and reason is None
    assert tried == {_get_positions_hash(atoms.get_positions())}


def test_sample_suitable_seed_prefers_diversity_but_falls_back_to_same_geometry(rng):
    """Same-geometry 3D seeds succeed via fallback instead of hard-rejecting."""
    tet_3d = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.12],
        ],
    )
    planar_pt4 = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [2.6, 2.6, 0.0],
            [0.0, 2.6, 0.0],
        ],
    )

    # 1. When a planar candidate exists alongside a 3D one and existing is ["3d"],
    #    prefer the planar candidate and leave the skipped 3D candidate untried.
    tried_mixed: set[str] = set()
    chosen, reason = _sample_suitable_seed(
        [(-10.0, tet_3d), (-5.0, planar_pt4)],
        strategy=1,  # starts with lowest energy (3D)
        tried_positions=tried_mixed,
        existing_geometries=["3d"],
        rng=rng,
    )
    assert chosen is not None and reason is None
    assert _get_positions_hash(chosen.get_positions()) == _get_positions_hash(
        planar_pt4.get_positions()
    )
    assert _get_positions_hash(tet_3d.get_positions()) not in tried_mixed

    # 2. When ALL candidates are 3D and existing is ["3d"], fall back to the 3D seed.
    tried_only_3d: set[str] = set()
    fallback, reason = _sample_suitable_seed(
        [(-10.0, tet_3d)],
        strategy=1,
        tried_positions=tried_only_3d,
        existing_geometries=["3d"],
        rng=rng,
    )
    assert fallback is not None and reason is None
    assert _get_positions_hash(tet_3d.get_positions()) in tried_only_3d


def test_try_seed_growth_succeeds_with_multi_seed_3d_db_combinations(
    rng, tmp_path, monkeypatch
):
    """Multi-seed 3D DB combinations (Pt4 + Pt5) combine via DB seeds, not fallback."""
    from scgo.initialization import initializers as init_mod

    pt4_3d = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.12],
        ],
    )
    pt5_3d = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.12],
            [1.3, 0.75, -2.12],
        ],
    )
    candidates_by_formula = {"Pt4": [(-10.0, pt4_3d)], "Pt5": [(-15.0, pt5_3d)]}
    valid_combinations = [("Pt4", "Pt5")]

    fallback_called = False

    def _forbid_random_seed_fallback(**_kwargs):
        nonlocal fallback_called
        fallback_called = True
        raise AssertionError("Should combine 3D DB seeds instead of falling back")

    monkeypatch.setattr(
        init_mod, "_grow_from_random_seed", _forbid_random_seed_fallback
    )

    out = init_mod._try_seed_growth(
        composition=["Pt"] * 9,
        cell_side=compute_cell_side(["Pt"] * 9),
        rng=rng,
        placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
        min_distance_factor=MIN_DISTANCE_FACTOR_DEFAULT,
        connectivity_factor=CONNECTIVITY_FACTOR,
        candidates_by_formula=candidates_by_formula,
        valid_combinations=valid_combinations,
    )
    assert not fallback_called
    assert out is not None
    assert_cluster_valid(out, ["Pt"] * 9)


def test_batch_seed_failures_are_grouped_not_repeated(
    caplog, rng, tmp_path, monkeypatch
):
    """Repeated seed failures collapse to one INFO summary."""
    from scgo.initialization import initializers as init_mod

    linear = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2.5], [0, 0, 5.0]])
    db_glob = _write_final_seed_db(tmp_path, [linear] * 3)
    # Keep linear seeds through the pre-filter so sampling records failures.
    monkeypatch.setattr(init_mod, "_filter_candidates_by_geometry", lambda c: c)
    caplog.set_level(logging.INFO)

    create_initial_cluster_batch(
        composition=["Pt"] * 6,
        n_structures=12,
        rng=rng,
        mode="seed+growth",
        n_jobs=1,
        previous_search_glob=db_glob,
    )

    lines = [ln for ln in caplog.text.splitlines() if "no suitable seed" in ln]
    assert len(lines) == 1 and "failures" in lines[0]
    assert "after attempts" not in caplog.text


def test_single_structure_smart_logs_strategy_allocation(caplog, rng):
    """Single-structure smart mode should emit allocation INFO at least once."""
    caplog.set_level(logging.INFO)
    atoms = create_initial_cluster(
        ["Pt"] * 4,
        mode="smart",
        rng=rng,
    )
    assert len(atoms) == 4
    assert "Initialization for 4-atom clusters" in caplog.text
    assert "Strategy allocation (1 structure" in caplog.text


def test_all_strategies_none_emits_warning_before_raise(caplog):
    """Terminal all-None path should WARNING before raising RuntimeError."""
    caplog.set_level(logging.WARNING)

    def always_none():
        return None

    with pytest.raises(
        SCGORuntimeError, match="All initialization strategies returned None"
    ):
        _try_strategies_in_order(
            [("primary", always_none), ("fallback", always_none)],
            composition=["Pt", "Pt"],
            connectivity_factor=1.4,
        )

    assert any(
        "All initialization strategies returned None" in r.getMessage()
        and r.levelno == logging.WARNING
        for r in caplog.records
    )
