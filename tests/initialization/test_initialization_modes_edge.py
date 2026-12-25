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
from tests.helpers import (
    DIVERSITY_TEST_SAMPLES_LARGE,
    DIVERSITY_TEST_SAMPLES_MEDIUM,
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


class TestDefaultAndSmartInitialization:
    """Default/smart initialization diversity, composition, connectivity, and steric floors."""

    @pytest.mark.parametrize(
        "comp",
        [
            ["Pt", "Au"],
            ["Pt"] * 3,
            ["Pt"] * 7,
            ["Pt"] * 13,
            ["Pt"] * 14,
            ["Pt", "Au", "Pt", "Au", "Pt"],
            ["Pt", "Au", "Pd", "Pt", "Au"],
            ["Cu"] * 5,
            ["Pt", "Au"] * 6 + ["Pt"],
            ["Pt", "Au", "Pd"] * 10,
        ],
    )
    def test_smart_mode_invariants_and_composition(self, comp, rng):
        """Smart/default mode satisfies exact composition, connectivity, and GA blmin."""
        atoms = create_initial_cluster(comp, mode="smart", rng=rng)
        assert_cluster_valid(atoms, comp, check_connectivity=len(comp) > 2)
        if len(comp) >= 2:
            assert cluster_passes_ga_blmin(atoms, BLMIN_RATIO_DEFAULT)

    @pytest.mark.slow
    def test_smart_mode_diversity(self, rng):
        """Smart mode produces diverse structures across magic, near-magic, and non-magic sizes."""
        for comp, n_samples, threshold in (
            (["Pt"] * 13, 10, DIVERSITY_THRESHOLD_MIN),
            (["Pt"] * 12, 8, DIVERSITY_THRESHOLD_MIN),
            (["Pt"] * 7, 8, DIVERSITY_THRESHOLD_MIN),
            (["Pt"] * 6, DIVERSITY_TEST_SAMPLES_LARGE, DIVERSITY_THRESHOLD_DEFAULT),
        ):
            _assert_init_mode_diversity(
                comp,
                rng=rng,
                n_samples=n_samples,
                threshold=threshold,
                mode="smart",
                connectivity_factor=CONNECTIVITY_FACTOR,
            )

    def test_default_settings_diverse_clusters_bimetallic(self, rng):
        """Default settings generate diverse bimetallic clusters."""
        _assert_init_mode_diversity(
            ["Pt", "Au", "Pt", "Au", "Pt", "Au"],
            rng=rng,
            n_samples=DIVERSITY_TEST_SAMPLES_MEDIUM,
            threshold=DIVERSITY_THRESHOLD_DEFAULT,
        )

    def test_default_settings_no_clashes(self, rng):
        """Default settings strictly enforce the GA blmin steric floor and connectivity."""
        comp = ["Pt"] * 7
        for i in range(DIVERSITY_TEST_SAMPLES_MEDIUM):
            atoms = create_initial_cluster(comp, rng=rng)
            assert cluster_passes_ga_blmin(atoms, BLMIN_RATIO_DEFAULT), (
                f"Sample {i} violated GA blmin steric floor ({BLMIN_RATIO_DEFAULT})"
            )
            is_valid, msg = validate_cluster_structure(
                atoms,
                min_distance_factor=BLMIN_RATIO_DEFAULT,
                connectivity_factor=CONNECTIVITY_FACTOR,
                check_clashes=True,
                check_connectivity=True,
            )
            assert is_valid is True, f"Sample {i}: Validation failed: {msg}"

    def test_template_removal_and_seed_combination_preserve_connectivity(self, rng):
        """Template shrink and seed+growth modes maintain connectivity."""
        for mode, n_atoms in (("template", 10), ("seed+growth", 20)):
            comp = ["Pt"] * n_atoms
            atoms = create_initial_cluster(comp, mode=mode, rng=rng)
            assert_cluster_valid(atoms, comp, min_distance_factor=BLMIN_RATIO_DEFAULT)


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
        # Cluster bounding box is centered at cell midpoint via _set_cubic_cell_and_center.
        pos = atoms.get_positions()
        bbox_center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
        half = side / 2.0
        assert np.allclose(bbox_center, [half, half, half], atol=1e-8)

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

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"placement_radius_scaling": 0.01},
            {"placement_radius_scaling": 100.0},
            {"min_distance_factor": 0.0, "blmin_ratio": None},
            {"connectivity_factor": 100.0},
        ],
    )
    def test_valid_boundary_parameters(self, rng, kwargs):
        """Extreme valid parameters still produce finite 2-atom clusters."""
        atoms = random_spherical(["Pt", "Pt"], cell_side=20.0, rng=rng, **kwargs)
        assert len(atoms) == 2
        assert np.all(np.isfinite(atoms.get_positions()))
        if kwargs.get("placement_radius_scaling", 1.0) <= 1.0:
            assert is_cluster_connected(
                atoms,
                connectivity_factor=kwargs.get(
                    "connectivity_factor", CONNECTIVITY_FACTOR
                ),
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"cell_side": 10.0, "min_distance_factor": 10.0},
            {"cell_side": 20.0, "connectivity_factor": 0.1},
            {
                "cell_side": 10.0,
                "placement_radius_scaling": 0.5,
                "connectivity_factor": 0.5,
            },
        ],
    )
    def test_steric_floor_violations_rejected(self, rng, kwargs):
        """Parameter combinations incompatible with the GA steric floor raise."""
        with pytest.raises(SCGOValidationError, match="steric floor"):
            random_spherical(["Pt", "Pt"], rng=rng, **kwargs)


class TestGaBlminCompatibility:
    """random_spherical outputs must satisfy GA operator steric floors."""

    def test_pt55_prototypical_seed_satisfies_ga_blmin(self, rng) -> None:
        composition = ["Pt"] * 55
        atoms = random_spherical(composition, cell_side=30.0, rng=rng)
        assert cluster_passes_ga_blmin(atoms, BLMIN_RATIO_DEFAULT)
        blmin = closest_distances_generator(
            get_all_atom_types(atoms, range(len(atoms))),
            ratio_of_covalent_radii=BLMIN_RATIO_DEFAULT,
        )
        assert not atoms_too_close(atoms, blmin, use_tags=False)


class TestRetryDiversityAndErrors:
    """Tests for random_spherical diversity and error formatting."""

    def test_random_spherical_maintains_diversity(self, rng):
        """Repeated random_spherical calls produce geometrically diverse clusters."""
        comp = ["Pt"] * 8
        signatures = {
            get_structure_signature(
                random_spherical(
                    comp, placement_radius_scaling=1.2, cell_side=20.0, rng=rng
                ),
                precision=4,
            )
            for _ in range(10)
        }
        assert len(signatures) >= 3

    def test_retry_exhaustion_error_message(self, rng):
        """Retry exhaustion surfaces actionable parameter suggestions."""
        with pytest.raises(SCGOValidationError) as exc_info:
            random_spherical(
                ["H"] * 50, cell_side=5.0, placement_radius_scaling=0.01, rng=rng
            )
        error_msg = str(exc_info.value)
        assert "placement_radius_scaling" in error_msg or "cell_side" in error_msg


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
        """grow_from_seed returns None (never a partial cluster) when constraints are impossible."""
        seed = Atoms("Pt", positions=[[0, 0, 0]])
        target_comp = ["Pt"] * 5
        cell_side = compute_cell_side(target_comp, vacuum=1.0)

        out = grow_from_seed(
            seed_atoms=seed,
            target_composition=target_comp,
            placement_radius_scaling=0.1,
            cell_side=cell_side,
            rng=rng,
        )
        assert out is None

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


class TestStericFloorEnforcement:
    """Verify initializers enforce the requested steric floor without silent relaxation."""

    def test_initial_cluster_respects_requested_steric_floor(self, rng):
        """Clusters satisfy both connectivity and the requested min_distance_factor."""
        comp = ["Pt"] * 10
        for min_dist in (0.4, 0.55, 0.7):
            atoms = create_initial_cluster(
                comp,
                rng=rng,
                min_distance_factor=min_dist,
                connectivity_factor=CONNECTIVITY_FACTOR,
            )
            assert len(atoms) == len(comp)
            assert is_cluster_connected(atoms)
            is_valid, msg = validate_cluster_structure(
                atoms,
                min_distance_factor=min_dist,
                connectivity_factor=CONNECTIVITY_FACTOR,
                check_clashes=True,
                check_connectivity=True,
            )
            assert is_valid is True, f"Steric floor {min_dist} violated: {msg}"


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
    """Consolidated reliability tests for grow_from_seed and combine_seeds."""

    @pytest.mark.parametrize(
        ("seed_atoms", "target_comp"),
        [
            (Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]), ["Pt"] * 5),
            (Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]), ["Pt"] * 12),
            (
                Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]]),
                ["Pt"] * 9,
            ),
            (
                Atoms("PtAu", positions=[[0, 0, 0], [2.6, 0, 0]]),
                ["Pt", "Au", "Pt", "Au", "Pt"],
            ),
            (
                Atoms(
                    "Pt4",
                    positions=[
                        [0, 0, 0],
                        [2.5, 0, 0],
                        [1.25, 2.2, 0],
                        [1.25, 0.73, 1.8],
                    ],
                ),
                ["Pt"] * 20,
            ),
        ],
    )
    def test_grow_from_seed_reliable_defaults(self, seed_atoms, target_comp, rng):
        """Convex-hull seed growth reliably builds connected clusters under defaults."""
        result = grow_from_seed(
            seed_atoms=seed_atoms,
            target_composition=target_comp,
            placement_radius_scaling=PLACEMENT_RADIUS_SCALING_DEFAULT,
            cell_side=compute_cell_side(target_comp),
            rng=rng,
        )
        assert result is not None
        assert_cluster_valid(
            result, target_comp, min_distance_factor=BLMIN_RATIO_DEFAULT
        )

    def test_seed_combination_reliable_defaults(self, rng):
        """combine_seeds reliably combines single-atom seeds."""
        combined = combine_seeds(
            seeds=[
                Atoms("Pt", positions=[[0, 0, 0]]),
                Atoms("Au", positions=[[0, 0, 0]]),
            ],
            cell_side=10.0,
            separation_scaling=1.0,
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
        )
        assert combined is not None and len(combined) == 2
        assert get_composition_counts(combined.get_chemical_symbols()) == {
            "Pt": 1,
            "Au": 1,
        }

    @pytest.mark.slow
    @pytest.mark.parametrize("target_size", [20, 30, 40])
    def test_grow_to_larger_sizes(self, target_size):
        """Growth from a Pt4 tetrahedron scales to 20-40 atoms."""
        rng, _ = create_paired_rngs(REPRODUCIBILITY_SEEDS[0])
        seed_atoms = Atoms(
            "Pt4",
            positions=[
                [0, 0, 0],
                [2.5, 0, 0],
                [1.25, 2.165, 0],
                [1.25, 0.721, 2.357],
            ],
        )
        target_comp = ["Pt"] * target_size
        result = grow_from_seed(
            seed_atoms=seed_atoms,
            target_composition=target_comp,
            placement_radius_scaling=1.2,
            cell_side=compute_cell_side(target_comp),
            rng=rng,
            min_distance_factor=0.4,
            connectivity_factor=2.0,
        )
        assert result is not None and len(result) == target_size
        validate_structure_with_diagnostics(
            result,
            min_distance_factor=0.4,
            connectivity_factor=2.0,
            context=f"target_size={target_size}",
        )


class TestRefactoredSeedGrowth:
    """Tests for refactored seed growth functions."""

    def test_filter_candidates_by_geometry(self):
        """Test geometry filtering keeps planar/3D seeds and drops single/linear."""
        from scgo.initialization.initializers import _filter_candidates_by_geometry

        single = Atoms("Pt", positions=[[0, 0, 0]])
        linear = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        planar = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])
        three_d = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0], [1.25, 0.722, 2.041]],
        )

        candidates = {
            "Pt": [(-2.0, single)],
            "Pt2": [(-5.0, linear)],
            "Pt3": [(-10.0, planar)],
            "Pt4": [(-15.0, three_d)],
        }

        filtered = _filter_candidates_by_geometry(candidates)
        assert set(filtered.keys()) == {"Pt3", "Pt4"}

    def test_seed_sampling_strategies(self, rng):
        """Test seed sampling index strategy selection."""
        from scgo.initialization.initializers import _sample_seed_index_with_strategy

        assert _sample_seed_index_with_strategy([], 0, rng) is None

        candidates = [
            (-15.0, Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])),
            (-10.0, Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])),
            (-5.0, Atoms("Pt3", positions=[[0, 0, 0], [3.0, 0, 0], [1.5, 2.5, 0]])),
        ]

        assert _sample_seed_index_with_strategy(candidates, 0, rng) in (0, 1, 2)
        assert _sample_seed_index_with_strategy(candidates, 1, rng) == 0
        assert _sample_seed_index_with_strategy(candidates, 2, rng) == 2
        assert _sample_seed_index_with_strategy(candidates, 3, rng) == 1
        assert _sample_seed_index_with_strategy(candidates, 4, rng) in (0, 1, 2)

        with pytest.raises(SCGOValidationError, match="Invalid seed sampling strategy"):
            _sample_seed_index_with_strategy(candidates, 99, rng)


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
    """Tests for coherent seed+growth fallback behaviour."""

    def test_partial_combo_does_not_call_combine_and_grow(
        self, monkeypatch: pytest.MonkeyPatch, rng: np.random.Generator
    ) -> None:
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
        valid_combinations: list[tuple[str, ...]] = [("Pt2", "Pt3")]
        call_sizes: list[int] = []

        def fake_sample(
            candidates: list[tuple[float, Atoms]],
            _strategy: str,
            _tried_positions: set[tuple[str, int]],
            _existing_geometries: list[Atoms],
            _rng: np.random.Generator,
            _max_attempts: int = 10,
        ) -> tuple[Atoms | None, str | None]:
            # First formula succeeds; second fails so the whole combo is discarded.
            if len(candidates) == 1 and len(candidates[0][1]) == 2:
                return seed_a.copy(), None
            return None, "forced failure"

        def fake_combine_and_grow(*, seeds: list[Atoms], **kwargs: object) -> None:
            _ = kwargs
            call_sizes.append(len(seeds))
            return None

        monkeypatch.setattr(init_mod, "_sample_suitable_seed", fake_sample)
        monkeypatch.setattr(init_mod, "combine_and_grow", fake_combine_and_grow)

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
        assert out is None

    def test_db_combo_exhaustion_defers_single_fallback_to_strategy_chain(
        self, monkeypatch, rng, caplog
    ):
        """When DB combos fail, _try_seed_growth returns None so strategy chain falls back once."""
        import logging

        from scgo.initialization import initializers as init_mod
        from scgo.utils.phase_logging import InitDiagnosticsCollector

        seed = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
        candidates_by_formula = {"Pt2": [(0.0, seed)]}
        valid_combinations = [("Pt2",)]

        monkeypatch.setattr(
            init_mod,
            "_sample_suitable_seed",
            lambda *args, **kwargs: (seed.copy(), None),
        )
        monkeypatch.setattr(init_mod, "combine_and_grow", lambda **kwargs: None)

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
        assert out is None

        random_calls = {"n": 0}

        def fake_random_spherical(*args, **kwargs):
            random_calls["n"] += 1
            return Atoms("Pt5", positions=[[i * 2.5, 0.0, 0.0] for i in range(5)])

        monkeypatch.setattr(init_mod, "random_spherical", fake_random_spherical)
        InitDiagnosticsCollector.reset()
        built, used_strategy, fallback_from = (
            init_mod._generate_single_structure_internal(
                composition=["Pt"] * 5,
                strategy="seed+growth",
                structure_rng=rng,
                precomputed_candidates_by_formula=candidates_by_formula,
                valid_seed_combinations=valid_combinations,
            )
        )
        assert built is not None
        assert len(built) == 5
        assert used_strategy == "random_spherical"
        assert fallback_from == "seed+growth"
        assert random_calls["n"] == 1

        InitDiagnosticsCollector.reset()
        init_mod.create_initial_cluster(
            ["Pt"] * 5,
            rng=rng,
            mode="seed+growth",
            emit_diagnostics=False,
            verbosity=0,
        )
        assert ("random_spherical", "seed+growth") in (
            InitDiagnosticsCollector._fallback_records
        )
        InitDiagnosticsCollector.reset()


class TestTemplateModeInitialization:
    """Tests for template mode initialization and near-match removal safety."""

    @pytest.mark.parametrize(
        "comp",
        [
            ["Pt"] * 2,
            ["Pt"] * 13,
            ["Pt"] * 20,
            ["Pt"] * 23,
            ["Pt", "Au"] * 6 + ["Pt"],
        ],
    )
    def test_template_mode_sizes_and_fallback(self, comp, rng):
        """Template mode builds valid structures for magic, near-magic, multi-element, and fallback sizes."""
        atoms = create_initial_cluster(
            comp,
            mode="template",
            rng=rng,
            connectivity_factor=CONNECTIVITY_FACTOR,
            placement_radius_scaling=1.3,
        )
        assert_cluster_valid(atoms, comp)

    NEAR_MAGIC_SIZES = [
        (11, 12),
        (18, 19),
        (53, 54),
        (52, 54),
    ]

    @pytest.mark.parametrize("seed", REPRODUCIBILITY_SEEDS[:2])
    @pytest.mark.parametrize("target_n,magic_n", NEAR_MAGIC_SIZES[:2])
    def test_near_match_templates_valid(self, seed, target_n, magic_n):
        """Feasible near-match templates produce valid connected structures."""
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * target_n
        templates = generate_template_matches(
            composition=comp,
            n_atoms=target_n,
            rng=rng,
            cell_side=compute_cell_side(comp),
            include_exact=False,
            include_near=True,
        )
        assert len(templates) > 0
        for template in templates:
            assert len(template) == target_n
            validate_structure_with_diagnostics(
                template, context=f"seed={seed}, target_n={target_n}, magic_n={magic_n}"
            )

    @pytest.mark.parametrize(
        "template_type", ["icosahedron", "decahedron", "octahedron"]
    )
    def test_template_structure_valid(self, template_type):
        """generate_template_structure returns valid adjusted 10-atom clusters."""
        rng, _ = create_paired_rngs(REPRODUCIBILITY_SEEDS[0])
        result = generate_template_structure(
            composition=["Pt"] * 10,
            n_atoms=10,
            template_type=template_type,
            rng=rng,
        )
        assert result is not None and len(result) == 10
        validate_structure_with_diagnostics(result, context=f"type={template_type}")

    @pytest.mark.slow
    @pytest.mark.parametrize("target_n,magic_n", NEAR_MAGIC_SIZES)
    def test_near_match_templates_larger_sizes(self, target_n, magic_n):
        """Near-match templates remain valid at larger magic sizes."""
        rng, _ = create_paired_rngs(REPRODUCIBILITY_SEEDS[0])
        comp = ["Pt"] * target_n
        templates = generate_template_matches(
            composition=comp,
            n_atoms=target_n,
            rng=rng,
            cell_side=compute_cell_side(comp),
            connectivity_factor=2.0,
            include_exact=False,
            include_near=True,
        )
        assert len(templates) > 0
        for template in templates:
            assert len(template) == target_n
            validate_structure_with_diagnostics(
                template,
                connectivity_factor=2.0,
                context=f"target_n={target_n}, magic_n={magic_n}",
            )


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


def test_sample_suitable_seed_uses_stable_sha256_position_digest(rng) -> None:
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


def test_sample_suitable_seed_prefers_diversity_but_falls_back_to_same_geometry(
    rng,
) -> None:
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
