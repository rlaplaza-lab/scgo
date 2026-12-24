"""Common initialization tests shared across all modes.

This module contains tests for:
- Basic initialization functionality (smoke tests, edge cases)
- Parameter validation
- Cell side computation
- Internal function testing
- Database integration
- Caching and thread safety
- Reproducibility
- Mode switching and fallbacks
"""

import logging
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.db import connect

from scgo.database import get_global_cache
from scgo.database.helpers import extract_minima_from_database_file
from scgo.exceptions import SCGOValidationError
from scgo.initialization import (
    BatchInitPlan,
    compute_cell_side,
    create_initial_cluster,
    create_initial_cluster_batch,
    is_cluster_connected,
    plan_batch_initialization,
    random_spherical,
)
from scgo.initialization.candidate_discovery import (
    _discover_all_candidates,
    _load_candidates_from_file,
    _load_db_candidates,
)
from scgo.initialization.geometry_helpers import (
    _classify_seed_geometry,
    _get_cached_hull,
    _get_positions_hash,
    _sort_atoms_by_element,
    analyze_disconnection,
    clear_convex_hull_cache,
    get_largest_facets,
    reorder_cluster_to_composition,
    validate_cluster,
    validate_cluster_structure,
)
from scgo.initialization.initialization_config import (
    CONNECTIVITY_FACTOR,
    KDTREE_THRESHOLD,
    MAX_REASONABLE_CELL_SIDE,
    MIN_DISTANCE_FACTOR_DEFAULT,
)
from scgo.initialization.initializers import (
    _boltzmann_sample_index,
    _find_smaller_candidates,
    _try_exact_match,
)
from scgo.initialization.random_spherical import (
    _add_atoms_to_cluster_iteratively,
    _growth_order_by_mass,
    _sample_atoms_to_add_order,
)
from scgo.initialization.seed_combiners import (
    _is_valid_placement,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.metadata.db_stamp import stamp_db
from scgo.utils.helpers import get_composition_counts
from tests.constants import (
    INITIALIZATION_MODES,
    INITIALIZATION_MODES_SMART_FIRST,
)
from tests.helpers import (
    BATCH_TEST_SAMPLES,
    BATCH_TEST_SAMPLES_SLOW,
    MIXED_COMPOSITIONS,
    UNIQUENESS_THRESHOLD,
    assert_cluster_valid,
    create_paired_rngs,
    positions_equal,
    run_batch_connectivity_test,
    validate_structure_with_diagnostics,
)


def _stamp_init_test_db(db_path: str | Path) -> None:
    """Mark raw ASE-DB test files as SCGO databases for candidate discovery."""
    stamp_db(db_path)


def _discovery_db_path(
    tmp_path: Path, formula_hint: str, filename: str = "cluster.db"
) -> Path:
    """Return a DB path whose parent directories encode composition for discovery."""
    db_path = tmp_path / f"{formula_hint}_searches" / "run_001" / filename
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


class TestBasicInitialization:
    """Tests for basic cluster initialization functionality."""

    def test_create_initial_cluster_unknown_mode(self, rng):
        """Test that unknown initialization mode raises appropriate error."""
        comp = ["Pt"]
        with pytest.raises(
            SCGOValidationError,
            match='Unsupported mode: "invalid_mode"',
        ):
            create_initial_cluster(comp, mode="invalid_mode", rng=rng)

    def test_strict_connectivity_enforcement(self, rng):
        """Test that connectivity is strictly enforced with default factor."""
        comp = ["Pt"] * 8
        atoms = create_initial_cluster(
            comp, rng=rng, connectivity_factor=CONNECTIVITY_FACTOR
        )

        # Verify all invariants using helper
        assert_cluster_valid(atoms, comp)

    def test_no_atomic_clashes_strict(self, rng):
        """Test that no atomic clashes occur with strict distance checking."""
        comp = ["Pt"] * 6
        atoms = create_initial_cluster(comp, rng=rng, min_distance_factor=0.5)

        # Verify all invariants using helper
        assert_cluster_valid(atoms, comp, min_distance_factor=0.5)

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES_SMART_FIRST)
    def test_empty_composition_all_modes(self, mode, rng):
        """Test that empty composition returns empty Atoms object for all modes."""
        result = create_initial_cluster([], mode=mode, rng=rng)
        assert isinstance(result, Atoms)
        assert len(result) == 0

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES_SMART_FIRST)
    def test_single_atom_all_modes(self, mode, rng):
        """Test that single atom composition works and satisfies invariants for all modes."""
        comp = ["Pt"]
        atoms = create_initial_cluster(comp, mode=mode, rng=rng)
        assert isinstance(atoms, Atoms)
        assert len(atoms) == 1
        assert atoms.get_chemical_symbols() == comp
        assert get_composition_counts(
            atoms.get_chemical_symbols()
        ) == get_composition_counts(comp)
        cell = atoms.get_cell()
        assert cell.volume > 0.0


class TestCellSideComputation:
    """Tests for cell side computation functionality."""

    def test_compute_cell_side_empty(self):
        """Test cell side computation with empty composition."""
        assert compute_cell_side([]) == pytest.approx(0.0, abs=1e-8)

    def test_compute_cell_side_simple(self):
        """Test cell side computation with simple composition."""
        side = compute_cell_side(["H", "H"], vacuum=5.0)
        assert side > 0.0
        assert isinstance(side, float)

    def test_compute_cell_side_positive(self):
        """Test cell side computation with different vacuum values."""
        side = compute_cell_side(["Pt", "Pt"], vacuum=5.0)
        assert side > 0.0
        # with increased vacuum the side should grow
        side2 = compute_cell_side(["Pt", "Pt"], vacuum=15.0)
        assert side2 > side

    def test_packing_efficiency_applied(self):
        """Test that packing efficiency factor is applied."""
        comp = ["Pt"] * 10
        side_with_efficiency = compute_cell_side(comp, vacuum=10.0)

        # Should be larger than naive calculation (accounts for packing)
        # This is a sanity check - exact value depends on implementation
        assert side_with_efficiency > 0

    def test_large_cell_side_warning(self, caplog):
        """Test that a WARNING is issued when cell_side exceeds MAX_REASONABLE_CELL_SIDE."""
        comp = ["Pt"] * 50000
        with caplog.at_level(
            logging.WARNING, logger="scgo.initialization.initializers"
        ):
            side = compute_cell_side(comp, vacuum=900.0)
        assert side > MAX_REASONABLE_CELL_SIDE
        assert any(
            "exceeds reasonable threshold" in r.getMessage()
            and r.levelno == logging.WARNING
            for r in caplog.records
        )

    def test_compute_cell_side_nan_vdw_fallback(self):
        """Test cell side for elements with NaN vdw_radii in ASE (e.g., Co, Fe, Ru).

        ASE's vdw_radii table has NaN for many transition metals. compute_cell_side
        should use interpolated VdW radii and return a finite value.
        """
        import numpy as np

        # Co, Fe have NaN vdw_radii in ASE
        for comp in [["Pt", "Pt", "Pt", "Pt", "Co"], ["Fe", "Fe"], ["Pt", "Co"]]:
            side = compute_cell_side(comp, vacuum=10.0)
            assert np.isfinite(side), f"cell_side should be finite for {comp}"
            assert side > 0, f"cell_side should be positive for {comp}"


class TestInvalidElementSymbols:
    """Tests for invalid element symbol handling."""

    @pytest.mark.parametrize("symbols", [["Xx"], ["Pt", "Xx"]])
    def test_invalid_element_symbol(self, symbols, rng):
        """Test that invalid element symbols raise SCGOValidationError."""
        with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
            compute_cell_side(symbols, vacuum=10.0)
        with pytest.raises(SCGOValidationError, match="Unknown element symbol"):
            create_initial_cluster(symbols, rng=rng)


class TestDegenerateGeometries:
    """Tests for handling degenerate geometries."""

    def test_collinear_atoms(self, rng):
        """Test initialization with collinear atoms."""
        comp = ["Pt", "Pt", "Pt"]
        atoms = create_initial_cluster(comp, rng=rng)
        # Should still produce valid structure
        assert_cluster_valid(atoms, comp)

    def test_coplanar_atoms(self, rng):
        """Test initialization with coplanar atoms."""
        comp = ["Pt"] * 4
        atoms = create_initial_cluster(comp, rng=rng)
        # Should still produce valid structure
        assert_cluster_valid(atoms, comp)

    def test_pt4co1_multi_element_initialization(self, rng):
        """Test initialization for Pt4Co1 and similar multi-element clusters.

        Elements like Co have NaN vdw_radii in ASE and rely on fallback VdW
        radii so compute_cell_side returns finite cell dimensions.
        """
        comp = ["Pt", "Pt", "Pt", "Pt", "Co"]
        atoms = create_initial_cluster(comp, rng=rng, mode="random_spherical")
        assert_cluster_valid(atoms, comp)

    def test_overlapping_atoms_validation(self):
        """Test validation detects overlapping atoms."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0.01, 0, 0]])  # Very close
        is_valid, msg = validate_cluster_structure(
            atoms, min_distance_factor=0.5, connectivity_factor=CONNECTIVITY_FACTOR
        )
        assert is_valid is False and "clash" in msg.lower()


# Mode-switching basic invariants live in tests/initialization/test_initialization_modes.py.


class TestReproducibility:
    """Tests for reproducibility and RNG consistency."""

    @pytest.mark.parametrize(
        "seed1,seed2,expect_equal",
        [(42, 42, True), (42, 123, False)],
    )
    def test_seed_reproducibility(self, seed1, seed2, expect_equal):
        """Test that same seeds give equal results and different seeds give different results."""
        comp = ["Pt", "Pt", "Pt"]
        rng1, _ = create_paired_rngs(seed1)
        _, rng2 = create_paired_rngs(seed2)

        atoms1 = create_initial_cluster(comp, rng=rng1, mode="random_spherical")
        atoms2 = create_initial_cluster(comp, rng=rng2, mode="random_spherical")

        assert positions_equal(atoms1, atoms2) == expect_equal
        assert atoms1.get_chemical_symbols() == atoms2.get_chemical_symbols()


class TestCacheBehavior:
    """Tests for cache behavior across initialization module."""

    def test_convex_hull_cache_persistence(self, pt4_tetrahedron, monkeypatch):
        """Test that convex hull cache persists across function calls (1 hull compute)."""
        from scgo.initialization import geometry_helpers as gh

        atoms = pt4_tetrahedron.copy()
        gh.get_global_cache().clear_namespace(gh._CONVEX_HULL_CACHE_NS)

        calls = 0
        real_compute = gh._compute_facet_properties

        def _spy_compute(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_compute(*args, **kwargs)

        monkeypatch.setattr(gh, "_compute_facet_properties", _spy_compute)

        facets1 = get_largest_facets(atoms, n_facets=2)
        facets2 = get_largest_facets(atoms, n_facets=2)

        assert calls == 1
        assert len(facets1) == len(facets2) == 2

    def test_database_cache_mtime_based(self, tmp_path, monkeypatch, pt2_atoms):
        """Database cache hits on unchanged file and invalidates on file modification."""
        from scgo.initialization import candidate_discovery as cd_mod

        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        load_calls = 0
        real_load = cd_mod._load_candidates_from_file

        def _counting_load(*args, **kwargs):
            nonlocal load_calls
            load_calls += 1
            return real_load(*args, **kwargs)

        monkeypatch.setattr(cd_mod, "_load_candidates_from_file", _counting_load)
        get_global_cache().clear_namespace("db_candidates")

        _, entries1 = _load_db_candidates(str(db_path))
        _, entries2 = _load_db_candidates(str(db_path))
        assert len(entries1) == 1
        assert len(entries2) == 1
        assert load_calls == 1

        # Modify DB file (add a second final candidate + advance mtime)
        with connect(str(db_path)) as db:
            pt2_b = pt2_atoms.copy()
            pt2_b.positions[1, 0] += 0.3
            db.write(
                pt2_b,
                relaxed=True,
                key_value_pairs={"raw_score": -11.0, "final_unique_minimum": True},
                gaid=2,
            )
        future = time.time() + 2.0
        os.utime(db_path, (future, future))

        _, entries3 = _load_db_candidates(str(db_path))
        assert len(entries3) == 2
        assert load_calls == 2

    def test_load_candidates_from_file_primary_failure_propagates(
        self, tmp_path, monkeypatch, pt2_atoms
    ):
        """Unexpected extractor failures propagate to the caller."""
        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(pt2, relaxed=True, key_value_pairs={"raw_score": -10.0}, gaid=1)
        _stamp_init_test_db(db_path)

        def _bad_extract(*_args, **_kwargs):
            raise AttributeError("simulated DB internals error")

        monkeypatch.setattr(
            "scgo.initialization.candidate_discovery.extract_minima_from_database_file",
            _bad_extract,
            raising=True,
        )

        get_global_cache().clear_namespace("db_candidates")
        with pytest.raises(AttributeError, match="simulated DB internals error"):
            _load_candidates_from_file(str(db_path))

    def test_load_candidates_from_file_sqlite_error_returns_empty(
        self, tmp_path, monkeypatch, pt2_atoms
    ):
        """When extraction raises sqlite3 errors, return empty list."""
        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(pt2, relaxed=True, key_value_pairs={"raw_score": -10.0}, gaid=1)
        _stamp_init_test_db(db_path)

        def _bad_extract(*_args, **_kwargs):
            raise sqlite3.OperationalError("simulated DB error")

        monkeypatch.setattr(
            "scgo.initialization.candidate_discovery.extract_minima_from_database_file",
            _bad_extract,
            raising=True,
        )

        entries = _load_candidates_from_file(str(db_path))
        assert entries == []

    def test_candidate_discovery_matches_extract_minima(self, tmp_path, pt2_atoms):
        """Initialization discovery and extract_minima_from_database_file agree.

        Folded from the deleted test_candidate_discovery_parity.py: both paths
        must enumerate the same (energy, atoms) candidates for a mixed DB.
        """
        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            final = pt2_atoms.copy()
            db.write(
                final,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
            ts = pt2_atoms.copy()
            ts.positions += 0.1
            db.write(
                ts,
                relaxed=True,
                key_value_pairs={"raw_score": -8.0, "is_transition_state": True},
                gaid=2,
            )
            non_final = pt2_atoms.copy()
            non_final.positions -= 0.1
            db.write(
                non_final, relaxed=True, key_value_pairs={"raw_score": -7.0}, gaid=3
            )
        _stamp_init_test_db(db_path)

        # Default require_final=True matches extract_minima_from_database_file default
        extracted_final = extract_minima_from_database_file(
            str(db_path), run_id="runx", require_final=True
        )
        discovered_final = _load_candidates_from_file(str(db_path))
        assert len(discovered_final) == len(extracted_final) == 1

        # Explicit require_final=False matches extract_minima_from_database_file(..., require_final=False)
        extracted = extract_minima_from_database_file(
            str(db_path), run_id="runx", require_final=False
        )
        discovered = _load_candidates_from_file(str(db_path), require_final=False)

        assert len(discovered) == len(extracted)
        discovered_sorted = sorted(discovered, key=lambda item: item[1])
        extracted_sorted = sorted(extracted, key=lambda item: item[0])
        for (_, energy, atoms), (exp_energy, exp_atoms) in zip(
            discovered_sorted, extracted_sorted, strict=True
        ):
            assert energy == exp_energy
            assert atoms.get_chemical_symbols() == exp_atoms.get_chemical_symbols()

    def test_composition_cache_behavior(self, tmp_path, monkeypatch, pt2_atoms):
        """Composition cache reuses results on repeat query and isolates cached atoms."""
        from scgo.initialization import candidate_discovery as cd_mod

        db_path = _discovery_db_path(tmp_path, "Pt2")
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        db_loads = 0
        real_load_db = cd_mod._load_db_candidates

        def _counting_load_db(*args, **kwargs):
            nonlocal db_loads
            db_loads += 1
            return real_load_db(*args, **kwargs)

        monkeypatch.setattr(cd_mod, "_load_db_candidates", _counting_load_db)
        get_global_cache().clear_namespace("composition")

        target1 = ["Pt", "Pt", "Pt"]
        candidates1 = _find_smaller_candidates(target1, str(db_path))
        assert "Pt2" in candidates1 and len(candidates1["Pt2"]) == 1
        assert db_loads == 1

        # Mutate returned atoms' nested key_value_pairs to prove cache isolation
        candidates1["Pt2"][0][1].info["key_value_pairs"]["final_unique_minimum"] = False
        candidates1["Pt2"][0][1].info["key_value_pairs"]["corrupted"] = "yes"

        # Second call hits composition cache (no extra DB load) and returns clean tags
        candidates2 = _find_smaller_candidates(target1, str(db_path))
        assert db_loads == 1
        assert "Pt2" in candidates2 and len(candidates2["Pt2"]) == 1
        kvp = candidates2["Pt2"][0][1].info["key_value_pairs"]
        assert kvp.get("final_unique_minimum") is True
        assert "corrupted" not in kvp

    def test_load_db_candidates_isolates_nested_key_value_pairs(
        self, tmp_path, pt2_atoms
    ):
        """Mutating atoms.info['key_value_pairs'] from _load_db_candidates does not pollute cache."""
        db_path = tmp_path / "iso.db"
        with connect(str(db_path)) as db:
            db.write(
                pt2_atoms.copy(),
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        _, entries1 = _load_db_candidates(str(db_path))
        assert len(entries1) == 1
        entries1[0][2].info["key_value_pairs"]["final_unique_minimum"] = False
        entries1[0][2].info["key_value_pairs"]["mutated"] = True

        _, entries2 = _load_db_candidates(str(db_path))
        assert len(entries2) == 1
        kvp = entries2[0][2].info["key_value_pairs"]
        assert kvp.get("final_unique_minimum") is True
        assert "mutated" not in kvp

    def test_hash_collision_detection(self, rng):
        """Test that hash collisions are detected and handled correctly."""
        clear_convex_hull_cache()

        # Create two different position arrays
        positions1 = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        positions2 = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
        )

        # Both should generate different hashes
        hash1 = _get_positions_hash(positions1)
        hash2 = _get_positions_hash(positions2)
        assert hash1 != hash2, "Different positions should produce different hashes"

        # Compute hulls for both
        hull1 = _get_cached_hull(positions1)
        hull2 = _get_cached_hull(positions2)

        # Verify they are different (different volumes)
        assert hull1.volume != hull2.volume, (
            "Different positions should produce different hulls"
        )

    def test_small_position_array_handling(self):
        """Test that <4 points raises appropriate error."""
        clear_convex_hull_cache()

        # Test with 3 points (insufficient for 3D convex hull)
        positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with pytest.raises(SCGOValidationError, match="at least 4 points"):
            _get_cached_hull(positions)

    def test_concurrent_db_cache_access(self, tmp_path, pt2_atoms):
        """Test that database cache is thread-safe under concurrent access."""
        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        results = []

        # Use ThreadPoolExecutor so worker exceptions are surfaced in main thread
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=10) as ex:
            futures = [ex.submit(_load_db_candidates, str(db_path)) for _ in range(10)]
            for f in as_completed(futures):
                mtime, entries = f.result()
                results.append((mtime, len(entries)))

        # All should succeed and return identical non-empty results
        assert len(results) == 10, "All threads should complete"
        assert all(r == results[0] and r[1] == 1 for r in results), (
            "All threads should get same cached result"
        )

    def test_concurrent_composition_cache_access(self, tmp_path, pt2_atoms):
        """Test that composition cache is thread-safe under concurrent access."""
        db_path = _discovery_db_path(tmp_path, "Pt2")
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        target = ["Pt", "Pt", "Pt", "Pt"]
        results = []

        # Use ThreadPoolExecutor so worker exceptions are surfaced in main thread
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=10) as ex:
            futures = [
                ex.submit(_find_smaller_candidates, target, str(db_path))
                for _ in range(10)
            ]
            for f in as_completed(futures):
                candidates = f.result()
                results.append(len(candidates))

        assert results == [1] * 10, (
            f"Expected 1 cached candidate per thread, got {results}"
        )


class TestPerformanceOptimizations:
    """Tests for performance optimizations."""

    @pytest.mark.slow
    def test_clash_checking_uses_kdtree_for_large_clusters(self, rng):
        """Clash checking runs the KDTree path (>= KDTREE_THRESHOLD atoms) and validates."""
        large_factor = 2.0
        n_atoms = KDTREE_THRESHOLD
        atoms = create_initial_cluster(
            ["Pt"] * n_atoms,
            rng=rng,
            mode="random_spherical",
            placement_radius_scaling=1.5,
            min_distance_factor=0.4,
            connectivity_factor=large_factor,
        )
        assert len(atoms) >= KDTREE_THRESHOLD

        is_valid, msg = validate_cluster_structure(
            atoms,
            min_distance_factor=0.4,
            connectivity_factor=large_factor,
            check_clashes=True,
            check_connectivity=True,
        )
        assert is_valid is True, f"Large cluster validation failed: {msg}"

    def test_sort_atoms_by_element_early_exit(self, rng):
        """Test that _sort_atoms_by_element exits early if already sorted."""
        # Create already-sorted atoms
        atoms = Atoms(
            ["Au", "Au", "Pt", "Pt"],
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
        )

        # Should detect it's already sorted and return quickly
        sorted_atoms = _sort_atoms_by_element(atoms)
        assert sorted_atoms.get_chemical_symbols() == ["Au", "Au", "Pt", "Pt"]


class TestStructureDiagnostics:
    """Tests for the StructureDiagnostics helper class."""

    def test_diagnostics_valid_cluster(self, rng):
        """Test diagnostics for a valid connected cluster."""
        from scgo.initialization import get_structure_diagnostics

        comp = ["Pt"] * 5
        atoms = create_initial_cluster(comp, rng=rng)

        diagnostics = get_structure_diagnostics(
            atoms, MIN_DISTANCE_FACTOR_DEFAULT, CONNECTIVITY_FACTOR
        )

        assert diagnostics.is_valid is True
        assert diagnostics.has_clashes is False
        assert diagnostics.is_disconnected is False
        assert diagnostics.n_components == 1
        assert "valid" in diagnostics.summary.lower()

    def test_diagnostics_disconnected_cluster(self):
        """Test diagnostics for a disconnected cluster."""
        from scgo.initialization import get_structure_diagnostics

        # Create two separate clusters far apart
        atoms = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2.5, 0, 0], [20, 0, 0], [22.5, 0, 0]],
        )

        diagnostics = get_structure_diagnostics(
            atoms, MIN_DISTANCE_FACTOR_DEFAULT, CONNECTIVITY_FACTOR
        )

        assert diagnostics.is_valid is False
        assert diagnostics.is_disconnected is True
        assert diagnostics.n_components == 2
        assert diagnostics.closest_inter_component_distance > 0
        assert "disconnected" in diagnostics.summary.lower()

    def test_diagnostics_clashing_atoms(self):
        """Test diagnostics for atoms that are too close."""
        from scgo.initialization import get_structure_diagnostics

        # Create atoms that are very close together (overlapping)
        atoms = Atoms(
            "Pt2",
            positions=[[0, 0, 0], [0.5, 0, 0]],  # Way too close for Pt
        )

        diagnostics = get_structure_diagnostics(
            atoms, MIN_DISTANCE_FACTOR_DEFAULT, CONNECTIVITY_FACTOR
        )

        assert diagnostics.is_valid is False
        assert diagnostics.has_clashes is True
        assert len(diagnostics.clash_details) > 0
        assert "clash" in diagnostics.summary.lower()

    def test_diagnostics_empty_cluster(self):
        """Test diagnostics for empty cluster."""
        from scgo.initialization import get_structure_diagnostics

        atoms = Atoms()
        diagnostics = get_structure_diagnostics(
            atoms, MIN_DISTANCE_FACTOR_DEFAULT, CONNECTIVITY_FACTOR
        )

        assert diagnostics.is_valid is True
        assert diagnostics.has_clashes is False
        assert diagnostics.is_disconnected is False


class TestDatabaseIntegration:
    """Tests for database integration in initialization."""

    def test_find_smaller_candidates(self, tmp_path):
        """Test finding smaller candidates from database."""
        # Create test database
        db_path = _discovery_db_path(tmp_path, "Pt3Au")
        with connect(db_path) as db:
            # Add a Pt2 structure
            pt2 = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )

            # Add a Pt3 structure
            pt3 = Atoms("Pt3", positions=[[0, 0, 0], [0, 0, 2.5], [0, 2.5, 0]])
            db.write(
                pt3,
                relaxed=True,
                key_value_pairs={"raw_score": -15.0, "final_unique_minimum": True},
                gaid=2,
            )

            # Add an Au2 structure
            au2 = Atoms("Au2", positions=[[0, 0, 0], [0, 0, 2.8]])
            db.write(au2, relaxed=True, key_value_pairs={"raw_score": -8.0}, gaid=3)

            # Add a PtAu structure
            ptau = Atoms("PtAu", positions=[[0, 0, 0], [0, 0, 2.6]])
            db.write(
                ptau,
                relaxed=True,
                key_value_pairs={"raw_score": -12.0, "final_unique_minimum": True},
                gaid=4,
            )
        _stamp_init_test_db(db_path)

        # Test with a target composition that has smaller candidates
        target_comp = ["Pt", "Pt", "Pt", "Au"]  # Pt3Au1
        db_glob_pattern = str(db_path)  # Use the full path for glob

        candidates = _find_smaller_candidates(target_comp, db_glob_pattern)

        assert "Pt2" in candidates
        assert len(candidates["Pt2"]) == 1
        assert candidates["Pt2"][0][0] == pytest.approx(10.0, rel=1e-6)

        assert "Au2" not in candidates  # Au2 is not a sub-composition of Pt3Au1
        assert "Pt3" in candidates
        assert len(candidates["Pt3"]) == 1
        assert candidates["Pt3"][0][0] == pytest.approx(15.0, rel=1e-6)

        assert "AuPt" in candidates
        assert len(candidates["AuPt"]) == 1
        assert candidates["AuPt"][0][0] == pytest.approx(12.0, rel=1e-6)

        # Test with an empty target composition
        empty_candidates = _find_smaller_candidates([], db_glob_pattern)
        assert len(empty_candidates) == 0, "Expected no candidates for this mode"

        # Test with a target composition that has no smaller candidates
        no_candidates = _find_smaller_candidates(["Pd", "Pd"], db_glob_pattern)
        assert len(no_candidates) == 0, "Expected no candidates for this mode"


# Internal function tests


class TestSortAtomsByElement:
    """Tests for _sort_atoms_by_element internal function."""

    def test_empty_atoms(self):
        """Test sorting empty Atoms object."""
        atoms = Atoms()
        result = _sort_atoms_by_element(atoms)
        assert len(result) == 0
        assert isinstance(result, Atoms)

    def test_single_atom(self):
        """Test sorting single atom."""
        atoms = Atoms("Pt", positions=[[0, 0, 0]])
        result = _sort_atoms_by_element(atoms)
        assert len(result) == 1
        assert result.get_chemical_symbols() == ["Pt"]

    def test_multiple_same_element(self):
        """Test sorting multiple atoms of same element."""
        atoms = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 0]])
        result = _sort_atoms_by_element(atoms)
        # Should preserve order for same element
        assert len(result) == 3
        assert result.get_chemical_symbols() == ["Pt", "Pt", "Pt"]

    def test_mixed_elements(self):
        """Test sorting mixed element types."""
        atoms = Atoms("PtAuPd", positions=[[0, 0, 0], [2, 0, 0], [1, 1, 0]])
        result = _sort_atoms_by_element(atoms)
        # Should be sorted alphabetically
        assert result.get_chemical_symbols() == ["Au", "Pd", "Pt"]

    def test_preserves_properties(self):
        """Test that sorting preserves cell, pbc, calc, and info."""
        atoms = Atoms("PtAu", positions=[[0, 0, 0], [2, 0, 0]])
        atoms.set_cell([10, 10, 10])
        atoms.set_pbc([True, True, False])
        atoms.info = {"test": "value"}

        result = _sort_atoms_by_element(atoms)
        assert np.allclose(result.get_cell(), atoms.get_cell())
        assert np.all(result.get_pbc() == atoms.get_pbc())
        # Info may be a copy, so check contents
        assert result.info.get("test") == atoms.info.get("test")

    def test_stable_sorting(self):
        """Test stable sorting behavior."""
        # Create atoms in specific order
        atoms = Atoms(
            ["Pt", "Au", "Pt", "Au"],
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
        )
        result = _sort_atoms_by_element(atoms)
        # Should sort by element but preserve relative order within same elements
        assert result.get_chemical_symbols() == ["Au", "Au", "Pt", "Pt"]


class TestBoltzmannSample:
    """Tests for _boltzmann_sample_index internal function."""

    def test_basic_sampling(self, rng):
        """Test Boltzmann index sampling basic functionality."""
        atoms1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms2 = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
        candidates = [(-10.0, atoms1), (-5.0, atoms2)]
        idx = _boltzmann_sample_index(candidates, rng)
        assert idx in (0, 1)
        energy, sampled = candidates[idx]
        assert energy in (-10.0, -5.0)
        assert len(sampled) == 2

    def test_edge_cases(self, rng):
        """Test empty list and single candidate."""
        assert _boltzmann_sample_index([], rng) is None

        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        assert _boltzmann_sample_index([(-10.0, atoms)], rng) == 0

    def test_mixed_sizes_same_element_raises_error(self, rng):
        """Test that different cluster sizes (even same element) raises SCGOValidationError."""
        atoms_pt2 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms_pt3 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])
        candidates = [(-10.0, atoms_pt2), (-10.0, atoms_pt3)]
        with pytest.raises(SCGOValidationError, match="same composition"):
            _boltzmann_sample_index(candidates, rng)

    def test_same_composition_multiple_candidates(self, rng):
        """Test that sampling works correctly with multiple candidates of same composition."""
        atoms1 = Atoms("Pt3", positions=[[0, 0, 0], [2, 0, 0], [1, 2, 0]])
        atoms2 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1, 2.5, 0]])
        atoms3 = Atoms("Pt3", positions=[[0, 0, 0], [3, 0, 0], [1, 3, 0]])
        candidates = [(1.0, atoms1), (1.5, atoms2), (2.0, atoms3)]
        idx = _boltzmann_sample_index(candidates, rng)
        assert idx in (0, 1, 2)
        energy, sampled = candidates[idx]
        assert sampled.get_chemical_formula() == "Pt3"
        assert energy in (1.0, 1.5, 2.0)

    def test_permuted_order_same_formula_succeeds(self, rng):
        """Permuted atom order with identical composition counts must be allowed."""
        atoms_a = Atoms(
            ["Co", "Pt", "Co", "Co"],
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
        )
        atoms_b = Atoms(
            ["Co", "Co", "Co", "Pt"],
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
        )
        candidates = [(-10.0, atoms_a), (-8.0, atoms_b)]
        idx = _boltzmann_sample_index(candidates, rng)
        assert idx in (0, 1)

    def test_filters_non_finite_energies(self, rng):
        """Non-finite energies (NaN, inf) are ignored rather than corrupting weights."""
        a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        a2 = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
        a3 = Atoms("Pt2", positions=[[0, 0, 0], [2.7, 0, 0]])
        candidates = [(float("nan"), a1), (float("inf"), a2), (-10.0, a3)]
        idx = _boltzmann_sample_index(candidates, rng)
        assert idx == 2
        assert candidates[idx][0] == pytest.approx(-10.0)

        all_bad = [(float("nan"), a1), (float("-inf"), a2)]
        assert _boltzmann_sample_index(all_bad, rng) is None

    @pytest.mark.parametrize("bad_temp", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_temperature_raises(self, rng, bad_temp):
        """Non-positive or non-finite explicit temperatures raise SCGOValidationError."""
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        with pytest.raises(SCGOValidationError, match="finite and positive"):
            _boltzmann_sample_index([(-10.0, atoms)], rng, temperature=bad_temp)


class TestReorderClusterToComposition:
    """Tests for composition-canonical atom ordering."""

    def test_reorders_permuted_symbols(self):
        atoms = Atoms(
            ["O", "Ir", "O", "O"],
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
        )
        composition = ["Ir", "O", "O", "O"]
        reordered = reorder_cluster_to_composition(atoms, composition)
        assert reordered.get_chemical_symbols() == composition

    def test_validate_cluster_canonicalizes_to_composition(self):
        atoms = Atoms(
            ["Pt", "Au", "Pt"],
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        )
        composition = ["Au", "Pt", "Pt"]
        validated, ok, err = validate_cluster(
            atoms,
            composition=composition,
            sort_atoms=True,
            check_clashes=False,
            check_connectivity=False,
        )
        assert ok and err == ""
        assert validated.get_chemical_symbols() == composition


class TestGrowthOrderByMass:
    """Tests for heavy-atom-first placement order."""

    def test_heavier_element_groups_first(self, rng):
        ordered = _growth_order_by_mass(["O", "Ir", "O", "Ru", "O"], rng)
        heavy_positions = [ordered.index("Ir"), ordered.index("Ru")]
        oxygen_positions = [i for i, sym in enumerate(ordered) if sym == "O"]
        assert max(heavy_positions) < min(oxygen_positions)

    def test_sampler_includes_exploratory_orders(self, rng):
        """Mass bias is probabilistic; some samples should not start with the heaviest element."""
        starts_with_heavy = 0
        trials = 200
        for _ in range(trials):
            ordered = _sample_atoms_to_add_order(["Co", "Pt", "Co", "Pt"], rng)
            if ordered[0] == "Pt":
                starts_with_heavy += 1
        assert starts_with_heavy < trials
        assert starts_with_heavy > trials * 0.5

    def test_growth_order_sampler_reproducible(self):
        seed = 42
        composition = ["Co", "Pt", "Co", "Pt", "O", "O"]
        rng1, rng2 = create_paired_rngs(seed)
        for _ in range(10):
            order1 = _sample_atoms_to_add_order(composition, rng1)
            order2 = _sample_atoms_to_add_order(composition, rng2)
            assert order1 == order2

    def test_growth_order_by_mass_reproducible(self):
        seed = 7
        composition = ["O", "Ir", "O", "Ru", "O"]
        rng1, rng2 = create_paired_rngs(seed)
        assert _growth_order_by_mass(composition, rng1) == _growth_order_by_mass(
            composition, rng2
        )

    def test_random_spherical_multi_element_reproducible(self):
        seed = 99
        composition = ["Ir", "O", "O", "O"]
        rng1, rng2 = create_paired_rngs(seed)
        atoms1 = create_initial_cluster(composition, rng=rng1, mode="random_spherical")
        atoms2 = create_initial_cluster(composition, rng=rng2, mode="random_spherical")
        assert positions_equal(atoms1, atoms2)

    def test_iro4_initializes_with_mass_first_growth(self, rng):
        composition = ["Ir", "O", "O", "O"]
        atoms = create_initial_cluster(composition, rng=rng)
        assert atoms.get_chemical_symbols() == composition


class TestLoadDbCandidates:
    """Tests for _load_db_candidates internal function."""

    def test_missing_file(self):
        """Test loading from missing database file."""
        mtime, entries = _load_db_candidates("/nonexistent/file.db")
        assert mtime == pytest.approx(0.0, abs=1e-8)
        assert len(entries) == 0

    def test_empty_database(self, tmp_path):
        """Test loading from empty database."""
        db_path = tmp_path / "empty.db"
        with connect(str(db_path)):
            pass  # Create empty database

        mtime, entries = _load_db_candidates(str(db_path))
        assert mtime >= 0  # mtime can be 0 for new files
        assert len(entries) == 0

    def test_valid_database(self, tmp_path, pt2_atoms, pt3_atoms):
        """Test loading from valid database."""
        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )

            pt3 = pt3_atoms.copy()
            db.write(
                pt3,
                relaxed=True,
                key_value_pairs={"raw_score": -15.0, "final_unique_minimum": True},
                gaid=2,
            )
        _stamp_init_test_db(db_path)

        mtime, entries = _load_db_candidates(str(db_path))
        assert mtime > 0
        assert len(entries) == 2
        for symbols, energy, atoms in entries:
            assert isinstance(symbols, tuple)
            assert isinstance(energy, float)
            assert isinstance(atoms, Atoms)

    def test_cache_behavior(self, tmp_path, pt2_atoms):
        """Test that caching works correctly."""
        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        # First call
        mtime1, entries1 = _load_db_candidates(str(db_path))

        # Second call should use cache (same mtime, allowing for floating point precision)
        mtime2, entries2 = _load_db_candidates(str(db_path))
        # Use approximate equality for mtime due to platform differences in getmtime() precision
        assert abs(mtime1 - mtime2) < 0.01, (
            f"mtime should be approximately equal: {mtime1} vs {mtime2}"
        )
        assert len(entries1) == len(entries2) == 1

    def test_invalid_entry_handling(self, tmp_path):
        """Test handling of database entries with missing keys."""
        db_path = tmp_path / "invalid.db"
        with connect(str(db_path)) as db:
            pt2 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
            db.write(pt2, relaxed=True, gaid=1)  # Missing raw_score
        _stamp_init_test_db(db_path)

        _mtime, entries = _load_db_candidates(str(db_path))
        assert entries == []

    def test_extract_minima_require_final(self, tmp_path):
        """Default extract returns only ``final_unique_minimum`` relaxed rows."""
        from scgo.database.helpers import extract_minima_from_database_file

        db_path = tmp_path / "test.db"
        with connect(str(db_path)) as db:
            a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
            db.write(
                a1,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )

            a2 = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
            db.write(a2, relaxed=True, key_value_pairs={"raw_score": -9.0}, gaid=2)

        from scgo.metadata.db_stamp import stamp_db

        stamp_db(db_path)

        minima_default = extract_minima_from_database_file(str(db_path), run_id="runx")

        assert len(minima_default) == 1
        # raw_score is stored as -energy in ASE GA rows, so
        # extract_minima_from_database returns the positive energy value.
        assert minima_default[0][0] == pytest.approx(10.0)


class TestFindSmallerCandidates:
    """Tests for _find_smaller_candidates internal function."""

    def test_empty_target(self, tmp_path):
        """Test finding candidates for empty target composition."""
        db_path = _discovery_db_path(tmp_path, "Pt2")
        connect(str(db_path))
        candidates = _find_smaller_candidates([], str(db_path))
        assert candidates == {}

    def test_no_matching_databases(self, tmp_path):
        """Test with glob pattern that matches no databases."""
        candidates = _find_smaller_candidates(["Pt", "Pt"], "/nonexistent/*.db")
        assert candidates == {}

    def test_finds_smaller_candidates(self, tmp_path):
        """Test finding valid smaller candidates."""
        db_path = _discovery_db_path(tmp_path, "Pt2")
        with connect(str(db_path)) as db:
            pt2 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
            db.write(
                pt2,
                relaxed=True,
                key_value_pairs={"raw_score": -10.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        target = ["Pt", "Pt", "Pt", "Pt"]  # Pt4
        candidates = _find_smaller_candidates(target, str(db_path))
        assert set(candidates.keys()) == {"Pt2"} and len(candidates["Pt2"]) == 1

    def test_filters_larger_candidates(self, tmp_path):
        """Test that candidates larger than target are filtered out."""
        db_path = _discovery_db_path(tmp_path, "Pt5", "large.db")
        with connect(str(db_path)) as db:
            pt5 = Atoms("Pt5", positions=[[i * 2.5, 0, 0] for i in range(5)])
            db.write(
                pt5,
                relaxed=True,
                key_value_pairs={"raw_score": -25.0, "final_unique_minimum": True},
                gaid=1,
            )
        _stamp_init_test_db(db_path)

        target = ["Pt", "Pt", "Pt"]  # Pt3
        candidates = _find_smaller_candidates(target, str(db_path))
        assert candidates == {}

    def test_cache_invalidation_and_requires_final_flag(self, tmp_path, pt2_atoms):
        """Non-final rows are ignored; adding a final row invalidates cache on mtime update."""
        db_path = _discovery_db_path(tmp_path, "Pt2")
        with connect(str(db_path)) as db:
            pt2 = pt2_atoms.copy()
            db.write(pt2, relaxed=True, key_value_pairs={"raw_score": -10.0}, gaid=1)
        _stamp_init_test_db(db_path)

        target = ["Pt", "Pt", "Pt", "Pt"]
        assert _find_smaller_candidates(target, str(db_path)) == {}

        with connect(str(db_path)) as db:
            pt_new = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
            db.write(
                pt_new,
                relaxed=True,
                key_value_pairs={"raw_score": -11.0, "final_unique_minimum": True},
                gaid=2,
            )

        future = time.time() + 2.0
        os.utime(str(db_path), (future, future))

        candidates2 = _find_smaller_candidates(target, str(db_path))
        assert set(candidates2.keys()) == {"Pt2"} and len(candidates2["Pt2"]) == 1
        assert candidates2["Pt2"][0][0] == pytest.approx(11.0)


class TestClassifySeedGeometry:
    """Tests for _classify_seed_geometry internal function."""

    def test_single_atom(self, single_atom):
        """Test classification of single atom."""
        atoms = single_atom.copy()
        geometry = _classify_seed_geometry(atoms)
        assert geometry == "single"

    def test_linear(self, pt2_atoms):
        """Test classification of linear cluster."""
        atoms = pt2_atoms.copy()
        geometry = _classify_seed_geometry(atoms)
        assert geometry == "linear"

    def test_planar(self, pt3_atoms):
        """Test classification of planar cluster."""
        atoms = pt3_atoms.copy()
        geometry = _classify_seed_geometry(atoms)
        # Depends on eigenvalues and ConvexHull behavior
        assert geometry in ["single", "linear", "planar", "3d"]

    def test_3d(self, pt4_tetrahedron):
        """Test classification of 3D cluster."""
        atoms = pt4_tetrahedron.copy()
        geometry = _classify_seed_geometry(atoms)
        assert geometry == "3d"

    def test_exception_handling(self):
        """Test exception handling for degenerate cases."""
        # Very close atoms that might cause ConvexHull to fail
        atoms = Atoms("Pt3", positions=[[0, 0, 0], [1e-10, 0, 0], [0, 1e-10, 0]])
        geometry = _classify_seed_geometry(atoms)
        # Should return some classification, not raise
        assert geometry in ["single", "linear", "planar", "3d"]


class TestIsValidPlacement:
    """Tests for _is_valid_placement internal function."""

    def test_valid_placement(self, rng):
        """Test valid placement (no clashes, connected)."""
        seed = Atoms("Pt", positions=[[3, 0, 0]])  # Closer to ensure connectivity
        combined = Atoms("Pt", positions=[[0, 0, 0]])
        is_valid = _is_valid_placement(
            seed, combined, connectivity_factor=CONNECTIVITY_FACTOR
        )
        assert is_valid is True

    def test_clash_detection(self):
        """Test clash detection."""
        seed = Atoms("Pt", positions=[[0.1, 0, 0]])  # Too close
        combined = Atoms("Pt", positions=[[0, 0, 0]])
        is_valid = _is_valid_placement(
            seed, combined, connectivity_factor=CONNECTIVITY_FACTOR
        )
        assert is_valid is False

    def test_connectivity_validation(self):
        """Test connectivity validation."""
        seed = Atoms("Pt", positions=[[20, 0, 0]])  # Too far to connect
        combined = Atoms("Pt", positions=[[0, 0, 0]])
        is_valid = _is_valid_placement(
            seed, combined, connectivity_factor=CONNECTIVITY_FACTOR
        )
        assert is_valid is False


class TestAddAtomsToClusterIteratively:
    """Tests for _add_atoms_to_cluster_iteratively internal function."""

    def test_empty_base_atoms(self, rng):
        """Test with empty base atoms."""
        base = Atoms()
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt"],
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 1

    def test_empty_atoms_to_add(self, rng):
        """Test with empty atoms_to_add list."""
        base = Atoms("Pt", positions=[[0, 0, 0]])
        result = _add_atoms_to_cluster_iteratively(
            base,
            [],
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 1

    def test_single_atom_addition(self, rng):
        """Test adding single atom."""
        base = Atoms("Pt", positions=[[0, 0, 0]])
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt"],
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )
        assert result is not None
        assert len(result) == 2

    def test_placement_failure_returns_none(self, rng):
        """Test that impossible placement constraints return None."""
        base = Atoms("Pt", positions=[[0, 0, 0]])
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt"] * 50,
            min_distance_factor=1.0,
            placement_radius_scaling=0.01,
            rng=rng,
        )
        assert result is None

    def test_connectivity_failure_returns_none(self, rng):
        """Test that impossible connectivity constraints return None."""
        base = Atoms("Pt", positions=[[0, 0, 0]])
        # Bond cutoff (0.1) is strictly below clash floor (0.5), so no placement
        # can be simultaneously clash-free and connected.
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt", "Pt"],
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
            connectivity_factor=0.1,
        )
        assert result is None

    def test_batch_mode_used_for_large_clusters(self, rng, monkeypatch):
        """Test that batch mode is used for clusters with ≥4 atoms."""
        import importlib

        rs = importlib.import_module("scgo.initialization.random_spherical")

        batch_sizes: list[int] = []
        real_batch = rs._generate_batch_positions_on_convex_hull

        def _spy_batch(atoms, *args, **kwargs):
            batch_sizes.append(len(atoms))
            return real_batch(atoms, *args, **kwargs)

        monkeypatch.setattr(rs, "_generate_batch_positions_on_convex_hull", _spy_batch)
        base = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt"] * 5,
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )

        assert result is not None and len(result) == 9
        assert len(batch_sizes) >= 1 and all(n >= 4 for n in batch_sizes)

    def test_single_mode_used_for_small_clusters(self, rng, monkeypatch):
        """Test that single mode is used for clusters with <4 atoms."""
        import importlib

        rs = importlib.import_module("scgo.initialization.random_spherical")

        calls = 0
        real_batch = rs._generate_batch_positions_on_convex_hull

        def _spy_batch(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_batch(*args, **kwargs)

        monkeypatch.setattr(rs, "_generate_batch_positions_on_convex_hull", _spy_batch)
        base = Atoms("Pt", positions=[[0, 0, 0]])
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt", "Pt"],
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )

        assert result is not None and len(result) == 3
        assert calls == 0

    def test_transition_from_single_to_batch_mode(self, rng, monkeypatch):
        """Test transition from single mode to batch mode once cluster reaches ≥4 atoms."""
        import importlib

        rs = importlib.import_module("scgo.initialization.random_spherical")

        batch_sizes: list[int] = []
        real_batch = rs._generate_batch_positions_on_convex_hull

        def _spy_batch(atoms, *args, **kwargs):
            batch_sizes.append(len(atoms))
            return real_batch(atoms, *args, **kwargs)

        monkeypatch.setattr(rs, "_generate_batch_positions_on_convex_hull", _spy_batch)
        base = Atoms("Pt", positions=[[0, 0, 0]])
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt"] * 5,
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )

        assert result is not None and len(result) == 6
        assert len(batch_sizes) >= 1 and min(batch_sizes) >= 4

    def test_batch_placement_produces_valid_cluster(self, rng):
        """Test that batch placement produces valid, connected clusters."""
        # Start with a tetrahedral cluster
        base = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )

        # Add multiple atoms using batch mode
        result = _add_atoms_to_cluster_iteratively(
            base,
            ["Pt"] * 10,
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
            connectivity_factor=1.4,
        )

        assert result is not None
        assert len(result) == 14

        # Verify cluster is connected
        from scgo.initialization.geometry_helpers import is_cluster_connected

        assert is_cluster_connected(result, connectivity_factor=1.4)

    def test_batch_placement_with_mixed_elements(self, rng):
        """Test batch placement with mixed element types."""
        base = Atoms(
            "Pt4",
            positions=[[0, 0, 0], [2, 0, 0], [1, 1.732, 0], [1, 0.577, 1.633]],
        )

        # Add mixed elements
        atoms_to_add = ["Pt", "Au", "Pt", "Au", "Pt"]
        result = _add_atoms_to_cluster_iteratively(
            base,
            atoms_to_add,
            min_distance_factor=0.5,
            placement_radius_scaling=1.2,
            rng=rng,
        )

        assert result is not None
        assert len(result) == 9

        # Verify composition
        symbols = result.get_chemical_symbols()
        assert symbols.count("Pt") == 7  # 4 base + 3 added
        assert symbols.count("Au") == 2  # 2 added


class TestConfigurationConstants:
    """Tests for configuration constant interactions."""

    def test_final_validation_always_enabled(self, rng):
        """Test that final validation always runs."""
        atoms = create_initial_cluster(["Pt", "Pt"], rng=rng)
        # Should always produce valid cluster with validation enabled
        assert len(atoms) == 2


@pytest.mark.slow
class TestLargeClusterConnectivityAllModes:
    """Streamlined connectivity tests for 50-60 atom clusters."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.parametrize("n_atoms", [50, 60])
    @pytest.mark.parametrize("seed", [0, 42])
    def test_connectivity_single_element(self, mode, n_atoms, seed):
        """Test all modes produce connected clusters for single-element compositions."""
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * n_atoms
        atoms = _create_atoms_for_mode(comp, mode, rng)
        _assert_connectivity_with_diagnostics(atoms, comp, mode, n_atoms, seed)

    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    @pytest.mark.parametrize("n_atoms", [50, 60])
    @pytest.mark.parametrize("seed", [0, 42])
    def test_connectivity_bimetallic(self, mode, n_atoms, seed):
        """Test all modes produce connected clusters for bimetallic compositions."""
        rng, _ = create_paired_rngs(seed)
        n_pt = n_atoms // 2
        n_au = n_atoms - n_pt
        comp = ["Pt"] * n_pt + ["Au"] * n_au
        atoms = _create_atoms_for_mode(comp, mode, rng)
        _assert_connectivity_with_diagnostics(atoms, comp, mode, n_atoms, seed)


def _generate_composition(comp_type: str, n_atoms: int) -> list[str]:
    """Generate composition based on type.

    Args:
        comp_type: Type of composition ("single", "bimetallic", or "trimetallic")
        n_atoms: Total number of atoms

    Returns:
        List of atomic symbols representing the composition
    """
    if comp_type == "single":
        return ["Pt"] * n_atoms
    elif comp_type == "bimetallic":
        n_pt = n_atoms // 2
        n_au = n_atoms - n_pt
        return ["Pt"] * n_pt + ["Au"] * n_au
    elif comp_type == "trimetallic":
        n_pt = n_atoms // 3
        n_au = n_atoms // 3
        n_pd = n_atoms - n_pt - n_au
        return ["Pt"] * n_pt + ["Au"] * n_au + ["Pd"] * n_pd
    else:
        raise ValueError(f"Unknown composition type: {comp_type}")


class TestBatchConnectivityAllModes:
    """Consolidated batch connectivity tests for all initialization modes.

    This test class replaces redundant mode-specific batch tests by parametrizing
    over all modes and composition types.

    Note: Template mode is excluded from batch uniqueness tests. Template mode
    produces structures from a small, finite set of deterministic geometries
    (icosahedron, decahedron, octahedron, etc.). Uniqueness is measured via
    sorted interatomic distances (rotation-invariant), so we get at most a few
    distinct signatures per size (e.g. ~3 for 50/55 atoms). Requiring ≥75%
    uniqueness over 100 samples is therefore unrealistic for template mode.
    """

    @pytest.mark.slow
    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    @pytest.mark.parametrize("n_atoms", [50, 60])
    @pytest.mark.parametrize("comp_type", ["single", "bimetallic"])
    def test_batch_connectivity_all_types(self, mode, n_atoms, comp_type, rng):
        """Test multiple initializations with uniqueness check.

        For all composition types (single-element, bimetallic, trimetallic).
        Template mode excluded: see class docstring.
        """
        comp = _generate_composition(comp_type, n_atoms)
        composition_label = comp_type if comp_type != "single" else ""
        n_samples = (
            BATCH_TEST_SAMPLES_SLOW
            if mode in ("seed+growth", "smart")
            else BATCH_TEST_SAMPLES
        )
        run_batch_connectivity_test(
            composition=comp,
            mode=mode,
            n_atoms=n_atoms,
            rng=rng,
            create_atoms_func=_create_atoms_for_mode,
            n_samples=n_samples,
            uniqueness_threshold=UNIQUENESS_THRESHOLD,
            connectivity_factor=CONNECTIVITY_FACTOR,
            composition_label=composition_label,
        )


def _create_atoms_for_mode(
    composition: list[str],
    mode: str,
    rng: np.random.Generator,
    connectivity_factor: float = CONNECTIVITY_FACTOR,
    placement_radius_scaling: float | None = None,
    min_distance_factor: float | None = None,
) -> Atoms:
    """Helper to create atoms using specified mode.

    Args:
        composition: Target composition
        mode: Initialization mode
        rng: Random number generator
        connectivity_factor: Connectivity factor
        placement_radius_scaling: Optional placement radius scaling
        min_distance_factor: Optional minimum distance factor

    Returns:
        Atoms object
    """
    from typing import Any

    kwargs: dict[str, Any] = {"connectivity_factor": connectivity_factor}
    if placement_radius_scaling is not None:
        kwargs["placement_radius_scaling"] = placement_radius_scaling
    if min_distance_factor is not None:
        kwargs["min_distance_factor"] = min_distance_factor

    if mode == "random_spherical":
        cell_side = compute_cell_side(composition)
        return random_spherical(
            composition=composition, cell_side=cell_side, rng=rng, **kwargs
        )
    else:
        return create_initial_cluster(
            composition=composition, rng=rng, mode=mode, **kwargs
        )


def _assert_connectivity_with_diagnostics(
    atoms: Atoms,
    composition: list[str],
    mode: str,
    n_atoms: int,
    seed: int,
    connectivity_factor: float = CONNECTIVITY_FACTOR,
) -> None:
    """Helper to assert connectivity and provide diagnostics on failure.

    Args:
        atoms: Generated atoms object
        composition: Target composition
        mode: Initialization mode
        n_atoms: Expected number of atoms
        seed: Random seed used
        connectivity_factor: Connectivity factor used
    """
    assert len(atoms) == n_atoms, (
        f"Cluster size mismatch: expected {n_atoms}, got {len(atoms)}"
    )
    assert get_composition_counts(
        atoms.get_chemical_symbols()
    ) == get_composition_counts(composition), "Composition mismatch"

    is_connected = is_cluster_connected(atoms, connectivity_factor=connectivity_factor)
    if not is_connected:
        (
            suggested_factor,
            analysis_msg,
        ) = analyze_disconnection(atoms, connectivity_factor)
        pytest.fail(
            f"{mode} mode produced disconnected cluster "
            f"(n_atoms={n_atoms}, seed={seed}). "
            f"Connectivity factor: {connectivity_factor}. "
            f"Analysis: {analysis_msg}. "
            f"Suggested factor: {suggested_factor:.2f}."
        )


@pytest.mark.slow
class TestReproducibilityAllModes:
    """Smoke reproducibility across init modes (narrow seed matrix)."""

    @pytest.mark.parametrize("mode", INITIALIZATION_MODES)
    @pytest.mark.reproducibility
    @pytest.mark.parametrize("seed", [0, 42])
    def test_reproducibility_single_element(self, mode, seed):
        comp = ["Pt"] * 30
        rng1, rng2 = create_paired_rngs(seed)
        atoms1 = _create_atoms_for_mode(comp, mode, rng1)
        atoms2 = _create_atoms_for_mode(comp, mode, rng2)
        assert positions_equal(atoms1, atoms2), (
            f"{mode} mode not reproducible with seed={seed}"
        )

    @pytest.mark.reproducibility
    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    @pytest.mark.parametrize("seed", [0, 42])
    def test_reproducibility_bimetallic(self, mode, seed):
        comp = ["Pt"] * 15 + ["Au"] * 15
        rng1, rng2 = create_paired_rngs(seed)
        atoms1 = _create_atoms_for_mode(comp, mode, rng1)
        atoms2 = _create_atoms_for_mode(comp, mode, rng2)
        assert positions_equal(atoms1, atoms2), (
            f"{mode} mode bimetallic not reproducible with seed={seed}"
        )


class TestReliabilityAllModes:
    """Narrow reliability smoke across init modes (one seed, representative sizes)."""

    @pytest.mark.slow
    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    @pytest.mark.parametrize("n_atoms", [4, 10])
    def test_single_element_small_clusters(self, mode, n_atoms):
        seed = 42
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * n_atoms
        atoms = _create_atoms_for_mode(comp, mode, rng)
        assert len(atoms) == n_atoms
        assert get_composition_counts(
            atoms.get_chemical_symbols()
        ) == get_composition_counts(comp)
        validate_structure_with_diagnostics(
            atoms, context=f"mode={mode}, seed={seed}, n_atoms={n_atoms}"
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    @pytest.mark.parametrize("n_atoms", [4, 10])
    def test_mixed_element_small_clusters(self, mode, n_atoms):
        seed = 42
        rng, _ = create_paired_rngs(seed)
        comp = MIXED_COMPOSITIONS["PtAu"](n_atoms)
        atoms = _create_atoms_for_mode(comp, mode, rng)
        assert len(atoms) == n_atoms
        assert get_composition_counts(
            atoms.get_chemical_symbols()
        ) == get_composition_counts(comp)
        validate_structure_with_diagnostics(
            atoms,
            context=f"mode={mode}, seed={seed}, n_atoms={n_atoms}, composition=PtAu",
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    def test_medium_cluster(self, mode):
        seed = 42
        n_atoms = 20
        rng, _ = create_paired_rngs(seed)
        comp = ["Pt"] * n_atoms
        atoms = _create_atoms_for_mode(comp, mode, rng, placement_radius_scaling=1.2)
        assert len(atoms) == n_atoms
        validate_structure_with_diagnostics(
            atoms, context=f"mode={mode}, seed={seed}, n_atoms={n_atoms}"
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("mode", ["random_spherical", "seed+growth", "smart"])
    def test_large_cluster(self, mode):
        seed = 42
        n_atoms = 40
        rng, _ = create_paired_rngs(seed)
        LARGE_CLUSTER_FACTOR = 2.0
        atoms = _create_atoms_for_mode(
            ["Pt"] * n_atoms,
            mode,
            rng,
            placement_radius_scaling=1.5,
            min_distance_factor=0.4,
            connectivity_factor=LARGE_CLUSTER_FACTOR,
        )
        assert len(atoms) == n_atoms
        validate_structure_with_diagnostics(
            atoms,
            min_distance_factor=0.4,
            connectivity_factor=LARGE_CLUSTER_FACTOR,
            context=f"mode={mode}, seed={seed}, n_atoms={n_atoms}",
        )


class TestExactMatchReuse:
    """Tests for the additive exact-match reuse tier (Tier E)."""

    def _write_minimum(self, tmp_path, formula_hint, atoms, energy, *, final=True):
        """Write a relaxed minimum to a *_searches DB so discovery can find it."""
        db_path = _discovery_db_path(tmp_path, formula_hint)
        atoms = atoms.copy()
        set_tags(
            atoms,
            final_unique_minimum=final,
            raw_score=-float(energy),
        )
        with connect(db_path) as db:
            db.write(
                atoms,
                relaxed=True,
                gaid=1,
                key_value_pairs={
                    "raw_score": -float(energy),
                    "final_unique_minimum": final,
                },
            )
        _stamp_init_test_db(db_path)
        return db_path

    def _build_db(self, tmp_path, rng):
        """Populate a DB set with sub / exact / larger / non-subset minima."""
        glob = str(tmp_path / "**" / "*.db")
        pt3 = create_initial_cluster(["Pt"] * 3, mode="random_spherical", rng=rng)
        pt5 = create_initial_cluster(["Pt"] * 5, mode="random_spherical", rng=rng)
        pt6 = create_initial_cluster(["Pt"] * 6, mode="random_spherical", rng=rng)
        au2 = create_initial_cluster(["Au"] * 2, mode="random_spherical", rng=rng)
        self._write_minimum(tmp_path, "Pt3", pt3, 10.0)
        pt5_path = self._write_minimum(tmp_path, "Pt5", pt5, 15.0)
        # A Pt5 row WITHOUT the final flag must be ignored by both tiers.
        pt5_nf = pt5.copy()
        set_tags(pt5_nf, final_unique_minimum=False, raw_score=-99.0)
        with connect(pt5_path) as db:
            db.write(
                pt5_nf,
                relaxed=True,
                gaid=2,
                key_value_pairs={"raw_score": -99.0, "final_unique_minimum": False},
            )
        self._write_minimum(tmp_path, "Pt6", pt6, 20.0)
        self._write_minimum(tmp_path, "Au2", au2, 8.0)
        return glob

    def test_find_exact_candidates(self, tmp_path, rng):
        """Exact candidates: only same-composition final minima; no smaller/larger."""
        glob = self._build_db(tmp_path, rng)
        _sub, exact = _discover_all_candidates(["Pt"] * 5, glob)

        assert "Pt5" in exact
        assert len(exact["Pt5"]) == 1  # non-final Pt5b excluded
        assert exact["Pt5"][0][0] == pytest.approx(15.0, rel=1e-6)

        # Sub-composition and larger/non-subset candidates are excluded.
        assert "Pt3" not in exact
        assert "Pt6" not in exact
        assert "Au2" not in exact

    def test_discover_all_candidates_splits_sub_and_exact(self, tmp_path, rng):
        """_discover_all_candidates returns sub and exact buckets from one scan."""
        glob = self._build_db(tmp_path, rng)
        sub, exact = _discover_all_candidates(["Pt"] * 5, glob)

        assert "Pt3" in sub
        assert "Pt5" in exact
        assert "Pt5" not in sub
        assert "Pt3" not in exact

    def test_find_exact_candidates_dedups_geometry(self, tmp_path, rng):
        """Two identical-geometry exact minima deduplicate to a single entry."""
        pt5 = create_initial_cluster(["Pt"] * 5, mode="random_spherical", rng=rng)
        self._write_minimum(tmp_path, "Pt5", pt5, 15.0)
        self._write_minimum(tmp_path, "Pt5", pt5.copy(), 15.0)
        glob = str(tmp_path / "**" / "*.db")
        _sub, exact = _discover_all_candidates(["Pt"] * 5, glob)
        assert "Pt5" in exact
        assert len(exact["Pt5"]) == 1

    def test_plan_populates_exact_candidates_smart(self, tmp_path, rng):
        """Smart plan carries exact candidates; other modes leave it empty."""
        glob = self._build_db(tmp_path, rng)
        plan = plan_batch_initialization(
            ["Pt"] * 5,
            n_structures=10,
            rng=rng,
            previous_search_glob=glob,
            mode="smart",
        )
        assert isinstance(plan, BatchInitPlan)
        assert "Pt5" in plan.exact_candidates
        assert any(s == "exact" for s, _ in plan.allocations)

        # seed+growth mode never allocates exact, so the bucket stays empty.
        plan_sg = plan_batch_initialization(
            ["Pt"] * 5,
            n_structures=10,
            rng=rng,
            previous_search_glob=glob,
            mode="seed+growth",
        )
        assert plan_sg.exact_candidates == {}

        # reuse_exact_matches=False forces an empty exact bucket.
        plan_off = plan_batch_initialization(
            ["Pt"] * 5,
            n_structures=10,
            rng=rng,
            previous_search_glob=glob,
            mode="smart",
            reuse_exact_matches=False,
        )
        assert plan_off.exact_candidates == {}

    def test_try_exact_match_reuses_and_strips_tags(self, tmp_path, rng):
        """_try_exact_match returns a valid seed, stripping final_unique_minimum."""
        glob = self._build_db(tmp_path, rng)
        _sub, exact = _discover_all_candidates(["Pt"] * 5, glob)
        rng2 = np.random.default_rng(0)
        cell_side = compute_cell_side(["Pt"] * 5)
        atoms = _try_exact_match(["Pt"] * 5, exact, rng2, cell_side=cell_side)
        assert atoms is not None
        assert len(atoms) == 5
        assert get_tag(atoms, "final_unique_minimum") is None
        assert get_tag(atoms, "scgo_reused_from_previous_search") is True
        assert atoms.info.get("scgo_validation_complete") is True
        assert np.allclose(np.diag(atoms.get_cell()), [cell_side] * 3)

        # Wrong composition yields no exact candidate.
        assert _try_exact_match(["Au"] * 2, exact, rng2, cell_side=15.0) is None

    def test_try_exact_match_clean_cell_and_strips_stale_state(self, rng):
        """_try_exact_match clears stale calc/constraints/PBC/run tags and centers in cubic cell."""
        pt5 = create_initial_cluster(["Pt"] * 5, mode="random_spherical", rng=rng)
        dirty = pt5.copy()
        dirty.set_cell([9.0, 11.0, 13.0])
        dirty.set_pbc([True, True, True])
        dirty.set_constraint(FixAtoms(indices=[0, 1]))
        dirty.calc = SinglePointCalculator(dirty, energy=-42.0)
        dirty.info["gaid"] = 99
        dirty.info["confid"] = 88
        dirty.info["relaxed"] = True
        set_tags(
            dirty,
            final_unique_minimum=True,
            final_id=7,
            potential_energy=-42.0,
            raw_score=42.0,
            relaxed=True,
            gaid=99,
            confid=88,
            systems_row_id=123,
            run_id="old_run",
            source_db="/old/path.db",
            scgo_source_db="/orig/run.db",
            scgo_source_run_id="run_001",
        )

        target_cell_side = 22.5
        reused = _try_exact_match(
            ["Pt"] * 5,
            {"Pt5": [(-42.0, dirty)]},
            np.random.default_rng(0),
            cell_side=target_cell_side,
        )
        assert reused is not None
        assert reused.calc is None
        assert reused.constraints == []
        assert not np.any(reused.get_pbc())
        assert np.allclose(reused.get_cell(), np.eye(3) * target_cell_side)
        assert np.allclose(
            reused.get_center_of_mass(), [target_cell_side / 2.0] * 3, atol=0.5
        )
        assert reused.info.get("scgo_validation_complete") is True

        # Only provenance tags remain; all stale run tags are stripped
        kvp = reused.info.get("key_value_pairs", {})
        assert set(kvp.keys()) == {
            "scgo_reused_from_previous_search",
            "scgo_source_db",
            "scgo_source_run_id",
        }
        assert kvp["scgo_reused_from_previous_search"] is True
        assert kvp["scgo_source_db"] == "/orig/run.db"
        assert kvp["scgo_source_run_id"] == "run_001"
        for stale_key in ("gaid", "confid", "relaxed", "final_id", "systems_row_id"):
            assert stale_key not in reused.info

    def test_plan_short_circuits_and_validates_allocations(self, rng, monkeypatch):
        """Verify n_atoms<=2 short-circuits, PG-filtered planning, and guards."""
        from scgo.initialization import initializers as init_mod
        from scgo.utils.phase_logging import InitDiagnosticsCollector

        # 1. n_atoms <= 2 skips DB and template discovery (with or without target_point_group)
        def _forbid_discovery(*_args, **_kwargs):
            raise AssertionError("Discovery should be skipped")

        with monkeypatch.context() as mp:
            mp.setattr(init_mod, "_discover_all_candidates", _forbid_discovery)
            mp.setattr(init_mod, "_prepare_template_candidates", _forbid_discovery)

            plan_dimer = plan_batch_initialization(["Pt", "Pt"], 3, rng, mode="smart")
            assert plan_dimer.allocations == [("random_spherical", None)] * 3
            assert plan_dimer.discovery_templates is None

            plan_dimer_pg = plan_batch_initialization(
                ["Pt", "Pt"], 3, rng, mode="smart", target_point_group="Dinfh"
            )
            assert plan_dimer_pg.allocations == [("random_spherical", None)] * 3
            assert plan_dimer_pg.discovery_templates is None

        # 2. target_point_group for n_atoms > 2 uses symmetry-aware discovery (not blind skip)
        plan_pg = plan_batch_initialization(
            ["Pt"] * 6, 4, rng, mode="smart", target_point_group="Oh"
        )
        assert len(plan_pg.allocations) == 4
        assert all(
            strat in {"random_spherical", "template"}
            for strat, _ in plan_pg.allocations
        )
        assert plan_pg.discovery_templates is not None

        # 3. Empty BatchInitPlan.allocation_for raises SCGOValidationError
        empty_plan = BatchInitPlan(
            allocations=[],
            discovery_templates=None,
            precomputed_candidates_by_formula={},
            valid_seed_combinations=[],
        )
        with pytest.raises(SCGOValidationError, match="no allocations"):
            empty_plan.allocation_for(0)

        # 4. Invalid allocation strategy raises SCGOValidationError
        with pytest.raises(SCGOValidationError, match="Unsupported strategy"):
            create_initial_cluster_batch(
                ["Pt"] * 4,
                n_structures=1,
                rng=rng,
                allocation=("bogus_strategy", None),
            )

        # 5. n_structures == 1 with emit_diagnostics=True clears InitDiagnosticsCollector
        #    even when a fallback was recorded during the single-structure call.
        InitDiagnosticsCollector.reset()
        exact_fallback_plan = BatchInitPlan(
            allocations=[("exact", None)],
            discovery_templates=None,
            precomputed_candidates_by_formula={},
            valid_seed_combinations=[],
        )
        create_initial_cluster(
            ["Pt"] * 4,
            rng=rng,
            mode="smart",
            plan=exact_fallback_plan,
            emit_diagnostics=True,
        )
        assert InitDiagnosticsCollector._fallback_records == []
        assert InitDiagnosticsCollector._placement_failures == []

    def test_template_batch_prepares_templates_once(self, rng, monkeypatch):
        """mode='template' batch prepares template candidates once, not n_structures times."""
        from scgo.initialization import initializers as init_mod

        calls = 0
        real_prepare = init_mod._prepare_template_candidates

        def _counting_prepare(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_prepare(*args, **kwargs)

        monkeypatch.setattr(init_mod, "_prepare_template_candidates", _counting_prepare)
        batch = create_initial_cluster_batch(
            ["Pt"] * 6,
            n_structures=5,
            rng=rng,
            mode="template",
            n_jobs=1,
        )
        assert len(batch) == 5
        assert calls == 1

    def test_gas_phase_exact_allocation_and_fallback(self, tmp_path, rng):
        """Explicit 'exact' allocation reuses a prior minimum; falls back if none."""
        db_rng, _ = create_paired_rngs(1)
        glob = self._build_db(tmp_path, db_rng)

        rng_a, rng_b = create_paired_rngs(123)
        reused = create_initial_cluster_batch(
            ["Pt"] * 5,
            n_structures=1,
            rng=rng_a,
            mode="smart",
            previous_search_glob=glob,
            allocation=("exact", None),
        )
        assert len(reused) == 1
        assert get_tag(reused[0], "scgo_reused_from_previous_search") is True
        assert get_tag(reused[0], "final_unique_minimum") is None

        # Deterministic for fixed rng seed (paired RNGs share the same state).
        reused2 = create_initial_cluster_batch(
            ["Pt"] * 5,
            n_structures=1,
            rng=rng_b,
            mode="smart",
            previous_search_glob=glob,
            allocation=("exact", None),
        )
        assert positions_equal(reused[0], reused2[0])

        # No DB: exact allocation degrades to a valid random_spherical cluster.
        no_db = create_initial_cluster_batch(
            ["Pt"] * 5,
            n_structures=1,
            rng=rng,
            mode="smart",
            previous_search_glob=str(tmp_path / "nope" / "**" / "*.db"),
            allocation=("exact", None),
        )
        assert len(no_db) == 1
        assert get_tag(no_db[0], "scgo_reused_from_previous_search") is None
        assert len(no_db[0]) == 5

    def test_smart_mix_includes_exact_seed(self, tmp_path, rng):
        """Across a smart batch, at least one structure reuses the exact minimum."""
        glob = self._build_db(tmp_path, rng)
        batch = create_initial_cluster_batch(
            ["Pt"] * 5,
            n_structures=60,
            rng=rng,
            mode="smart",
            previous_search_glob=glob,
        )
        assert len(batch) == 60
        # Exact-tier reused seeds must not leak the source final_unique_minimum tag;
        # sub-tier seeds from previous runs are untouched by this change.
        reused = [
            a for a in batch if get_tag(a, "scgo_reused_from_previous_search") is True
        ]
        assert len(reused) >= 1
        for a in reused:
            assert get_tag(a, "final_unique_minimum") is None


def test_unknown_element_lattice_constant_and_point_group_validation() -> None:
    """Unknown element raises SCGOValidationError; invalid Schoenflies & whitespace PG rejected."""
    from scgo.initialization.templates import _get_ase_lattice_constant
    from scgo.symmetry.policy import (
        require_point_group_label,
        resolve_active_point_group,
    )
    from scgo.symmetry.seed_symmetry import align_operations_to_target

    with pytest.raises(SCGOValidationError, match="Unknown element"):
        _get_ase_lattice_constant("Xx")

    for bad_pg in ("0h", "D1h", "C0v", "foobar"):
        with pytest.raises(SCGOValidationError, match="Invalid Schoenflies"):
            require_point_group_label(bad_pg)

    with pytest.raises(SCGOValidationError):
        resolve_active_point_group("   ")
    with pytest.raises(SCGOValidationError):
        resolve_active_point_group("")
    assert resolve_active_point_group(None) is None
    assert resolve_active_point_group("C1") is None
    assert resolve_active_point_group("td") == "Td"

    c2z = np.diag([-1.0, -1.0, 1.0])
    noisy_c2z = np.array(
        [[-0.9994, 0.034, 0.0], [-0.034, -0.9994, 0.0], [0.0, 0.0, 1.0]]
    )
    rot = align_operations_to_target(
        np.stack([np.eye(3), noisy_c2z]), np.stack([np.eye(3), c2z]), tol=0.05
    )
    assert rot is not None


def test_get_or_create_rotated_variants_does_not_leak_atoms_info_tags() -> None:
    """Rotation cache stores matrices only, never leaking Atoms.info tags across templates."""
    from scgo.initialization.templates import _get_or_create_rotated_variants
    from scgo.metadata.atoms import set_tags

    pos = [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.35, 2.34, 0.0]]
    first = Atoms("Pt3", positions=pos, cell=[12.0, 12.0, 12.0], pbc=False)
    first.center()
    first.info["template_type"] = "icosahedron"
    set_tags(first, point_group="Ih")

    variants_first = _get_or_create_rotated_variants(first, cell_side=12.0)
    assert variants_first
    variants_first[0].info["template_type"] = "mutated_tag"

    second = Atoms("Pt3", positions=pos, cell=[12.0, 12.0, 12.0], pbc=False)
    second.center()
    second.info["template_type"] = "symmetry:Ih"
    set_tags(second, point_group="Td")

    variants_second = _get_or_create_rotated_variants(second, cell_side=12.0)
    assert len(variants_second) == len(variants_first)
    for variant in variants_second:
        assert variant.info["template_type"] == "symmetry:Ih"
        assert get_tag(variant, "point_group") == "Td"


def test_deduplicate_template_structures_prefers_icosahedron_over_symmetry_ih() -> None:
    """Higher-weight classic polyhedron ('icosahedron') wins over 'symmetry:Ih' regardless of order."""
    from scgo.initialization.initializers import _deduplicate_template_structures

    pos = [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.35, 2.34, 0.0], [1.35, 0.78, 2.2]]
    sym_tmpl = Atoms("Pt4", positions=pos)
    sym_tmpl.info["template_type"] = "symmetry:Ih"

    ico_tmpl = Atoms("Pt4", positions=pos)
    ico_tmpl.info["template_type"] = "icosahedron"

    deduped = _deduplicate_template_structures([sym_tmpl, ico_tmpl])
    assert len(deduped) == 1
    assert deduped[0].info["template_type"] == "icosahedron"
