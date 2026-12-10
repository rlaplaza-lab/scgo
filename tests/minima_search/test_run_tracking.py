"""Tests for run tracking and result reuse functionality.

This module tests the ability to track runs with unique IDs and merge results
from multiple runs while ensuring no duplicates exist in the final output.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
from ase.calculators.emt import EMT

from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_PAIR_COR_MAX,
)
from scgo.database import (
    extract_minima_from_database_file,
    load_previous_run_results,
)
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.metadata.run_dir import (
    RunDirRecord,
    generate_run_id,
    get_run_directories,
    get_run_id_from_dir,
    load_run_dir_record,
    resolve_run_id_from_db_path,
    save_run_dir_record,
)
from scgo.minima_search import run_trials
from scgo.surface import make_defected_graphite_surface_config


def test_run_id_generation():
    """Test that run IDs are generated in correct format."""
    run_id = generate_run_id()
    assert run_id.startswith("run_")
    # Format: run_YYYYMMDD_HHMMSS_ffffff (e.g., run_20250124_143022_123456)
    assert re.match(r"^run_\d{8}_\d{6}_\d{6}$", run_id)

    # Test uniqueness (run_ids will be unique due to microsecond timestamp)
    run_ids = [generate_run_id() for _ in range(10)]
    # All should be unique due to microsecond granularity
    assert len(set(run_ids)) == 10


def test_run_id_from_directory():
    """Test extracting run ID from directory name."""
    assert (
        get_run_id_from_dir("run_20250124_143022_123456")
        == "run_20250124_143022_123456"
    )
    assert (
        get_run_id_from_dir("/path/to/run_20250124_143022_123456")
        == "run_20250124_143022_123456"
    )
    assert get_run_id_from_dir("not_a_run_dir") is None
    assert get_run_id_from_dir("run_incomplete") is None

    # Test: format should match timestamped run id pattern
    assert re.match(
        r"^run_\d{8}_\d{6}_\d{6}$", get_run_id_from_dir("run_20250124_143022_123456")
    )


def test_resolve_run_id_from_db_path_none_without_run_dir(tmp_path):
    db = tmp_path / "orphan" / "ga_go.db"
    db.parent.mkdir()
    db.write_text("")
    assert resolve_run_id_from_db_path(db) is None
    assert resolve_run_id_from_db_path(db, base_dir=tmp_path) is None

    run_id = "run_20240101_000000_abcdef"
    nested = tmp_path / run_id / "ga_go.db"
    nested.parent.mkdir()
    nested.write_text("")
    assert resolve_run_id_from_db_path(nested) == run_id


def test_save_and_load_metadata(tmp_path):
    """Round-trip ``metadata.json``: no legacy ``timestamp``, ``path_key`` persisted."""
    run_dir = str(tmp_path / "run_test")
    run_id = "run_20250124_143022_123456"

    metadata = {
        "path_key": "Pt3",
        "composition": ["Pt", "Pt", "Pt"],
        "params": {"test": "value"},
    }
    save_run_dir_record(run_dir, run_id, metadata)

    # Verify file exists
    metadata_file = Path(run_dir) / "metadata.json"
    assert metadata_file.exists()

    # Load and verify
    loaded = load_run_dir_record(run_dir)
    assert loaded is not None
    assert loaded.run_id == run_id
    assert loaded.path_key == "Pt3"
    assert loaded.composition == ["Pt", "Pt", "Pt"]
    assert loaded.params == {"test": "value"}

    with open(metadata_file) as f:
        raw = json.load(f)
    assert raw["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert raw["schema_version"] == 4
    assert isinstance(raw.get("scgo_version"), str) and raw["scgo_version"]
    assert isinstance(raw.get("python_version"), str) and raw["python_version"]
    assert isinstance(raw.get("created_at"), str) and raw["created_at"]
    assert raw["path_key"] == "Pt3"
    # ``created_at`` is the single timestamp; the legacy field is gone.
    assert "timestamp" not in raw


def test_from_dict_raises_on_missing_path_key(tmp_path):
    """Malformed records fail loudly; unreadable files still yield ``None``."""
    with pytest.raises(KeyError, match="path_key"):
        RunDirRecord.from_dict({"run_id": "run_20250124_143022_123456"})
    with pytest.raises(KeyError, match="run_id"):
        RunDirRecord.from_dict({"path_key": "Pt3"})
    with pytest.raises(
        TypeError, match="list indices must be integers or slices, not str"
    ):
        RunDirRecord.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    # Missing file -> None
    assert load_run_dir_record(str(tmp_path / "no_such_run")) is None

    # Unparseable JSON -> None
    bad_dir = tmp_path / "run_bad"
    bad_dir.mkdir()
    (bad_dir / "metadata.json").write_text("{not json", encoding="utf-8")
    assert load_run_dir_record(str(bad_dir)) is None

    # Well-formed JSON violating the schema -> raises
    broken_dir = tmp_path / "run_broken"
    broken_dir.mkdir()
    (broken_dir / "metadata.json").write_text(
        json.dumps({"run_id": "run_20250124_143022_123456"}), encoding="utf-8"
    )
    with pytest.raises(KeyError, match="path_key"):
        load_run_dir_record(str(broken_dir))


def test_slab_target_metadata(tmp_path, rng):
    """Slab-target runs record a non-empty ``formula`` equal to ``path_key``."""
    surface_config = make_defected_graphite_surface_config(
        slab_layers=2, slab_repeat_xy=1, n_vacancies=1, seed=0
    )
    output_dir = str(tmp_path / "defected_graphite_searches")
    run_id = "run_20250124_143022_123456"

    run_trials(
        composition=[],
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "niter_local_relaxation": 1,
            "population_size": 2,
            "system_type": "surface",
            "surface_config": surface_config,
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id=run_id,
        clean=True,
    )

    loaded = load_run_dir_record(str(Path(output_dir) / run_id))
    assert loaded is not None
    assert loaded.path_key, "path_key must be persisted and non-empty"
    assert loaded.formula, "slab-target formula must never be empty"
    assert loaded.formula == loaded.path_key
    assert loaded.path_key == surface_config.name == "defected_graphite"


def test_run_metadata_includes_run_params(tmp_path, rng):
    """Run_trials should write run parameters to metadata.json."""
    output_dir = str(tmp_path / "Pt3_searches")
    run_id = "run_20250124_143022_123456"

    run_trials(
        composition=["Pt", "Pt", "Pt"],
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 1,
            "niter_local_relaxation": 1,
            "system_type": "gas_cluster",
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id=run_id,
        clean=False,
    )

    loaded = load_run_dir_record(str(Path(output_dir) / run_id))
    assert loaded is not None
    assert isinstance(loaded.params, dict)
    assert loaded.params.get("global_optimizer") == "bh"
    assert loaded.params.get("validate_with_hessian") is False


def test_get_run_directories(tmp_path):
    """Test finding run directories."""
    # Create some directories
    (tmp_path / "run_20250124_143022_123456").mkdir()
    (tmp_path / "run_20250125_091500_654321").mkdir()
    (tmp_path / "not_a_run").mkdir()
    (tmp_path / "run_incomplete").mkdir()

    run_dirs = get_run_directories(str(tmp_path))
    assert len(run_dirs) == 2
    assert all(
        "run_20250124_143022_123456" in d or "run_20250125_091500_654321" in d
        for d in run_dirs
    )
    assert all(os.path.isdir(d) for d in run_dirs)


def test_extract_minima_from_database_file(tmp_path):
    """Test extracting minima from database file."""
    # This function is tested indirectly by test_load_previous_run_results
    # and test_result_merging_across_runs. Just verify it handles missing files gracefully.
    from scgo.database import extract_minima_from_database_file

    run_id = "run_20250124_143022_123456"

    # Test with non-existent database
    minima = extract_minima_from_database_file(str(tmp_path / "nonexistent.db"), run_id)
    assert minima == []

    # Full database testing is covered by integration tests


def test_extract_minima_persist_run_id_writes_to_db(test_database):
    """When persist=True, run_id should be written back into DB rows."""
    from scgo.database import extract_minima_from_database_file

    db_path = test_database
    run_id = "run_persist_001"

    # Ensure DB initially has no run_id stored in key_value_pairs
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT COUNT(*) FROM systems WHERE json_extract(key_value_pairs, '$.run_id') IS NOT NULL"
        )
        assert cur.fetchone()[0] == 0

    # Call with persist=True
    minima = extract_minima_from_database_file(db_path, run_id, persist=True)
    assert minima, "Expected minima to be returned from test DB"

    # At least one DB row should now contain the run_id in key_value_pairs
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT COUNT(*) FROM systems WHERE json_extract(key_value_pairs, '$.run_id') = ?",
            (run_id,),
        )
        assert cur.fetchone()[0] >= 1


def test_extract_minima_no_persist_leaves_db_unchanged(test_database):
    """Default (persist=False) should only annotate returned Atoms, not DB rows."""
    from scgo.database import extract_minima_from_database_file

    db_path = test_database
    run_id = "run_no_persist"

    # Call without persistence
    minima = extract_minima_from_database_file(db_path, run_id, persist=False)
    assert minima, "Expected minima to be returned from test DB"

    # DB should remain unchanged (no run_id written into key_value_pairs)
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT COUNT(*) FROM systems WHERE json_extract(key_value_pairs, '$.run_id') = ?",
            (run_id,),
        )
        assert cur.fetchone()[0] == 0


def test_load_previous_run_results(tmp_path):
    """Test loading results from previous runs."""
    # This function is tested more thoroughly by test_result_merging_across_runs
    # Here we just verify it handles empty directories and non-existent paths
    composition = ["Pt", "Pt", "Pt"]
    base_dir = tmp_path / "Pt3_searches"

    # Test with non-existent directory
    previous_minima = load_previous_run_results(
        str(base_dir), "bh_go.db", composition, "run_20250126_120000"
    )
    assert previous_minima == []

    # Test with empty directory
    base_dir.mkdir()
    previous_minima = load_previous_run_results(
        str(base_dir), "bh_go.db", composition, "run_20250126_120000"
    )
    assert previous_minima == []

    # Full database loading is tested by integration tests


def test_result_merging_across_runs(tmp_path, rng, pt4_tetrahedron, monkeypatch):
    """Results from two runs finding distinct Pt4 isomers are merged into 2 unique minima."""
    from ase import Atoms

    from scgo.minima_search import core as core_mod
    from tests.constants import EMT_PT2_BOND_ANG

    composition = ["Pt", "Pt", "Pt", "Pt"]
    output_dir = str(tmp_path / "Pt4_searches")

    square_planar = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [EMT_PT2_BOND_ANG, 0.0, 0.0],
            [EMT_PT2_BOND_ANG, EMT_PT2_BOND_ANG, 0.0],
            [0.0, EMT_PT2_BOND_ANG, 0.0],
        ],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    seeds = iter([pt4_tetrahedron.copy(), square_planar])
    monkeypatch.setattr(
        core_mod,
        "create_initial_cluster",
        lambda *_a, **_kw: next(seeds),
    )

    # First run: relaxes Pt4 tetrahedron (niter=0 -> pure local relaxation)
    results1 = run_trials(
        composition=composition,
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 1,
            "dr": 0.01,
            "temperature": 0.0,
            "niter_local_relaxation": 80,
            "system_type": "gas_cluster",
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_20250124_143022",
        clean=False,
    )
    assert len(results1) == 1

    # Second run: relaxes Pt4 square-planar isomer and merges Run 1 DB
    results2 = run_trials(
        composition=composition,
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 1,
            "dr": 0.01,
            "temperature": 0.0,
            "niter_local_relaxation": 80,
            "system_type": "gas_cluster",
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_20250125_091500",
        clean=False,
    )

    assert len(results2) == 2
    assert len(results2) > len(results1)

    final_dir = Path(output_dir) / "final_unique_minima"
    assert final_dir.exists(), "Expected final_unique_minima directory to exist"
    xyz_files = sorted(final_dir.glob("*.xyz"))
    assert len(xyz_files) == 2
    run_ids_in_files = {
        rid
        for xyz_file in xyz_files
        for rid in ("run_20250124_143022", "run_20250125_091500")
        if rid in xyz_file.name
    }
    assert run_ids_in_files == {"run_20250124_143022", "run_20250125_091500"}


def test_clean_mode(tmp_path, rng):
    """Test that clean mode ignores previous runs."""
    # EMT H–H is 0.78 Å, past the 1.2 cutoff, so this run passes a 1.6 factor.
    # The test exercises run_trials clean-mode logic, not a specific metal.
    composition = ["H", "H"]
    output_dir = str(tmp_path / "H2_searches")

    # First run
    run_trials(
        composition=composition,
        global_optimizer="simple",
        global_optimizer_kwargs={
            "niter": 1,
            "system_type": "gas_cluster",
            "connectivity_factor": 1.6,
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_20250124_143022",
        clean=False,
    )

    # Second run with clean=True (should ignore first run)
    results2 = run_trials(
        composition=composition,
        global_optimizer="simple",
        global_optimizer_kwargs={
            "niter": 1,
            "system_type": "gas_cluster",
            "connectivity_factor": 1.6,
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_20250125_091500",
        clean=True,  # Clean mode - ignore previous
    )

    # Should not load previous results when clean=True:
    # results, exported XYZ files, and summary must reference only the clean run.
    from scgo.metadata.atoms import get_tag

    assert results2, "Expected clean run to produce at least one minimum"
    for _energy, atoms in results2:
        assert get_tag(atoms, "run_id") == "run_20250125_091500"

    final_dir = Path(output_dir) / "final_unique_minima"
    xyz_files = list(final_dir.glob("*.xyz"))
    assert xyz_files, "Expected exported XYZ files for clean run"
    assert all("run_20250125_091500" in f.name for f in xyz_files)
    assert all("run_20250124_143022" not in f.name for f in xyz_files)

    summary = json.loads((Path(output_dir) / "results_summary.json").read_text())
    assert set(summary["minima_by_run"].keys()) == {"run_20250125_091500"}


def test_composition_isolation(tmp_path, rng):
    """Test that results from different compositions don't interfere."""
    # H2/H3 with a 1.6 factor so EMT's long H–H bond passes the gate; this exercises
    # composition-isolated output dirs, not a specific metal.
    run_trials(
        composition=["H", "H"],
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 2,
            "niter_local_relaxation": 20,
            "system_type": "gas_cluster",
            "connectivity_factor": 1.6,
        },
        output_dir=str(tmp_path / "H2_searches"),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_20250124_143022",
        clean=False,
    )

    run_trials(
        composition=["H", "H", "H"],
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "niter_local_relaxation": 20,
            "population_size": 4,
            "system_type": "gas_cluster",
            "connectivity_factor": 1.6,
        },
        output_dir=str(tmp_path / "H3_searches"),
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
        run_id="run_20250124_143022",
        clean=False,
    )

    h2_dir = tmp_path / "H2_searches"
    h3_dir = tmp_path / "H3_searches"
    assert h2_dir.exists()
    assert h3_dir.exists()

    h2_db = h2_dir / "run_20250124_143022" / "bh_go.db"
    h3_db = h3_dir / "run_20250124_143022" / "ga_go.db"
    assert h2_db.exists() and h3_db.exists(), (
        "Expected both H2 and H3 DB files to exist"
    )
    minima2 = extract_minima_from_database_file(str(h2_db), "run_20250124_143022")
    minima3 = extract_minima_from_database_file(str(h3_db), "run_20250124_143022")
    assert minima2 and minima3, "Expected minima entries in both databases"
    assert len(minima2[0][1]) == 2
    assert len(minima3[0][1]) == 3


# `test_xyz_file_naming_with_run_id` removed — filename/run-id assertions
# consolidated in `tests/minima_search/test_output.py::test_file_naming_convention` (preferred
# single source-of-truth). Keep mode-specific tests only when they exercise
# behavior not covered by the consolidated output tests.


def test_no_duplicates_across_runs(tmp_path):
    """Test that duplicate structures from different runs are filtered out."""
    from tests.helpers import create_paired_rngs

    # EMT H–H is 0.78 Å, past the 1.2 cutoff, so this run passes a 1.6 factor.
    # The test exercises cross-run dedup, not a specific metal.
    composition = ["H", "H"]
    output_dir = str(tmp_path / "H2_searches")

    # Create first run with known structure
    seed = 42
    rng1, rng2 = create_paired_rngs(seed)
    _results1 = run_trials(
        composition=composition,
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 5,
            "niter_local_relaxation": 10,
            "system_type": "gas_cluster",
            "connectivity_factor": 1.6,
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng1,
        verbosity=0,
        run_id="run_20250124_143022",
        clean=False,
    )

    # Create second run with same seed (may produce similar/duplicate structures)
    results2 = run_trials(
        composition=composition,
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 5,
            "niter_local_relaxation": 10,
            "system_type": "gas_cluster",
            "connectivity_factor": 1.6,
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng2,
        verbosity=0,
        run_id="run_20250125_091500",
        clean=False,  # Should merge with first run
    )

    # Check final_unique_minima for duplicates
    final_dir = Path(output_dir) / "final_unique_minima"
    assert final_dir.exists(), "Expected final_unique_minima directory to exist"
    assert results2, "Expected results from second run"
    xyz_files = list(final_dir.glob("*.xyz"))

    # Load all structures and check for duplicates
    from ase.io import read

    from scgo.metadata.atoms import get_tag
    from scgo.utils.comparators import PureInteratomicDistanceComparator

    assert xyz_files, "Expected at least one exported XYZ file"
    structures = [read(str(xyz_file)) for xyz_file in xyz_files]

    # Check that no two structures are identical
    # Use PureInteratomicDistanceComparator (doesn't require calculator)
    # since atoms from XYZ files don't have calculators attached
    structural_comparator = PureInteratomicDistanceComparator(
        n_top=2,
        tol=DEFAULT_COMPARATOR_TOL,
        pair_cor_max=DEFAULT_PAIR_COR_MAX,
        dE=DEFAULT_ENERGY_TOLERANCE,
        mic=False,
    )

    def _exported_energy(atoms_obj) -> float | None:
        energy = atoms_obj.info.get("energy")
        if energy is None:
            energy = get_tag(atoms_obj, "raw_score")
        return None if energy is None else float(energy)

    for i, atoms1 in enumerate(structures):
        energy1 = _exported_energy(atoms1)
        assert energy1 is not None, (
            f"Missing energy metadata in exported XYZ: {xyz_files[i].name}"
        )
        for j, atoms2 in enumerate(structures[i + 1 :], start=i + 1):
            energy2 = _exported_energy(atoms2)
            assert energy2 is not None, (
                f"Missing energy metadata in exported XYZ: {xyz_files[j].name}"
            )
            # Check for duplicates (structural similarity + energy similarity)
            assert not (
                structural_comparator.looks_like(atoms1, atoms2)
                and abs(energy1 - energy2) < DEFAULT_ENERGY_TOLERANCE
            ), (
                f"Found duplicate structures: {xyz_files[i].name} and {xyz_files[j].name}"
            )


def test_campaign_run_id_consistency(tmp_path):
    """Test that campaign functions generate consistent run IDs."""
    from scgo.runner_api import build_one_element_compositions
    from scgo.runner_go import _run_go_campaign_compositions
    from scgo.utils.run_helpers import initialize_params

    params = initialize_params(
        {
            "calculator": "EMT",
            "optimizer_params": {
                "bh": {"niter": 1, "niter_local_relaxation": 2},
            },
        }
    )

    campaign_dir = tmp_path / "campaign"
    # Run campaign (clean=True to avoid conflicts with previous runs)
    _results = _run_go_campaign_compositions(
        build_one_element_compositions("Pt", 2, 3),
        system_type="gas_cluster",
        params=params,
        seed=42,
        verbosity=0,
        clean=True,
        output_dir=str(campaign_dir),
    )

    # Check that BOTH compositions exist and share the exact same run_id
    pt2_dir = campaign_dir / "Pt2_searches"
    pt3_dir = campaign_dir / "Pt3_searches"
    assert pt2_dir.exists(), "Expected Pt2_searches directory to exist"
    assert pt3_dir.exists(), "Expected Pt3_searches directory to exist"
    pt2_run_dirs = get_run_directories(str(pt2_dir))
    pt3_run_dirs = get_run_directories(str(pt3_dir))
    assert len(pt2_run_dirs) == 1
    assert len(pt3_run_dirs) == 1
    pt2_run_id = get_run_id_from_dir(pt2_run_dirs[0])
    pt3_run_id = get_run_id_from_dir(pt3_run_dirs[0])
    assert pt2_run_id is not None
    assert pt2_run_id == pt3_run_id
