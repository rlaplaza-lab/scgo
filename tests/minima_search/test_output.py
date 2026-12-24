"""Tests for file I/O, XYZ format, and directory structure validation.

These tests verify that output files are generated correctly with proper
formatting and that directory structures are created as expected.
"""

import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.io import read

from scgo.initialization import create_initial_cluster
from scgo.metadata.atoms import get_tag, set_tags
from scgo.minima_search import run_trials
from scgo.utils.atomic_json import atomic_write_xyz
from scgo.utils.helpers import prepare_atoms_for_xyz_export


def test_xyz_file_format_validation(tmp_path, pt2_with_calc):
    """Test that SCGO XYZ export writes readable extended-XYZ with metadata."""
    atoms = pt2_with_calc.copy()
    set_tags(atoms, raw_score=-10.0, run_id="run_20250124_143022_123456")

    xyz_path = tmp_path / "test.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    assert xyz_path.exists()

    read_atoms = read(str(xyz_path))

    assert len(read_atoms) == 2
    assert read_atoms.get_chemical_symbols() == ["Pt", "Pt"]
    assert np.allclose(read_atoms.get_positions(), atoms.get_positions())
    assert get_tag(read_atoms, "run_id") == "run_20250124_143022_123456"
    assert float(get_tag(read_atoms, "raw_score")) == pytest.approx(-10.0)


def test_xyz_file_energy_comment_format(tmp_path, pt3_with_calc):
    """Test that SCGO XYZ export preserves energy/raw_score metadata."""
    atoms = pt3_with_calc.copy()
    set_tags(atoms, raw_score=-15.5)

    xyz_path = tmp_path / "test_energy.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    read_atoms = read(str(xyz_path))
    assert len(read_atoms) == 3
    assert read_atoms.get_chemical_symbols() == ["Pt", "Pt", "Pt"]
    assert np.allclose(read_atoms.get_positions(), atoms.get_positions())
    assert float(get_tag(read_atoms, "raw_score")) == pytest.approx(-15.5)


def test_xyz_file_provenance_tracking(tmp_path, pt2_with_calc):
    """Test that SCGO XYZ export round-trips provenance tags."""
    atoms = pt2_with_calc.copy()
    set_tags(
        atoms,
        raw_score=-10.0,
        run_id="run_20250124_143022_123456",
        optimizer="bh",
    )

    xyz_path = tmp_path / "test_provenance.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    read_atoms = read(str(xyz_path))
    assert len(read_atoms) == 2
    assert read_atoms.get_chemical_symbols() == ["Pt", "Pt"]
    assert np.allclose(read_atoms.get_positions(), atoms.get_positions())
    assert get_tag(read_atoms, "run_id") == "run_20250124_143022_123456"
    assert get_tag(read_atoms, "optimizer") == "bh"


def test_bh_run_trials_directory_files_and_db_output(tmp_path, rng):
    """Verify BH run_trials directory layout, permissions, XYZ naming, and SQLite DB."""
    from scgo.metadata.run_dir import get_run_directories

    comp = ["Pt", "Pt"]
    output_dir = str(tmp_path / "bh_output_test")

    results = run_trials(
        composition=comp,
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 2,
            "niter_local_relaxation": 3,
            "system_type": "gas_cluster",
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
    )

    assert len(results) >= 1
    assert os.path.exists(output_dir)
    assert os.access(output_dir, os.W_OK)

    run_dirs = get_run_directories(output_dir)
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert os.path.exists(run_dir)
    assert os.access(run_dir, os.W_OK)

    xyz_dir = os.path.join(output_dir, "final_unique_minima")
    assert os.path.exists(xyz_dir)
    assert os.access(xyz_dir, os.W_OK)

    xyz_files = list(Path(xyz_dir).glob("*.xyz"))
    assert len(xyz_files) >= 1
    filename = xyz_files[0].name
    assert "minimum_" in filename
    assert "run_" in filename
    assert filename.endswith(".xyz")
    assert "Pt2" in filename

    bh_db_path = os.path.join(run_dir, "bh_go.db")
    assert os.path.exists(bh_db_path)
    file_size = os.path.getsize(bh_db_path)
    assert 1000 < file_size < 10 * 1024 * 1024

    with sqlite3.connect(bh_db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        assert "systems" in tables


def test_ga_database_file_creation(tmp_path, rng):
    """Test that GA database files are created correctly."""
    comp = ["Pt", "Pt", "Pt"]
    output_dir = str(tmp_path / "ga_db_test")

    # Run GA trial
    run_trials(
        composition=comp,
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "population_size": 4,
            "niter_local_relaxation": 2,
            "n_jobs_population_init": -2,
            "system_type": "gas_cluster",
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
    )

    # Check GA database (new structure: run_*/)
    from scgo.metadata.run_dir import get_run_directories

    run_dirs = get_run_directories(output_dir)
    assert len(run_dirs) > 0
    run_dir = run_dirs[0]
    ga_db_path = os.path.join(run_dir, "ga_go.db")
    assert os.path.exists(ga_db_path)

    # Verify it's a valid SQLite database
    with sqlite3.connect(ga_db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        assert "systems" in tables

    # Check population log file
    pop_log_path = os.path.join(run_dir, "population.log")
    assert os.path.exists(pop_log_path)


@pytest.mark.parametrize("n_atoms", [1, 2, 3, 4, 5])
def test_xyz_file_atom_count_validation(tmp_path, rng, n_atoms):
    """Test that XYZ files contain correct number of atoms."""
    comp = ["Pt"] * n_atoms
    atoms = create_initial_cluster(comp, rng=rng)
    atoms.calc = EMT()

    xyz_path = tmp_path / f"test_{n_atoms}.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    # Read back and verify atom count
    read_atoms = read(str(xyz_path))
    assert len(read_atoms) == n_atoms
    assert read_atoms.get_chemical_symbols() == ["Pt"] * n_atoms


def test_xyz_file_coordinate_validation(tmp_path, pt3_with_calc):
    """Test that XYZ files contain reasonable coordinates."""
    atoms = pt3_with_calc.copy()

    xyz_path = tmp_path / "test_coords.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    # Read back and verify coordinates
    read_atoms = read(str(xyz_path))
    positions = read_atoms.get_positions()

    # Check that coordinates are reasonable
    assert np.all(np.isfinite(positions))  # No NaN or Inf
    assert np.all(positions > -100)  # Not too negative
    assert np.all(positions < 100)  # Not too large

    # Check that original positions are preserved
    assert np.allclose(positions, atoms.get_positions())


def test_xyz_file_with_bimetallic_clusters(tmp_path, au2pt2_atoms):
    """Test XYZ file generation for bimetallic clusters."""
    atoms = au2pt2_atoms.copy()
    atoms.calc = EMT()
    from scgo.metadata.atoms import set_tags

    set_tags(atoms, raw_score=-20.0)

    xyz_path = tmp_path / "test_bimetallic.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    # Read back and verify
    read_atoms = read(str(xyz_path))
    assert len(read_atoms) == 4
    assert set(read_atoms.get_chemical_symbols()) == {"Au", "Pt"}
    assert read_atoms.get_chemical_symbols().count("Au") == 2
    assert read_atoms.get_chemical_symbols().count("Pt") == 2


def test_xyz_file_encoding(tmp_path):
    """Test that XYZ files are written with correct encoding."""
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    atoms.calc = EMT()
    from scgo.metadata.atoms import set_tags

    set_tags(atoms, raw_score=-10.0)

    xyz_path = tmp_path / "test_encoding.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    # Verify file can be read with UTF-8 encoding
    with open(xyz_path, encoding="utf-8") as f:
        content = f.read()
        assert "Pt" in content
        assert "2" in content  # Number of atoms


def test_empty_results_handling(tmp_path, rng, monkeypatch):
    """Test directory structure and empty final_unique_minima when no minima are found."""
    from scgo.metadata.run_dir import get_run_directories
    from scgo.minima_search import core as core_mod

    monkeypatch.setattr(core_mod, "scgo", lambda **_kw: [])

    output_dir = str(tmp_path / "empty_test")
    results = run_trials(
        composition=["Pt"],
        global_optimizer="simple",
        global_optimizer_kwargs={
            "niter": 1,
            "system_type": "gas_cluster",
        },
        output_dir=output_dir,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        rng=rng,
        verbosity=0,
    )

    assert results == []
    assert os.path.exists(output_dir)
    run_dirs = get_run_directories(output_dir)
    assert len(run_dirs) == 1
    assert os.path.exists(run_dirs[0])
    final_dir = Path(output_dir) / "final_unique_minima"
    assert final_dir.exists()
    assert list(final_dir.glob("*.xyz")) == []


def test_final_xyz_is_canonicalized_before_write(tmp_path, rng, monkeypatch):
    """Final minima export should use canonical storage-frame normalization."""
    from scgo.metadata.atoms import set_tags
    from scgo.minima_search import core as core_mod

    atoms = Atoms(
        "Pt2",
        positions=[[1.0, 2.0, 3.0], [3.5, 2.0, 3.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    set_tags(atoms, raw_score=-1.0, run_id="run_test")

    def fake_scgo(**kwargs):
        return [(-1.0, atoms.copy())]

    monkeypatch.setattr(core_mod, "scgo", fake_scgo)

    output_dir = str(tmp_path / "canonical_output")
    run_trials(
        composition=["Pt", "Pt"],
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
    )

    xyz_files = sorted((Path(output_dir) / "final_unique_minima").glob("*.xyz"))
    assert xyz_files
    out_atoms = read(str(xyz_files[0]))
    np.testing.assert_allclose(
        out_atoms.get_center_of_mass(), [5.0, 5.0, 5.0], atol=1e-8
    )


def test_stale_surface_metadata_caught_by_loader_and_final_write(
    tmp_path, rng, monkeypatch
):
    """F2: SCGOValidationError from stale surface metadata is caught by handlers."""
    from ase.db import connect

    from scgo.exceptions import SCGOValidationError
    from scgo.minima_search import core as core_mod
    from scgo.ts_search.transition_state_io import load_minima_by_composition

    # 1. load_minima_by_composition warns and skips corrupt DB instead of crashing
    db_dir = tmp_path / "db_root" / "run_001"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "minima.db"
    stale = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    set_tags(
        stale,
        system_type="surface_cluster",
        n_slab_atoms=0,
        raw_score=-1.0,
        relaxed=1,
    )
    with connect(str(db_path)) as db:
        db.write(stale, **stale.info["key_value_pairs"])

    loaded = load_minima_by_composition(str(tmp_path / "db_root"), ["Pt", "Pt"])
    assert loaded.get("Pt2", []) == []

    # 2. run_trials honors allow_metadata_mismatch=True and raises on False
    def fake_scgo(**kwargs):
        return [(-1.0, stale.copy())]

    monkeypatch.setattr(core_mod, "scgo", fake_scgo)

    with pytest.raises(SCGOValidationError, match="Refusing to write minimum"):
        run_trials(
            composition=["Pt", "Pt"],
            global_optimizer="bh",
            global_optimizer_kwargs={
                "niter": 1,
                "niter_local_relaxation": 1,
                "system_type": "gas_cluster",
            },
            output_dir=str(tmp_path / "out_false"),
            calculator_for_global_optimization=EMT(),
            validate_with_hessian=False,
            allow_metadata_mismatch=False,
            rng=rng,
        )

    out_true = str(tmp_path / "out_true")
    run_trials(
        composition=["Pt", "Pt"],
        global_optimizer="bh",
        global_optimizer_kwargs={
            "niter": 1,
            "niter_local_relaxation": 1,
            "system_type": "gas_cluster",
        },
        output_dir=out_true,
        calculator_for_global_optimization=EMT(),
        validate_with_hessian=False,
        allow_metadata_mismatch=True,
        rng=rng,
    )
    assert list((Path(out_true) / "final_unique_minima").glob("*.xyz"))
