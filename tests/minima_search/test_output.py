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


@pytest.mark.parametrize(
    ("symbols", "tags", "positions"),
    [
        pytest.param(["Pt"], {}, None, id="pt1"),
        pytest.param(
            ["Pt", "Pt"],
            {
                "raw_score": -10.0,
                "run_id": "run_20250124_143022_123456",
                "optimizer": "bh",
            },
            [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
            id="pt2_tagged",
        ),
        pytest.param(
            ["Pt", "Pt", "Pt"],
            {"raw_score": -15.5},
            [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
            id="pt3_scored",
        ),
        pytest.param(["Pt"] * 4, {}, None, id="pt4"),
        pytest.param(["Pt"] * 5, {}, None, id="pt5"),
        pytest.param(
            ["Au", "Au", "Pt", "Pt"],
            {"raw_score": -20.0},
            None,
            id="au2pt2_bimetallic",
        ),
    ],
)
def test_xyz_file_export_round_trip(tmp_path, rng, symbols, tags, positions):
    """SCGO XYZ export writes UTF-8 extended-XYZ preserving symbols, coordinates, and tags."""
    if positions is not None:
        atoms = Atoms(symbols=symbols, positions=positions)
    else:
        atoms = create_initial_cluster(symbols, rng=rng)
    atoms.calc = EMT()
    if tags:
        set_tags(atoms, **tags)

    xyz_path = tmp_path / "export.xyz"
    atomic_write_xyz(str(xyz_path), prepare_atoms_for_xyz_export(atoms))

    content = xyz_path.read_text(encoding="utf-8")
    assert str(len(symbols)) in content.splitlines()[0]

    loaded = read(str(xyz_path))
    assert len(loaded) == len(symbols)
    assert loaded.get_chemical_symbols() == symbols
    loaded_pos = loaded.get_positions()
    assert np.all(np.isfinite(loaded_pos))
    assert np.allclose(loaded_pos, atoms.get_positions())
    for key, expected in tags.items():
        got = get_tag(loaded, key)
        if isinstance(expected, float):
            assert float(got) == pytest.approx(expected)
        else:
            assert got == expected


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
            "n_jobs_population_init": 1,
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
