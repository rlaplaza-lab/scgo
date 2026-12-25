import json
import os
from pathlib import Path

import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read as ase_read

from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.surface.config import SurfaceSystemConfig
from scgo.ts_search.neb_checkpoint import (
    _load_completed_neb_result_with_meta,
    resume_completed_pair,
    save_neb_result,
)
from scgo.ts_search.transition_state_io import write_final_unique_ts
from tests.helpers import create_preparedb, mark_test_minima_as_final


def _make_ts_result(
    *,
    pair_id: str,
    raw_score: float,
    ts_energy: float,
    barrier_height: float,
    n_imaginary_modes: int | None = 1,
):
    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    a.info.setdefault("key_value_pairs", {})["raw_score"] = raw_score
    return {
        "pair_id": pair_id,
        "status": "success",
        "neb_converged": True,
        "transition_state": a,
        "ts_energy": ts_energy,
        "barrier_height": barrier_height,
        "n_imaginary_modes": n_imaginary_modes,
    }


def test_write_final_unique_ts_dedup(tmp_path):
    # Two identical TSs for the *same* minima-pair should be deduplicated to one.
    ts_results = [
        _make_ts_result(
            pair_id="0_1", raw_score=-0.5, ts_energy=0.5, barrier_height=0.2
        ),
        _make_ts_result(
            pair_id="0_1", raw_score=-0.51, ts_energy=0.51, barrier_height=0.21
        ),
    ]

    composition = ["Pt", "Pt"]
    out = str(tmp_path / "Pt2_ts_results")
    os.makedirs(out, exist_ok=True)

    summary = write_final_unique_ts(ts_results, out, composition, energy_tolerance=0.05)

    # Expect one unique TS written
    assert isinstance(summary, list)
    assert len(summary) == 1
    assert len(summary[0]["connected_edges"]) == 1
    assert summary[0]["connected_edges"][0]["pair_id"] == "0_1"

    final_dir = Path(out) / "final_unique_ts"
    assert final_dir.exists()

    # JSON summary file exists
    json_path = final_dir / "final_unique_ts_summary.json"
    assert json_path.exists()
    with open(json_path) as f:
        data = json.load(f)
    assert data["formula"] == "Pt2"
    assert len(data["unique_ts"]) == 1


def test_write_final_unique_ts_keeps_similar_ts_across_different_pairs(tmp_path):
    # Identical TS geometries for different minima pairs merge into one unique TS
    # with both edges recorded in connected_edges.
    ts_results = [
        _make_ts_result(
            pair_id="0_1", raw_score=-0.5, ts_energy=0.5, barrier_height=0.2
        ),
        _make_ts_result(
            pair_id="1_2", raw_score=-0.51, ts_energy=0.51, barrier_height=0.21
        ),
    ]

    composition = ["Pt", "Pt"]
    out = str(tmp_path / "Pt2_ts_results")
    os.makedirs(out, exist_ok=True)

    summary = write_final_unique_ts(ts_results, out, composition, energy_tolerance=0.05)

    assert isinstance(summary, list)
    assert len(summary) == 1
    entry = summary[0]
    assert len(entry["connected_edges"]) == 2
    assert set(entry["connected_minima"]) == {0, 1, 2}
    pair_ids = {e["pair_id"] for e in entry["connected_edges"]}
    assert pair_ids == {"0_1", "1_2"}
    final_dir = Path(out) / "final_unique_ts"
    assert final_dir.exists()
    xyz_files = list(final_dir.glob("*.xyz"))
    assert len(xyz_files) == 1
    assert xyz_files[0].name == "Pt2_ts_01.xyz"
    json_path = final_dir / "final_unique_ts_summary.json"
    assert json_path.exists()
    with open(json_path) as f:
        data = json.load(f)
    assert data["formula"] == "Pt2"
    assert len(data["unique_ts"]) == 1
    assert len(data["unique_ts"][0]["connected_edges"]) == 2


def test_write_final_unique_ts_ignores_fixed_slab_atom_differences(tmp_path):
    ts1 = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.6, 1.0, 0.0], [0.6, 0.4, 1.8]],
    )
    ts1.set_constraint(FixAtoms(indices=[0, 1, 2]))
    ts1.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5
    ts2 = ts1.copy()
    ts2.set_constraint(FixAtoms(indices=[0, 1, 2]))
    pos = ts2.get_positions()
    pos[:3, 0] += 0.45
    ts2.set_positions(pos)
    ts2.info.setdefault("key_value_pairs", {})["raw_score"] = -0.51

    ts_results = [
        {
            "pair_id": "0_1",
            "status": "success",
            "neb_converged": True,
            "transition_state": ts1,
            "ts_energy": 0.5,
            "barrier_height": 0.2,
            "n_imaginary_modes": 1,
        },
        {
            "pair_id": "1_2",
            "status": "success",
            "neb_converged": True,
            "transition_state": ts2,
            "ts_energy": 0.51,
            "barrier_height": 0.21,
            "n_imaginary_modes": 1,
        },
    ]

    out = str(tmp_path / "Pt4_ts_results")
    os.makedirs(out, exist_ok=True)
    summary = write_final_unique_ts(ts_results, out, ["Pt", "Pt", "Pt", "Pt"])
    assert len(summary) == 1
    assert {edge["pair_id"] for edge in summary[0]["connected_edges"]} == {"0_1", "1_2"}


def test_write_final_unique_ts_surface_aware_keeps_absolute_positions(tmp_path):
    ts = Atoms(
        "Pt3",
        positions=[[5.0, 5.0, 0.0], [6.2, 5.0, 0.0], [5.6, 5.4, 1.8]],
        cell=[12.0, 12.0, 16.0],
        pbc=[True, True, False],
    )
    ts_results = [
        {
            "pair_id": "0_1",
            "status": "success",
            "neb_converged": True,
            "transition_state": ts,
            "ts_energy": 0.5,
            "barrier_height": 0.2,
            "n_imaginary_modes": 1,
        }
    ]
    out = str(tmp_path / "Pt3_ts_results")
    os.makedirs(out, exist_ok=True)
    write_final_unique_ts(
        ts_results,
        out,
        ["Pt", "Pt", "Pt"],
        surface_aware=True,
    )
    written = ase_read(Path(out) / "final_unique_ts" / "Pt3_ts_01_pair_0_1.xyz")
    assert written.positions == pytest.approx(ts.positions)


@pytest.mark.parametrize(
    "pair, expected",
    [
        ("0_1", (0, 1)),
        ("10_20", (10, 20)),
        ("12_345", (12, 345)),
    ],
)
def test_validate_pair_id_valid(pair, expected):
    from scgo.utils.helpers import validate_pair_id

    assert validate_pair_id(pair) == expected


@pytest.mark.parametrize("bad", ["", "a_b", "1_", "_2", "1-2", "bad", None])
def test_validate_pair_id_invalid(bad):
    from scgo.utils.helpers import validate_pair_id

    with pytest.raises(SCGOValidationError, match="Invalid pair_id"):
        validate_pair_id(bad)


def test_write_final_unique_ts_rejects_malformed_pair_id(tmp_path):
    ts_results = [
        _make_ts_result(
            pair_id="bad_pair", raw_score=-0.5, ts_energy=0.5, barrier_height=0.2
        )
    ]
    out = str(tmp_path / "Pt2_ts_results")
    os.makedirs(out, exist_ok=True)
    with pytest.raises(SCGOValidationError, match="Invalid pair_id"):
        write_final_unique_ts(ts_results, out, ["Pt", "Pt"])


def test_add_ts_to_database_persists_marker(tmp_path):
    """Verify add_ts_to_database writes a persistent DB marker so TS entries
    can be reliably detected by tests and downstream tooling.
    """
    from scgo.database import get_connection
    from scgo.metadata.atoms import get_tag
    from scgo.ts_search.ts_network import add_ts_to_database

    db_file = tmp_path / "minima.db"

    # Prepare a minima database
    db = create_preparedb(Atoms("Pt2"), db_file, population_size=10)

    # Insert one relaxed candidate so DB schema/tables exist and DB is usable
    a = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5
    a.info["confid"] = 1
    db.add_unrelaxed_candidate(a, description="Pt2_test")

    # Move candidate to relaxed state (simplest route via DataConnection)
    from ase_ga.data import DataConnection

    da = DataConnection(str(db_file))
    if da.get_number_of_unrelaxed_candidates() > 0:
        cand = da.get_an_unrelaxed_candidate()
        cand.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5
        da.add_relaxed_step(cand)

    # Add scgo_metadata so DB has a consistent schema (mark_test_minima_as_final
    # also adds scgo_metadata for discovery).
    mark_test_minima_as_final(db_file)

    # Add TS to DB (include run provenance so DB row should persist it)
    ts = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    ts.info.setdefault("key_value_pairs", {})["run_id"] = "run_ts_001"

    ep = [
        {"run_id": "run_A", "systems_row_id": 3},
        {"run_id": "run_A", "systems_row_id": 5},
    ]
    success = add_ts_to_database(
        ts_structure=ts,
        ts_energy=0.5,
        minima_idx_1=0,
        minima_idx_2=1,
        db_file=str(db_file),
        pair_id="0_1",
        barrier_height=0.1,
        endpoint_provenance=ep,
    )

    assert success is True

    # Verify DB contains an entry with the persistent TS marker and expected raw_score
    with get_connection(str(db_file)) as da_read:
        rows = da_read.get_all_relaxed_candidates()

    # Prefer get_tag for decoded structure tags
    ts_rows = [r for r in rows if get_tag(r, "is_transition_state")]

    assert len(ts_rows) == 1

    ts_row = ts_rows[0]
    assert get_tag(ts_row, "is_transition_state") is True
    assert get_tag(ts_row, "ts_neb_converged") is True
    assert get_tag(ts_row, "final_unique_ts") is not True
    assert abs(float(get_tag(ts_row, "raw_score", 0.0)) + 0.5) < 1e-6
    assert get_tag(ts_row, "run_id") == "run_ts_001"
    assert get_tag(ts_row, "ts_pair_id") == "0_1"
    assert get_tag(ts_row, "pair_id") == "0_1"

    prov = get_tag(ts_row, "ts_endpoint_provenance_json")
    assert prov is not None
    assert prov == ep


def test_add_ts_to_database_returns_false_on_write_error(monkeypatch, tmp_path, caplog):
    import sqlite3
    from contextlib import contextmanager

    from scgo.ts_search.ts_network import add_ts_to_database

    # Simulate DB write failure inside DataConnection.add_relaxed_candidate.
    @contextmanager
    def fake_get_connection(db_file, **kwargs):
        class FakeDataConnection:
            def add_relaxed_candidate(self, atoms):
                raise sqlite3.OperationalError("simulated write lock")

        yield FakeDataConnection()

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.get_connection",
        fake_get_connection,
    )

    # Ensure the file exists so the function proceeds to DB write logic
    (tmp_path / "minima.db").write_text("")

    caplog.set_level("ERROR")

    ts = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    success = add_ts_to_database(
        ts_structure=ts,
        ts_energy=0.5,
        minima_idx_1=0,
        minima_idx_2=1,
        db_file=str(tmp_path / "minima.db"),
        pair_id="0_1",
        barrier_height=0.1,
    )

    assert success is False
    assert "Error adding TS 0_1 to database" in caplog.text


def test_run_transition_state_search_skips_tagging_when_no_db(
    monkeypatch, caplog, capsys, tmp_path
):
    """When no run_*/**/*.db files are present, tagging should be skipped and a
    warning should be logged; `add_ts_to_database` must not be called."""
    from scgo.ts_search.transition_state_run import run_transition_state_search

    # Fake minima loader: two minima with provenance that reference a missing DB
    def fake_load_minima_by_composition(_ts_output_dir, _composition, **_kwargs):
        a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
        a.info.setdefault("key_value_pairs", {})["source_db"] = "missing.db"
        return {"Pt2": [(0.0, a.copy()), (0.1, a.copy())]}

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.load_minima_by_composition",
        fake_load_minima_by_composition,
    )

    # Force one pair and short-circuit heavy NEB work
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.select_structure_pairs",
        lambda minima, **kwargs: [(0, 1)],
    )

    def fake_find_transition_state(*args, **kwargs):
        return {
            "pair_id": "0_1",
            "status": "success",
            "transition_state": Atoms("Pt2"),
            "ts_energy": 0.5,
            "barrier_height": 0.1,
            "neb_converged": True,
            "n_images": 5,
            "reactant_energy": 0.0,
            "product_energy": 0.1,
            "n_imaginary_modes": 1,
        }

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_neb_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_transition_state_results",
        lambda *a, **k: None,
    )

    # No DB files discovered under run_* -> empty discovery list
    monkeypatch.setattr(
        "scgo.ts_search.ts_network.list_discovered_db_paths_with_run",
        lambda *a, **k: [],
    )

    called = []

    def fake_add_ts_to_database(**kwargs):
        called.append(kwargs)
        return True

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.add_ts_to_database",
        fake_add_ts_to_database,
    )

    caplog.set_level("WARNING")

    run_transition_state_search(
        ["Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        tag_ts_in_db=True,
        verbosity=2,
        dedupe_minima=False,
    )

    # add_ts_to_database should not be called because no candidate DB was found
    assert called == []

    captured = capsys.readouterr()
    assert "No minima DB found to tag TS" in captured.out


def test_run_transition_state_search_records_minima_provenance(monkeypatch, tmp_path):
    """Ensure TS tagging writes explicit minima provenance (source DB and ids).

    This verifies the provenance enrichment added before calling
    `add_ts_to_database` so downstream consumers can locate the endpoint minima
    unambiguously.
    """
    from ase import Atoms

    from scgo.metadata.atoms import get_tag
    from scgo.ts_search.transition_state_run import run_transition_state_search

    # Fake minima loader: two minima with provenance referencing a DB basename
    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    a.info.setdefault("key_value_pairs", {})["source_db"] = "candidates.db"
    a.info.setdefault("key_value_pairs", {})["confid"] = 11
    a.info.setdefault("key_value_pairs", {})["unique_id"] = "min_11"

    # Create a *separate* Atoms instance so provenance dicts are independent
    b = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    b.info.setdefault("key_value_pairs", {})["source_db"] = "candidates.db"
    b.info.setdefault("key_value_pairs", {})["confid"] = 22
    b.info.setdefault("key_value_pairs", {})["unique_id"] = "min_22"

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.load_minima_by_composition",
        lambda _ts_output_dir, _composition, **_kwargs: {
            "Pt2": [(0.0, a.copy()), (0.1, b.copy())]
        },
    )

    # Force a single pair and short-circuit heavy NEB work
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.select_structure_pairs",
        lambda minima, **kwargs: [(0, 1)],
    )

    def fake_find_transition_state(*args, **kwargs):
        return {
            "pair_id": "0_1",
            "status": "success",
            "transition_state": Atoms("Pt2"),
            "ts_energy": 0.5,
            "barrier_height": 0.1,
            "neb_converged": True,
            "n_images": 5,
            "reactant_energy": 0.0,
            "product_energy": 0.1,
            "n_imaginary_modes": 1,
        }

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_neb_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_transition_state_results",
        lambda *a, **k: None,
    )

    # Create a fake DB file under searches/run_* so tagging finds it
    run_dir = tmp_path / "Pt2_searches" / "run_0001"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "candidates.db"
    db_path.write_text("")

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.list_discovered_db_paths_with_run",
        lambda *a, **k: [(str(db_path), "run_0001")],
    )

    called = []

    def fake_add_ts_to_database(**kwargs):
        called.append(kwargs)
        return True

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.add_ts_to_database",
        fake_add_ts_to_database,
    )

    # Run TS search and enable DB tagging
    run_transition_state_search(
        ["Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        tag_ts_in_db=True,
        verbosity=0,
        max_pairs=1,
        dedupe_minima=False,
    )

    assert called, "add_ts_to_database was not called"

    ts_atoms = called[0]["ts_structure"]

    # Tag enrichment should reference the minima endpoints (decoded via get_tag)
    assert get_tag(ts_atoms, "minima_source_db") == [
        "candidates.db",
        "candidates.db",
    ]
    assert get_tag(ts_atoms, "minima_confids") == [11, 22]
    assert get_tag(ts_atoms, "minima_unique_ids") == ["min_11", "min_22"]

    # Also ensure tags have the pair id for discovery
    assert get_tag(ts_atoms, "ts_connects_minima") == "0_1"


def test_run_transition_state_search_resolves_neb_steps_auto(
    monkeypatch, tmp_path
) -> None:
    """When neb_steps is 'auto' the runner resolves it using the helper."""
    from ase import Atoms

    from scgo.ts_search.neb_interpolation import resolve_neb_band_params
    from scgo.ts_search.transition_state_run import run_transition_state_search

    comp = ["Pt", "Pt", "Pt"]
    _, _, expected = resolve_neb_band_params(
        system_type="gas_cluster", mobile_symbols=comp, neb_steps="auto"
    )
    assert expected >= 800

    pt3_a = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.35, 2.34, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    pt3_b = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [5.4, 0.0, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.load_minima_by_composition",
        lambda _ts_output_dir, _composition, **_kwargs: {
            "Pt3": [(0.0, pt3_a.copy()), (0.1, pt3_b.copy())]
        },
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.select_structure_pairs",
        lambda minima, **kwargs: [(0, 1)],
    )

    called: list[dict] = []

    def fake_find_transition_state(*args, **kwargs):
        called.append(kwargs)
        neb_cfg = kwargs["neb_cfg"]
        assert neb_cfg.neb_steps == "auto"
        assert (neb_cfg.torchsim_params or {}).get("max_steps") == expected
        return {"pair_id": "0_1", "status": "failed", "neb_converged": False}

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_neb_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_transition_state_results",
        lambda *a, **k: None,
    )

    # Call runner with default neb_steps (which is 'auto')
    run_transition_state_search(
        comp,
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        verbosity=0,
        dedupe_minima=False,
    )
    assert len(called) == 1


def test_run_transition_state_search_resolves_torchsim_maxsteps_auto(
    monkeypatch, tmp_path
) -> None:
    """Ensure torchsim_params['max_steps']='auto' is resolved before NEB/TorchSim use."""
    from ase import Atoms

    from scgo.ts_search.neb_interpolation import resolve_neb_band_params
    from scgo.ts_search.transition_state_run import run_transition_state_search

    comp = ["Pt", "Pt", "Pt", "Pt"]
    _, _, expected = resolve_neb_band_params(
        system_type="gas_cluster", mobile_symbols=comp, neb_steps="auto"
    )
    assert expected >= 800

    pt4_a = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.7, 0.0, 0.0],
            [1.35, 2.34, 0.0],
            [1.35, 0.78, 2.20],
        ],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    pt4_b = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.7, 0.0, 0.0],
            [1.35, 2.34, 0.0],
            [4.05, 2.34, 0.0],
        ],
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )

    class FakeRelaxer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def relax_batch(self, atoms_list, steps=0):
            return [(0.0, a.copy()) for a in atoms_list]

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", FakeRelaxer
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.load_minima_by_composition",
        lambda _ts_output_dir, _composition, **_kwargs: {
            "Pt4": [(0.0, pt4_a.copy()), (0.1, pt4_b.copy())]
        },
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.select_structure_pairs",
        lambda minima, **kwargs: [(0, 1)],
    )

    called: list[dict] = []

    def fake_find_transition_state(*args, **kwargs):
        called.append(kwargs)
        neb_cfg = kwargs["neb_cfg"]
        ts_params = neb_cfg.torchsim_params or {}
        assert isinstance(ts_params.get("max_steps"), int)
        assert ts_params.get("max_steps") == expected
        return {"pair_id": "0_1", "status": "failed", "neb_converged": False}

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_neb_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_transition_state_results",
        lambda *a, **k: None,
    )

    # Force the TorchSim serial path without loading a real MLIP.
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.resolve_ts_torchsim_flags",
        lambda *_a, **_k: (True, False),
    )

    run_transition_state_search(
        ["Pt", "Pt", "Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        use_torchsim=True,
        torchsim_params={"max_steps": "auto", "force_tol": 0.05},
        verbosity=0,
        dedupe_minima=False,
    )
    assert len(called) == 1


def test_run_transition_state_search_rejects_buried_surface_ts(monkeypatch, tmp_path):
    """Surface TS results failing supported-deposit geometry should be rejected."""
    from scgo.ts_search.transition_state_run import run_transition_state_search

    slab = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
        cell=[8.0, 8.0, 12.0],
        pbc=[True, True, False],
    )
    surface_config = SurfaceSystemConfig(
        slab=slab,
        surface_normal_axis=2,
        fix_all_slab_atoms=True,
    )
    react = slab + Atoms(
        "PtOH", positions=[[0.4, 0.4, 2.0], [0.5, 0.4, 4.0], [0.5, 0.4, 4.97]]
    )
    prod = react.copy()
    # Build an invalid TS with adsorbate pushed below slab top.
    buried_ts = react.copy()
    ts_pos = buried_ts.get_positions()
    ts_pos[len(slab) :, 2] = -0.6
    buried_ts.set_positions(ts_pos)

    minima = [(0.0, react.copy()), (0.1, prod.copy())]
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.get_cluster_formula",
        lambda _comp: "X",
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.load_minima_by_composition",
        lambda *_a, **_k: {"X": minima},
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.select_structure_pairs",
        lambda minima, **kwargs: [(0, 1)],
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_neb_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_transition_state_results",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.save_ts_network_metadata",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.write_final_unique_ts",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.tag_unique_ts_in_databases",
        lambda *a, **k: None,
    )

    def fake_find_transition_state(*args, **kwargs):
        return {
            "pair_id": "0_1",
            "status": "success",
            "neb_converged": True,
            "transition_state": buried_ts,
            "reactant_structure": react.copy(),
            "product_structure": prod.copy(),
            "ts_energy": 1.0,
            "barrier_height": 0.9,
            "n_images": 5,
            "spring_constant": 0.1,
            "reactant_energy": 0.0,
            "product_energy": 0.1,
            "error": None,
        }

    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.find_transition_state",
        fake_find_transition_state,
    )

    results = run_transition_state_search(
        ["Pt", "O", "H"],
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        system_type="surface_cluster_adsorbate",
        surface_config=surface_config,
        max_pairs=1,
        verbosity=0,
        dedupe_minima=False,
    )
    assert len(results) == 1
    assert results[0]["status"] == "failed"
    assert "failed surface geometry validation" in str(results[0].get("error", ""))


def test_final_unique_ts_and_network_statistics_consistent(tmp_path):
    """Ensure `results_summary`, `ts_network_metadata` and `final_unique_ts` are present
    and that `statistics` are consistent when successful TS exist.
    """
    from scgo.ts_search.transition_state_io import (
        save_transition_state_results,
        write_final_unique_ts,
    )
    from scgo.ts_search.ts_network import save_ts_network_metadata

    # Create one simple successful TS
    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    a.info.setdefault("key_value_pairs", {})["raw_score"] = -0.5

    ts_results = [
        {
            "pair_id": "0_1",
            "status": "success",
            "transition_state": a,
            "ts_energy": 0.5,
            "barrier_height": 0.2,
            "reactant_energy": 0.3,
            "product_energy": 0.4,
            "neb_converged": True,
            "n_images": 5,
            "spring_constant": 1.0,
            "n_imaginary_modes": 1,
            "error": None,
        }
    ]

    composition = ["Pt", "Pt"]
    out = str(tmp_path / "Pt2_ts_results")
    os.makedirs(out, exist_ok=True)

    # Write summary, network metadata and unique TS outputs
    summary_path = save_transition_state_results(ts_results, out, composition)
    network_path = save_ts_network_metadata(
        ts_results, out, composition, minima_count=2
    )
    write_final_unique_ts(ts_results, out, composition)

    # Load files and verify consistency
    with open(summary_path) as f:
        summary = json.load(f)
    with open(network_path) as f:
        net = json.load(f)

    final_summary_path = os.path.join(
        out, "final_unique_ts", "final_unique_ts_summary.json"
    )
    assert os.path.exists(final_summary_path)
    with open(final_summary_path) as f:
        final_summary = json.load(f)

    assert final_summary["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
    assert "created_at" in final_summary

    for doc in (summary, net):
        assert doc["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
        assert "scgo_version" in doc
        assert "created_at" in doc
    assert "statistics" in summary and isinstance(summary["statistics"], dict)
    assert "statistics" in net and isinstance(net["statistics"], dict)
    assert summary["statistics"] == net["statistics"]

    assert summary["num_successful"] == 1
    assert len(final_summary["unique_ts"]) == 1


def test_write_final_unique_ts_uses_representative_edge(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    res_high = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "ts_energy": -1.0,
        "barrier_height": 0.8,
        "n_imaginary_modes": 1,
        "saddle_verified": True,
        "transition_state": pt2_atoms.copy(),
    }
    res_low = {
        "pair_id": "2_3",
        "status": "success",
        "neb_converged": True,
        "ts_energy": -1.01,
        "barrier_height": 0.4,
        "n_imaginary_modes": 1,
        "saddle_verified": True,
        "transition_state": pt2_atoms.copy(),
    }
    summary = write_final_unique_ts(
        [res_high, res_low],
        str(tmp_path),
        ["Pt", "Pt"],
        energy_tolerance=0.1,
    )
    assert len(summary) == 1
    assert summary[0]["pair_id"] == "2_3"
    assert summary[0]["minima_indices"] == [2, 3]
    assert summary[0]["barrier_height"] == pytest.approx(0.4)


def test_resume_completed_pair_rejects_mismatched_minima_provenance(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    a = pt2_atoms.copy()
    b = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])
    set_tags(a, final_id="fid_old_0")
    set_tags(b, final_id="fid_old_1")
    result = {
        "pair_id": "0_1",
        "status": "success",
        "neb_converged": True,
        "n_images": 3,
        "spring_constant": 0.1,
        "reactant_energy": -1.0,
        "product_energy": -0.9,
        "ts_energy": -0.5,
        "barrier_height": 0.5,
        "n_imaginary_modes": 1,
        "saddle_verified": True,
        "error": None,
        "transition_state": a.copy(),
        "minima_indices": [0, 1],
        "minima_provenance": [
            {"final_id": "fid_old_0", "energy": -1.0},
            {"final_id": "fid_old_1", "energy": -0.9},
        ],
    }
    save_neb_result(result, str(tmp_path), "0_1", verbosity=0)

    # Matching minima resume cleanly; different final_id rejects stale cached pair.
    assert (
        resume_completed_pair(
            tmp_path,
            "0_1",
            [(-1.0, a.copy()), (-0.9, b.copy())],
            0,
            1,
            system_type="gas_cluster",
        )
        is not None
    )
    a_new = a.copy()
    set_tags(a_new, final_id="fid_new_0")
    assert (
        resume_completed_pair(
            tmp_path,
            "0_1",
            [(-1.0, a_new), (-0.9, b.copy())],
            0,
            1,
            system_type="gas_cluster",
        )
        is None
    )


def test_load_completed_neb_result_with_meta_empty_xyz_returns_none(
    tmp_path: Path,
) -> None:
    (tmp_path / "neb_0_1_metadata.json").write_text(
        json.dumps({"pair_id": "0_1", "status": "success", "neb_converged": True})
    )
    (tmp_path / "ts_0_1.xyz").write_text("")
    res, meta_roles = _load_completed_neb_result_with_meta(tmp_path, "0_1")
    assert res is None
    assert meta_roles == set()
