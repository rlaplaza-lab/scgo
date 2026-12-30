import json
import os
from pathlib import Path

import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read as ase_read

from scgo.database import close_data_connection, get_connection, setup_database
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import get_tag, set_tags
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.surface.config import SurfaceSystemConfig
from scgo.ts_search.neb_checkpoint import (
    load_completed_neb_result,
    resume_completed_pair,
    save_neb_result,
)
from scgo.ts_search.transition_state_io import write_final_unique_ts
from tests.helpers import create_preparedb, mark_test_minima_as_final
from tests.ts_search.neb_fixtures import (
    StubNebRelaxer,
    make_ts_result_stub,
    stub_ts_search_run,
)


def test_write_final_unique_ts_dedup(tmp_path):
    # Two identical TSs for the *same* minima-pair should be deduplicated to one.
    ts_results = [
        make_ts_result_stub(
            pair_id="0_1", raw_score=-0.5, ts_energy=0.5, barrier_height=0.2
        ),
        make_ts_result_stub(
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
        make_ts_result_stub(
            pair_id="0_1", raw_score=-0.5, ts_energy=0.5, barrier_height=0.2
        ),
        make_ts_result_stub(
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
        make_ts_result_stub(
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
    """When no DB files are present, tagging is skipped with a warning."""
    from scgo.ts_search.transition_state_run import run_transition_state_search

    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.0]])
    a.info.setdefault("key_value_pairs", {})["source_db"] = "missing.db"
    b = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.6]])
    b.info.setdefault("key_value_pairs", {})["source_db"] = "missing.db"
    stub_ts_search_run(
        monkeypatch,
        {"Pt2": [(0.0, a), (0.1, b)]},
        find_ts=lambda *_a, **_k: make_ts_result_stub(
            atoms=Atoms("Pt2"), ts_energy=0.5, barrier_height=0.1
        ),
    )
    monkeypatch.setattr(
        "scgo.ts_search.ts_network.list_discovered_db_paths_with_run",
        lambda *_a, **_k: [],
    )
    called = []
    monkeypatch.setattr(
        "scgo.ts_search.ts_network.add_ts_to_database",
        lambda **kw: called.append(kw) or True,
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
    assert called == []
    assert "No minima DB found to tag TS" in capsys.readouterr().out


def test_run_transition_state_search_records_minima_provenance(monkeypatch, tmp_path):
    """TS tagging writes explicit minima provenance (source DB and ids)."""
    from scgo.ts_search.transition_state_run import run_transition_state_search

    a = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]])
    a.info["key_value_pairs"] = {
        "source_db": "candidates.db",
        "confid": 11,
        "unique_id": "min_11",
    }
    b = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.6]])
    b.info["key_value_pairs"] = {
        "source_db": "candidates.db",
        "confid": 22,
        "unique_id": "min_22",
    }
    stub_ts_search_run(
        monkeypatch,
        {"Pt2": [(0.0, a), (0.1, b)]},
        find_ts=lambda *_a, **_k: make_ts_result_stub(
            atoms=Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.3]]),
            ts_energy=0.5,
            barrier_height=0.1,
        ),
    )

    run_dir = tmp_path / "Pt2_searches" / "run_0001"
    run_dir.mkdir(parents=True)
    da_init = setup_database(run_dir, "candidates.db", a, initial_candidate=a)
    close_data_connection(da_init)
    db_path = run_dir / "candidates.db"
    monkeypatch.setattr(
        "scgo.ts_search.ts_network.list_discovered_db_paths_with_run",
        lambda *_a, **_k: [(str(db_path), "run_0001")],
    )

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
    with get_connection(db_path) as conn:
        ts_rows = [
            r
            for r in conn.get_all_relaxed_candidates()
            if get_tag(r, "final_unique_ts")
        ]
    assert len(ts_rows) == 1
    ts_atoms = ts_rows[0]
    assert get_tag(ts_atoms, "minima_source_db") == ["candidates.db", "candidates.db"]
    assert get_tag(ts_atoms, "minima_confids") == [11, 22]
    assert get_tag(ts_atoms, "minima_unique_ids") == ["min_11", "min_22"]
    assert get_tag(ts_atoms, "ts_connects_minima") == "0_1"


@pytest.mark.parametrize("use_torchsim", [False, True])
def test_run_transition_state_search_resolves_auto_steps(
    monkeypatch, tmp_path, use_torchsim: bool
) -> None:
    """``neb_steps='auto'`` and ``torchsim_params['max_steps']='auto'`` resolve consistently."""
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
    called: list[dict] = []

    def _capture_find(*_a, **kwargs):
        called.append(kwargs)
        neb_cfg = kwargs["neb_cfg"]
        assert neb_cfg.neb_steps == "auto"
        assert (neb_cfg.torchsim_params or {}).get("max_steps") == expected
        return {"pair_id": "0_1", "status": "failed", "neb_converged": False}

    stub_ts_search_run(
        monkeypatch, {"Pt3": [(0.0, pt3_a), (0.1, pt3_b)]}, find_ts=_capture_find
    )
    if use_torchsim:
        monkeypatch.setattr(
            "scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer", StubNebRelaxer
        )
        monkeypatch.setattr(
            "scgo.ts_search.transition_state_run.resolve_ts_torchsim_flags",
            lambda *_a, **_k: (True, False),
        )

    run_transition_state_search(
        comp,
        system_type="gas_cluster",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        use_torchsim=use_torchsim,
        torchsim_params={"max_steps": "auto", "force_tol": 0.05}
        if use_torchsim
        else None,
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
    prod_pos = prod.get_positions()
    prod_pos[len(slab) :, 0] += 0.6
    prod.set_positions(prod_pos)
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
    stub_ts_search_run(
        monkeypatch,
        {"X": minima},
        find_ts=lambda *_a, **_k: make_ts_result_stub(
            atoms=buried_ts,
            reactant_structure=react.copy(),
            product_structure=prod.copy(),
            ts_energy=1.0,
            barrier_height=0.9,
            reactant_energy=0.0,
            product_energy=0.1,
        ),
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.write_final_unique_ts",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "scgo.ts_search.transition_state_run.tag_unique_ts_in_databases",
        lambda *a, **k: None,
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


def test_resume_completed_pair_rejects_mismatched_provenance_system_type_and_missing_endpoints(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Mismatched provenance, system_type, non-finite energy, or missing surface endpoints fail closed."""
    a = pt2_atoms.copy()
    b = Atoms("Pt2", positions=[[0, 0, 0], [2.8, 0, 0]])
    set_tags(a, final_id="fid_old_0")
    set_tags(b, final_id="fid_old_1")
    minima = [(-1.0, a.copy()), (-0.9, b.copy())]
    base_result = make_ts_result_stub(
        atoms=a,
        fmax=0.05,
        system_type="gas_cluster",
        reactant_structure=a.copy(),
        product_structure=b.copy(),
        minima_indices=[0, 1],
        minima_provenance=[
            {"final_id": "fid_old_0", "energy": -1.0},
            {"final_id": "fid_old_1", "energy": -0.9},
        ],
    )
    prov_dir = tmp_path / "prov"
    save_neb_result(base_result, str(prov_dir), "0_1", verbosity=0)
    assert (
        resume_completed_pair(
            prov_dir, "0_1", minima, 0, 1, system_type="gas_cluster", neb_fmax=0.05
        )
        is not None
    )
    # Tightening neb_fmax rejects a looser-converged checkpoint.
    assert (
        resume_completed_pair(
            prov_dir, "0_1", minima, 0, 1, system_type="gas_cluster", neb_fmax=0.02
        )
        is None
    )
    # Matching band definition resumes cleanly (including "auto" sentinels).
    assert (
        resume_completed_pair(
            prov_dir,
            "0_1",
            minima,
            0,
            1,
            system_type="gas_cluster",
            neb_fmax=0.05,
            neb_n_images=base_result["n_images"],
            neb_spring_constant=base_result["spring_constant"],
            neb_steps="auto",
            neb_interpolation_method=base_result.get("interpolation_method", "idpp"),
            neb_climb=base_result.get("climb", False),
            neb_tangent_method=base_result.get("neb_tangent_method", "improvedtangent"),
            neb_backend="torchsim" if base_result.get("use_torchsim", False) else "ase",
        )
        is not None
    )
    # Any concrete band-definition drift rejects the cached checkpoint.
    saved_tangent = base_result.get("neb_tangent_method", "improvedtangent")
    for drift_kw in (
        {"neb_n_images": int(base_result["n_images"]) + 2},
        {"neb_spring_constant": float(base_result["spring_constant"]) + 0.5},
        {"neb_interpolation_method": "linear"},
        {"neb_climb": not bool(base_result.get("climb", False))},
        {
            "neb_tangent_method": (
                "aseneb" if saved_tangent != "aseneb" else "improvedtangent"
            )
        },
        {
            "neb_backend": "ase"
            if base_result.get("use_torchsim", False)
            else "torchsim"
        },
    ):
        assert (
            resume_completed_pair(
                prov_dir,
                "0_1",
                minima,
                0,
                1,
                system_type="gas_cluster",
                neb_fmax=0.05,
                **drift_kw,
            )
            is None
        ), f"Expected resume rejection on band drift {drift_kw!r}"
    # Absent or malformed minima_provenance fails closed when minima are provided.
    no_prov_dir = tmp_path / "no_prov"
    save_neb_result(
        {k: v for k, v in base_result.items() if k != "minima_provenance"},
        str(no_prov_dir),
        "0_1",
        verbosity=0,
    )
    assert (
        resume_completed_pair(
            no_prov_dir, "0_1", minima, 0, 1, system_type="gas_cluster"
        )
        is None
    )
    bad_prov_dir = tmp_path / "bad_prov"
    save_neb_result(
        {**base_result, "minima_provenance": [{}, {}]},
        str(bad_prov_dir),
        "0_1",
        verbosity=0,
    )
    assert (
        resume_completed_pair(
            bad_prov_dir, "0_1", minima, 0, 1, system_type="gas_cluster"
        )
        is None
    )
    assert (
        resume_completed_pair(
            prov_dir, "0_1", minima, 0, 1, system_type="surface_cluster"
        )
        is None
    )
    a_new = Atoms("Pt2", positions=a.positions)
    set_tags(a_new, final_id="fid_new_0")
    assert (
        resume_completed_pair(
            prov_dir,
            "0_1",
            [(-1.0, a_new), (-0.9, b.copy())],
            0,
            1,
            system_type="gas_cluster",
        )
        is None
    )

    surf_dir = tmp_path / "surf_missing_ep"
    save_neb_result(
        {**base_result, "system_type": "surface_cluster"},
        str(surf_dir),
        "0_1",
        verbosity=0,
    )
    assert (
        resume_completed_pair(
            surf_dir, "0_1", minima, 0, 1, system_type="surface_cluster"
        )
        is not None
    )
    (surf_dir / "product_0_1.xyz").unlink()
    assert (
        resume_completed_pair(
            surf_dir, "0_1", minima, 0, 1, system_type="surface_cluster"
        )
        is None
    )
    assert (surf_dir / "ts_0_1.xyz").exists()

    nan_dir = tmp_path / "nan_checkpoint"
    save_neb_result(base_result, str(nan_dir), "0_1", verbosity=0)
    meta_path = nan_dir / "neb_0_1_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["ts_energy"] = float("nan")
    meta_path.write_text(json.dumps(meta, allow_nan=True))
    assert load_completed_neb_result(nan_dir, "0_1") is None


def test_load_completed_neb_result_fails_closed_on_incomplete_or_corrupt_artifacts(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Incomplete, non-converged, or corrupt resume artifacts fail closed."""
    base_result = make_ts_result_stub(
        atoms=pt2_atoms,
        fmax=0.05,
        system_type="gas_cluster_adsorbate",
        reactant_structure=pt2_atoms.copy(),
        product_structure=pt2_atoms.copy(),
        minima_provenance=[{"energy": -1.0}, {"energy": -0.9}],
    )

    # Empty TS XYZ fails closed.
    empty_dir = tmp_path / "empty_xyz"
    empty_dir.mkdir()
    (empty_dir / "neb_0_1_metadata.json").write_text(
        json.dumps({"pair_id": "0_1", "status": "success", "neb_converged": True})
    )
    (empty_dir / "ts_0_1.xyz").write_text("")
    assert load_completed_neb_result(empty_dir, "0_1") is None

    # Non-converged success metadata fails closed.
    nonconv_dir = tmp_path / "nonconv"
    save_neb_result({**base_result, "neb_converged": False}, str(nonconv_dir), "0_1")
    assert load_completed_neb_result(nonconv_dir, "0_1") is None

    # Missing TS XYZ fails closed.
    missing_ts_dir = tmp_path / "missing_ts"
    save_neb_result(base_result, str(missing_ts_dir), "0_1")
    (missing_ts_dir / "ts_0_1.xyz").unlink()
    assert load_completed_neb_result(missing_ts_dir, "0_1") is None

    # Corrupt product endpoint XYZ fails closed.
    corrupt_ep_dir = tmp_path / "corrupt_ep"
    save_neb_result(base_result, str(corrupt_ep_dir), "0_1")
    assert load_completed_neb_result(corrupt_ep_dir, "0_1") is not None
    (corrupt_ep_dir / "product_0_1.xyz").write_text(
        "not_an_integer\nbad xyz\n", encoding="utf-8"
    )
    assert load_completed_neb_result(corrupt_ep_dir, "0_1") is None

    # Missing freeze_core_geometry fails closed when freeze_core_geometry=True;
    # missing neb_converged or corrupt scalar fields also fail closed.
    meta_dir = tmp_path / "meta_checks"
    save_neb_result(base_result, str(meta_dir), "0_1", verbosity=0)
    meta_path = meta_dir / "neb_0_1_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("freeze_core_geometry", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    minima = [(-1.0, pt2_atoms.copy()), (-0.9, pt2_atoms.copy())]
    assert (
        resume_completed_pair(
            meta_dir,
            "0_1",
            minima,
            0,
            1,
            system_type="gas_cluster_adsorbate",
            freeze_core_geometry=True,
        )
        is None
    )
    assert (
        resume_completed_pair(
            meta_dir,
            "0_1",
            minima,
            0,
            1,
            system_type="gas_cluster_adsorbate",
            freeze_core_geometry=False,
        )
        is not None
    )

    meta_no_conv = {k: v for k, v in meta.items() if k != "neb_converged"}
    meta_path.write_text(json.dumps(meta_no_conv), encoding="utf-8")
    assert load_completed_neb_result(meta_dir, "0_1") is None

    meta["n_images"] = "auto"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert load_completed_neb_result(meta_dir, "0_1") is None


def test_collinear_rigid_fragment_slerp_preserves_bond_length_and_smooth_rotation() -> (
    None
):
    """Diatomic OH rotated 90 deg and 180 deg interpolates smoothly without 180-deg twist."""
    import numpy as np

    from scgo.ts_search.neb_interpolation import _slerp_rigid_fragment_about_com

    pos_r = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], dtype=float)
    for pos_p in (
        np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], dtype=float),
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.97]], dtype=float),
    ):
        imgs = [
            Atoms("OH", positions=pos_r),
            Atoms("OH", positions=pos_r),
            Atoms("OH", positions=pos_p),
        ]
        _slerp_rigid_fragment_about_com(
            imgs, np.array([0, 1], dtype=int), reactant_pos=pos_r, product_pos=pos_p
        )
        mid = imgs[1].get_positions()
        assert np.all(np.isfinite(mid))
        assert np.linalg.norm(mid[1] - mid[0]) == pytest.approx(0.97, abs=1e-9)


def test_is_verified_first_order_saddle_enforces_tangent_overlap_gate() -> None:
    """First-order saddle gate rejects low ts_mode_tangent_overlap while keeping None permissive."""
    from scgo.ts_search.neb_checkpoint import is_verified_first_order_saddle

    assert is_verified_first_order_saddle({"n_imaginary_modes": 1}) is True
    assert (
        is_verified_first_order_saddle(
            {"n_imaginary_modes": 1, "ts_mode_tangent_overlap": None}
        )
        is True
    )
    assert (
        is_verified_first_order_saddle(
            {"n_imaginary_modes": 1, "ts_mode_tangent_overlap": 0.60}
        )
        is True
    )
    assert (
        is_verified_first_order_saddle(
            {"n_imaginary_modes": 1, "ts_mode_tangent_overlap": 0.10}
        )
        is False
    )
    assert (
        is_verified_first_order_saddle(
            {"n_imaginary_modes": 2, "ts_mode_tangent_overlap": 0.99}
        )
        is False
    )
