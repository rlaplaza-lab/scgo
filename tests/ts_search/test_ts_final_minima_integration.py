import json
import sqlite3

from ase import Atoms

from scgo.database.connection import close_data_connection
from scgo.database.discovery import list_discovered_db_paths_with_run
from scgo.database.helpers import extract_minima_from_database_file, setup_database
from scgo.database.registry import get_registry
from scgo.metadata.atoms import ensure_final_id
from scgo.metadata.persist import mark_final_minima_in_db
from scgo.ts_search.transition_state_io import load_minima_by_composition
from scgo.ts_search.transition_state_run import run_transition_state_search
from tests.helpers import assert_db_final_row


def _add_relaxed_pt2(da, positions, energy: float, description: str) -> None:
    a = Atoms("Pt2", positions=positions)
    a.info.setdefault("key_value_pairs", {})["raw_score"] = -energy
    a.info.setdefault("data", {})
    da.add_unrelaxed_candidate(a, description=description)
    da.add_relaxed_step(a)


def _setup_pt2_run(formula_dir, run_id: str, positions, energy: float):
    run_dir = formula_dir / run_id
    run_dir.mkdir(parents=True)
    template = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    da = setup_database(
        run_dir, "ga_go.db", template, initial_candidate=template, run_id=run_id
    )
    _add_relaxed_pt2(da, positions, energy, f"ga:{run_id}")
    close_data_connection(da)
    return run_dir / "ga_go.db"


def test_ts_search_uses_only_tagged_final_minima(tmp_path) -> None:
    base = tmp_path

    # Build run dir structure: Pt2_searches/run_test/
    formula_dir = base / "Pt2_searches"
    trial_dir = formula_dir / "run_test"
    trial_dir.mkdir(parents=True)

    db_path = trial_dir / "ga_go.db"

    # Create DB and add three distinct Pt2 minima (2 tagged + 1 untagged)
    template = Atoms("Pt2", positions=[[0, 0, 0], [2.4, 0, 0]])
    da = setup_database(
        trial_dir, "ga_go.db", template, initial_candidate=template, run_id="run_test"
    )

    energies = [0.0, 0.2, 0.5]
    confid_list = ["c1", "c2", "c3"]
    positions = [
        [[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    ]
    relaxed_atoms: list[Atoms] = []
    for idx, (e, cid) in enumerate(zip(energies, confid_list, strict=True)):
        a = Atoms("Pt2", positions=positions[idx])
        a.center(vacuum=5.0)
        a.info.setdefault("key_value_pairs", {})["raw_score"] = -e
        a.info.setdefault("data", {})
        da.add_unrelaxed_candidate(a, description=f"test:{cid}")
        da.add_relaxed_step(a)
        relaxed_atoms.append(a)

    # Persist confid/final_id on the three relaxed rows (exclude template + unrelaxed rows)
    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, key_value_pairs FROM systems ORDER BY id ASC")
        relaxed_rows = [
            (rid, json.loads(kvp_s) if kvp_s else {})
            for rid, kvp_s in cur.fetchall()
            if (json.loads(kvp_s) if kvp_s else {}).get("relaxed") == 1
        ]
        assert len(relaxed_rows) == 3
        for (row_id, kvp), cid in zip(relaxed_rows, confid_list, strict=True):
            kvp.update({"confid": cid, "final_id": cid})
            cur.execute(
                "UPDATE systems SET key_value_pairs = ? WHERE id = ?",
                (json.dumps(kvp), row_id),
            )
        conn.commit()

    close_data_connection(da)

    # Tag only two minima (c1 and c2) as final, leaving c3 untagged
    atoms_c1 = relaxed_atoms[0].copy()
    atoms_c1.info = {"key_value_pairs": {"run_id": "run_test", "confid": "c1"}}
    atoms_c2 = relaxed_atoms[1].copy()
    atoms_c2.info = {"key_value_pairs": {"run_id": "run_test", "confid": "c2"}}

    final_info = [
        {
            "atoms": atoms_c1,
            "energy": 0.0,
            "rank": 1,
            "final_written": "f1",
            "final_id": "c1",
        },
        {
            "atoms": atoms_c2,
            "energy": 0.2,
            "rank": 2,
            "final_written": "f2",
            "final_id": "c2",
        },
    ]

    mark_final_minima_in_db(final_info, base_dir=str(formula_dir))

    loaded_by_formula = load_minima_by_composition(str(formula_dir), ["Pt", "Pt"])
    assert "Pt2" in loaded_by_formula
    loaded_minima = loaded_by_formula["Pt2"]
    assert len(loaded_minima) == 2
    assert [round(e, 6) for e, _ in loaded_minima] == [0.0, 0.2]

    # Now run TS search on the formula directory: 2 minima -> at most 1 pair (not 3 pairs!)
    params = {"calculator": "EMT", "calculator_kwargs": {}}
    results = run_transition_state_search(
        ["Pt", "Pt"],
        system_type="gas_cluster",
        output_dir=str(base),
        params=params,
        verbosity=0,
        max_pairs=None,
        neb_steps=5,
    )

    assert len(results) == 1
    assert results[0]["pair_id"] == "0_1"

    assert_db_final_row(str(db_path), None, expect_final_id=False)

    with sqlite3.connect(str(db_path)) as conn:
        cur = conn.cursor()
        cur.execute("SELECT key_value_pairs FROM systems")
        rows = cur.fetchall()
        assert len(rows) > 0, "No rows written to systems"

        tagged = sum(
            1
            for (kvp_json,) in rows
            if (json.loads(kvp_json) if kvp_json else {}).get("final_unique_minimum")
        )
        assert tagged == 2, f"Expected 2 tagged rows, found {tagged}"


def test_load_minima_by_composition_returns_all_tagged_finals(tmp_path):
    """TS loader sees every tagged final, including after prior untagged DBs.

    Also covers same-process GO→TS handoff: discovering prior runs must not
    hide a newly written/tagged current DB from prefer_final_unique=True.
    """
    formula_dir = tmp_path / "Pt2_searches"
    composition = ["Pt", "Pt"]

    # Prior untagged runs (as when GO loads previous results before current DB).
    _setup_pt2_run(formula_dir, "run_prior_a", [[0, 0, 0], [2.5, 0, 0]], 1.0)
    _setup_pt2_run(formula_dir, "run_prior_b", [[0, 0, 0], [2.55, 0, 0]], 1.1)
    assert (
        len(list_discovered_db_paths_with_run(formula_dir, composition=composition))
        == 2
    )

    run_dir = formula_dir / "run_loader"
    run_dir.mkdir(parents=True)
    db_path = run_dir / "ga_go.db"
    template = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)

    energies = [0.0, 0.15, 0.3]
    positions = [
        [[0, 0, 0], [2.5, 0, 0]],
        [[0, 0, 0], [2.7, 0, 0]],
        [[0, 0, 0], [2.9, 0, 0]],
    ]
    for idx, (pos, energy) in enumerate(zip(positions, energies, strict=True)):
        _add_relaxed_pt2(da, pos, energy, f"ga:loader_{idx}")

    close_data_connection(da)
    get_registry(formula_dir).register_database(
        db_path, composition=composition, run_id="run_loader"
    )

    db_minima = extract_minima_from_database_file(
        db_path, "run_loader", require_final=False
    )
    assert len(db_minima) == len(energies)

    final_info = []
    for rank, (energy, atoms) in enumerate(db_minima, start=1):
        atoms.info.get("key_value_pairs", {}).pop("run_id", None)
        final_info.append(
            {
                "atoms": atoms,
                "energy": energy,
                "rank": rank,
                "final_written": f"minimum_{rank:02d}.xyz",
                "final_id": ensure_final_id(atoms, energy),
            }
        )

    summary = mark_final_minima_in_db(
        final_info,
        base_dir=str(formula_dir),
        db_paths=[str(db_path)],
    )
    assert summary["rows_updated"] == len(final_info)

    minima_by_formula = load_minima_by_composition(
        str(formula_dir),
        composition,
        prefer_final_unique=True,
    )
    assert list(minima_by_formula.keys()) == ["Pt2"]
    assert len(minima_by_formula["Pt2"]) == len(final_info)

    # Untagged prior runs must not leak into prefer_final_unique load.
    with sqlite3.connect(str(db_path)) as conn:
        tagged = sum(
            1
            for (kvp_json,) in conn.execute("SELECT key_value_pairs FROM systems")
            if (json.loads(kvp_json) if kvp_json else {}).get("final_unique_minimum")
        )
    assert tagged == len(final_info)
