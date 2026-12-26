import contextlib
import json
import sqlite3
from pathlib import Path

import pytest
from ase import Atoms
from ase.db import connect

from scgo.database import close_data_connection, get_connection, setup_database
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import compute_final_id, set_tags
from scgo.metadata.db_stamp import stamp_db
from scgo.metadata.persist import mark_final_minima_in_db
from tests.helpers import assert_db_final_row


def _iter_system_kvps(db_path):
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        cur = conn.cursor()
        cur.execute("SELECT key_value_pairs FROM systems")
        for (kvp_json,) in cur.fetchall():
            yield json.loads(kvp_json) if kvp_json else {}


def test_mark_final_minima_prefers_final_id(tmp_path):
    run_id = "run_final_id"
    dbpath = tmp_path / "fid.db"
    with connect(str(dbpath)) as db:
        db.write(
            Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
            relaxed=True,
            key_value_pairs={"run_id": run_id, "raw_score": -0.5},
        )
        db.write(
            Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]]),
            relaxed=True,
            key_value_pairs={
                "run_id": run_id,
                "raw_score": -0.5,
                "final_id": "persisted-fid",
            },
        )

    stamp_db(dbpath)

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
    atoms.info.setdefault("key_value_pairs", {})["run_id"] = run_id
    final_info = [
        {
            "atoms": atoms,
            "energy": -0.5,
            "rank": 1,
            "final_written": "foo.xyz",
            "final_id": "persisted-fid",
        }
    ]

    from scgo.database.registry import get_registry

    get_registry(tmp_path).register_database(dbpath, run_id=run_id)
    mark_final_minima_in_db(final_info, base_dir=str(tmp_path))

    assert_db_final_row(str(dbpath), run_id, expect_final_id=True)


def test_mark_final_minima_prefers_relaxed_row_when_final_id_duplicated(tmp_path):
    dbpath = tmp_path / "dup.db"
    with connect(str(dbpath)) as db:
        db.write(
            Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
            relaxed=False,
            key_value_pairs={
                "final_id": "dup-fid",
                "relaxed": False,
                "raw_score": -1.0,
            },
        )
        db.write(
            Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]]),
            relaxed=True,
            key_value_pairs={"final_id": "dup-fid", "relaxed": True, "raw_score": -2.0},
        )
    stamp_db(dbpath)

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
    final_info = [
        {
            "atoms": atoms,
            "energy": None,
            "rank": 1,
            "final_written": "foo.xyz",
            "final_id": "dup-fid",
        }
    ]
    mark_final_minima_in_db(final_info, base_dir=str(tmp_path), db_paths=[str(dbpath)])

    kvps = list(_iter_system_kvps(dbpath))
    assert len(kvps) == 2
    tagged = [kv for kv in kvps if kv.get("final_unique_minimum")]
    assert len(tagged) == 1
    assert tagged[0].get("relaxed") in (1, True)
    assert tagged[0].get("raw_score") == -2.0
    unrelaxed = [kv for kv in kvps if not kv.get("relaxed")]
    assert len(unrelaxed) == 1
    assert not unrelaxed[0].get("final_unique_minimum")


def test_mark_final_minima_raises_without_final_id(tmp_path):
    dbpath = tmp_path / "no-final-id.db"
    with connect(str(dbpath)) as db:
        db.write(
            Atoms("Pt", positions=[[0, 0, 0]]),
            relaxed=True,
            key_value_pairs={"run_id": "r1", "raw_score": -0.1},
        )
    stamp_db(dbpath)

    atoms = Atoms("Pt", positions=[[0, 0, 0]])
    atoms.info.setdefault("key_value_pairs", {})["run_id"] = "r1"
    with pytest.raises(SCGOValidationError, match="Missing final_id"):
        mark_final_minima_in_db(
            [{"atoms": atoms, "energy": -0.1, "rank": 1, "final_written": "foo.xyz"}],
            base_dir=str(tmp_path),
            db_paths=[str(dbpath)],
        )


def test_mark_final_minima_fallback_scans_all_db(tmp_path):
    """Find DB rows outside the usual run_*/ layout via registry + base_dir scan."""
    from scgo.database.registry import get_registry

    run_id = "run_test_fallback"
    dbdir = tmp_path / "dbs"
    dbdir.mkdir()
    dbpath = dbdir / "other.db"
    final_id = "fallback-fid"
    pt2 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    with connect(str(dbpath)) as db:
        db.write(
            pt2,
            relaxed=True,
            key_value_pairs={
                "run_id": run_id,
                "raw_score": -3.4,
                "final_id": final_id,
            },
        )
    stamp_db(dbpath)
    get_registry(tmp_path).register_database(dbpath, run_id=run_id)

    atoms = pt2.copy()
    atoms.info.setdefault("key_value_pairs", {})["run_id"] = run_id
    mark_final_minima_in_db(
        [
            {
                "atoms": atoms,
                "energy": None,
                "rank": 1,
                "final_written": "foo.xyz",
                "final_id": final_id,
            }
        ],
        base_dir=str(tmp_path),
    )
    assert_db_final_row(str(dbpath), run_id, expect_final_id=True)


def test_mark_final_minima_accepts_db_paths_and_returns_summary(tmp_path):
    # Create a DB outside the canonical run_* layout
    dbpath = tmp_path / "external.db"
    with connect(str(dbpath)) as db:
        # Write a candidate row with stable final_id/run_id
        db.write(
            Atoms("Pt", positions=[[0, 0, 0]]),
            relaxed=True,
            key_value_pairs={
                "run_id": "run_ext",
                "raw_score": -0.1,
                "final_id": "fid-ext",
            },
        )

    # Prepare final_minima_info matching the above provenance
    atoms = Atoms("Pt", positions=[[0, 0, 0]])
    atoms.info.setdefault("key_value_pairs", {})["run_id"] = "run_ext"

    final_info = [
        {
            "atoms": atoms,
            "energy": -0.1,
            "rank": 1,
            "final_written": "foo.xyz",
            "final_id": "fid-ext",
        }
    ]

    # Call helper with explicit db_paths list (skip registry discovery)
    summary = mark_final_minima_in_db(
        final_info, base_dir=str(tmp_path), db_paths=[str(dbpath)]
    )

    assert isinstance(summary, dict)
    assert summary["rows_updated"] == 1
    assert summary["dbs_touched"] == 1
    assert summary["details"] == {str(dbpath): 1}

    # Verify DB row was updated with final_unique_minimum and that summary matches actual DB
    assert_db_final_row(str(dbpath), "run_ext", expect_final_id=True)

    kv_list = list(_iter_system_kvps(dbpath))
    assert len(kv_list) == 1
    count_tagged = sum(1 for kv in kv_list if kv.get("final_unique_minimum"))
    assert count_tagged == 1
    assert summary["rows_updated"] == count_tagged


def test_mark_final_minima_rejects_untagged_broad_discovery(tmp_path: Path) -> None:
    """Missing both run_id and db_paths must fail instead of globbing foreign runs."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    info = [{"atoms": atoms, "final_id": "fid-1", "rank": 1, "final_written": "a.xyz"}]
    with pytest.raises(SCGOValidationError, match="run_id"):
        mark_final_minima_in_db(info, base_dir=tmp_path)


def test_mark_final_minima_does_not_tag_foreign_run_on_final_id_collision(
    tmp_path: Path,
) -> None:
    """Matching by final_id must not tag a row carrying a different run_id."""
    db_a = tmp_path / "run_a" / "ga_go.db"
    db_b = tmp_path / "run_b" / "ga_go.db"
    db_a.parent.mkdir()
    db_b.parent.mkdir()
    a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    fid = compute_final_id(a, -5.0)
    for dbp, rid in ((db_a, "run_a"), (db_b, "run_b")):
        with connect(str(dbp)) as db:
            db.write(a, relaxed=True, raw_score=5.0, final_id=fid, run_id=rid)
        stamp_db(dbp)

    tagged_atoms = a.copy()
    set_tags(tagged_atoms, run_id="run_a")
    summary = mark_final_minima_in_db(
        [{"atoms": tagged_atoms, "final_id": fid, "rank": 1, "final_written": "m.xyz"}],
        base_dir=tmp_path,
        db_paths=[db_a, db_b],
    )
    assert summary["rows_updated"] == 1
    with connect(str(db_a)) as db:
        assert next(db.select()).key_value_pairs.get("final_unique_minimum") is True
    with connect(str(db_b)) as db:
        assert not next(db.select()).key_value_pairs.get("final_unique_minimum")


def test_mark_final_minima_skips_unrelaxed_only_and_clears_stale_tags(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    da = setup_database(tmp_path, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms)
    db_file = tmp_path / "ga_go.db"
    try:
        unrelaxed = pt2_atoms.copy()
        unrelaxed.info["data"] = {}
        set_tags(unrelaxed, final_id="fid_unrelaxed_only")
        da.add_unrelaxed_candidate(unrelaxed, description="mutation: init")

        relaxed = pt2_atoms.copy()
        relaxed.info["data"] = {}
        set_tags(
            relaxed,
            raw_score=-2.0,
            final_id="fid_relaxed",
            final_rank=5,
            final_written="old.xyz",
        )
        da.add_relaxed_candidate(relaxed)
    finally:
        close_data_connection(da)

    summary = mark_final_minima_in_db(
        [
            {"atoms": unrelaxed, "final_id": "fid_unrelaxed_only", "rank": 1},
            {
                "atoms": relaxed,
                "final_id": "fid_relaxed",
                "rank": None,
                "final_written": None,
            },
        ],
        base_dir=tmp_path,
        db_paths=[db_file],
    )
    assert summary["rows_updated"] == 1
    with get_connection(db_file) as da_chk:
        unrel_rows = list(da_chk.c.select(final_id="fid_unrelaxed_only"))
        assert len(unrel_rows) == 1
        assert unrel_rows[0].get("final_unique_minimum") is None
        rel_row = next(da_chk.c.select(final_id="fid_relaxed", relaxed=1))
        assert bool(rel_row.get("final_unique_minimum")) is True
        assert rel_row.get("final_rank") is None
        assert rel_row.get("final_written") is None


def test_mark_final_minima_empty_db_paths_and_missing_paths_no_orphan(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Explicit db_paths=[] must not fall back to discovery; missing paths must not create files."""
    run_id = "run_20260101_000000_000001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    existing_db = run_dir / "ga_go.db"
    with connect(str(existing_db)) as db:
        db.write(
            pt2_atoms,
            relaxed=True,
            key_value_pairs={"run_id": run_id, "raw_score": -1.0, "final_id": "fid-1"},
        )
    stamp_db(existing_db)

    tagged = pt2_atoms.copy()
    set_tags(tagged, run_id=run_id)
    info = [{"atoms": tagged, "final_id": "fid-1", "rank": 1, "final_written": "a.xyz"}]

    # Explicit empty list must NOT fall back to discovering existing_db.
    empty_summary = mark_final_minima_in_db(info, base_dir=tmp_path, db_paths=[])
    assert empty_summary["rows_updated"] == 0
    assert empty_summary["dbs_touched"] == 0
    with connect(str(existing_db)) as db:
        assert not next(db.select()).key_value_pairs.get("final_unique_minimum")

    # Missing path in db_paths must be skipped without creating an orphan SQLite file.
    missing_db = tmp_path / "does_not_exist.db"
    missing_summary = mark_final_minima_in_db(
        info, base_dir=tmp_path, db_paths=[missing_db]
    )
    assert missing_summary["rows_updated"] == 0
    assert not missing_db.exists()


def test_mark_final_minima_deduplicates_duplicate_row_id_entries(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Duplicate entries resolving to the same DB row keep the first rank/filename and count once."""
    db_path = tmp_path / "dup_entries.db"
    with connect(str(db_path)) as db:
        db.write(
            pt2_atoms,
            relaxed=True,
            key_value_pairs={
                "run_id": "run_dup",
                "raw_score": 5.0,
                "final_id": "fid-same",
            },
        )
    stamp_db(db_path)

    tagged = pt2_atoms.copy()
    set_tags(tagged, run_id="run_dup")
    summary = mark_final_minima_in_db(
        [
            {
                "atoms": tagged,
                "final_id": "fid-same",
                "rank": 1,
                "final_written": "rank1.xyz",
            },
            {
                "atoms": tagged,
                "final_id": "fid-same",
                "rank": 2,
                "final_written": "rank2_dup.xyz",
            },
        ],
        base_dir=tmp_path,
        db_paths=[db_path],
    )
    assert summary["rows_updated"] == 1
    assert summary["details"] == {str(db_path): 1}
    kvps = list(_iter_system_kvps(db_path))
    assert len(kvps) == 1
    assert kvps[0]["final_rank"] == 1
    assert kvps[0]["final_written"] == "rank1.xyz"
