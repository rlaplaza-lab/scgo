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
from scgo.metadata.persist import mark_final_minima_in_db
from tests.helpers import assert_db_final_row


def _iter_system_kvps(db_path):
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        cur = conn.cursor()
        cur.execute("SELECT key_value_pairs FROM systems")
        for (kvp_json,) in cur.fetchall():
            yield json.loads(kvp_json) if kvp_json else {}


def test_mark_final_minima_prefers_final_id(tmp_path, stamped_db, registry):
    run_id = "run_final_id"
    dbpath = stamped_db(
        tmp_path / "fid.db",
        [
            (Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]), 0.5, {"run_id": run_id}),
            (
                Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]]),
                0.5,
                {"run_id": run_id, "final_id": "persisted-fid"},
            ),
        ],
        final=False,
    )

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

    registry.register_database(dbpath, run_id=run_id)
    mark_final_minima_in_db(final_info, base_dir=str(tmp_path))

    assert_db_final_row(str(dbpath), run_id, expect_final_id=True)


def test_mark_final_minima_prefers_relaxed_row_when_final_id_duplicated(
    tmp_path, stamped_db
):
    dbpath = stamped_db(
        tmp_path / "dup.db",
        [
            (
                Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]]),
                1.0,
                {"final_id": "dup-fid", "relaxed": False},
            ),
            (
                Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]]),
                2.0,
                {"final_id": "dup-fid", "relaxed": True},
            ),
        ],
        final=False,
    )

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


def test_mark_final_minima_raises_without_final_id(tmp_path, stamped_db):
    dbpath = stamped_db(
        tmp_path / "no-final-id.db",
        [(Atoms("Pt", positions=[[0, 0, 0]]), 0.1, {"run_id": "r1"})],
        final=False,
    )

    atoms = Atoms("Pt", positions=[[0, 0, 0]])
    atoms.info.setdefault("key_value_pairs", {})["run_id"] = "r1"
    with pytest.raises(SCGOValidationError, match="Missing final_id"):
        mark_final_minima_in_db(
            [{"atoms": atoms, "energy": -0.1, "rank": 1, "final_written": "foo.xyz"}],
            base_dir=str(tmp_path),
            db_paths=[str(dbpath)],
        )


def test_mark_final_minima_fallback_scans_all_db(tmp_path, stamped_db, registry):
    """Find DB rows outside the usual run_*/ layout via registry + base_dir scan."""
    run_id = "run_test_fallback"
    final_id = "fallback-fid"
    pt2 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    dbpath = stamped_db(
        tmp_path / "dbs" / "other.db",
        [(pt2, 3.4, {"run_id": run_id, "final_id": final_id})],
        final=False,
    )
    registry.register_database(dbpath, run_id=run_id)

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
    tmp_path: Path, stamped_db
) -> None:
    """Matching by final_id must not tag a row carrying a different run_id."""
    a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    fid = compute_final_id(a, -5.0)
    db_a = stamped_db(
        tmp_path / "run_a" / "ga_go.db",
        [(a, -5.0, {"final_id": fid, "run_id": "run_a"})],
        final=False,
    )
    db_b = stamped_db(
        tmp_path / "run_b" / "ga_go.db",
        [(a, -5.0, {"final_id": fid, "run_id": "run_b"})],
        final=False,
    )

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
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """Explicit db_paths=[] must not fall back to discovery; missing paths must not create files."""
    run_id = "run_20260101_000000_000001"
    existing_db = stamped_db(
        tmp_path / run_id / "ga_go.db",
        [(pt2_atoms, 1.0, {"run_id": run_id, "final_id": "fid-1"})],
        final=False,
    )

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
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """Duplicate entries resolving to the same DB row keep the first rank/filename and count once."""
    db_path = stamped_db(
        tmp_path / "dup_entries.db",
        [(pt2_atoms, -5.0, {"run_id": "run_dup", "final_id": "fid-same"})],
        final=False,
    )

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


def test_mark_final_minima_multi_db_scopes_run_id_updates_against_legacy_rows(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """Explicit multi-DB paths with distinct run_* dirs must not overwrite legacy run_id=None rows in another run's DB."""
    fid = compute_final_id(pt2_atoms, -5.0)
    db_1 = stamped_db(
        tmp_path / "run_1" / "ga_go.db",
        [(pt2_atoms, -5.0, {"final_id": fid})],
        final=False,
    )
    db_2 = stamped_db(
        tmp_path / "run_2" / "ga_go.db",
        [(pt2_atoms, -5.0, {"final_id": fid})],
        final=False,
    )

    tagged = pt2_atoms.copy()
    set_tags(tagged, run_id="run_2")
    summary = mark_final_minima_in_db(
        [{"atoms": tagged, "final_id": fid, "rank": 1, "final_written": "m1.xyz"}],
        base_dir=tmp_path,
        db_paths=[db_1, db_2],
    )
    assert summary["rows_updated"] == 1
    assert summary["dbs_touched"] == 1

    kvps_1 = list(_iter_system_kvps(db_1))
    assert len(kvps_1) == 1
    assert not kvps_1[0].get("final_unique_minimum")
    assert kvps_1[0].get("run_id") is None

    kvps_2 = list(_iter_system_kvps(db_2))
    assert len(kvps_2) == 1
    assert kvps_2[0].get("final_unique_minimum") is True
    assert kvps_2[0].get("run_id") == "run_2"


def test_select_matching_row_prefers_exact_run_id_over_legacy_none(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """Exact run_id match wins over an earlier legacy run_id=None row sharing final_id."""
    fid = "fid-exact-vs-legacy"
    db_path = stamped_db(
        tmp_path / "shared.db",
        [
            (pt2_atoms, -1.0, {"final_id": fid}),
            (pt2_atoms, -2.0, {"final_id": fid, "run_id": "run_exact"}),
        ],
        final=False,
    )

    tagged = pt2_atoms.copy()
    set_tags(tagged, run_id="run_exact")
    summary = mark_final_minima_in_db(
        [{"atoms": tagged, "final_id": fid, "rank": 1, "final_written": "m1.xyz"}],
        base_dir=tmp_path,
        db_paths=[db_path],
    )
    assert summary["rows_updated"] == 1
    kvps = list(_iter_system_kvps(db_path))
    assert len(kvps) == 2
    assert not kvps[0].get("final_unique_minimum")
    assert kvps[0].get("run_id") is None
    assert kvps[1].get("final_unique_minimum") is True
    assert kvps[1].get("run_id") == "run_exact"


def test_check_mark_transaction_respects_scoped_run_ids(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """Unrelated runs' final_unique_minimum rows do not trigger a write transaction."""
    from scgo.metadata.persist import _check_mark_transaction

    db_path = stamped_db(
        tmp_path / "shared_ro.db",
        [
            (
                pt2_atoms,
                -5.0,
                {"final_id": "fid-other", "run_id": "run_other", "final_rank": 1},
            )
        ],
        final=True,
    )

    updates = [
        {
            "final_id": "fid-mine",
            "run_id": "run_mine",
            "rank": 1,
            "final_written": None,
            "metadata": {},
        }
    ]
    with get_connection(db_path) as da:
        assert _check_mark_transaction(da, updates, scoped_run_ids={"run_mine"}) == (
            False,
            0,
        )
        assert _check_mark_transaction(da, updates, scoped_run_ids={"run_other"}) == (
            True,
            0,
        )
        assert _check_mark_transaction(da, updates, scoped_run_ids=None) == (True, 0)
        assert _check_mark_transaction(
            da,
            [
                {
                    "final_id": "fid-other",
                    "run_id": "run_other",
                    "rank": 1,
                    "final_written": None,
                    "metadata": {},
                }
            ],
            scoped_run_ids={"run_other"},
        ) == (False, 1)


def test_mark_final_minima_preserves_foreign_run_on_sibling_db_and_path_boundary(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """Narrowing via source_db_relpath preserves foreign run_id rows on sibling DBs and matches on path boundaries."""
    db_a = stamped_db(
        tmp_path / "1" / "gadb.db",
        [(pt2_atoms, -5.0, {"final_id": "fid-1", "run_id": "run_1"})],
        final=False,
    )
    db_b = stamped_db(
        tmp_path / "11" / "gadb.db",
        [(pt2_atoms, -6.0, {"final_id": "fid-2", "run_id": "run_2"})],
        final=True,
    )

    winner = pt2_atoms.copy()
    set_tags(winner, run_id="run_1", source_db_relpath="1/gadb.db")
    mark_final_minima_in_db(
        [
            {
                "atoms": winner,
                "rank": 1,
                "final_written": "min_1.xyz",
                "final_id": "fid-1",
            }
        ],
        base_dir=str(tmp_path),
        db_paths=[str(db_a), str(db_b)],
    )
    with connect(str(db_a)) as db:
        rows_a = list(db.select())
    with connect(str(db_b)) as db:
        rows_b = list(db.select())
    assert rows_a[0].key_value_pairs.get("final_unique_minimum") is True
    assert rows_b[0].key_value_pairs.get("final_unique_minimum") is True


def test_mark_final_minima_scopes_none_run_id_without_wiping_foreign_runs(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db
) -> None:
    """A run_id=None update must not disable run scoping, and a named run must not clear run_id=None rows."""
    db_path = stamped_db(
        tmp_path / "shared.db",
        [
            (
                pt2_atoms,
                -5.0,
                {
                    "final_id": "fid-legacy-old",
                    "final_unique_minimum": True,
                    "final_rank": 1,
                },
            ),
            (pt2_atoms, -6.0, {"final_id": "fid-legacy-new"}),
            (
                pt2_atoms,
                -7.0,
                {
                    "final_id": "fid-foreign",
                    "run_id": "run_foreign",
                    "final_unique_minimum": True,
                    "final_rank": 1,
                },
            ),
            (pt2_atoms, -8.0, {"final_id": "fid-run1", "run_id": "run_1"}),
        ],
        final=False,
    )

    # 1) Updating a run_id=None row clears stale run_id=None rows ONLY, preserving run_foreign.
    legacy_winner = pt2_atoms.copy()
    mark_final_minima_in_db(
        [
            {
                "atoms": legacy_winner,
                "rank": 1,
                "final_written": "min_1.xyz",
                "final_id": "fid-legacy-new",
            }
        ],
        base_dir=str(tmp_path),
        db_paths=[str(db_path)],
    )
    with connect(str(db_path)) as db:
        by_fid = {r.key_value_pairs["final_id"]: r.key_value_pairs for r in db.select()}
    assert by_fid["fid-legacy-old"].get("final_unique_minimum") is None
    assert by_fid["fid-legacy-new"].get("final_unique_minimum") is True
    assert by_fid["fid-foreign"].get("final_unique_minimum") is True

    # 2) Updating run_1 preserves both run_foreign AND run_id=None rows.
    run1_winner = pt2_atoms.copy()
    set_tags(run1_winner, run_id="run_1")
    mark_final_minima_in_db(
        [
            {
                "atoms": run1_winner,
                "rank": 1,
                "final_written": "min_2.xyz",
                "final_id": "fid-run1",
            }
        ],
        base_dir=str(tmp_path),
        db_paths=[str(db_path)],
    )
    with connect(str(db_path)) as db:
        by_fid = {r.key_value_pairs["final_id"]: r.key_value_pairs for r in db.select()}
    assert by_fid["fid-run1"].get("final_unique_minimum") is True
    assert by_fid["fid-legacy-new"].get("final_unique_minimum") is True
    assert by_fid["fid-foreign"].get("final_unique_minimum") is True


def test_clear_db_paths_preserves_foreign_run_tags_and_reports_cleared_details(
    tmp_path: Path, pt2_atoms: Atoms, stamped_db, caplog: pytest.LogCaptureFixture
) -> None:
    """clear_db_paths scopes clearing to the DB's run_id and populates rows_cleared / cleared_details."""
    run1_db = stamped_db(
        tmp_path / "run_1" / "ga_go.db",
        [
            (
                pt2_atoms.copy(),
                -5.0,
                {"run_id": "run_1", "final_id": "fid-r1-stale"},
            ),
            (
                pt2_atoms.copy(),
                -4.5,
                {"run_id": "run_foreign", "final_id": "fid-foreign-keep"},
            ),
        ],
        final=True,
    )
    with pytest.raises(SCGOValidationError, match="Missing atoms entry"):
        mark_final_minima_in_db(
            [{"atoms": None, "final_id": "ignored"}],
            base_dir=str(tmp_path),
            db_paths=[],
            clear_db_paths=[run1_db],
        )

    summary = mark_final_minima_in_db(
        [],
        base_dir=str(tmp_path),
        db_paths=[],
        clear_db_paths=[run1_db],
    )
    assert summary["rows_cleared"] == 1
    assert summary["cleared_details"]
    with connect(str(run1_db)) as db:
        by_fid = {r.key_value_pairs["final_id"]: r.key_value_pairs for r in db.select()}
    assert by_fid["fid-r1-stale"].get("final_unique_minimum") is None
    assert by_fid["fid-foreign-keep"].get("final_unique_minimum") is True

    # Flat DB with unresolvable run_id in clear_db_paths must NOT wipe attributed runs.
    flat_db = stamped_db(
        tmp_path / "shared_flat.db",
        [
            (pt2_atoms.copy(), -5.0, {"run_id": "run_keep", "final_id": "fid-keep"}),
            (pt2_atoms.copy(), -4.0, {"final_id": "fid-untagged"}),
        ],
        final=True,
    )
    with caplog.at_level("WARNING", logger="scgo.metadata.persist"):
        flat_summary = mark_final_minima_in_db(
            [],
            base_dir=str(tmp_path),
            db_paths=[],
            clear_db_paths=[flat_db],
        )
    assert flat_summary["rows_cleared"] == 1
    with connect(str(flat_db)) as db:
        flat_by_fid = {
            r.key_value_pairs["final_id"]: r.key_value_pairs for r in db.select()
        }
    assert flat_by_fid["fid-keep"].get("final_unique_minimum") is True
    assert flat_by_fid["fid-untagged"].get("final_unique_minimum") is None
    assert any("Could not resolve run_id" in r.getMessage() for r in caplog.records)

    # Missing DBs for a run logs warning without failing.
    miss_atoms = pt2_atoms.copy()
    miss_atoms.info["key_value_pairs"] = {"run_id": "run_missing"}
    with caplog.at_level("WARNING", logger="scgo.metadata.persist"):
        res_empty = mark_final_minima_in_db(
            [{"atoms": miss_atoms, "final_id": "fid-miss", "rank": 1}],
            base_dir=str(tmp_path / "empty_root"),
        )
    assert res_empty["rows_updated"] == 0
    assert any("No databases found" in r.getMessage() for r in caplog.records)
