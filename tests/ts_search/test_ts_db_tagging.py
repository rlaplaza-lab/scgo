"""Tests for TS tagging into the correct per-run database."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from ase import Atoms

from scgo.database import close_data_connection, get_connection, setup_database
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import get_tag, set_tags
from scgo.ts_search.ts_network import (
    _existing_canonical_ts_entries,
    add_ts_to_database,
    tag_unique_ts_in_databases,
)
from tests.ts_search.neb_fixtures import pt_slab


def test_tag_unique_ts_uses_source_db_relpath(tmp_path, monkeypatch) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    tmpl = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    for run_d in (run_a, run_b):
        da = setup_database(run_d, "ga_go.db", tmpl, initial_candidate=tmpl)
        close_data_connection(da)
    db_a = str(run_a / "ga_go.db")
    db_b = str(run_b / "ga_go.db")

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.list_discovered_db_paths_with_run",
        lambda *a, **k: [(db_a, "run_a"), (db_b, "run_b")],
    )

    min_a = Atoms("Pt2", positions=[[0, 0, 0], [1, 0, 0]])
    min_b = Atoms("Pt2", positions=[[0, 0, 0], [1.1, 0, 0]])
    set_tags(
        min_a,
        source_db="ga_go.db",
        source_db_relpath=os.path.relpath(db_b, tmp_path),
        run_id="run_b",
        confid=1,
    )
    set_tags(
        min_b,
        source_db="ga_go.db",
        source_db_relpath=os.path.relpath(db_b, tmp_path),
        run_id="run_b",
        confid=2,
    )
    minima = [(-1.0, min_a), (-0.9, min_b)]
    ts_atoms = Atoms("Pt2", positions=[[0, 0, 0], [1.05, 0, 0]])
    unique_ts = [
        {
            "ts_energy": -0.5,
            "_atoms_obj": ts_atoms,
            "filename": "ts_0_1.xyz",
            "connected_edges": [
                {
                    "pair_id": "0_1",
                    "minima_indices": [0, 1],
                    "barrier_height": 0.4,
                    "neb_converged": True,
                    "minima_provenance": None,
                }
            ],
        }
    ]

    added = tag_unique_ts_in_databases(unique_ts, minima, str(tmp_path))
    assert added == 1
    with get_connection(db_a) as conn_a, get_connection(db_b) as conn_b:
        assert not [
            r
            for r in conn_a.get_all_relaxed_candidates()
            if get_tag(r, "final_unique_ts")
        ]
        assert (
            len(
                [
                    r
                    for r in conn_b.get_all_relaxed_candidates()
                    if get_tag(r, "final_unique_ts")
                ]
            )
            == 1
        )


def test_add_ts_to_database_preserves_surface_slab_coordinates(tmp_path):
    """Periodic / surface TS structures must not be shifted by ``.center()``."""
    import numpy as np
    from ase.constraints import FixAtoms

    slab, n_slab, z_top = pt_slab(size=(2, 2, 2))
    ts_atoms = slab.copy() + Atoms("O", positions=[[0.25, 0.35, z_top + 1.8]])
    ts_atoms.set_constraint(FixAtoms(indices=list(range(n_slab))))
    set_tags(ts_atoms, n_slab_atoms=n_slab, system_type="surface_adsorbate")
    orig_pos = ts_atoms.get_positions().copy()

    da = setup_database(tmp_path, "ga_go.db", ts_atoms, initial_candidate=ts_atoms)
    close_data_connection(da)
    db_file = str(tmp_path / "ga_go.db")

    ok = add_ts_to_database(
        ts_structure=ts_atoms,
        ts_energy=-12.3,
        minima_idx_1=0,
        minima_idx_2=1,
        db_file=db_file,
        pair_id="0_1",
        barrier_height=0.45,
        canonical_ts=True,
    )
    assert ok is True

    with get_connection(db_file) as conn:
        ts_rows = [
            r
            for r in conn.get_all_relaxed_candidates()
            if get_tag(r, "is_transition_state")
        ]
    assert len(ts_rows) == 1
    np.testing.assert_allclose(ts_rows[0].get_positions(), orig_pos, atol=1e-8)


def test_tag_unique_ts_in_databases_is_idempotent(tmp_path):
    """Calling ``tag_unique_ts_in_databases`` twice must not insert duplicate TS rows."""
    from scgo.database import get_connection
    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database
    from scgo.metadata.atoms import get_tag

    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    template = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(run_dir, "ga_go.db", template, initial_candidate=template)
    close_data_connection(da)
    db_path = str(run_dir / "ga_go.db")

    min_a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    min_b = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]])
    for m, cid in ((min_a, 1), (min_b, 2)):
        set_tags(
            m,
            source_db="ga_go.db",
            source_db_relpath=os.path.relpath(db_path, tmp_path),
            run_id="run_001",
            confid=cid,
        )
    minima = [(-1.0, min_a), (-0.9, min_b)]
    ts_atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.65, 0.2, 0.0]])
    unique_ts = [
        {
            "ts_energy": -0.5,
            "_atoms_obj": ts_atoms,
            "filename": "ts_0_1.xyz",
            "connected_edges": [
                {
                    "pair_id": "0_1",
                    "minima_indices": [0, 1],
                    "barrier_height": 0.4,
                    "neb_converged": True,
                    "minima_provenance": None,
                }
            ],
        }
    ]

    first = tag_unique_ts_in_databases(unique_ts, minima, str(tmp_path))
    second = tag_unique_ts_in_databases(unique_ts, minima, str(tmp_path))
    assert first == 1
    assert second == 0

    with get_connection(db_path) as conn:
        ts_rows = [
            r
            for r in conn.get_all_relaxed_candidates()
            if get_tag(r, "final_unique_ts")
        ]
    assert len(ts_rows) == 1


def test_tag_unique_ts_refuses_arbitrary_db_on_ambiguous_basename(
    tmp_path, monkeypatch
) -> None:
    """Multiple DBs sharing a basename without a matching run_id must not pick paths[0]."""
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    db_a = str(run_a / "ga_go.db")
    db_b = str(run_b / "ga_go.db")
    open(db_a, "a").close()
    open(db_b, "a").close()

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.list_discovered_db_paths_with_run",
        lambda *a, **k: [(db_a, "run_a"), (db_b, "run_b")],
    )
    monkeypatch.setattr(
        "scgo.ts_search.ts_network.add_ts_to_database",
        lambda **_k: (_ for _ in ()).throw(
            AssertionError("must not write to arbitrary DB")
        ),
    )

    min_a = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])
    min_b = Atoms("Pt2", positions=[[0, 0, 0], [1.2, 0, 0]])
    set_tags(min_a, source_db="ga_go.db", run_id="run_missing", confid=1)
    set_tags(min_b, source_db="ga_go.db", run_id="run_missing", confid=2)
    minima = [(-1.0, min_a), (-0.9, min_b)]
    unique_ts = [
        {
            "ts_energy": -0.5,
            "_atoms_obj": Atoms("Pt2", positions=[[0, 0, 0], [1.1, 0, 0]]),
            "filename": "ts_0_1.xyz",
            "connected_edges": [
                {
                    "pair_id": "0_1",
                    "minima_indices": [0, 1],
                    "barrier_height": 0.4,
                    "neb_converged": True,
                    "minima_provenance": None,
                }
            ],
        }
    ]
    assert tag_unique_ts_in_databases(unique_ts, minima, str(tmp_path)) == 0


def test_ts_network_supersedes_worse_ts_and_fails_closed_on_read_error(
    tmp_path, monkeypatch
) -> None:
    """Lower-energy canonical TS demotes prior row; DB read failure skips writing."""
    import sqlite3

    import pytest
    from ase.db import connect

    import scgo.ts_search.ts_network as tsn
    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database

    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    tmpl = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(run_dir, "ga_go.db", tmpl, initial_candidate=tmpl)
    close_data_connection(da)
    db_file = run_dir / "ga_go.db"

    ts1 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]])
    ts2 = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    item1 = {
        "pair_id": "0_1",
        "ts_energy": -1.0,
        "barrier_height": 0.6,
        "minima_indices": [0, 1],
        "connected_edges": [
            {"pair_id": "0_1", "minima_indices": [0, 1], "barrier_height": 0.6}
        ],
        "n_imaginary_modes": 1,
        "_atoms_obj": ts1,
    }
    item2 = {
        "pair_id": "0_1",
        "ts_energy": -1.4,
        "barrier_height": 0.2,
        "minima_indices": [0, 1],
        "connected_edges": [
            {"pair_id": "0_1", "minima_indices": [0, 1], "barrier_height": 0.2}
        ],
        "n_imaginary_modes": 1,
        "_atoms_obj": ts2,
    }
    m0, m1 = tmpl.copy(), tmpl.copy()
    set_tags(
        m0, run_id="run_001", source_db="ga_go.db", source_db_relpath="run_001/ga_go.db"
    )
    set_tags(
        m1, run_id="run_001", source_db="ga_go.db", source_db_relpath="run_001/ga_go.db"
    )
    minima = [(-1.6, m0), (-1.6, m1)]
    tag_unique_ts_in_databases([item1], minima, base_dir=str(tmp_path))
    tag_unique_ts_in_databases([item2], minima, base_dir=str(tmp_path))

    with connect(str(db_file)) as db:
        canonical = [
            r for r in db.select() if r.key_value_pairs.get("final_unique_ts") is True
        ]
    assert len(canonical) == 1
    assert -float(canonical[0].key_value_pairs["raw_score"]) == pytest.approx(-1.4)
    assert canonical[0].key_value_pairs["n_imaginary_modes"] == 1

    # Fail closed on DB read error: do not insert duplicate rows.
    monkeypatch.setattr(
        tsn,
        "_existing_canonical_ts_entries",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            sqlite3.OperationalError("simulated read failure")
        ),
    )
    summary = tag_unique_ts_in_databases([item2], minima, base_dir=str(tmp_path))
    assert summary == 0


def test_ts_network_skips_insert_when_existing_canonical_lacks_row_id_or_energy(
    tmp_path, monkeypatch, caplog
) -> None:
    """Missing row_id or energy on an existing canonical row fails closed without inserting."""
    import logging

    from ase.db import connect

    import scgo.ts_search.ts_network as tsn
    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database

    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    tmpl = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(run_dir, "ga_go.db", tmpl, initial_candidate=tmpl)
    close_data_connection(da)
    db_file = run_dir / "ga_go.db"

    m0, m1 = tmpl.copy(), tmpl.copy()
    for m in (m0, m1):
        set_tags(
            m,
            run_id="run_001",
            source_db="ga_go.db",
            source_db_relpath="run_001/ga_go.db",
        )
    minima = [(-1.6, m0), (-1.6, m1)]
    item = {
        "pair_id": "0_1",
        "ts_energy": -1.4,
        "barrier_height": 0.2,
        "minima_indices": [0, 1],
        "connected_edges": [
            {"pair_id": "0_1", "minima_indices": [0, 1], "barrier_height": 0.2}
        ],
        "n_imaginary_modes": 1,
        "_atoms_obj": Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]]),
    }
    pair_key = ("pair_id", "0_1")

    for prior_row, expected_msg in (
        (
            tsn._CanonicalTsRow(
                row_id=None,
                energy=-1.0,
                keys_by_kind={"pair_id": pair_key},
                run_id="run_001",
            ),
            "missing row_id",
        ),
        (
            tsn._CanonicalTsRow(
                row_id=1,
                energy=None,
                keys_by_kind={"pair_id": pair_key},
                run_id="run_001",
            ),
            "missing energy",
        ),
    ):
        monkeypatch.setattr(
            tsn,
            "_existing_canonical_ts_entries",
            lambda *_a, row=prior_row, **_kw: {pair_key: [row]},
        )
        with caplog.at_level(logging.WARNING, logger="scgo.ts_search.ts_network"):
            caplog.clear()
            written = tag_unique_ts_in_databases([item], minima, base_dir=str(tmp_path))
        assert written == 0
        assert expected_msg in caplog.text
        with connect(str(db_file)) as db:
            canonical = [
                r
                for r in db.select()
                if r.key_value_pairs.get("final_unique_ts") is True
            ]
        assert canonical == []


def test_legacy_pair_id_only_canonical_row_superseded_atomically(tmp_path) -> None:
    """A legacy pair_id-only canonical row is demoted when a better TS with endpoint IDs arrives."""
    import pytest
    from ase.db import connect

    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database
    from scgo.ts_search.ts_network import add_ts_to_database

    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    tmpl = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    da = setup_database(run_dir, "ga_go.db", tmpl, initial_candidate=tmpl)
    close_data_connection(da)
    db_file = run_dir / "ga_go.db"

    # Seed legacy canonical row keyed only by pair_id (no minima_confids / minima_unique_ids).
    legacy_ts = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.95, 0.0, 0.0]])
    assert (
        add_ts_to_database(
            ts_structure=legacy_ts,
            ts_energy=-1.0,
            minima_idx_1=0,
            minima_idx_2=1,
            db_file=str(db_file),
            pair_id="0_1",
            barrier_height=0.6,
            canonical_ts=True,
            n_imaginary_modes=1,
        )
        is True
    )

    m0, m1 = tmpl.copy(), tmpl.copy()
    set_tags(
        m0,
        run_id="run_001",
        source_db="ga_go.db",
        source_db_relpath="run_001/ga_go.db",
        confid=10,
    )
    m0.info["key_value_pairs"]["unique_id"] = "u_0"
    set_tags(
        m1,
        run_id="run_001",
        source_db="ga_go.db",
        source_db_relpath="run_001/ga_go.db",
        confid=11,
    )
    m1.info["key_value_pairs"]["unique_id"] = "u_1"
    better_ts = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    better_item = {
        "pair_id": "0_1",
        "ts_energy": -1.5,
        "barrier_height": 0.1,
        "minima_indices": [0, 1],
        "connected_edges": [
            {
                "pair_id": "0_1",
                "minima_indices": [0, 1],
                "barrier_height": 0.1,
                "neb_converged": True,
            }
        ],
        "n_imaginary_modes": 1,
        "_atoms_obj": better_ts,
    }
    added = tag_unique_ts_in_databases(
        [better_item], [(-1.6, m0), (-1.6, m1)], base_dir=str(tmp_path)
    )
    assert added == 1

    with connect(str(db_file)) as db:
        all_ts = [
            r
            for r in db.select()
            if r.key_value_pairs.get("is_transition_state") is True
        ]
        canonical = [
            r for r in all_ts if r.key_value_pairs.get("final_unique_ts") is True
        ]
    assert len(all_ts) == 2
    assert len(canonical) == 1
    assert -float(canonical[0].key_value_pairs["raw_score"]) == pytest.approx(-1.5)


def test_existing_canonical_ts_entries_indexes_all_canonical_keys(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    da_init = setup_database(
        tmp_path, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms
    )
    close_data_connection(da_init)
    db_file = tmp_path / "ga_go.db"
    ts = pt2_atoms.copy()
    set_tags(ts, minima_unique_ids=["u1", "u2"], minima_confids=[10, 20])
    assert add_ts_to_database(
        ts_structure=ts,
        ts_energy=-0.5,
        minima_idx_1=0,
        minima_idx_2=1,
        db_file=str(db_file),
        pair_id="0_1",
        barrier_height=0.4,
        canonical_ts=True,
        neb_converged=True,
        n_imaginary_modes=1,
    )
    with get_connection(db_file) as da:
        entries = _existing_canonical_ts_entries(da)
    assert ("unique_ids", "u1", "u2") in entries
    assert ("confids", "10", "20") in entries
    assert ("pair_id", "0_1") in entries


def test_add_ts_to_database_strips_inherited_tags_and_rejects_non_finite(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    da = setup_database(tmp_path, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms)
    close_data_connection(da)
    db_file = tmp_path / "ga_go.db"

    with pytest.raises(SCGOValidationError, match="ts_energy"):
        add_ts_to_database(
            pt2_atoms.copy(), float("nan"), 0, 1, str(db_file), "0_1", 0.5
        )
    with pytest.raises(SCGOValidationError, match="barrier_height"):
        add_ts_to_database(
            pt2_atoms.copy(), -1.0, 0, 1, str(db_file), "0_1", float("inf")
        )

    ts = pt2_atoms.copy()
    ts.info["confid"] = 55
    set_tags(ts, final_unique_minimum=True, final_id="stale_fid", systems_row_id=99)
    assert add_ts_to_database(
        ts, -0.8, 0, 1, str(db_file), "0_1", 0.4, canonical_ts=True
    )
    with get_connection(db_file) as da_chk:
        row = next(da_chk.c.select(is_transition_state=True))
        assert row.get("final_unique_minimum") is None
        assert row.get("final_id") is None
        assert row.get("systems_row_id") is None
        assert row.get("confid") != 55


def test_tag_unique_ts_in_databases_distinct_unique_ids_same_pair_id(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    run_dir = tmp_path / "run_20260101_000000"
    run_dir.mkdir(parents=True)
    da = setup_database(run_dir, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms)
    close_data_connection(da)

    def _make_min(uid: str, cid: int) -> Atoms:
        a = pt2_atoms.copy()
        set_tags(
            a,
            source_db="ga_go.db",
            source_db_relpath="run_20260101_000000/ga_go.db",
            confid=cid,
        )
        # ASE DB loaders store unique_id directly in key_value_pairs (reserved key).
        a.info.setdefault("key_value_pairs", {})["unique_id"] = uid
        return a

    def _make_ts(energy: float) -> list[dict[str, object]]:
        return [
            {
                "ts_energy": energy,
                "_atoms_obj": pt2_atoms.copy(),
                "connected_edges": [
                    {
                        "pair_id": "0_1",
                        "minima_indices": [0, 1],
                        "barrier_height": 0.5,
                        "neb_converged": True,
                    }
                ],
            }
        ]

    # Two batches with distinct minima unique_ids but the same pair_id="0_1".
    minima_1 = [(-1.0, _make_min("uA", 1)), (-0.9, _make_min("uB", 2))]
    minima_2 = [(-1.2, _make_min("uC", 3)), (-1.1, _make_min("uD", 4))]
    assert tag_unique_ts_in_databases(_make_ts(-0.5), minima_1, str(tmp_path)) == 1
    assert tag_unique_ts_in_databases(_make_ts(-0.7), minima_2, str(tmp_path)) == 1

    with get_connection(run_dir / "ga_go.db") as da_chk:
        assert len(list(da_chk.c.select(final_unique_ts=True))) == 2


def test_merged_ts_cluster_writes_each_edges_own_ts_energy_and_scopes_pair_id_across_runs(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    """Merged multi-edge TS clusters pair each edge's own ts_energy with its barrier; distinct runs don't collide on bare pair_id."""
    from scgo.database.connection import close_data_connection

    run_dir = tmp_path / "run_merged"
    run_dir.mkdir()
    da = setup_database(run_dir, "ga_go.db", pt2_atoms, remove_existing=True)
    close_data_connection(da)

    def _make_min(run_id: str, cid: int) -> Atoms:
        a = pt2_atoms.copy()
        set_tags(
            a,
            source_db="ga_go.db",
            source_db_relpath="run_merged/ga_go.db",
            run_id=run_id,
            confid=cid,
        )
        return a

    minima = [
        (-1.0, _make_min("run_A", 1)),
        (-0.9, _make_min("run_A", 2)),
        (-0.8, _make_min("run_A", 3)),
    ]
    merged_ts: list[dict[str, object]] = [
        {
            "ts_energy": -0.50,
            "_atoms_obj": pt2_atoms.copy(),
            "connected_edges": [
                {
                    "pair_id": "0_1",
                    "minima_indices": [0, 1],
                    "ts_energy": -0.50,
                    "barrier_height": 0.50,
                    "neb_converged": True,
                },
                {
                    "pair_id": "1_2",
                    "minima_indices": [1, 2],
                    "ts_energy": -0.45,
                    "barrier_height": 0.45,
                    "neb_converged": True,
                },
            ],
        }
    ]
    from scgo.metadata.atoms import get_tag

    assert tag_unique_ts_in_databases(merged_ts, minima, str(tmp_path)) == 2
    with get_connection(run_dir / "ga_go.db") as da_chk:
        by_pid = {
            get_tag(
                r.toatoms(add_additional_information=True), "ts_pair_id"
            ): r.toatoms(add_additional_information=True)
            for r in da_chk.c.select(final_unique_ts=True)
        }
    assert get_tag(by_pid["0_1"], "potential_energy") == pytest.approx(-0.50)
    assert get_tag(by_pid["0_1"], "ts_barrier_height") == pytest.approx(0.50)
    assert get_tag(by_pid["1_2"], "potential_energy") == pytest.approx(-0.45)
    assert get_tag(by_pid["1_2"], "ts_barrier_height") == pytest.approx(0.45)

    # Bare pair_id="0_1" from a different run_id (no unique_ids/confids) must not overwrite run_A's row.
    def _bare_min(run_id: str) -> Atoms:
        a = pt2_atoms.copy()
        set_tags(
            a,
            source_db="ga_go.db",
            source_db_relpath="run_merged/ga_go.db",
            run_id=run_id,
        )
        return a

    minima_other_run = [(-1.0, _bare_min("run_B")), (-0.9, _bare_min("run_B"))]
    other_ts: list[dict[str, object]] = [
        {
            "ts_energy": -0.60,
            "_atoms_obj": pt2_atoms.copy(),
            "connected_edges": [
                {
                    "pair_id": "0_1",
                    "minima_indices": [0, 1],
                    "ts_energy": -0.60,
                    "barrier_height": 0.40,
                    "neb_converged": True,
                }
            ],
        }
    ]
    assert tag_unique_ts_in_databases(other_ts, minima_other_run, str(tmp_path)) == 1
    with get_connection(run_dir / "ga_go.db") as da_chk:
        rows_01 = [
            r
            for r in da_chk.c.select(final_unique_ts=True)
            if get_tag(r.toatoms(add_additional_information=True), "ts_pair_id")
            == "0_1"
        ]
    assert len(rows_01) == 2
