"""Tests for TS tagging into the correct per-run database."""

from __future__ import annotations

import os

from ase import Atoms

from scgo.metadata.atoms import set_tags
from scgo.ts_search.ts_network import tag_unique_ts_in_databases


def test_tag_unique_ts_uses_source_db_relpath(tmp_path, monkeypatch) -> None:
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

    written: list[str] = []

    def fake_add_ts_to_database(**kwargs):
        written.append(kwargs["db_file"])
        return True

    monkeypatch.setattr(
        "scgo.ts_search.ts_network.add_ts_to_database",
        fake_add_ts_to_database,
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
    assert written == [db_b]


def test_add_ts_to_database_preserves_surface_slab_coordinates(tmp_path):
    """Periodic / surface TS structures must not be shifted by ``.center()``."""
    import numpy as np
    from ase.build import fcc111
    from ase.constraints import FixAtoms

    from scgo.database import get_connection
    from scgo.database.connection import close_data_connection
    from scgo.database.helpers import setup_database
    from scgo.metadata.atoms import get_tag
    from scgo.ts_search.ts_network import add_ts_to_database

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 1.8
    ts_atoms = slab.copy() + Atoms("O", positions=[[0.25, 0.35, z0]])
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
