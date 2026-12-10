"""``simple_go`` honours ``verbosity``/``rng`` and no longer drops ``**kwargs``."""

from __future__ import annotations

import logging
import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT

from scgo.algorithms.simple_go import simple_go

_SIMPLE_GO_LOGGER = "scgo.algorithms.simple_go"


def _pt2_with_calc() -> Atoms:
    atoms = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.calc = EMT()
    return atoms


def _records(caplog, level: int) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == _SIMPLE_GO_LOGGER and record.levelno == level
    ]


def test_simple_go_verbosity_zero_emits_no_info_logs(tmp_path, caplog, rng) -> None:
    with caplog.at_level(logging.DEBUG, logger=_SIMPLE_GO_LOGGER):
        minima = simple_go(
            _pt2_with_calc(),
            str(tmp_path / "quiet"),
            rng=rng,
            niter_local_relaxation=5,
            verbosity=0,
        )

    assert isinstance(minima, list)
    assert not _records(caplog, logging.INFO)
    assert not _records(caplog, logging.DEBUG)


def test_simple_go_verbosity_one_emits_info_logs(tmp_path, caplog, rng) -> None:
    with caplog.at_level(logging.DEBUG, logger=_SIMPLE_GO_LOGGER):
        simple_go(
            _pt2_with_calc(),
            str(tmp_path / "normal"),
            rng=rng,
            niter_local_relaxation=5,
            verbosity=1,
        )

    messages = [record.getMessage() for record in _records(caplog, logging.INFO)]
    assert any("simple optimization" in msg for msg in messages)


def test_simple_go_forwards_known_kwargs_and_rejects_unknown(tmp_path, rng) -> None:
    logfile = tmp_path / "relax.log"
    minima = simple_go(
        _pt2_with_calc(),
        str(tmp_path / "kwargs"),
        rng=rng,
        niter_local_relaxation=5,
        verbosity=2,
        logfile=str(logfile),
        system_type="gas_cluster",
    )

    assert os.path.exists(logfile)
    assert isinstance(minima, list)

    with pytest.raises(TypeError, match="unknown_kwarg"):
        simple_go(
            _pt2_with_calc(),
            str(tmp_path / "bad_kwargs"),
            rng=rng,
            niter_local_relaxation=5,
            unknown_kwarg="reject-me",  # type: ignore[call-arg]
        )


def test_simple_go_uses_rng_to_break_coincident_atoms(tmp_path) -> None:
    """Degenerate input is separated reproducibly using the supplied rng."""
    results = []
    for run in range(2):
        atoms = Atoms(
            "Pt2",
            positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=False,
        )
        atoms.calc = EMT()
        minima = simple_go(
            atoms,
            str(tmp_path / f"degenerate_{run}"),
            rng=np.random.default_rng(7),
            niter_local_relaxation=40,
            verbosity=0,
        )
        assert minima
        results.append(minima[0][1].get_positions())

    distance = float(np.linalg.norm(results[0][1] - results[0][0]))
    assert distance > 1e-3
    np.testing.assert_allclose(results[0], results[1])


def test_simple_go_clean_false_reuses_existing_db(tmp_path) -> None:
    """clean=False inserts and relaxes caller's atoms2 even after Run 1's structure was rejected."""
    import ase.db

    from scgo.metadata.atoms import get_tag

    out_dir = str(tmp_path / "reuse")
    # Disconnected Pt2 (8.0 A) fails post-relax validation in Run 1 -> rejected relaxed=0 row.
    atoms1 = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms1.calc = EMT()
    first = simple_go(
        atoms1,
        out_dir,
        rng=np.random.default_rng(1),
        niter_local_relaxation=1,
        verbosity=0,
        run_id="run_1",
        clean=True,
    )
    assert first == []

    # Distinct bonded Pt2 (2.6 A) in Run 2 must be inserted fresh and relaxed.
    atoms2 = _pt2_with_calc()
    second = simple_go(
        atoms2,
        out_dir,
        rng=np.random.default_rng(2),
        niter_local_relaxation=15,
        verbosity=0,
        run_id="run_2",
        clean=False,
    )
    assert len(second) == 1
    _e2, relaxed_atoms2 = second[0]
    assert get_tag(relaxed_atoms2, "run_id") == "run_2"
    assert relaxed_atoms2.get_distance(0, 1) < 3.0

    with ase.db.connect(str(tmp_path / "reuse" / "simple_go.db")) as conn:
        relaxed_gaids = {r.gaid for r in conn.select(relaxed=1) if hasattr(r, "gaid")}
        orphan_unrelaxed = [
            r
            for r in conn.select(relaxed=0)
            if hasattr(r, "gaid") and r.gaid not in relaxed_gaids
        ]
        assert len(orphan_unrelaxed) == 1
        assert int(getattr(orphan_unrelaxed[0], "extinct", 0)) == 1


def test_simple_go_invalid_structure_not_persisted_as_valid_minimum(
    tmp_path, monkeypatch
) -> None:
    """Invalid relaxed structure is not written to DB and clean=False keeps prior valid minima."""
    import importlib

    from ase_ga.data import DataConnection

    from scgo.database import close_data_connection
    from scgo.exceptions import SCGOValidationError

    simple_mod = importlib.import_module("scgo.algorithms.simple_go")

    # 1. Fresh DB: invalid structure must not be persisted.
    fresh_dir = tmp_path / "invalid_fresh"
    monkeypatch.setattr(
        simple_mod,
        "validate_minimum_structure",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            SCGOValidationError("injected invalid dimer")
        ),
    )
    minima = simple_go(
        _pt2_with_calc(),
        str(fresh_dir),
        rng=np.random.default_rng(10),
        niter_local_relaxation=3,
        verbosity=0,
        clean=True,
    )
    assert minima == []
    da = DataConnection(str(fresh_dir / "simple_go.db"))
    try:
        assert da.get_all_relaxed_candidates() == []
    finally:
        close_data_connection(da, log_errors=False)

    # 2. Reuse DB (clean=False): valid run followed by invalid run returns prior valid minimum.
    reuse_dir = tmp_path / "invalid_reuse"
    monkeypatch.undo()
    first = simple_go(
        _pt2_with_calc(),
        str(reuse_dir),
        rng=np.random.default_rng(11),
        niter_local_relaxation=5,
        verbosity=0,
        clean=True,
    )
    assert len(first) == 1

    monkeypatch.setattr(
        simple_mod,
        "validate_minimum_structure",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            SCGOValidationError("injected invalid second run")
        ),
    )
    second = simple_go(
        _pt2_with_calc(),
        str(reuse_dir),
        rng=np.random.default_rng(12),
        niter_local_relaxation=3,
        verbosity=0,
        clean=False,
    )
    assert len(second) == 1
