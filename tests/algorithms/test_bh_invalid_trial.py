"""A single invalid BH trial must not abort the whole run (regression)."""

from __future__ import annotations

import logging

import pytest
from ase import Atoms

from scgo.algorithms import basinhopping_go
from scgo.algorithms.basinhopping_go import bh_go
from scgo.exceptions import SCGOValidationError
from tests.helpers import _pt3_with_calc


def _patch_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
    fail_on_call: int,
) -> dict[str, int]:
    """Make ``validate_minimum_structure`` raise once, on ``fail_on_call``."""
    calls = {"n": 0}
    real = basinhopping_go.validate_minimum_structure

    def _flaky(atoms: Atoms, **kwargs: object) -> None:
        calls["n"] += 1
        if calls["n"] == fail_on_call:
            raise SCGOValidationError("injected invalid trial structure")
        real(atoms, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(basinhopping_go, "validate_minimum_structure", _flaky)
    return calls


def test_bh_run_completes_when_one_trial_is_invalid(
    tmp_path, monkeypatch, caplog, rng
) -> None:
    """The invalid trial is rejected and the remaining iterations still run."""
    # Call 1 validates the initial structure.
    # Each trial validates once before relax and once after; fail the first
    # trial's post-relax check (call 3 = initial + pre + post).
    calls = _patch_validation_failure(monkeypatch, fail_on_call=3)

    with caplog.at_level(logging.DEBUG, logger="scgo.algorithms.basinhopping_go"):
        minima = bh_go(
            atoms=_pt3_with_calc()[0],
            output_dir=str(tmp_path / "bh_invalid"),
            niter=3,
            temperature=0.0,
            dr=0.3,
            niter_local_relaxation=3,
            verbosity=2,
            rng=rng,
        )

    # Initial + 3 trials × (pre + post), with one post-relax rejection:
    # initial(1) + trial0 pre(2) post-fail(3) + trial1 pre(4) post(5)
    # + trial2 pre(6) post(7) = 7.
    assert calls["n"] == 7
    assert isinstance(minima, list)
    assert len(minima) >= 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("rejecting invalid trial structure" in msg for msg in messages)


def test_bh_run_completes_when_last_trial_is_invalid(
    tmp_path, monkeypatch, rng
) -> None:
    """A rejected final trial still yields the minima collected so far."""
    # niter=2: initial(1), t0 pre(2) post(3), t1 pre(4) post-fail(5).
    calls = _patch_validation_failure(monkeypatch, fail_on_call=5)

    minima = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=str(tmp_path / "bh_invalid_last"),
        niter=2,
        temperature=0.0,
        dr=0.3,
        niter_local_relaxation=3,
        verbosity=0,
        rng=rng,
    )

    assert calls["n"] == 5
    assert isinstance(minima, list)
    assert len(minima) >= 1


def test_bh_invalid_initial_seed_does_not_poison_later_trials(
    tmp_path, monkeypatch, rng
) -> None:
    """An invalid initial seed stays as walk start but later trials remain returnable."""
    from scgo.metadata.atoms import get_tag

    calls = _patch_validation_failure(monkeypatch, fail_on_call=1)

    minima = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=str(tmp_path / "bh_bad_seed"),
        niter=2,
        temperature=0.0,
        dr=0.3,
        niter_local_relaxation=3,
        verbosity=0,
        rng=rng,
        deduplicate=False,
    )

    assert calls["n"] >= 2
    assert len(minima) >= 1
    assert all(
        bool(get_tag(atoms, "ga_eligible", default=False)) for _, atoms in minima
    )


def test_bh_go_clean_false_reuses_existing_db(tmp_path, monkeypatch, rng) -> None:
    """clean=False inserts and relaxes the new caller atoms even after a rejected Run 1 trial."""
    import ase.db
    from ase.calculators.emt import EMT

    from scgo.metadata.atoms import get_tag

    out_dir = str(tmp_path / "bh_reuse")
    # Fail Run 1's first trial post-relax so a rejected relaxed=0 row exists in bh_go.db.
    _patch_validation_failure(monkeypatch, fail_on_call=3)
    first = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=out_dir,
        niter=1,
        dr=0.15,
        niter_local_relaxation=2,
        verbosity=0,
        run_id="run_1",
        clean=True,
        rng=rng,
    )
    assert len(first) == 1

    # Restore normal validation and pass a distinct linear Pt3 geometry on Run 2.
    monkeypatch.undo()
    atoms2 = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.45, 0.0, 0.0], [4.90, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms2.calc = EMT()
    second = bh_go(
        atoms=atoms2,
        output_dir=out_dir,
        niter=1,
        dr=0.01,
        temperature=0.0,
        niter_local_relaxation=1,
        verbosity=0,
        run_id="run_2",
        clean=False,
        rng=rng,
    )
    assert len(second) >= 1
    assert all(get_tag(a, "run_id") == "run_2" for _, a in second)
    # Linear Pt3 end-to-end distance (>4.0 A) confirms atoms2 was relaxed, not Run 1's triangle (~2.5 A).
    assert all(a.get_distance(0, 2) > 4.0 for _, a in second)

    with ase.db.connect(str(tmp_path / "bh_reuse" / "bh_go.db")) as conn:
        relaxed_gaids = {r.gaid for r in conn.select(relaxed=1) if hasattr(r, "gaid")}
        orphan_unrelaxed = [
            r
            for r in conn.select(relaxed=0)
            if hasattr(r, "gaid") and r.gaid not in relaxed_gaids
        ]
        assert orphan_unrelaxed
        assert all(int(getattr(r, "extinct", 0)) == 1 for r in orphan_unrelaxed)


def test_bh_go_preserve_trial_none_counts_rejected_invalid(
    tmp_path, monkeypatch, rng
) -> None:
    """If preserve_mutant_symmetry returns None, bh_go skips the trial and counts it."""
    timings: list[dict] = []
    monkeypatch.setattr(
        basinhopping_go,
        "preserve_mutant_symmetry",
        lambda *_args, **_kwargs: None,
    )
    minima = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=str(tmp_path / "bh_preserve_none"),
        niter=3,
        dr=0.2,
        niter_local_relaxation=2,
        verbosity=0,
        timing_collector=timings,
        rng=rng,
    )
    assert len(minima) == 1
    assert timings[-1]["counters"]["rejected_invalid"] == 3


def test_bh_go_deduplicate_false_sorts_by_fitness(tmp_path, rng) -> None:
    """deduplicate=False still sorts minima by fitness (e.g. high_energy descending)."""
    minima = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=str(tmp_path / "bh_nodup_sort"),
        niter=3,
        dr=0.3,
        temperature=1e6,
        niter_local_relaxation=2,
        fitness_strategy="high_energy",
        deduplicate=False,
        verbosity=0,
        rng=rng,
    )
    assert len(minima) >= 2
    energies = [float(e) for e, _ in minima]
    assert energies == sorted(energies, reverse=True)


def test_move_atoms_tag_groups_supports_force_strategies() -> None:
    """_move_atoms with move_by_tag_groups=True ranks groups by force magnitude."""
    import numpy as np

    atoms = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 5.0, 0], [2.5, 5.0, 0]],
        cell=[15, 15, 15],
        pbc=False,
    )
    atoms.set_tags([0, 0, 1, 1])
    forces = np.array(
        [
            [0.01, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
        ]
    )

    moved_high, desc_high = basinhopping_go._move_atoms(
        atoms,
        dr=0.2,
        move_fraction=0.5,
        move_strategy="highest_force",
        rng=np.random.default_rng(0),
        move_by_tag_groups=True,
        recenter_com=False,
        forces=forces,
    )
    assert desc_high == "Moved_atoms: [3,4]"
    assert np.allclose(moved_high.positions[:2], atoms.positions[:2])
    assert not np.allclose(moved_high.positions[2:], atoms.positions[2:])

    moved_low, desc_low = basinhopping_go._move_atoms(
        atoms,
        dr=0.2,
        move_fraction=0.5,
        move_strategy="lowest_force",
        rng=np.random.default_rng(0),
        move_by_tag_groups=True,
        recenter_com=False,
        forces=forces,
    )
    assert desc_low == "Moved_atoms: [1,2]"
    assert not np.allclose(moved_low.positions[:2], atoms.positions[:2])
    assert np.allclose(moved_low.positions[2:], atoms.positions[2:])
