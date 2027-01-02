"""Tests for basin-hopping global optimization moves, calculator retention, validation, and frame coherence."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import ase.db
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from numpy.random import Generator

from scgo.algorithms import basinhopping_go
from scgo.algorithms.basinhopping_go import _move_atoms, bh_go
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import get_tag
from scgo.system_types import get_system_policy
from scgo.utils.helpers import perform_local_relaxation
from tests.helpers import (
    _pt3_with_calc,
    assert_minima_structurally_valid,
    build_pt111_slab,
)

# Effectively always accept the trial in the Metropolis step.
_ALWAYS_ACCEPT_TEMPERATURE = 1e6


def test_accepted_structure_keeps_calculator_for_next_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accepted BH structures retain the live run calculator across iterations."""
    atoms, calc = _pt3_with_calc()
    seen_calcs: list[object] = []
    real_move = basinhopping_go._move_atoms

    def _spy_move(atoms_in: Atoms, *args: Any, **kwargs: Any) -> Any:
        seen_calcs.append(atoms_in.calc)
        return real_move(atoms_in, *args, **kwargs)

    monkeypatch.setattr(basinhopping_go, "_move_atoms", _spy_move)

    minima = bh_go(
        atoms=atoms,
        output_dir=str(tmp_path / "bh_calc"),
        niter=3,
        temperature=_ALWAYS_ACCEPT_TEMPERATURE,
        dr=0.3,
        niter_local_relaxation=3,
        verbosity=0,
        rng=np.random.default_rng(0),
    )

    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=3)
    assert len(seen_calcs) == 3
    assert all(c is not None for c in seen_calcs)
    assert all(c is calc for c in seen_calcs[1:])


def test_force_based_move_survives_accepted_copy(tmp_path: Path) -> None:
    """``highest_force`` evaluates forces using the live calculator on accepted structures."""
    atoms, _calc = _pt3_with_calc()

    minima = bh_go(
        atoms=atoms,
        output_dir=str(tmp_path / "bh_forces"),
        niter=3,
        temperature=_ALWAYS_ACCEPT_TEMPERATURE,
        dr=0.3,
        move_strategy="highest_force",
        niter_local_relaxation=3,
        verbosity=0,
        rng=np.random.default_rng(1),
    )

    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=3)


def _patch_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
    fail_on_call: int,
) -> dict[str, int]:
    """Make ``validate_minimum_structure`` raise once, on ``fail_on_call``."""
    calls = {"n": 0}
    real = basinhopping_go.validate_minimum_structure

    def _flaky(atoms: Atoms, **kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == fail_on_call:
            raise SCGOValidationError("injected invalid trial structure")
        real(atoms, **kwargs)

    monkeypatch.setattr(basinhopping_go, "validate_minimum_structure", _flaky)
    return calls


def test_bh_run_completes_when_one_trial_is_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rng: Generator,
) -> None:
    """An invalid trial is rejected and the remaining iterations still run."""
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

    assert calls["n"] == 7
    assert len(minima) >= 1
    assert_minima_structurally_valid(minima, expected_n_atoms=3)
    messages = [record.getMessage() for record in caplog.records]
    assert any("rejecting invalid trial structure" in msg for msg in messages)


def test_bh_run_completes_when_last_trial_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """A rejected final trial still yields the minima collected so far."""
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
    assert_minima_structurally_valid(minima, expected_n_atoms=3)


def test_bh_invalid_initial_seed_does_not_poison_later_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """An invalid initial seed stays as walk start while later trials remain returnable."""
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


def test_bh_go_clean_false_reuses_existing_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """clean=False inserts and relaxes caller atoms even after a rejected Run 1 trial."""
    out_dir = str(tmp_path / "bh_reuse")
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """If preserve_mutant_symmetry returns None, bh_go skips the trial and counts it."""
    timings: list[dict[str, Any]] = []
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


def test_bh_go_deduplicate_false_sorts_by_fitness(
    tmp_path: Path, rng: Generator
) -> None:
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
    atoms = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 5.0, 0], [2.5, 5.0, 0]],
        cell=[15, 15, 15],
        pbc=False,
    )
    atoms.set_tags([1, 1, 2, 2])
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


def test_move_atoms_skips_com_recenter_on_surface(rng: Generator) -> None:
    slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=[True, True, False])
    z0 = float(slab.get_positions()[:, 2].max() + 1.5)
    atoms = slab.copy() + Atoms("Pt2", positions=[[0.5, 0.5, z0], [1.5, 0.6, z0]])
    movable = [len(slab), len(slab) + 1]
    slab_pos_before = atoms.get_positions()[: len(slab)].copy()

    moved, _desc = _move_atoms(
        atoms,
        dr=0.8,
        move_fraction=1.0,
        rng=rng,
        movable_indices=movable,
        recenter_com=False,
    )
    assert (
        np.linalg.norm(moved.get_positions()[movable] - atoms.get_positions()[movable])
        > 1e-6
    )
    np.testing.assert_allclose(moved.get_positions()[: len(slab)], slab_pos_before)


def test_move_atoms_recenters_com_for_gas(rng: Generator) -> None:
    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 2.1, 0.0]],
        cell=[20, 20, 20],
        pbc=False,
    )
    com_before = atoms.get_center_of_mass().copy()
    moved, _desc = _move_atoms(
        atoms,
        dr=0.5,
        move_fraction=1.0,
        rng=rng,
        recenter_com=True,
    )
    np.testing.assert_allclose(moved.get_center_of_mass(), com_before, atol=1e-8)


def test_move_atoms_single_tag_group_displaces_rigidly(rng: Generator) -> None:
    atoms = Atoms(
        "OHH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        cell=[20, 20, 20],
        pbc=False,
    )
    atoms.set_tags([1, 1, 1])
    before = atoms.get_positions().copy()
    moved, desc = _move_atoms(
        atoms,
        dr=0.5,
        move_fraction=1.0,
        rng=rng,
        movable_indices=[0, 1, 2],
        move_by_tag_groups=True,
        recenter_com=False,
    )
    delta = moved.get_positions() - before
    assert np.linalg.norm(delta) > 1e-6
    np.testing.assert_allclose(delta[0], delta[1], atol=1e-12)
    np.testing.assert_allclose(delta[0], delta[2], atol=1e-12)
    assert desc.startswith("Moved_atoms:")
    assert "none" not in desc


def test_move_atoms_zero_movable_honest_description(rng: Generator) -> None:
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    before = atoms.get_positions().copy()
    moved, desc = _move_atoms(
        atoms,
        dr=0.5,
        move_fraction=1.0,
        rng=rng,
        movable_indices=[],
    )
    np.testing.assert_allclose(moved.get_positions(), before)
    assert desc == "Moved_atoms: none"


def test_move_atoms_single_movable_atom_displaces(rng: Generator) -> None:
    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 2.1, 0.0]],
        cell=[20, 20, 20],
        pbc=False,
    )
    before = atoms.get_positions().copy()
    moved, desc = _move_atoms(
        atoms,
        dr=0.8,
        move_fraction=1.0,
        rng=rng,
        movable_indices=[1],
        recenter_com=False,
    )
    assert np.linalg.norm(moved.get_positions()[1] - before[1]) > 1e-6
    np.testing.assert_allclose(moved.get_positions()[0], before[0])
    np.testing.assert_allclose(moved.get_positions()[2], before[2])
    assert desc == "Moved_atoms: [2]"


def test_move_atoms_adsorbate_scale_does_not_throttle_core() -> None:
    """Mixed core+ads: adsorbate displacements respect scale while core may exceed it."""
    policy = get_system_policy("surface_cluster_adsorbate")
    scale = policy.adsorbate_move_scale
    assert policy.has_adsorbate
    assert scale < 1.0

    slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=[True, True, False])
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max() + 1.5)
    core = Atoms(
        "Pt2",
        positions=[[0.5, 0.5, z0], [2.0, 0.5, z0]],
    )
    ads = Atoms(
        "OH",
        positions=[[1.2, 1.5, z0 + 1.2], [1.2, 1.5, z0 + 2.16]],
    )
    atoms = slab.copy() + core + ads
    tags = np.zeros(len(atoms), dtype=int)
    tags[n_slab : n_slab + 2] = 0
    tags[n_slab + 2 :] = 1
    atoms.set_tags(tags)

    movable = list(range(n_slab, len(atoms)))
    core_idx = [n_slab, n_slab + 1]
    ads_idx = [n_slab + 2, n_slab + 3]
    dr = 1.0

    core_mags: list[float] = []
    ads_mags: list[float] = []
    for seed in range(40):
        moved, _desc = _move_atoms(
            atoms,
            dr=dr,
            move_fraction=1.0,
            rng=np.random.default_rng(seed),
            movable_indices=movable,
            recenter_com=False,
            adsorbate_movable_indices=ads_idx,
            adsorbate_dr=dr * scale,
            adsorbate_move_fraction=1.0,
        )
        delta = moved.get_positions() - atoms.get_positions()
        for i in core_idx:
            mag = float(np.linalg.norm(delta[i]))
            if mag > 1e-12:
                core_mags.append(mag)
        for i in ads_idx:
            mag = float(np.linalg.norm(delta[i]))
            if mag > 1e-12:
                ads_mags.append(mag)

    assert core_mags and ads_mags
    ads_bound = dr * scale * np.sqrt(3.0) + 1e-9
    assert max(ads_mags) <= ads_bound
    assert max(core_mags) > dr * scale


def test_move_atoms_adsorbate_only_respects_global_scale(rng: Generator) -> None:
    policy = get_system_policy("gas_cluster_adsorbate")
    scale = policy.adsorbate_move_scale
    atoms = Atoms(
        "OH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]],
        cell=[20, 20, 20],
        pbc=False,
    )
    atoms.set_tags([1, 1])
    before = atoms.get_positions().copy()
    dr = 1.0
    moved, _desc = _move_atoms(
        atoms,
        dr=dr * scale,
        move_fraction=1.0,
        rng=rng,
        movable_indices=[0, 1],
        recenter_com=False,
    )
    delta = moved.get_positions() - before
    mags = np.linalg.norm(delta, axis=1)
    assert np.all(mags <= dr * scale * np.sqrt(3.0) + 1e-9)
    assert np.any(mags > 1e-6)


def test_bh_surface_relax_keeps_slab_frame() -> None:
    """BH-style surface relax (center_after_relax=False, surface_mode=True) preserves slab coordinates."""

    class _NoOpOpt:
        def __init__(self, atoms: Atoms, **kwargs: Any) -> None:
            _ = kwargs
            self.atoms = atoms

        def run(self, fmax: float = 0.05, steps: int = 1) -> bool:
            _ = (fmax, steps)
            return True

    slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=[True, True, False])
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max() + 1.5)
    atoms = slab.copy() + Atoms("Pt", positions=[[1.0, 1.0, z0]])
    slab_before = atoms.get_positions()[:n_slab].copy()
    perform_local_relaxation(
        atoms,
        EMT(),
        _NoOpOpt,  # type: ignore[arg-type]
        fmax=1.0,
        steps=1,
        center_after_relax=False,
        surface_mode=True,
        n_slab=n_slab,
    )
    np.testing.assert_allclose(atoms.get_positions()[:n_slab], slab_before, atol=1e-8)


def test_bh_go_does_not_mutate_caller_atoms_and_rejects_penalty_energy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """bh_go preserves caller input atoms and rejects PENALTY_ENERGY seed/trials."""
    from scgo.constants import PENALTY_ENERGY

    atoms = Atoms(
        "Pt3",
        positions=[[0, 0, 0], [2.6, 0, 0], [1.3, 2.25, 0]],
        cell=[15, 15, 15],
        tags=[3, 3, 3],
    )
    calc = EMT()
    atoms.calc = calc
    pos_before, tags_before = atoms.get_positions().copy(), atoms.get_tags().copy()

    calls = 0
    real_relax = basinhopping_go.perform_local_relaxation

    def _penalty_after_first(a: Atoms, *ar: Any, **kw: Any) -> float:
        nonlocal calls
        calls += 1
        return PENALTY_ENERGY if calls > 1 else real_relax(a, *ar, **kw)

    monkeypatch.setattr(
        basinhopping_go, "perform_local_relaxation", _penalty_after_first
    )
    minima = bh_go(
        atoms,
        str(tmp_path / "bh_pen"),
        niter=2,
        niter_local_relaxation=2,
        verbosity=0,
        clean=True,
        rng=np.random.default_rng(1),
    )
    assert np.allclose(atoms.get_positions(), pos_before) and np.array_equal(
        atoms.get_tags(), tags_before
    )
    assert (
        atoms.calc is calc and len(minima) == 1 and minima[0][0] < 0.5 * PENALTY_ENERGY
    )

    monkeypatch.setattr(
        basinhopping_go, "perform_local_relaxation", lambda *_a, **_k: PENALTY_ENERGY
    )
    assert (
        bh_go(
            atoms,
            str(tmp_path / "bh_seed"),
            niter=2,
            niter_local_relaxation=2,
            verbosity=0,
            clean=True,
            rng=np.random.default_rng(2),
        )
        == []
    )


def test_bh_frozen_core_gas_adsorbate_projector_skips_connectivity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frozen-core gas_cluster_adsorbate BH calls projector with check_connectivity=False."""
    from scgo.system_types import AdsorbateDefinition

    atoms = Atoms(
        "Pt3OH",
        positions=[
            [0, 0, 0],
            [2.6, 0, 0],
            [1.3, 2.25, 0],
            [1.3, 0.75, 2.1],
            [1.3, 0.75, 3.07],
        ],
        cell=[16, 16, 16],
    )
    atoms.calc = EMT()
    seen: list[bool] = []
    real_proj = basinhopping_go.project_steric_and_connectivity

    def _spy_proj(*a: Any, **kw: Any) -> np.ndarray:
        seen.append(bool(kw.get("check_connectivity")))
        return real_proj(*a, **kw)

    monkeypatch.setattr(basinhopping_go, "project_steric_and_connectivity", _spy_proj)
    bh_go(
        atoms,
        str(tmp_path / "bh_fc"),
        niter=2,
        niter_local_relaxation=1,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=["Pt", "Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        freeze_core_geometry=True,
        reference_core=atoms[:3].copy(),
        verbosity=0,
        clean=True,
        rng=np.random.default_rng(4),
    )
    assert seen and all(flag is False for flag in seen)


def test_move_atoms_splits_tag_zero_per_atom_without_split_mode() -> None:
    """move_by_tag_groups=True splits tag==0 per-atom while keeping tag>0 rigid."""
    atoms = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.6, 0, 0], [0, 3.0, 0], [0, 3.97, 0]],
        cell=[15, 15, 15],
        pbc=False,
        tags=[0, 0, 1, 1],
    )
    before = atoms.get_positions().copy()
    moved, _ = _move_atoms(
        atoms,
        dr=0.3,
        move_fraction=1.0,
        rng=np.random.default_rng(7),
        move_by_tag_groups=True,
        recenter_com=False,
    )
    delta = moved.get_positions() - before
    # Tag 0 atoms got independent displacements; tag 1 moiety moved rigidly.
    assert not np.allclose(delta[0], delta[1])
    np.testing.assert_allclose(delta[2], delta[3], atol=1e-12)


def _surface_pt3_oh_for_bh() -> tuple[Atoms, Atoms, Atoms, Atoms, int]:
    slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=[True, True, False])
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    core = Atoms(
        "Pt3",
        positions=[
            [1.0, 1.0, z_top + 2.2],
            [3.6, 1.0, z_top + 2.2],
            [2.3, 3.25, z_top + 2.2],
        ],
    )
    oh = Atoms("OH", positions=[[2.3, 1.8, z_top + 4.2], [2.3, 1.8, z_top + 5.17]])
    return slab, core, oh, slab + core + oh, n_slab


@pytest.mark.parametrize("with_fixatoms", [False, True])
def test_bh_surface_frozen_core_reference_drags_adsorbate_and_bypasses_fixatoms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_fixatoms: bool
) -> None:
    """Explicit reference_core drags adsorbate with core even when FixAtoms is attached."""
    from ase.constraints import FixAtoms

    from scgo.algorithms.simple_go import _break_coincident_atoms
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.system_types import AdsorbateDefinition

    if with_fixatoms:
        coinc = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        coinc.set_constraint(FixAtoms(indices=[0, 1]))
        assert _break_coincident_atoms(coinc, np.random.default_rng(0)) is True
        assert float(np.linalg.norm(coinc.positions[1] - coinc.positions[0])) > 1.0

    slab, core, oh, combined, n_slab = _surface_pt3_oh_for_bh()
    if with_fixatoms:
        combined.set_constraint(FixAtoms(indices=list(range(len(combined)))))
    combined.calc = EMT()
    shift = np.array([1.2, 0.8, 0.0])
    ref_core = core.copy()
    ref_core.translate(shift)

    captured: list[np.ndarray] = []
    seen_n_top: list[int] = []
    seen_seat: list[bool] = []

    real_relax = basinhopping_go.perform_local_relaxation
    real_build = basinhopping_go.build_comparator_and_diversity
    real_seat = basinhopping_go.seat_positions_onto_slab

    def _spy_relax(a: Atoms, *args: Any, **kwargs: Any) -> float:
        if not captured:
            captured.append(a.get_positions().copy())
        return real_relax(a, *args, **kwargs)

    def _spy_build(*args: Any, **kwargs: Any) -> Any:
        comp, div = real_build(*args, **kwargs)
        seen_n_top.append(int(kwargs["n_top_default"]))
        return comp, div

    def _spy_seat(*args: Any, **kwargs: Any) -> np.ndarray:
        seen_seat.append(True)
        return real_seat(*args, **kwargs)

    monkeypatch.setattr(basinhopping_go, "perform_local_relaxation", _spy_relax)
    monkeypatch.setattr(basinhopping_go, "build_comparator_and_diversity", _spy_build)
    monkeypatch.setattr(basinhopping_go, "seat_positions_onto_slab", _spy_seat)
    bh_go(
        combined,
        output_dir=str(tmp_path / f"bh_ref_drag_{int(with_fixatoms)}"),
        niter=1,
        niter_local_relaxation=1,
        system_type="surface_cluster_adsorbate",
        surface_config=SurfaceSystemConfig(slab=slab),
        n_slab=n_slab,
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=["Pt", "Pt", "Pt"],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        freeze_core_geometry=True,
        reference_core=ref_core,
        verbosity=0,
        clean=True,
        rng=np.random.default_rng(5),
    )
    assert captured and seen_seat
    # Full mobile span (core + adsorbate = 5) preserved for uniqueness comparator.
    assert seen_n_top == [5]
    np.testing.assert_allclose(
        captured[0][n_slab : n_slab + 3], ref_core.get_positions(), atol=1e-6
    )
    np.testing.assert_allclose(
        captured[0][n_slab + 3 :], oh.get_positions() + shift, atol=1e-6
    )


def test_bh_shrinks_auto_dr_on_post_relax_structural_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto dr shrinks when a relaxed trial fails post-relax structural validation."""
    seen_drs: list[float] = []
    real_move = basinhopping_go._move_atoms

    def _spy_move(a: Atoms, dr: float, *args: Any, **kwargs: Any) -> Any:
        seen_drs.append(float(dr))
        return real_move(a, dr, *args, **kwargs)

    monkeypatch.setattr(basinhopping_go, "_move_atoms", _spy_move)
    # Call 1 = initial seed, call 2 = iter 0 pre-relax, call 3 = iter 0 post-relax!
    _patch_validation_failure(monkeypatch, fail_on_call=3)

    bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=str(tmp_path / "bh_shrink"),
        niter=2,
        dr="auto",
        temperature=0.0,
        niter_local_relaxation=2,
        verbosity=0,
        clean=True,
        rng=np.random.default_rng(3),
    )
    assert len(seen_drs) == 2
    assert seen_drs[1] == pytest.approx(seen_drs[0] * 0.90, rel=1e-6)


def test_move_atoms_fixatoms_recenter_com_and_diversity_final_rescore() -> None:
    """_move_atoms bypasses FixAtoms during recenter_com; sort_minima_by_fitness rescores diversity."""
    from ase.constraints import FixAtoms

    from scgo.algorithms.search_context import sort_minima_by_fitness
    from scgo.utils.comparators import PureInteratomicDistanceComparator
    from scgo.utils.diversity_scorer import DiversityScorer
    from scgo.utils.fitness_strategies import (
        FitnessStrategy,
        get_fitness_from_atoms,
        set_fitness_in_atoms,
    )

    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]],
        cell=[18.0, 18.0, 18.0],
    )
    atoms.set_constraint(FixAtoms(indices=[0]))
    cm_before = atoms.get_center_of_mass().copy()
    moved, _ = _move_atoms(
        atoms,
        dr=0.4,
        move_fraction=1.0,
        rng=np.random.default_rng(11),
        movable_indices=[1, 2],
        recenter_com=True,
    )
    np.testing.assert_allclose(moved.get_center_of_mass(), cm_before, atol=1e-8)

    # Diversity rescoring: candidate A had high stale fitness before being added
    # to the reference pool; rescoring against final pool ranks novel B above A.
    a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], cell=[12] * 3)
    b = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [3.2, 0.0, 0.0]], cell=[12] * 3)
    set_fitness_in_atoms(a, 0.99, FitnessStrategy.DIVERSITY)
    set_fitness_in_atoms(b, 0.10, FitnessStrategy.DIVERSITY)
    scorer = DiversityScorer([a.copy()], PureInteratomicDistanceComparator())
    minima = [(-1.0, a), (-0.5, b)]
    sort_minima_by_fitness(
        minima,
        FitnessStrategy.DIVERSITY,
        logging.getLogger("test"),
        verbosity=0,
        diversity_scorer=scorer,
    )
    assert minima[0][1] is b
    assert float(get_fitness_from_atoms(b) or 0.0) > float(
        get_fitness_from_atoms(a) or 0.0
    )


def test_bh_go_validates_run_context_before_auto_budgets_and_guards_surface_config(
    tmp_path: Path,
) -> None:
    """Invalid surface_config raises SCGOValidationError before auto-budget probing."""
    from scgo.algorithms.search_context import resolve_auto_search_budgets

    atoms, _ = _pt3_with_calc()
    with pytest.raises(SCGOValidationError, match="surface_config"):
        bh_go(
            atoms=atoms,
            output_dir=str(tmp_path / "bh_bad_cfg"),
            niter="auto",
            system_type="surface_cluster",
            surface_config="not_a_surface_config",  # type: ignore[arg-type]
            verbosity=0,
            rng=np.random.default_rng(0),
        )

    # Direct resolve_auto_search_budgets call also tolerates non-SurfaceSystemConfig.
    niter, nrelax, _ = resolve_auto_search_budgets(
        algorithm="bh",
        niter=5,
        niter_local_relaxation=10,
        composition=["Pt", "Pt", "Pt"],
        system_type="gas_cluster",
        fmax=0.05,
        surface_config="invalid",  # type: ignore[arg-type]
    )
    assert niter == 5 and nrelax == 10


def test_bh_early_abort_returns_empty_on_clean_false_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """early_abort=True returns [] even when clean=False DB already holds prior minima."""
    from scgo.constants import PENALTY_ENERGY

    out_dir = str(tmp_path / "bh_abort_reuse")
    first = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=out_dir,
        niter=1,
        dr=0.2,
        niter_local_relaxation=2,
        verbosity=0,
        run_id="run_same",
        clean=True,
        rng=np.random.default_rng(1),
    )
    assert len(first) >= 1

    monkeypatch.setattr(
        basinhopping_go, "perform_local_relaxation", lambda *_a, **_k: PENALTY_ENERGY
    )
    aborted = bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=out_dir,
        niter=2,
        dr=0.2,
        niter_local_relaxation=2,
        verbosity=0,
        run_id="run_same",
        clean=False,
        rng=np.random.default_rng(2),
    )
    assert aborted == []


def test_move_atoms_excludes_fixatoms_when_movable_indices_none() -> None:
    """_move_atoms respects FixAtoms when movable_indices is None."""
    from ase.constraints import FixAtoms

    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]],
        cell=[18.0, 18.0, 18.0],
    )
    atoms.set_constraint(FixAtoms(indices=[0]))
    before = atoms.get_positions().copy()
    moved, desc = _move_atoms(
        atoms,
        dr=0.5,
        move_fraction=1.0,
        rng=np.random.default_rng(9),
        movable_indices=None,
    )
    np.testing.assert_allclose(moved.get_positions()[0], before[0], atol=1e-12)
    assert np.linalg.norm(moved.get_positions()[1:] - before[1:]) > 1e-6
    assert "1" not in desc


def test_bh_diversity_does_not_duplicate_reference_when_stuck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When BH rejects every step, diversity_scorer.add_reference is not spammed with duplicates."""
    from scgo.utils.comparators import PureInteratomicDistanceComparator
    from scgo.utils.diversity_scorer import DiversityScorer

    ref_seed = _pt3_with_calc()[0]
    ref_seed.positions[2, 2] = 0.8
    scorer = DiversityScorer([ref_seed], PureInteratomicDistanceComparator())
    added: list[int] = []
    real_add = scorer.add_reference

    def _spy_add(atoms: Atoms) -> None:
        added.append(len(atoms))
        real_add(atoms)

    monkeypatch.setattr(scorer, "add_reference", _spy_add)
    monkeypatch.setattr(
        basinhopping_go,
        "build_comparator_and_diversity",
        lambda *_a, **_k: (PureInteratomicDistanceComparator(), scorer),
    )
    monkeypatch.setattr(
        basinhopping_go,
        "preserve_mutant_symmetry",
        lambda *_a, **_k: None,
    )
    bh_go(
        atoms=_pt3_with_calc()[0],
        output_dir=str(tmp_path / "bh_div_stuck"),
        niter=4,
        dr=0.2,
        niter_local_relaxation=2,
        fitness_strategy="diversity",
        diversity_reference_db="dummy.db",
        diversity_update_interval=1,
        verbosity=0,
        clean=True,
        rng=np.random.default_rng(3),
    )
    # Initial seed added at most once across all 4 rejected iterations.
    assert len(added) == 1


def test_bh_go_rejects_unsupported_go_target_mode(tmp_path: Path) -> None:
    """bh_go fails fast on non-'any' go_target_mode when not satisfied by freeze_core_geometry."""
    from scgo.exceptions import SCGOValidationError
    from scgo.system_types import AdsorbateDefinition

    atoms = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0], [0, 0, 2.97]],
        cell=[12, 12, 12],
    )
    atoms.calc = EMT()
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    with pytest.raises(SCGOValidationError, match="not supported by basin hopping"):
        bh_go(
            atoms=atoms,
            output_dir=str(tmp_path / "bh_target"),
            niter=1,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=ads_def,
            go_target_mode="nanoparticle_restructuring",
            verbosity=0,
            clean=True,
            rng=np.random.default_rng(0),
        )


@pytest.mark.parametrize("freeze_ads", [False, True])
def test_project_bh_geometry_use_tags_matches_freeze_adsorbate_flag(
    monkeypatch: pytest.MonkeyPatch, freeze_ads: bool
) -> None:
    """_project_bh_geometry passes use_tags=False when freeze_adsorbate_internal_geometry=False."""
    from types import SimpleNamespace

    from scgo.system_types import StructureValidationPolicy

    atoms = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0], [0, 0, 2.97]],
        cell=[12, 12, 12],
        pbc=False,
    )
    atoms.set_tags([0, 0, 1, 1])

    seen_use_tags: list[bool] = []

    def _spy_project(pos: np.ndarray, *_args: Any, **kwargs: Any) -> np.ndarray:
        seen_use_tags.append(bool(kwargs["use_tags"]))
        return pos

    monkeypatch.setattr(
        basinhopping_go, "project_steric_and_connectivity", _spy_project
    )
    state = SimpleNamespace(
        exact_pg=None,
        movable_indices=[0, 1, 2, 3],
        n_frozen_prefix=0,
        surface_config=None,
        validation=StructureValidationPolicy(connectivity_factor=1.2),
        req_tables=(None, None),
        blmin={},
        freeze_adsorbate_internal_geometry=freeze_ads,
        physical_mic=False,
        policy=get_system_policy("gas_cluster_adsorbate"),
        freeze_core_geometry=False,
        rng=np.random.default_rng(0),
    )
    basinhopping_go._project_bh_geometry(state, atoms)  # type: ignore[arg-type]
    assert seen_use_tags == [freeze_ads]


def test_basinhopping_resume_reads_adsorbate_tags_from_bootstrapped_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BH ads_movable derives from the bootstrapped a_current frame tags, not caller atoms."""
    from ase.calculators.emt import EMT

    from scgo.algorithms import basinhopping_go as bh_mod

    bootstrapped = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0], [0, 0, 2.97]],
        cell=[12, 12, 12],
        pbc=False,
    )
    bootstrapped.set_tags([0, 0, 1, 1])

    caller_frame = bootstrapped.copy()
    caller_frame.set_tags([0, 0, 0, 0])
    caller_frame.calc = EMT()

    orig_bootstrap = bh_mod.bootstrap_unrelaxed_seed_candidate

    def _bootstrap_with_tags(da: Any, _atoms: Any, **kwargs: Any) -> Atoms:
        cand = orig_bootstrap(da, bootstrapped, **kwargs)
        cand.set_tags([0, 0, 1, 1])
        return cand

    captured_ads_movable: list[list[int]] = []
    orig_bh_state = bh_mod._BHState

    def _spy_bh_state(*args: Any, **kwargs: Any) -> Any:
        st = orig_bh_state(*args, **kwargs)
        captured_ads_movable.append(list(st.ads_movable))
        return st

    monkeypatch.setattr(
        bh_mod, "bootstrap_unrelaxed_seed_candidate", _bootstrap_with_tags
    )
    monkeypatch.setattr(bh_mod, "_BHState", _spy_bh_state)
    bh_mod.bh_go(
        caller_frame,
        output_dir=str(tmp_path),
        rng=np.random.default_rng(7),
        niter=1,
        niter_local_relaxation=1,
        clean=True,
        verbosity=0,
    )
    assert captured_ads_movable == [[2, 3]]
