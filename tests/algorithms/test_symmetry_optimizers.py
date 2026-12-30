"""Exact-gas simple_go / bh_go keep point group and ASE DB round-trips."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.db import connect

from scgo.algorithms.basinhopping_go import bh_go
from scgo.algorithms.simple_go import simple_go
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.constraints import PointGroupProjection
from scgo.symmetry.policy import contains_required_point_group
from scgo.utils.rng_helpers import ensure_rng
from tests.symmetry_fixtures import SYMMETRY_TEST_TOL, build_case_cluster


def _assert_no_pg_constraint(atoms: Atoms) -> None:
    assert not any(isinstance(c, PointGroupProjection) for c in atoms.constraints)


def _assert_pg(atoms: Atoms, target: str) -> None:
    sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
    assert contains_required_point_group(
        sym.point_group, target, detected_subgroups=sym.subgroups
    ), f"detected {sym.point_group!r} missing {target!r}"


def test_simple_go_exact_dinfh_roundtrips_db(tmp_path) -> None:
    """1–2 atom exact gas strips PointGroupProjection before ASE DB writes."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    atoms.center(vacuum=8.0)
    atoms.calc = EMT()
    out = tmp_path / "simple_dinfh"
    out.mkdir()
    minima = simple_go(
        atoms,
        str(out),
        ensure_rng(42),
        fmax=0.2,
        niter_local_relaxation=40,
        verbosity=0,
        clean=True,
        system_type="gas_cluster",
        target_point_group="Dinfh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert minima, "simple_go returned no minima"
    for _energy, relaxed in minima:
        _assert_no_pg_constraint(relaxed)
        _assert_pg(relaxed, "Dinfh")

    db_path = next(out.glob("*.db"))
    with connect(str(db_path)) as db:
        rows = list(db.select(relaxed=1))
        assert rows
        for row in rows:
            loaded = row.toatoms()
            _assert_no_pg_constraint(loaded)
            _assert_pg(loaded, "Dinfh")


def test_bh_go_exact_d3h_roundtrips_db(tmp_path) -> None:
    """3-atom exact gas BH strips the projection and keeps the target group."""
    from tests.symmetry_fixtures import SymmetryClusterCase

    case = SymmetryClusterCase("mono", ("Pt",) * 3, "D3h", "Pt3_D3h")
    atoms = build_case_cluster(case, ensure_rng(7))
    atoms.calc = EMT()
    out = tmp_path / "bh_d3h"
    out.mkdir()
    minima = bh_go(
        atoms,
        str(out),
        niter=2,
        fmax=0.25,
        niter_local_relaxation=30,
        verbosity=0,
        clean=True,
        system_type="gas_cluster",
        target_point_group="D3h",
        symmetry_tol=SYMMETRY_TEST_TOL,
        rng=ensure_rng(11),
    )
    assert minima, "bh_go returned no minima"
    for _energy, relaxed in minima:
        _assert_no_pg_constraint(relaxed)
        _assert_pg(relaxed, "D3h")

    db_path = next(out.glob("*.db"))
    with connect(str(db_path)) as db:
        rows = list(db.select(relaxed=1))
        assert rows
        for row in rows:
            loaded = row.toatoms()
            _assert_no_pg_constraint(loaded)
            _assert_pg(loaded, "D3h")


def test_displace_cinfv_stays_on_axis(rng) -> None:
    from scgo.symmetry.representatives import (
        displace_core_representatives_along_free_axes,
    )
    from tests.symmetry_fixtures import kabsch_rmsd

    atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]])
    atoms.center(vacuum=8.0)
    before = atoms.get_positions().copy()
    axis = before[1] - before[0]
    axis = axis / np.linalg.norm(axis)
    strength = 0.15

    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=strength,
        move_frac=1.0,
        tol=SYMMETRY_TEST_TOL,
        point_group="Cinfv",
    )
    assert moved is not None
    after = moved.get_positions()
    assert kabsch_rmsd(after, before) >= 0.5 * strength
    delta = after - before
    # Every displacement is parallel to the molecular axis (no perpendicular kick).
    for d in delta:
        if np.linalg.norm(d) < 1e-12:
            continue
        unit = d / np.linalg.norm(d)
        assert abs(abs(float(np.dot(unit, axis))) - 1.0) < 1e-6
    _assert_pg(moved, "Cinfv")


def test_displace_dinfh_stays_on_axis(rng) -> None:
    from scgo.symmetry.representatives import (
        displace_core_representatives_along_free_axes,
    )
    from tests.symmetry_fixtures import kabsch_rmsd

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, -1.25], [0.0, 0.0, 1.25]])
    atoms.center(vacuum=8.0)
    before = atoms.get_positions().copy()
    com_before = before.mean(axis=0)
    axis = np.array([0.0, 0.0, 1.0])
    strength = 0.2

    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=strength,
        move_frac=1.0,
        tol=SYMMETRY_TEST_TOL,
        point_group="Dinfh",
    )
    assert moved is not None
    after = moved.get_positions()
    assert kabsch_rmsd(after, before) >= 0.5 * strength
    assert np.linalg.norm(after.mean(axis=0) - com_before) < 1e-8
    # Inversion partners about the original COM.
    mid = after.mean(axis=0)
    assert np.allclose(after[0] - mid, -(after[1] - mid), atol=1e-8)
    for d in after - before:
        if np.linalg.norm(d) < 1e-12:
            continue
        unit = d / np.linalg.norm(d)
        assert abs(abs(float(np.dot(unit, axis))) - 1.0) < 1e-6
    _assert_pg(moved, "Dinfh")


def test_displace_dinfh_tolerates_small_bend(rng) -> None:
    """A small off-axis bend within tol on a triatomic must not abort the Dinfh axial move."""
    from scgo.symmetry.representatives import (
        displace_core_representatives_along_free_axes,
    )

    # 3-atom linear chain with genuine perpendicular bend (0.006 Å on center atom;
    # COM shift puts center at 0.004 Å so inversion displacement 2*0.004 = 0.008 <= tol=0.01).
    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, -2.5], [0.006, 0.0, 0.0], [0.0, 0.0, 2.5]],
    )
    atoms.center(vacuum=8.0)
    com_before = atoms.get_positions().mean(axis=0)
    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=0.2,
        move_frac=1.0,
        tol=SYMMETRY_TEST_TOL,
        point_group="Dinfh",
    )
    assert moved is not None
    after = moved.get_positions()
    assert np.linalg.norm(after.mean(axis=0) - com_before) < 1e-6
    mid = after.mean(axis=0)
    assert np.allclose(after[0] - mid, -(after[2] - mid), atol=1e-6)
    assert np.linalg.norm(after[1] - mid) < 1e-6
    _assert_pg(moved, "Dinfh")


def test_displace_cinfv_com_stays_on_axis(rng) -> None:
    """Cinfv axial slides may move the COM, but only along the molecular axis."""
    from scgo.symmetry.representatives import (
        displace_core_representatives_along_free_axes,
    )

    atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]])
    atoms.center(vacuum=8.0)
    before = atoms.get_positions().copy()
    axis = before[1] - before[0]
    axis = axis / np.linalg.norm(axis)
    com_before = before.mean(axis=0)
    strength = 0.2
    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=strength,
        move_frac=1.0,
        tol=SYMMETRY_TEST_TOL,
        point_group="Cinfv",
    )
    assert moved is not None
    after = moved.get_positions()
    delta_com = after.mean(axis=0) - com_before
    perp = delta_com - float(np.dot(delta_com, axis)) * axis
    assert np.linalg.norm(perp) < 1e-8
    from tests.symmetry_fixtures import kabsch_rmsd

    assert kabsch_rmsd(after, before) >= 0.5 * strength


def test_simple_go_separates_coincident_dinfh(tmp_path) -> None:
    """A collapsed dimer with a Dinfh target must still relax, not return []."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    atoms.center(vacuum=8.0)
    atoms.calc = EMT()
    out = tmp_path / "simple_coincident"
    out.mkdir()
    minima = simple_go(
        atoms,
        str(out),
        ensure_rng(7),
        fmax=0.2,
        niter_local_relaxation=60,
        verbosity=0,
        clean=True,
        system_type="gas_cluster",
        target_point_group="Dinfh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert minima, "simple_go returned no minima for coincident Dinfh dimer"
    for _energy, relaxed in minima:
        _assert_no_pg_constraint(relaxed)
        _assert_pg(relaxed, "Dinfh")
        dist = float(
            np.linalg.norm(relaxed.get_positions()[0] - relaxed.get_positions()[1])
        )
        assert dist > 1.0


def test_displace_kh_returns_none(rng) -> None:
    from scgo.symmetry.representatives import (
        displace_core_representatives_along_free_axes,
    )

    atoms = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    atoms.center(vacuum=8.0)
    assert (
        displace_core_representatives_along_free_axes(
            atoms,
            rng,
            strength=0.2,
            point_group="Kh",
        )
        is None
    )
