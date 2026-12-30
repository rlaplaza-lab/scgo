"""Point-group closure, Reynolds representation verification, and seed validation tests."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from scgo.symmetry._frames import verify_group_representation
from scgo.symmetry.policy import iter_finite_point_groups
from scgo.symmetry.seed_symmetry import (
    _classify_seed_roles_finite,
    _cotton_group_data,
)


@pytest.mark.parametrize("pg", list(iter_finite_point_groups()))
def test_cotton_group_ops_satisfy_orthogonal_group_axioms(pg: str) -> None:
    """Every finite point group's Cotton ops form a closed orthogonal group."""
    ops = np.asarray(_cotton_group_data(pg).ops, dtype=np.float64)
    perms = np.zeros((len(ops), 1), dtype=np.int64)
    assert verify_group_representation(ops, perms), (
        f"Cotton operation set for {pg} failed finite orthogonal group axioms"
    )


def test_verify_group_representation_rejects_non_closed_and_duplicate_ops() -> None:
    """Incomplete, duplicate, or non-orthogonal op sets fail closed."""
    eye = np.eye(3, dtype=np.float64)
    rot_c4 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rot_c2 = rot_c4 @ rot_c4
    rot_c4_inv = rot_c4.T
    valid_ops = np.stack([eye, rot_c4, rot_c2, rot_c4_inv], axis=0)
    valid_perms = np.array(
        [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]], dtype=np.int64
    )
    assert verify_group_representation(valid_ops, valid_perms)

    # Missing inverse -> not closed
    assert not verify_group_representation(valid_ops[:3], valid_perms[:3])

    # Duplicate element -> breaks Reynolds normalization
    dup_ops = np.concatenate([valid_ops, eye[None, :, :]], axis=0)
    dup_perms = np.concatenate([valid_perms, valid_perms[:1]], axis=0)
    assert not verify_group_representation(dup_ops, dup_perms)

    # Non-orthogonal matrix
    bad_ops = valid_ops.copy()
    bad_ops[1] *= 1.5
    assert not verify_group_representation(bad_ops, valid_perms)


def test_verify_group_representation_ih_faithful_and_trivial() -> None:
    """Vectorized closure verifies 120-op Ih (trivial and faithful 12-atom perms) and rejects drops."""
    from scgo.symmetry._frames import match_operation_atoms
    from scgo.symmetry.assembly import build_symmetric_cluster

    ops = np.asarray(_cotton_group_data("Ih").ops, dtype=np.float64)
    assert len(ops) == 120
    trivial_perms = np.zeros((120, 1), dtype=np.int64)
    assert verify_group_representation(ops, trivial_perms)
    assert not verify_group_representation(ops[:-1], trivial_perms[:-1])
    assert not verify_group_representation(
        np.concatenate([ops, ops[:1]], axis=0),
        np.concatenate([trivial_perms, trivial_perms[:1]], axis=0),
    )

    ico_atoms = build_symmetric_cluster(
        ["Pt"] * 12, "Ih", np.random.default_rng(0), cell_side=20.0
    )
    ico = ico_atoms.get_positions() - ico_atoms.get_positions().mean(axis=0)
    matched = [
        match_operation_atoms([78] * 12, ico, op, 1e-2, require_bijection=True)
        for op in ops
    ]
    assert all(p is not None for p in matched)
    faithful_perms = np.stack([p for p in matched if p is not None], axis=0)
    assert verify_group_representation(ops, faithful_perms)
    assert not verify_group_representation(ops[:-1], faithful_perms[:-1])


def test_linear_group_representations_verified_and_reject_corrupted_inv_perm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cinfv and Dinfh representations pass verify_group_representation and reject non-involutory perms."""
    from scgo.symmetry import constraints as c_mod

    co_pos = np.array([[0.0, 0.0, -0.6], [0.0, 0.0, 0.6]])
    rep_cinfv = c_mod._linear_group_representation([6, 8], co_pos, "Cinfv", 1e-3)
    assert rep_cinfv is not None
    assert verify_group_representation(rep_cinfv.ops, rep_cinfv.perms)

    pt3_pos = np.array([[0.0, 0.0, -2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    rep_dinfh = c_mod._linear_group_representation([78, 78, 78], pt3_pos, "Dinfh", 1e-3)
    assert rep_dinfh is not None
    assert verify_group_representation(rep_dinfh.ops, rep_dinfh.perms)

    # A 3-cycle inv_perm violates (-I)^2 = I closure and must be rejected.
    monkeypatch.setattr(
        c_mod,
        "match_operation_atoms",
        lambda *_a, **_k: np.array([1, 2, 0], dtype=np.int64),
    )
    assert (
        c_mod._linear_group_representation([78, 78, 78], pt3_pos, "Dinfh", 1e-3) is None
    )


def test_classify_seed_roles_rejects_clashing_already_symmetric_seed() -> None:
    """An already-Oh Pt6 seed with unphysical 1.2 Å NN clash is rejected."""
    from collections import Counter

    d_clash = 1.2 / np.sqrt(2.0)
    pts_clash = np.array(
        [
            [d_clash, 0, 0],
            [-d_clash, 0, 0],
            [0, d_clash, 0],
            [0, -d_clash, 0],
            [0, 0, d_clash],
            [0, 0, -d_clash],
        ],
        dtype=np.float64,
    )
    gdata = _cotton_group_data("Oh")
    clashing = Atoms("Pt6", positions=pts_clash)
    roles_clash = _classify_seed_roles_finite(
        "Pt6",
        -10.0,
        clashing,
        Counter({"Pt": 6}),
        gdata,
        tol=1e-2,
        rmsd_max=0.05,
        min_distance_factor=0.7,
        connectivity_factor=1.2,
        allow_exact_centered=True,
    )
    assert roles_clash == []

    d_ok = 2.8 / np.sqrt(2.0)
    valid = Atoms("Pt6", positions=pts_clash * (d_ok / d_clash))
    roles_ok = _classify_seed_roles_finite(
        "Pt6",
        -10.0,
        valid,
        Counter({"Pt": 6}),
        gdata,
        tol=1e-2,
        rmsd_max=0.05,
        min_distance_factor=0.7,
        connectivity_factor=1.2,
        allow_exact_centered=True,
    )
    assert len(roles_ok) >= 1


def test_point_group_orbit_collapse_log_and_symmetrize_subgroup_fastpath(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PointGroupProjection logs orbit collapse distinctly; exact Oh symmetrize with pg='Td' returns Oh."""
    from scgo.symmetry import constraints as constraints_mod
    from scgo.symmetry.constraints import PointGroupProjection
    from scgo.symmetry.representatives import symmetrize_cluster_core

    sym_atoms = Atoms(
        "Pt2", positions=[[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]], cell=[12, 12, 12]
    )
    proj = PointGroupProjection(sym_atoms, "Ci", tol=0.2)
    collapsed_pos = np.array([[-1e-5, 0.0, 0.0], [1e-5, 0.0, 0.0]])
    debug_msgs: list[str] = []
    monkeypatch.setattr(
        constraints_mod.logger,
        "debug",
        lambda msg, *args: debug_msgs.append(msg % args if args else str(msg)),
    )
    proj.adjust_positions(sym_atoms, collapsed_pos)
    assert np.allclose(collapsed_pos, sym_atoms.positions)
    assert any("orbit collapse" in m for m in debug_msgs)

    # Exact Oh octahedron with target subgroup Td must still report full detected Oh
    d = 2.0
    octa = Atoms(
        "Au6",
        positions=[
            [d, 0, 0],
            [-d, 0, 0],
            [0, d, 0],
            [0, -d, 0],
            [0, 0, d],
            [0, 0, -d],
        ],
    )
    _res, _rms, sym = symmetrize_cluster_core(octa, point_group="Td", tol=1e-2)
    assert sym.point_group == "Oh"
    assert sym.order == 48
