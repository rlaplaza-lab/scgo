"""Regression tests for scgo/symmetry remediation fixes."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    analyze_cluster_symmetry,
    analyze_positions,
    molsymm_analysis_for_core,
)
from scgo.symmetry.constraints import (
    PointGroupProjection,
    attach_point_group_constraint,
)
from scgo.symmetry.fragment_moves import _mobile_region_clashes, mutate_core_fragment
from scgo.symmetry.metadata import decode_point_group_subgroups
from scgo.symmetry.operators import (
    FragmentThenStructuralPairing,
    SymmetricCoreMutation,
    stamp_pairing_symmetry,
)
from scgo.symmetry.pair_selection import au_record, paired_rmsd
from scgo.symmetry.policy import contains_required_point_group, normalize_point_group
from scgo.symmetry.representatives import (
    _match_reps_by_element_and_shell,
    _principal_axis,
    blend_core_representatives,
    displace_core_representatives_along_free_axes,
    symmetrize_cluster_core,
    validated_linear_axis,
)
from scgo.symmetry.validate import apply_point_group_validation
from scgo.system_types.structure_validation import StructureValidationPolicy
from tests.symmetry_fixtures import kabsch_rmsd


def _pt4_td_atoms() -> Atoms:
    a = 2.7 / (2.0 * np.sqrt(2.0))
    return Atoms(
        "Pt4",
        positions=[
            [a, a, a],
            [a, -a, -a],
            [-a, a, -a],
            [-a, -a, a],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def test_apply_point_group_validation_rewrite_restores_perturbed_td() -> None:
    atoms = _pt4_td_atoms()
    rng = np.random.default_rng(7)
    atoms.set_positions(atoms.get_positions() + rng.normal(scale=0.015, size=(4, 3)))
    # Strict tol=1e-3 initially detects C1, not Td.
    assert analyze_cluster_symmetry(atoms, tol=1e-3).point_group == "C1"

    # Even with an attached FixAtoms constraint, rewrite updates positions cleanly.
    atoms.set_constraint(FixAtoms(indices=[0]))
    fixed = apply_point_group_validation(
        atoms,
        system_type="gas_cluster",
        validation=StructureValidationPolicy(
            target_point_group="Td",
            symmetry_tol=1e-3,
            symmetry_rmsd_max=0.05,
        ),
        rewrite=True,
    )
    sym_after = analyze_cluster_symmetry(fixed, tol=1e-3)
    assert sym_after.point_group == "Td"

    # A large perturbation exceeding rmsd_max must still be rejected.
    broken = _pt4_td_atoms()
    bpos = broken.get_positions()
    bpos[0] += [0.4, 0.25, -0.3]
    broken.set_positions(bpos)
    with pytest.raises(SCGOValidationError, match="symmetrize failed"):
        apply_point_group_validation(
            broken,
            system_type="gas_cluster",
            validation=StructureValidationPolicy(
                target_point_group="Td",
                symmetry_tol=1e-3,
                symmetry_rmsd_max=0.05,
            ),
            rewrite=True,
        )


def test_cinfv_perpendicular_and_antiparallel_blending_and_rmsd() -> None:
    # Linear heteronuclear chain along x vs perpendicular along y (and flipped).
    parent_a = Atoms(
        "PtAuAg",
        positions=[[-2.6, 0.0, 0.0], [0.0, 0.0, 0.0], [2.8, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    # Rotated 90 deg to y-axis and flipped, with slightly stretched bonds.
    parent_b = Atoms(
        "PtAuAg",
        positions=[[0.0, 2.9, 0.0], [0.0, 0.0, 0.0], [0.0, -3.1, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    child, n_tried = blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(12),
        point_group="Cinfv",
        tol=1e-2,
        rmsd_max=0.5,
    )
    assert child is not None and n_tried >= 1
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "Cinfv"
    # Atoms must remain well-separated along parent_a's x-axis (no collapse).
    xs = child.get_positions()[:, 0]
    assert xs[0] < xs[1] < xs[2]
    assert abs(xs[1] - xs[0]) > 2.4
    assert abs(xs[2] - xs[1]) > 2.6

    # Identical 90-deg rotated + flipped Cinfv must have 0 paired_rmsd.
    parent_a_rot = Atoms(
        "PtAuAg",
        positions=[[0.0, 2.6, 0.0], [0.0, 0.0, 0.0], [0.0, -2.8, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    rec_a = au_record(parent_a, point_group="Cinfv", tol=1e-2)
    rec_a_rot = au_record(parent_a_rot, point_group="Cinfv", tol=1e-2)
    rec_b = au_record(parent_b, point_group="Cinfv", tol=1e-2)
    assert rec_a is not None and rec_a_rot is not None and rec_b is not None
    assert paired_rmsd(rec_a, rec_a_rot, point_group="Cinfv", tol=1e-2) < 1e-8
    assert paired_rmsd(rec_a, rec_b, point_group="Cinfv", tol=1e-2) > 0.15


def test_dinfh_perpendicular_blending_and_center_cutoff() -> None:
    # Linear Dinfh Pt3 along x vs perpendicular along y with tiny center noise.
    parent_a = Atoms(
        "Pt3",
        positions=[[-2.6, 0.0, 0.0], [1e-5, 0.0, 0.0], [2.6, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    parent_b = Atoms(
        "Pt3",
        positions=[[0.0, -3.0, 0.0], [0.0, -1e-5, 0.0], [0.0, 3.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    child, n_tried = blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(19),
        point_group="Dinfh",
        tol=1e-2,
        rmsd_max=0.5,
    )
    assert child is not None and n_tried >= 1
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "Dinfh"
    xs = np.sort(child.get_positions()[:, 0])
    assert 2.6 < (xs[2] - xs[1]) < 3.0
    assert abs((xs[1] - xs[0]) - (xs[2] - xs[1])) < 1e-4

    rec_a = au_record(parent_a, point_group="Dinfh", tol=1e-2)
    rec_b = au_record(parent_b, point_group="Dinfh", tol=1e-2)
    assert rec_a is not None and rec_b is not None
    assert paired_rmsd(rec_a, rec_b, point_group="Dinfh", tol=1e-2) > 0.2


def test_principal_axis_none_for_coincident_points() -> None:
    assert _principal_axis(np.zeros((4, 3))) is None
    assert _principal_axis(np.full((3, 3), 2.5)) is None


def test_kabsch_rmsd_zero_on_90_degree_rotation() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.4, 0.3, -0.5],
            [-1.1, 2.2, 0.8],
            [0.7, -1.6, 2.1],
            [-2.0, -0.9, -1.4],
        ],
        dtype=np.float64,
    )
    rot_90_z = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    rotated = pts @ rot_90_z.T + np.array([3.5, -2.0, 1.2])
    assert kabsch_rmsd(pts, rotated) < 1e-12


def test_orbit_multiplicity_matching_and_swap_safety(monkeypatch) -> None:
    # Matching rejects pairing a multiplicity-1 rep with a multiplicity-2 rep.
    pos = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    zs = [78, 78, 78]
    assert _match_reps_by_element_and_shell(
        pos, zs, [0, 1], pos, zs, [0, 1], mults_a=[1, 2], mults_b=[1, 2]
    ) == [0, 1]
    assert (
        _match_reps_by_element_and_shell(
            pos, zs, [0, 1], pos, zs, [0, 1], mults_a=[1, 2], mults_b=[2, 2]
        )
        is None
    )

    # In mutate_core_fragment, if step 1 yields nothing and only reps of different
    # multiplicities share an element, step 2 swap must refuse (no d=0 collapse).
    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 1.5], [0.0, 1.4, -0.8], [0.0, -1.4, -0.8]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    monkeypatch.setattr(
        "scgo.symmetry.fragment_moves._site_freedom",
        lambda _free_axes, _n_reps: [],
    )
    result = mutate_core_fragment(
        atoms,
        np.random.default_rng(0),
        point_group="C2v",
        tol=1e-2,
        rmsd_max=0.5,
    )
    assert result is None


def test_policy_normalization_and_infinite_group_containment() -> None:
    assert normalize_point_group("___") is None
    assert normalize_point_group("_ _") is None
    assert normalize_point_group("   ") is None

    assert not contains_required_point_group("Kh", "BOGUS")
    assert not contains_required_point_group("Kh", "S3")
    assert not contains_required_point_group("Kh", "C2d")
    assert contains_required_point_group("Kh", "D12h")
    assert contains_required_point_group("Kh", "Oh")

    assert contains_required_point_group("Dinfh", "D8h")
    assert contains_required_point_group("Dinfh", "C12v")
    assert contains_required_point_group("Dinfh", "S10")
    assert not contains_required_point_group("Dinfh", "Td")
    assert not contains_required_point_group("Dinfh", "BOGUS")

    assert contains_required_point_group("Cinfv", "C12v")
    assert contains_required_point_group("Cinfv", "C9")
    assert not contains_required_point_group("Cinfv", "D2h")
    assert not contains_required_point_group("Cinfv", "C2h")


def test_analyze_and_symmetrize_reject_nonfinite_and_invalid_tol() -> None:
    nan_pos = np.array([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    inf_pos = np.array([[0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]])
    with pytest.raises(SCGOValidationError, match="non-finite"):
        analyze_positions([78, 78], nan_pos)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        analyze_positions([78, 78], inf_pos)
    with pytest.raises(
        SCGOValidationError, match="Symmetry tolerance must be finite and > 0"
    ):
        analyze_positions(
            [78, 78], np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]), tol=0.0
        )
    with pytest.raises(
        SCGOValidationError, match="Symmetry tolerance must be finite and > 0"
    ):
        analyze_positions(
            [78, 78], np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]), tol=float("nan")
        )

    nan_atoms = Atoms("Pt2", positions=nan_pos)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        analyze_cluster_symmetry(nan_atoms)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        molsymm_analysis_for_core(nan_atoms)
    with pytest.raises(SCGOValidationError, match="non-finite"):
        symmetrize_cluster_core(nan_atoms, point_group="Dinfh")


def test_decode_point_group_subgroups_tuple_and_whitespace() -> None:
    assert decode_point_group_subgroups(("C1", " C2v ", "")) == ["C1", "C2v"]
    assert decode_point_group_subgroups(" C1 , Cs , C2v ") == ["C1", "Cs", "C2v"]


def test_point_group_projection_empty_core_force_failure_and_todict() -> None:
    # Empty core (n_core=0) initializes safely and adjust_* are no-ops.
    slab = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    empty_proj = PointGroupProjection(slab, "C2v", tol=1e-2, n_slab=2, n_core=0)
    pos_copy = slab.get_positions().copy()
    forces_copy = np.ones((2, 3), dtype=np.float64)
    empty_proj.adjust_positions(slab, pos_copy)
    empty_proj.adjust_forces(slab, forces_copy)
    assert np.allclose(forces_copy, 1.0)

    # On a valid Td cluster: re-attaching strips old projection, force failure zeroes
    # core forces instead of leaking unprojected forces, and todict raises.
    td = _pt4_td_atoms()
    assert attach_point_group_constraint(td, point_group="Td", tol=1e-2)
    assert attach_point_group_constraint(td, point_group="Td", tol=1e-2)
    pg_constraints = [c for c in td.constraints if isinstance(c, PointGroupProjection)]
    assert len(pg_constraints) == 1
    proj = pg_constraints[0]
    with pytest.raises(NotImplementedError, match="does not support todict"):
        proj.todict()

    # Break geometry past tol so force projection fails -> forces must be zeroed.
    td.set_positions(
        td.get_positions()
        + np.array([[0.6, 0.0, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        apply_constraint=False,
    )
    forces = np.array(
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 0.2], [0.3, -0.4, 0.1], [0.2, 0.1, -0.3]],
        dtype=np.float64,
    )
    proj.adjust_forces(td, forces)
    assert np.allclose(forces, 0.0)


def test_stamp_pairing_symmetry_and_operator_bookkeeping() -> None:
    class _DummyOp:
        target_point_group: str | None = None
        symmetry_system_type: str | None = None

    frag = _DummyOp()
    struct = _DummyOp()
    combo = FragmentThenStructuralPairing(frag, struct)
    stamp_pairing_symmetry(
        combo,
        system_type="gas_cluster",
        target_point_group="Td",
        symmetry_tol=1e-3,
        symmetry_rmsd_max=0.05,
        n_slab=0,
        n_core=None,
        adsorbate_definition=None,
    )
    from typing import Any

    ops: tuple[Any, ...] = (combo, frag, struct)
    for op in ops:
        assert op.target_point_group == "Td"
        assert op.symmetry_system_type == "gas_cluster"

    # SymmetricCoreMutation.mutate_few_atom_kick must update last_attempt_count.
    mut = SymmetricCoreMutation(
        system_type="gas_cluster",
        target_point_group="Td",
        symmetry_tol=1e-2,
        symmetry_rmsd_max=0.5,
        rng=np.random.default_rng(3),
    )
    assert mut.last_attempt_count == 0
    child = mut.mutate_few_atom_kick(_pt4_td_atoms())
    assert mut.last_attempt_count == 1
    assert child is not None
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "Td"


@pytest.mark.parametrize("pg", ["Cinfv", "Dinfh"])
def test_infinite_groups_reject_nonfinite_planar_square_and_bent_triangles(
    pg: str,
) -> None:
    rng = np.random.default_rng(101)
    tol = 1e-2

    # 1. NaN / Inf positions: no LinAlgError, clean None / (None, 0).
    valid_linear = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, -1.35], [0.0, 0.0, 1.35]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_pos = np.array([[0.0, 0.0, 0.0], [bad_val, 0.0, 2.7]])
        assert _principal_axis(bad_pos) is None
        assert (
            validated_linear_axis(
                bad_pos, point_group=pg, tol=tol, atomic_numbers=[78, 78]
            )
            is None
        )
        bad_atoms = Atoms("Pt2", positions=bad_pos, cell=[20.0, 20.0, 20.0], pbc=False)
        assert au_record(bad_atoms, point_group=pg, tol=tol) is None
        assert blend_core_representatives(
            bad_atoms, valid_linear, rng, point_group=pg, tol=tol, rmsd_max=0.5
        ) == (None, 0)
        assert blend_core_representatives(
            valid_linear, bad_atoms, rng, point_group=pg, tol=tol, rmsd_max=0.5
        ) == (None, 0)
        assert (
            displace_core_representatives_along_free_axes(
                bad_atoms, rng, strength=0.2, tol=tol, point_group=pg
            )
            is None
        )

    # 2. 2D D4h square: must never pass as Cinfv/Dinfh or collapse onto 1D.
    square_a = Atoms(
        "Pt4",
        positions=[
            [1.35, 1.35, 0.0],
            [1.35, -1.35, 0.0],
            [-1.35, 1.35, 0.0],
            [-1.35, -1.35, 0.0],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    square_b = square_a.copy()
    square_b.set_positions(square_a.get_positions() * 1.15)
    assert analyze_cluster_symmetry(square_a, tol=tol).point_group == "D4h"
    assert au_record(square_a, point_group=pg, tol=tol) is None
    assert blend_core_representatives(
        square_a, square_b, rng, point_group=pg, tol=tol, rmsd_max=0.5
    ) == (None, 0)
    assert (
        displace_core_representatives_along_free_axes(
            square_a, rng, strength=0.2, tol=tol, point_group=pg
        )
        is None
    )

    # 3. Bent Cs triangles (homonuclear scalene & heteronuclear): never collapse onto 1D.
    bent_pt3 = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.65, 0.0, 0.0], [0.75, 2.25, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    bent_hetero = Atoms(
        "PtAuAg",
        positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [0.85, 2.2, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    for bent in (bent_pt3, bent_hetero):
        assert analyze_cluster_symmetry(bent, tol=tol).point_group == "Cs"
        bent_scaled = bent.copy()
        bent_scaled.set_positions(bent.get_positions() * 1.1)
        assert au_record(bent, point_group=pg, tol=tol) is None
        assert blend_core_representatives(
            bent, bent_scaled, rng, point_group=pg, tol=tol, rmsd_max=0.5
        ) == (None, 0)
        assert (
            displace_core_representatives_along_free_axes(
                bent, rng, strength=0.2, tol=tol, point_group=pg
            )
            is None
        )


def test_dinfh_rejects_heteronuclear_linear_chain() -> None:
    rng = np.random.default_rng(77)
    co_a = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    co_b = Atoms(
        "CO",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.28]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    assert au_record(co_a, point_group="Cinfv", tol=1e-2) is not None
    assert au_record(co_a, point_group="Dinfh", tol=1e-2) is None
    assert blend_core_representatives(
        co_a, co_b, rng, point_group="Dinfh", tol=1e-2, rmsd_max=0.5
    ) == (None, 0)
    assert (
        displace_core_representatives_along_free_axes(
            co_a, rng, strength=0.2, tol=1e-2, point_group="Dinfh"
        )
        is None
    )


def test_mobile_region_clashes_uses_atomic_numbers() -> None:
    clashing = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    separated = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    assert _mobile_region_clashes(clashing, start=0, end=2) is True
    assert _mobile_region_clashes(separated, start=0, end=2) is False


def test_operators_module_has_no_eager_molsymm_imports() -> None:
    import scgo.symmetry.operators as operators_mod

    source = Path(operators_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    eager_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            eager_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            eager_modules.add(node.module)

    forbidden = {
        "molsymm",
        "scgo.symmetry.analyze",
        "scgo.symmetry.assembly",
        "scgo.symmetry.child_geometry",
        "scgo.symmetry.fragment_moves",
        "scgo.symmetry.representatives",
    }
    assert eager_modules.isdisjoint(forbidden), eager_modules & forbidden
