"""Geometry gates and import hygiene for symmetry crossover and mutation operators."""

from __future__ import annotations

import ast
from pathlib import Path

from ase import Atoms
from ase.data import atomic_numbers

from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.child_geometry import child_geometry_ok, exact_operator_child_ok


def _pt_pair(distance: float) -> Atoms:
    return Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def _pt_bond_sum() -> float:
    z = int(atomic_numbers["Pt"])
    return 2.0 * get_covalent_radius_by_z(z)


def test_child_geometry_ok_rejects_hard_clash() -> None:
    d = _pt_bond_sum() * CLASH_HARD_CAP_FACTOR * 0.5
    assert not child_geometry_ok(_pt_pair(d), start=0, end=2)


def test_child_geometry_ok_keeps_mild_overlap_when_connected() -> None:
    bond = _pt_bond_sum()
    d = bond * 0.5 * (CLASH_HARD_CAP_FACTOR + BLMIN_RATIO_DEFAULT)
    assert CLASH_HARD_CAP_FACTOR * bond <= d < BLMIN_RATIO_DEFAULT * bond
    assert child_geometry_ok(_pt_pair(d), start=0, end=2)


def test_child_geometry_ok_rejects_disconnected() -> None:
    d = _pt_bond_sum() * CONNECTIVITY_FACTOR * 1.5
    assert not child_geometry_ok(_pt_pair(d), start=0, end=2)


def test_exact_operator_child_ok_true_without_exact_gas_context() -> None:
    class _Op:
        pass

    atoms = _pt_pair(_pt_bond_sum())
    assert exact_operator_child_ok(_Op(), atoms)


def test_exact_operator_child_ok_gates_exact_gas() -> None:
    class _Op:
        symmetry_system_type = "gas_cluster"
        target_point_group = "C2v"
        symmetry_n_slab = 0
        symmetry_n_core = None
        symmetry_adsorbate_definition = None

    bond = _pt_bond_sum()
    hard = _pt_pair(bond * CLASH_HARD_CAP_FACTOR * 0.5)
    mild = _pt_pair(bond * 0.5 * (CLASH_HARD_CAP_FACTOR + BLMIN_RATIO_DEFAULT))
    assert not exact_operator_child_ok(_Op(), hard)
    assert exact_operator_child_ok(_Op(), mild)


def test_child_geometry_ok_blmin_rejects_clash_and_disconnect() -> None:
    clashing = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    separated = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0]])
    disconnected = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    assert not child_geometry_ok(
        clashing, start=0, end=2, clash_factor=BLMIN_RATIO_DEFAULT
    )
    assert child_geometry_ok(
        separated, start=0, end=2, clash_factor=BLMIN_RATIO_DEFAULT
    )
    assert not child_geometry_ok(
        disconnected, start=0, end=2, clash_factor=BLMIN_RATIO_DEFAULT
    )


def test_operators_module_has_no_eager_molsymm_imports() -> None:
    import scgo.symmetry.child_geometry as child_geom_mod
    import scgo.symmetry.operators as operators_mod

    forbidden = {
        "molsymm",
        "scgo.symmetry.analyze",
        "scgo.symmetry.assembly",
        "scgo.symmetry.fragment_moves",
        "scgo.symmetry.representatives",
    }
    for mod in (operators_mod, child_geom_mod):
        assert mod.__file__ is not None
        source = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        eager_modules: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                eager_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                eager_modules.add(node.module)
        assert eager_modules.isdisjoint(forbidden), eager_modules & forbidden


def test_symmetric_core_mutation_gates_get_new_individual(monkeypatch) -> None:
    """SymmetricCoreMutation.get_new_individual rejects children failing exact_operator_child_ok."""
    import numpy as np

    import scgo.symmetry.operators as op_mod

    parent = _pt_pair(_pt_bond_sum())
    clashing = _pt_pair(_pt_bond_sum() * CLASH_HARD_CAP_FACTOR * 0.5)
    mut = op_mod.SymmetricCoreMutation(
        system_type="gas_cluster",
        target_point_group="Dinfh",
        rng=np.random.default_rng(0),
    )
    monkeypatch.setattr(mut, "mutate", lambda _a: clashing.copy())
    monkeypatch.setattr(op_mod, "preserve_mutant_symmetry", lambda m, creator=None: m)

    child, _desc = mut.get_new_individual([parent])
    assert child is None


def test_build_point_group_representation_fits_sym_pos_zero_drift() -> None:
    """World frame must be fitted to sym_pos so projecting sym_pos has zero drift."""
    import numpy as np

    from scgo.symmetry.constraints import build_point_group_representation

    # Perturbed C2v H2O-like geometry (within tol=5e-2, ~0.015 A off-plane).
    perturbed = Atoms(
        "OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.757, 0.012, 0.586],
            [-0.757, -0.012, 0.586],
        ],
    )
    built = build_point_group_representation(
        perturbed.get_atomic_numbers().tolist(),
        perturbed.get_positions(),
        "C2v",
        tol=5e-2,
    )
    assert built is not None
    rep, sym_pos = built
    reprojected = rep.project_positions(sym_pos)
    np.testing.assert_allclose(reprojected, sym_pos, atol=1e-10)


def test_listed_subgroup_pairs_passes_raw_label_to_subgroup_assembly(
    monkeypatch,
) -> None:
    """mutate_core_operators forwards raw analysis.subgroups strings to subgroup_assembly."""
    import numpy as np

    import scgo.symmetry.fragment_moves as fm_mod

    seen_raw: list[str] = []

    class _FakeAsm:
        free_axes = [[np.array([1.0, 0.0, 0.0])]]

    class _FakeAnalysis:
        point_group = "D2h"
        order = 8
        subgroups = ["c2_v"]

        def subgroup_assembly(self, label: str):
            seen_raw.append(label)
            if label != "c2_v":
                raise RuntimeError("unknown subgroup")
            return _FakeAsm()

        def fragmentation(self):
            raise RuntimeError("stop after probe")

    atoms = Atoms(
        "Pt4",
        positions=[[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0]],
    )
    monkeypatch.setattr(
        fm_mod,
        "try_molsymm_analysis_for_core",
        lambda *_a, **_kw: (_FakeAnalysis(), 0, 4),
    )
    monkeypatch.setattr(
        fm_mod,
        "_select_point_group_on_analysis",
        lambda *_a, **_kw: None,
    )
    fm_mod.mutate_core_operators(atoms, rng=np.random.default_rng(0))
    assert seen_raw == ["c2_v"]


def test_apply_point_group_validation_rejects_linear_pt3_for_c2v() -> None:
    """apply_point_group_validation rejects linear 3-atom Pt3 for non-linear target C2v."""
    import pytest

    from scgo.exceptions import SCGOValidationError
    from scgo.symmetry.validate import apply_point_group_validation
    from scgo.system_types.structure_validation import StructureValidationPolicy

    linear_pt3 = Atoms(
        "Pt3",
        positions=[[-2.6, 0.0, 0.0], [0.0, 0.0, 0.0], [2.6, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    policy = StructureValidationPolicy(target_point_group="C2v", symmetry_tol=1e-2)
    for rewrite in (False, True):
        with pytest.raises(SCGOValidationError, match="C2v"):
            apply_point_group_validation(
                linear_pt3.copy(),
                system_type="gas_cluster",
                validation=policy,
                rewrite=rewrite,
            )
