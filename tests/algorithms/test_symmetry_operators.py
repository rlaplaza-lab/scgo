"""Symmetry operators, constraints, and GA hooks used by GA and basin hopping."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.db import connect
from numpy.random import Generator

from scgo.algorithms import ga_go
from scgo.algorithms.ga_operators import (
    apply_unary_exploration,
    create_ga_pairing,
    create_mutation_operators,
)
from scgo.ase_ga_patches.mutations import (
    BreathingMutation,
    PermutationMutation,
    RattleMutation,
    ShellSwapMutation,
)
from scgo.ase_ga_patches.mutations._operator_base import _finalize_mutant
from scgo.initialization.atomic_radii import build_blmin
from scgo.metadata.atoms import set_tags
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.constraints import (
    PointGroupProjection,
    attach_point_group_constraint,
    build_point_group_representation,
    strip_point_group_constraints,
)
from scgo.symmetry.fragment_moves import (
    _solve_clash_free_linear_step,
    mutate_core_fragment,
)
from scgo.symmetry.metadata import read_symmetry_tags
from scgo.symmetry.operators import (
    DualSymmetricPairing,
    FragmentThenStructuralPairing,
    SymmetricCoreMutation,
    SymmetryFragmentMutation,
    SymmetryFragmentPairing,
    SymmetryOperatorMutation,
    bh_uses_representative_moves,
    operator_symmetry_active,
    preserve_mutant_symmetry,
    stamp_operator_symmetry,
    stamp_pairing_symmetry,
)
from scgo.symmetry.policy import contains_required_point_group, normalize_point_group
from scgo.symmetry.representatives import (
    _match_and_align_finite_au,
    displace_core_representatives_along_free_axes,
)
from scgo.utils.mutation_weights import get_adaptive_mutation_config
from scgo.utils.rng_helpers import ensure_rng
from tests.helpers import blmin_for_atoms, pt4_td_atoms, water_c2v_atoms
from tests.symmetry_fixtures import (
    SYMMETRY_BREATHING_PARENT_RMSD_MIN,
    SYMMETRY_CLUSTER_CASES,
    SYMMETRY_FRAGMENT_EXCHANGE_CASES,
    SYMMETRY_FRAGMENT_EXCHANGE_MIN_SUCCESS,
    SYMMETRY_FRAGMENT_MUTATION_CASES,
    SYMMETRY_FRAGMENT_MUTATION_MIN_SUCCESS,
    SYMMETRY_FRAGMENT_MUTATION_PARENT_RMSD_MIN,
    SYMMETRY_GA_SMOKE_CASES,
    SYMMETRY_INIT_MEAN_RMSD_MIN,
    SYMMETRY_LARGE_CASES,
    SYMMETRY_MUTATION_ALLOY_CASES,
    SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN,
    SYMMETRY_MUTATION_GA_CASES,
    SYMMETRY_MUTATION_MIN_SUCCESS,
    SYMMETRY_MUTATION_PARENT_RMSD_EACH_MIN,
    SYMMETRY_MUTATION_PARENT_RMSD_MIN,
    SYMMETRY_OPERATOR_DIVERSITY_CASES,
    SYMMETRY_OPERATOR_DROP_CASES,
    SYMMETRY_OPERATOR_DROP_MIN_SUCCESS,
    SYMMETRY_PACKING_CASES,
    SYMMETRY_PAIRING_BLEND_CASES,
    SYMMETRY_PAIRING_CHILD_PAIR_RMSD_MIN,
    SYMMETRY_PAIRING_MIN_SUCCESS,
    SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN,
    SYMMETRY_PAIRING_PARENT_SEP_MIN,
    SYMMETRY_RATTLE_SUCCESS_CASES,
    SYMMETRY_TEST_TOL,
    SymmetryClusterCase,
    build_case_cluster,
    case_ids,
    composition_list,
    kabsch_rmsd,
    mean_pairwise_kabsch_rmsd,
    pairwise_kabsch_rmsd,
)

pytestmark = pytest.mark.requires_molsymm

_MUTATION_TRIALS = 20
_MIN_BREATHING_SUCCESS = 16  # ≥80%
_MIN_RATTLE_SUCCESS = 15  # ≥75% on small Cs alloys


def _assert_pg_contains(
    atoms: Atoms, target: str, *, tol: float = SYMMETRY_TEST_TOL
) -> None:
    sym = analyze_cluster_symmetry(atoms, tol=tol)
    assert contains_required_point_group(
        sym.point_group, target, detected_subgroups=sym.subgroups
    ), f"detected {sym.point_group!r} missing {target!r} (subgroups={sym.subgroups})"


def _prepare_parent(atoms: Atoms, confid: int = 1) -> Atoms:
    parent = atoms.copy()
    parent.info["confid"] = confid
    return parent


def _stamp(op: Any, point_group: str, *, rmsd_max: float = 1.0) -> None:
    stamp_operator_symmetry(
        [op],
        system_type="gas_cluster",
        target_point_group=point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=rmsd_max,
        n_slab=0,
        n_core=None,
        adsorbate_definition=None,
    )


def _mutation_success_count(
    op_factory: Callable[[Generator], Any], parent: Atoms, point_group: str
) -> int:
    ok = 0
    for attempt in range(_MUTATION_TRIALS):
        op = op_factory(np.random.default_rng(1000 + attempt * 17))
        _stamp(op, point_group)
        child, _desc = op.get_new_individual([parent])
        if child is None:
            continue
        _assert_pg_contains(child, point_group)
        ok += 1
    return ok


def test_operator_symmetry_active_requires_target() -> None:
    atoms = water_c2v_atoms()
    assert not operator_symmetry_active(
        system_type="gas_cluster", target_point_group=None, atoms=atoms
    )
    assert operator_symmetry_active(
        system_type="gas_cluster", target_point_group="C2v", atoms=atoms
    )
    # Exact gas ignores a stale broken tag so Cartesian kicks stay disabled.
    set_tags(atoms, point_group_broken=True)
    assert operator_symmetry_active(
        system_type="gas_cluster", target_point_group="C2v", atoms=atoms
    )
    # Soft modes still honor the broken tag.
    assert not operator_symmetry_active(
        system_type="surface_cluster",
        target_point_group="C2v",
        atoms=atoms,
    )


def test_bh_representative_moves_only_for_exact_gas() -> None:
    atoms = water_c2v_atoms()
    assert bh_uses_representative_moves(
        system_type="gas_cluster", target_point_group="C2v", atoms=atoms
    )
    assert not bh_uses_representative_moves(
        system_type="gas_cluster_adsorbate",
        target_point_group="C2v",
        atoms=atoms,
    )
    assert not bh_uses_representative_moves(
        system_type="surface_cluster", target_point_group="C2v", atoms=atoms
    )
    set_tags(atoms, point_group_broken=True)
    assert bh_uses_representative_moves(
        system_type="gas_cluster", target_point_group="C2v", atoms=atoms
    )


def test_exact_gas_broken_tag_does_not_accept_cartesian_kick(rng: Generator) -> None:
    """preserve_mutant_symmetry must snap or reject, not return a broken kick."""
    _ = rng
    atoms = water_c2v_atoms()
    set_tags(atoms, point_group_broken=True, target_point_group="C2v")
    kick = atoms.copy()
    pos = kick.get_positions()
    pos[1] += [0.4, 0.3, 0.2]
    kick.set_positions(pos)
    preserved = preserve_mutant_symmetry(
        kick,
        system_type="gas_cluster",
        target_point_group="C2v",
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=0.05,
    )
    # 0.4 Å kick exceeds the 0.05 Å RMS cap: exact gas must reject, not keep it.
    assert preserved is None


def test_free_axis_move_rejects_cartesian_off_axis_kick(rng: Generator) -> None:
    """A free-axis move must change geometry and keep O on the C2 axis."""
    atoms = water_c2v_atoms()
    before = atoms.get_positions().copy()
    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=0.08,
        move_frac=1.0,
        tol=1e-2,
        point_group="C2v",
    )
    assert moved is not None
    assert kabsch_rmsd(moved.get_positions(), before) >= 0.5 * 0.08
    preserved = preserve_mutant_symmetry(
        moved,
        system_type="gas_cluster",
        target_point_group="C2v",
        symmetry_tol=1e-2,
        symmetry_rmsd_max=1.0,
    )
    assert preserved is not None
    _assert_pg_contains(preserved, "C2v")
    # Mirror plane: O must stay on the C2/yz axis (x ≈ 0).
    assert abs(float(preserved.get_positions()[0, 0])) < 1e-5

    # An unconstrained asymmetric H kick breaks C2v past the RMS budget.
    kicked = atoms.copy()
    kpos = kicked.get_positions()
    kpos[1, 0] += 0.4
    kicked.set_positions(kpos)
    restored = preserve_mutant_symmetry(
        kicked,
        system_type="gas_cluster",
        target_point_group="C2v",
        symmetry_tol=1e-2,
        symmetry_rmsd_max=0.05,
    )
    assert restored is None


@pytest.mark.parametrize(
    "case",
    SYMMETRY_CLUSTER_CASES,
    ids=case_ids(SYMMETRY_CLUSTER_CASES),
)
def test_move_core_representatives_preserves_matrix_pg(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    atoms = build_case_cluster(case, rng)
    _assert_pg_contains(atoms, case.point_group)

    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=0.03,
        move_frac=0.5,
        tol=SYMMETRY_TEST_TOL,
        point_group=case.point_group,
    )
    assert moved is not None
    assert kabsch_rmsd(moved.get_positions(), atoms.get_positions()) > 0.0
    preserved = preserve_mutant_symmetry(
        moved,
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
    )
    assert preserved is not None
    _assert_pg_contains(preserved, case.point_group)


@pytest.mark.parametrize(
    "case",
    SYMMETRY_MUTATION_GA_CASES,
    ids=case_ids(SYMMETRY_MUTATION_GA_CASES),
)
def test_breathing_preserves_pg_high_success(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Isotropic breathing should keep the target PG on most trials."""
    parent = _prepare_parent(build_case_cluster(case, rng))
    n_top = len(parent)
    blmin = blmin_for_atoms(parent, ratio=0.15)

    def _factory(op_rng: Generator) -> BreathingMutation:
        return BreathingMutation(
            blmin,
            n_top,
            scale_min=0.94,
            scale_max=1.06,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=op_rng,
        )

    ok = _mutation_success_count(_factory, parent, case.point_group)
    assert ok >= _MIN_BREATHING_SUCCESS, (
        f"{case.label} breathing kept PG on only {ok}/{_MUTATION_TRIALS} trials"
    )


@pytest.mark.parametrize(
    "case",
    SYMMETRY_RATTLE_SUCCESS_CASES,
    ids=case_ids(SYMMETRY_RATTLE_SUCCESS_CASES),
)
def test_rattle_preserves_pg_on_low_order_groups(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Full-atom rattle re-symmetrizes for Cs/C2v often enough to require success."""
    parent = _prepare_parent(build_case_cluster(case, rng))
    n_top = len(parent)
    blmin = blmin_for_atoms(parent, ratio=0.15)

    def _factory(op_rng: Generator) -> RattleMutation:
        return RattleMutation(
            blmin,
            n_top,
            rattle_strength=0.2,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=op_rng,
        )

    ok = _mutation_success_count(_factory, parent, case.point_group)
    assert ok >= _MIN_RATTLE_SUCCESS, (
        f"{case.label} rattle kept PG on only {ok}/{_MUTATION_TRIALS} trials"
    )


@pytest.mark.parametrize(
    "case",
    [c for c in SYMMETRY_MUTATION_GA_CASES if c.point_group in {"Oh", "Td"}],
    ids=case_ids(
        [c for c in SYMMETRY_MUTATION_GA_CASES if c.point_group in {"Oh", "Td"}]
    ),
)
def test_rattle_on_high_order_pg_never_reduces_symmetry(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Oh/Td full-atom rattle usually declines; accepted children must keep PG.

    A separate SymmetricCoreMutation trial proves the stamp path can accept.
    """
    parent = _prepare_parent(build_case_cluster(case, rng))
    n_top = len(parent)
    blmin = blmin_for_atoms(parent, ratio=0.15)
    for attempt in range(_MUTATION_TRIALS):
        op = RattleMutation(
            blmin,
            n_top,
            rattle_strength=0.2,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=np.random.default_rng(2000 + attempt * 19),
        )
        _stamp(op, case.point_group, rmsd_max=1.0)
        child, _desc = op.get_new_individual([parent])
        if child is not None:
            _assert_pg_contains(child, case.point_group)
    core = SymmetricCoreMutation(
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
        rng=np.random.default_rng(4242),
        move_strength=0.08,
        move_frac=1.0,
    )
    accepted = 0
    for attempt in range(12):
        core.rng = np.random.default_rng(4242 + attempt * 17)
        child, _desc = core.get_new_individual([parent])
        if child is not None:
            _assert_pg_contains(child, case.point_group)
            accepted += 1
    assert accepted >= 1, (
        f"{case.label}: SymmetricCoreMutation accepted 0/12 (stamp path broken)"
    )


@pytest.mark.parametrize(
    "case",
    SYMMETRY_MUTATION_ALLOY_CASES,
    ids=case_ids(SYMMETRY_MUTATION_ALLOY_CASES),
)
@pytest.mark.parametrize("op_name", ["permutation", "shell_swap"])
def test_stamped_alloy_mutations_do_not_reduce_pg(
    case: SymmetryClusterCase, op_name: str, rng: Generator
) -> None:
    composition = composition_list(case)
    parent = _prepare_parent(build_case_cluster(case, rng))
    n_top = len(parent)
    blmin = build_blmin(composition, ratio=0.5)
    op: Any
    if op_name == "permutation":
        op = PermutationMutation(
            n_top,
            system_type="gas_cluster",
            probability=1.0,
            test_dist_to_slab=False,
            blmin=blmin,
            rng=rng,
        )
    else:
        op = ShellSwapMutation(
            n_top,
            system_type="gas_cluster",
            test_dist_to_slab=False,
            blmin=blmin,
            rng=rng,
        )
    _stamp(op, case.point_group, rmsd_max=0.5)

    accepted = 0
    for attempt in range(16):
        op.rng = np.random.default_rng(2000 + attempt * 31)
        child, _desc = op.get_new_individual([parent])
        if child is None:
            continue
        accepted += 1
        _assert_pg_contains(child, case.point_group)
    if op_name == "permutation" and case.label == "CuAgAu_Cs":
        # All 3 atoms lie in the Cs mirror plane, so heterogeneous swaps preserve Cs.
        assert accepted >= 1
    elif case.label == "PtAu4_Td":
        # Swapping center Pt with vertex Au always breaks Td; every attempt must reject.
        assert accepted == 0
    # Positive control: a hand-built same-orbit Au↔Au swap must be accepted.
    if op_name == "permutation" and case.label == "PtAu4_Td":
        swapped = parent.copy()
        pos = swapped.get_positions()
        # Au atoms are indices 1..4 around the unique Pt; swap two Au sites.
        pos[[1, 2]] = pos[[2, 1]]
        swapped.set_positions(pos)
        kept = preserve_mutant_symmetry(
            swapped,
            system_type="gas_cluster",
            target_point_group=case.point_group,
            symmetry_tol=SYMMETRY_TEST_TOL,
            symmetry_rmsd_max=1.0,
        )
        assert kept is not None
        _assert_pg_contains(kept, case.point_group)


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    SYMMETRY_LARGE_CASES,
    ids=case_ids(SYMMETRY_LARGE_CASES),
)
def test_large_cluster_breathing_and_representatives(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """~100-atom Oh: representative moves + breathing must keep the point group."""
    atoms = build_case_cluster(case, rng, max_attempts=40)
    assert len(atoms) >= 80
    _assert_pg_contains(atoms, case.point_group)

    moved = displace_core_representatives_along_free_axes(
        atoms,
        rng,
        strength=0.02,
        move_frac=0.5,
        tol=SYMMETRY_TEST_TOL,
        point_group=case.point_group,
    )
    assert moved is not None
    preserved = preserve_mutant_symmetry(
        moved,
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
    )
    assert preserved is not None
    _assert_pg_contains(preserved, case.point_group)

    parent = _prepare_parent(atoms)
    blmin = blmin_for_atoms(parent, ratio=0.15)

    def _factory(op_rng: Generator) -> BreathingMutation:
        # Wider than default min_scale_delta so candidates are not identity-declined.
        return BreathingMutation(
            blmin,
            len(parent),
            scale_min=0.9,
            scale_max=1.1,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=op_rng,
        )

    ok = _mutation_success_count(_factory, parent, case.point_group)
    assert ok >= _MIN_BREATHING_SUCCESS, (
        f"{case.label} large breathing kept PG on only {ok}/{_MUTATION_TRIALS}"
    )


class _DummyFinalizeOp:
    descriptor = "dummy"
    n_top = 3
    allow_disconnected_mobile = True

    def initialize_individual(self, parent: Atoms, mutant: Atoms) -> Atoms:
        _ = (parent, mutant)
        raise AssertionError("identity after preserve must not initialize")


def test_finalize_rejects_identity_after_preserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = _prepare_parent(water_c2v_atoms())
    mutant = parent.copy()
    mutant.positions[0] += 0.2

    monkeypatch.setattr(
        "scgo.ase_ga_patches.mutations._operator_base.preserve_mutant_symmetry",
        lambda _m, creator=None, **_k: parent.copy(),
    )
    child, _desc = _finalize_mutant(_DummyFinalizeOp(), parent, mutant, "dummy")
    assert child is None


def test_unary_exploration_calls_preserve(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def _fake_preserve(mutant: Atoms, creator: Any = None, **_k: Any) -> Atoms:
        seen.append(creator)
        return mutant

    monkeypatch.setattr(
        "scgo.ase_ga_patches.mutations._operator_base.preserve_mutant_symmetry",
        _fake_preserve,
    )

    class _KickOp:
        def mutate_few_atom_kick(self, atoms: Atoms) -> Atoms:
            out = atoms.copy()
            out.positions[0, 0] += 0.05
            return out

        def mutate_twist(self, atoms: Atoms) -> Atoms | None:
            _ = atoms
            return None

    op = _KickOp()
    child, names = apply_unary_exploration(
        [op],
        {"rattle": 0},
        water_c2v_atoms(),
        np.random.default_rng(0),
    )
    assert child is not None
    assert names == ["rattle"]
    assert seen == [op]


_EXACT_GAS_OPERATOR_CASES: tuple[SymmetryClusterCase, ...] = (
    next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "water_C2v"),
    next(c for c in SYMMETRY_PACKING_CASES if c.label == "Pt5Pd2_C2v"),
)


@pytest.mark.parametrize(
    "case",
    _EXACT_GAS_OPERATOR_CASES,
    ids=case_ids(_EXACT_GAS_OPERATOR_CASES),
)
def test_exact_gas_operators_preserve_point_group(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Exact-gas GA uses dual AU pairing + AU/fragment mutations and keeps the PG.

    Production defaults (exploratory crossover, adaptive weights) must still
    install the symmetric operators, not DualCutAndSplice / Cartesian rattle.
    """
    from scgo.ase_ga_patches.cutandsplicepairing import DualCutAndSplicePairing

    atoms = build_case_cluster(case, rng)
    composition = composition_list(case)
    blmin = build_blmin(composition)

    pairing = create_ga_pairing(
        atoms,
        len(atoms),
        rng,
        system_type="gas_cluster",
        composition=composition,
        blmin=blmin,
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        exploratory_crossover_probability=0.2,
    )
    assert isinstance(pairing, DualSymmetricPairing)
    assert not isinstance(pairing, DualCutAndSplicePairing)
    parent = _prepare_parent(atoms)
    # Distinct second parent so blend has something to mix.
    parent_b = _prepare_parent(atoms.copy(), confid=2)
    mut = displace_core_representatives_along_free_axes(
        parent_b,
        np.random.default_rng(4242),
        strength=0.2,
        move_frac=1.0,
        tol=SYMMETRY_TEST_TOL,
        point_group=case.point_group,
    )
    if mut is not None:
        parent_b = _prepare_parent(mut, confid=2)
    child, desc = pairing.get_new_individual([parent, parent_b])
    assert child is not None
    assert "symmetric" in desc or "symmetry_fragment" in desc
    _assert_pg_contains(child, case.point_group)
    assert sorted(child.get_chemical_symbols()) == sorted(composition)

    ops, name_map = create_mutation_operators(
        composition=composition,
        n_to_optimize=len(atoms),
        blmin=blmin,
        rng=rng,
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert name_map == {"rattle": 0, "symmetry_fragment": 1}
    assert len(ops) == 2
    assert isinstance(ops[0], SymmetricCoreMutation)
    assert isinstance(ops[1], SymmetryFragmentMutation)
    mutant, mut_desc = ops[0].get_new_individual([parent])
    assert mutant is not None
    assert "symmetric_au" in mut_desc
    _assert_pg_contains(mutant, case.point_group)
    assert sorted(mutant.get_chemical_symbols()) == sorted(composition)


def test_surface_with_target_keeps_cartesian_operators(rng: Generator) -> None:
    """Soft surface modes must not install SymmetricCore* / fragment operators."""
    from scgo.symmetry.policy import enforce_exact_symmetry

    assert not enforce_exact_symmetry("surface_cluster")
    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "CuAgAu_Cs")
    atoms = build_case_cluster(case, rng)
    composition = composition_list(case)
    blmin = build_blmin(composition)

    # Surface pairing needs a real slab; build a minimal vacuum slab cell.
    slab = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]],
        cell=[10, 10, 20],
        pbc=[True, True, False],
    )
    template = slab + atoms
    template.set_cell(slab.get_cell())
    template.set_pbc(slab.get_pbc())
    pairing = create_ga_pairing(
        template,
        len(atoms),
        rng,
        system_type="surface_cluster",
        composition=composition,
        blmin=blmin,
        slab_atoms=slab,
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        exploratory_crossover_probability=0.2,
    )
    assert not isinstance(pairing, DualSymmetricPairing)
    from scgo.symmetry.operators import FragmentThenStructuralPairing

    assert isinstance(pairing, FragmentThenStructuralPairing)
    assert pairing.fragment.target_point_group is None

    ops, name_map = create_mutation_operators(
        composition=composition,
        n_to_optimize=len(atoms),
        blmin=blmin,
        rng=rng,
        system_type="surface_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    assert not any(isinstance(op, SymmetricCoreMutation) for op in ops)
    assert "symmetry_fragment" not in name_map
    assert "symmetry_operator" not in name_map
    assert "rattle" in name_map
    assert len(ops) > 1


def test_unconstrained_gas_registers_symmetry_fragment_ops(rng: Generator) -> None:
    """Bare gas without a target registers fragment and operator mutations."""
    composition = ["Pt", "Pt", "Pt"]
    blmin = build_blmin(composition)
    ops, name_map = create_mutation_operators(
        composition=composition,
        n_to_optimize=len(composition),
        blmin=blmin,
        rng=rng,
        system_type="gas_cluster",
        target_point_group=None,
    )
    assert "symmetry_fragment" in name_map
    assert "symmetry_operator" in name_map
    assert isinstance(ops[name_map["symmetry_fragment"]], SymmetryFragmentMutation)
    assert isinstance(ops[name_map["symmetry_operator"]], SymmetryOperatorMutation)
    weights = get_adaptive_mutation_config(
        composition,
        use_adaptive=True,
        system_type="gas_cluster",
        target_point_group=None,
    )["operator_weights"]
    assert weights["symmetry_fragment"] > 0.0
    assert weights["symmetry_operator"] > 0.0


def test_exact_gas_adaptive_weights_are_two_key_table() -> None:
    """Exact-gas adaptive tables must not carry Cartesian operator keys."""
    for use_adaptive in (True, False):
        weights = get_adaptive_mutation_config(
            ["O", "H", "H"],
            use_adaptive=use_adaptive,
            system_type="gas_cluster",
            target_point_group="C2v",
        )["operator_weights"]
        assert weights == {"rattle": 0.6, "symmetry_fragment": 0.4}


def test_dual_symmetric_pairing_falls_back_when_fragment_unavailable(
    rng: Generator,
) -> None:
    """Single-orbit cores cannot fragment-exchange; mixer must still blend."""
    from scgo.symmetry.operators import SymmetricCorePairing

    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    parent_a = _prepare_parent(build_case_cluster(case, rng))
    parent_b = parent_a.copy()
    mut = displace_core_representatives_along_free_axes(
        parent_b,
        np.random.default_rng(4242),
        strength=0.5,
        move_frac=1.0,
        tol=SYMMETRY_TEST_TOL,
        point_group=case.point_group,
    )
    assert mut is not None
    parent_b = _prepare_parent(mut, confid=2)
    fragment = SymmetryFragmentPairing(
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
        rng=np.random.default_rng(1),
    )
    # Single AU representative → exchange is impossible.
    assert fragment.get_new_individual([parent_a, parent_b])[0] is None

    pairing = create_ga_pairing(
        parent_a,
        len(parent_a),
        rng,
        system_type="gas_cluster",
        composition=composition_list(case),
        blmin=build_blmin(composition_list(case)),
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
    )
    assert isinstance(pairing, DualSymmetricPairing)
    assert isinstance(pairing.primary, SymmetryFragmentPairing)
    assert isinstance(pairing.secondary, SymmetricCorePairing)
    child, desc = pairing.get_new_individual([parent_a, parent_b])
    assert child is not None
    assert "symmetric" in desc or "symmetry_fragment" in desc
    _assert_pg_contains(child, case.point_group)


@pytest.mark.parametrize(
    "case",
    SYMMETRY_FRAGMENT_EXCHANGE_CASES,
    ids=case_ids(SYMMETRY_FRAGMENT_EXCHANGE_CASES),
)
def test_fragment_exchange_preserves_target_pg(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Fragment exchange keeps the target PG and stays off either parent clone."""
    composition = composition_list(case)
    parent_a = _prepare_parent(build_case_cluster(case, rng))
    parent_b = parent_a.copy()
    for strength in (0.5, 0.75, 1.0, 1.5):
        mut = displace_core_representatives_along_free_axes(
            parent_b,
            np.random.default_rng(91 + int(strength * 10)),
            strength=strength,
            move_frac=1.0,
            tol=SYMMETRY_TEST_TOL,
            point_group=case.point_group,
        )
        if mut is None:
            continue
        sep = kabsch_rmsd(parent_a.get_positions(), mut.get_positions())
        if sep >= SYMMETRY_PAIRING_PARENT_SEP_MIN * 0.4:
            parent_b = _prepare_parent(mut, confid=2)
            break
    else:
        parent_b = _prepare_parent(
            build_case_cluster(case, np.random.default_rng(92)), confid=2
        )
    parent_sep = kabsch_rmsd(parent_a.get_positions(), parent_b.get_positions())
    assert parent_sep >= 0.2, f"{case.label}: parents not separated ({parent_sep:.3f})"

    pairing = SymmetryFragmentPairing(
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
        rng=rng,
    )
    children: list[Atoms] = []
    nearer_vals: list[float] = []
    for attempt in range(12):
        pairing.rng = np.random.default_rng(5000 + attempt * 19)
        child, desc = pairing.get_new_individual([parent_a, parent_b])
        if child is None:
            continue
        assert "symmetry_fragment" in desc
        _assert_pg_contains(child, case.point_group)
        assert sorted(child.get_chemical_symbols()) == sorted(composition)
        nearer = min(
            kabsch_rmsd(child.get_positions(), parent_a.get_positions()),
            kabsch_rmsd(child.get_positions(), parent_b.get_positions()),
        )
        assert nearer >= SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN * 0.5, (
            f"{case.label}: nearer-parent RMSD {nearer:.4f} Å too small"
        )
        nearer_vals.append(nearer)
        children.append(child)

    assert len(children) >= SYMMETRY_FRAGMENT_EXCHANGE_MIN_SUCCESS, (
        f"{case.label}: only {len(children)}/12 fragment exchanges succeeded"
    )
    child_pairs = pairwise_kabsch_rmsd(children)
    assert float(np.mean(child_pairs)) >= 0.02, (
        f"{case.label}: fragment exchange children collapsed "
        f"(mean child↔child {np.mean(child_pairs):.4f} Å)"
    )


@pytest.mark.parametrize(
    "case",
    SYMMETRY_FRAGMENT_MUTATION_CASES,
    ids=case_ids(SYMMETRY_FRAGMENT_MUTATION_CASES),
)
def test_fragment_mutation_preserves_target_pg(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Fragment mutation keeps the target group and clears a geometry-scale floor."""
    composition = composition_list(case)
    parent = _prepare_parent(build_case_cluster(case, rng))
    op = SymmetryFragmentMutation(
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
        rng=rng,
    )
    children: list[Atoms] = []
    parent_rmsds: list[float] = []
    for attempt in range(16):
        op.rng = np.random.default_rng(6000 + attempt * 21)
        child, desc = op.get_new_individual([parent])
        if child is None:
            continue
        assert "symmetry_fragment" in desc
        _assert_pg_contains(child, case.point_group)
        assert sorted(child.get_chemical_symbols()) == sorted(composition)
        rms = kabsch_rmsd(parent.get_positions(), child.get_positions())
        assert rms >= SYMMETRY_FRAGMENT_MUTATION_PARENT_RMSD_MIN, (
            f"{case.label}: fragment mutation parent RMSD {rms:.4f} Å "
            f"< {SYMMETRY_FRAGMENT_MUTATION_PARENT_RMSD_MIN}"
        )
        parent_rmsds.append(rms)
        children.append(child)

    assert len(children) >= SYMMETRY_FRAGMENT_MUTATION_MIN_SUCCESS, (
        f"{case.label}: only {len(children)}/16 fragment mutations succeeded"
    )
    assert float(np.mean(parent_rmsds)) >= SYMMETRY_FRAGMENT_MUTATION_PARENT_RMSD_MIN
    child_pairs = pairwise_kabsch_rmsd(children)
    assert float(np.mean(child_pairs)) >= 0.05, (
        f"{case.label}: fragment mutants collapsed "
        f"(mean child↔child {np.mean(child_pairs):.4f} Å)"
    )


def test_operator_mutation_rejects_when_target_set(rng: Generator) -> None:
    """Operator-drop mutation is disabled under an exact target point group."""
    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    parent = _prepare_parent(build_case_cluster(case, rng))
    op = SymmetryOperatorMutation(
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        rng=rng,
    )
    for attempt in range(8):
        op.rng = np.random.default_rng(7000 + attempt)
        child, _desc = op.get_new_individual([parent])
        assert child is None


@pytest.mark.parametrize(
    "case",
    SYMMETRY_OPERATOR_DROP_CASES,
    ids=case_ids(SYMMETRY_OPERATOR_DROP_CASES),
)
def test_operator_mutation_drops_to_subgroup(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Without a target, operator mutation rebuilds under a listed subgroup."""
    composition = composition_list(case)
    parent = _prepare_parent(build_case_cluster(case, rng))
    parent_sym = analyze_cluster_symmetry(parent, tol=SYMMETRY_TEST_TOL)
    parent_pg = normalize_point_group(parent_sym.point_group) or parent_sym.point_group
    parent_subgroups = {normalize_point_group(s) or s for s in parent_sym.subgroups} - {
        "C1",
        parent_pg,
    }
    assert parent_subgroups, f"{case.label}: no nontrivial subgroups to drop into"

    op = SymmetryOperatorMutation(
        system_type="gas_cluster",
        target_point_group=None,
        symmetry_tol=SYMMETRY_TEST_TOL,
        rng=rng,
        displace_strength=0.35,
    )
    children: list[Atoms] = []
    child_groups: set[str] = set()
    for attempt in range(20):
        op.rng = np.random.default_rng(9000 + attempt * 31)
        child, desc = op.get_new_individual([parent])
        if child is None:
            continue
        assert "symmetry_operator" in desc
        assert sorted(child.get_chemical_symbols()) == sorted(composition)
        child_sym = analyze_cluster_symmetry(child, tol=SYMMETRY_TEST_TOL)
        child_pg = normalize_point_group(child_sym.point_group) or child_sym.point_group
        assert child_pg != parent_pg
        assert child_pg != "C1"
        assert child_pg in parent_subgroups, (
            f"{case.label}: child PG {child_pg!r} not in parent subgroups "
            f"{sorted(parent_subgroups)}"
        )
        rms = kabsch_rmsd(parent.get_positions(), child.get_positions())
        assert rms >= 0.05, f"{case.label}: operator drop too weak ({rms:.4f} Å)"
        child_groups.add(child_pg)
        children.append(child)

    assert len(children) >= SYMMETRY_OPERATOR_DROP_MIN_SUCCESS, (
        f"{case.label}: only {len(children)}/20 operator drops succeeded"
    )
    assert len(child_groups) >= 1


@pytest.mark.parametrize(
    "case",
    SYMMETRY_OPERATOR_DIVERSITY_CASES,
    ids=case_ids(SYMMETRY_OPERATOR_DIVERSITY_CASES),
)
def test_symmetric_core_mutation_diverse_and_preserves_pg(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """AU free-axis mutation must change geometry while keeping the target PG."""
    composition = composition_list(case)
    parent = _prepare_parent(build_case_cluster(case, rng))
    children: list[Atoms] = []
    parent_rmsds: list[float] = []
    for attempt in range(12):
        op = SymmetricCoreMutation(
            system_type="gas_cluster",
            target_point_group=case.point_group,
            symmetry_tol=SYMMETRY_TEST_TOL,
            symmetry_rmsd_max=1.0,
            rng=np.random.default_rng(7000 + attempt * 23),
            move_strength=0.25,
            move_frac=0.75,
        )
        child, _desc = op.get_new_individual([parent])
        if child is None:
            continue
        _assert_pg_contains(child, case.point_group)
        assert sorted(child.get_chemical_symbols()) == sorted(composition)
        rms = kabsch_rmsd(parent.get_positions(), child.get_positions())
        assert rms >= SYMMETRY_MUTATION_PARENT_RMSD_EACH_MIN, (
            f"{case.label}: child parent RMSD {rms:.4f} Å "
            f"< {SYMMETRY_MUTATION_PARENT_RMSD_EACH_MIN}; near no-op accepted"
        )
        parent_rmsds.append(rms)
        children.append(child)

    assert len(children) >= SYMMETRY_MUTATION_MIN_SUCCESS, (
        f"{case.label}: only {len(children)}/12 symmetric mutations succeeded"
    )
    assert float(np.mean(parent_rmsds)) >= SYMMETRY_MUTATION_PARENT_RMSD_MIN, (
        f"{case.label}: mean parent→child RMSD {np.mean(parent_rmsds):.4f} Å "
        f"< {SYMMETRY_MUTATION_PARENT_RMSD_MIN}; mutation too weak"
    )
    assert len(children) >= 2
    child_pairs = pairwise_kabsch_rmsd(children)
    mean_child = float(np.mean(child_pairs))
    frac = sum(
        1 for d in child_pairs if d >= SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN
    ) / len(child_pairs)
    assert mean_child >= SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN, (
        f"{case.label}: mean child↔child RMSD {mean_child:.4f} Å "
        f"< {SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN}"
    )
    assert frac >= 0.5, (
        f"{case.label}: only {frac:.0%} of child↔child pairs cleared "
        f"{SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN} Å; offspring collapsed"
    )


def _ensure_pairing_parents(
    case: SymmetryClusterCase,
    parent_a: Atoms,
    parent_b: Atoms,
) -> tuple[Atoms, Atoms, float]:
    """Return ``(A, B, sep)`` with Kabsch separation ≥ ``SYMMETRY_PAIRING_PARENT_SEP_MIN``.

    Prefer pairs whose AU blend still passes the exact-gas geometry gate.
    """
    from scgo.symmetry.representatives import blend_core_representatives

    def _sep(other: Atoms) -> float:
        return kabsch_rmsd(parent_a.get_positions(), other.get_positions())

    def _blend_ok(other: Atoms) -> bool:
        kids: list[Atoms] = []
        for seed in range(6):
            child, _n = blend_core_representatives(
                parent_a,
                other,
                np.random.default_rng(seed),
                point_group=case.point_group,
                tol=SYMMETRY_TEST_TOL,
                rmsd_max=1.0,
            )
            if child is not None:
                kids.append(child)
        if not kids:
            return False
        if len(kids) == 1:
            return True
        return mean_pairwise_kabsch_rmsd(kids) >= SYMMETRY_PAIRING_CHILD_PAIR_RMSD_MIN

    candidates = [
        parent_b,
        build_case_cluster(case, np.random.default_rng(77_777)),
        build_case_cluster(case, np.random.default_rng(91_101)),
        build_case_cluster(case, np.random.default_rng(100_000)),
    ]

    best = parent_b
    best_sep = _sep(best)

    def _try_candidate(cand: Atoms) -> tuple[Atoms, float] | None:
        nonlocal best, best_sep
        sep = _sep(cand)
        if sep > best_sep:
            best, best_sep = cand, sep
        if sep >= SYMMETRY_PAIRING_PARENT_SEP_MIN and _blend_ok(cand):
            return cand, sep
        return None

    # Include isotropic-scaled copies of parent_a (critical for single-DOF
    # radial groups like PtAu4_Td whose only exact-PG move is uniform radial
    # scaling, where connected mutations cannot reach SYMMETRY_PAIRING_PARENT_SEP_MIN).
    center_a = parent_a.get_positions().mean(axis=0)
    for scale in (1.85, 1.9, 1.95, 1.8, 1.75):
        scaled = parent_a.copy()
        scaled.set_positions(center_a + scale * (parent_a.get_positions() - center_a))
        candidates.append(scaled)
    for seed_i, cand in enumerate(candidates):
        cur = cand
        for strength in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            if strength > 0.0:
                mut = SymmetricCoreMutation(
                    system_type="gas_cluster",
                    target_point_group=case.point_group,
                    symmetry_tol=SYMMETRY_TEST_TOL,
                    symmetry_rmsd_max=1.0,
                    rng=np.random.default_rng(
                        91_002 + seed_i * 1000 + int(strength * 100)
                    ),
                    move_strength=strength,
                    move_frac=1.0,
                )
                moved, _ = mut.get_new_individual([cur])
                if moved is None:
                    continue
                cur = moved
            hit = _try_candidate(cur)
            if hit is not None:
                return parent_a, hit[0], hit[1]
    assert best_sep >= SYMMETRY_PAIRING_PARENT_SEP_MIN, (
        f"{case.label}: could not separate parents "
        f"({best_sep:.4f} Å < {SYMMETRY_PAIRING_PARENT_SEP_MIN})"
    )
    assert _blend_ok(best), (
        f"{case.label}: could not find separated parents with a diverse "
        "geometry-ok AU blend"
    )
    return parent_a, best, best_sep


@pytest.mark.parametrize(
    "case",
    SYMMETRY_PAIRING_BLEND_CASES,
    ids=case_ids(SYMMETRY_PAIRING_BLEND_CASES),
)
def test_blend_core_representatives_succeeds(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Multi-orbit AU blend must return a child (no silent None / unary kick)."""
    from scgo.symmetry.representatives import blend_core_representatives

    parent_a = build_case_cluster(case, rng)
    parent_b = build_case_cluster(case, np.random.default_rng(91_101))
    parent_a, parent_b, parent_sep = _ensure_pairing_parents(case, parent_a, parent_b)
    child, _n_tried = blend_core_representatives(
        parent_a,
        parent_b,
        rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=1.0,
    )
    assert child is not None
    _assert_pg_contains(child, case.point_group)
    assert sorted(child.get_chemical_symbols()) == sorted(composition_list(case))
    dist_a = kabsch_rmsd(child.get_positions(), parent_a.get_positions())
    dist_b = kabsch_rmsd(child.get_positions(), parent_b.get_positions())
    assert min(dist_a, dist_b) >= SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN, (
        f"{case.label}: nearer-parent RMSD {min(dist_a, dist_b):.4f} Å "
        f"< {SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN} (sep={parent_sep:.4f})"
    )


@pytest.mark.parametrize(
    "case",
    SYMMETRY_PAIRING_BLEND_CASES,
    ids=case_ids(SYMMETRY_PAIRING_BLEND_CASES),
)
def test_symmetric_core_pairing_diverse_and_preserves_pg(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """AU blend pairing must keep PG, change both parents, and not count unary kicks."""
    from scgo.symmetry.operators import SymmetricCorePairing

    parent_a = _prepare_parent(build_case_cluster(case, rng), confid=1)
    parent_b = _prepare_parent(
        build_case_cluster(case, np.random.default_rng(91_001)), confid=2
    )
    parent_a, parent_b, _parent_sep = _ensure_pairing_parents(case, parent_a, parent_b)
    parent_b = _prepare_parent(parent_b, confid=2)

    pairing = SymmetricCorePairing(
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        symmetry_rmsd_max=1.0,
        rng=rng,
    )
    children: list[Atoms] = []
    composition = composition_list(case)
    for attempt in range(10):
        pairing.rng = np.random.default_rng(8000 + attempt * 29)
        child, desc = pairing.get_new_individual([parent_a, parent_b])
        if child is None:
            continue
        assert "pairing: symmetric_au" in desc
        _assert_pg_contains(child, case.point_group)
        assert sorted(child.get_chemical_symbols()) == sorted(composition)
        dist_a = kabsch_rmsd(child.get_positions(), parent_a.get_positions())
        dist_b = kabsch_rmsd(child.get_positions(), parent_b.get_positions())
        assert min(dist_a, dist_b) >= SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN, (
            f"{case.label}: nearer-parent RMSD {min(dist_a, dist_b):.4f} Å "
            f"< {SYMMETRY_PAIRING_NEARER_PARENT_RMSD_MIN}"
        )
        children.append(child)

    assert len(children) >= SYMMETRY_PAIRING_MIN_SUCCESS, (
        f"{case.label}: only {len(children)}/10 symmetric pairings succeeded"
    )
    child_mean = mean_pairwise_kabsch_rmsd(children)
    assert child_mean >= SYMMETRY_PAIRING_CHILD_PAIR_RMSD_MIN, (
        f"{case.label}: mean child↔child RMSD {child_mean:.4f} Å "
        f"< {SYMMETRY_PAIRING_CHILD_PAIR_RMSD_MIN}"
    )

    if case.label == "CuAgAu_Cs":
        prod = SymmetricCorePairing(
            system_type="gas_cluster",
            target_point_group=case.point_group,
            symmetry_tol=SYMMETRY_TEST_TOL,
            symmetry_rmsd_max=0.05,
            rng=np.random.default_rng(88_001),
        )
        prod_child, _ = prod.get_new_individual([parent_a, parent_b])
        assert prod_child is not None
        _assert_pg_contains(prod_child, case.point_group)


@pytest.mark.parametrize(
    "case",
    SYMMETRY_OPERATOR_DIVERSITY_CASES,
    ids=case_ids(SYMMETRY_OPERATOR_DIVERSITY_CASES),
)
def test_breathing_diverse_and_preserves_pg(
    case: SymmetryClusterCase, rng: Generator
) -> None:
    """Breathing must change scale (non-zero RMSD) on accepted children."""
    composition = composition_list(case)
    parent = _prepare_parent(build_case_cluster(case, rng))
    blmin = blmin_for_atoms(parent, ratio=0.15)
    children: list[Atoms] = []
    parent_rmsds: list[float] = []
    for attempt in range(_MUTATION_TRIALS):
        op = BreathingMutation(
            blmin,
            len(parent),
            scale_min=0.92,
            scale_max=1.08,
            test_dist_to_slab=False,
            system_type="gas_cluster",
            rng=np.random.default_rng(9000 + attempt * 17),
        )
        _stamp(op, case.point_group, rmsd_max=1.0)
        child, _desc = op.get_new_individual([parent])
        if child is None:
            continue
        _assert_pg_contains(child, case.point_group)
        assert sorted(child.get_chemical_symbols()) == sorted(composition)
        rms = kabsch_rmsd(parent.get_positions(), child.get_positions())
        parent_rmsds.append(rms)
        children.append(child)

    assert len(children) >= _MIN_BREATHING_SUCCESS, (
        f"{case.label}: breathing kept PG on only {len(children)}/{_MUTATION_TRIALS}"
    )
    assert float(np.mean(parent_rmsds)) >= SYMMETRY_BREATHING_PARENT_RMSD_MIN, (
        f"{case.label}: breathing mean parent RMSD {np.mean(parent_rmsds):.4f} Å "
        f"too small"
    )
    # BreathingMutation picks the first feasible scale deterministically, so
    # child↔child diversity is not expected for a fixed parent.


def test_strip_point_group_constraints(rng: Generator) -> None:
    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    atoms = build_case_cluster(case, rng)
    assert attach_point_group_constraint(atoms, point_group="Oh", tol=SYMMETRY_TEST_TOL)
    assert any(isinstance(c, PointGroupProjection) for c in atoms.constraints)
    assert strip_point_group_constraints(atoms)
    assert not any(isinstance(c, PointGroupProjection) for c in atoms.constraints)


def test_ase_batch_relaxer_strips_pg_constraint(rng: Generator) -> None:
    """ASE DB cannot deserialize PointGroupProjection; relaxer must strip it."""
    from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer

    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    atoms = build_case_cluster(case, rng)
    atoms.center(vacuum=4.0)
    relaxer = AseBatchRelaxer(
        EMT(),
        force_tol=0.5,
        max_steps=5,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    _energy, relaxed = relaxer.relax_batch([atoms])[0]
    assert not any(isinstance(c, PointGroupProjection) for c in relaxed.constraints)
    _assert_pg_contains(relaxed, "Oh")


def test_point_group_projection_keeps_oh_during_ase_relax(rng: Generator) -> None:
    from ase.optimize import FIRE

    from scgo.utils.helpers import perform_local_relaxation

    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    atoms = build_case_cluster(case, rng)
    atoms.center(vacuum=4.0)
    _assert_pg_contains(atoms, "Oh", tol=SYMMETRY_TEST_TOL)
    attach_point_group_constraint(atoms, point_group="Oh", tol=SYMMETRY_TEST_TOL)
    atoms.calc = EMT()
    perform_local_relaxation(
        atoms,
        atoms.calc,
        FIRE,
        fmax=0.2,
        steps=20,
        center_after_relax=True,
    )
    _assert_pg_contains(atoms, "Oh", tol=SYMMETRY_TEST_TOL)


def test_point_group_projection_repairs_and_restores_broken_step(
    rng: Generator,
) -> None:
    """Constraint snaps a mild break at attach and restores an unselectable step."""
    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "PtAu4_Td")
    atoms = build_case_cluster(case, rng)
    atoms.center(vacuum=4.0)
    pos = atoms.get_positions()
    # Tiny kick: still selectable so attach can project it back.
    pos[1] += [0.008, -0.006, 0.005]
    atoms.set_positions(pos)
    attach_point_group_constraint(
        atoms, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
    )
    _assert_pg_contains(atoms, case.point_group)
    # Propose a step that leaves Td; adjust_positions must restore.
    before = atoms.get_positions().copy()
    proposed = before.copy()
    proposed[2] += [0.8, 0.5, -0.4]
    constraint = next(
        c for c in atoms.constraints if isinstance(c, PointGroupProjection)
    )
    constraint.adjust_positions(atoms, proposed)
    assert np.allclose(proposed, before, atol=1e-8)


def test_projection_keeps_pg_on_perturbed_alloy_emt_relax(rng: Generator) -> None:
    """With constraint, EMT FIRE stays in Td; without it a hard break leaves Td."""
    from ase.optimize import FIRE

    from scgo.utils.helpers import perform_local_relaxation

    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "PtAu4_Td")
    base = build_case_cluster(case, rng)
    base.center(vacuum=4.0)

    # Tiny kick then attach (projects), then constrained FIRE stays in Td.
    mild = base.copy()
    mpos = mild.get_positions()
    mpos[1] += [0.008, -0.006, 0.005]
    mild.set_positions(mpos)
    attach_point_group_constraint(mild, point_group="Td", tol=SYMMETRY_TEST_TOL)
    mild.calc = EMT()
    perform_local_relaxation(
        mild,
        mild.calc,
        FIRE,
        fmax=0.25,
        steps=25,
        center_after_relax=True,
    )
    strip_point_group_constraints(mild)
    _assert_pg_contains(mild, "Td")
    assert not any(isinstance(c, PointGroupProjection) for c in mild.constraints)

    # Hard break so unconstrained EMT cannot fall into the Td well.
    free = base.copy()
    fpos = free.get_positions()
    fpos[1] += [0.6, -0.5, 0.4]
    fpos[2] += [-0.5, 0.55, -0.35]
    fpos[3] += [0.45, 0.4, 0.5]
    free.set_positions(fpos)
    free.calc = EMT()
    perform_local_relaxation(
        free,
        free.calc,
        FIRE,
        fmax=0.25,
        steps=25,
        center_after_relax=True,
    )
    sym = analyze_cluster_symmetry(free, tol=SYMMETRY_TEST_TOL)
    assert not contains_required_point_group(
        sym.point_group, "Td", detected_subgroups=sym.subgroups
    ), f"unconstrained relax unexpectedly kept Td ({sym.point_group!r})"


def test_reseed_dual_symmetric_pairing_rng() -> None:
    """Exact-gas dual pairing must reseed mixer and both children from the task seed."""
    from scgo.algorithms.geneticalgorithm_go_torchsim import _reseed_pairing_rng
    from scgo.symmetry.operators import SymmetricCorePairing

    primary = SymmetryFragmentPairing(
        system_type="gas_cluster",
        target_point_group="C2v",
        rng=np.random.default_rng(0),
    )
    secondary = SymmetricCorePairing(
        system_type="gas_cluster",
        target_point_group="C2v",
        rng=np.random.default_rng(0),
    )
    pairing = DualSymmetricPairing(
        primary,
        secondary,
        rng=np.random.default_rng(0),
    )

    def _draw(p: DualSymmetricPairing) -> tuple[float, float, float]:
        return (
            float(p.rng.random()),
            float(p.primary.rng.random()),
            float(p.secondary.rng.random()),
        )

    _reseed_pairing_rng(pairing, np.random.default_rng(12345))
    after_a = _draw(pairing)
    pairing.rng = np.random.default_rng(0)
    pairing.primary.rng = np.random.default_rng(0)
    pairing.secondary.rng = np.random.default_rng(0)
    _reseed_pairing_rng(pairing, np.random.default_rng(99999))
    after_b = _draw(pairing)
    assert after_a != after_b
    # Unreseeding leaves seed-0 streams unchanged — contrast with a reseeded stream.
    pairing.rng = np.random.default_rng(0)
    pairing.primary.rng = np.random.default_rng(0)
    pairing.secondary.rng = np.random.default_rng(0)
    seed0 = _draw(pairing)
    assert after_a != seed0
    assert after_b != seed0


def test_dinfh_blend_keeps_distinct_shells(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dinfh AU blend must zip unique axial shells, not collapse onto one radius."""
    import scgo.symmetry.representatives as reps

    monkeypatch.setattr(reps, "_BLEND_WEIGHTS", (0.5,))
    parent_a = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, -3.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0],
        ],
    )
    parent_b = Atoms(
        "Pt5",
        positions=[
            [0.0, 0.0, -5.0],
            [0.0, 0.0, -1.2],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.2],
            [0.0, 0.0, 5.0],
        ],
    )
    n = len(parent_a)
    child, _n_tried = reps._blend_infinite_group_cores(
        parent_a,
        parent_b,
        np.random.default_rng(0),
        point_group="Dinfh",
        start_a=0,
        end_a=n,
        start_b=0,
        end_b=n,
        tol=1e-3,
        rmsd_max=1.0,
        n_slab=0,
        n_core=n,
        adsorbate_definition=None,
    )
    assert child is not None
    zs = child.get_positions()[:, 2]
    com_z = float(zs.mean())
    radii = sorted(
        {round(abs(float(z) - com_z), 6) for z in zs if abs(z - com_z) > 1e-8}
    )
    # Unique match: shells {1,3} with {1.2,5} at weight 0.5 -> {1.1, 4.0}.
    assert len(radii) == 2
    assert radii[0] == pytest.approx(1.1, abs=0.05)
    assert radii[1] == pytest.approx(4.0, abs=0.05)


def test_write_core_positions_bypasses_point_group_constraint(rng: Generator) -> None:
    """Core rewrites must not be silently restored by PointGroupProjection."""
    from scgo.symmetry.representatives import _write_core_positions

    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    atoms = build_case_cluster(case, rng)
    attach_point_group_constraint(atoms, point_group="Oh", tol=SYMMETRY_TEST_TOL)
    requested = atoms.get_positions().copy()
    requested[0] += [2.0, 0.5, 0.3]
    out = _write_core_positions(atoms, 0, len(atoms), requested)
    assert np.allclose(out.get_positions(), requested, atol=1e-8)


def test_ase_batch_relaxer_survives_off_group_structure(rng: Generator) -> None:
    """One attach failure must not abort the whole ASE batch."""
    from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer

    case = next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")
    good = build_case_cluster(case, rng)
    good.center(vacuum=4.0)
    bad = good.copy()
    bpos = bad.get_positions()
    bpos[0] += [0.8, -0.6, 0.5]
    bad.set_positions(bpos)
    relaxer = AseBatchRelaxer(
        EMT(),
        force_tol=0.5,
        max_steps=3,
        target_point_group="Oh",
        symmetry_tol=SYMMETRY_TEST_TOL,
    )
    results = relaxer.relax_batch([good, bad])
    assert len(results) == 2
    for _energy, relaxed in results:
        assert not any(isinstance(c, PointGroupProjection) for c in relaxed.constraints)


def test_blend_tries_next_weight_on_geometry_miss(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    import scgo.symmetry.representatives as reps

    case = next(c for c in SYMMETRY_PAIRING_BLEND_CASES)
    parent_a = build_case_cluster(case, rng)
    parent_b = build_case_cluster(case, np.random.default_rng(91_101))
    parent_a, parent_b, _sep = _ensure_pairing_parents(case, parent_a, parent_b)
    calls = {"n": 0}

    def _ok(atoms: Atoms, *, start: int, end: int, **_kwargs: Any) -> bool:
        _ = (atoms, start, end)
        calls["n"] += 1
        return calls["n"] > 1

    monkeypatch.setattr(reps, "child_geometry_ok", _ok)
    monkeypatch.setattr(reps, "_BLEND_WEIGHTS", (0.5, 0.35, 0.65))
    child, n_tried = reps.blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(0),
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=1.0,
    )
    assert child is not None
    assert n_tried >= 2


def test_blend_all_weights_fail_returns_none(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    import scgo.symmetry.representatives as reps

    case = next(c for c in SYMMETRY_PAIRING_BLEND_CASES)
    parent_a = build_case_cluster(case, rng)
    parent_b = build_case_cluster(case, np.random.default_rng(91_101))
    parent_a, parent_b, _sep = _ensure_pairing_parents(case, parent_a, parent_b)
    monkeypatch.setattr(reps, "child_geometry_ok", lambda *a, **k: False)
    monkeypatch.setattr(reps, "_BLEND_WEIGHTS", (0.5, 0.35, 0.65))
    child, n_tried = reps.blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(0),
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=1.0,
    )
    assert child is None
    assert n_tried == len(reps._BLEND_WEIGHTS)


def _stamp_dummy_arm(arm: Any) -> None:
    arm.symmetry_system_type = "gas_cluster"
    arm.target_point_group = "C2v"
    arm.symmetry_tol = 1e-3
    arm.symmetry_rmsd_max = 0.05
    arm.symmetry_n_slab = 0
    arm.symmetry_n_core = None
    arm.symmetry_adsorbate_definition = None


def test_dual_falls_back_on_primary_geometry_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scgo.symmetry.operators as op_mod

    class _Arm:
        def __init__(self, child: Atoms | None, attempts: int, label: str) -> None:
            self._child = child
            self.last_attempt_count = attempts
            self.descriptor = label
            _stamp_dummy_arm(self)

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms | None, str]:
            _ = parents
            return self._child, self.descriptor

    good = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    bad = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    primary = _Arm(bad, 2, "primary")
    secondary = _Arm(good, 3, "secondary")
    dual = DualSymmetricPairing(
        primary,
        secondary,
        primary_probability=1.0,
        rng=np.random.default_rng(0),
    )
    monkeypatch.setattr(
        op_mod,
        "exact_operator_child_ok",
        lambda _operator, atoms: atoms is good,
    )
    child, desc = dual.get_new_individual([good, bad])
    assert child is good
    assert desc == "secondary"
    assert dual.last_attempt_count == 5


def test_dual_keeps_valid_primary(monkeypatch: pytest.MonkeyPatch) -> None:
    import scgo.symmetry.operators as op_mod

    good = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    called = {"secondary": False}

    class _Primary:
        last_attempt_count = 1
        descriptor = "primary"

        def __init__(self) -> None:
            _stamp_dummy_arm(self)

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms, str]:
            _ = parents
            return good, self.descriptor

    class _Secondary:
        last_attempt_count = 4
        descriptor = "secondary"

        def __init__(self) -> None:
            _stamp_dummy_arm(self)

        def get_new_individual(self, parents: list[Atoms]) -> tuple[None, str]:
            _ = parents
            called["secondary"] = True
            return None, self.descriptor

    dual = DualSymmetricPairing(
        _Primary(),
        _Secondary(),
        primary_probability=1.0,
        rng=np.random.default_rng(0),
    )
    monkeypatch.setattr(op_mod, "exact_operator_child_ok", lambda *a, **k: True)
    child, desc = dual.get_new_individual([good, good])
    assert child is good
    assert desc == "primary"
    assert called["secondary"] is False
    assert dual.last_attempt_count == 1


def test_dual_both_fail_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    import scgo.symmetry.operators as op_mod

    pair = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    class _Arm:
        last_attempt_count = 2
        descriptor = "arm"

        def __init__(self) -> None:
            _stamp_dummy_arm(self)

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms, str]:
            _ = parents
            return pair, self.descriptor

    dual = DualSymmetricPairing(
        _Arm(),
        _Arm(),
        primary_probability=1.0,
        rng=np.random.default_rng(0),
    )
    monkeypatch.setattr(op_mod, "exact_operator_child_ok", lambda *a, **k: False)
    child, _desc = dual.get_new_individual([pair, pair])
    assert child is None
    assert dual.last_attempt_count == 4


def test_draw_successful_mutation_skips_geometry_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ase_ga.offspring_creator import OperationSelector

    import scgo.ase_ga_patches.mutations._operator_base as ga_mod
    from scgo.algorithms.ga_operators import draw_successful_mutation

    parent = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    good = parent.copy()
    good.positions[1, 0] += 0.2
    bad = parent.copy()
    bad.positions[1, 0] += 0.1

    class _Op:
        def __init__(self, child: Atoms) -> None:
            self._child = child
            self.symmetry_system_type = "gas_cluster"
            self.target_point_group = "C2v"
            self.symmetry_n_slab = 0
            self.symmetry_n_core = None
            self.symmetry_adsorbate_definition = None

        def mutate(self, atoms: Atoms) -> Atoms:
            _ = atoms
            return self._child.copy()

    ops = [_Op(bad), _Op(good)]
    selector = OperationSelector([1.0, 1.0], ops, rng=np.random.default_rng(0))
    index_to_name = {0: "rattle", 1: "symmetry_fragment"}
    monkeypatch.setattr(
        ga_mod,
        "exact_operator_child_ok",
        lambda _operator, atoms: (
            abs(atoms.positions[1, 0] - good.positions[1, 0]) < 1e-8
        ),
    )
    monkeypatch.setattr(
        ga_mod,
        "preserve_mutant_symmetry",
        lambda mutant, creator=None: mutant,
    )
    mutant, tried = draw_successful_mutation(selector, parent, index_to_name)
    assert mutant is not None
    assert abs(mutant.positions[1, 0] - good.positions[1, 0]) < 1e-8
    assert len(tried) >= 1


def test_fragment_then_structural_skips_c1_and_uses_structural() -> None:
    from scgo.symmetry.metadata import TAG_POINT_GROUP, TAG_POINT_GROUP_ORDER

    parent_a = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    parent_b = parent_a.copy()
    set_tags(
        parent_a,
        **{TAG_POINT_GROUP: "C1", TAG_POINT_GROUP_ORDER: 1},
    )
    set_tags(
        parent_b,
        **{TAG_POINT_GROUP: "C2v", TAG_POINT_GROUP_ORDER: 4},
    )
    called = {"fragment": False, "structural": False}

    class _Frag:
        last_attempt_count = 1
        target_point_group = None

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms, str]:
            _ = parents
            called["fragment"] = True
            return Atoms("Pt"), "pairing: symmetry_fragment detected"

    class _Struct:
        last_attempt_count = 2
        descriptor = "structural"

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms, str]:
            called["structural"] = True
            return parents[0].copy(), "pairing: cut_and_splice"

    wrap = FragmentThenStructuralPairing(_Frag(), _Struct())
    child, desc = wrap.get_new_individual([parent_a, parent_b])
    assert called["fragment"] is False
    assert called["structural"] is True
    assert child is not None
    assert "cut_and_splice" in desc


def test_fragment_then_structural_uses_fragment_for_high_symmetry() -> None:
    from scgo.symmetry.metadata import TAG_POINT_GROUP, TAG_POINT_GROUP_ORDER

    parent_a = Atoms("Pt4", positions=np.zeros((4, 3)))
    parent_b = parent_a.copy()
    set_tags(
        parent_a,
        **{TAG_POINT_GROUP: "C2v", TAG_POINT_GROUP_ORDER: 4},
    )
    set_tags(
        parent_b,
        **{TAG_POINT_GROUP: "Cs", TAG_POINT_GROUP_ORDER: 2},
    )
    called = {"structural": False}
    frag_child = parent_a.copy()

    class _Frag:
        last_attempt_count = 1
        target_point_group = None

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms, str]:
            _ = parents
            return frag_child, "pairing: symmetry_fragment detected"

    class _Struct:
        last_attempt_count = 2

        def get_new_individual(self, parents: list[Atoms]) -> tuple[None, str]:
            _ = parents
            called["structural"] = True
            return None, "pairing: cut_and_splice"

    wrap = FragmentThenStructuralPairing(_Frag(), _Struct())
    child, desc = wrap.get_new_individual([parent_a, parent_b])
    assert child is frag_child
    assert called["structural"] is False
    assert desc.startswith("pairing: symmetry_fragment")
    assert wrap.fragment.target_point_group is None


def test_orbit_multiplicity_matching_and_swap_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Representative matching requires identical orbit multiplicities to prevent swaps into lower orbits."""
    pos = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    zs = [78, 78, 78]
    assert (
        _match_and_align_finite_au(
            pos, zs, [0, 1], pos, zs, [0, 1], mults_a=[1, 2], mults_b=[1, 2]
        )
        is not None
    )
    assert (
        _match_and_align_finite_au(
            pos, zs, [0, 1], pos, zs, [0, 1], mults_a=[1, 2], mults_b=[2, 2]
        )
        is None
    )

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


def test_point_group_projection_empty_core_force_failure_and_todict() -> None:
    """PointGroupProjection handles empty cores, zeroes forces on broken steps, and rejects todict."""
    slab = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    empty_proj = PointGroupProjection(slab, "C2v", tol=1e-2, n_slab=2, n_core=0)
    pos_copy = slab.get_positions().copy()
    forces_copy = np.ones((2, 3), dtype=np.float64)
    empty_proj.adjust_positions(slab, pos_copy)
    empty_proj.adjust_forces(slab, forces_copy)
    assert np.allclose(forces_copy, 1.0)

    td = pt4_td_atoms()
    assert attach_point_group_constraint(td, point_group="Td", tol=1e-2)
    assert attach_point_group_constraint(td, point_group="Td", tol=1e-2)
    pg_constraints = [c for c in td.constraints if isinstance(c, PointGroupProjection)]
    assert len(pg_constraints) == 1
    proj = pg_constraints[0]
    with pytest.raises(NotImplementedError, match="does not support todict"):
        proj.todict()

    td.set_positions(
        td.get_positions()
        + np.array([[0.6, 0.0, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        apply_constraint=False,
    )
    forces = np.array(
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 0.2], [0.3, -0.4, 0.1], [0.2, 0.1, -0.3]],
        dtype=np.float64,
    )
    orig_forces = forces.copy()
    proj.adjust_forces(td, forces)
    # Off-manifold geometry must NOT zero forces into false fmax == 0 convergence.
    assert np.allclose(forces, orig_forces)


def test_stamp_pairing_symmetry_and_operator_bookkeeping() -> None:
    """stamp_pairing_symmetry propagates symmetry attributes and SymmetricCoreMutation records attempts."""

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

    ops: tuple[Any, ...] = (combo, frag, struct)
    for op in ops:
        assert op.target_point_group == "Td"
        assert op.symmetry_system_type == "gas_cluster"

    mut = SymmetricCoreMutation(
        system_type="gas_cluster",
        target_point_group="Td",
        symmetry_tol=1e-2,
        symmetry_rmsd_max=0.5,
        rng=np.random.default_rng(3),
    )
    assert mut.last_attempt_count == 0
    child = mut.mutate_few_atom_kick(pt4_td_atoms())
    assert mut.last_attempt_count == 1
    assert child is not None
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "Td"


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    SYMMETRY_GA_SMOKE_CASES,
    ids=case_ids(SYMMETRY_GA_SMOKE_CASES),
)
def test_exact_gas_ga_retains_point_group(
    case: SymmetryClusterCase, tmp_path: Path
) -> None:
    """Short EMT GA keeps the target PG and strips PointGroupProjection before DB storage."""
    composition = composition_list(case)
    out = tmp_path / case.label
    out.mkdir()
    minima = ga_go(
        composition=composition,
        output_dir=str(out),
        rng=ensure_rng(20251129 + sum(ord(c) for c in case.label)),
        calculator=EMT(),
        niter=3,
        fmax=0.25,
        niter_local_relaxation=25,
        population_size=4,
        offspring_fraction=0.5,
        mutation_probability=0.5,
        n_jobs_population_init=1,
        n_jobs_offspring=1,
        vacuum=8.0,
        early_stopping_niter=0,
        verbosity=0,
        clean=True,
        system_type="gas_cluster",
        target_point_group=case.point_group,
        symmetry_tol=SYMMETRY_TEST_TOL,
        use_adaptive_mutations=False,
    )
    assert minima, f"{case.label}: GA returned no minima"
    for _energy, atoms in minima:
        assert not any(isinstance(c, PointGroupProjection) for c in atoms.constraints)
        sym = analyze_cluster_symmetry(atoms, tol=SYMMETRY_TEST_TOL)
        assert contains_required_point_group(
            sym.point_group,
            case.point_group,
            detected_subgroups=sym.subgroups,
        ), f"{case.label}: detected {sym.point_group!r} missing {case.point_group!r}"
        tags = read_symmetry_tags(atoms)
        assert tags.get("target_point_group") == case.point_group
        assert not tags.get("point_group_broken", False)

    if len(minima) >= 2:
        mean_rmsd = mean_pairwise_kabsch_rmsd([atoms for _e, atoms in minima])
        floor = (
            SYMMETRY_MUTATION_CHILD_PAIR_RMSD_MIN
            if len(minima) < 4
            else min(SYMMETRY_INIT_MEAN_RMSD_MIN, 0.05)
        )
        assert mean_rmsd >= floor, (
            f"{case.label}: minima mean Kabsch RMSD {mean_rmsd:.4f} Å < {floor}; "
            "PG search lost geometric diversity"
        )

    db_path = next(out.glob("*.db"))
    with connect(str(db_path)) as db:
        rows = list(db.select(relaxed=1))
        assert len(rows) >= 4
        for row in rows:
            atoms = row.toatoms()
            assert not any(
                isinstance(c, PointGroupProjection) for c in atoms.constraints
            )


def test_finish_individual_and_finalize_mutant_break_metadata_aliasing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Children must not alias parent info dicts or lose symmetry tags."""
    from ase import Atoms

    import scgo.ase_ga_patches.mutations._operator_base as common_mod
    from scgo.ase_ga_patches.mutations._operator_base import _finalize_mutant
    from scgo.symmetry.operators import _finish_individual

    parent = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    parent.info["confid"] = 42
    parent.info["data"] = {"parents": [1], "marker": "keep"}
    parent.info["key_value_pairs"] = {"extinct": 0, "point_group": "Dinfh"}

    class _DummyCreator:
        descriptor = "DummySymOp"
        symmetry_system_type = "gas_cluster"
        target_point_group = None

        @staticmethod
        def initialize_individual(p: Atoms, indi: Atoms) -> Atoms:
            out = indi.copy()
            out.info["key_value_pairs"] = {"extinct": 0}
            out.info["data"] = {}
            return out

        def finalize_individual(self, indi: Atoms) -> Atoms:
            indi.info["key_value_pairs"]["origin"] = self.descriptor
            return indi

    # _finish_individual (both already_preserved=False and True)
    for already_preserved in (False, True):
        raw_child = parent.copy()
        child, _ = _finish_individual(
            _DummyCreator(),
            raw_child,
            [parent],
            "desc",
            already_preserved=already_preserved,
        )
        assert child is not None
        assert child.info["data"] is not parent.info["data"]
        assert child.info["key_value_pairs"] is not parent.info["key_value_pairs"]
        assert child.info["data"]["parents"] == [42]
        assert parent.info["data"]["parents"] == [1]
        child.info["key_value_pairs"]["extra"] = 1
        assert "extra" not in parent.info["key_value_pairs"]

    # _finalize_mutant must preserve tags written by preserve_mutant_symmetry
    def _fake_preserve(mutant: Atoms, *, creator: Any = None) -> Atoms:
        mutant.info.setdefault("key_value_pairs", {})["point_group"] = "C2v"
        return mutant

    monkeypatch.setattr(common_mod, "preserve_mutant_symmetry", _fake_preserve)
    moved = parent.copy()
    moved.positions[1, 0] = 2.9
    final_child, _ = _finalize_mutant(_DummyCreator(), parent, moved, "mut")
    assert final_child is not None
    assert final_child.info["data"] is not parent.info["data"]
    assert final_child.info["key_value_pairs"] is not parent.info["key_value_pairs"]
    assert final_child.info["key_value_pairs"]["point_group"] == "C2v"
    assert final_child.info["key_value_pairs"]["origin"] == "DummySymOp"
    assert final_child.info["data"]["parents"] == [42]
    assert parent.info["data"]["parents"] == [1]
    assert parent.info["key_value_pairs"]["point_group"] == "Dinfh"


def test_ase_point_group_projection_preserves_nan_forces() -> None:
    """Non-finite forces must never be zeroed into false fmax == 0 convergence."""
    tet = Atoms(
        "Pt4",
        positions=[
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
    )
    proj = PointGroupProjection(tet, "Td", tol=0.1)
    forces = np.full((4, 3), np.nan, dtype=np.float64)
    proj.adjust_forces(tet, forces)
    assert np.all(np.isnan(forces))


def test_pairing_missing_confid_linalg_error_and_symmetry_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing confid, eigh LinAlgError, orbit cutoff, and empty-core symmetry contract."""
    from unittest.mock import MagicMock

    from scgo.ase_ga_patches.cutandsplicepairing import (
        CutAndSplicePairing,
        _principal_axes,
    )
    from scgo.exceptions import SCGOValidationError
    from scgo.symmetry.analyze import analyze_positions
    from scgo.symmetry.representatives import _representative_multiplicities
    from scgo.symmetry.validate import apply_point_group_validation
    from scgo.system_types import StructureValidationPolicy

    # Missing confid in CutAndSplicePairing.get_new_individual
    p1 = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5]],
        cell=[12, 12, 12],
    )
    p2 = p1.copy()
    p2.positions += 0.3
    pairing = CutAndSplicePairing(
        slab=Atoms(cell=p1.cell, pbc=False),
        n_top=4,
        blmin={(78, 78): 1.5},
        rng=np.random.default_rng(0),
    )
    child, desc = pairing.get_new_individual([p1, p2])
    assert child is not None
    assert "pairing:" in desc

    # _principal_axes survives LinAlgError
    def _boom_eigh(*_args: Any, **_kwargs: Any) -> Any:
        raise np.linalg.LinAlgError("svd failed")

    monkeypatch.setattr(np.linalg, "eigh", _boom_eigh)
    axes = _principal_axes(p1.get_positions())
    assert axes.shape == (3, 3)

    # Orbit multiplicity cutoff ignores unmatched distant images
    fake_analysis = MagicMock(
        frame_xyz=np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        operations=np.array([np.eye(3), -np.eye(3)]),
        atomic_numbers=np.array([78, 78]),
    )
    fake_frag = MagicMock(representatives=[0])
    fake_frag2 = MagicMock(representatives=[1])
    assert _representative_multiplicities(fake_analysis, fake_frag, tol=0.1) == [1]
    assert _representative_multiplicities(fake_analysis, fake_frag2, tol=0.1) == [1]

    # Empty core contract: never "Kh", rejected under exact gas target point group
    empty_sym = analyze_positions([], np.zeros((0, 3)))
    assert empty_sym.point_group == "empty"
    assert empty_sym.n_core == 0
    with pytest.raises(SCGOValidationError, match="empty core"):
        apply_point_group_validation(
            Atoms(),
            system_type="gas_cluster",
            validation=StructureValidationPolicy(target_point_group="Oh"),
        )


def test_finish_individual_resets_parent_tags_sets_origin_and_keeps_symmetry_tags() -> (
    None
):
    """_finish_individual strips parent score/origin, stamps creator.descriptor, and keeps PG tags."""
    from scgo.symmetry.operators import _finish_individual

    parent = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    parent.info["confid"] = 7
    parent.info["key_value_pairs"] = {
        "extinct": 0,
        "raw_score": -99.0,
        "origin": "OldParentOp",
        "relaxed": True,
        "final_unique_minimum": True,
        "point_group": "Td",
        "target_point_group": "Td",
    }

    class _Creator:
        descriptor = "NewSymOp"

    candidate = parent.copy()
    candidate.info["relax_id"] = 99
    candidate.info["n_paired"] = 3
    candidate.info["scgo_validation_complete"] = True

    child, _desc = _finish_individual(
        _Creator(),
        candidate,
        [parent],
        "desc",
        already_preserved=True,
    )
    assert child is not None
    kvp = child.info["key_value_pairs"]
    assert "raw_score" not in kvp
    assert "relaxed" not in kvp
    assert "final_unique_minimum" not in kvp
    assert kvp["origin"] == "NewSymOp"
    assert kvp["point_group"] == "Td"
    assert kvp["target_point_group"] == "Td"
    for ephemeral in ("confid", "relax_id", "n_paired", "scgo_validation_complete"):
        assert ephemeral not in child.info
    assert parent.info["key_value_pairs"]["raw_score"] == -99.0
    assert parent.info["key_value_pairs"]["origin"] == "OldParentOp"


def test_solve_clash_free_linear_step_never_returns_clashing_upper_bound() -> None:
    # Two Pt atoms start separated at 3.0 Å and move toward each other so at t=1.0
    # they collide (distance = 0.0). t=1.0 must NOT be returned.
    x0 = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    v = np.array([[1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]])
    t_star = _solve_clash_free_linear_step(
        x0, v, [78, 78], clash_ratio=0.7, max_t=1.0, prefer_max=True
    )
    assert t_star is not None
    final_pos = x0 + t_star * v
    assert t_star < 1.0
    assert float(np.linalg.norm(final_pos[1] - final_pos[0])) >= 1.5


def test_mutate_core_fragment_homotop_swap_d2h_and_c2v_pt2au2() -> None:
    # D2h rhombus: Pt at (±1.5, 0, 0), Au at (0, ±2.2, 0)
    d2h = Atoms(
        "Pt2Au2",
        positions=[
            [-1.5, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, -2.2, 0.0],
            [0.0, 2.2, 0.0],
        ],
        cell=[16.0, 16.0, 16.0],
    )
    out_d2h = mutate_core_fragment(
        d2h, np.random.default_rng(1), point_group="D2h", tol=0.05
    )
    assert out_d2h is not None
    assert analyze_cluster_symmetry(out_d2h, tol=0.05).point_group == "D2h"
    assert not np.allclose(out_d2h.get_positions(), d2h.get_positions())
    assert float(np.min(out_d2h.get_all_distances(mic=False) + np.eye(4) * 99.0)) > 1.5

    # C2v kite/trapezoid: Pt2 at z=0, Au2 at z=2.3
    c2v = Atoms(
        "Pt2Au2",
        positions=[
            [-1.4, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [-2.0, 0.0, 2.3],
            [2.0, 0.0, 2.3],
        ],
        cell=[16.0, 16.0, 16.0],
    )
    out_c2v = mutate_core_fragment(
        c2v, np.random.default_rng(2), point_group="C2v", tol=0.05
    )
    assert out_c2v is not None
    assert analyze_cluster_symmetry(out_c2v, tol=0.05).point_group == "C2v"
    assert not np.allclose(out_c2v.get_positions(), c2v.get_positions())
    assert float(np.min(out_c2v.get_all_distances(mic=False) + np.eye(4) * 99.0)) > 1.5


def test_build_point_group_representation_strict_tol_and_linear_fallback() -> None:
    zs = [78, 78, 78]
    # Slightly bent Pt3 (deviation 0.01 Å >> tol=1e-5): strict tol must reject Dinfh.
    bent = np.array([[-2.5, 0.0, 0.0], [0.0, 0.01, 0.0], [2.5, 0.0, 0.0]])
    assert build_point_group_representation(zs, bent, "Dinfh", tol=1e-5) is None

    # Nearly linear Pt3 targeting D2h hits the linear Dinfh fallback and projects
    # coordinates onto the linear axis.
    nearly_lin = np.array([[-2.5, 0.0, 0.0], [0.0, 1e-3, 0.0], [2.5, 0.0, 0.0]])
    res = build_point_group_representation(zs, nearly_lin, "D2h", tol=0.05)
    assert res is not None
    rep, proj = res
    assert rep.point_group == "Dinfh"
    assert abs(float(proj[1, 1] - proj[0, 1])) < 1e-8


def test_c1_target_point_group_and_single_atom_oh_projection() -> None:
    from scgo.algorithms.search_context import resolve_exact_point_group

    assert resolve_exact_point_group("gas_cluster", "C1") is None
    assert resolve_exact_point_group("gas_cluster", None) is None
    assert resolve_exact_point_group("gas_cluster", "Td") == "Td"

    atom = Atoms("Pt", positions=[[0.0, 0.0, 0.0]])
    proj = PointGroupProjection(atom, "Oh")
    pos = np.array([[0.1, -0.2, 0.3]], dtype=np.float64)
    forces = np.array([[1.0, -2.0, 0.5]], dtype=np.float64)
    proj.adjust_positions(atom, pos)
    proj.adjust_forces(atom, forces)
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(forces))


def test_symmetry_operator_mutation_forwards_connectivity_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scgo.symmetry import fragment_moves

    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        fragment_moves,
        "mutate_core_operators",
        lambda atoms, _rng, **kw: seen.update(kw) or atoms.copy(),
    )
    mut = SymmetryOperatorMutation(
        system_type="gas_cluster",
        rng=np.random.default_rng(0),
        connectivity_factor=1.65,
    )
    assert mut.mutate(pt4_td_atoms()) is not None
    assert seen["connectivity_factor"] == 1.65


def test_stamp_pairing_symmetry_reaches_deeply_nested_dual_pairing() -> None:
    from scgo.ase_ga_patches.cutandsplicepairing import DualCutAndSplicePairing

    class _Leaf:
        target_point_group: str | None = None
        symmetry_system_type: str | None = None
        connectivity_factor: Any = None

    frag: Any = _Leaf()
    primary: Any = _Leaf()
    exploratory: Any = _Leaf()
    dual = DualCutAndSplicePairing(
        primary, exploratory, 0.5, rng=np.random.default_rng(0)
    )
    combo = FragmentThenStructuralPairing(frag, dual)
    stamp_pairing_symmetry(
        combo,
        system_type="gas_cluster",
        target_point_group="Td",
        symmetry_tol=1e-3,
        symmetry_rmsd_max=0.05,
        n_slab=0,
        n_core=None,
        adsorbate_definition=None,
        connectivity_factor=1.45,
    )
    for op in (combo, frag, dual, primary, exploratory):
        assert getattr(op, "target_point_group", None) == "Td"
        assert getattr(op, "symmetry_system_type", None) == "gas_cluster"
        assert getattr(op, "connectivity_factor", None) == 1.45
