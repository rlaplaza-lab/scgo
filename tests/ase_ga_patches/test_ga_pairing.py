from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixBondLengths
from ase_ga.utilities import closest_distances_generator, get_all_atom_types
from numpy.random import Generator

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
)
from scgo.ase_ga_patches.cutandsplicepairing import (
    CutAndSplicePairing,
    DualCutAndSplicePairing,
    _assert_offspring_integrity,
    _max_feasible_both_parent_atoms,
    _pop_closest_to_plane,
)
from scgo.ase_ga_patches.mutations._finalize import _finalize_mutant
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import make_n_doped_graphite_surface_config
from tests.helpers import create_paired_rngs


def test_cut_and_splice_preserves_stoichiometry_and_is_deterministic(
    au2pt2_atoms: Atoms, rng: Generator
) -> None:
    # Prepare two parent structures
    p1 = au2pt2_atoms.copy()
    p2 = au2pt2_atoms.copy()
    p1.info["confid"] = "p1"
    p2.info["confid"] = "p2"

    # Use identical seeds to test determinism across different operator instances
    rng1, rng2 = create_paired_rngs(123)

    # minimal bond-length dict to avoid KeyError in atoms_too_close
    pt = 78
    au = 79
    blmin = {(pt, pt): 0.1, (pt, au): 0.1, (au, au): 0.1}
    op1 = CutAndSplicePairing(
        slab=Atoms(), n_top=4, blmin=blmin, system_type="gas_cluster", rng=rng1
    )
    op2 = CutAndSplicePairing(
        slab=Atoms(), n_top=4, blmin=blmin, system_type="gas_cluster", rng=rng2
    )

    child1 = op1.cross(p1, p2)
    child2 = op2.cross(p1, p2)

    assert child1 is not None
    assert child2 is not None

    # Stoichiometry (element counts) should be preserved
    assert sorted(child1.get_chemical_symbols()) == sorted(p1.get_chemical_symbols())
    assert sorted(child2.get_chemical_symbols()) == sorted(p1.get_chemical_symbols())

    # Deterministic for identical seeds
    assert np.allclose(child1.get_positions(), child2.get_positions())


def test_dual_cut_and_splice_returns_offspring(
    pt3_atoms: Atoms, rng: Generator
) -> None:
    n_top = len(pt3_atoms)
    blmin = closest_distances_generator(
        get_all_atom_types(pt3_atoms, range(n_top)),
        ratio_of_covalent_radii=0.7,
    )
    slab = Atoms(cell=pt3_atoms.get_cell(), pbc=pt3_atoms.get_pbc())
    primary = CutAndSplicePairing(
        slab,
        n_top,
        blmin,
        minfrac=0.3,
        system_type="gas_cluster",
        rng=rng,
    )
    exploratory = CutAndSplicePairing(
        slab,
        n_top,
        blmin,
        minfrac=0.15,
        system_type="gas_cluster",
        rng=rng,
    )
    dual = DualCutAndSplicePairing(
        primary,
        exploratory,
        0.5,
        rng=rng,
    )
    p1 = pt3_atoms.copy()
    p2 = pt3_atoms.copy()
    p1.info["confid"] = "a"
    p2.info["confid"] = "b"
    child, _desc = dual.get_new_individual([p1, p2])
    assert child is not None
    assert len(child) == n_top
    assert child.get_chemical_symbols() == pt3_atoms.get_chemical_symbols()


def test_dual_pairing_falls_back_only_when_the_first_operator_fails() -> None:
    parent = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    child = parent.copy()
    child.positions[0, 0] += 0.4

    class _Operator:
        def __init__(self, result: Atoms | None) -> None:
            self.result = result
            self.calls = 0
            self.last_attempt_count = 4

        def get_new_individual(self, parents: list[Atoms]) -> tuple[Atoms | None, str]:
            _ = parents
            self.calls += 1
            if self.result is None:
                return None, "pairing failed"
            return self.result.copy(), "pairing ok"

    failing = _Operator(None)
    succeeding = _Operator(child)
    # Probability 1 selects the exploratory operator first.
    dual = DualCutAndSplicePairing(
        succeeding,  # type: ignore[arg-type]
        failing,  # type: ignore[arg-type]
        1.0,
        rng=np.random.default_rng(0),
    )
    indi, _desc = dual.get_new_individual([parent, parent.copy()])
    assert indi is not None
    assert failing.calls == 1
    assert succeeding.calls == 1
    assert dual.last_attempt_count == 8

    primary = _Operator(child)
    exploratory = _Operator(child)
    dual = DualCutAndSplicePairing(
        primary,  # type: ignore[arg-type]
        exploratory,  # type: ignore[arg-type]
        0.0,
        rng=np.random.default_rng(0),
    )
    indi, _desc = dual.get_new_individual([parent, parent.copy()])
    assert indi is not None
    assert primary.calls == 1
    assert exploratory.calls == 0
    assert dual.last_attempt_count == 4


def test_create_ga_pairing_returns_single_operator_when_explore_probability_zero(
    pt3_atoms: Atoms,
) -> None:
    from numpy.random import default_rng

    from scgo.algorithms.ga_common import create_ga_pairing

    pairing = create_ga_pairing(
        pt3_atoms,
        len(pt3_atoms),
        default_rng(0),
        exploratory_crossover_probability=0.0,
    )
    from scgo.symmetry.operators import FragmentThenStructuralPairing

    assert isinstance(pairing, FragmentThenStructuralPairing)
    assert isinstance(pairing.structural, CutAndSplicePairing)


def test_cut_and_splice_constructor_rejects_legacy_randomstate() -> None:
    import numpy as _np

    with pytest.raises(
        SCGOValidationError, match="rng must be an instance of numpy.random.Generator"
    ):
        # numpy.random.RandomState is rejected under the Generator-only policy
        CutAndSplicePairing(
            slab=Atoms(),
            n_top=2,
            blmin={},
            system_type="gas_cluster",
            rng=_np.random.RandomState(42),  # type: ignore[arg-type]
        )


def test_cut_and_splice_gas_cluster_uses_bounded_pairing_attempt_cap(
    rng: Generator,
) -> None:
    pairing = CutAndSplicePairing(
        slab=Atoms(),
        n_top=5,
        blmin={},
        system_type="gas_cluster",
        rng=rng,
    )
    assert pairing.max_pairing_attempts == 36


def test_cut_and_splice_surface_uses_bounded_pairing_attempt_cap(
    rng: Generator,
) -> None:
    pairing = CutAndSplicePairing(
        slab=Atoms("C", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True),
        n_top=5,
        blmin={},
        system_type="surface_cluster",
        rng=rng,
    )
    assert pairing.max_pairing_attempts == 36


def test_cut_and_splice_target_tags_keeps_non_target_groups(rng: Generator) -> None:
    p1 = Atoms(
        symbols=["Co", "Co", "Co", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.2, 0.0, 0.0],
            [1.1, 1.9, 0.0],
            [1.1, 0.7, 2.0],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    p2 = p1.copy()
    p2.positions += np.array(
        [
            [0.10, 0.00, 0.00],
            [0.00, 0.12, 0.00],
            [-0.08, 0.00, 0.10],
            [0.00, 0.00, -0.10],
        ]
    )
    p1.set_tags([0, 0, 0, 1])
    p2.set_tags([0, 0, 0, 1])

    n_top = len(p1)
    # Keep geometric filters permissive; this test targets tag-handling logic.
    co, o = 27, 8
    blmin = {(co, co): 0.01, (co, o): 0.01, (o, co): 0.01, (o, o): 0.01}
    pairing = CutAndSplicePairing(
        slab=Atoms(cell=p1.get_cell(), pbc=p1.get_pbc()),
        n_top=n_top,
        blmin=blmin,
        minfrac=0.5,
        use_tags=True,
        target_tags=[0],
        system_type="gas_cluster_adsorbate",
        rng=rng,
    )

    child = pairing.cross(p1, p2)
    assert child is not None
    assert len(child) == n_top
    assert sorted(child.get_chemical_symbols()) == sorted(p1.get_chemical_symbols())


def _tagged_parents_with_distinct_adsorbates() -> tuple[Atoms, Atoms]:
    """Two parents sharing a core tag group but with different adsorbates."""
    core = [
        [0.0, 0.0, 0.0],
        [2.2, 0.0, 0.0],
        [1.1, 1.9, 0.0],
    ]
    p1 = Atoms(
        symbols=["Co", "Co", "Co", "O", "H"],
        # Adsorbate O-H along z, 1.0 Angstrom.
        positions=[*core, [1.1, 0.7, 2.4], [1.1, 0.7, 3.4]],
        cell=[14.0, 14.0, 14.0],
        pbc=False,
    )
    p2 = Atoms(
        symbols=["Co", "Co", "Co", "O", "H"],
        # Shifted core and an adsorbate O-H along x, 1.4 Angstrom.
        positions=[
            [0.1, 0.0, 0.0],
            [2.2, 0.15, 0.0],
            [1.0, 1.9, 0.1],
            [1.1, 0.7, 2.4],
            [2.5, 0.7, 2.4],
        ],
        cell=[14.0, 14.0, 14.0],
        pbc=False,
    )
    p1.set_tags([0, 0, 0, 1, 1])
    p2.set_tags([0, 0, 0, 1, 1])
    return p1, p2


def test_cut_and_splice_non_target_groups_always_come_from_first_parent() -> None:
    """Non-target tag groups must not be pruned at random between parents."""
    p1, p2 = _tagged_parents_with_distinct_adsorbates()
    co, o, h = 27, 8, 1
    blmin = {(z1, z2): 0.01 for z1 in (co, o, h) for z2 in (co, o, h)}
    parent_vector = p1.get_positions()[4] - p1.get_positions()[3]

    for seed in range(20):
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=p1.get_cell(), pbc=p1.get_pbc()),
            n_top=len(p1),
            blmin=blmin,
            minfrac=0.5,
            use_tags=True,
            target_tags=[0],
            system_type="gas_cluster_adsorbate",
            rng=np.random.default_rng(seed),
        )
        child = pairing.cross(p1, p2)
        assert child is not None, f"seed {seed} produced no offspring"
        child_vector = child.get_positions()[4] - child.get_positions()[3]
        assert np.allclose(child_vector, parent_vector, atol=1e-8), (
            f"seed {seed}: adsorbate came from the wrong parent"
        )


def _assert_preserves_atom_identity(child: Atoms, parent: Atoms) -> None:
    assert len(child) == len(parent)
    assert np.array_equal(child.get_atomic_numbers(), parent.get_atomic_numbers())
    if len(parent) > 0:
        assert np.array_equal(child.get_tags(), parent.get_tags())


def test_cut_and_splice_all_moieties_can_mix_adsorbate_from_second_parent() -> None:
    """When target_tags is None, adsorbate fragments may inherit parent-1 geometry."""
    p1, p2 = _tagged_parents_with_distinct_adsorbates()
    co, o, h = 27, 8, 1
    blmin = {(z1, z2): 0.01 for z1 in (co, o, h) for z2 in (co, o, h)}
    parent1_length = float(p1.get_distance(3, 4))
    parent2_length = float(p2.get_distance(3, 4))

    saw_parent2_ads = False
    for seed in range(40):
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=p1.get_cell(), pbc=p1.get_pbc()),
            n_top=len(p1),
            blmin=blmin,
            minfrac=0.3,
            use_tags=True,
            split_core_tag=True,
            target_tags=None,
            system_type="gas_cluster_adsorbate",
            rng=np.random.default_rng(seed),
        )
        child = pairing.cross(p1, p2)
        if child is None:
            continue
        _assert_preserves_atom_identity(child, p1)
        # Alignment rotates the inherited fragment, so the internal bond
        # length identifies the parent rather than the world-frame vector.
        child_length = float(child.get_distance(3, 4))
        if abs(child_length - parent2_length) < 1e-6:
            assert abs(child_length - parent1_length) > 0.2
            saw_parent2_ads = True
            break
    assert saw_parent2_ads


def test_create_ga_pairing_cluster_adsorbate_mixes_all_moieties() -> None:
    from scgo.algorithms.ga_common import create_ga_pairing
    from scgo.system_types import AdsorbateDefinition

    p1, _p2 = _tagged_parents_with_distinct_adsorbates()
    comp = p1.get_chemical_symbols()
    ads = AdsorbateDefinition(
        core_symbols=["Co", "Co", "Co"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    pairing = create_ga_pairing(
        p1,
        len(p1),
        rng=np.random.default_rng(0),
        system_type="gas_cluster_adsorbate",
        composition=comp,
        adsorbate_definition=ads,
        exploratory_crossover_probability=0.0,
    )
    from scgo.symmetry.operators import FragmentThenStructuralPairing

    assert isinstance(pairing, FragmentThenStructuralPairing)
    structural = pairing.structural
    assert structural.use_tags is True
    assert structural.target_tags is None
    assert structural.split_core_tag is True


def test_max_feasible_both_parent_atoms_for_rigid_groups() -> None:
    assert _max_feasible_both_parent_atoms([]) == 0
    assert _max_feasible_both_parent_atoms([4, 1]) == 1
    assert _max_feasible_both_parent_atoms([1, 1, 1, 1, 1]) == 2
    assert _max_feasible_both_parent_atoms([3, 2, 2]) == 3


def _permissive_blmin(*zs: int) -> dict[tuple[int, int], float]:
    return {(z1, z2): 0.01 for z1 in zs for z2 in zs}


def test_split_core_tag_enables_ag4_o_pairing(rng: Generator) -> None:
    """Split core yields per-atom cut units and reliable Ag4+O pairing."""
    p1 = Atoms(
        symbols=["Ag", "Ag", "Ag", "Ag", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
            [1.3, 0.75, 4.0],
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
    )
    p2 = p1.copy()
    p2.positions += [0.12, 0.08, -0.05]
    p1.set_tags([0, 0, 0, 0, 1])
    p2.set_tags([0, 0, 0, 0, 1])
    blmin = _permissive_blmin(47, 8)
    slab = Atoms(cell=p1.get_cell(), pbc=False)

    rigid = CutAndSplicePairing(
        slab=slab,
        n_top=5,
        blmin=blmin,
        minfrac=0.4,
        use_tags=True,
        split_core_tag=False,
        system_type="gas_cluster_adsorbate",
        rng=rng,
    )
    assert len(rigid._group_centers_and_weights(p1)[0]) == 2

    successes = 0
    for seed in range(30):
        pairing = CutAndSplicePairing(
            slab=slab,
            n_top=5,
            blmin=blmin,
            minfrac=0.4,
            use_tags=True,
            split_core_tag=True,
            system_type="gas_cluster_adsorbate",
            rng=np.random.default_rng(seed),
        )
        if seed == 0:
            assert len(pairing._group_centers_and_weights(p1)[0]) == 5
        child = pairing.cross(p1, p2)
        if child is None:
            continue
        successes += 1
        _assert_preserves_atom_identity(child, p1)
    assert successes >= 15


def test_two_oh_fragments_can_mix_across_parents() -> None:
    """Two rigid OH moieties (tags 1 and 2) may come from different parents."""
    p1 = Atoms(
        symbols=["Ag", "Ag", "Ag", "Ag", "O", "H", "O", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
            [1.3, 0.75, 4.0],
            [1.3, 0.75, 4.96],
            [4.0, 0.75, 2.0],
            [4.0, 0.75, 2.96],
        ],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
    )
    p2 = Atoms(
        symbols=["Ag", "Ag", "Ag", "Ag", "O", "H", "O", "H"],
        positions=[
            [0.1, 0.0, 0.0],
            [2.55, 0.1, 0.0],
            [1.2, 2.3, 0.1],
            [1.4, 0.7, 2.2],
            [1.5, 0.9, 4.2],
            [2.9, 0.9, 4.2],
            [4.2, 0.8, 2.1],
            [5.6, 0.8, 2.1],
        ],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
    )
    p1.set_tags([0, 0, 0, 0, 1, 1, 2, 2])
    p2.set_tags([0, 0, 0, 0, 1, 1, 2, 2])
    p1_len = float(p1.get_distance(4, 5))
    blmin = _permissive_blmin(47, 8, 1)
    mixed = False
    for seed in range(40):
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=p1.get_cell(), pbc=False),
            n_top=8,
            blmin=blmin,
            minfrac=0.25,
            use_tags=True,
            split_core_tag=True,
            system_type="gas_cluster_adsorbate",
            rng=np.random.default_rng(seed),
        )
        child = pairing.cross(p1, p2)
        if child is None:
            continue
        _assert_preserves_atom_identity(child, p1)
        oh1 = float(child.get_distance(4, 5))
        oh2 = float(child.get_distance(6, 7))
        if (abs(oh1 - p1_len) < 1e-6) != (abs(oh2 - p1_len) < 1e-6):
            mixed = True
            break
    assert mixed


class _StubCreator:
    descriptor = "StubMutation"


def test_assert_offspring_integrity_rejects_dropped_atom() -> None:
    parent = Atoms("Au4", positions=np.zeros((4, 3)))
    child = Atoms("Au3", positions=np.zeros((3, 3)))
    with pytest.raises(SCGOValidationError, match="produced 3 atoms"):
        _assert_offspring_integrity(child, parent)


def test_assert_offspring_integrity_rejects_changed_stoichiometry() -> None:
    parent = Atoms("Au4", positions=np.zeros((4, 3)))
    child = Atoms("Au3Pt", positions=np.zeros((4, 3)))
    with pytest.raises(SCGOValidationError, match="stoichiometry"):
        _assert_offspring_integrity(child, parent)


def test_finalize_mutant_rejects_dropped_atom() -> None:
    parent = Atoms("Au4", positions=np.zeros((4, 3)))
    mutant = Atoms("Au3", positions=np.zeros((3, 3)))
    with pytest.raises(SCGOValidationError, match="atom count"):
        _finalize_mutant(_StubCreator(), parent, mutant, "mut")


def test_finalize_mutant_rejects_changed_stoichiometry() -> None:
    parent = Atoms("Au4", positions=np.zeros((4, 3)))
    mutant = Atoms("Au3Pt", positions=np.zeros((4, 3)))
    with pytest.raises(SCGOValidationError, match="stoichiometry"):
        _finalize_mutant(_StubCreator(), parent, mutant, "mut")


def _pt4_parent(seed: int) -> Atoms:
    rng = np.random.default_rng(seed)
    pos = rng.normal(scale=1.0, size=(4, 3))
    atoms = Atoms("Pt4", positions=pos)
    atoms.center(vacuum=4.0)
    atoms.set_cell([10.0, 10.0, 10.0])
    atoms.set_pbc(False)
    atoms.info["confid"] = f"p{seed}"
    return atoms


def _pt_blmin() -> dict[tuple[int, int], float]:
    return {(78, 78): 0.1}


def test_cross_caches_cell_and_cut_configs_once() -> None:
    p1, p2 = _pt4_parent(1), _pt4_parent(2)
    op = CutAndSplicePairing(
        slab=Atoms(),
        n_top=4,
        blmin=_pt_blmin(),
        system_type="gas_cluster",
        rng=np.random.default_rng(7),
    )
    with (
        patch.object(op, "generate_unit_cell", wraps=op.generate_unit_cell) as m_cell,
        patch.object(
            op, "_candidate_cut_configurations", wraps=op._candidate_cut_configurations
        ) as m_cuts,
    ):
        child = op.cross(p1, p2)
    assert child is not None
    assert len(child) == 4
    assert m_cell.call_count == 1
    assert m_cuts.call_count == 1


def test_cross_is_deterministic_with_caching() -> None:
    p1, p2 = _pt4_parent(3), _pt4_parent(4)
    op1 = CutAndSplicePairing(
        slab=Atoms(),
        n_top=4,
        blmin=_pt_blmin(),
        system_type="gas_cluster",
        rng=np.random.default_rng(11),
    )
    op2 = CutAndSplicePairing(
        slab=Atoms(),
        n_top=4,
        blmin=_pt_blmin(),
        system_type="gas_cluster",
        rng=np.random.default_rng(11),
    )
    c1 = op1.cross(p1, p2)
    c2 = op2.cross(p1, p2)
    assert c1 is not None and c2 is not None
    assert np.allclose(c1.get_positions(), c2.get_positions())


def _score_cut(
    prefer_unbalanced: bool,
    z1: list[float],
    z2: list[float],
    *,
    minfrac: float | None = None,
) -> Any:
    op = CutAndSplicePairing(
        Atoms(cell=[20, 20, 20]),
        n_top=len(z1),
        blmin={(78, 78): 0.5},
        system_type="gas_cluster",
        rng=np.random.default_rng(0),
        prefer_unbalanced=prefer_unbalanced,
        minfrac=minfrac,
    )

    def centers(zs: list[float]) -> np.ndarray:
        return np.array([[0.0, 0.0, z] for z in zs])

    return op._estimate_cut_balance(
        centers(z1),
        centers(z2),
        np.ones(len(z1)),
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
    )


def test_exploratory_pairing_prefers_unbalanced_cuts() -> None:
    even, uneven = ([-1.0, 1.0], [-1.0, 1.0]), ([1.0, 2.0], [-2.0, -1.0])
    assert _score_cut(False, *even) < _score_cut(False, *uneven)
    assert _score_cut(True, *uneven) < _score_cut(True, *even)


def test_unbalanced_preference_still_rejects_an_illegal_cut() -> None:
    # Legal but lopsided: parent 2 contributes only one atom.
    legal = ([1.0, 2.0, 3.0, 4.0], [-1.0, 1.0, 2.0, 3.0])
    # Parent 2 contributes nothing below the plane, so minfrac is missed.
    illegal = ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert _score_cut(True, *legal, minfrac=0.25) < _score_cut(
        True, *illegal, minfrac=0.25
    )


def test_stoichiometry_repair_drops_group_nearest_the_plane() -> None:
    far, near, other = (
        SimpleNamespace(distance=2.5),
        SimpleNamespace(distance=-0.2),
        SimpleNamespace(distance=1.1),
    )
    items = [far, near, other]
    assert _pop_closest_to_plane(items) is near
    assert items == [far, other]


def test_second_pass_jitters_the_aligned_cuts() -> None:
    atoms = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 2.2, 0.3], [1.2, 0.8, 2.1]],
        cell=[20, 20, 20],
        pbc=False,
    )
    atoms.center(vacuum=6.0)
    other = atoms.copy()
    op = CutAndSplicePairing(
        Atoms(cell=atoms.cell),
        n_top=4,
        blmin={(78, 78): 0.5},
        system_type="gas_cluster",
        rng=np.random.default_rng(1),
        fixed_cell_max_passes=2,
    )
    jitter_calls = {"n": 0}
    original = op._jittered_cut_configurations

    def _counting_jitter(*args: Any, **kwargs: Any) -> Any:
        jitter_calls["n"] += 1
        return original(*args, **kwargs)

    op._jittered_cut_configurations = _counting_jitter  # type: ignore[method-assign]
    op._get_pairing = lambda *args, **kwargs: None  # type: ignore[method-assign]
    assert op.cross(atoms, other) is None
    assert jitter_calls["n"] == 1


def test_parent_alignment_removes_a_rigid_offset() -> None:
    reference = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.2], [1.2, 2.3, 0.4]],
        cell=[20, 20, 20],
        pbc=False,
    )
    moving = reference.copy()
    angle = np.deg2rad(70.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    moving.positions[:] = moving.positions @ rotation.T + np.array([4.0, -2.0, 1.0])
    op = CutAndSplicePairing(
        Atoms(cell=reference.cell),
        n_top=3,
        blmin={(78, 78): 0.5},
        system_type="gas_cluster",
        rng=np.random.default_rng(2),
    )
    op._align_moving_to_reference(reference, moving)
    assert np.linalg.norm(moving.positions - reference.positions) < 1e-6


def test_pairing_use_tags_false_preserves_original_tags_and_filters_target_tags() -> (
    None
):
    """use_tags=False must keep parent tags (not 0..N-1) and filter target_tags."""
    p1 = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
        tags=[0, 0, 1, 1],
    )
    p2 = p1.copy()
    p2.positions += np.array(
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [-0.15, 0.0, 0.1], [0.8, -0.6, 0.5]]
    )
    op = CutAndSplicePairing(
        slab=Atoms(cell=p1.cell, pbc=False),
        n_top=4,
        blmin=_permissive_blmin(78),
        use_tags=False,
        target_tags=[0],
        system_type="gas_cluster",
        rng=np.random.default_rng(5),
    )
    child = op.cross(p1, p2)
    assert child is not None
    assert np.array_equal(child.get_tags(), [0, 0, 1, 1])
    # Non-target tag-1 internal vector comes from parent 0 even after centering.
    assert np.allclose(
        child.positions[3] - child.positions[2],
        p1.positions[3] - p1.positions[2],
        atol=1e-10,
    )


def test_pairing_surface_adsorbate_periodic_sheet_tag_zero_preserves_slab_coords() -> (
    None
):
    """Periodic-sheet tag 0 on surface_adsorbate keeps exact parent-0 coords in [0, L)."""
    from scgo.ase_ga_patches.cutandsplicepairing import Positions

    pos_obj = Positions(np.zeros((1, 3)), np.zeros(3), "C", 1.0, 0)
    assert not hasattr(pos_obj, "tag")
    assert not hasattr(pos_obj, "is_target_tag")

    cell = np.diag([10.0, 10.0, 20.0])
    pbc = [True, True, False]
    fixed_slab = Atoms(
        "C2", positions=[[1.0, 1.0, 2.0], [6.0, 6.0, 2.0]], cell=cell, pbc=pbc
    )
    fixed_slab.set_tags([0, 0])
    # Sheet x coords [0.05, 3.5, 7.35, 9.9] have cop_x = 5.20, so rigid find_mic
    # around cop would wrap x = 0.05 to 5.20 + 4.85 = 10.05 >= L.
    sheet_pos = np.array(
        [
            [0.05, 1.0, 5.0],
            [3.50, 4.0, 5.0],
            [7.35, 7.0, 5.0],
            [9.90, 9.0, 5.0],
        ],
        dtype=float,
    )
    p1_top = Atoms(
        "C4OH",
        positions=np.vstack(
            [
                sheet_pos,
                [[2.0, 2.0, 7.2], [7.5, 7.5, 7.4]],
            ]
        ),
        cell=cell,
        pbc=pbc,
        tags=[0, 0, 0, 0, 1, 2],
    )
    p2_top = p1_top.copy()
    p2_top.positions[4:] = np.array([[2.5, 7.0, 7.3], [8.0, 2.5, 7.6]])

    p1 = fixed_slab + p1_top
    p2 = fixed_slab + p2_top
    op = CutAndSplicePairing(
        slab=fixed_slab,
        n_top=len(p1_top),
        blmin=_permissive_blmin(1, 6, 8),
        use_tags=True,
        target_tags=[1, 2],
        system_type="surface_adsorbate",
        rng=np.random.default_rng(4),
    )
    child = op.cross(p1, p2)
    assert child is not None
    child_sheet = child.positions[len(fixed_slab) : len(fixed_slab) + 4]
    assert np.array_equal(child_sheet, sheet_pos)
    assert np.all((child_sheet[:, 0] >= 0.0) & (child_sheet[:, 0] < 10.0))


def test_pairing_unsorted_interleaved_tags_preserves_species_coordinates() -> None:
    """Unsorted tags (OHPtPt with [1, 1, 0, 0]) must not scramble O-H and Pt-Pt coords."""
    p1 = Atoms(
        "OHPt2",
        positions=[
            [1.3, 0.75, 4.0],  # O (tag 1)
            [1.3, 0.75, 4.96],  # H (tag 1) -> O-H = 0.96 A
            [0.0, 0.0, 0.0],  # Pt (tag 0)
            [2.6, 0.0, 0.0],  # Pt (tag 0) -> Pt-Pt = 2.60 A
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
        tags=[1, 1, 0, 0],
    )
    p2 = p1.copy()
    p2.positions[2:] += np.array([[0.15, 0.1, 0.0], [-0.15, 0.1, 0.0]])
    p2.positions[:2] += np.array([[0.1, 0.0, 0.1], [0.1, 0.0, 0.1]])

    op = CutAndSplicePairing(
        slab=Atoms(cell=p1.cell, pbc=False),
        n_top=4,
        blmin=_permissive_blmin(1, 8, 78),
        use_tags=True,
        split_core_tag=True,
        system_type="gas_cluster_adsorbate",
        rng=np.random.default_rng(3),
    )
    child = op.cross(p1, p2)
    assert child is not None
    assert child.get_chemical_symbols() == ["O", "H", "Pt", "Pt"]
    assert np.array_equal(child.get_tags(), [1, 1, 0, 0])
    # O-H bond length must stay ~0.96 A, never swapped with Pt-Pt (~2.6 A).
    assert child.get_distance(0, 1) == pytest.approx(0.96, abs=1e-6)
    assert child.get_distance(2, 3) > 2.0


def test_pairing_variable_cell_pbc_straddling_oh_preserves_internal_bond() -> None:
    """Variable-cell pairing of a PBC-straddling OH keeps its bond length and PBC."""
    p1 = Atoms(
        "Pt2OH",
        positions=[
            [3.0, 5.0, 5.0],
            [5.6, 5.0, 5.0],
            [9.8, 5.0, 5.0],  # O near x=L
            [0.76, 5.0, 5.0],  # H wrapped across x=0 (MIC O-H = 0.96 A)
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
        tags=[0, 0, 1, 1],
    )
    p2 = Atoms(
        "Pt2OH",
        positions=[
            [4.0, 5.0, 5.0],
            [6.6, 5.0, 5.0],
            [13.8, 5.0, 5.0],  # O near x=14
            [0.76, 5.0, 5.0],  # H wrapped across x=0 (MIC O-H = 0.96 A)
        ],
        cell=[14.0, 10.0, 10.0],
        pbc=True,
        tags=[0, 0, 1, 1],
    )
    assert p1.get_distance(2, 3, mic=True) == pytest.approx(0.96, abs=1e-6)
    assert p2.get_distance(2, 3, mic=True) == pytest.approx(0.96, abs=1e-6)

    op = CutAndSplicePairing(
        slab=Atoms(),
        n_top=4,
        blmin=_permissive_blmin(1, 8, 78),
        number_of_variable_cell_vectors=1,
        use_tags=True,
        split_core_tag=True,
        system_type="gas_cluster_adsorbate",
        rng=np.random.default_rng(7),
    )
    child = op.cross(p1, p2)
    assert child is not None
    assert all(child.get_pbc())
    assert child.get_distance(2, 3, mic=True) == pytest.approx(0.96, abs=1e-6)


def _blmin_for_atoms(atoms: Atoms, ratio: float = 0.7) -> dict[Any, float]:
    all_types = get_all_atom_types(atoms, range(len(atoms)))
    return closest_distances_generator(all_types, ratio_of_covalent_radii=ratio)


def _impossible_blmin(
    atoms: Atoms, floor: float = 50.0
) -> dict[tuple[int, int], float]:
    """Return a blmin floor that no rearrangement of ``atoms`` can satisfy."""
    numbers = [int(z) for z in sorted(set(atoms.get_atomic_numbers()))]
    return {(z1, z2): floor for z1 in numbers for z2 in numbers}


class TestCutAndSpliceRankedCandidates:
    def test_cut_and_splice_uses_bounded_ranked_candidates(
        self, au2pt2_atoms: Atoms
    ) -> None:
        atoms1 = au2pt2_atoms.copy()
        atoms2 = au2pt2_atoms.copy()
        atoms1.positions += np.array(
            [
                [0.08, 0.00, 0.00],
                [0.00, 0.08, 0.00],
                [0.00, 0.00, 0.08],
                [0.06, 0.04, 0.00],
            ]
        )
        atoms2.positions += np.array(
            [
                [0.00, 0.08, 0.00],
                [0.00, 0.00, 0.08],
                [0.08, 0.00, 0.00],
                [0.00, 0.04, 0.06],
            ]
        )

        pairing = CutAndSplicePairing(
            slab=Atoms(cell=atoms1.get_cell(), pbc=atoms1.get_pbc()),
            n_top=len(atoms1),
            blmin=_blmin_for_atoms(atoms1),
            rng=np.random.default_rng(14),
        )
        child = pairing.cross(atoms1, atoms2)

        assert child is not None
        assert pairing.last_attempt_count <= 12


class TestCutAndSpliceFixedCellBound:
    def test_hopeless_parents_return_none_quickly(self, au2pt2_atoms: Atoms) -> None:
        atoms1 = au2pt2_atoms.copy()
        atoms2 = au2pt2_atoms.copy()
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=atoms1.get_cell(), pbc=atoms1.get_pbc()),
            n_top=len(atoms1),
            blmin=_impossible_blmin(atoms1),
            rng=np.random.default_rng(3),
            fixed_cell_max_passes=3,
        )
        child = pairing.cross(atoms1, atoms2)
        assert child is None
        # 3 passes x at most 12 ranked cuts per pass.
        assert pairing.last_attempt_count <= 3 * 12
        assert pairing.last_attempt_count > 0

    def test_default_passes_are_small(self) -> None:
        pairing = CutAndSplicePairing(
            slab=Atoms(),
            n_top=4,
            blmin={(78, 78): 2.0},
            rng=np.random.default_rng(0),
        )
        assert pairing.fixed_cell_max_passes == 3
        assert pairing.variable_cell_max_passes == 3

    def test_jittered_configs_keep_normals_and_re_rank(
        self, au2pt2_atoms: Atoms
    ) -> None:
        atoms1 = au2pt2_atoms.copy()
        atoms2 = au2pt2_atoms.copy()
        atoms2.positions += 0.3
        cell = np.eye(3) * 20.0
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=cell, pbc=False),
            n_top=len(atoms1),
            blmin=_blmin_for_atoms(atoms1),
            rng=np.random.default_rng(11),
        )
        base = pairing._candidate_cut_configurations(atoms1, atoms2, cell)
        jittered = pairing._jittered_cut_configurations(base, atoms1, atoms2, cell)

        assert len(jittered) == len(base)

        def group_by_normal(configs: list[Any]) -> dict[tuple[Any, ...], list[Any]]:
            grouped: dict[tuple[Any, ...], list[Any]] = {}
            for score, point, normal in configs:
                key = tuple(np.round(normal, 10))
                grouped.setdefault(key, []).append((score, np.asarray(point).ravel()))
            return grouped

        base_by_normal = group_by_normal(base)
        jittered_by_normal = group_by_normal(jittered)
        assert set(base_by_normal) == set(jittered_by_normal)

        # Cut points are offset along their normals for at least some cuts,
        # and the re-ranked walk order stays ascending by balance score.
        some_moved = False
        for key, base_entries in base_by_normal.items():
            jitted_entries = jittered_by_normal[key]
            assert len(base_entries) == len(jitted_entries)
            base_pts = {tuple(np.round(p, 12)) for _, p in base_entries}
            jit_pts = {tuple(np.round(p, 12)) for _, p in jitted_entries}
            if not jit_pts.issubset(base_pts):
                some_moved = True
        assert some_moved
        scores = [score for score, _, _ in jittered]
        assert scores == sorted(scores)
        assert all(np.isfinite(part) for score in scores for part in score)


class TestCutAndSpliceVariableCellBound:
    def test_hopeless_parents_return_none_quickly(self, au2pt2_atoms: Atoms) -> None:
        atoms1 = au2pt2_atoms.copy()
        atoms2 = au2pt2_atoms.copy()
        atoms2.positions += 0.4
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=atoms1.get_cell(), pbc=atoms1.get_pbc()),
            n_top=len(atoms1),
            blmin=_impossible_blmin(atoms1),
            number_of_variable_cell_vectors=1,
            rng=np.random.default_rng(3),
        )
        child = pairing.cross(atoms1, atoms2)
        assert child is None
        # 3 passes x at most 12 ranked axis-aligned cuts per pass.
        assert pairing.last_attempt_count <= 3 * 12
        assert pairing.last_attempt_count > 0

    def test_ranked_cuts_still_return_a_child(self, au2pt2_atoms: Atoms) -> None:
        atoms1 = au2pt2_atoms.copy()
        atoms2 = au2pt2_atoms.copy()
        atoms2.positions += np.array([0.4, -0.2, 0.3])
        cell = np.diag([14.0, 12.0, 12.0])
        atoms2.set_cell(cell, scale_atoms=False)
        atoms1.set_cell(np.diag([12.0, 12.0, 12.0]), scale_atoms=False)
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=atoms1.get_cell(), pbc=False),
            n_top=len(atoms1),
            blmin=_blmin_for_atoms(atoms1, ratio=0.1),
            number_of_variable_cell_vectors=1,
            system_type="gas_cluster",
            rng=np.random.default_rng(1),
        )
        child = pairing.cross(atoms1, atoms2)
        assert child is not None
        assert sorted(child.get_chemical_symbols()) == sorted(
            atoms1.get_chemical_symbols()
        )
        assert pairing.last_attempt_count <= 3 * 12


def test_gather_skips_tag_zero_and_does_not_raise_with_fix_bond_lengths() -> None:
    atoms = Atoms(
        "CCCHH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [0.2, 0.9, 0.0],
            [0.2, 0.9, 0.96],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=[True, True, False],
        tags=[0, 0, 0, 1, 1],
    )
    atoms.set_constraint(FixBondLengths([(3, 4)]))
    before = atoms.get_positions().copy()

    gather_atoms_by_tag(atoms, skip_tag=0)

    assert np.allclose(atoms.positions[:3], before[:3])
    assert np.isclose(
        np.linalg.norm(atoms.positions[4] - atoms.positions[3]),
        np.linalg.norm(before[4] - before[3]),
        atol=1e-8,
    )


def test_gather_unwraps_finite_core_with_tag_zero() -> None:
    """surface_cluster tag 0 is a molecule: MIC gather unwraps it across PBC."""
    atoms = Atoms(
        "Pt2",
        positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
        tags=[0, 0],
    )
    gather_atoms_by_tag(atoms, skip_tag=periodic_sheet_tag_to_skip("surface_cluster"))
    assert float(np.linalg.norm(atoms.positions[1] - atoms.positions[0])) < 2.0


def test_periodic_sheet_tag_skipped_only_for_slab_search() -> None:
    assert periodic_sheet_tag_to_skip("surface_adsorbate") == 0
    assert periodic_sheet_tag_to_skip("surface") == 0
    assert periodic_sheet_tag_to_skip("surface_cluster") is None
    assert periodic_sheet_tag_to_skip("gas_cluster_adsorbate") is None


def test_gather_unwraps_tagged_fragment_across_pbc() -> None:
    atoms = Atoms(
        "OH",
        positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
        tags=[1, 1],
    )
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    gather_atoms_by_tag(atoms, skip_tag=0)
    assert float(np.linalg.norm(atoms.positions[1] - atoms.positions[0])) < 2.0


def test_gather_does_not_fold_fcc_surface_layer() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    top = slab[-4:]
    top.set_tags(np.zeros(len(top), dtype=int))
    before = top.get_positions().copy()
    gather_atoms_by_tag(top, skip_tag=0)
    assert np.allclose(top.get_positions(), before)


def test_surface_pairing_with_frozen_oh_does_not_raise() -> None:
    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    n_fixed = int(part.n_fixed)
    z_top = float(np.max(cfg.slab.positions[:, 2]))
    xy = np.mean(cfg.slab.positions[n_fixed:, :2], axis=0)
    dz = float(np.sqrt(0.96**2 - 0.6**2))
    oh = Atoms(
        "OH",
        positions=[
            [0.3, xy[1], z_top + 2.0],
            [0.3 - 0.6, xy[1], z_top + 2.0 + dz],
        ],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    combined = cfg.slab.copy() + oh
    tags = np.zeros(len(combined), dtype=int)
    tags[-2:] = 1
    combined.set_tags(tags)
    combined.set_constraint(FixBondLengths([(len(combined) - 2, len(combined) - 1)]))
    # Wrap H across the in-plane cell by an exact lattice vector so MIC O-H stays
    # 0.96 A while testing constraint-safe position updates after gather.
    combined.positions[-1] += np.asarray(combined.cell[0], dtype=float)
    assert combined.get_distance(
        len(combined) - 2, len(combined) - 1, mic=True
    ) == pytest.approx(0.96, abs=1e-6)
    parent1 = combined.copy()
    parent2 = combined.copy()
    # Displace parent2's adsorbate and top layer slightly so parents are distinct.
    parent2.positions[-2:] += np.array([0.4, 0.3, 0.1])
    parent1.info["confid"] = "p1"
    parent2.info["confid"] = "p2"
    n_top = len(combined) - n_fixed
    slab = combined[:n_fixed]
    top_z = list({int(z) for z in combined[n_fixed:].numbers})
    blmin = build_blmin_from_zs(get_all_atom_types(combined, top_z), ratio=0.7)
    op = CutAndSplicePairing(
        slab,
        n_top,
        blmin,
        system_type="surface_adsorbate",
        use_tags=True,
        split_core_tag=True,
        target_tags=[0, 1],
        rng=np.random.default_rng(0),
    )
    child = op.cross(parent1, parent2)
    assert child is not None
    assert len(child) == len(combined)
    assert child.get_distance(
        len(child) - 2, len(child) - 1, mic=True
    ) == pytest.approx(0.96, abs=1e-6)
