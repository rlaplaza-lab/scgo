from __future__ import annotations

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixBondLengths
from ase_ga.utilities import get_all_atom_types
from numpy.random import Generator

from scgo.ase_ga_patches._slab_clash import unwrap_ga_mobile_pbc
from scgo.ase_ga_patches.cutandsplicepairing import (
    CutAndSplicePairing,
    _max_feasible_both_parent_atoms,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    assert_offspring_integrity,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import make_n_doped_graphite_surface_config
from tests.helpers import blmin_for_atoms, build_pt111_slab, create_paired_rngs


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


def test_exploratory_cut_and_splice_returns_offspring(
    pt3_atoms: Atoms, rng: Generator
) -> None:
    n_top = len(pt3_atoms)
    blmin = blmin_for_atoms(pt3_atoms)
    slab = Atoms(cell=pt3_atoms.get_cell(), pbc=pt3_atoms.get_pbc())
    pairing = CutAndSplicePairing(
        slab,
        n_top,
        blmin,
        minfrac=0.3,
        exploratory_probability=0.5,
        exploratory_minfrac=0.15,
        system_type="gas_cluster",
        rng=rng,
    )
    p1 = pt3_atoms.copy()
    p2 = pt3_atoms.copy()
    p1.info["confid"] = "a"
    p2.info["confid"] = "b"
    child, _desc = pairing.get_new_individual([p1, p2])
    assert child is not None
    assert len(child) == n_top
    assert child.get_chemical_symbols() == pt3_atoms.get_chemical_symbols()


def test_exploratory_mode_falls_back_to_primary_only_on_failure() -> None:
    parent = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    child = parent.copy()
    child.positions[0, 0] += 0.4
    blmin = {(78, 78): 0.5}
    calls: list[bool] = []

    pairing = CutAndSplicePairing(
        Atoms(cell=[20.0, 20.0, 20.0]),
        n_top=2,
        blmin=blmin,
        minfrac=0.4,
        exploratory_probability=1.0,
        exploratory_minfrac=0.2,
        system_type="gas_cluster",
        rng=np.random.default_rng(0),
    )

    def _fake_cross_mode(
        _a1: Atoms,
        _a2: Atoms,
        _pf: Atoms,
        _cell: Any,
        *,
        minfrac: float | None,
        prefer_unbalanced: bool,
    ) -> Atoms | None:
        _ = minfrac
        calls.append(prefer_unbalanced)
        pairing.last_attempt_count += 4
        return None if prefer_unbalanced else child.copy()

    with patch.object(pairing, "_cross_mode", side_effect=_fake_cross_mode):
        indi, _desc = pairing.get_new_individual([parent, parent.copy()])
    assert indi is not None
    assert calls == [True, False]
    assert pairing.last_attempt_count == 8

    calls.clear()
    pairing.exploratory_probability = 0.0
    with patch.object(pairing, "_cross_mode", side_effect=_fake_cross_mode):
        indi, _desc = pairing.get_new_individual([parent, parent.copy()])
    assert indi is not None and len(indi) == len(parent)
    assert calls == [False]
    assert pairing.last_attempt_count == 4


def test_create_ga_pairing_returns_single_operator_when_explore_probability_zero(
    pt3_atoms: Atoms,
) -> None:
    from numpy.random import default_rng

    from scgo.algorithms.ga_operators import create_ga_pairing

    pairing = create_ga_pairing(
        pt3_atoms,
        len(pt3_atoms),
        default_rng(0),
        exploratory_crossover_probability=0.0,
    )
    from scgo.symmetry.operators import FragmentThenStructuralPairing

    assert isinstance(pairing, FragmentThenStructuralPairing)
    assert isinstance(pairing.structural, CutAndSplicePairing)
    assert pairing.structural.exploratory_probability == 0.0
    assert pairing.structural.exploratory_minfrac is None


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


@pytest.mark.parametrize(
    ("slab", "system_type"),
    [
        (Atoms(), "gas_cluster"),
        (
            Atoms("C", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True),
            "surface_cluster",
        ),
    ],
)
def test_cut_and_splice_uses_bounded_default_pairing_attempt_cap(
    slab: Atoms, system_type: Any, rng: Generator
) -> None:
    pairing = CutAndSplicePairing(
        slab=slab,
        n_top=5,
        blmin={(78, 78): 2.0},
        system_type=system_type,
        rng=rng,
    )
    assert pairing.max_pairing_attempts == 3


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


def test_max_feasible_both_parent_atoms_for_rigid_groups() -> None:
    assert _max_feasible_both_parent_atoms([]) == 0
    assert _max_feasible_both_parent_atoms([4, 1]) == 1
    assert _max_feasible_both_parent_atoms([1, 1, 1, 1, 1]) == 2
    assert _max_feasible_both_parent_atoms([3, 2, 2]) == 3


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
    blmin = blmin_for_atoms(p1, ratio=0.01)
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
    rigid_prep = rigid._build_cut_parent_cache(p1, p2)
    assert rigid_prep is not None and len(rigid_prep.weights) == 2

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
            split_prep = pairing._build_cut_parent_cache(p1, p2)
            assert split_prep is not None and len(split_prep.weights) == 5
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
    blmin = blmin_for_atoms(p1, ratio=0.01)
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


@pytest.mark.parametrize(
    ("child_formula", "match"),
    [
        ("Au3", "produced 3 atoms"),
        ("Au3Pt", "stoichiometry"),
    ],
)
def test_assert_offspring_integrity_rejects_invalid_child(
    child_formula: str, match: str
) -> None:
    parent = Atoms("Au4", positions=np.zeros((4, 3)))
    child = Atoms(child_formula, positions=np.zeros((len(Atoms(child_formula)), 3)))
    with pytest.raises(SCGOValidationError, match=match):
        assert_offspring_integrity(child, parent)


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


def test_cross_caches_cut_configs_once_and_is_deterministic() -> None:
    p1, p2 = _pt4_parent(1), _pt4_parent(2)
    op1 = CutAndSplicePairing(
        slab=Atoms(),
        n_top=4,
        blmin=_pt_blmin(),
        system_type="gas_cluster",
        rng=np.random.default_rng(7),
    )
    op2 = CutAndSplicePairing(
        slab=Atoms(),
        n_top=4,
        blmin=_pt_blmin(),
        system_type="gas_cluster",
        rng=np.random.default_rng(7),
    )
    with patch.object(
        op1, "_candidate_cut_configurations", wraps=op1._candidate_cut_configurations
    ) as m_cuts:
        c1 = op1.cross(p1, p2)
    c2 = op2.cross(p1, p2)
    assert c1 is not None and c2 is not None
    assert len(c1) == 4
    assert m_cuts.call_count == 1
    assert np.allclose(c1.get_positions(), c2.get_positions())


def _rank_pair(
    prefer_unbalanced: bool,
    cut_a: tuple[list[float], list[float]],
    cut_b: tuple[list[float], list[float]],
    *,
    minfrac: float | None = None,
) -> int:
    """Return 0 if ``cut_a`` ranks ahead of ``cut_b`` in ``_rank_cuts``, else 1."""
    n = len(cut_a[0])
    atoms = Atoms("Pt" * n, positions=np.column_stack([np.zeros((n, 2)), np.arange(n)]))
    op = CutAndSplicePairing(
        Atoms(cell=[20, 20, 20]),
        n_top=n,
        blmin={(78, 78): 0.5},
        system_type="gas_cluster",
        rng=np.random.default_rng(0),
        prefer_unbalanced=prefer_unbalanced,
        minfrac=minfrac,
    )
    prep = op._build_cut_parent_cache(atoms, atoms.copy())
    assert prep is not None
    normal = np.array([0.0, 0.0, 1.0])
    raw = [
        (
            np.asarray(cut_a[0], dtype=float),
            np.asarray(cut_a[1], dtype=float),
            np.array([0.0]),
            np.array([[0.0, 0.0, 0.0]]),
            normal,
        ),
        (
            np.asarray(cut_b[0], dtype=float),
            np.asarray(cut_b[1], dtype=float),
            np.array([0.0]),
            np.array([[1.0, 0.0, 0.0]]),
            normal,
        ),
    ]
    ranked = op._rank_cuts(raw, prep, prefer_unbalanced=prefer_unbalanced)
    return 0 if float(ranked[0][0][0]) < 0.5 else 1


def test_exploratory_pairing_prefers_unbalanced_cuts() -> None:
    even, uneven = ([-1.0, 1.0], [-1.0, 1.0]), ([1.0, 2.0], [-2.0, -1.0])
    assert _rank_pair(False, even, uneven) == 0
    assert _rank_pair(True, uneven, even) == 0


def test_unbalanced_preference_still_rejects_an_illegal_cut() -> None:
    # Legal but lopsided: parent 2 contributes only one atom.
    legal = ([1.0, 2.0, 3.0, 4.0], [-1.0, 1.0, 2.0, 3.0])
    # Parent 2 contributes nothing below the plane, so minfrac is missed.
    illegal = ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert _rank_pair(True, legal, illegal, minfrac=0.25) == 0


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
        max_pairing_attempts=2,
    )
    jitter_calls = {"n": 0}
    original = op._jittered_cut_configurations

    def _counting_jitter(*args: Any, **kwargs: Any) -> Any:
        jitter_calls["n"] += 1
        return original(*args, **kwargs)

    op._jittered_cut_configurations = _counting_jitter  # type: ignore[method-assign]
    op._evaluate_cut_positions = lambda *args, **kwargs: None  # type: ignore[method-assign]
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
        blmin=blmin_for_atoms(p1, ratio=0.01),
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
        blmin=blmin_for_atoms(p1, ratio=0.01),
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
        blmin=blmin_for_atoms(p1, ratio=0.01),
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


def test_pairing_pbc_straddling_oh_preserves_internal_bond() -> None:
    """Pairing of a PBC-straddling OH keeps its bond length and PBC."""
    p1 = Atoms(
        "Pt2OH",
        positions=[
            [3.0, 5.0, 5.0],
            [5.6, 5.0, 5.0],
            [13.8, 5.0, 5.0],  # O near x=L
            [0.76, 5.0, 5.0],  # H wrapped across x=0 (MIC O-H = 0.96 A)
        ],
        cell=[14.0, 10.0, 10.0],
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
        blmin=blmin_for_atoms(p1, ratio=0.01),
        use_tags=True,
        split_core_tag=True,
        system_type="gas_cluster_adsorbate",
        rng=np.random.default_rng(7),
    )
    child = op.cross(p1, p2)
    assert child is not None
    assert all(child.get_pbc())
    assert child.get_distance(2, 3, mic=True) == pytest.approx(0.96, abs=1e-6)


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
            blmin=blmin_for_atoms(atoms1),
            rng=np.random.default_rng(14),
        )
        child = pairing.cross(atoms1, atoms2)

        assert child is not None
        assert sorted(child.get_chemical_symbols()) == sorted(
            atoms1.get_chemical_symbols()
        )
        assert np.all(np.isfinite(child.get_positions()))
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
            max_pairing_attempts=3,
        )
        child = pairing.cross(atoms1, atoms2)
        assert child is None
        # 3 passes x at most 12 ranked cuts per pass.
        assert pairing.last_attempt_count <= 3 * 12
        assert pairing.last_attempt_count > 0

    def test_jittered_configs_keep_normals_and_offset_points(
        self, au2pt2_atoms: Atoms
    ) -> None:
        atoms1 = au2pt2_atoms.copy()
        atoms2 = au2pt2_atoms.copy()
        atoms2.positions += 0.3
        cell = np.eye(3) * 20.0
        pairing = CutAndSplicePairing(
            slab=Atoms(cell=cell, pbc=False),
            n_top=len(atoms1),
            blmin=blmin_for_atoms(atoms1),
            rng=np.random.default_rng(11),
        )
        prep = pairing._build_cut_parent_cache(atoms1, atoms2)
        assert prep is not None
        base = pairing._candidate_cut_configurations(
            atoms1, atoms2, prep, prefer_unbalanced=False
        )
        jittered = pairing._jittered_cut_configurations(
            base, prep, prefer_unbalanced=False
        )

        assert len(jittered) == len(base)

        def group_by_normal(
            configs: list[tuple[np.ndarray, np.ndarray]],
        ) -> dict[tuple[Any, ...], list[np.ndarray]]:
            grouped: dict[tuple[Any, ...], list[np.ndarray]] = {}
            for point, normal in configs:
                key = tuple(np.round(normal, 10))
                grouped.setdefault(key, []).append(np.asarray(point).ravel())
            return grouped

        base_by_normal = group_by_normal(base)
        jittered_by_normal = group_by_normal(jittered)
        assert set(base_by_normal) == set(jittered_by_normal)

        some_moved = False
        for key, base_pts_list in base_by_normal.items():
            jit_pts_list = jittered_by_normal[key]
            assert len(base_pts_list) == len(jit_pts_list)
            base_pts = {tuple(np.round(p, 12)) for p in base_pts_list}
            jit_pts = {tuple(np.round(p, 12)) for p in jit_pts_list}
            if not jit_pts.issubset(base_pts):
                some_moved = True
        assert some_moved
        assert all(
            np.all(np.isfinite(pt)) and np.all(np.isfinite(nrm)) for pt, nrm in jittered
        )


def test_gather_skips_tag_zero_and_does_not_raise_with_fix_bond_lengths() -> None:
    atoms = Atoms(
        "CCCHH",
        positions=[
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [0.2, 0.9, 0.0],
            [11.4, 0.9, 0.0],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=[True, True, False],
        tags=[0, 0, 0, 1, 1],
    )
    atoms.set_constraint(FixBondLengths([(3, 4)]))
    before = atoms.get_positions().copy()

    unwrap_ga_mobile_pbc(
        atoms, "surface_adsorbate", gather_tags=True, unwrap_cluster=False
    )

    assert np.allclose(atoms.positions[:3], before[:3])
    assert not np.allclose(atoms.positions[4], before[4])
    assert np.isclose(
        np.linalg.norm(atoms.positions[4] - atoms.positions[3]),
        0.8,
        atol=1e-8,
    )


def test_gather_unwraps_finite_core_with_tag_zero() -> None:
    """surface_cluster tag 0 is unwrapped via MST connectivity without star-folding wide cores."""
    atoms = Atoms(
        "Pt2",
        positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
        tags=[0, 0],
    )
    unwrap_ga_mobile_pbc(atoms, "surface_cluster", unwrap_cluster=True)
    assert float(np.linalg.norm(atoms.positions[1] - atoms.positions[0])) < 2.0

    # A wide finite tag==0 core spanning > L/2 must NOT be star-folded across PBC.
    wide_chain = Atoms(
        "Pt4",
        positions=[[0.5, 5.0, 5.0], [2.8, 5.0, 5.0], [5.1, 5.0, 5.0], [7.4, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
        tags=[0, 0, 0, 0],
    )
    before = wide_chain.get_positions().copy()
    unwrap_ga_mobile_pbc(wide_chain, "surface_cluster", unwrap_cluster=True)
    np.testing.assert_allclose(
        wide_chain.positions - wide_chain.positions[0],
        before - before[0],
        atol=1e-8,
    )


def test_gather_unwraps_tagged_fragment_across_pbc() -> None:
    atoms = Atoms(
        "OH",
        positions=[[0.2, 0.0, 0.0], [9.8, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
        tags=[1, 1],
    )
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    unwrap_ga_mobile_pbc(
        atoms, "surface_adsorbate", gather_tags=True, unwrap_cluster=False
    )
    assert float(np.linalg.norm(atoms.positions[1] - atoms.positions[0])) < 2.0


def test_gather_does_not_fold_fcc_surface_layer() -> None:
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=8.0, pbc=[True, True, False])
    top = slab[-4:]
    top.set_tags(np.zeros(len(top), dtype=int))
    before = top.get_positions().copy()
    unwrap_ga_mobile_pbc(top, "surface", gather_tags=True, unwrap_cluster=False)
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


def test_cut_and_splice_frozen_core_target_tags_keeps_parent_frame() -> None:
    """When target_tags is set (frozen core), pairing must not rotate parent2 out of frame."""
    core_pos = np.array([[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]])
    p1, p2 = (
        Atoms(
            "Pt3OHOH",
            positions=np.vstack(
                [
                    core_pos,
                    [[0, 0, s * 2.2], [0, 0, s * 3.17]],
                    [[2.6, 0, s * 2.2], [2.6, 0, s * 3.17]],
                ]
            ),
            cell=[18, 18, 18],
            tags=[0, 0, 0, 1, 1, 2, 2],
        )
        for s in (1.0, -1.0)
    )
    op = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=False),
        n_top=len(p1),
        blmin=build_blmin_from_zs([1, 8, 78], ratio=0.7),
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1, 2],
        max_pairing_attempts=3,
        rng=np.random.default_rng(0),
    )

    def _forbid(*_a: Any, **_k: Any) -> None:
        raise AssertionError("target_tags pairing must keep shared parent frame")

    op._align_moving_to_reference = _forbid  # type: ignore[method-assign]
    op._random_relative_rotation = _forbid  # type: ignore[method-assign]
    child = op.cross(p1, p2)
    assert child is not None
    np.testing.assert_allclose(
        child.positions[:3] - child.positions[:3].mean(axis=0),
        core_pos - core_pos.mean(axis=0),
        atol=1e-8,
    )


def test_cut_and_splice_single_rigid_target_moiety_never_clones_parent0() -> None:
    """With 1 rigid target moiety, fixed_groups+target_tags takes parent1's moiety; bare single moiety returns None."""
    core_pos = np.array([[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]])
    p1 = Atoms(
        "Pt3OH",
        positions=np.vstack([core_pos, [[0.0, 0.0, 2.2], [0.0, 0.0, 3.17]]]),
        cell=[18, 18, 18],
        tags=[0, 0, 0, 1, 1],
    )
    p2 = Atoms(
        "Pt3OH",
        positions=np.vstack([core_pos, [[2.6, 0.0, -2.2], [2.6, 0.0, -3.17]]]),
        cell=[18, 18, 18],
        tags=[0, 0, 0, 1, 1],
    )
    blmin = build_blmin_from_zs([1, 8, 78], ratio=0.7)
    op = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=False),
        n_top=len(p1),
        blmin=blmin,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1],
        rng=np.random.default_rng(0),
    )
    child = op.cross(p1, p2)
    assert child is not None
    # Child must inherit parent1's OH (shifted along -z), never clone parent0.
    oh_rel_child = child.positions[3] - child.positions[:3].mean(axis=0)
    oh_rel_p2 = p2.positions[3] - p2.positions[:3].mean(axis=0)
    np.testing.assert_allclose(oh_rel_child, oh_rel_p2, atol=1e-6)

    # Without fixed_groups, crossing a single rigid moiety cannot mix two parents -> None.
    oh1 = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.96]], cell=[12] * 3, tags=[1, 1])
    oh2 = Atoms("OH", positions=[[3, 0, 0], [3, 0, 0.96]], cell=[12] * 3, tags=[1, 1])
    op_bare = CutAndSplicePairing(
        Atoms(cell=oh1.cell, pbc=False),
        n_top=2,
        blmin=blmin_for_atoms(oh1),
        system_type="gas_cluster",
        use_tags=True,
        rng=np.random.default_rng(0),
    )
    assert op_bare.cross(oh1, oh2) is None


def test_cut_and_splice_empty_blmin_target_tags_validation_and_wide_group_cache() -> (
    None
):
    """Empty blmin short-circuits clash, target_tags checks parent tags, wide groups stay unfolded."""
    p1 = Atoms(
        "Pt4",
        positions=[[0.5, 5.0, 5.0], [2.8, 5.0, 5.0], [5.1, 5.0, 5.0], [7.4, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
        tags=[0, 0, 0, 0],
    )
    p2 = p1.copy()
    p2.set_tags([0, 0, 1, 1])

    # target_tags with use_tags=False still validates parent tag equality.
    op_tags = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=p1.pbc),
        n_top=4,
        blmin={},
        system_type="gas_cluster",
        use_tags=False,
        target_tags=[0],
        rng=np.random.default_rng(0),
    )
    with pytest.raises(SCGOValidationError, match="different tags"):
        op_tags.cross(p1, p2)

    # All remaining CutAndSplicePairing.cross input guards raise SCGOValidationError.
    p_short = p1[:3].copy()
    with pytest.raises(SCGOValidationError, match="Wrong size of structure"):
        op_tags.cross(p_short, p_short.copy())
    with pytest.raises(SCGOValidationError, match="do not have the same length"):
        op_tags.cross(p1, p_short)
    p_stoich = p1.copy()
    p_stoich.set_chemical_symbols(["Au", "Pt", "Pt", "Pt"])
    with pytest.raises(SCGOValidationError, match="different stoichiometry"):
        op_tags.cross(p1, p_stoich)
    p_cell = p1.copy()
    p_cell.set_cell(np.asarray(p1.cell) * 1.2, scale_atoms=False)
    with pytest.raises(SCGOValidationError, match="Parent cells are not the same"):
        op_tags.cross(p1, p_cell)

    # Empty blmin short-circuits _positions_clash -> False.
    assert (
        op_tags._positions_clash(
            p1.get_atomic_numbers(),
            np.zeros((4, 3)),
            p1.get_pbc(),
            np.asarray(p1.get_cell(), dtype=float),
        )
        is False
    )

    # _split_tag_zero is False when target_tags excludes 0 on non-sheet systems.
    op_frozen_core = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=p1.pbc),
        n_top=4,
        blmin={(78, 78): 1.5},
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        split_core_tag=True,
        target_tags=[1],
        rng=np.random.default_rng(0),
    )
    assert op_frozen_core._split_tag_zero() is False

    # _build_cut_parent_cache does not MIC-fold a wide unwrapped rigid group (> L/2).
    wide = Atoms(
        "Pt4OH",
        positions=[
            [0.5, 5.0, 5.0],
            [2.8, 5.0, 5.0],
            [5.1, 5.0, 5.0],
            [7.4, 5.0, 5.0],
            [2.0, 5.0, 7.5],
            [2.0, 5.0, 8.46],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
        tags=[0, 0, 0, 0, 1, 1],
    )
    op_wide = CutAndSplicePairing(
        Atoms(cell=wide.cell, pbc=wide.pbc),
        n_top=len(wide),
        blmin=build_blmin_from_zs([1, 8, 78], ratio=0.5),
        system_type="surface_cluster_adsorbate",
        use_tags=True,
        split_core_tag=False,
        rng=np.random.default_rng(0),
    )
    prep = op_wide._build_cut_parent_cache(wide.copy(), wide.copy())
    assert prep is not None
    # Group 0 is the 4-atom wide core (span 6.9 A > L/2=5 A); rel_vecs must keep full span!
    span_x = float(np.ptp(prep.rel_vecs1[0][:, 0]))
    assert span_x == pytest.approx(6.9, abs=1e-6)


def test_chamfer_alignment_is_index_invariant_and_crossover_connects_alloy() -> None:
    """Chamfer alignment handles permuted atom indices; crossover docks & connects Au4Pt9."""
    from scipy.spatial.distance import cdist

    from scgo.initialization import create_initial_cluster
    from scgo.system_types import StructureValidationPolicy, validate_minimum_structure

    ref = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.2], [1.2, 2.3, 0.4], [1.1, 0.8, 2.2]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    angle = np.deg2rad(65.0)
    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    perm = [2, 0, 3, 1]
    moving = Atoms(
        "Pt4",
        positions=ref.positions[perm] @ rot.T + np.array([3.0, -2.0, 1.5]),
        cell=ref.cell,
        pbc=False,
    )
    op = CutAndSplicePairing(
        Atoms(cell=ref.cell),
        n_top=4,
        blmin={(78, 78): 0.5},
        rng=np.random.default_rng(0),
    )
    op._align_moving_to_reference(ref, moving)
    assert float(np.max(np.min(cdist(moving.positions, ref.positions), axis=1))) < 1e-6

    comp = ["Au"] * 4 + ["Pt"] * 9
    p1 = create_initial_cluster(
        comp, rng=np.random.default_rng(11), mode="template", vacuum=10.0
    )
    p2 = create_initial_cluster(
        comp, rng=np.random.default_rng(22), mode="random_spherical", vacuum=10.0
    )
    blmin = blmin_for_atoms(p1)
    for seed in range(5):
        cs = CutAndSplicePairing(
            Atoms(cell=p1.cell, pbc=False),
            n_top=len(comp),
            blmin=blmin,
            system_type="gas_cluster",
            rng=np.random.default_rng(seed),
        )
        child = cs.cross(p1, p2)
        assert child is not None
        assert cs.last_attempt_count <= 3
        validate_minimum_structure(
            child, system_type="gas_cluster", validation=StructureValidationPolicy()
        )


def test_evaluate_cut_positions_does_not_duplicate_cut_straddling_ligand() -> None:
    """An overlapping ligand group straddling the cut plane must not enter used twice."""
    p1 = Atoms(
        "Pt2OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.02, 0.0, 2.0],
            [0.02, 0.0, 2.97],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    # Add a second OH ligand far away on the negative side in p1 and positive side in p2.
    p1 += Atoms("OH", positions=[[-3.0, 0.0, 2.0], [-3.0, 0.0, 2.97]])
    p1.set_tags([0, 0, 1, 1, 2, 2])
    p2 = p1.copy()
    p2.positions[2:4, 0] = -0.02  # same ligand group 1 straddles x=0
    p2.positions[4:6, 0] = 3.0  # ligand group 2 sits on +x in p2 (both sides excluded!)

    op = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=False),
        n_top=len(p1),
        blmin={
            (78, 78): 1.5,
            (8, 8): 1.0,
            (1, 1): 0.5,
            (8, 1): 0.6,
            (78, 8): 1.2,
            (78, 1): 1.0,
        },
        use_tags=True,
        system_type="gas_cluster_adsorbate",
        rng=np.random.default_rng(0),
    )
    prep = op._build_cut_parent_cache(p1, p2)
    assert prep is not None
    newpos = op._evaluate_cut_positions(prep, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert newpos is not None
    # The two O atoms (indices 2 and 4) must not be stacked on top of each other near x=0.
    assert float(np.linalg.norm(newpos[2] - newpos[4])) > 2.0


def test_evaluate_cut_positions_prevents_backfill_cross_index_and_h_first_duplication() -> (
    None
):
    """Backfill, cross-index overlap, and H-first moieties must not duplicate sites."""
    blmin = {
        (78, 78): 1.5,
        (8, 8): 1.0,
        (1, 1): 0.45,
        (8, 1): 0.6,
        (78, 8): 1.2,
        (78, 1): 1.0,
    }
    # Case 1: Backfill duplicate (ligand 1 sits at +0.05 in BOTH parents; ligand 2 rejected).
    p1 = Atoms(
        "Pt2HOHO",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.05, 0.0, 2.97],
            [0.05, 0.0, 2.0],
            [-3.0, 0.0, 2.97],
            [-3.0, 0.0, 2.0],
        ],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    p1.set_tags([0, 0, 1, 1, 2, 2])
    p2 = p1.copy()
    p2.positions[4:6, 0] = 3.0  # ligand 2 excluded in both parents

    op = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=False),
        n_top=len(p1),
        blmin=blmin,
        use_tags=True,
        system_type="gas_cluster_adsorbate",
        rng=np.random.default_rng(0),
    )
    prep = op._build_cut_parent_cache(p1, p2)
    assert prep is not None
    newpos = op._evaluate_cut_positions(prep, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert newpos is not None
    assert float(np.linalg.norm(newpos[3] - newpos[5])) > 2.0

    # Case 2: Cross-index overlap with H-first OH (g0 in p1 at +0.35, g1 in p2 at -0.35 -> sep 0.7 < O-O 1.0).
    p1_swap = p1.copy()
    p1_swap.positions[2:4, 0] = 0.35
    p1_swap.positions[4:6, 0] = -3.0
    p2_swap = p1.copy()
    p2_swap.positions[2:4, 0] = 3.0
    p2_swap.positions[4:6, 0] = -0.35
    prep_swap = op._build_cut_parent_cache(p1_swap, p2_swap)
    assert prep_swap is not None
    newpos_swap = op._evaluate_cut_positions(
        prep_swap, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    )
    assert newpos_swap is not None
    assert float(np.linalg.norm(newpos_swap[3] - newpos_swap[5])) > 2.0


def test_groups_spatially_overlap_uses_atom_pairs_not_centroid_for_multi_atom_ligand() -> (
    None
):
    """CO next to Pt with centroid distance < blmin(Pt, Pt) is accepted if all atom pairs clear blmin."""
    blmin = {
        (78, 78): 2.2,
        (78, 6): 1.5,
        (78, 8): 1.5,
        (6, 6): 1.0,
        (6, 8): 0.9,
        (8, 8): 1.0,
    }
    # Pt at origin; CO centroid at (1.6, 0, 0) => centroid dist = 1.6 < blmin(Pt, Pt) = 2.2,
    # while dist(Pt, C) = dist(Pt, O) = hypot(1.6, 0.6) ≈ 1.71 > blmin(Pt, C/O) = 1.5.
    p1 = Atoms(
        "Pt2CO",
        positions=[
            [0.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
            [1.6, 0.6, 0.0],
            [1.6, -0.6, 0.0],
        ],
        cell=[14.0, 14.0, 14.0],
        pbc=False,
    )
    p1.set_tags([0, 0, 1, 1])
    p2 = p1.copy()
    p2.positions[2:4, 0] = 1.2  # hypot(1.2, 0.6) ≈ 1.34 < blmin(Pt, C) = 1.5

    op = CutAndSplicePairing(
        Atoms(cell=p1.cell, pbc=False),
        n_top=len(p1),
        blmin=blmin,
        use_tags=True,
        split_core_tag=True,
        system_type="gas_cluster_adsorbate",
        rng=np.random.default_rng(0),
    )
    prep = op._build_cut_parent_cache(p1, p2)
    assert prep is not None
    g_pt = next(
        i for i, (_k, idxs, _t) in enumerate(prep.target_groups) if list(idxs) == [0]
    )
    g_co = next(
        i for i, (_k, idxs, _t) in enumerate(prep.target_groups) if list(idxs) == [2, 3]
    )
    assert (
        float(np.linalg.norm(prep.centers1[g_pt] - prep.centers1[g_co]))
        < blmin[(78, 78)]
    )
    assert op._groups_spatially_overlap(prep, 0, g_pt, 0, g_co) is False
    assert op._groups_spatially_overlap(prep, 0, g_pt, 1, g_co) is True
