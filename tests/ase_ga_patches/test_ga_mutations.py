from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixBondLengths
from ase.data import atomic_numbers
from ase.geometry import find_mic
from ase_ga.utilities import atoms_too_close
from numpy.random import Generator, default_rng

from scgo.algorithms.ga_operators import (
    create_mutation_operators,
    draw_successful_mutation,
)
from scgo.algorithms.geneticalgorithm_go_torchsim import _eligible_mutation_operator
from scgo.ase_ga_patches.mutations import (
    AnisotropicRattleMutation,
    BreathingMutation,
    FlatteningMutation,
    InPlaneRotateMutation,
    InPlaneSlideMutation,
    MirrorMutation,
    PermutationMutation,
    RattleMutation,
    RotationalMutation,
    ShellSwapMutation,
)
from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _rescue_best_candidate,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _analytical_axis_clearance_shift,
    _pin_subset_contact_atom,
    _reconnect_positions,
    is_blmin_projectable,
    mobile_is_connected,
    preserves_mobile_connectivity,
    split_slab_and_mobile,
)
from scgo.ase_ga_patches.mutations._projection import project_steric_and_connectivity
from scgo.cluster_adsorbate import reposition as reposition_mod
from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.initialization.geometry_helpers import validate_cluster_structure
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import set_tags
from scgo.system_types import AdsorbateDefinition
from tests.helpers import blmin_for_atoms, build_pt111_slab, pt4_td_atoms

PERMISSIVE_BLMIN = {(z1, z2): 0.5 for z1 in (1, 8, 78, 79) for z2 in (1, 8, 78, 79)}


def _tagged_core_adsorbate() -> Atoms:
    """Core (tag 0) plus a frozen four-atom adsorbate (tag 1)."""
    atoms = Atoms(
        symbols=["Pt", "Pt", "Pt", "Pt", "O", "H", "O", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.12],
            [1.3, 0.75, 4.30],
            [2.3, 0.75, 4.60],
            [1.3, 1.75, 4.60],
            [1.3, 0.75, 5.30],
        ],
    )
    atoms.set_tags([0, 0, 0, 0, 1, 1, 1, 1])
    atoms.center(vacuum=8.0)
    return atoms


def test_permutation_mutation_returns_none_when_single_species(
    pt3_atoms: Atoms, rng: Generator
) -> None:
    mut = PermutationMutation(
        n_top=3, probability=0.5, system_type="gas_cluster", rng=rng
    )
    assert mut.mutate(pt3_atoms.copy()) is None


def test_breathing_mutation_succeeds_on_loose_pt3(
    pt3_atoms: Atoms, rng: Generator
) -> None:
    blmin = blmin_for_atoms(pt3_atoms)
    mut = BreathingMutation(
        blmin,
        3,
        scale_min=0.94,
        scale_max=1.06,
        test_dist_to_slab=False,
        system_type="gas_cluster",
        rng=rng,
        max_inner_attempts=3000,
    )
    out = mut.mutate(pt3_atoms.copy())
    assert out is not None, "Mutation must return a result"
    assert len(out) == len(pt3_atoms), "Atom count must be preserved"
    assert out.get_chemical_symbols() == pt3_atoms.get_chemical_symbols()

    displacement = np.linalg.norm(out.get_positions() - pt3_atoms.get_positions())
    assert displacement > 1e-6, f"Mutation must displace atoms, got {displacement}"
    assert mut.last_attempt_count <= 5, "Should complete within max attempts"


def test_shell_swap_mutation_moves_minority_species_outward(rng: Generator) -> None:
    atoms = Atoms(
        ["Au", "Pt", "Pt", "Pt"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.3, 0.0, 0.0],
            [-2.3, 0.0, 0.0],
            [0.0, 2.3, 0.0],
        ],
    )
    atoms.center(vacuum=8.0)
    blmin = {(78, 78): 0.1, (78, 79): 0.1, (79, 79): 0.1}

    def mean_species_radius(atoms_obj: Atoms, symbol: str) -> float:
        positions = atoms_obj.get_positions()
        center = np.mean(positions, axis=0)
        radii = np.linalg.norm(positions - center, axis=1)
        indices = [
            idx
            for idx, sym in enumerate(atoms_obj.get_chemical_symbols())
            if sym == symbol
        ]
        return float(np.mean(radii[indices]))

    mut = ShellSwapMutation(
        len(atoms),
        blmin=blmin,
        test_dist_to_slab=False,
        system_type="gas_cluster",
        rng=rng,
    )
    out = mut.mutate(atoms.copy())

    assert out is not None
    assert mean_species_radius(out, "Au") > mean_species_radius(atoms, "Au")


def test_anisotropic_rattle_mutation_runs_on_small_cluster(
    pt3_atoms: Atoms, rng: Generator
) -> None:
    blmin = {(78, 78): 0.5}
    mut = AnisotropicRattleMutation(
        blmin=blmin,
        n_top=3,
        in_plane_strength=0.2,
        normal_strength=0.05,
        rattle_prop=1.0,
        test_dist_to_slab=False,
        system_type="gas_cluster",
        rng=rng,
    )
    mutated = mut.mutate(pt3_atoms.copy())
    assert mutated is not None, "Mutation must return a result"
    assert len(mutated) == len(pt3_atoms), "Atom count must be preserved"
    assert mutated.get_chemical_symbols() == pt3_atoms.get_chemical_symbols()
    assert np.all(np.isfinite(mutated.get_positions()))
    dists = mutated.get_all_distances()
    assert float(np.min(dists[dists > 0])) >= 0.5

    displacement = np.linalg.norm(mutated.get_positions() - pt3_atoms.get_positions())
    assert displacement > 1e-6, f"Mutation must displace atoms, got {displacement}"


@pytest.mark.parametrize("op_kind", ["breathing", "flattening"])
def test_target_tags_gates_breathing_and_flattening(
    op_kind: str, rng: Generator
) -> None:
    """``target_tags`` gates which atoms breathing/flattening distort."""
    atoms = _tagged_core_adsorbate()
    slices = {0: slice(0, 4), 1: slice(4, 8)}

    for target, frozen in ((0, 1), (1, 0)):
        mut = (
            BreathingMutation(
                PERMISSIVE_BLMIN,
                len(atoms),
                scale_min=0.94,
                scale_max=1.06,
                test_dist_to_slab=False,
                target_tags=[target],
                system_type="gas_cluster_adsorbate",
                rng=rng,
            )
            if op_kind == "breathing"
            else FlatteningMutation(
                PERMISSIVE_BLMIN,
                len(atoms),
                test_dist_to_slab=False,
                target_tags=[target],
                system_type="gas_cluster_adsorbate",
                rng=rng,
            )
        )
        out = mut.mutate(atoms.copy())
        assert out is not None
        disp = out.get_positions() - atoms.get_positions()
        assert np.allclose(
            disp[slices[frozen]] - disp[slices[frozen]][0], 0.0, atol=1e-10
        )
        assert not np.allclose(
            disp[slices[target]] - disp[slices[target]][0], 0.0, atol=1e-6
        )


def _fail_until_call(n_calls: int) -> Any:
    """Report "too close" for every attempt but the ``n_calls``-th one."""

    def fake_atoms_too_close(*_args: Any, **_kwargs: Any) -> bool:
        fake_atoms_too_close.calls += 1  # type: ignore[attr-defined]
        return fake_atoms_too_close.calls < n_calls  # type: ignore[attr-defined]

    fake_atoms_too_close.calls = 0  # type: ignore[attr-defined]
    return fake_atoms_too_close


@pytest.mark.parametrize("cls", [RattleMutation, AnisotropicRattleMutation])
def test_rattle_variants_accept_later_try_and_return_none_when_exhausted(
    cls: type, monkeypatch: pytest.MonkeyPatch, pt3_atoms: Atoms, rng: Generator
) -> None:
    """Rattle variants keep retrying through half-strength tier and return None if exhausted."""
    checker = _fail_until_call(10)
    monkeypatch.setattr(_MutationContext, "self_clashes_pos", checker)
    mut = cls(
        {(78, 78): 0.5}, 3, test_dist_to_slab=False, system_type="gas_cluster", rng=rng
    )
    out = mut.mutate(pt3_atoms.copy())
    assert out is not None and len(out) == len(pt3_atoms)
    assert mut.last_attempt_count == 10 and checker.calls == 10

    monkeypatch.setattr(_MutationContext, "self_clashes_pos", lambda *a, **k: True)
    assert mut.mutate(pt3_atoms.copy()) is None
    assert mut.last_attempt_count == 16


def test_permutation_retries_until_final_pair_and_returns_none_when_exhausted(
    monkeypatch: pytest.MonkeyPatch, au2pt2_atoms: Atoms, rng: Generator
) -> None:
    """Incremental application keeps trying candidate pairs after clashes."""
    # 4 cross-element pairs in Au2Pt2; each failing pair checks clash before and
    # after local relief (2 calls/pair), so call 7 is the 4th (final) pair.
    checker = _fail_until_call(7)
    monkeypatch.setattr(_MutationContext, "self_clashes_pos", checker)
    mut = PermutationMutation(
        n_top=4,
        probability=0.5,
        test_dist_to_slab=False,
        blmin=PERMISSIVE_BLMIN,
        system_type="gas_cluster",
        rng=rng,
    )
    out = mut.mutate(au2pt2_atoms.copy())
    assert out is not None and len(out) == len(au2pt2_atoms) and checker.calls == 7

    monkeypatch.setattr(_MutationContext, "self_clashes_pos", lambda *a, **k: True)
    assert mut.mutate(au2pt2_atoms.copy()) is None


_ALL_OPERATOR_NAMES = [
    "anisotropic_rattle",
    "breathing",
    "flattening",
    "in_plane_rotate",
    "in_plane_slide",
    "mirror",
    "permutation",
    "rattle",
    "rotational",
    "shell_swap",
]


def _make_operator(name: str, n_top: int | None, rng: Generator) -> Any:
    blmin = PERMISSIVE_BLMIN
    system_type: Literal["gas_cluster"] = "gas_cluster"
    if name == "anisotropic_rattle":
        return AnisotropicRattleMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "breathing":
        return BreathingMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "flattening":
        return FlatteningMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "in_plane_rotate":
        return InPlaneRotateMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "in_plane_slide":
        return InPlaneSlideMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "mirror":
        return MirrorMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "permutation":
        return PermutationMutation(n_top, blmin=blmin, system_type=system_type, rng=rng)
    if name == "rattle":
        return RattleMutation(blmin, n_top, system_type=system_type, rng=rng)
    if name == "rotational":
        return RotationalMutation(blmin, n_top=n_top, system_type=system_type, rng=rng)
    if name == "shell_swap":
        return ShellSwapMutation(n_top, blmin=blmin, system_type=system_type, rng=rng)
    raise AssertionError(f"unknown operator {name}")


@pytest.mark.parametrize("name", _ALL_OPERATOR_NAMES)
def test_operators_never_duplicate_atoms_with_zero_n_top(
    name: str, au2pt2_atoms: Atoms, rng: Generator
) -> None:
    """``n_top=0`` returns None without duplicating atoms."""
    mut = _make_operator(name, 0, rng)
    assert mut.mutate(au2pt2_atoms.copy()) is None


@pytest.mark.parametrize("name", _ALL_OPERATOR_NAMES)
def test_operators_accept_none_n_top(
    name: str, au2pt2_atoms: Atoms, rng: Generator
) -> None:
    """``n_top=None`` selects all atoms cleanly without TypeError."""
    mut = _make_operator(name, None, rng)
    out = mut.mutate(au2pt2_atoms.copy())
    if name == "mirror":
        assert out is None
    else:
        assert out is not None
        assert len(out) == len(au2pt2_atoms)


def test_rotational_mutation_twists_untagged_gas_phase_cluster(rng: Generator) -> None:
    """An untagged gas-phase cluster is twisted about a dividing plane."""
    cluster = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.12],
        ],
    )
    cluster.center(vacuum=8.0)
    mut = RotationalMutation(
        {(78, 78): 0.5},
        n_top=len(cluster),
        system_type="gas_cluster",
        rng=rng,
    )
    mutated = mut.mutate(cluster.copy())
    assert mutated is not None
    assert not np.allclose(
        cluster.get_all_distances(mic=False),
        mutated.get_all_distances(mic=False),
    )


def test_rotational_mutation_twist_ladder_recovers_packed_gas_cluster(
    rng: Generator,
) -> None:
    """With a covalent blmin, smaller twist rungs succeed after pi-rotation clashes."""
    # Bent Pt4: a π-only cap twist fails connectivity under a covalent blmin;
    # the descending twist ladder recovers at a smaller angle.
    cluster = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.0, 2.5, 0.0],
        ],
    )
    cluster.center(vacuum=8.0)
    blmin = build_blmin_from_zs(cluster.numbers, ratio=0.8)
    seed = int(rng.integers(0, 2**31 - 1))
    mut_pi_only = RotationalMutation(
        blmin,
        n_top=len(cluster),
        system_type="gas_cluster",
        rng=np.random.default_rng(seed),
        max_inner_attempts=1,
    )
    mut = RotationalMutation(
        blmin,
        n_top=len(cluster),
        system_type="gas_cluster",
        rng=np.random.default_rng(seed),
        max_inner_attempts=24,
    )
    assert mut_pi_only.mutate(cluster.copy()) is None
    mutated = mut.mutate(cluster.copy())
    assert mutated is not None
    assert mut.last_attempt_count > 1
    assert not np.allclose(
        cluster.get_all_distances(mic=False),
        mutated.get_all_distances(mic=False),
    )


@pytest.mark.parametrize(
    ("op_cls", "check_min_z"),
    [(RotationalMutation, False), (MirrorMutation, True)],
    ids=["rotational", "mirror"],
)
def test_rotational_and_mirror_mutate_cluster_on_slab(
    op_cls: type, check_min_z: bool, rng: Generator
) -> None:
    """With a slab present, rotational and mirror mutations transform the mobile cluster."""
    slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=(True, True, False))
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    center = np.mean(slab.positions[:, :2], axis=0)
    cluster = Atoms(
        "Pt4",
        positions=[
            [center[0], center[1], z_top + 3.0],
            [center[0] + 2.6, center[1], z_top + 3.0],
            [center[0] + 1.3, center[1] + 2.25, z_top + 3.0],
            [center[0] + 1.3, center[1] + 0.75, z_top + 5.1],
        ],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    full = slab + cluster
    parent_low = float(np.min(cluster.positions[:, 2]))

    mut = op_cls(
        {(78, 78): 0.5},
        n_top=len(cluster),
        system_type="surface_cluster",
        rng=rng,
    )
    out = mut.mutate(full.copy())

    assert out is not None
    assert mut.last_attempt_count <= 12
    assert len(out) == len(full)
    assert np.allclose(
        out.get_positions()[:n_slab], full.get_positions()[:n_slab], atol=1e-10
    )
    mobile = out.get_positions()[n_slab:]
    assert np.linalg.norm(mobile - full.get_positions()[n_slab:]) > 1e-6
    if check_min_z:
        assert np.isclose(float(np.min(mobile[:, 2])), parent_low, atol=1e-8)


@pytest.mark.parametrize(
    ("op_cls", "check_ads_unchanged"),
    [(RotationalMutation, False), (MirrorMutation, True)],
    ids=["rotational", "mirror"],
)
def test_rotational_and_mirror_mutate_tagged_gas_phase_core(
    op_cls: type, check_ads_unchanged: bool, rng: Generator
) -> None:
    """A tagged core inside a gas-phase cluster remains rotatable and mirrorable."""
    atoms = _tagged_core_adsorbate()
    mut = op_cls(
        PERMISSIVE_BLMIN,
        n_top=len(atoms),
        target_tags=[0],
        system_type="gas_cluster_adsorbate",
        rng=rng,
    )
    out = mut.mutate(atoms.copy())

    assert out is not None
    displacement = out.get_positions() - atoms.get_positions()
    assert not np.allclose(displacement - displacement[0], 0.0, atol=1e-6)
    if check_ads_unchanged:
        # Gas centering rigidly shifts the whole cluster; relative adsorbate geometry is preserved.
        ads_out = out.get_positions()[4:]
        ads_ref = atoms.get_positions()[4:]
        assert np.allclose(ads_out - ads_out[0], ads_ref - ads_ref[0], atol=1e-8)


def test_mirror_mutation_skips_whole_gas_phase_cluster(rng: Generator) -> None:
    """Mirroring an untagged gas-phase cluster is an isometry and returns None."""
    cluster = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.12],
        ],
    )
    cluster.center(vacuum=8.0)
    mut = MirrorMutation(
        {(78, 78): 0.5},
        n_top=len(cluster),
        system_type="gas_cluster",
        rng=rng,
    )
    assert mut.mutate(cluster.copy()) is None


def test_in_plane_slide_steps_are_at_least_one_angstrom() -> None:
    slab = Atoms(
        "Pt2", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[12, 12, 16], pbc=[1, 1, 0]
    )
    mobile = np.array([[1.4, 1.4, 2.4], [3.0, 1.4, 2.6]])
    mutation = InPlaneSlideMutation(
        {(78, 78): 1.0},
        2,
        system_type="surface_cluster",
        min_displacement=1.0,
        max_displacement=3.0,
        rng=np.random.default_rng(0),
    )
    shifts = mutation._candidate_shift_vectors(slab, mobile, [0, 1])
    assert shifts
    assert min(np.linalg.norm(shift) for shift in shifts) >= 1.0 - 1e-8


def test_shell_swap_on_a_slab_lifts_the_buried_heteroatom(rng: Generator) -> None:
    slab = Atoms(
        "Pt2", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[12, 12, 18], pbc=[1, 1, 0]
    )
    cluster = Atoms(
        ["Au", "Pt"],
        positions=[[1.4, 1.4, 2.2], [1.4, 1.4, 6.0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    mutation = ShellSwapMutation(
        2,
        system_type="surface_cluster",
        blmin={(78, 78): 0.2, (78, 79): 0.2, (79, 79): 0.2},
        test_dist_to_slab=False,
        rng=rng,
    )
    child = mutation.mutate(slab + cluster)
    assert child is not None
    assert float(child.positions[child.symbols == "Au"][0, 2]) > 2.2


def test_anisotropic_rattle_accepts_after_one_reconnect(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    atoms = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    mut = AnisotropicRattleMutation(
        {(78, 78): 0.5},
        len(atoms),
        system_type="gas_cluster",
        in_plane_strength=0.3,
        normal_strength=0.3,
        rng=rng,
    )
    reconnects = {"n": 0}
    real_reconnect = _reconnect_positions

    def _count_reconnect(
        positions: np.ndarray, bond_thresh: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        reconnects["n"] += 1
        return real_reconnect(positions, bond_thresh, **kwargs)

    real_preserves_pos = _MutationContext.preserves_connectivity_pos
    monkeypatch.setattr(
        _MutationContext,
        "preserves_connectivity_pos",
        lambda self, pos: reconnects["n"] > 0 and real_preserves_pos(self, pos),
    )
    monkeypatch.setattr(
        "scgo.ase_ga_patches.mutations._context._reconnect_positions",
        _count_reconnect,
    )
    out = mut.mutate(atoms)
    assert reconnects["n"] == 1
    assert out is not None
    assert not np.allclose(out.get_positions(), atoms.get_positions())


def test_rattle_of_one_untagged_core_group_changes_internal_distances(
    rng: Generator,
) -> None:
    """With use_tags=True, split_core_tag=True splits tag-0; split_core_tag=False preserves it."""
    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.2, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.set_tags([0, 0, 0])
    atoms.center()
    blmin = blmin_for_atoms(atoms, ratio=0.5)
    mut_rigid = RattleMutation(
        blmin,
        len(atoms),
        system_type="gas_cluster",
        use_tags=True,
        split_core_tag=False,
        rattle_strength=0.8,
        rng=rng,
    )
    assert mut_rigid.mutate(atoms.copy()) is None

    mut = RattleMutation(
        blmin,
        len(atoms),
        system_type="gas_cluster",
        use_tags=True,
        split_core_tag=True,
        rattle_strength=0.8,
        rng=rng,
    )
    out = mut.mutate(atoms)
    assert out is not None

    def _distances(candidate: Atoms) -> np.ndarray:
        positions = candidate.get_positions()
        return np.sort(
            [
                np.linalg.norm(positions[i] - positions[j])
                for i in range(len(positions))
                for j in range(i + 1, len(positions))
            ]
        )

    assert not np.allclose(_distances(out), _distances(atoms), atol=1e-6)


def test_shell_swap_skips_coincident_centers(rng: Generator) -> None:
    atoms = Atoms(
        "Pt2Au2",
        positions=[
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.2, 0.0],
            [1.0, -1.2, 0.0],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.set_tags([0, 0, 1, 1])
    mut = ShellSwapMutation(
        len(atoms),
        system_type="gas_cluster",
        use_tags=True,
        blmin={(78, 78): 0.2, (78, 79): 0.2, (79, 79): 0.2},
        rng=rng,
    )
    assert mut.mutate(atoms) is None


def test_shell_swap_declines_a_swap_that_splits_the_cluster(rng: Generator) -> None:
    """Fingers that bridge the two groups point away from each other after the swap."""
    atoms = Atoms(
        "Pt3Au3",
        positions=[
            [1.3, 0.0, 0.0],
            [-0.65, 1.0, 0.0],
            [-0.65, -1.0, 0.0],
            [3.9, 0.0, 0.0],
            [5.85, 1.0, 0.0],
            [5.85, -1.0, 0.0],
        ],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    atoms.set_tags([0, 0, 0, 1, 1, 1])
    blmin = {(78, 78): 0.2, (78, 79): 0.2, (79, 79): 0.2}
    swapped = atoms.copy()
    positions = swapped.get_positions()
    left = np.array([0, 1, 2])
    right = np.array([3, 4, 5])
    left_center = positions[left].mean(axis=0)
    right_center = positions[right].mean(axis=0)
    positions[left] += right_center - left_center
    positions[right] += left_center - right_center
    swapped.set_positions(positions)
    assert not atoms_too_close(swapped, blmin, use_tags=True)
    assert not preserves_mobile_connectivity(atoms, swapped, use_mic=False)
    mut = ShellSwapMutation(
        len(atoms),
        system_type="gas_cluster",
        use_tags=True,
        blmin=blmin,
        rng=rng,
    )
    assert mut.mutate(atoms) is None


def test_few_atom_kick_moves_a_packed_cluster(rng: Generator) -> None:
    atoms = Atoms(
        "Pt4", positions=[[0, 0, 0], [2.7, 0, 0], [1.3, 2.4, 0], [1.3, 0.8, 2.2]]
    )
    atoms.center(vacuum=8.0)
    mutation = RattleMutation({(78, 78): 0.5}, 4, system_type="gas_cluster", rng=rng)
    kicked = mutation.mutate_few_atom_kick(atoms, n_atoms=1, kick_strength=1.2)
    assert kicked is not None
    assert not np.allclose(kicked.positions, atoms.positions)


def test_reconnect_pulls_the_smaller_fragment_closer() -> None:
    pos = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    thresh = np.array([[0.0, 3.3], [3.3, 0.0]])
    joined = _reconnect_positions(pos, thresh, use_mic=False)
    assert float(np.linalg.norm(joined[1] - joined[0])) < 8.0


def test_reconnect_follows_the_near_periodic_image() -> None:
    separated = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]],
        cell=[30.0, 30.0, 30.0],
        pbc=True,
    )
    thresh = np.array([[0.0, 3.3], [3.3, 0.0]])
    joined = _reconnect_positions(
        separated.get_positions(),
        thresh,
        cell=separated.cell,
        pbc=separated.pbc,
        use_mic=True,
    )
    shift = joined - separated.get_positions()
    assert float(np.linalg.norm(shift)) < 10.0

    def _mic_distance(coords: np.ndarray) -> float:
        delta = coords[1] - coords[0]
        _vectors, distances = find_mic(
            delta.reshape(1, 3), separated.cell, separated.pbc
        )
        return float(distances[0])

    assert _mic_distance(joined) < _mic_distance(separated.get_positions())


def test_draw_successful_mutation_retries_after_none() -> None:
    class _FirstRemaining:
        def choice(self, n: int, p: Any = None) -> int:
            _ = (n, p)
            return 0

    class _Op:
        def __init__(self, result: Atoms | None) -> None:
            self.result = result
            self.calls = 0

        def mutate(self, atoms: Atoms) -> Atoms | None:
            _ = atoms
            self.calls += 1
            return None if self.result is None else self.result.copy()

    parent = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    moved = parent.copy()
    moved.positions[0, 0] += 1.5
    failing, succeeding = _Op(None), _Op(moved)
    mutant, tried = draw_successful_mutation(
        [failing, succeeding],
        [1.0, 1.0],
        _FirstRemaining(),  # type: ignore[arg-type]
        parent,
        {0: "dead", 1: "live"},
    )
    assert mutant is not None and np.allclose(
        mutant.get_positions(), moved.get_positions()
    )
    assert failing.calls == succeeding.calls == 1
    assert tried == ["dead", "live"]


def test_draw_can_select_a_low_weight_operator() -> None:
    class _LastRemaining:
        def choice(self, n: int, p: Any = None) -> int:
            _ = p
            return n - 1

    class _Op:
        def __init__(self) -> None:
            self.calls = 0

        def mutate(self, atoms: Atoms) -> Atoms:
            self.calls += 1
            moved = atoms.copy()
            moved.positions[0, 0] += 1.0
            return moved

    heavy, light = _Op(), _Op()
    parent = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    mutant, tried = draw_successful_mutation(
        [heavy, light],
        [0.99, 0.01],
        _LastRemaining(),  # type: ignore[arg-type]
        parent,
        {0: "rattle", 1: "rotational"},
    )
    assert mutant is not None and mutant.get_chemical_symbols() == ["Pt", "Pt"]
    assert tried == ["rotational"]
    assert light.calls == 1
    assert heavy.calls == 0


def test_validation_failure_is_not_an_operator_trial() -> None:
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    set_tags(atoms, mutation_operator="rotational")
    assert _eligible_mutation_operator(atoms, "connectivity") is None
    assert _eligible_mutation_operator(atoms) == "rotational"
    untagged = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    assert _eligible_mutation_operator(untagged) is None


def test_draw_successful_mutation_rejects_an_unchanged_copy() -> None:
    class _Op:
        def mutate(self, atoms: Atoms) -> Atoms:
            return atoms.copy()

    parent = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    mutant, tried = draw_successful_mutation(
        [_Op()], [1.0], np.random.default_rng(0), parent, {0: "rattle"}
    )
    assert mutant is None
    assert tried == ["rattle"]


def test_in_plane_rotate_mutation_rotates_in_plane_and_preserves_slab(
    rng: Generator,
) -> None:
    slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=(True, True, False))
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    center = np.mean(slab.positions[:, :2], axis=0)
    cluster = Atoms(
        "Pt3",
        positions=[
            [center[0], center[1], z_top + 3.0],
            [center[0] + 2.6, center[1], z_top + 3.0],
            [center[0] + 1.3, center[1] + 2.25, z_top + 4.5],
        ],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    full = slab + cluster
    blmin = {(78, 78): 1.5}
    mut = InPlaneRotateMutation(
        blmin,
        n_top=len(cluster),
        system_type="surface_cluster",
        surface_normal_axis=2,
        rng=rng,
    )
    out = mut.mutate(full.copy())
    assert out is not None
    assert mut.last_attempt_count <= 12
    assert len(out) == len(full)
    assert np.allclose(out.positions[:n_slab], slab.positions)
    # Normal coordinate unchanged; in-plane coordinates rotated.
    assert np.allclose(out.positions[n_slab:, 2], cluster.positions[:, 2])
    assert np.linalg.norm(out.positions[n_slab:, :2] - cluster.positions[:, :2]) > 0.1
    # Empty blmin returns None cleanly without ValueError.
    empty_mut = InPlaneRotateMutation(
        {}, n_top=len(cluster), system_type="surface_cluster", rng=rng
    )
    assert empty_mut.mutate(full.copy()) is None


def test_use_tags_false_preserves_tags_and_filters_target_tags(
    rng: Generator,
) -> None:
    """use_tags=False keeps original tags and filters target_tags against them."""
    atoms = Atoms(
        "AuPtAuPt",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
        ],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
        tags=[0, 0, 1, 1],
    )
    atoms.center()
    expected_tags = np.array([0, 0, 1, 1])
    ref_tag1_vec = atoms.positions[3] - atoms.positions[2]

    rattle = RattleMutation(
        PERMISSIVE_BLMIN,
        len(atoms),
        system_type="gas_cluster",
        use_tags=False,
        target_tags=[0],
        rattle_strength=0.4,
        rng=rng,
    )
    out_rattle = rattle.mutate(atoms.copy())
    assert out_rattle is not None
    assert np.array_equal(out_rattle.get_tags(), expected_tags)
    assert np.allclose(
        out_rattle.positions[3] - out_rattle.positions[2], ref_tag1_vec, atol=1e-10
    )

    out_kick = rattle.mutate_few_atom_kick(atoms.copy(), n_atoms=1, kick_strength=1.0)
    assert out_kick is not None
    assert np.array_equal(out_kick.get_tags(), expected_tags)
    assert np.allclose(
        out_kick.positions[3] - out_kick.positions[2], ref_tag1_vec, atol=1e-10
    )

    aniso = AnisotropicRattleMutation(
        PERMISSIVE_BLMIN,
        len(atoms),
        system_type="gas_cluster",
        use_tags=False,
        target_tags=[0],
        in_plane_strength=0.3,
        normal_strength=0.1,
        rng=rng,
    )
    out_aniso = aniso.mutate(atoms.copy())
    assert out_aniso is not None
    assert np.array_equal(out_aniso.get_tags(), expected_tags)
    assert np.allclose(
        out_aniso.positions[3] - out_aniso.positions[2], ref_tag1_vec, atol=1e-10
    )

    perm = PermutationMutation(
        len(atoms),
        system_type="gas_cluster",
        probability=1.0,
        use_tags=False,
        target_tags=[0],
        blmin=PERMISSIVE_BLMIN,
        rng=rng,
    )
    out_perm = perm.mutate(atoms.copy())
    assert out_perm is not None
    assert np.array_equal(out_perm.get_tags(), expected_tags)
    assert np.allclose(
        out_perm.positions[3] - out_perm.positions[2], ref_tag1_vec, atol=1e-10
    )
    assert np.allclose(out_perm.positions, atoms.positions[[1, 0, 2, 3]], atol=1e-10)

    shell = ShellSwapMutation(
        len(atoms),
        system_type="gas_cluster",
        use_tags=False,
        target_tags=[0],
        blmin=PERMISSIVE_BLMIN,
        rng=rng,
    )
    out_shell = shell.mutate(atoms.copy())
    assert out_shell is not None
    assert np.array_equal(out_shell.get_tags(), expected_tags)
    assert np.allclose(
        out_shell.positions[3] - out_shell.positions[2], ref_tag1_vec, atol=1e-10
    )
    assert np.allclose(out_shell.positions, atoms.positions[[1, 0, 2, 3]], atol=1e-10)


def test_rotational_twist_respects_target_tags_and_use_tags(rng: Generator) -> None:
    """_twist_mobile must not move non-target atoms or split same-tag moieties."""
    # Single-atom target tag must NOT fall back to whole-mobile twist.
    atoms = Atoms(
        "Au4O",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
            [1.3, 0.75, 4.1],
        ],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
        tags=[0, 0, 0, 0, 1],
    )
    mut_single_target = RotationalMutation(
        PERMISSIVE_BLMIN,
        system_type="gas_cluster_adsorbate",
        n_top=len(atoms),
        target_tags=[1],
        rng=rng,
    )
    assert mut_single_target.mutate(atoms.copy()) is None

    # mutate_twist with target_tags=[0] leaves tag-1 atom moving rigidly with
    # the unrotated half of Au4 while changing internal distances.
    mut_core = RotationalMutation(
        PERMISSIVE_BLMIN,
        system_type="gas_cluster_adsorbate",
        n_top=len(atoms),
        target_tags=[0],
        use_tags=False,
        rng=rng,
    )
    out_core = mut_core.mutate_twist(atoms.copy())
    assert out_core is not None
    assert out_core.get_tags().tolist() == [0, 0, 0, 0, 1]
    assert not np.allclose(
        out_core.get_all_distances(), atoms.get_all_distances(), atol=1e-6
    )
    disp = out_core.get_positions() - atoms.get_positions()
    unrotated_half = [k for k in range(4) if np.allclose(disp[k], disp[4], atol=1e-10)]
    assert len(unrotated_half) == 2

    # use_tags=True with a single moiety returns None rather than splitting it.
    single_moiety = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 2.25, 0.0],
            [1.3, 0.75, 2.1],
        ],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
        tags=[0, 0, 0, 0],
    )
    mut_tagged_single = RotationalMutation(
        PERMISSIVE_BLMIN,
        system_type="gas_cluster",
        n_top=4,
        use_tags=True,
        rng=rng,
    )
    assert mut_tagged_single.mutate_twist(single_moiety.copy()) is None

    # use_tags=True with multiple moieties keeps every same-tag internal bond rigid.
    multi = Atoms(
        "OHOHPt2",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.96],
            [2.2, 0.0, 0.0],
            [2.2, 0.0, 0.96],
            [1.1, 1.9, 0.0],
            [1.1, 1.9, 2.5],
        ],
        cell=[18.0, 18.0, 18.0],
        pbc=False,
        tags=[1, 1, 2, 2, 0, 0],
    )
    mut_tagged_multi = RotationalMutation(
        PERMISSIVE_BLMIN,
        system_type="gas_cluster_adsorbate",
        n_top=len(multi),
        use_tags=True,
        rng=rng,
    )
    out_multi = mut_tagged_multi.mutate_twist(multi.copy())
    assert out_multi is not None
    assert out_multi.get_distance(0, 1) == pytest.approx(0.96, abs=1e-6)
    assert out_multi.get_distance(2, 3) == pytest.approx(0.96, abs=1e-6)
    assert out_multi.get_distance(4, 5) == pytest.approx(2.50, abs=1e-6)

    # Coincident diatomic produces finite rotation axes without NaN.
    axes = mut_tagged_multi._candidate_rotation_axes(np.zeros((2, 3)))
    assert len(axes) >= 3
    assert all(np.all(np.isfinite(ax)) for ax in axes)


def test_breathing_coincident_atoms_returns_none_and_finalize_rejects_nan(
    rng: Generator,
) -> None:
    coincident = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    mut = BreathingMutation(
        {(78, 78): 2.0},
        n_top=3,
        system_type="gas_cluster",
        rng=rng,
    )
    assert (
        mut._candidate_scales_and_intervals(
            coincident.get_positions(), coincident.get_atomic_numbers(), coincident[:0]
        )[0]
        == []
    )
    assert mut.mutate(coincident) is None


def test_fix_bond_lengths_pbc_scratch_copy_safety(rng: Generator) -> None:
    """Scratch-copy operators preserve slab and MIC O-H bond on FixBondLengths + PBC."""
    slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=(True, True, False))
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    cell_x = float(slab.cell[0, 0])
    # Wrap H across the periodic cell boundary while constraining the O-H bond.
    ads = Atoms(
        "AuPtOH",
        positions=[
            [0.2, 2.0, z_top + 2.5],
            [2.7, 2.0, z_top + 2.5],
            [0.3, 2.0, z_top + 4.2],
            [cell_x - 0.66, 2.0, z_top + 4.2],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
        tags=[0, 0, 1, 1],
    )
    full = slab + ads
    full.set_constraint(FixBondLengths([(n_slab + 2, n_slab + 3)]))
    blmin = PERMISSIVE_BLMIN

    ops: tuple[Any, ...] = (
        FlatteningMutation(
            blmin,
            n_top=4,
            system_type="surface_cluster_adsorbate",
            target_tags=[0],
            rng=rng,
        ),
        InPlaneRotateMutation(
            blmin, n_top=4, system_type="surface_cluster_adsorbate", rng=rng
        ),
        RotationalMutation(
            blmin,
            n_top=4,
            system_type="surface_cluster_adsorbate",
            use_tags=True,
            rng=rng,
        ),
        PermutationMutation(
            4,
            system_type="surface_cluster_adsorbate",
            use_tags=True,
            blmin=blmin,
            rng=rng,
        ),
    )
    for op in ops:
        result = op.mutate(full.copy())
        assert result is not None
        assert len(result) == len(full)
        assert np.allclose(result.positions[:n_slab], slab.positions, atol=1e-10)
        assert result.get_distance(n_slab + 2, n_slab + 3, mic=True) == pytest.approx(
            0.96, abs=1e-6
        )


def test_in_plane_rotate_non_pi_preserves_pbc_straddling_oh_and_cluster(
    rng: Generator,
) -> None:
    """Non-pi InPlaneRotate must unwrap PBC-straddling OH moieties and clusters."""
    slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=(True, True, False))
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    cell_x = float(slab.cell[0, 0])

    # 1) surface_adsorbate: PBC-straddling OH rotated by a non-pi angle (max_inner_attempts=1).
    oh = Atoms(
        "OH",
        positions=[
            [0.30, 2.0, z_top + 3.0],
            [cell_x - 0.66, 2.0, z_top + 3.0],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
        tags=[1, 1],
    )
    full_oh = slab + oh
    full_oh.set_constraint(FixBondLengths([(n_slab, n_slab + 1)]))
    mut_oh = InPlaneRotateMutation(
        PERMISSIVE_BLMIN,
        n_top=2,
        system_type="surface_adsorbate",
        min_angle=0.8,
        max_inner_attempts=1,
        rng=rng,
    )
    out_oh = mut_oh.mutate(full_oh.copy())
    assert out_oh is not None
    assert np.allclose(out_oh.positions[:n_slab], slab.positions, atol=1e-10)
    assert out_oh.get_distance(n_slab, n_slab + 1, mic=True) == pytest.approx(
        0.96, abs=1e-6
    )
    # Confirm the rotation angle was genuinely non-pi (y component changed).
    mic_vec, _ = find_mic(
        (out_oh.positions[n_slab + 1] - out_oh.positions[n_slab]).reshape(1, 3),
        out_oh.cell,
        out_oh.pbc,
    )
    assert abs(float(mic_vec[0, 1])) > 0.05

    # 2) surface_cluster: untagged cluster with distinct tags straddling PBC.
    cluster = Atoms(
        "Pt3",
        positions=[
            [0.35, 3.0, z_top + 3.0],
            [cell_x - 2.15, 3.0, z_top + 3.0],  # MIC 2.50 A from Pt0 across x=0
            [0.35, 5.5, z_top + 3.0],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
        tags=[0, 1, 2],
    )
    parent_dists = cluster.get_all_distances(mic=True)
    full_cl = slab + cluster
    mut_cl = InPlaneRotateMutation(
        PERMISSIVE_BLMIN,
        n_top=3,
        system_type="surface_cluster",
        min_angle=0.8,
        max_inner_attempts=1,
        rng=rng,
    )
    out_cl = mut_cl.mutate(full_cl.copy())
    assert out_cl is not None
    assert np.allclose(
        out_cl[n_slab:].get_all_distances(mic=True), parent_dists, atol=1e-6
    )


def test_in_plane_slide_and_shell_swap_edge_guards(rng: Generator) -> None:
    with pytest.raises(SCGOValidationError, match="max_displacement"):
        InPlaneSlideMutation(
            PERMISSIVE_BLMIN,
            2,
            system_type="surface_cluster",
            max_displacement=0.5,
            min_displacement=1.0,
            rng=rng,
        )

    atoms = Atoms(
        "AuPt",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )
    shell_zero = ShellSwapMutation(
        2,
        system_type="gas_cluster",
        blmin=PERMISSIVE_BLMIN,
        max_pair_trials=0,
        rng=rng,
    )
    assert shell_zero.mutate(atoms) is None


def test_reconnect_positions_respects_movable_mask() -> None:
    """Reconnection moves only atoms inside movable_mask (preserving non-target tags)."""
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.1, 0.0],
            [1.25, 2.1, 8.0],  # non-target O far from target Pt3 core
        ]
    )
    thresh = np.full((4, 4), 3.3)
    np.fill_diagonal(thresh, 0.0)
    movable_mask = np.array([True, True, True, False])
    repaired = _reconnect_positions(
        pos, thresh, use_mic=False, movable_mask=movable_mask
    )
    # Non-target O (index 3) stayed fixed; target Pt3 moved closer to it.
    assert np.allclose(repaired[3], pos[3])
    assert float(np.linalg.norm(repaired[3] - repaired[2])) < float(
        np.linalg.norm(pos[3] - pos[2])
    )


def test_is_blmin_projectable_allows_heavy_alkali_and_rejects_impossible_floors() -> (
    None
):
    """Heavy alkali Cs4 (2*r_cov=4.88 A) projects cleanly while impossible floors reject."""
    cs_atoms = Atoms(
        "Cs4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.4, 0.0, 0.0],
            [1.2, 2.1, 0.0],
            [1.2, 0.7, 2.0],
        ],
    )
    cs_atoms.center(vacuum=12.0)
    cs_blmin_full = build_blmin_from_zs(cs_atoms.get_atomic_numbers(), ratio=1.0)
    assert float(max(cs_blmin_full.values())) > 4.5
    assert is_blmin_projectable(
        cs_atoms.get_atomic_numbers(),
        cs_blmin_full,
        check_connectivity=True,
    )

    mut = RattleMutation(
        cs_blmin_full,
        len(cs_atoms),
        system_type="gas_cluster",
        rattle_strength="auto",
        test_dist_to_slab=False,
        rng=np.random.default_rng(17),
    )
    repaired = mut.mutate(cs_atoms)
    assert repaired is not None
    assert repaired.get_chemical_symbols() == cs_atoms.get_chemical_symbols()
    assert np.all(np.isfinite(repaired.get_positions()))

    # Pt4 with impossible 5.0 A (> 1.2 * 2.72 = 3.264 A connectivity & > 1.5 * 2.72 = 4.08 A) rejects.
    assert not is_blmin_projectable(
        np.array([78, 78, 78, 78]),
        {(78, 78): 5.0},
        check_connectivity=True,
    )
    assert not is_blmin_projectable(
        np.array([78, 78]),
        {(78, 78): 50.0},
        check_connectivity=False,
    )


def test_rattle_tuple_rank_key_reconnects_large_clash_free_gap() -> None:
    """Clash-free candidate with disconnection_gap >= 10 A still takes single-step reconnect."""
    parent = Atoms(
        "Pt2", positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]], cell=[30, 30, 30]
    )
    cand = Atoms(
        "Pt2", positions=[[0.0, 0.0, 0.0], [16.0, 0.0, 0.0]], cell=[30, 30, 30]
    )
    blmin = {(78, 78): 1.9}
    mut = RattleMutation(
        blmin,
        2,
        system_type="gas_cluster",
        test_dist_to_slab=False,
        rng=np.random.default_rng(3),
    )
    # Clash-free candidate with a large gap still takes single-step reconnect.
    ctx = _MutationContext.from_operator(mut, Atoms(), parent)
    repaired = _rescue_best_candidate(
        ctx,
        [(False, cand.get_positions())],
        max_steps=10,
        margin=0.02,
        surface_mode="seat",
        try_fast_reconnect=True,
    )
    assert repaired is not None
    dist = float(np.linalg.norm(repaired.positions[1] - repaired.positions[0]))
    assert 1.9 <= dist <= 1.2 * 2.72 + 1e-6


class TestRattleGuaranteedSelection:
    """Rattle mutations always displace at least one tag group within budget."""

    @pytest.mark.parametrize(
        ("op_cls", "kwargs", "seed"),
        [
            pytest.param(RattleMutation, {"rattle_strength": 0.3}, 7, id="rattle"),
            pytest.param(
                AnisotropicRattleMutation,
                {
                    "in_plane_strength": 0.3,
                    "normal_strength": 0.05,
                    "test_dist_to_slab": False,
                },
                12,
                id="anisotropic_rattle",
            ),
        ],
    )
    def test_low_rattle_prop_still_succeeds(
        self, pt4_tetrahedron: Atoms, op_cls: type, kwargs: dict[str, Any], seed: int
    ) -> None:
        atoms = pt4_tetrahedron.copy()
        mut = op_cls(
            blmin_for_atoms(atoms),
            len(atoms),
            system_type="gas_cluster",
            rattle_prop=0.01,
            rng=default_rng(seed),
            **kwargs,
        )
        result = mut.mutate(atoms)
        assert result is not None and mut.last_attempt_count <= 10
        assert not np.allclose(result.get_positions(), atoms.get_positions())

    def test_single_atom_always_moved(self, pt3_atoms: Atoms) -> None:
        """Even with rattle_prop=0, the guaranteed slot ensures one atom is rattled."""
        atoms = pt3_atoms.copy()
        blmin = {(78, 78): 0.1}
        for seed in range(20):
            res = RattleMutation(
                blmin,
                len(atoms),
                system_type="gas_cluster",
                rattle_strength=0.3,
                rattle_prop=0.0,
                rng=default_rng(seed),
            ).mutate(atoms)
            assert res is not None
            assert not np.allclose(res.get_positions(), atoms.get_positions())


class TestRattleAttemptCap:
    @pytest.mark.parametrize(
        ("op_cls", "kwargs", "seed"),
        [
            pytest.param(RattleMutation, {"rattle_strength": 0.05}, 5, id="rattle"),
            pytest.param(
                AnisotropicRattleMutation,
                {"in_plane_strength": 0.05, "normal_strength": 0.02},
                9,
                id="anisotropic_rattle",
            ),
        ],
    )
    def test_hopeless_dense_parent_stops_at_the_schedule(
        self, pt4_tetrahedron: Atoms, op_cls: type, kwargs: dict[str, Any], seed: int
    ) -> None:
        atoms = pt4_tetrahedron.copy()
        atoms.set_positions(np.zeros((len(atoms), 3)))
        mut = op_cls(
            {(78, 78): 5.0},
            len(atoms),
            system_type="gas_cluster",
            test_dist_to_slab=False,
            rng=default_rng(seed),
            **kwargs,
        )
        assert mut.mutate(atoms) is None
        assert mut.last_attempt_count == 16


class TestRotationalMutationAngleRange:
    def test_random_axis_fill_respects_inner_attempt_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import scgo.ase_ga_patches.mutations.rotational as rotational_module

        blmin = {(78, 78): 0.1}
        mut = RotationalMutation(
            blmin,
            system_type="gas_cluster",
            rng=np.random.default_rng(42),
            max_inner_attempts=1,
        )
        calls = 0

        def _counted_random_unit_vector(_rng: Generator) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.array([1.0, 0.0, 0.0])

        monkeypatch.setattr(
            rotational_module,
            "_random_unit_vector",
            _counted_random_unit_vector,
        )
        mut._candidate_rotation_axes(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        assert calls == 1


class TestPermutationBoundedPairSelection:
    def test_highly_imbalanced_composition(self) -> None:
        """Imbalanced N-1 vs 1 compositions select valid heterogeneous swap pairs."""
        atoms = Atoms(
            "Pt5Au",
            positions=[
                [0, 0, 0],
                [2.5, 0, 0],
                [0, 2.5, 0],
                [2.5, 2.5, 0],
                [1.25, 1.25, 2.5],
                [3.75, 1.25, 2.5],
            ],
        )
        atoms.center(vacuum=10.0)
        orig_positions = atoms.get_positions().copy()
        orig_symbols = atoms.get_chemical_symbols()
        orig_au_idx = orig_symbols.index("Au")
        orig_au_pos = orig_positions[orig_au_idx]
        orig_pt_positions = [
            orig_positions[i] for i, sym in enumerate(orig_symbols) if sym == "Pt"
        ]

        mut = PermutationMutation(
            len(atoms),
            system_type="gas_cluster",
            probability=1.0,
            rng=np.random.default_rng(8),
        )
        result = mut.mutate(atoms)
        assert result is not None
        assert sorted(result.get_chemical_symbols()) == sorted(orig_symbols)
        assert not np.allclose(result.get_positions(), orig_positions)
        new_au_idx = result.get_chemical_symbols().index("Au")
        new_au_pos = result.get_positions()[new_au_idx]
        assert not np.allclose(new_au_pos, orig_au_pos)
        assert any(np.allclose(new_au_pos, pt_pos) for pt_pos in orig_pt_positions)

    def test_pair_swaps_sampled_without_replacement(self, au2pt2_atoms: Atoms) -> None:
        atoms = au2pt2_atoms.copy()
        mut = PermutationMutation(
            len(atoms),
            system_type="gas_cluster",
            probability=1.0,
            rng=np.random.default_rng(0),
        )
        base_rng = mut.rng
        perm_sizes: list[int] = []

        class _Rng:
            def __getattr__(self, name: str) -> Any:
                return getattr(base_rng, name)

            def permutation(self, x: Any, *args: Any, **kwargs: Any) -> Any:
                perm_sizes.append(int(x))
                return base_rng.permutation(x, *args, **kwargs)

        mut.rng = _Rng()  # type: ignore[assignment]
        out = mut.mutate(atoms)
        assert out is not None
        assert sorted(out.get_chemical_symbols()) == sorted(
            atoms.get_chemical_symbols()
        )
        assert perm_sizes == [4]


class TestPermutationIncrementalApplication:
    def test_all_clashing_pairs_return_none_without_redraw_spins(self) -> None:
        atoms = Atoms(
            "Pt5Au",
            positions=[
                [0, 0, 0],
                [2.5, 0, 0],
                [0, 2.5, 0],
                [2.5, 2.5, 0],
                [1.25, 1.25, 2.5],
                [3.75, 1.25, 2.5],
            ],
        )
        atoms.center(vacuum=10.0)
        impossible = {(z1, z2): 100.0 for z1 in (78, 79) for z2 in (78, 79)}
        mut = PermutationMutation(
            len(atoms),
            system_type="gas_cluster",
            probability=1.0,
            blmin=impossible,
            rng=np.random.default_rng(8),
        )
        assert mut.mutate(atoms) is None

    def test_partial_application_is_clash_free_and_changed(
        self, au2pt2_atoms: Atoms
    ) -> None:
        atoms = au2pt2_atoms.copy()
        blmin = blmin_for_atoms(atoms)
        successes = 0
        for seed in range(10):
            mut = PermutationMutation(
                len(atoms),
                system_type="gas_cluster",
                probability=1.0,
                blmin=blmin,
                rng=np.random.default_rng(seed),
            )
            result = mut.mutate(atoms)
            if result is None:
                continue
            successes += 1
            assert not atoms_too_close(result, blmin)
            assert not np.allclose(result.get_positions(), atoms.get_positions())
            assert sorted(result.get_chemical_symbols()) == sorted(
                atoms.get_chemical_symbols()
            )
        assert successes == 10

    def test_same_seed_is_reproducible(self, au2pt2_atoms: Atoms) -> None:
        atoms = au2pt2_atoms.copy()
        results = []
        for _ in range(2):
            mut = PermutationMutation(
                len(atoms),
                system_type="gas_cluster",
                probability=1.0,
                blmin=blmin_for_atoms(atoms),
                rng=np.random.default_rng(123),
            )
            results.append(mut.mutate(atoms))
        assert results[0] is not None and results[1] is not None
        assert np.allclose(results[0].get_positions(), results[1].get_positions())


@pytest.mark.parametrize(
    ("system_type", "n_slab", "expect_mirror"),
    [("gas_cluster", 0, False), ("surface_cluster", 8, True)],
    ids=["omits_untagged_gas", "reflected_on_surface"],
)
def test_mirror_factory_presence_and_reflected_mode(
    au2pt2_atoms: Atoms, system_type: Any, n_slab: int, expect_mirror: bool
) -> None:
    atoms = au2pt2_atoms.copy()
    ops, name_map = create_mutation_operators(
        atoms.get_chemical_symbols(),
        len(atoms),
        blmin_for_atoms(atoms),
        rng=np.random.default_rng(123),
        system_type=system_type,
        n_slab=n_slab,
    )
    assert ("mirror" in name_map) is expect_mirror
    if expect_mirror:
        assert ops[name_map["mirror"]].reflect is True


class TestBreathingBoundedCandidates:
    def test_breathing_enforces_scale_max_when_feasible_lower_exceeds_cap(self) -> None:
        """_candidate_scales_and_intervals never bypasses scale_max when feasible_lower > scale_max."""
        from scgo.initialization import create_initial_cluster

        composition = ["Pt"] * 55
        atoms = create_initial_cluster(
            composition,
            rng=np.random.default_rng(1234),
            mode="random_spherical",
            vacuum=10.0,
        )
        blmin = blmin_for_atoms(atoms)
        mut = BreathingMutation(
            blmin,
            len(atoms),
            system_type="gas_cluster",
            scale_min=0.82,
            scale_max=1.22,
            test_dist_to_slab=False,
            rng=np.random.default_rng(0),
            max_inner_attempts=5,
        )
        pos = atoms.get_positions()
        num = atoms.get_atomic_numbers()
        cm = pos.mean(axis=0)
        compress = 1.0
        while compress >= 0.5:
            trial_pos = cm + compress * (pos - cm)
            trial_bounds = mut._feasible_scale_bounds(trial_pos, num)
            if trial_bounds is not None and trial_bounds[0] > mut.scale_max:
                atoms.set_positions(trial_pos)
                pos = trial_pos
                break
            compress -= 0.02
        else:
            pytest.fail("Could not synthesize a cluster requiring relief expansion")
        bounds = mut._feasible_scale_bounds(pos, num)
        assert bounds is not None and bounds[0] > mut.scale_max
        scales, intervals = mut._candidate_scales_and_intervals(pos, num, atoms[:0])
        assert scales == []
        assert intervals == []


class TestInPlaneSlideBoundedCandidates:
    def test_in_plane_slide_uses_ranked_shift_set(self) -> None:
        slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=(True, True, False))
        z_slab = float(np.max(slab.positions[:, 2]))
        cell = slab.get_cell()
        ads = Atoms(
            "Pt2",
            positions=[
                [0.15 * cell[0, 0], 0.2 * cell[1, 1], z_slab + 4.0],
                [0.65 * cell[0, 0], 0.55 * cell[1, 1], z_slab + 4.0],
            ],
            cell=slab.cell,
            pbc=slab.pbc,
        )
        full = slab + ads
        blmin = blmin_for_atoms(full)

        mut = InPlaneSlideMutation(
            blmin,
            2,
            system_type="surface_cluster",
            surface_normal_axis=2,
            rng=np.random.default_rng(23),
            max_inner_attempts=8000,
        )
        result = mut.mutate(full)

        assert result is not None
        assert len(result) == len(full)
        assert (
            result.get_atomic_numbers().tolist() == full.get_atomic_numbers().tolist()
        )
        assert np.allclose(result.positions[: len(slab)], slab.positions)
        assert (
            np.linalg.norm(
                result.positions[len(slab) :, :2] - full.positions[len(slab) :, :2]
            )
            > 0.5
        )
        assert mut.last_attempt_count <= 12


def test_project_steric_and_connectivity_honors_tags_and_reconnects() -> None:
    # Two overlapping core Pt atoms (tags 0 and 2) + one detached rigid OH moiety (tag 1)
    atoms = Atoms(
        symbols=["Pt", "Pt", "O", "H"],
        positions=[
            [0.0, 0.0, 0.0],
            [0.9, 0.0, 0.0],
            [4.1, 0.0, 0.0],
            [4.1, 0.97, 0.0],
        ],
        tags=[0, 2, 1, 1],
    )
    blmin = {
        (78, 78): 1.9,
        (78, 8): 1.4,
        (78, 1): 1.1,
        (8, 8): 0.9,
        (8, 1): 0.7,
        (1, 1): 0.5,
    }
    oh_bond_before = float(np.linalg.norm(atoms.positions[3] - atoms.positions[2]))

    projected = project_steric_and_connectivity(
        atoms.get_positions(),
        atoms.get_atomic_numbers(),
        blmin,
        tags=atoms.get_tags(),
        use_tags=True,
        check_connectivity=True,
        rng=np.random.default_rng(42),
    )
    oh_bond_after = float(np.linalg.norm(projected[3] - projected[2]))
    assert abs(oh_bond_after - oh_bond_before) < 1e-10
    assert float(np.linalg.norm(projected[1] - projected[0])) >= 1.9 - 1e-6
    assert (
        min(
            float(np.linalg.norm(projected[2] - projected[0])),
            float(np.linalg.norm(projected[2] - projected[1])),
        )
        <= 1.2 * (1.36 + 0.66) + 1e-6
    )


def test_mutation_operators_use_run_connectivity_factor() -> None:
    blmin = build_blmin_from_zs([78, 79], ratio=0.7)
    ops, _ = create_mutation_operators(
        composition=["Pt", "Au", "Pt"],
        n_to_optimize=3,
        blmin=blmin,
        rng=np.random.default_rng(0),
        connectivity_factor=1.1,
    )
    assert ops and all(op.connectivity_factor == 1.1 for op in ops)

    # Pt-Pt at 3.5 A: connected at an explicit factor of 1.4 (~3.81 A), not at 1.1.
    dimer = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    assert mobile_is_connected(dimer, use_mic=False, connectivity_factor=1.4)
    assert not mobile_is_connected(dimer, use_mic=False, connectivity_factor=1.1)


def test_fragment_reposition_uses_run_connectivity_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comp = ["Pt", "Pt", "Pt", "O", "H"]
    ads = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    tmpl = Atoms(symbols=comp, positions=np.zeros((5, 3)), pbc=False)
    blmin = build_blmin_from_zs(tmpl.numbers, ratio=0.7)
    ops, name_map = create_mutation_operators(
        composition=comp,
        n_to_optimize=5,
        blmin=blmin,
        rng=default_rng(0),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads,
        adsorbate_fragment_template=[tmpl[-2:]],
        connectivity_factor=1.8,
    )
    assert ops[name_map["fragment_reposition"]].connectivity_factor == 1.8

    combined = Atoms(
        symbols=comp,
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.165, 0.0],
            [1.25, 1.0, 2.0],
            [1.25, 1.0, 2.96],
        ],
        pbc=False,
    )
    combined.set_tags([0, 0, 0, 1, 1])
    oh = Atoms("OH", positions=[[1.25, 1.0, 3.5], [1.25, 1.0, 4.46]], pbc=False)
    factor = {"Pt-C": 1.8}
    op = FragmentRepositionMutation(
        blmin,
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads,
        fragment_templates=[oh],
        rng=default_rng(0),
    )
    op.connectivity_factor = factor  # type: ignore[attr-defined]
    seen: dict[str, object] = {}

    def _spy_preserves(parent: Atoms, mutant: Atoms, **kwargs: Any) -> bool:
        _ = (parent, mutant)
        seen.update(kwargs)
        return True

    monkeypatch.setattr(
        reposition_mod,
        "preserves_mobile_connectivity",
        _spy_preserves,
    )
    monkeypatch.setattr(
        reposition_mod,
        "place_fragment_on_cluster",
        lambda *args, **kwargs: oh.copy(),
    )
    mutated = op.mutate(combined)
    assert mutated is not None
    assert mutated.get_chemical_symbols() == combined.get_chemical_symbols()
    assert seen.get("connectivity_factor") == factor


def _tight_pt3_oh_on_slab() -> tuple[Atoms, dict[Any, float], int]:
    """Pt3-OH with Pt-O inside the 1.2 covalent cutoff and above the steric floor."""
    slab = build_pt111_slab(size=(4, 4, 2), vacuum=6.0, pbc=(True, True, False))
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    xy = np.mean(slab.positions[:, :2], axis=0)
    r_pt_o = 2.10
    cluster = Atoms(
        symbols=["Pt", "Pt", "Pt", "O", "H"],
        positions=[
            [xy[0], xy[1], z_top + 2.2],
            [xy[0] + 2.6, xy[1], z_top + 2.2],
            [xy[0] + 1.3, xy[1] + 2.25, z_top + 2.2],
            [xy[0] + 1.3, xy[1] + 2.25, z_top + 2.2 + r_pt_o],
            [xy[0] + 1.3, xy[1] + 2.25, z_top + 2.2 + r_pt_o + 0.96],
        ],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    cluster.set_tags([0, 0, 0, 1, 1])
    full = slab + cluster
    return full, blmin_for_atoms(full), n_slab


def test_flattening_skips_identity_and_changes_geometry(rng: Generator) -> None:
    atoms = pt4_td_atoms()
    blmin = blmin_for_atoms(atoms)
    mut = FlatteningMutation(
        blmin,
        len(atoms),
        system_type="gas_cluster",
        thickness_factor=0.5,
        test_dist_to_slab=False,
        rng=rng,
        max_inner_attempts=12,
    )
    out = mut.mutate(atoms.copy())
    assert out is not None
    rms = np.linalg.norm(out.get_positions() - atoms.get_positions()) / 2.0
    assert rms > 1e-6
    assert not atoms_too_close(out, blmin)


def test_surface_rattle_returns_connected_mobile(rng: Generator) -> None:
    slab = build_pt111_slab(size=(3, 4, 2), vacuum=8.0, pbc=(True, True, False))
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    center = np.mean(slab.positions[:, :2], axis=0)
    cluster = Atoms(
        "Pt4",
        positions=[
            [center[0], center[1], z_top + 2.4],
            [center[0] + 2.6, center[1], z_top + 2.4],
            [center[0] + 1.3, center[1] + 2.25, z_top + 2.4],
            [center[0] + 1.3, center[1] + 0.75, z_top + 4.5],
        ],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    full = slab + cluster
    blmin = blmin_for_atoms(full)
    mut = RattleMutation(
        blmin,
        n_top=4,
        system_type="surface_cluster",
        rattle_strength=0.8,
        rattle_prop=0.4,
        rng=rng,
    )
    out = mut.mutate(full.copy())
    assert out is not None
    mobile = out[n_slab:]
    ok, msg = validate_cluster_structure(
        mobile,
        BLMIN_RATIO_DEFAULT,
        CONNECTIVITY_FACTOR,
        check_clashes=False,
        check_connectivity=True,
        use_mic=True,
    )
    assert ok, msg


def test_pin_subset_contact_atom_holds_binding_atom() -> None:
    parent = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    new = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.4, 0.0, 0.0]], dtype=float)
    out = _pin_subset_contact_atom(parent, new, np.array([False, True, True]))
    np.testing.assert_allclose(out[0], parent[0])
    np.testing.assert_allclose(out[1], parent[1])
    np.testing.assert_allclose(out[2], [2.2, 0.0, 0.0])


def test_flattening_ads_keeps_barely_connected_core_contact(rng: Generator) -> None:
    full, blmin, n_slab = _tight_pt3_oh_on_slab()
    mut = FlatteningMutation(
        blmin,
        n_top=5,
        system_type="surface_cluster_adsorbate",
        thickness_factor=0.5,
        target_tags=[1],
        rng=rng,
        max_inner_attempts=12,
    )
    out = mut.mutate(full.copy())
    assert out is not None
    ok, msg = validate_cluster_structure(
        out[n_slab:],
        BLMIN_RATIO_DEFAULT,
        CONNECTIVITY_FACTOR,
        check_clashes=False,
        check_connectivity=True,
        use_mic=True,
    )
    assert ok, msg
    assert not np.allclose(
        out.get_positions()[n_slab + 3 :],
        full.get_positions()[n_slab + 3 :],
        atol=1e-8,
    )


def test_mirror_rescue_reanchors_to_slab(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    full, blmin, n_slab = _tight_pt3_oh_on_slab()
    parent_low = float(np.min(full[n_slab:].get_positions()[:, 2]))
    mut_kwargs: dict[str, Any] = {
        "blmin": blmin,
        "n_top": 5,
        "system_type": "surface_cluster_adsorbate",
        "target_tags": [0],
        "rng": rng,
        "max_tries": 12,
    }

    monkeypatch.setattr(
        _MutationContext,
        "mobile_clashes_pos",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        _MutationContext,
        "preserves_connectivity_pos",
        lambda *args, **kwargs: False,
    )
    probe = MirrorMutation(**mut_kwargs)
    assert probe.mutate(full.copy()) is None
    # Main loop is strictly capped to max_tries (rescue does not increment last_attempt_count).
    assert probe.last_attempt_count == mut_kwargs["max_tries"]

    import scgo.ase_ga_patches.mutations._context as ctx_mod

    in_rescue = {"flag": False}
    real_project = ctx_mod.project_steric_and_connectivity

    def _tracking_project(*args: Any, **kwargs: Any) -> Any:
        in_rescue["flag"] = True
        return real_project(*args, **kwargs)

    def _preserves_in_rescue(_self: Any, _pos: Any) -> bool:
        return in_rescue["flag"]

    monkeypatch.setattr(
        ctx_mod,
        "project_steric_and_connectivity",
        _tracking_project,
    )
    monkeypatch.setattr(
        _MutationContext,
        "preserves_connectivity_pos",
        _preserves_in_rescue,
    )

    mut = MirrorMutation(**mut_kwargs)
    out = mut.mutate(full.copy())
    assert in_rescue["flag"] is True
    assert out is not None
    out_low = float(np.min(out[n_slab:].get_positions()[:, 2]))
    assert abs(out_low - parent_low) < 1e-6


def test_mirror_core_keeps_adsorbate_contact(rng: Generator) -> None:
    full, blmin, n_slab = _tight_pt3_oh_on_slab()
    mut = MirrorMutation(
        blmin,
        n_top=5,
        system_type="surface_cluster_adsorbate",
        target_tags=[0],
        rng=rng,
        max_tries=12,
    )
    out = mut.mutate(full.copy())
    assert out is not None
    ok, msg = validate_cluster_structure(
        out[n_slab:],
        BLMIN_RATIO_DEFAULT,
        CONNECTIVITY_FACTOR,
        check_clashes=False,
        check_connectivity=True,
        use_mic=True,
    )
    assert ok, msg
    assert not np.allclose(
        out.get_positions()[n_slab : n_slab + 3],
        full.get_positions()[n_slab : n_slab + 3],
        atol=1e-8,
    )


def test_breathing_fallback_projector_forwards_split_tag_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F84/T19: breathing fallback projection preserves split_tag_zero=False."""
    import scgo.ase_ga_patches.mutations._context as ctx_mod
    from scgo.ase_ga_patches.mutations.breathing import BreathingMutation

    atoms = Atoms(
        "Pt2OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [1.3, 1.8, 0.0],
            [1.3, 2.75, 0.0],
        ],
        tags=[0, 0, 1, 1],
    )
    mut = BreathingMutation(
        blmin={
            (78, 78): 1.5,
            (8, 78): 1.2,
            (1, 78): 1.0,
            (1, 8): 0.7,
            (8, 8): 1.0,
            (1, 1): 0.5,
        },
        n_top=4,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        rng=np.random.default_rng(0),
    )
    mut.split_core_tag = False  # type: ignore[attr-defined]

    seen_split_tag_zero: list[bool] = []
    projected = {"done": False}

    def _fake_project(pos, *args, **kw):
        projected["done"] = True
        seen_split_tag_zero.append(bool(kw.get("split_tag_zero")))
        return pos

    monkeypatch.setattr(
        _MutationContext,
        "mobile_clashes_pos",
        lambda self, pos, **kw: not projected["done"],
    )
    monkeypatch.setattr(
        _MutationContext,
        "preserves_connectivity_pos",
        lambda self, pos: projected["done"],
    )
    monkeypatch.setattr(ctx_mod, "project_steric_and_connectivity", _fake_project)

    out = mut.mutate(atoms)
    assert out is not None and len(out) == len(atoms)
    assert seen_split_tag_zero == [False]


def test_rotational_mutation_moves_multiple_target_tags() -> None:
    # Two distinct adsorbate tags [1, 2] on a core [0]; when both are chosen,
    # both tag groups must be included in the rotated movable mask.
    atoms = Atoms(
        "Pt2OHOH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [0.0, 2.2, 0.0],
            [0.0, 3.18, 0.0],
            [2.6, 2.2, 0.0],
            [2.6, 3.18, 0.0],
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
        tags=[0, 0, 1, 1, 2, 2],
    )
    mut = RotationalMutation(
        {
            (78, 78): 1.2,
            (78, 8): 1.0,
            (78, 1): 0.8,
            (8, 8): 0.8,
            (8, 1): 0.6,
            (1, 1): 0.4,
        },
        n_top=6,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1, 2],
        fraction=1.0,
        min_angle=0.8,
        test_dist_to_slab=False,
        rng=default_rng(7),
    )
    out = mut.mutate(atoms.copy())
    assert out is not None
    disp = np.linalg.norm(out.get_positions() - atoms.get_positions(), axis=1)
    assert np.max(disp[2:4]) > 1e-3 and np.max(disp[4:6]) > 1e-3


def test_breathing_and_flattening_return_none_on_single_tagged_moiety() -> None:
    atoms = Atoms(
        "Pt2CO",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 3.15],
        ],
        cell=[16.0, 16.0, 16.0],
        tags=[0, 0, 1, 1],
    )
    blmin = {(78, 78): 1.5, (78, 6): 1.2, (78, 8): 1.2, (6, 8): 0.8}
    breath = BreathingMutation(
        blmin,
        n_top=4,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1],
        test_dist_to_slab=False,
        rng=default_rng(0),
    )
    flatten = FlatteningMutation(
        blmin,
        n_top=4,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[1],
        test_dist_to_slab=False,
        rng=default_rng(0),
    )
    assert breath.mutate(atoms.copy()) is None
    assert flatten.mutate(atoms.copy()) is None


def test_post_process_ga_mutant_enforces_connectivity_unless_prechecked() -> None:
    """_post_process_ga_mutant rejects disconnected mutants without _CONNECTIVITY_CHECKED_KEY."""
    from scgo.algorithms.ga_operators import _post_process_ga_mutant
    from scgo.ase_ga_patches.mutations._operator_base import _CONNECTIVITY_CHECKED_KEY

    parent = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]],
        cell=[20.0, 20.0, 20.0],
    )
    disconnected = parent.copy()
    disconnected.positions[2] = [10.0, 10.0, 0.0]
    op = RattleMutation(
        {(78, 78): 1.5},
        n_top=3,
        system_type="gas_cluster",
        rng=default_rng(0),
    )

    assert _post_process_ga_mutant(op, parent, disconnected.copy()) is None

    prechecked = disconnected.copy()
    prechecked.info[_CONNECTIVITY_CHECKED_KEY] = True
    out = _post_process_ga_mutant(op, parent, prechecked)
    assert out is not None
    assert _CONNECTIVITY_CHECKED_KEY not in out.info


def test_rescue_and_breathing_respect_allow_disconnected_mobile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_rescue_best_candidate defaults check_connectivity_proj to ctx.check_connectivity."""
    import scgo.ase_ga_patches.mutations._context as ctx_mod

    atoms = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 2.25, 0.0]],
        cell=[20.0, 20.0, 20.0],
    )
    mut = BreathingMutation(
        {(78, 78): 1.5},
        n_top=3,
        system_type="gas_cluster",
        rng=default_rng(0),
    )
    mut.allow_disconnected_mobile = True  # type: ignore[attr-defined]

    seen_check_conn: list[bool] = []
    projected = {"done": False}

    def _spy_project(pos: np.ndarray, *args: Any, **kw: Any) -> np.ndarray:
        projected["done"] = True
        seen_check_conn.append(bool(kw.get("check_connectivity")))
        return pos

    monkeypatch.setattr(
        _MutationContext,
        "mobile_clashes_pos",
        lambda self, pos, **kw: not projected["done"],
    )
    monkeypatch.setattr(ctx_mod, "project_steric_and_connectivity", _spy_project)

    out = mut.mutate(atoms)
    assert out is not None and len(out) == len(atoms)
    assert seen_check_conn == [False]


def test_permutation_blmin_none_retries_other_pairs_on_disconnect() -> None:
    """PermutationMutation(blmin=None) keeps scanning pairs if the first swap disconnects."""
    # Chain: Pt(0)-Au(1)-Pt(2)-Au(3) where Pt-Pt/Pt-Au/Au-Au covalent cutoffs
    # are similar, so use light H(3) bridged to Pt(2) with a larger gap that only
    # disconnects when H swaps to an outer site with no close neighbor.
    atoms = Atoms(
        "PtPtOH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [5.2, 0.0, 0.0],
            [6.15, 0.0, 0.0],
        ],
        cell=[20.0, 20.0, 20.0],
    )
    mut = PermutationMutation(
        n_top=4,
        system_type="gas_cluster",
        probability=0.25,  # n_swaps = 1
        blmin=None,
        rng=default_rng(0),
    )
    # Force a seed where the first valid pair disconnects (Pt(0) <-> H(3) leaves
    # H(0) at 2.6 A from Pt(1) > H-Pt bond cutoff), verifying subsequent pairs
    # are still tried so mutation succeeds across many seeds.
    successes = 0
    for seed in range(20):
        mut.rng = default_rng(seed)
        if mut.mutate(atoms.copy()) is not None:
            successes += 1
    assert successes == 20


def test_mutation_context_preserves_split_tag_zero_on_periodic_sheet() -> None:
    """Periodic sheet tag 0 keeps split_tag_zero=True when 0 not in target_tags."""
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=8.0, pbc=(True, True, False))
    mobile = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 5.0], [2.5, 0.0, 5.0], [1.2, 2.1, 5.0], [1.2, 0.7, 7.0]],
        cell=slab.cell,
        pbc=slab.pbc,
        tags=[0, 0, 0, 1],
    )
    op_sheet = RattleMutation(
        {(78, 78): 1.5},
        n_top=4,
        system_type="surface_adsorbate",
        use_tags=True,
        split_core_tag=True,
        target_tags=[1],
        rng=default_rng(0),
    )
    assert _MutationContext.from_operator(op_sheet, slab, mobile).split_tag_zero is True

    op_sheet_nosplit = RattleMutation(
        {(78, 78): 1.5},
        n_top=4,
        system_type="surface_adsorbate",
        use_tags=True,
        split_core_tag=False,
        target_tags=[1],
        rng=default_rng(0),
    )
    assert (
        _MutationContext.from_operator(op_sheet_nosplit, slab, mobile).split_tag_zero
        is False
    )

    op_cluster = RattleMutation(
        {(78, 78): 1.5},
        n_top=4,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        split_core_tag=True,
        target_tags=[1],
        rng=default_rng(0),
    )
    assert (
        _MutationContext.from_operator(op_cluster, Atoms(), mobile).split_tag_zero
        is False
    )


def test_analytical_axis_clearance_shift_non_clashing_and_clashing() -> None:
    pt, axis, blmin = np.array([78]), np.array([0.0, 0.0, 1.0]), {(78, 78): 2.0}
    shift = lambda m, s: _analytical_axis_clearance_shift(  # noqa: E731
        np.array([m]), pt, np.array([s]), pt, axis, blmin, margin=0.05
    )
    assert shift([0.0, 0.0, 0.0], [0.0, 0.0, 5.0]) == 0.0
    assert shift([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]) == pytest.approx(3.05)
    assert shift([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]) == pytest.approx(1.05)


@pytest.mark.parametrize("bad_n_top", [-1, 4])
def test_split_slab_and_mobile_rejects_out_of_bounds_n_top(bad_n_top: int) -> None:
    atoms = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 2.2, 0]])
    with pytest.raises(SCGOValidationError, match="out of bounds"):
        split_slab_and_mobile(atoms, bad_n_top)


def test_mirror_mutation_does_not_evaluate_identical_unshifted_pose_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    atoms = Atoms(
        "Pt3O",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.2, 0.0], [1.1, 2.1, 0.5], [0.0, 0.0, 12.0]],
        cell=[20.0, 20.0, 24.0],
        pbc=False,
        tags=[0, 0, 0, 1],
    )
    seen: list[np.ndarray] = []

    def _record_clash(_s: Any, pos: np.ndarray, **_kw: Any) -> bool:
        seen.append(pos.copy())
        return True

    monkeypatch.setattr(_MutationContext, "mobile_clashes_pos", _record_clash)
    MirrorMutation(
        blmin_for_atoms(atoms),
        len(atoms),
        "gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[0],
        max_tries=8,
        rng=default_rng(0),
    ).mutate(atoms)
    assert len(seen) >= 2
    assert all(
        not np.allclose(seen[i], seen[j], atol=1e-10)
        for i in range(len(seen))
        for j in range(i + 1, len(seen))
    )


def test_rotational_3atom_gas_changes_internals_and_linear_co2_no_identity() -> None:
    from scipy.spatial.distance import pdist

    pt3 = Atoms("Pt3", positions=[[0, 0, 0], [2.6, 0, 0], [1.0, 2.3, 0]], cell=[16] * 3)
    moved = RotationalMutation(
        blmin_for_atoms(pt3, 0.5),
        "gas_cluster",
        n_top=3,
        test_dist_to_slab=False,
        rng=default_rng(0),
    ).mutate(pt3)
    assert moved is not None
    assert not np.allclose(
        np.sort(pdist(moved.positions)), np.sort(pdist(pt3.positions)), atol=1e-5
    )

    slab = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.8, 0, 0], [0, 2.8, 0], [2.8, 2.8, 0]],
        cell=[10.0, 10.0, 20.0],
        pbc=[True, True, False],
    )
    co2 = Atoms(
        "OCO",
        positions=[[1.4, 1.4, 2.0], [1.4, 1.4, 3.16], [1.4, 1.4, 4.32]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = slab + co2
    combined.set_tags([0, 0, 0, 0, 1, 1, 1])
    blmin = blmin_for_atoms(combined)
    outs = [
        out
        for seed in range(6)
        if (
            out := RotationalMutation(
                blmin,
                "surface_adsorbate",
                n_top=3,
                use_tags=True,
                target_tags=[1],
                fraction=1.0,
                min_angle=0.5,
                test_dist_to_slab=True,
                rng=default_rng(seed),
            ).mutate(combined.copy())
        )
        is not None
    ]
    assert outs
    assert all(
        not np.allclose(o.positions[4:], combined.positions[4:], atol=1e-5)
        for o in outs
    )


def test_rattle_few_atom_kick_stretches_short_steps_when_strength_le_floor(
    pt4_tetrahedron: Atoms,
) -> None:
    atoms = pt4_tetrahedron.copy()
    mut = RattleMutation(
        blmin_for_atoms(atoms, 0.2),
        len(atoms),
        "gas_cluster",
        test_dist_to_slab=False,
        rng=default_rng(0),
    )
    out = mut.mutate_few_atom_kick(
        atoms, n_atoms=1, kick_strength=0.05, min_displacement=0.6, max_tries=4
    )
    assert out is not None
    delta = out.positions - atoms.positions
    assert (
        float(np.max(np.linalg.norm(delta - np.median(delta, axis=0), axis=1)))
        >= 0.6 - 1e-6
    )


def test_allow_cluster_fragmentation_propagates_to_all_standard_operators() -> None:
    comp = ["Au", "Au", "Pt", "Pt"]
    blmin = build_blmin_from_zs([atomic_numbers[s] for s in comp], ratio=0.7)
    ops, _ = create_mutation_operators(
        comp,
        len(comp),
        blmin,
        rng=default_rng(0),
        system_type="gas_cluster",
        allow_cluster_fragmentation=True,
    )
    assert ops and all(
        bool(getattr(op, "allow_disconnected_mobile", False)) for op in ops
    )


def test_rattle_use_tags_preserves_rigid_moieties_on_gas_cluster() -> None:
    """Rattle & AnisotropicRattle with use_tags=True on gas_cluster must not shatter rigid tags."""
    single_oh = Atoms(
        "OH", positions=[[0, 0, 0], [0, 0, 0.96]], cell=[12] * 3, tags=[1, 1]
    )
    blmin_oh = blmin_for_atoms(single_oh)
    for cls in (RattleMutation, AnisotropicRattleMutation):
        op = cls(
            blmin_oh,
            2,
            "gas_cluster",
            use_tags=True,
            test_dist_to_slab=False,
            rng=default_rng(0),
        )
        assert op.mutate(single_oh.copy()) is None

    two_oh = Atoms(
        "OHOH",
        positions=[[0, 0, 0], [0, 0, 0.96], [2.4, 0, 0], [2.4, 0, 0.96]],
        cell=[14] * 3,
        tags=[1, 1, 2, 2],
    )
    for cls in (RattleMutation, AnisotropicRattleMutation):
        op = cls(
            blmin_for_atoms(two_oh),
            4,
            "gas_cluster",
            use_tags=True,
            test_dist_to_slab=False,
            rng=default_rng(1),
        )
        op.allow_disconnected_mobile = True
        out = op.mutate(two_oh.copy())
        assert out is not None
        assert out.get_distance(0, 1) == pytest.approx(0.96, abs=1e-6)
        assert out.get_distance(2, 3) == pytest.approx(0.96, abs=1e-6)


def test_projection_shift_averaging_and_iterative_tag_aware_reconnection() -> None:
    """Rigid-moiety shifts are averaged (not over-accumulated) and >=3 fragments reconnect preserving tags."""
    # 1) 4-atom rigid tag=1 moiety clashing simultaneously with slab -> 1-step shift is averaged, not 4x!
    slab = Atoms("Pt4", positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]])
    mob = np.array([[0, 0, 1.0], [2, 0, 1.0], [0, 2, 1.0], [2, 2, 1.0]])
    blmin = {(78, 78): 2.0}
    proj = project_steric_and_connectivity(
        mob,
        np.full(4, 78, dtype=int),
        blmin,
        tags=np.ones(4, dtype=int),
        use_tags=True,
        split_tag_zero=False,
        slab=slab,
        test_dist_to_slab=True,
        max_steps=1,
        margin=0.0,
        max_displacement=20.0,
    )
    # Each atom needs +1.0 A along z; averaged over 4 atoms -> z == 2.0 (not 5.0!)
    np.testing.assert_allclose(proj[:, 2], 2.0, atol=1e-6)

    # 2) Three disconnected components (Pt2 core + two stretched OH moieties) reconnect iteratively
    # while keeping intra-tag O-H distances unchanged.
    three_comp = Atoms(
        "Pt2OHOH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [
                7.0,
                0.0,
                1.6,
            ],  # intentionally > OH cutoff to verify tag-edge preservation
            [-5.0, 0.0, 0.0],
            [-5.0, 0.0, 1.6],
        ],
        cell=[25, 25, 25],
        tags=[0, 0, 1, 1, 2, 2],
    )
    rec = project_steric_and_connectivity(
        three_comp.get_positions(),
        three_comp.get_atomic_numbers(),
        blmin_for_atoms(three_comp),
        cell=three_comp.cell,
        pbc=three_comp.pbc,
        tags=three_comp.get_tags(),
        use_tags=True,
        split_tag_zero=True,
        check_connectivity=True,
        max_steps=6,
        max_displacement=15.0,
    )
    assert np.linalg.norm(rec[3] - rec[2]) == pytest.approx(1.6, abs=1e-6)
    assert np.linalg.norm(rec[5] - rec[4]) == pytest.approx(1.6, abs=1e-6)
    # Both OH moieties pulled into bonding range of the Pt2 core.
    assert (
        float(np.min(np.linalg.norm(rec[2:4, None, :] - rec[None, :2, :], axis=2)))
        < 3.0
    )
    assert (
        float(np.min(np.linalg.norm(rec[4:6, None, :] - rec[None, :2, :], axis=2)))
        < 3.0
    )


def test_permutation_and_shell_swap_track_last_attempt_count() -> None:
    alloy = Atoms(
        "AuPt3",
        positions=[[0, 0, 0], [2.6, 0, 0], [1.3, 2.25, 0], [1.3, 0.75, 2.1]],
        cell=[15, 15, 15],
    )
    blmin = blmin_for_atoms(alloy)
    for op in (
        PermutationMutation(4, "gas_cluster", blmin=blmin, rng=default_rng(0)),
        ShellSwapMutation(4, "gas_cluster", blmin=blmin, rng=default_rng(0)),
    ):
        op.last_attempt_count = 99
        out = op.mutate(alloy.copy())
        assert out is not None
        assert sorted(out.get_chemical_symbols()) == sorted(
            alloy.get_chemical_symbols()
        )
        assert 1 <= op.last_attempt_count < 99
        # Single-species early exit resets counter to 0.
        assert op.mutate(pt4_td_atoms()) is None
        assert op.last_attempt_count == 0


def test_reanchor_subset_preserves_vertical_adsorbate_moves_and_rescue_lift() -> None:
    """Proper-subset reanchoring does not pin adsorbate z; rescue lift does not snap down."""
    from scgo.ase_ga_patches.mutations._context import (
        _MutationContext,
        _rescue_best_candidate,
    )
    from scgo.ase_ga_patches.mutations._geometry import _reanchor_positions_to_slab

    slab = build_pt111_slab(size=(2, 2, 1), vacuum=10.0, pbc=[True, True, False])
    z_top = float(np.max(slab.positions[:, 2]))
    parent_pos = np.array(
        [
            [1.0, 1.0, z_top + 2.2],
            [3.6, 1.0, z_top + 2.2],
            [2.3, 2.2, z_top + 4.4],
            [2.3, 2.2, z_top + 5.36],
        ]
    )
    ads_mask = np.array([False, False, True, True])

    # Vertical upward move of adsorbate subset must NOT be erased back to parent_pos[ads_mask].
    raised = parent_pos.copy()
    raised[ads_mask, 2] += 0.35
    out_raised = _reanchor_positions_to_slab(
        parent_pos, raised, slab, 2, movable_mask=ads_mask
    )
    np.testing.assert_allclose(out_raised[ads_mask, 2], raised[ads_mask, 2], atol=1e-12)

    # Pivoting H below O (still above global core floor) must NOT shift O off its binding site.
    pivoted = parent_pos.copy()
    pivoted[3, 2] = parent_pos[2, 2] - 0.8
    out_pivoted = _reanchor_positions_to_slab(
        parent_pos, pivoted, slab, 2, movable_mask=ads_mask
    )
    np.testing.assert_allclose(out_pivoted[2], pivoted[2], atol=1e-12)

    # Dropping below global mobile floor lifts back to global floor (not subset floor).
    dropped = parent_pos.copy()
    dropped[ads_mask, 2] = z_top + 1.0
    out_dropped = _reanchor_positions_to_slab(
        parent_pos, dropped, slab, 2, movable_mask=ads_mask
    )
    assert float(np.min(out_dropped[ads_mask, 2])) == pytest.approx(
        float(np.min(parent_pos[:, 2]))
    )

    # Full-mobile (movable_mask=None) still pins to parent floor.
    full_raised = parent_pos.copy()
    full_raised[:, 2] += 1.0
    out_full = _reanchor_positions_to_slab(parent_pos, full_raised, slab, 2)
    assert float(np.min(out_full[:, 2])) == pytest.approx(
        float(np.min(parent_pos[:, 2]))
    )

    # _rescue_best_candidate(..., surface_mode="lift") must not snap repaired positions down.
    mobile = Atoms(
        "Pt2OH",
        positions=parent_pos,
        cell=slab.cell,
        pbc=slab.pbc,
        tags=[0, 0, 1, 1],
    )
    blmin = blmin_for_atoms(slab + mobile, ratio=0.6)
    op = MirrorMutation(
        blmin,
        n_top=len(mobile),
        system_type="surface_cluster_adsorbate",
        use_tags=True,
        target_tags=[1],
        rng=default_rng(0),
    )
    ctx = _MutationContext.from_operator(op, slab, mobile)
    # Place OH slightly clashing with slab -> rescue lifts clear of slab without reanchoring down.
    bad_pos = parent_pos.copy()
    bad_pos[2] = [slab.positions[0, 0], slab.positions[0, 1], z_top + 0.4]
    bad_pos[3] = [slab.positions[0, 0], slab.positions[0, 1], z_top + 1.36]
    rescued = _rescue_best_candidate(
        ctx,
        [(True, bad_pos)],
        movable_mask=ads_mask,
        surface_mode="lift",
        try_fast_reconnect=False,
    )
    if rescued is not None:
        assert not ctx.slab_clashes_pos(rescued.get_positions())


def test_rotational_skips_periodic_sheet_and_twists_split_core() -> None:
    """RotationalMutation skips tag==0 on periodic slabs and twists when split_core_tag=True."""
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=10.0, pbc=[True, True, False])
    slab.set_tags(np.zeros(len(slab), dtype=int))
    blmin_slab = blmin_for_atoms(slab, ratio=0.5)
    rot_sheet = RotationalMutation(
        blmin_slab,
        n_top=4,
        system_type="surface",
        use_tags=True,
        rng=default_rng(0),
    )
    assert rot_sheet.mutate(slab.copy()) is None
    assert rot_sheet.mutate_twist(slab.copy()) is None

    # Core-targeted RotationalMutation with split_core_tag=True twists core internals
    # rather than rigidly rotating the whole core.
    atoms = _tagged_core_adsorbate()
    core_dists_before = np.sort(atoms[:4].get_all_distances().ravel())
    rot_core = RotationalMutation(
        PERMISSIVE_BLMIN,
        n_top=len(atoms),
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        split_core_tag=True,
        target_tags=[0],
        rng=default_rng(1),
    )
    out = rot_core.mutate(atoms.copy())
    assert out is not None
    core_dists_after = np.sort(out[:4].get_all_distances().ravel())
    assert not np.allclose(core_dists_after, core_dists_before, atol=1e-5)


def test_in_plane_rotate_blocks_targeted_sheet_and_deduplicates_angles() -> None:
    """InPlaneRotateMutation refuses tag==0 on slab_is_search_target even with explicit target_tags."""
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=10.0, pbc=[True, True, False])
    z_top = float(np.max(slab.positions[:, 2]))
    oh = Atoms("OH", positions=[[1.0, 1.0, z_top + 2.0], [1.0, 1.0, z_top + 2.96]])
    full = slab + oh
    tags = np.zeros(len(full), dtype=int)
    tags[-2:] = 1
    full.set_tags(tags)
    blmin = blmin_for_atoms(full, ratio=0.5)

    for target_tags in ([0], [0, 1]):
        op = InPlaneRotateMutation(
            blmin,
            n_top=6,
            system_type="surface_adsorbate",
            use_tags=True,
            target_tags=target_tags,
            rng=default_rng(0),
        )
        assert op.mutate(full.copy()) is None

    # Angle deduplication when min_angle == pi.
    op_pi = InPlaneRotateMutation(
        blmin,
        n_top=6,
        system_type="surface_cluster",
        min_angle=float(np.pi),
        rng=default_rng(0),
    )
    angles = op_pi._candidate_angles()
    assert len(angles) == 1
    assert angles[0] == pytest.approx(float(np.pi))

    # Full-circle sampling: random first candidate spans [ma, 2*pi - ma] including > pi.
    ma = 0.25
    hi = 2.0 * float(np.pi) - ma
    first_angles = [
        InPlaneRotateMutation(
            blmin,
            n_top=6,
            system_type="surface_cluster",
            min_angle=ma,
            rng=default_rng(seed),
        )._candidate_angles()[0]
        for seed in range(25)
    ]
    assert all(ma <= ang <= hi for ang in first_angles)
    assert any(ang > float(np.pi) for ang in first_angles)
    assert any(ang < float(np.pi) for ang in first_angles)


@pytest.mark.parametrize(
    ("system_type", "expect_accepted"),
    [("surface_cluster", True), ("gas_cluster", False)],
)
def test_validate_mutant_connectivity_falls_back_to_system_type_mic(
    system_type: Any, expect_accepted: bool
) -> None:
    """Creators without _policy (e.g. symmetry ops) use uses_surface(system_type) for MIC."""
    from types import SimpleNamespace

    from scgo.ase_ga_patches.mutations._operator_base import (
        validate_mutant_symmetry_and_connectivity,
    )

    parent = Atoms(
        "Pt2",
        positions=[[1.0, 5.0, 5.0], [3.5, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    # Straddles x=0/10 boundary: MIC distance = 2.4 A (connected), Cartesian = 7.6 A (disconnected).
    mutant = Atoms(
        "Pt2",
        positions=[[1.2, 5.0, 5.0], [8.8, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    creator = SimpleNamespace(system_type=system_type, n_top=2, target_point_group=None)
    out = validate_mutant_symmetry_and_connectivity(
        creator, parent, mutant, connectivity_prechecked=False
    )
    assert (out is not None) is expect_accepted


def test_shell_swap_and_permutation_prevent_cross_partition_swaps_and_all_mobile_slab() -> (
    None
):
    """split_core_tag=True blocks core<->adsorbate swaps; all-mobile alloy slab uses CN/z mode."""
    # 1) Core Pt2 (tag=0) + monatomic O (tag=1): cross-partition swap must be forbidden.
    atoms = Atoms(
        "Pt2O",
        positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 0.0, 2.0]],
        cell=[15, 15, 15],
        tags=[0, 0, 1],
    )
    blmin = blmin_for_atoms(atoms, ratio=0.5)
    for op in (
        PermutationMutation(
            3,
            "gas_cluster_adsorbate",
            use_tags=True,
            split_core_tag=True,
            blmin=blmin,
            rng=default_rng(0),
        ),
        ShellSwapMutation(
            3,
            "gas_cluster_adsorbate",
            use_tags=True,
            split_core_tag=True,
            blmin=blmin,
            rng=default_rng(0),
        ),
    ):
        assert op.mutate(atoms.copy()) is None

    # 2) PermutationMutation skips coincident-centroid swaps.
    coinc = Atoms(
        "Pt2Au2",
        positions=[
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        cell=[15, 15, 15],
        tags=[1, 1, 2, 2],
    )
    perm_coinc = PermutationMutation(
        4,
        "gas_cluster",
        use_tags=True,
        blmin=blmin_for_atoms(coinc, ratio=0.5),
        rng=default_rng(0),
    )
    assert perm_coinc.mutate(coinc.copy()) is None

    # 3) All-mobile alloy slab (len(slab) == 0, n_top == len(alloy_slab)) uses CN/z exposure.
    alloy_slab = build_pt111_slab(size=(2, 2, 3), vacuum=10.0, pbc=[True, True, False])
    syms = list(alloy_slab.get_chemical_symbols())
    syms[0] = "Au"  # buried bottom-layer atom
    alloy_slab.set_chemical_symbols(syms)
    ss = ShellSwapMutation(
        n_top=len(alloy_slab),
        system_type="surface",
        blmin=blmin_for_atoms(alloy_slab, ratio=0.5),
        rng=default_rng(0),
    )
    out = ss.mutate(alloy_slab.copy())
    assert out is not None
    assert float(out.positions[0, 2]) > float(alloy_slab.positions[0, 2])


def test_rattle_skips_identity_trials_and_breathing_clamps_narrow_bounds_and_centers() -> (
    None
):
    """Rattle skips zero-step identity trials; Breathing handles narrow bounds and centers gas."""
    # Rattle with strength=0 produces identity trials -> must return None (not identity copy).
    cluster = pt4_td_atoms()
    cluster.translate([3.0, 2.0, -1.0])
    blmin = blmin_for_atoms(cluster, ratio=0.5)
    rattle_zero = RattleMutation(
        blmin,
        n_top=len(cluster),
        system_type="gas_cluster",
        rattle_strength=0.0,
        rng=default_rng(0),
    )
    assert rattle_zero.mutate(cluster.copy()) is None

    # Breathing with narrow bounds [0.97, 1.03] < default min_scale_delta=0.05 must succeed
    # AND center the gas-phase cluster in the cell.
    breath = BreathingMutation(
        blmin,
        n_top=len(cluster),
        system_type="gas_cluster",
        scale_min=0.97,
        scale_max=1.03,
        rng=default_rng(0),
    )
    out = breath.mutate(cluster.copy())
    assert out is not None
    box_center = 0.5 * np.sum(np.asarray(out.get_cell(), dtype=float), axis=0)
    bbox_center = 0.5 * (np.min(out.positions, axis=0) + np.max(out.positions, axis=0))
    np.testing.assert_allclose(bbox_center, box_center, atol=1e-6)


def test_lift_positions_clear_of_slab_does_not_teleport_non_overlapping_overhang() -> (
    None
):
    """Overhanging mobile atom above the slab with no 3D overlap stays at its z."""
    from scgo.ase_ga_patches.mutations._projection import lift_positions_clear_of_slab

    slab = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=[True, True, False],
    )
    # Atom 0 sits well above the slab (z=4.0); atom 1 sits below z_top but far away in y.
    mob_pos = np.array([[0.0, 0.0, 4.0], [0.0, 6.0, -0.5]], dtype=float)
    mob_nums = np.array([78, 78], dtype=int)
    blmin = blmin_for_atoms(slab, ratio=0.7)
    lifted = lift_positions_clear_of_slab(
        mob_pos, mob_nums, slab, blmin, surface_normal_axis=2
    )
    np.testing.assert_allclose(lifted, mob_pos, atol=1e-12)


def test_rattle_ray_backtrack_succeeds_first_try_and_c1_draw_skips_symmetry() -> None:
    """Analytical ray scaling accepts packed multi-atom rattle quickly; C1 tag skips symmetry ops."""
    from scgo.algorithms.ga_operators import (
        create_mutation_operators,
        draw_successful_mutation,
    )
    from scgo.initialization import create_initial_cluster
    from scgo.symmetry.metadata import TAG_POINT_GROUP

    pt20 = create_initial_cluster(
        ["Pt"] * 20, rng=np.random.default_rng(7), mode="random_spherical", vacuum=10.0
    )
    rattle = RattleMutation(
        blmin_for_atoms(pt20),
        20,
        system_type="gas_cluster",
        rng=np.random.default_rng(0),
    )
    attempts = []
    for seed in range(10):
        rattle.rng = np.random.default_rng(seed)
        out = rattle.mutate(pt20)
        assert out is not None and len(out) == len(pt20)
        assert np.all(np.isfinite(out.get_positions()))
        attempts.append(rattle.last_attempt_count)
    assert float(np.mean(attempts)) <= 2.0

    # C1-tagged parent must skip unconstrained symmetry_fragment / symmetry_operator upfront.
    ops, nm = create_mutation_operators(
        ["Pt"] * 4, 4, blmin_for_atoms(pt20[:4]), rng=np.random.default_rng(0)
    )
    idx_to_name = {i: n for n, i in nm.items()}
    weights = [0.0] * len(ops)
    weights[nm["rattle"]] = 0.2
    weights[nm["symmetry_fragment"]] = 0.4
    weights[nm["symmetry_operator"]] = 0.4
    draw_rng = np.random.default_rng(0)
    c1_parent = pt20[:4].copy()
    c1_parent.info.setdefault("key_value_pairs", {})[TAG_POINT_GROUP] = "C1"
    for _ in range(10):
        child, tried = draw_successful_mutation(
            ops, weights, draw_rng, c1_parent, idx_to_name
        )
        assert child is not None and len(child) == len(c1_parent)
        assert tried == ["rattle"]


def test_rattle_bare_surface_does_not_rigidly_seat_periodic_mobile_slab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RattleMutation on bare surface (slab_is_search_target=True) skips rigid layer seating."""
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.surface.presets import make_n_doped_graphite_surface_config

    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    slab = cfg.slab.copy()
    n_fixed = int(part.n_fixed)
    n_mobile = int(part.n_mobile_slab)
    assert n_fixed > 0 and n_mobile > 2

    seat_calls: list[str] = []
    real_place = _MutationContext.apply_surface_placement

    def _spy_place(self: Any, *args: Any, **kwargs: Any) -> Any:
        seat_calls.append(str(kwargs.get("mode", "seat")))
        return real_place(self, *args, **kwargs)

    monkeypatch.setattr(_MutationContext, "apply_surface_placement", _spy_place)

    blmin = build_blmin_from_zs(slab.numbers, ratio=0.6)
    mut = RattleMutation(
        blmin,
        n_top=n_mobile,
        system_type="surface",
        rattle_strength=0.15,
        rattle_prop=0.15,
        rng=np.random.default_rng(7),
    )
    out = mut.mutate(slab.copy())
    assert out is not None
    assert seat_calls == []
    np.testing.assert_allclose(
        out.positions[:n_fixed], slab.positions[:n_fixed], atol=1e-12
    )
    mob_dz = np.abs(out.positions[n_fixed:, 2] - slab.positions[n_fixed:, 2])
    # At least one mobile atom moved, while unperturbed mobile slab atoms kept exact z.
    assert np.any(
        np.linalg.norm(out.positions[n_fixed:] - slab.positions[n_fixed:], axis=1)
        > 1e-3
    )
    assert int(np.sum(mob_dz < 1e-12)) >= n_mobile // 2


def test_ga_mutation_projection_array_sheared_cell_and_crossover_regressions() -> None:
    """Tilted slab lift, mirror/breathing/crossover array preservation, sheared clash, axis=0 rattle, breathing drag."""
    from ase.build import fcc111
    from ase.constraints import FixAtoms

    from scgo.algorithms.search_context import _restore_frozen_core_frame
    from scgo.ase_ga_patches._slab_clash import SlabClashChecker
    from scgo.ase_ga_patches.cutandsplicepairing import CutAndSplicePairing
    from scgo.ase_ga_patches.mutations._projection import (
        lift_positions_clear_of_slab,
        project_steric_and_connectivity,
    )
    from scgo.ase_ga_patches.mutations.breathing import BreathingMutation
    from scgo.ase_ga_patches.mutations.mirror import MirrorMutation
    from scgo.ase_ga_patches.mutations.rattle import RattleMutation
    from scgo.initialization.atomic_radii import build_blmin_from_zs
    from scgo.utils.geometric_prefilter import fails_fast_geometric_prefilter

    # Tilted c-vector lift respects |c_z|; n_mobile=1 projection exits cleanly.
    tilted_slab = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 8.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [17.3205, 0.0, 10.0]],
        pbc=(True, True, False),
    )
    lifted = lift_positions_clear_of_slab(
        np.array([[0.0, 0.0, 8.5]]),
        np.array([78]),
        tilted_slab,
        {(78, 78): 2.5},
        surface_normal_axis=2,
    )
    assert lifted[0, 2] == pytest.approx(8.5)
    assert np.allclose(
        project_steric_and_connectivity(
            np.array([[0.0, 0.0, 0.0]]),
            np.array([78]),
            {(78, 78): 2.0},
            check_connectivity=True,
        ),
        [[0.0, 0.0, 0.0]],
    )

    # Mirror/breathing preserve per-atom arrays; core-subset breathing drags attached adsorbates.
    parent = Atoms(
        "Pt3OH",
        positions=[
            [1.0, 1.0, 1.0],
            [3.6, 1.0, 1.0],
            [2.3, 3.2, 1.0],
            [2.3, 1.8, 3.0],
            [2.3, 1.8, 3.96],
        ],
        cell=[16.0, 16.0, 16.0],
        pbc=False,
        tags=[0, 0, 0, 1, 1],
    )
    magmoms = np.array([1.1, 1.2, 1.3, 0.4, 0.1])
    charges = np.array([0.2, -0.1, 0.0, -0.5, 0.4])
    parent.set_initial_magnetic_moments(magmoms)
    parent.set_initial_charges(charges)
    blmin = build_blmin_from_zs([1, 8, 78], ratio=0.5)

    mchild = MirrorMutation(
        blmin,
        n_top=5,
        system_type="gas_cluster_adsorbate",
        use_tags=True,
        target_tags=[0],
        rng=np.random.default_rng(0),
    ).mutate(parent)
    assert mchild is not None
    assert np.allclose(
        0.5 * (mchild.positions.min(axis=0) + mchild.positions.max(axis=0)),
        [8.0, 8.0, 8.0],
        atol=1e-9,
    )
    assert np.allclose(mchild.get_initial_magnetic_moments(), magmoms)
    assert np.allclose(mchild.get_initial_charges(), charges)

    bchild = BreathingMutation(
        blmin,
        n_top=5,
        system_type="gas_cluster_adsorbate",
        target_tags=[0],
        rng=np.random.default_rng(2),
    ).mutate(parent)
    assert bchild is not None
    assert np.allclose(bchild.get_initial_magnetic_moments(), magmoms)
    assert bchild.get_distance(3, 4) == pytest.approx(0.96, abs=1e-6)
    assert not np.allclose(bchild.positions[3], parent.positions[3])

    # Frozen core restore translates whole cluster back to reference core.
    ref = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    f_atoms = Atoms(
        "Pt2H", positions=[[5.0, 5.0, 5.0], [7.5, 5.0, 5.0], [6.2, 5.0, 7.0]]
    )
    f_atoms.set_constraint(FixAtoms(indices=[0, 1]))
    _restore_frozen_core_frame(
        f_atoms, n_slab=0, reference_core_positions=ref, surface_mode=False
    )
    assert np.allclose(f_atoms.positions[:2], ref)
    assert np.allclose(f_atoms.positions[2], [1.2, 0.0, 2.0])

    # Sheared 2D cell clash check & surface_normal_axis=0 rattle & crossover magmoms.
    cell = np.array([[5.0, 0.0, 0.0], [15.0, 4.0, 0.0], [0.0, 0.0, 20.0]])
    s_pt = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=cell, pbc=[True, True, False])
    bl_pt = build_blmin_from_zs([78], ratio=0.7)
    assert SlabClashChecker(
        s_pt.get_atomic_numbers(),
        s_pt.get_positions(),
        np.asarray(s_pt.cell, dtype=float),
        np.asarray(s_pt.pbc, dtype=bool),
        bl_pt,
    ).is_too_close(np.array([78]), np.array([[0.5, 4.0, 5.0]]))
    assert fails_fast_geometric_prefilter(
        s_pt
        + Atoms("Pt", positions=[[0.5, 4.0, 5.0]], cell=cell, pbc=[True, True, False]),
        bl_pt,
        n_slab=1,
        use_mic=True,
    )

    slab_z = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    perm = [2, 0, 1]
    slab_x = slab_z.copy()
    slab_x.set_cell(np.asarray(slab_z.cell)[np.ix_(perm, perm)], scale_atoms=False)
    slab_x.set_positions(slab_z.positions[:, perm])
    slab_x.set_pbc((False, True, True))
    x_top = float(np.max(slab_x.positions[:, 0]))
    y_c, z_c = np.mean(slab_x.positions[:, 1:], axis=0)
    mob = Atoms(
        "Pt2",
        positions=[[x_top + 2.3, y_c, z_c], [x_top + 2.3, y_c + 2.6, z_c]],
        cell=slab_x.cell,
        pbc=slab_x.pbc,
    )
    mut = RattleMutation(
        bl_pt,
        n_top=2,
        system_type="surface_cluster",
        surface_normal_axis=0,
        rng=np.random.default_rng(0),
    ).mutate(slab_x + mob)
    assert mut is not None
    assert np.allclose(mut.positions[: len(slab_x)], slab_x.positions)
    assert float(np.min(mut.positions[len(slab_x) :, 0])) > x_top

    z_top = float(np.max(slab_z.positions[:, 2]))
    cx, cy = np.mean(slab_z.positions[:, :2], axis=0)
    mob1 = Atoms(
        "Pt4",
        positions=[
            [cx - 1.3, cy - 1.3, z_top + 2.4],
            [cx + 1.3, cy - 1.3, z_top + 2.4],
            [cx - 1.3, cy + 1.3, z_top + 2.4],
            [cx + 1.3, cy + 1.3, z_top + 2.4],
        ],
        cell=slab_z.cell,
        pbc=slab_z.pbc,
    )
    mob2 = Atoms(
        "Pt4",
        positions=[
            [cx - 1.3, cy, z_top + 2.4],
            [cx + 1.3, cy, z_top + 2.4],
            [cx, cy - 1.3, z_top + 4.4],
            [cx, cy + 1.3, z_top + 4.4],
        ],
        cell=slab_z.cell,
        pbc=slab_z.pbc,
    )
    p1, p2 = slab_z + mob1, slab_z + mob2
    expected_mag = np.concatenate([np.full(len(slab_z), 1.25), np.full(len(mob1), 0.5)])
    p1.set_initial_magnetic_moments(expected_mag)
    p2.set_initial_magnetic_moments(expected_mag)
    cchild = CutAndSplicePairing(
        slab=slab_z,
        n_top=len(mob1),
        blmin=bl_pt,
        system_type="surface_cluster",
        rng=np.random.default_rng(7),
    ).cross(p1, p2)
    assert cchild is not None
    assert np.allclose(cchild.get_initial_magnetic_moments(), expected_mag)
