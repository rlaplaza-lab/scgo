"""TorchSim point-group projection survives in-flight batch filtering."""

from __future__ import annotations

import pytest
import torch

from scgo.calculators.torchsim_constraints import TorchSimPointGroupProjection

pytestmark = pytest.mark.requires_molsymm


def test_select_constraint_keeps_remaining_system() -> None:
    """Dropping the first system must rebuild a projection for the second."""
    zs_a = [78, 78, 78, 78]  # Pt4
    zs_b = [78, 78, 78, 78, 78, 78]  # Pt6
    constraint = TorchSimPointGroupProjection(
        [zs_a, zs_b],
        "Td",
        tol=1e-2,
        system_offsets=[0, len(zs_a)],
    )
    n_atoms = len(zs_a) + len(zs_b)
    atom_mask = torch.zeros(n_atoms, dtype=torch.bool)
    atom_mask[len(zs_a) :] = True
    system_mask = torch.tensor([False, True])

    kept = constraint.select_constraint(atom_mask, system_mask)
    assert kept is not None
    assert isinstance(kept, TorchSimPointGroupProjection)
    assert kept.atomic_numbers == [zs_b]
    assert kept.system_offsets == [0]
    assert kept.point_group == "Td"


def test_select_constraint_returns_none_when_empty() -> None:
    constraint = TorchSimPointGroupProjection(
        [[78, 78]],
        "Dinfh",
        tol=1e-2,
        system_offsets=[0],
    )
    atom_mask = torch.zeros(2, dtype=torch.bool)
    system_mask = torch.tensor([False])
    assert constraint.select_constraint(atom_mask, system_mask) is None


def test_heterogeneous_batch_reindex_merge_and_select() -> None:
    """Heterogeneous batches (system 0 unconstrained, system 1 constrained) track system_idx."""
    zs_b = [78, 78, 78, 78]  # Pt4
    zs_c = [78, 78, 78, 78, 78, 78]  # Pt6

    # System 0 has 3 unconstrained atoms; system 1 is constrained at atom offset 3.
    pg_sys1 = TorchSimPointGroupProjection(
        [zs_b],
        "Td",
        tol=1e-2,
        system_offsets=[0],
        system_idx=[0],
    ).reindex(atom_offset=3, system_offset=1)
    assert pg_sys1.system_offsets == [3]
    assert pg_sys1.system_idx.tolist() == [1]

    # System 2 is also constrained at atom offset 7.
    pg_sys2 = TorchSimPointGroupProjection(
        [zs_c],
        "Td",
        tol=1e-2,
        system_offsets=[0],
        system_idx=[0],
    ).reindex(atom_offset=7, system_offset=2)
    merged = TorchSimPointGroupProjection.merge([pg_sys1, pg_sys2])
    assert merged.system_offsets == [3, 7]
    assert merged.system_idx.tolist() == [1, 2]
    assert merged.atomic_numbers == [zs_b, zs_c]

    # select_sub_constraint matches via system_idx (system 0 -> None, system 1 -> local 0).
    assert merged.select_sub_constraint(torch.tensor([0, 1, 2]), sys_idx=0) is None
    sub1 = merged.select_sub_constraint(torch.tensor([3, 4, 5, 6]), sys_idx=1)
    assert sub1 is not None
    assert isinstance(sub1, TorchSimPointGroupProjection)
    assert sub1.atomic_numbers == [zs_b]
    assert sub1.system_offsets == [0]
    assert sub1.system_idx.tolist() == [0]

    # Dropping system 0 (unconstrained) and system 2 leaves system 1 packed to system 0, offset 0.
    atom_mask = torch.zeros(13, dtype=torch.bool)
    atom_mask[3:7] = True
    system_mask = torch.tensor([False, True, False])
    selected = merged.select_constraint(atom_mask, system_mask)
    assert selected is not None
    assert isinstance(selected, TorchSimPointGroupProjection)
    assert selected.atomic_numbers == [zs_b]
    assert selected.system_offsets == [0]
    assert selected.system_idx.tolist() == [0]

    # Keeping only unconstrained system 0 drops the point-group constraint entirely.
    atom_mask_0 = torch.zeros(13, dtype=torch.bool)
    atom_mask_0[:3] = True
    assert (
        merged.select_constraint(atom_mask_0, torch.tensor([True, False, False]))
        is None
    )


def test_merge_rejects_heterogeneous_point_group_or_tol() -> None:
    """Merging projections with differing point_group or tol must raise."""
    from scgo.exceptions import SCGOValidationError

    c_td = TorchSimPointGroupProjection([[78, 78, 78, 78]], "Td", tol=1e-2)
    c_oh = TorchSimPointGroupProjection([[78, 78, 78, 78, 78, 78]], "Oh", tol=1e-2)
    c_td_tight = TorchSimPointGroupProjection([[78, 78, 78, 78]], "Td", tol=1e-3)

    with pytest.raises(SCGOValidationError, match="matching point_group and tol"):
        TorchSimPointGroupProjection.merge([c_td, c_oh])
    with pytest.raises(SCGOValidationError, match="matching point_group and tol"):
        TorchSimPointGroupProjection.merge([c_td, c_td_tight])


def test_point_group_projection_survives_permuted_simstate_slice_and_split() -> None:
    """Permuted SimState slicing must remap system_offsets and system_idx together."""
    torch_sim = pytest.importorskip("torch_sim")
    from ase import Atoms

    from scgo.calculators.torchsim_constraints import (
        build_torchsim_point_group_from_ase_batch,
    )

    assert build_torchsim_point_group_from_ase_batch([], "Td") is None
    s0 = Atoms(
        "Pt4",
        positions=[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
        cell=[14, 14, 14],
    )
    s1 = Atoms(
        "Pt6",
        positions=[[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]],
        cell=[16, 16, 16],
    )
    state = torch_sim.initialize_state([s0, s1], torch.device("cpu"), torch.float64)
    pg_batch = build_torchsim_point_group_from_ase_batch([s0, s1], "Td", tol=1e-1)
    assert pg_batch is not None
    state.constraints = [pg_batch]

    permuted = state[[1, 0]]
    sub0, sub1 = permuted.split()
    c0 = sub0.constraints[0]
    c1 = sub1.constraints[0]
    assert isinstance(c0, TorchSimPointGroupProjection)
    assert isinstance(c1, TorchSimPointGroupProjection)
    assert c0.atomic_numbers == [[78] * 6]
    assert c0.system_offsets == [0]
    assert c1.atomic_numbers == [[78] * 4]
    assert c1.system_offsets == [0]

    # Exercise adjust_positions (small Td perturbation + large symmetry-breaking fallback) and adjust_forces.
    pos_pert = sub1.positions.clone()
    pos_pert[0, 0] += 0.02
    c1.adjust_positions(sub1, pos_pert)
    pos_broken = sub1.positions.clone()
    pos_broken[0, 0] += 6.0
    c1.adjust_positions(sub1, pos_broken)
    assert torch.allclose(pos_broken, sub1.positions)
    forces = torch.ones_like(sub1.positions)
    c1.adjust_forces(sub1, forces)
    assert torch.allclose(
        forces.sum(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-8
    )
