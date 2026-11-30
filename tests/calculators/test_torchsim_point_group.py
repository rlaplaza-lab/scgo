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
