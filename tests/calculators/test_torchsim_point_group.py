"""TorchSim point-group projection batch filtering and cached Reynolds projection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms

torch = pytest.importorskip("torch")
torch_sim = pytest.importorskip("torch_sim")

from scgo.calculators.torchsim_constraints import (  # noqa: E402
    TorchSimPointGroupProjection,
    build_torchsim_point_group_from_ase_batch,
)
from scgo.symmetry.constraints import (  # noqa: E402
    PointGroupProjection,
    attach_point_group_constraint,
)
from tests.helpers import pt4_td_atoms  # noqa: E402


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


def test_select_constraint_returns_none_when_empty_or_out_of_bounds() -> None:
    constraint = TorchSimPointGroupProjection(
        [[78, 78]],
        "Dinfh",
        tol=1e-2,
        system_offsets=[0],
    )
    assert (
        constraint.select_constraint(
            torch.zeros(2, dtype=torch.bool), torch.tensor([False])
        )
        is None
    )
    # Out-of-bounds offset (end > mask.numel()) must be dropped rather than kept.
    oob = TorchSimPointGroupProjection(
        [[78, 78, 78, 78]],
        "Td",
        tol=1e-2,
        system_offsets=[3],
    )
    assert (
        oob.select_constraint(torch.ones(5, dtype=torch.bool), torch.tensor([True]))
        is None
    )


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
    unprojected = pos_pert.clone()
    c1.adjust_positions(sub1, pos_pert)
    assert not torch.allclose(pos_pert, unprojected)
    dists = torch.pdist(pos_pert)
    assert torch.allclose(dists, dists[0].expand_as(dists), rtol=0.0, atol=1e-10)
    pos_broken = sub1.positions.clone()
    pos_broken[0, 0] += 6.0
    c1.adjust_positions(sub1, pos_broken)
    assert torch.allclose(pos_broken, sub1.positions)
    forces = torch.ones_like(sub1.positions)
    c1.adjust_forces(sub1, forces)
    assert torch.allclose(
        forces.sum(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-8
    )


def test_cached_reynolds_projector_zero_molsymm_calls_under_large_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import molsymm

    td = pt4_td_atoms()
    attach_point_group_constraint(td, point_group="Td", tol=1e-3)
    proj = next(c for c in td.constraints if isinstance(c, PointGroupProjection))
    assert proj.get_removed_dof(td) == 11

    ts_proj = build_torchsim_point_group_from_ase_batch([td.copy()], "Td", tol=1e-3)
    assert ts_proj is not None

    def _forbid_molsymm(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Per-step projection must not call molsymm")

    monkeypatch.setattr(molsymm, "symmetrize", _forbid_molsymm)
    monkeypatch.setattr(molsymm, "analyze", _forbid_molsymm)

    proposed = td.get_positions().copy()
    proposed[0] += np.array([0.25, 0.15, 0.20])
    proposed_unproj = proposed.copy()
    proj.adjust_positions(td, proposed)
    assert not np.allclose(proposed, td.get_positions())
    assert not np.allclose(proposed, proposed_unproj)
    td.set_positions(proposed, apply_constraint=False)
    forces = np.array(
        [[1.2, -0.4, 0.8], [-0.3, 0.9, -0.5], [0.7, 0.2, -1.1], [-0.5, -0.6, 0.4]],
        dtype=np.float64,
    )
    forces_unproj = forces.copy()
    proj.adjust_forces(td, forces)
    assert not np.allclose(forces, 0.0)
    assert not np.allclose(forces, forces_unproj)

    class _DummyState:
        n_systems = 1
        device = torch.device("cpu")
        system_idx = torch.zeros(4, dtype=torch.long)
        n_atoms_per_system = torch.tensor([4], dtype=torch.long)
        positions = torch.tensor(pt4_td_atoms().get_positions(), dtype=torch.float64)

    st = _DummyState()
    assert int(ts_proj.get_removed_dof(st)[0].item()) == 11
    new_pos_t = st.positions.clone()
    new_pos_t[0] += torch.tensor([0.25, 0.15, 0.20], dtype=torch.float64)
    ts_proj.adjust_positions(st, new_pos_t)
    assert np.allclose(new_pos_t.numpy(), proposed, atol=1e-12)
    st.positions = new_pos_t
    forces_t = torch.tensor(
        [[1.2, -0.4, 0.8], [-0.3, 0.9, -0.5], [0.7, 0.2, -1.1], [-0.5, -0.6, 0.4]],
        dtype=torch.float64,
    )
    ts_proj.adjust_forces(st, forces_t)
    assert np.allclose(forces_t.numpy(), forces, atol=1e-12)


def test_torchsim_point_group_omits_failed_system_and_preserves_nan() -> None:
    """Mixed batch retains valid PG systems while omitting failed ones; NaN forces stay NaN."""
    valid_td = pt4_td_atoms()
    asymmetric = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.4, 0.1, 0.0], [0.2, 3.1, 0.4], [1.1, 0.7, 4.2]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )

    # All-failing batch returns None.
    assert (
        build_torchsim_point_group_from_ase_batch(
            [asymmetric],
            point_group="Oh",
            tol=1e-2,
            device=torch.device("cpu"),
        )
        is None
    )

    # Mixed batch retains valid_td (system 0) and omits asymmetric (system 1).
    mixed = build_torchsim_point_group_from_ase_batch(
        [valid_td, asymmetric],
        point_group="Td",
        tol=1e-2,
        device=torch.device("cpu"),
    )
    assert mixed is not None
    assert mixed.system_idx.tolist() == [0]
    assert mixed.system_offsets == [0]
    assert mixed.atomic_numbers == [[78, 78, 78, 78]]

    # Non-finite forces must never be zeroed into false fmax == 0 convergence,
    # while a finite Td system in the same batch is actively projected.
    valid_batch = build_torchsim_point_group_from_ase_batch(
        [valid_td.copy(), valid_td.copy()],
        point_group="Td",
        tol=1e-2,
        device=torch.device("cpu"),
    )
    assert valid_batch is not None
    state = torch_sim.initialize_state(
        [valid_td.copy(), valid_td.copy()], torch.device("cpu"), torch.float64
    )
    forces = torch.ones((8, 3), dtype=torch.float64)
    forces[:4] = float("nan")
    valid_batch.adjust_forces(state, forces)
    assert bool(torch.isnan(forces[:4]).all().item())
    assert torch.allclose(
        forces[4:].sum(dim=0),
        torch.zeros(3, dtype=torch.float64),
        rtol=0.0,
        atol=1e-8,
    )


def test_point_group_reindex_and_to_preserve_inferred_local_offsets() -> None:
    """Inferred nonzero ``_local_offsets`` survive ``reindex()`` and ``to()``."""
    zs = [78, 78, 78, 78]
    # Single system with core starting at local offset 4 (e.g. 4 leading slab atoms).
    pg = TorchSimPointGroupProjection(
        [zs],
        "Td",
        tol=1e-2,
        system_offsets=[4],
        system_idx=[0],
    )
    assert pg._local_offsets == [4]

    reindexed = pg.reindex(atom_offset=10, system_offset=1)
    assert reindexed.system_offsets == [14]
    assert reindexed.system_idx.tolist() == [1]
    assert reindexed._local_offsets == [4]

    moved = reindexed.to(device=torch.device("cpu"))
    assert moved._local_offsets == [4]
    assert moved.system_offsets == [14]

    # Permuting system_idx must still resolve start = sys_atom_starts[0] + 4 = 4.
    moved.system_idx = torch.tensor([0], dtype=torch.long)
    assert moved._entry_start(0, [0, 8]) == 4


def test_point_group_multi_system_without_local_offsets_validates_packed_offsets() -> (
    None
):
    """Multi-system PG init without local_offsets rejects non-packed or permuted layouts."""
    from scgo.exceptions import SCGOValidationError

    zs = [78, 78, 78, 78]
    # Packed cumulative offsets [0, 4] with default system_idx=[0, 1] are accepted.
    ok = TorchSimPointGroupProjection([zs, zs], "Td", system_offsets=[0, 4])
    assert ok._local_offsets == [0, 0]

    # Non-packed offsets (e.g. leading slab atoms) require explicit local_offsets.
    with pytest.raises(SCGOValidationError, match="explicit local_offsets"):
        TorchSimPointGroupProjection([zs, zs], "Td", system_offsets=[4, 12])

    # Permuted system_idx without explicit local_offsets must also raise.
    with pytest.raises(SCGOValidationError, match="explicit local_offsets"):
        TorchSimPointGroupProjection(
            [zs, zs], "Td", system_offsets=[0, 4], system_idx=[1, 0]
        )

    # Single entry with non-zero system_idx and non-zero system_offsets requires local_offsets.
    with pytest.raises(SCGOValidationError, match="explicit local_offsets"):
        TorchSimPointGroupProjection([zs], "Td", system_offsets=[4], system_idx=[1])
    ok_single_zero = TorchSimPointGroupProjection(
        [zs], "Td", system_offsets=[0], system_idx=[1]
    )
    assert ok_single_zero._local_offsets == [0]
    ok_single_explicit = TorchSimPointGroupProjection(
        [zs], "Td", system_offsets=[4], system_idx=[1], local_offsets=[0]
    )
    assert ok_single_explicit._local_offsets == [0]


def test_point_group_fixed_point_permuted_slice_recomputes_offsets() -> None:
    """Slicing ``state[[2, 1, 0]]`` when only system 1 has PG must still recompute atom offsets."""
    s0 = Atoms(
        "Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [0, 3.1, 0]], cell=[16, 16, 16]
    )
    s1 = pt4_td_atoms()  # 4 atoms, system 1 -> starts at offset 3 originally
    s2 = Atoms(
        "Pt5",
        positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5], [2.5, 2.5, 2.5]],
        cell=[16, 16, 16],
    )
    state = torch_sim.initialize_state([s0, s1, s2], torch.device("cpu"), torch.float64)
    pg_batch = build_torchsim_point_group_from_ase_batch(
        [s0, s1, s2], "Td", tol=1e-2, device=torch.device("cpu")
    )
    assert pg_batch is not None
    assert pg_batch.system_idx.tolist() == [1]
    assert pg_batch.system_offsets == [3]
    state.constraints = [pg_batch]

    # Reversing [2, 1, 0] keeps system 1 at index 1 (fixed point!), but shifts its atoms to [5..9].
    permuted = state[[2, 1, 0]]
    perm_pg = permuted.constraints[0]
    assert isinstance(perm_pg, TorchSimPointGroupProjection)
    assert perm_pg.system_idx.tolist() == [1]
    assert perm_pg._offsets_stale is True

    # Perturbing system 1 (atoms 5..9) must project atoms 5..9 and leave system 0 (atoms 0..5) untouched.
    pos_before = permuted.positions.clone()
    proposed = permuted.positions.clone()
    proposed[5, 0] += 0.05
    perm_pg.adjust_positions(permuted, proposed)
    assert torch.allclose(proposed[:5], pos_before[:5], rtol=0.0, atol=1e-12)
    dists = torch.pdist(proposed[5:9])
    assert torch.allclose(dists, dists[0].expand_as(dists), rtol=0.0, atol=1e-10)
