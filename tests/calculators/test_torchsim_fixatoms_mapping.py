"""Tests for ASE FixAtoms -> TorchSim FixAtoms batch mapping."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths

torch = pytest.importorskip("torch")
torch_sim = pytest.importorskip("torch_sim")

from scgo.calculators.torchsim_constraints import (  # noqa: E402
    TorchSimFixBondLengths,
    _complete_cell,
    build_torchsim_fixatoms_from_ase_batch,
    build_torchsim_fixbondlengths_from_ase_batch,
    collect_ase_fixatoms_indices,
    collect_ase_fixbondlengths,
)
from scgo.exceptions import SCGOValidationError  # noqa: E402


@pytest.mark.parametrize(
    ("indices", "expected"),
    [
        (None, []),
        ([0], [0]),
        ([-1], [1]),
    ],
)
def test_collect_ase_fixatoms_indices(
    indices: list[int] | None, expected: list[int]
) -> None:
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    if indices is not None:
        a.set_constraint(ASEFixAtoms(indices=indices))
    assert collect_ase_fixatoms_indices(a) == expected


@pytest.mark.parametrize(
    ("idx1", "idx2", "expected"),
    [
        ([0], [1], [0, 3]),
        ([-1], [-2], [1, 2]),
    ],
)
def test_build_torchsim_fixatoms_batch_global_indices(
    idx1: list[int], idx2: list[int], expected: list[int]
) -> None:
    s1 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s1.set_constraint(ASEFixAtoms(indices=idx1))
    s2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s2.set_constraint(ASEFixAtoms(indices=idx2))

    c = build_torchsim_fixatoms_from_ase_batch([s1, s2], device=torch.device("cpu"))
    assert c is not None
    assert c.atom_idx.tolist() == expected


def test_build_torchsim_fixatoms_batch_none_when_unconstrained() -> None:
    a = Atoms("H", positions=[[0, 0, 0]])
    assert (
        build_torchsim_fixatoms_from_ase_batch([a], device=torch.device("cpu")) is None
    )


def test_fixbondlengths_no_longer_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FixBondLengths is mapped to a TorchSim constraint without warnings."""
    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixBondLengths([(0, 1)]))

    with caplog.at_level(
        logging.WARNING, logger="scgo.calculators.torchsim_constraints"
    ):
        assert collect_ase_fixatoms_indices(a) == []

    warnings_seen = [
        rec for rec in caplog.records if "FixBondLengths" in rec.getMessage()
    ]
    assert warnings_seen == []


def test_unsupported_constraint_raises_validation_error() -> None:
    """Unsupported ASE constraints fail fast with SCGOValidationError instead of silently dropping."""
    from ase.constraints import FixCartesian

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixCartesian([0, 1, 2], mask=(True, True, True)))

    with pytest.raises(SCGOValidationError, match="FixCartesian"):
        collect_ase_fixatoms_indices(a)


def test_empty_atoms_multiple_fixatoms_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty Atoms with multiple FixAtoms must warn once and return []."""
    a = Atoms()
    a.set_constraint([ASEFixAtoms(indices=[0]), ASEFixAtoms(indices=[1])])

    with caplog.at_level(
        logging.WARNING, logger="scgo.calculators.torchsim_constraints"
    ):
        assert collect_ase_fixatoms_indices(a) == []

    warnings_seen = [
        rec
        for rec in caplog.records
        if "Ignoring FixAtoms on an empty Atoms object" in rec.getMessage()
    ]
    assert len(warnings_seen) == 1


def test_fixatoms_still_collected_alongside_fixbondlengths() -> None:
    """FixAtoms and FixBondLengths coexist cleanly."""
    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint([ASEFixAtoms(indices=[-1]), FixBondLengths([(0, 1)])])
    assert collect_ase_fixatoms_indices(a) == [2]


def test_collect_ase_fixbondlengths_measures_target_lengths_and_offset() -> None:
    """Target bond lengths are read from initial geometry and shifted by offset."""
    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixBondLengths([(0, 1), (1, 2)]))

    collected = collect_ase_fixbondlengths(a)
    assert len(collected) == 1
    pairs, lengths = collected[0]
    assert pairs.tolist() == [[0, 1], [1, 2]]
    assert lengths.tolist() == pytest.approx([0.74, 0.76], abs=1e-6)

    pairs_off, _ = collect_ase_fixbondlengths(a, offset=4)[0]
    assert pairs_off.tolist() == [[4, 5], [5, 6]]


def test_collect_ase_fixbondlengths_normalizes_negative_indices_and_skips_empty() -> (
    None
):
    """Negative pair indices normalize modulo len(atoms) before adding offset; empty skipped."""
    empty_atoms = Atoms()
    empty_atoms.set_constraint(FixBondLengths([(0, 1)]))
    assert collect_ase_fixbondlengths(empty_atoms, offset=3) == []

    a = Atoms("H4", positions=[[0, 0, 0], [0, 0, 1.0], [0, 0, 2.0], [0, 0, 3.5]])
    a.set_constraint([FixBondLengths([]), FixBondLengths([(-2, -1)])])
    collected = collect_ase_fixbondlengths(a, offset=10)
    assert len(collected) == 1
    pairs, lengths = collected[0]
    assert pairs.tolist() == [[12, 13]]
    assert lengths.tolist() == pytest.approx([1.5], abs=1e-6)


@pytest.mark.parametrize("pair", [(0, 0), (0, -3)])
def test_collect_ase_fixbondlengths_rejects_self_bonds(pair: tuple[int, int]) -> None:
    """Self-bonds (including via negative index wrap) raise SCGOValidationError."""
    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 1.0], [0, 0, 2.0]])
    a.set_constraint(FixBondLengths([pair]))
    with pytest.raises(SCGOValidationError, match="itself"):
        collect_ase_fixbondlengths(a)


def test_build_torchsim_fixbondlengths_batch_global_indices() -> None:
    """Per-structure bonds are merged into one global TorchSim constraint."""
    s1 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.8]])
    s1.set_constraint(FixBondLengths([(0, 1)]))
    s2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.2]])
    s2.set_constraint(FixBondLengths([(0, 1)]))

    c = build_torchsim_fixbondlengths_from_ase_batch(
        [s1, s2], device=torch.device("cpu")
    )
    assert isinstance(c, TorchSimFixBondLengths)
    assert c.pairs.tolist() == [[0, 1], [2, 3]]
    assert c.system_idx.tolist() == [0, 1]
    assert c.bond_lengths.tolist() == pytest.approx([0.8, 1.2], abs=1e-6)

    assert (
        build_torchsim_fixbondlengths_from_ase_batch(
            [Atoms("H", positions=[[0, 0, 0]])], device=torch.device("cpu")
        )
        is None
    )


def test_select_constraint_packs_pairs_when_first_system_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """InFlight pop of system 0 must renumber remaining bonds to local [0, 1].

    Also guards the adsorbate CUDA crash: ``select_constraint`` / ``Constraint.to``
    reconstruct via ``__init__`` with device tensors; that must not call
    ``np.asarray`` (CUDA tensors raise ``TypeError`` there).
    """
    _patch_asarray_reject_tensors(monkeypatch, torch)

    constraint = TorchSimFixBondLengths(
        [[0, 1], [2, 3]],
        [0.8, 1.2],
        [0, 1],
        device=torch.device("cpu"),
    )
    # ``to`` is what torch-sim ``initialize_state`` / ``SimState.to`` invoke.
    constraint = constraint.to(device=torch.device("cpu"), dtype=torch.float64)
    packed = constraint.select_constraint(
        torch.tensor([False, False, True, True]),
        torch.tensor([False, True]),
    )
    assert packed is not None
    assert packed.pairs.tolist() == [[0, 1]]
    assert packed.system_idx.tolist() == [0]
    assert packed.bond_lengths.tolist() == pytest.approx([1.2], abs=1e-6)


def _patch_asarray_reject_tensors(
    monkeypatch: pytest.MonkeyPatch, torch_mod: Any
) -> None:
    """Make ``np.asarray(tensor)`` fail like CUDA ``Tensor.numpy()`` does."""
    real_asarray = np.asarray

    def _asarray_guard(a: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(a, torch_mod.Tensor):
            raise TypeError(
                "can't convert cuda:0 device type tensor to numpy. "
                "Use Tensor.cpu() to copy the tensor to host memory first."
            )
        return real_asarray(a, *args, **kwargs)

    monkeypatch.setattr(
        "scgo.calculators.torchsim_constraints.np.asarray",
        _asarray_guard,
    )


def _run_fixbondlengths_simstate_pop(*, device: Any) -> None:
    """Shared SimState attach → to(device) → pop → enforce bond length."""
    s0 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]], cell=[20, 20, 20])
    s0.set_constraint(FixBondLengths([(0, 1)]))
    s1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]], cell=[20, 20, 20])
    s1.set_constraint(FixBondLengths([(0, 1)]))

    # Match TorchSimBatchRelaxer: initialize on device, attach SCGO bond
    # constraints, then let torch-sim move/clone the state (Constraint.to).
    state = torch_sim.initialize_state([s0, s1], device, torch.float64)
    built = build_torchsim_fixbondlengths_from_ase_batch([s0, s1], device=device)
    assert built is not None
    state.constraints = [built]
    state = state.to(device, torch.float64)

    state.pop(0)
    assert state.n_systems == 1
    assert state.n_atoms == 2
    assert len(state.constraints) == 1
    remaining = state.constraints[0]
    assert isinstance(remaining, TorchSimFixBondLengths)
    # ``torch.device("cuda")`` is not equal to ``cuda:0`` even on the default GPU.
    assert remaining.pairs.device.type == torch.device(device).type
    assert remaining.pairs.tolist() == [[0, 1]]
    assert remaining.system_idx.tolist() == [0]

    stretched = state.positions.clone()
    stretched[1, 2] = 5.0
    state.set_constrained_positions(stretched)
    dist = torch.linalg.norm(state.positions[1] - state.positions[0]).item()
    assert abs(dist - 1.2) <= 1e-9


def test_fixbondlengths_survives_simstate_pop_of_system_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """torch-sim InFlight pop must leave a valid packed bond constraint.

    CPU CI cannot exercise real CUDA tensors, so ``np.asarray`` is patched to
    reject tensors the way CUDA ``Tensor.numpy()`` does.
    """
    _patch_asarray_reject_tensors(monkeypatch, torch)
    _run_fixbondlengths_simstate_pop(device=torch.device("cpu"))


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_fixbondlengths_survives_simstate_to_cuda_and_pop() -> None:
    """SimState bond constraint survives moving to CUDA and popping system 0."""
    _run_fixbondlengths_simstate_pop(device=torch.device("cuda"))


def test_fixbondlengths_adjust_positions_uses_minimum_image() -> None:
    """Periodic wrap: restore the MIC bond length, not the unwrapped 9+ A image."""
    from torch_sim.transforms import minimum_image_displacement

    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [9.5, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    assert atoms.get_distance(0, 1, mic=True) == pytest.approx(0.5, abs=1e-6)

    device = torch.device("cpu")
    state = torch_sim.initialize_state([atoms], device, torch.float64)
    built = build_torchsim_fixbondlengths_from_ase_batch([atoms], device=device)
    assert built is not None
    state.constraints = [built]

    stretched = state.positions.clone()
    stretched[1, 0] = 9.7
    state.set_constrained_positions(stretched)
    delta = minimum_image_displacement(
        dr=(state.positions[1] - state.positions[0]).unsqueeze(0),
        cell=state.cell[0],
        pbc=state.pbc[0],
    )
    assert torch.linalg.norm(delta).item() == pytest.approx(0.5, abs=1e-9)


def test_fixbondlengths_mic_with_zeroed_vacuum_vector_and_mixed_pbc() -> None:
    """Slab PBC with zeroed c vector + gas system in one SimState enforce per-system MIC."""
    slab_oh = Atoms(
        "OH",
        positions=[[0.1, 0.0, 1.0], [9.6, 0.0, 1.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=(True, True, False),
    )
    slab_oh.set_constraint(FixBondLengths([(0, 1)]))

    gas_h2 = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    gas_h2.set_constraint(FixBondLengths([(0, 1)]))

    device = torch.device("cpu")
    state = torch_sim.initialize_state([slab_oh, gas_h2], device, torch.float64)
    built = build_torchsim_fixbondlengths_from_ase_batch(
        [slab_oh, gas_h2], device=device
    )
    assert built is not None
    state.constraints = [built]

    built.adjust_forces(state, torch.zeros_like(state.positions))

    stretched = state.positions.clone()
    stretched[1, 0] = 9.8  # slab periodic MIC target = 0.5 A
    stretched[3, 2] = 1.1  # gas non-periodic target = 0.8 A
    state.set_constrained_positions(stretched)

    restored_slab = slab_oh.copy()
    restored_slab.cell[2] = [0.0, 0.0, 20.0]
    restored_slab.positions = state.positions[:2].detach().cpu().numpy()
    assert restored_slab.get_distance(0, 1, mic=True) == pytest.approx(0.5, abs=1e-9)

    gas_dist = float(torch.linalg.norm(state.positions[3] - state.positions[2]).item())
    assert gas_dist == pytest.approx(0.8, abs=1e-9)


def test_complete_cell_matches_ase_for_missing_lattice_vectors() -> None:
    """SCGO ``_complete_cell`` completes missing lattice vectors and rejects collinear cells."""
    from ase.geometry.cell import complete_cell as ase_complete_cell

    cases = {
        "bulk": (np.diag([3.0, 4.0, 5.0]), [True, True, True]),
        "slab": (
            np.array([[10.0, 0.0, 0.5], [0.0, 10.0, 0.4], [0.0, 0.0, 0.0]]),
            [True, True, False],
        ),
        "vac_x": (
            np.array([[0.0, 0.0, 0.0], [2.772, 4.801, 0.0], [0.0, 0.0, 3.0]]),
            [False, True, True],
        ),
        "wire": (
            np.array([[5.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            [True, False, False],
        ),
        "gas": (np.zeros((3, 3)), [False, False, False]),
    }
    for name, (ase_rows, pbc_list) in cases.items():
        row_t = torch.as_tensor(ase_rows, dtype=torch.float64).unsqueeze(0)
        pbc_t = torch.tensor([pbc_list], dtype=torch.bool)
        completed_rows = _complete_cell(row_t, pbc_t)[0].numpy()
        assert np.all(np.isfinite(completed_rows)), name
        assert np.linalg.det(completed_rows) > 0.0, name
        if name == "wire":
            # Present row preserved; completed rows orthonormal to present row.
            np.testing.assert_allclose(completed_rows[0], ase_rows[0], atol=1e-12)
            assert np.linalg.norm(completed_rows[1]) == pytest.approx(1.0)
            assert np.linalg.norm(completed_rows[2]) == pytest.approx(1.0)
            assert np.dot(completed_rows[0], completed_rows[1]) == pytest.approx(
                0.0, abs=1e-12
            )
            assert np.dot(completed_rows[0], completed_rows[2]) == pytest.approx(
                0.0, abs=1e-12
            )
            assert np.dot(completed_rows[1], completed_rows[2]) == pytest.approx(
                0.0, abs=1e-12
            )
        else:
            expected = ase_complete_cell(ase_rows)
            assert np.allclose(completed_rows, expected, atol=1e-10), name

    collinear = torch.tensor(
        [[[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float64
    )
    with pytest.raises(SCGOValidationError, match="collinear"):
        _complete_cell(collinear, torch.tensor([[True, True, False]]))


def test_bond_mic_matches_ase_find_mic_on_zeroed_tilted_slab() -> None:
    """With zeroed vacuum vector, TorchSimFixBondLengths._bond_deltas matches ASE find_mic."""
    from ase.geometry import find_mic

    atoms = Atoms(
        "OH",
        positions=[[0.1, 0.0, 1.0], [9.6, 0.2, 1.3]],
        cell=[[10.0, 0.0, 0.5], [0.0, 10.0, 0.4], [0.0, 0.0, 20.0]],
        pbc=(True, True, False),
    )
    expected, _ = find_mic(
        atoms.positions[1] - atoms.positions[0],
        cell=atoms.cell,
        pbc=atoms.pbc,
    )

    zeroed = atoms.copy()
    zeroed.cell[2] = 0.0
    zeroed.set_constraint(FixBondLengths([(0, 1)]))
    dev = torch.device("cpu")
    state = torch_sim.initialize_state([zeroed], dev, torch.float64)
    built = build_torchsim_fixbondlengths_from_ase_batch([zeroed], device=dev)
    assert built is not None
    got = built._bond_deltas(state.positions, state).squeeze(0).numpy()
    assert np.allclose(got, expected, atol=1e-8)


def test_fixbondlengths_preserves_float32_dtype_on_init_and_to() -> None:
    """TorchSimFixBondLengths preserves floating tensor dtype in __init__ and .to()."""
    c32 = TorchSimFixBondLengths(
        [[0, 1]],
        torch.tensor([1.2], dtype=torch.float32),
        device=torch.device("cpu"),
    )
    assert c32.bond_lengths.dtype == torch.float32

    c64 = TorchSimFixBondLengths([[0, 1]], [1.2], device=torch.device("cpu"))
    assert c64.bond_lengths.dtype == torch.float64
    moved = c64.to(device=torch.device("cpu"), dtype=torch.float32)
    assert moved.bond_lengths.dtype == torch.float32


def test_fixbondlengths_shake_converges_on_regular_tetrahedron() -> None:
    """SHAKE converges all 6 bonds of a stretched regular tetrahedron (2.2 -> 2.0 A)."""
    # Regular tetrahedron with edge length 2.0 A.
    scale = 2.0 / np.sqrt(8.0)
    verts_20 = (
        np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ],
            dtype=np.float64,
        )
        * scale
    )
    pairs = [[i, j] for i in range(4) for j in range(i + 1, 4)]
    atoms = Atoms("H4", positions=verts_20, cell=[20.0, 20.0, 20.0], pbc=False)
    state = torch_sim.initialize_state([atoms], torch.device("cpu"), torch.float64)

    constraint = TorchSimFixBondLengths(
        pairs,
        [2.0] * 6,
        [0] * 6,
        device=torch.device("cpu"),
    )
    # Stretch edge lengths from 2.0 -> 2.2 A and add slight asymmetric perturbation.
    stretched = torch.as_tensor(verts_20 * 1.1, dtype=torch.float64)
    stretched[0, 0] += 0.05
    constraint.adjust_positions(state, stretched)

    for a, b in pairs:
        dist = float(torch.linalg.norm(stretched[b] - stretched[a]).item())
        assert dist == pytest.approx(2.0, abs=1e-8)


def test_fixbondlengths_rattle_converges_on_collinear_three_atom_chain() -> None:
    """RATTLE removes all stretching residual on collinear 3-atom chain [(0,1),(1,2)]."""
    atoms = Atoms(
        "H3",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    state = torch_sim.initialize_state([atoms], torch.device("cpu"), torch.float64)
    constraint = TorchSimFixBondLengths(
        [[0, 1], [1, 2]],
        [1.0, 1.0],
        [0, 0],
        device=torch.device("cpu"),
    )
    forces = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
        dtype=torch.float64,
    )
    constraint.adjust_forces(state, forces)

    expected = torch.tensor(
        [[0.0, 0.0, 2.0 / 3.0], [0.0, 0.0, 2.0 / 3.0], [0.0, 0.0, 2.0 / 3.0]],
        dtype=torch.float64,
    )
    assert torch.allclose(forces, expected, rtol=0.0, atol=1e-10)
    # Zero relative stretching force along both bonds.
    assert float((forces[1, 2] - forces[0, 2]).abs().item()) <= 1e-10
    assert float((forces[2, 2] - forces[1, 2]).abs().item()) <= 1e-10


def test_fixbondlengths_respects_fixed_atom_indices_positions_and_forces() -> None:
    """FixAtoms([0]) + FixBondLengths([(0,1)]) keeps atom 0 at [0,0,0] with 0 force."""
    from torch_sim.constraints import FixAtoms as TSFixAtoms

    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.set_constraint([ASEFixAtoms(indices=[0]), FixBondLengths([(0, 1)])])
    device = torch.device("cpu")
    state = torch_sim.initialize_state([atoms], device, torch.float64)

    ts_fix = TSFixAtoms(atom_idx=torch.tensor([0], dtype=torch.long, device=device))
    ts_bond = build_torchsim_fixbondlengths_from_ase_batch(
        [atoms], device=device, fixed_atom_indices=ts_fix.atom_idx
    )
    assert ts_bond is not None
    state.constraints = [ts_fix, ts_bond]

    proposed = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]], dtype=torch.float64)
    state.set_constrained_positions(proposed)
    assert torch.allclose(
        state.positions[0], torch.zeros(3, dtype=torch.float64), atol=1e-12
    )
    assert torch.allclose(
        state.positions[1],
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
        atol=1e-10,
    )

    forces = torch.tensor([[3.0, -2.0, 4.0], [1.5, 0.0, 5.0]], dtype=torch.float64)
    for c in state.constraints:
        c.adjust_forces(state, forces)
    assert torch.allclose(forces[0], torch.zeros(3, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(
        forces[1], torch.tensor([1.5, 0.0, 0.0], dtype=torch.float64), atol=1e-10
    )


def test_fixbondlengths_rejects_mismatched_system_idx() -> None:
    """TorchSimFixBondLengths rejects system_idx whose ndim or length != n_bonds."""
    with pytest.raises(SCGOValidationError, match="system_idx"):
        TorchSimFixBondLengths(
            [[0, 1], [2, 3]],
            [1.0, 1.0],
            system_idx=[0],
            device=torch.device("cpu"),
        )
    with pytest.raises(SCGOValidationError, match="system_idx"):
        TorchSimFixBondLengths(
            [[0, 1]],
            [1.0],
            system_idx=[[0]],  # type: ignore[list-item]
            device=torch.device("cpu"),
        )


def _heterogeneous_fixatoms_bond_state(
    fixed_lists: tuple[list[int], list[int], list[int]] = ([0], [0], [0]),
) -> tuple[Any, list[tuple[list[int], list[list[int]], float]]]:
    """Build a 3-system (3, 4, 5 atom) SimState with FixAtoms + FixBondLengths."""
    specs = [
        (
            Atoms(
                "PtOH",
                positions=[[0, 0, 0], [0, 0, 2.0], [0, 0, 2.96]],
                cell=[14, 14, 14],
            ),
            fixed_lists[0],
            [[1, 2]],
            0.96,
        ),
        (
            Atoms(
                "Pt2OH",
                positions=[[0, 0, 0], [2.6, 0, 0], [1.3, 2.0, 0], [1.3, 3.05, 0]],
                cell=[16, 16, 16],
            ),
            fixed_lists[1],
            [[2, 3]],
            1.05,
        ),
        (
            Atoms(
                "Pt3OH",
                positions=[
                    [0, 0, 0],
                    [2.6, 0, 0],
                    [1.3, 2.2, 0],
                    [1.3, 0.7, 2.1],
                    [1.3, 0.7, 3.22],
                ],
                cell=[18, 18, 18],
            ),
            fixed_lists[2],
            [[3, 4]],
            1.12,
        ),
    ]
    batch: list[Atoms] = []
    for atoms, fixed_idx, pairs, _length in specs:
        atoms.set_constraint(
            [ASEFixAtoms(indices=fixed_idx), FixBondLengths([tuple(p) for p in pairs])]
        )
        batch.append(atoms)
    dev = torch.device("cpu")
    state = torch_sim.initialize_state(batch, dev, torch.float64)
    ts_fix = build_torchsim_fixatoms_from_ase_batch(batch, device=dev)
    assert ts_fix is not None
    ts_bond = build_torchsim_fixbondlengths_from_ase_batch(
        batch, device=dev, fixed_atom_indices=ts_fix.atom_idx
    )
    assert ts_bond is not None
    state.constraints = [ts_fix, ts_bond]
    return state, [(f, p, d) for _, f, p, d in specs]


def _assert_substate_bond_and_fixed(
    sub: Any, exp_fixed: list[int], exp_pairs: list[list[int]], exp_len: float
) -> TorchSimFixBondLengths:
    bond_cs = [c for c in sub.constraints if isinstance(c, TorchSimFixBondLengths)]
    assert len(bond_cs) == 1
    bc = bond_cs[0]
    assert bc.pairs.tolist() == exp_pairs
    assert bc.fixed_atom_indices.tolist() == exp_fixed
    assert bc.bond_lengths.tolist() == pytest.approx([exp_len], abs=1e-6)
    p_fixed = sub.positions[exp_fixed].clone()
    stretched = sub.positions.clone()
    stretched[exp_pairs[0][1], 2] += 0.35
    sub.set_constrained_positions(stretched)
    assert torch.allclose(sub.positions[exp_fixed], p_fixed, atol=1e-12)
    dist = float(
        torch.linalg.norm(
            sub.positions[exp_pairs[0][1]] - sub.positions[exp_pairs[0][0]]
        ).item()
    )
    assert dist == pytest.approx(exp_len, abs=1e-8)
    return bc


def test_fixbondlengths_survives_permuted_simstate_slice_and_split() -> None:
    """BinningAutoBatcher slices SimState in permuted system order; pairs and fixed atoms must remap."""
    state, specs = _heterogeneous_fixatoms_bond_state()

    # Slice in permuted order [2, 0, 1] (sizes 5, 3, 4 -> offsets 0, 5, 8).
    permuted = state[[2, 0, 1]]

    # Mask-filtering and direct constraint resolution on a still-permuted SimState.
    filtered = permuted[torch.tensor([True, False, True])]
    filt_pos = filtered.positions.clone()
    filt_pos[4, 2] += 0.25
    filtered.set_constrained_positions(filt_pos)
    assert float(
        torch.linalg.norm(filtered.positions[4] - filtered.positions[3]).item()
    ) == pytest.approx(1.12, abs=1e-8)

    for sub, (exp_fixed, exp_pairs, exp_len) in zip(
        permuted.split(), [specs[2], specs[0], specs[1]], strict=True
    ):
        _assert_substate_bond_and_fixed(sub, exp_fixed, exp_pairs, exp_len)


def test_fixatoms_and_fixbondlengths_reject_out_of_range_indices() -> None:
    """Out-of-range indices must raise SCGOValidationError instead of wrapping modulo."""
    from scgo.utils.validation import extract_fixatoms_indices

    atoms = Atoms("H4", positions=[[0, 0, i] for i in range(4)])
    atoms.set_constraint(ASEFixAtoms(indices=[5]))
    with pytest.raises(SCGOValidationError, match="out of range"):
        collect_ase_fixatoms_indices(atoms)
    with pytest.raises(SCGOValidationError, match="out of range"):
        extract_fixatoms_indices(atoms)

    atoms2 = Atoms("H4", positions=[[0, 0, i] for i in range(4)])
    atoms2.set_constraint(FixBondLengths([(0, 9)]))
    with pytest.raises(SCGOValidationError, match="out of range"):
        collect_ase_fixbondlengths(atoms2)


def test_fixbondlengths_validates_fixed_local_lengths_and_preserves_fixed_in_select() -> (
    None
):
    """Validate ``_fixed_local_idx``/``_fixed_system_idx`` lengths and preserve ``fixed_atom_indices``."""
    with pytest.raises(SCGOValidationError, match="_fixed_local_idx"):
        TorchSimFixBondLengths(
            [[0, 1]],
            [1.0],
            [0],
            fixed_atom_indices=[0],
            _local_pairs=torch.tensor([[0, 1]], dtype=torch.long),
        )

    c = TorchSimFixBondLengths(
        [[0, 1], [2, 3]],
        [1.0, 1.2],
        [0, 1],
        fixed_atom_indices=[0, 2],
        device=torch.device("cpu"),
    )
    # Simulate an unaligned empty _fixed_local_idx while fixed_atom_indices is non-empty.
    c._local_pairs = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    c._fixed_local_idx = torch.empty(0, dtype=torch.long)
    c._fixed_system_idx = torch.empty(0, dtype=torch.long)

    kept = c.select_constraint(
        torch.tensor([False, False, True, True]),
        torch.tensor([False, True]),
    )
    assert kept is not None
    assert kept.pairs.tolist() == [[0, 1]]
    assert kept.fixed_atom_indices.tolist() == [0]


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_fixbondlengths_isolates_nan_inf_system_in_batch(bad_val: float) -> None:
    """Non-finite positions or forces in one system must not contaminate healthy systems."""
    # Coupled 3-atom chains force non-diagonal PCG path across a 2-system batch.
    healthy = Atoms(
        "H3",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    healthy.set_constraint(FixBondLengths([(0, 1), (1, 2)]))
    exploding = healthy.copy()

    state = torch_sim.initialize_state(
        [healthy, exploding], torch.device("cpu"), torch.float64
    )
    constraint = build_torchsim_fixbondlengths_from_ase_batch(
        [healthy, exploding], device=torch.device("cpu")
    )
    assert constraint is not None

    # 1) adjust_positions: exploding system has NaN/inf coordinate; healthy system stretched.
    new_pos = state.positions.clone()
    new_pos[2, 2] = 2.4
    new_pos[5, 2] = bad_val
    constraint.adjust_positions(state, new_pos)
    assert torch.isfinite(new_pos[:3]).all()
    assert float(torch.linalg.norm(new_pos[1] - new_pos[0])) == pytest.approx(
        1.0, abs=1e-8
    )
    assert float(torch.linalg.norm(new_pos[2] - new_pos[1])) == pytest.approx(
        1.0, abs=1e-8
    )

    # 2) adjust_forces: exploding system has NaN/inf force; healthy system gets exact RATTLE.
    forces = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, bad_val],
        ],
        dtype=torch.float64,
    )
    constraint.adjust_forces(state, forces)
    expected_healthy = torch.full((3, 3), 0.0, dtype=torch.float64)
    expected_healthy[:, 2] = 2.0 / 3.0
    assert torch.allclose(forces[:3], expected_healthy, atol=1e-10)


def test_fixbondlengths_select_sub_constraint_split_concat_permuted_with_fixatoms() -> (
    None
):
    """``select_sub_constraint`` preserves local bond/fixed indices across split -> concat -> permuted slice."""
    from torch_sim.state import concatenate_states

    state, specs = _heterogeneous_fixatoms_bond_state(([0], [0, 1], [0, 1, 2]))
    subs = state.split()
    recombined = concatenate_states([subs[2], subs[0], subs[1]])
    for sub, (exp_fixed, exp_pairs, exp_len) in zip(
        recombined[[1, 2, 0]].split(), specs, strict=True
    ):
        bc = _assert_substate_bond_and_fixed(sub, exp_fixed, exp_pairs, exp_len)
        assert bc._local_pairs is not None and bc._local_pairs.tolist() == exp_pairs
        assert (
            bc._fixed_local_idx is not None
            and bc._fixed_local_idx.tolist() == exp_fixed
        )


def test_fixbondlengths_fixed_point_slice_fixed_sync_cache_deepcopy_and_none_cell() -> (
    None
):
    """Fixed-point ``state[[2,1,0]]`` recomputes offsets; setter syncs ``fixed_atom_indices``; deepcopy drops cache; ``cell=None`` returns None."""
    import copy
    from types import SimpleNamespace

    from scgo.calculators.torchsim_constraints import _TensorVersionCache

    # 1) Fixed-point permuted slice: 3 systems (sizes 3, 4, 5), only system 1 has bonds/FixAtoms.
    s0 = Atoms("H3", positions=[[0, 0, i] for i in range(3)], cell=[15, 15, 15])
    s1 = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.2, 2.0, 0], [1.2, 3.05, 0]],
        cell=[15, 15, 15],
    )
    s1.set_constraint([ASEFixAtoms(indices=[0]), FixBondLengths([(2, 3)])])
    s2 = Atoms("H5", positions=[[0, 0, i] for i in range(5)], cell=[15, 15, 15])

    dev = torch.device("cpu")
    state = torch_sim.initialize_state([s0, s1, s2], dev, torch.float64)
    ts_fix = build_torchsim_fixatoms_from_ase_batch([s0, s1, s2], device=dev)
    assert ts_fix is not None
    ts_bond = build_torchsim_fixbondlengths_from_ase_batch(
        [s0, s1, s2], device=dev, fixed_atom_indices=ts_fix.atom_idx
    )
    assert ts_bond is not None
    assert ts_bond.system_idx.tolist() == [1]
    assert ts_bond.pairs.tolist() == [[5, 6]]  # offset 3 + local (2, 3)
    state.constraints = [ts_fix, ts_bond]

    # Reversing [2, 1, 0] keeps system 1 at system_idx=[1], shifting its atoms from [3..7] to [5..9]!
    permuted = state[[2, 1, 0]]
    perm_bond = next(
        c for c in permuted.constraints if isinstance(c, TorchSimFixBondLengths)
    )
    assert perm_bond.system_idx.tolist() == [1]
    assert perm_bond._permuted is True

    # Stretch bond in system 1 (new global indices 7, 8) and ensure system 0 (indices 0..5) stays intact.
    orig_pos = permuted.positions.clone()
    proposed = permuted.positions.clone()
    proposed[8, 1] += 0.4
    permuted.set_constrained_positions(proposed)
    assert torch.allclose(permuted.positions[:5], orig_pos[:5], rtol=0.0, atol=1e-12)
    assert float(
        torch.linalg.norm(permuted.positions[8] - permuted.positions[7]).item()
    ) == pytest.approx(1.05, abs=1e-8)

    # 2) system_idx.setter filtering _fixed_system_idx keeps fixed_atom_indices length synced for .to()/.reindex().
    c_sync = TorchSimFixBondLengths(
        [[0, 1]],
        [1.0],
        system_idx=[0],
        fixed_atom_indices=[0, 2],
        device=dev,
        _local_pairs=torch.tensor([[0, 1]], dtype=torch.long),
        _fixed_local_idx=torch.tensor([0, 0], dtype=torch.long),
        _fixed_system_idx=torch.tensor([0, 1], dtype=torch.long),
    )
    c_sync.system_idx = torch.tensor([2], dtype=torch.long)
    assert c_sync._fixed_system_idx is not None
    assert c_sync._fixed_local_idx is not None
    assert c_sync.fixed_atom_indices.numel() == c_sync._fixed_local_idx.numel() == 1
    assert c_sync.to(device=dev).fixed_atom_indices.numel() == 1
    assert (
        c_sync.reindex(atom_offset=4, system_offset=1).fixed_atom_indices.numel() == 1
    )

    # 3) _TensorVersionCache.__deepcopy__ returns a fresh empty cache without cloning tensors.
    cache = _TensorVersionCache()
    t = torch.zeros(3)
    cache.put(("k",), (t,), torch.ones(3))
    cloned = copy.deepcopy(cache)
    assert cloned is not cache
    assert cloned.get(("k",), (t,)) == (False, None)

    # 4) _prepare_mic_context returns None cleanly when state.cell is None.
    no_cell_state = SimpleNamespace(cell=None, pbc=torch.tensor([[True, True, True]]))
    assert (
        c_sync._prepare_mic_context(no_cell_state, dtype=torch.float64, device=dev)
        is None
    )
