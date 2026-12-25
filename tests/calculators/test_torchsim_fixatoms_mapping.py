"""Tests for ASE FixAtoms -> TorchSim FixAtoms batch mapping."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms

from scgo.calculators.torchsim_helpers import (
    build_torchsim_fixatoms_from_ase_batch,
    collect_ase_fixatoms_indices,
)


def _import_torchsim_constraints() -> tuple[Any, Any]:
    pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_constraints import (
        build_torchsim_fixbondlengths_from_ase_batch,
        collect_ase_fixbondlengths,
    )

    return build_torchsim_fixbondlengths_from_ase_batch, collect_ase_fixbondlengths


def test_collect_ase_fixatoms_indices_empty() -> None:
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    assert collect_ase_fixatoms_indices(a) == []


def test_collect_ase_fixatoms_indices_one_constraint() -> None:
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    a.set_constraint(ASEFixAtoms(indices=[0]))
    assert collect_ase_fixatoms_indices(a) == [0]


def test_build_torchsim_fixatoms_batch_global_indices() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")

    s1 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s1.set_constraint(ASEFixAtoms(indices=[0]))
    s2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s2.set_constraint(ASEFixAtoms(indices=[1]))

    c = build_torchsim_fixatoms_from_ase_batch([s1, s2], device=torch.device("cpu"))
    assert c is not None
    assert c.atom_idx.tolist() == [0, 3]


def test_build_torchsim_fixatoms_batch_none_when_unconstrained() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")

    a = Atoms("H", positions=[[0, 0, 0]])
    assert (
        build_torchsim_fixatoms_from_ase_batch([a], device=torch.device("cpu")) is None
    )


def test_collect_ase_fixatoms_indices_normalizes_negative_index() -> None:
    """ASE allows negative indices; TorchSim normalizes them to positive indices."""
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    a.set_constraint(ASEFixAtoms(indices=[-1]))
    assert collect_ase_fixatoms_indices(a) == [1]


def test_build_torchsim_fixatoms_batch_handles_negative_indices() -> None:
    """Negative indices map to the corresponding global batch index."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")

    s1 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s1.set_constraint(ASEFixAtoms(indices=[-1]))  # -> local 1, global 1
    s2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s2.set_constraint(ASEFixAtoms(indices=[-2]))  # -> local 0, global 2

    c = build_torchsim_fixatoms_from_ase_batch([s1, s2], device=torch.device("cpu"))
    assert c is not None
    assert c.atom_idx.tolist() == [1, 2]


def test_fixbondlengths_no_longer_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FixBondLengths is mapped to a TorchSim constraint without warnings."""
    from ase.constraints import FixBondLengths

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixBondLengths([(0, 1)]))

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"):
        assert collect_ase_fixatoms_indices(a) == []
        assert collect_ase_fixatoms_indices(a) == []

    warnings_seen = [
        rec for rec in caplog.records if "FixBondLengths" in rec.getMessage()
    ]
    assert warnings_seen == []


def test_unsupported_constraint_raises_validation_error() -> None:
    """Unsupported ASE constraints fail fast with SCGOValidationError instead of silently dropping."""
    from ase.constraints import FixCartesian

    from scgo.exceptions import SCGOValidationError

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

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"):
        assert collect_ase_fixatoms_indices(a) == []

    warnings_seen = [
        rec
        for rec in caplog.records
        if "Ignoring FixAtoms on an empty Atoms object" in rec.getMessage()
    ]
    assert len(warnings_seen) == 1


def test_fixatoms_still_collected_alongside_fixbondlengths() -> None:
    """FixAtoms and FixBondLengths coexist cleanly."""
    from ase.constraints import FixBondLengths

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint([ASEFixAtoms(indices=[-1]), FixBondLengths([(0, 1)])])
    assert collect_ase_fixatoms_indices(a) == [2]


def test_collect_ase_fixbondlengths_measures_target_lengths() -> None:
    """Target bond lengths are read from the initial geometry."""
    from ase.constraints import FixBondLengths

    _, collect_ase_fixbondlengths = _import_torchsim_constraints()
    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixBondLengths([(0, 1), (1, 2)]))

    collected = collect_ase_fixbondlengths(a)
    assert len(collected) == 1
    pairs, lengths = collected[0]
    assert pairs.tolist() == [[0, 1], [1, 2]]
    assert lengths.tolist() == pytest.approx([0.74, 0.76], abs=1e-6)


def test_collect_ase_fixbondlengths_with_offset() -> None:
    """Batch offsets shift atom indices to global coordinates."""
    from ase.constraints import FixBondLengths

    _, collect_ase_fixbondlengths = _import_torchsim_constraints()
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]])
    a.set_constraint(FixBondLengths([(0, 1)]))

    pairs, _lengths = collect_ase_fixbondlengths(a, offset=4)[0]
    assert pairs.tolist() == [[4, 5]]


def test_collect_ase_fixbondlengths_normalizes_negative_indices_and_skips_empty() -> (
    None
):
    """Negative pair indices normalize modulo len(atoms) before adding offset; empty skipped."""
    from ase.constraints import FixBondLengths

    _, collect_ase_fixbondlengths = _import_torchsim_constraints()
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


def test_build_torchsim_fixbondlengths_batch_global_indices() -> None:
    """Per-structure bonds are merged into one global TorchSim constraint."""
    torch = pytest.importorskip("torch")
    from ase.constraints import FixBondLengths

    build_torchsim_fixbondlengths_from_ase_batch, _ = _import_torchsim_constraints()
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths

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


def test_build_torchsim_fixbondlengths_none_when_unconstrained() -> None:
    """When no FixBondLengths is present, no TorchSim bond constraint is built."""
    torch = pytest.importorskip("torch")
    build_torchsim_fixbondlengths_from_ase_batch, _ = _import_torchsim_constraints()

    a = Atoms("H", positions=[[0, 0, 0]])
    assert (
        build_torchsim_fixbondlengths_from_ase_batch([a], device=torch.device("cpu"))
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
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")

    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths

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
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths

    from scgo.calculators.torchsim_constraints import (
        TorchSimFixBondLengths,
        build_torchsim_fixbondlengths_from_ase_batch,
    )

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
    torch = pytest.importorskip("torch")
    _patch_asarray_reject_tensors(monkeypatch, torch)
    _run_fixbondlengths_simstate_pop(device=torch.device("cpu"))


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_fixbondlengths_survives_simstate_to_cuda_and_pop() -> None:
    """SimState bond constraint survives moving to CUDA and popping system 0."""
    torch = pytest.importorskip("torch")
    _run_fixbondlengths_simstate_pop(device=torch.device("cuda"))


def test_fixbondlengths_adjust_positions_uses_minimum_image() -> None:
    """Periodic wrap: restore the MIC bond length, not the unwrapped 9+ A image."""
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths
    from torch_sim.transforms import minimum_image_displacement

    from scgo.calculators.torchsim_constraints import (
        build_torchsim_fixbondlengths_from_ase_batch,
    )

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
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths

    from scgo.calculators.torchsim_constraints import (
        build_torchsim_fixbondlengths_from_ase_batch,
    )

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
    """TorchSim complete_cell matches ASE complete_cell across missing lattice vectors."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from ase.geometry.cell import complete_cell as ase_complete_cell
    from torch_sim import transforms as ts_transforms

    ts_complete_cell = getattr(ts_transforms, "complete_cell", None)
    if ts_complete_cell is None:
        pytest.skip("torch_sim.transforms.complete_cell is not available")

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
        completed_rows = ts_complete_cell(row_t, pbc_t)[0].numpy()
        expected = ase_complete_cell(ase_rows)
        assert np.allclose(completed_rows, expected, atol=1e-10), name


def test_bond_mic_matches_ase_find_mic_on_zeroed_tilted_slab() -> None:
    """With zeroed vacuum vector, TorchSimFixBondLengths._bond_deltas matches ASE find_mic."""
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths
    from ase.geometry import find_mic

    from scgo.calculators.torchsim_constraints import (
        build_torchsim_fixbondlengths_from_ase_batch,
    )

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
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths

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
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths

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
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths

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
    assert torch.allclose(forces, expected, atol=1e-10)
    # Zero relative stretching force along both bonds.
    assert float((forces[1, 2] - forces[0, 2]).abs().item()) <= 1e-10
    assert float((forces[2, 2] - forces[1, 2]).abs().item()) <= 1e-10


def test_fixbondlengths_respects_fixed_atom_indices_positions_and_forces() -> None:
    """FixAtoms([0]) + FixBondLengths([(0,1)]) keeps atom 0 at [0,0,0] with 0 force."""
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths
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
    build_torchsim_fixbondlengths_from_ase_batch, _ = _import_torchsim_constraints()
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
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths
    from scgo.exceptions import SCGOValidationError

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


def test_fixbondlengths_survives_permuted_simstate_slice_and_split() -> None:
    """BinningAutoBatcher slices SimState in permuted system order; pairs and fixed atoms must remap."""
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths

    from scgo.calculators.torchsim_constraints import (
        TorchSimFixBondLengths,
        build_torchsim_fixbondlengths_from_ase_batch,
    )
    from scgo.calculators.torchsim_helpers import build_torchsim_fixatoms_from_ase_batch

    # Heterogeneous sizes (3, 4, 5 atoms) with distinct target bond lengths and FixAtoms.
    s0 = Atoms(
        "PtOH", positions=[[0, 0, 0], [0, 0, 2.0], [0, 0, 2.96]], cell=[14, 14, 14]
    )
    s0.set_constraint([ASEFixAtoms(indices=[0]), FixBondLengths([(1, 2)])])

    s1 = Atoms(
        "Pt2OH",
        positions=[[0, 0, 0], [2.6, 0, 0], [1.3, 2.0, 0], [1.3, 3.05, 0]],
        cell=[16, 16, 16],
    )
    s1.set_constraint([ASEFixAtoms(indices=[0]), FixBondLengths([(2, 3)])])

    s2 = Atoms(
        "Pt3OH",
        positions=[
            [0, 0, 0],
            [2.6, 0, 0],
            [1.3, 2.2, 0],
            [1.3, 0.7, 2.1],
            [1.3, 0.7, 3.22],
        ],
        cell=[18, 18, 18],
    )
    s2.set_constraint([ASEFixAtoms(indices=[0]), FixBondLengths([(3, 4)])])

    dev = torch.device("cpu")
    batch = [s0, s1, s2]
    state = torch_sim.initialize_state(batch, dev, torch.float64)
    ts_fix = build_torchsim_fixatoms_from_ase_batch(batch, device=dev)
    assert ts_fix is not None
    ts_bond = build_torchsim_fixbondlengths_from_ase_batch(
        batch, device=dev, fixed_atom_indices=ts_fix.atom_idx
    )
    assert ts_bond is not None
    state.constraints = [ts_fix, ts_bond]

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

    sub_states = permuted.split()
    expected_local_pairs = [[[3, 4]], [[1, 2]], [[2, 3]]]
    expected_lengths = [1.12, 0.96, 1.05]

    for sub, exp_pairs, exp_len in zip(
        sub_states, expected_local_pairs, expected_lengths, strict=True
    ):
        bond_cs = [c for c in sub.constraints if isinstance(c, TorchSimFixBondLengths)]
        assert len(bond_cs) == 1
        bc = bond_cs[0]
        assert bc.pairs.tolist() == exp_pairs
        assert bc.fixed_atom_indices.tolist() == [0]
        assert bc.bond_lengths.tolist() == pytest.approx([exp_len], abs=1e-6)

        # Perturb the O-H bond and verify SHAKE restores exp_len while keeping atom 0 fixed.
        p0 = sub.positions[0].clone()
        stretched = sub.positions.clone()
        stretched[exp_pairs[0][1], 2] += 0.35
        sub.set_constrained_positions(stretched)
        assert torch.allclose(sub.positions[0], p0, atol=1e-12)
        dist = float(
            torch.linalg.norm(
                sub.positions[exp_pairs[0][1]] - sub.positions[exp_pairs[0][0]]
            ).item()
        )
        assert dist == pytest.approx(exp_len, abs=1e-8)


def test_fixatoms_and_fixbondlengths_reject_out_of_range_indices() -> None:
    """Out-of-range indices must raise SCGOValidationError instead of wrapping modulo."""
    from ase.constraints import FixBondLengths

    from scgo.exceptions import SCGOValidationError
    from scgo.utils.helpers import extract_fixatoms_indices

    atoms = Atoms("H4", positions=[[0, 0, i] for i in range(4)])
    atoms.set_constraint(ASEFixAtoms(indices=[5]))
    with pytest.raises(SCGOValidationError, match="out of range"):
        collect_ase_fixatoms_indices(atoms)
    with pytest.raises(SCGOValidationError, match="out of range"):
        extract_fixatoms_indices(atoms)

    _, collect_ase_fixbondlengths = _import_torchsim_constraints()
    atoms2 = Atoms("H4", positions=[[0, 0, i] for i in range(4)])
    atoms2.set_constraint(FixBondLengths([(0, 9)]))
    with pytest.raises(SCGOValidationError, match="out of range"):
        collect_ase_fixbondlengths(atoms2)


def test_fixbondlengths_validates_fixed_local_lengths_and_preserves_fixed_in_select() -> (
    None
):
    """B2: validate ``_fixed_local_idx``/``_fixed_system_idx`` lengths and preserve ``fixed_atom_indices``."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths
    from scgo.exceptions import SCGOValidationError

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
