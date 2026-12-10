"""Tests for ASE FixAtoms -> TorchSim FixAtoms batch mapping."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms as ASEFixAtoms

from scgo.calculators.torchsim_constraints import (
    build_torchsim_fixbondlengths_from_ase_batch,
    collect_ase_fixbondlengths,
)
from scgo.calculators.torchsim_helpers import (
    build_torchsim_fixatoms_from_ase_batch,
    collect_ase_fixatoms_indices,
)


def test_collect_ase_fixatoms_indices_empty() -> None:
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    assert collect_ase_fixatoms_indices(a) == []


def test_collect_ase_fixatoms_indices_one_constraint() -> None:
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    a.set_constraint(ASEFixAtoms(indices=[0]))
    assert collect_ase_fixatoms_indices(a) == [0]


def test_build_torchsim_fixatoms_batch_global_indices() -> None:
    torch = pytest.importorskip("torch")

    s1 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s1.set_constraint(ASEFixAtoms(indices=[0]))
    s2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s2.set_constraint(ASEFixAtoms(indices=[1]))

    c = build_torchsim_fixatoms_from_ase_batch([s1, s2], device=torch.device("cpu"))
    assert c is not None
    assert c.atom_idx.tolist() == [0, 3]


def test_build_torchsim_fixatoms_batch_none_when_unconstrained() -> None:
    torch = pytest.importorskip("torch")

    a = Atoms("H", positions=[[0, 0, 0]])
    assert (
        build_torchsim_fixatoms_from_ase_batch([a], device=torch.device("cpu")) is None
    )


def test_collect_ase_fixatoms_indices_normalizes_negative_index() -> None:
    """K8: ASE allows negative indices; TorchSim needs positive ones."""
    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    a.set_constraint(ASEFixAtoms(indices=[-1]))
    assert collect_ase_fixatoms_indices(a) == [1]


def test_build_torchsim_fixatoms_batch_handles_negative_indices() -> None:
    """K8: negative indices must map to the right *global* batch index."""
    torch = pytest.importorskip("torch")

    s1 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s1.set_constraint(ASEFixAtoms(indices=[-1]))  # -> local 1, global 1
    s2 = Atoms("Cu2", positions=[[0, 0, 0], [1.8, 0, 0]])
    s2.set_constraint(ASEFixAtoms(indices=[-2]))  # -> local 0, global 2

    c = build_torchsim_fixatoms_from_ase_batch([s1, s2], device=torch.device("cpu"))
    assert c is not None
    assert c.atom_idx.tolist() == [1, 2]


def test_fixbondlengths_no_longer_dropped(caplog, monkeypatch) -> None:
    """P3: FixBondLengths is now mapped to a TorchSim constraint (not dropped)."""
    from ase.constraints import FixBondLengths

    from scgo.calculators import torchsim_helpers as th

    monkeypatch.setattr(th, "_WARNED_DROPPED_CONSTRAINTS", set())

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixBondLengths([(0, 1)]))

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"):
        assert collect_ase_fixatoms_indices(a) == []
        assert collect_ase_fixatoms_indices(a) == []

    warnings_seen = [
        rec for rec in caplog.records if "FixBondLengths" in rec.getMessage()
    ]
    assert warnings_seen == []


def test_unsupported_constraint_warns_once(caplog, monkeypatch) -> None:
    """K8: dropped (non-FixAtoms/non-FixBondLengths) constraints reported once."""
    from ase.constraints import FixCartesian

    from scgo.calculators import torchsim_helpers as th

    monkeypatch.setattr(th, "_WARNED_DROPPED_CONSTRAINTS", set())

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixCartesian([0, 1, 2], mask=(True, True, True)))

    with caplog.at_level(logging.WARNING, logger="scgo.calculators.torchsim_helpers"):
        assert collect_ase_fixatoms_indices(a) == []
        assert collect_ase_fixatoms_indices(a) == []

    warnings_seen = [
        rec for rec in caplog.records if "FixCartesian" in rec.getMessage()
    ]
    assert len(warnings_seen) == 1


def test_empty_atoms_multiple_fixatoms_warns_once(caplog) -> None:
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


def test_fixatoms_still_collected_alongside_dropped_constraints(monkeypatch) -> None:
    """A dropped constraint must not hide the FixAtoms indices."""
    from ase.constraints import FixBondLengths

    from scgo.calculators import torchsim_helpers as th

    monkeypatch.setattr(th, "_WARNED_DROPPED_CONSTRAINTS", set())

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint([ASEFixAtoms(indices=[-1]), FixBondLengths([(0, 1)])])
    assert collect_ase_fixatoms_indices(a) == [2]


def test_collect_ase_fixbondlengths_measures_target_lengths() -> None:
    """P3: target bond lengths are read from the initial geometry."""
    from ase.constraints import FixBondLengths

    a = Atoms("H3", positions=[[0, 0, 0], [0, 0, 0.74], [0, 0, 1.5]])
    a.set_constraint(FixBondLengths([(0, 1), (1, 2)]))

    collected = collect_ase_fixbondlengths(a)
    assert len(collected) == 1
    pairs, lengths = collected[0]
    assert pairs.tolist() == [[0, 1], [1, 2]]
    assert lengths.tolist() == pytest.approx([0.74, 0.76], abs=1e-6)


def test_collect_ase_fixbondlengths_with_offset() -> None:
    """P3: batch offsets shift atom indices to global coordinates."""
    from ase.constraints import FixBondLengths

    a = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]])
    a.set_constraint(FixBondLengths([(0, 1)]))

    pairs, _lengths = collect_ase_fixbondlengths(a, offset=4)[0]
    assert pairs.tolist() == [[4, 5]]


def test_collect_ase_fixbondlengths_normalizes_negative_indices_and_skips_empty() -> (
    None
):
    """Negative pair indices normalize modulo len(atoms) before adding offset; empty skipped."""
    from ase.constraints import FixBondLengths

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
    """P3: per-structure bonds are merged into one global TorchSim constraint."""
    torch = pytest.importorskip("torch")
    from ase.constraints import FixBondLengths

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
    """P3: no FixBondLengths -> no TorchSim bond constraint built."""
    torch = pytest.importorskip("torch")

    a = Atoms("H", positions=[[0, 0, 0]])
    assert (
        build_torchsim_fixbondlengths_from_ase_batch([a], device=torch.device("cpu"))
        is None
    )


def test_select_constraint_packs_pairs_when_first_system_dropped(
    monkeypatch,
) -> None:
    """InFlight pop of system 0 must renumber remaining bonds to local [0, 1].

    Also guards the adsorbate CUDA crash: ``select_constraint`` / ``Constraint.to``
    reconstruct via ``__init__`` with device tensors; that must not call
    ``np.asarray`` (CUDA tensors raise ``TypeError`` there).
    """
    torch = pytest.importorskip("torch")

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
    monkeypatch: pytest.MonkeyPatch, torch_mod: object
) -> None:
    """Make ``np.asarray(tensor)`` fail like CUDA ``Tensor.numpy()`` does."""
    real_asarray = np.asarray

    def _asarray_guard(a, *args, **kwargs):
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


def _run_fixbondlengths_simstate_pop(*, device) -> None:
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


def test_fixbondlengths_survives_simstate_pop_of_system_zero(monkeypatch) -> None:
    """torch-sim InFlight pop must leave a valid packed bond constraint.

    CPU CI cannot exercise real CUDA tensors, so ``np.asarray`` is patched to
    reject tensors the way CUDA ``Tensor.numpy()`` does — covering the ORR /
    adsorbate ``initialize_state`` → ``Constraint.to(cuda)`` failure mode.
    """
    torch = pytest.importorskip("torch")
    _patch_asarray_reject_tensors(monkeypatch, torch)
    _run_fixbondlengths_simstate_pop(device=torch.device("cpu"))


@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_fixbondlengths_survives_simstate_to_cuda_and_pop() -> None:
    """Same SimState path on a real CUDA device (user's ORR traceback)."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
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
        pbc=state.pbc,
    )
    assert torch.linalg.norm(delta).item() == pytest.approx(0.5, abs=1e-9)


def test_fixbondlengths_mic_with_metatomic_zeroed_vacuum_vector() -> None:
    """Slab PBC + zeroed c vector must still MIC-wrap and not invert a singular cell.

    UPET metatomic prep zeros the non-periodic lattice vector. Kaggle full UPET
    crashed in ``adjust_forces`` (FIRE init) with LinAlgError on
    ``surface_adsorbate`` / ``surface_cluster_adsorbate``.
    """
    torch = pytest.importorskip("torch")
    torch_sim = pytest.importorskip("torch_sim")
    from ase.constraints import FixBondLengths

    from scgo.calculators.torchsim_constraints import (
        build_torchsim_fixbondlengths_from_ase_batch,
    )
    from scgo.calculators.torchsim_helpers import _prepare_atoms_for_metatomic_torchsim

    atoms = Atoms(
        "OH",
        positions=[[0.1, 0.0, 1.0], [9.6, 0.0, 1.0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=(True, True, False),
    )
    atoms.set_constraint(FixBondLengths([(0, 1)]))
    assert atoms.get_distance(0, 1, mic=True) == pytest.approx(0.5, abs=1e-6)

    prepared = _prepare_atoms_for_metatomic_torchsim(atoms)
    assert float(np.linalg.norm(prepared.cell[2])) == pytest.approx(0.0, abs=1e-12)

    device = torch.device("cpu")
    state = torch_sim.initialize_state([prepared], device, torch.float64)
    built = build_torchsim_fixbondlengths_from_ase_batch([prepared], device=device)
    assert built is not None
    state.constraints = [built]

    # FIRE init calls adjust_forces first; that was the Kaggle LinAlgError.
    built.adjust_forces(state, torch.zeros_like(state.positions))

    stretched = state.positions.clone()
    stretched[1, 0] = 9.8
    state.set_constrained_positions(stretched)

    restored = atoms.copy()
    restored.positions = state.positions.detach().cpu().numpy()
    assert restored.get_distance(0, 1, mic=True) == pytest.approx(0.5, abs=1e-9)


def test_complete_cell_matches_ase_for_missing_lattice_vectors() -> None:
    """TorchSim-column completion is ASE ``complete_cell`` (``find_mic`` step 1)."""
    torch = pytest.importorskip("torch")
    from ase.geometry.cell import complete_cell as ase_complete_cell

    from scgo.calculators.torchsim_constraints import _complete_cell

    cases = {
        "bulk": np.diag([3.0, 4.0, 5.0]),
        "slab": np.array([[10.0, 0.0, 0.5], [0.0, 10.0, 0.4], [0.0, 0.0, 0.0]]),
        "vac_x": np.array([[0.0, 0.0, 0.0], [2.772, 4.801, 0.0], [0.0, 0.0, 3.0]]),
        "wire": np.array([[5.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "gas": np.zeros((3, 3)),
    }
    for name, ase_rows in cases.items():
        ts_cell = torch.as_tensor(ase_rows.T, dtype=torch.float64)
        completed_rows = _complete_cell(ts_cell).T.numpy()
        expected = ase_complete_cell(ase_rows)
        assert np.allclose(completed_rows, expected, atol=1e-10), name
        if name == "slab":
            # Not a Cartesian dummy: the missing vector is a × b.
            a, b = ase_rows[0], ase_rows[1]
            normal = np.cross(a, b)
            normal = normal / np.linalg.norm(normal)
            assert np.allclose(completed_rows[2], normal, atol=1e-10)
            assert not np.allclose(completed_rows[2], [0.0, 0.0, 1.0], atol=1e-3)


def test_bond_mic_matches_ase_find_mic_on_metatomic_zeroed_tilted_slab() -> None:
    """After vesin-style vacuum zeroing, bond MIC still matches ASE ``find_mic``."""
    torch = pytest.importorskip("torch")
    from ase.geometry import find_mic

    from scgo.calculators.torchsim_constraints import _minimum_image_displacement
    from scgo.calculators.torchsim_helpers import _prepare_atoms_for_metatomic_torchsim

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

    prepared = _prepare_atoms_for_metatomic_torchsim(atoms)
    ts_cell = torch.as_tensor(prepared.cell.array.T, dtype=torch.float64)
    pbc = torch.tensor([True, True, False])
    dr = torch.as_tensor(
        (prepared.positions[1] - prepared.positions[0]).reshape(1, 3),
        dtype=torch.float64,
    )
    got = _minimum_image_displacement(dr, ts_cell, pbc).squeeze(0).numpy()
    assert np.allclose(got, expected, atol=1e-8)


def test_fixbondlengths_preserves_float32_dtype_on_init_and_to() -> None:
    """TorchSimFixBondLengths preserves floating tensor dtype in __init__ and .to()."""
    torch = pytest.importorskip("torch")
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
