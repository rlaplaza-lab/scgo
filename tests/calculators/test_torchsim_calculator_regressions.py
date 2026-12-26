"""Targeted CPU regressions for TorchSim batcher calibration, constraints, and MLIP wrappers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms, FixBondLengths

if TYPE_CHECKING:
    import torch

torch = pytest.importorskip("torch")
pytest.importorskip("torch_sim")
from torch_sim.models.interface import ModelInterface  # noqa: E402

from scgo.calculators.ase_batch_relaxer import AseBatchRelaxer  # noqa: E402
from scgo.calculators.inner_calculator import InnerDelegatingCalculator  # noqa: E402
from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer  # noqa: E402


class _SpringPotentialCalc(Calculator):
    """Analytic anharmonic pair potential ``0.5 * k * (r - r0)^2`` with optional charge shift."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, *, k: float = 4.0, r0: float = 1.10) -> None:
        super().__init__()
        self.k = float(k)
        self.r0 = float(r0)
        self.eval_count = 0

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        if properties is None:
            properties = ["energy", "forces"]
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        self.eval_count += 1
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        charge = float(atoms.info.get("charge", 0))
        spin = float(atoms.info.get("spin", 1))
        energy = 0.25 * charge + 0.10 * (spin - 1.0)
        forces = np.zeros_like(pos)
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                vec = pos[j] - pos[i]
                r = float(np.linalg.norm(vec))
                u = vec / max(r, 1e-12)
                dr = r - self.r0
                energy += 0.5 * self.k * dr * dr
                f_ij = self.k * dr * u
                forces[i] += f_ij
                forces[j] -= f_ij
        self.results["energy"] = float(energy)
        self.results["forces"] = forces


class _SpringTorchSimModel(ModelInterface):
    """TorchSim counterpart of ``_SpringPotentialCalc`` (no ``get_hessian`` method)."""

    def __init__(self, *, k: float = 4.0, r0: float = 1.10) -> None:
        super().__init__()
        self._device = torch.device("cpu")
        self._dtype = torch.float64
        self._compute_forces = True
        self._compute_stress = False
        self.k = float(k)
        self.r0 = float(r0)

    def forward(self, state: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        pos = state.positions.to(dtype=torch.float64)
        sys_idx = state.system_idx
        n_sys = int(state.n_systems)
        energies = torch.zeros(n_sys, dtype=torch.float64)
        forces = torch.zeros_like(pos)
        for s in range(n_sys):
            idx = torch.nonzero(sys_idx == s, as_tuple=False).squeeze(-1)
            p_s = pos[idx]
            e_s = torch.tensor(0.0, dtype=torch.float64)
            f_s = torch.zeros_like(p_s)
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    vec = p_s[j] - p_s[i]
                    r = torch.linalg.norm(vec)
                    u = vec / torch.clamp(r, min=1e-12)
                    dr = r - self.r0
                    e_s = e_s + 0.5 * self.k * dr * dr
                    f_ij = self.k * dr * u
                    f_s[i] = f_s[i] + f_ij
                    f_s[j] = f_s[j] - f_ij
            energies[s] = e_s
            forces[idx] = f_s
        return {"energy": energies, "forces": forces}


class _SpringTorchSimModelWithHessian(_SpringTorchSimModel):
    """Subclass exposing ``get_hessian`` for supplied-model Hessian dispatch tests."""

    def get_hessian(self, atoms: Atoms) -> np.ndarray:
        calc = _SpringPotentialCalc(k=self.k, r0=self.r0)
        pos0 = atoms.get_positions().copy()
        n_dof = 3 * len(atoms)
        h = np.zeros((n_dof, n_dof), dtype=np.float64)
        eps = 1e-4
        for a_i in range(len(atoms)):
            for c_i in range(3):
                col = 3 * a_i + c_i
                ap = atoms.copy()
                ap.set_constraint([])
                pp = pos0.copy()
                pp[a_i, c_i] += eps
                ap.set_positions(pp)
                ap.calc = calc
                fp = ap.get_forces().ravel()

                am = atoms.copy()
                am.set_constraint([])
                pm = pos0.copy()
                pm[a_i, c_i] -= eps
                am.set_positions(pm)
                am.calc = calc
                fm = am.get_forces().ravel()
                h[:, col] = (fm - fp) / (2.0 * eps)
        return 0.5 * (h + h.T)


def test_inner_delegating_calculator_invalidates_cache_on_charge_and_spin_changes() -> (
    None
):
    """Changing ``atoms.info['charge']`` or ``atoms.info['spin']`` forces recalculation."""
    inner = _SpringPotentialCalc()

    class _Wrapped(InnerDelegatingCalculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self._inner = inner

    calc = _Wrapped()
    atoms = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.10]])
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    atoms.calc = calc

    e0 = float(atoms.get_potential_energy())
    assert inner.eval_count == 1
    # Identical state hits ASE cache without re-evaluating inner.
    assert float(atoms.get_potential_energy()) == pytest.approx(e0)
    assert inner.eval_count == 1

    atoms.info["charge"] = -1
    e_anion = float(atoms.get_potential_energy())
    assert inner.eval_count == 2
    assert e_anion == pytest.approx(e0 - 0.25)

    atoms.info["spin"] = 3
    e_triplet = float(atoms.get_potential_energy())
    assert inner.eval_count == 3
    assert e_triplet == pytest.approx(e_anion + 0.20)


def test_vram_autocalibration_reprobes_when_incoming_batch_grows_past_clamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 1-item batch clamp must trigger re-calibration when a 50-item batch arrives."""
    relaxer = TorchSimBatchRelaxer(
        model=_SpringTorchSimModel(),
        device="cpu",
        dtype=torch.float64,
    )

    class _FakeBatcher:
        memory_scales_with = "n_atoms"
        cutoff = 6.0
        max_memory_scaler: float | None = None
        _scgo_vram_clamped_groups: int | None = None
        _scgo_min_group_scaler: float | None = None

    monkeypatch.setattr(
        relaxer, "_ts", SimpleNamespace(InFlightAutoBatcher=_FakeBatcher)
    )
    monkeypatch.setattr(relaxer, "device", torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    calls: list[int] = []

    def _fake_calibrate(
        _ts_mod: Any,
        _device: Any,
        _dtype: Any,
        system_in: Any,
        model: Any,
        *,
        probe_cap: int,
        memory_scales_with: str,
        cutoff: float,
        max_memory_padding: float,
        target_vram_fraction: float,
    ) -> tuple[float, int | None, float]:
        _ = (
            model,
            probe_cap,
            memory_scales_with,
            cutoff,
            max_memory_padding,
            target_vram_fraction,
        )
        n_grp = len(system_in)
        calls.append(n_grp)
        if n_grp == 1:
            return (4.0, 1, 4.0)
        return (180.0, None, 4.0)

    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.calibrate_vram_with_meta", _fake_calibrate
    )

    batcher = _FakeBatcher()
    one_item = [Atoms("Pt4", positions=np.zeros((4, 3)))]
    relaxer._maybe_calibrate_batcher_vram(
        batcher, one_item, relaxer.model, probe_cap=200
    )
    assert batcher.max_memory_scaler == pytest.approx(4.0)
    assert batcher._scgo_vram_clamped_groups == 1
    assert calls == [1]

    # Same 1-item size does not re-probe.
    relaxer._maybe_calibrate_batcher_vram(
        batcher, one_item, relaxer.model, probe_cap=200
    )
    assert calls == [1]

    # Larger 50-item batch exceeds clamped_groups=1 -> re-probes up to 180.0!
    fifty_items = [Atoms("Pt4", positions=np.zeros((4, 3))) for _ in range(50)]
    relaxer._maybe_calibrate_batcher_vram(
        batcher, fifty_items, relaxer.model, probe_cap=200
    )
    assert calls == [1, 50]
    assert batcher.max_memory_scaler == pytest.approx(180.0)
    assert batcher._scgo_vram_clamped_groups is None

    # Denser incoming group (e.g. contracted Stage-2 NEB band) exceeding the
    # cached scaler triggers a proactive re-probe instead of a max_metric crash.
    monkeypatch.setattr(
        "scgo.calculators.torchsim_helpers.max_incoming_group_scaler",
        lambda *_a, **_k: 220.0,
    )
    relaxer._maybe_calibrate_batcher_vram(
        batcher, one_item, relaxer.model, probe_cap=200
    )
    assert calls == [1, 50, 1]
    assert batcher.max_memory_scaler == pytest.approx(4.0)


def test_vram_batcher_state_captures_upward_recalibration_and_numpy_scaler_fastpath() -> (
    None
):
    """Upward re-calibration on a smaller batch updates scaler without shrinking cap."""
    from scgo.calculators.torchsim_autobatch import (
        VramBatcherState,
        max_incoming_group_scaler,
    )

    state = VramBatcherState(max_memory_scaler=50.0, scaler_cap_atoms=500)
    state.capture_from_batcher(
        SimpleNamespace(max_memory_scaler=120.0, _scgo_vram_clamped_groups=None),
        probe_cap=200,
    )
    assert state.max_memory_scaler == pytest.approx(120.0)
    assert state.scaler_cap_atoms == 500

    # Lower scaler at smaller probe_cap does not overwrite the higher cached scaler.
    state.capture_from_batcher(SimpleNamespace(max_memory_scaler=40.0), probe_cap=200)
    assert state.max_memory_scaler == pytest.approx(120.0)
    assert state.scaler_cap_atoms == 500

    # Numpy fast-path avoids constructing a SimState for Sequence[Atoms].
    class _ForbidInit:
        def initialize_state(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError("initialize_state must not be called on fast path")

    gas = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], pbc=False)
    bulk = Atoms(
        "Cu4",
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    got = max_incoming_group_scaler(
        _ForbidInit(),
        torch.float64,
        [gas, bulk],
        memory_scales_with="n_atoms_x_density",
        cutoff=6.0,
    )
    # gas: 2 * 2 / (2*2*3 / 1000) = 333.33; bulk: 4 * 4 / (64 / 1000) = 250.0
    assert got == pytest.approx(4.0 / (12.0 / 1000.0))


def test_oom_scaler_backoff_is_scoped_by_kind_and_respects_single_group_floor() -> None:
    """NEB vs GO OOM backoff never cross-contaminates scalers and clamps at single-group floor."""
    relaxer = TorchSimBatchRelaxer(
        model=_SpringTorchSimModel(),
        device="cpu",
        dtype=torch.float64,
    )
    opt_b = SimpleNamespace(
        max_memory_scaler=100.0,
        _scgo_min_group_scaler=60.0,
        _scgo_vram_clamped_groups=10,
    )
    stat_b = SimpleNamespace(
        max_memory_scaler=120.0,
        _scgo_min_group_scaler=30.0,
        _scgo_vram_clamped_groups=12,
    )
    relaxer._optimize_batcher = opt_b
    relaxer._static_batcher = stat_b
    neb_vram = relaxer._neb_vram_state
    neb_vram.max_memory_scaler = 80.0
    neb_vram.min_group_scaler = 20.0

    # NEB backoff touches ONLY NEB VRAM state.
    assert relaxer._backoff_batcher_scalers(0.5, kind="neb") is True
    assert neb_vram.max_memory_scaler == pytest.approx(40.0)
    assert opt_b.max_memory_scaler == pytest.approx(100.0)
    assert stat_b.max_memory_scaler == pytest.approx(120.0)

    # Relax backoff touches ONLY _optimize_batcher and clamps at floor * 1.0001.
    assert relaxer._backoff_batcher_scalers(0.5, kind="relax") is True
    assert opt_b.max_memory_scaler == pytest.approx(60.0 * 1.0001)
    assert neb_vram.max_memory_scaler == pytest.approx(40.0)
    assert stat_b.max_memory_scaler == pytest.approx(120.0)

    # Second relax backoff at floor returns False instead of shrinking below 1 group.
    assert relaxer._backoff_batcher_scalers(0.5, kind="relax") is False


def test_supplied_model_get_hessian_and_ase_vs_torchsim_constrained_hessian_parity() -> (
    None
):
    """Supplied-model ``get_hessian`` works and ASE vs TorchSim constrained spectra match."""
    from scgo.ts_search.neb_interpolation import _forces_from_relaxer
    from scgo.ts_search.neb_surface import (
        constrained_vibrational_spectrum,
        finite_difference_hessian,
    )

    # 3-atom system with atom 0 fixed and stretched bond (1, 2) under nonzero tension!
    atoms = Atoms(
        "PtOH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.15],
            [0.95, 0.0, 1.75],  # d(1,2) ~ 1.123 != r0=1.10 -> nonzero bond tension
        ],
    )
    atoms.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(1, 2)])])

    ts_model_analytic = _SpringTorchSimModelWithHessian(k=5.0, r0=1.10)
    ts_relaxer_analytic = TorchSimBatchRelaxer(
        model=ts_model_analytic,
        device="cpu",
        dtype=torch.float64,
    )
    h_supplied = ts_relaxer_analytic.get_hessian(atoms)
    assert h_supplied is not None
    assert h_supplied.shape == (9, 9)

    # Supplied model WITHOUT get_hessian returns None (never loads mismatched default MACE!).
    ts_relaxer_fd = TorchSimBatchRelaxer(
        model=_SpringTorchSimModel(k=5.0, r0=1.10),
        device="cpu",
        dtype=torch.float64,
    )
    assert ts_relaxer_fd.get_hessian(atoms) is None

    ase_relaxer = AseBatchRelaxer(
        calculator=_SpringPotentialCalc(k=5.0, r0=1.10),
        force_tol=0.05,
        max_steps=10,
        preserve_frame=False,
    )

    # Compare FD Hessians & constrained vibrational spectra across AseBatchRelaxer and TorchSimBatchRelaxer
    h_fd_ts = finite_difference_hessian(
        atoms, lambda imgs: _forces_from_relaxer(ts_relaxer_fd, imgs)
    )
    h_fd_ase = finite_difference_hessian(
        atoms, lambda imgs: _forces_from_relaxer(ase_relaxer, imgs)
    )
    assert ase_relaxer.preserve_frame is False
    np.testing.assert_allclose(h_fd_ts, h_fd_ase, atol=1e-6)

    f0_ts = _forces_from_relaxer(ts_relaxer_fd, [atoms])[0]
    f0_ase = _forces_from_relaxer(ase_relaxer, [atoms])[0]
    np.testing.assert_allclose(f0_ts, f0_ase, atol=1e-8)

    spec_ts = constrained_vibrational_spectrum(atoms, h_fd_ts, forces=f0_ts)
    spec_ase = constrained_vibrational_spectrum(atoms, h_fd_ase, forces=f0_ase)
    # 9 total DOFs - 3 (FixAtoms[0]) - 1 (FixBondLengths[(1,2)]) = 5 vibrational modes
    assert spec_ts["freqs_cm"].size == 5
    np.testing.assert_allclose(spec_ts["freqs_cm"], spec_ase["freqs_cm"], atol=1e-3)


@pytest.mark.requires_molsymm
def test_torchsim_point_group_select_constraint_handles_permuted_system_order() -> None:
    """``TorchSimPointGroupProjection.select_constraint`` maps entries with out-of-order ``system_idx``."""
    from scgo.calculators.torchsim_constraints import TorchSimPointGroupProjection

    zs_pt4 = [78, 78, 78, 78]
    zs_au6 = [79, 79, 79, 79, 79, 79]
    # Entry 0 belongs to system 1 (atoms 6..10), entry 1 belongs to system 0 (atoms 0..6)!
    constraint = TorchSimPointGroupProjection(
        [zs_pt4, zs_au6],
        "C2v",
        tol=1e-2,
        system_offsets=[6, 0],
        system_idx=[1, 0],
        local_offsets=[0, 0],
    )
    # Drop system 0 (6 Au atoms) and keep system 1 (4 Pt atoms) via boolean masks.
    atom_mask = torch.tensor([False] * 6 + [True] * 4, dtype=torch.bool)
    system_mask = torch.tensor([False, True], dtype=torch.bool)
    kept = constraint.select_constraint(atom_mask, system_mask)
    assert kept is not None
    assert kept.atomic_numbers == [zs_pt4]
    assert kept.system_offsets == [0]
    assert kept.system_idx.tolist() == [0]


def test_upet_extra_input_fallback_raises_not_implemented_for_fd_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``UPET.get_hessian`` raises ``NotImplementedError`` (triggering FD fallback) when ``requested_inputs`` is non-empty."""
    import scgo.calculators.upet_helpers as upet_mod
    from scgo.exceptions import SCGOConfigurationError
    from scgo.utils.helpers import is_true_minimum

    monkeypatch.setattr(
        upet_mod, "try_extract_torchsim_model_from_upet_calculator", lambda _c: None
    )

    # 1. Model with requested_inputs={"charge": ...} raises NotImplementedError -> is_true_minimum falls back to FD!
    class _ExtraInputUpetStub(_SpringPotentialCalc):
        def __init__(self) -> None:
            super().__init__(k=8.0, r0=0.75)
            self._hessian_mm = None
            self._inner = SimpleNamespace(
                model=SimpleNamespace(requested_inputs=lambda: {"charge": object()})
            )

        def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
            return upet_mod.UPET.get_hessian(cast(Any, self), atoms)

    calc_extra = _ExtraInputUpetStub()
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])
    atoms.calc = calc_extra
    with pytest.raises(NotImplementedError, match="requesting extra inputs"):
        calc_extra.get_hessian(atoms)
    # is_true_minimum catches NotImplementedError from get_hessian and succeeds via FD!
    atoms.set_constraint([FixBondLengths([(0, 1)])])
    assert is_true_minimum(atoms, calc_extra) is True

    # 2. Model with empty requested_inputs still raises SCGOConfigurationError when extraction fails.
    calc_empty = _ExtraInputUpetStub()
    calc_empty._inner = SimpleNamespace(model=SimpleNamespace(requested_inputs=dict))
    with pytest.raises(
        SCGOConfigurationError, match="Could not extract MetatomicModel"
    ):
        calc_empty.get_hessian(atoms)


def test_tracked_neb_model_caches_all_endpoints_and_fixbondlengths_handles_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_TrackedNEBModel`` skips endpoint evals once cached; inactive bond forces are no-ops."""
    import torch_sim as ts
    from torch_sim.optimizers import OptimState

    import scgo.calculators.torchsim_neb as ts_neb
    from scgo.calculators.torchsim_constraints import TorchSimFixBondLengths

    monkeypatch.setattr(
        ts_neb,
        "apply_constrained_neb_forces",
        lambda _state, _energy, raw_forces, **_kw: raw_forces,
    )

    calls: list[int] = []

    class _CountingSpring(_SpringTorchSimModel):
        def forward(self, state: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            calls.append(int(state.n_systems))
            return super().forward(state, **kwargs)

    band = [
        Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0 + 0.1 * k]])
        for k in range(3)
    ]
    st = ts.initialize_state(band, torch.device("cpu"), torch.float64)
    st.group_idx = torch.zeros(3, dtype=torch.long)
    st.system_extras["scgo_band_id"] = torch.zeros(3, dtype=torch.long)
    st.system_extras["scgo_band_role"] = torch.tensor([-1, 0, 1], dtype=torch.long)

    tracked = ts_neb._tracked_neb_model_cls()(
        _CountingSpring(), n_bands=1, spring_constant=0.1, climb=False
    )
    assert tracked._all_endpoints_cached is False
    out0 = tracked(st)
    assert calls == [3]
    assert tracked._all_endpoints_cached is True

    opt_st = OptimState.from_state(
        st, energy=out0["energy"], forces=out0["forces"], stress=None
    )
    tracked(opt_st)
    # Only the 1 interior image is evaluated once endpoints are cached.
    assert calls == [3, 1]

    tracked.reset_step_tracking()
    assert tracked._all_endpoints_cached is False

    # All-fixed endpoints in TorchSimFixBondLengths.adjust_forces leave forces unchanged without sync.
    st1 = ts.initialize_state([band[0]], torch.device("cpu"), torch.float64)
    con = TorchSimFixBondLengths([[0, 1]], [1.0], fixed_atom_indices=[0, 1])
    f = torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], dtype=torch.float64)
    f_orig = f.clone()
    con.adjust_forces(st1, f)
    assert torch.equal(f, f_orig)
