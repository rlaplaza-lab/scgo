"""GPU smoke and latest-model parity tests for UPET/PET + TorchSim."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths

from scgo.constants import DEFAULT_UPET_MODEL, DEFAULT_UPET_VERSION
from tests.integration.gpu_smoke_common import (
    assert_cuda_autobatcher,
    assert_fixatoms_and_fixbondlengths_gpu,
    assert_gpu_run_go,
    assert_parallel_nebbatch_matches_serial_ase_neb,
    assert_relax_batch,
    build_cuda_relaxer,
    ethanol_molecule,
    pt4_distorted,
)

_UPET_RELAXER = {
    "model_kind": "upet",
    "upet_model_name": DEFAULT_UPET_MODEL,
    "upet_version": DEFAULT_UPET_VERSION,
}


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_torchsim_batch_relaxer_uses_cuda_and_autobatcher() -> None:
    """UPET TorchSim relaxer (pet-mad-s v1.6.0) must land on CUDA with InFlight autobatching."""
    relaxer = build_cuda_relaxer(
        **_UPET_RELAXER,
        force_tol=0.1,
        max_steps=5,
        expected_max_atoms=40,
        max_atoms_to_try=40,
    )
    assert_cuda_autobatcher(relaxer)


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_torchsim_relax_batch_gpu() -> None:
    """Batched GPU relaxation for a tiny Pt4 population with cell restoration."""
    relaxer = build_cuda_relaxer(
        **_UPET_RELAXER,
        force_tol=0.2,
        max_steps=20,
        expected_max_atoms=20,
        max_atoms_to_try=20,
    )
    assert_relax_batch(relaxer, steps=20, check_restored_cell=True)


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_torchsim_relax_batch_fixatoms_and_fixbondlengths_gpu() -> None:
    """Constrained batched UPET GPU relaxation (FixAtoms + FixBondLengths, gas + 2D PBC)."""
    relaxer = build_cuda_relaxer(
        **_UPET_RELAXER,
        force_tol=0.15,
        max_steps=12,
        expected_max_atoms=30,
        max_atoms_to_try=30,
    )
    assert_fixatoms_and_fixbondlengths_gpu(relaxer, check_restored_cell=True)

    # 2D slab-PBC OH straddling periodic boundary (metatomic zeros non-periodic c).
    slab_like = Atoms(
        "Pt2OH",
        positions=[
            [0.40, 1.00, 5.00],
            [3.00, 3.20, 5.00],
            [0.20, 1.80, 7.05],
            [9.23, 1.80, 7.05],
        ],
        cell=[10.0, 10.0, 20.0],
        pbc=(True, True, False),
    )
    slab_like.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    mic_oh = float(slab_like.get_distance(2, 3, mic=True))
    assert mic_oh == pytest.approx(0.97, abs=1e-6)

    [(e_pbc, rel_pbc)] = relaxer.relax_batch([slab_like.copy()], steps=10)
    assert np.isfinite(e_pbc)
    assert float(rel_pbc.cell[2, 2]) == pytest.approx(20.0, abs=1e-8)
    assert float(rel_pbc.get_distance(2, 3, mic=True)) == pytest.approx(
        mic_oh, abs=1e-5
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_latest_models_and_torchsim_parity_gpu() -> None:
    """Latest PET checkpoints evaluate on CUDA with ASE <-> TorchSim parity."""
    from scgo.calculators.torchsim_helpers import (
        TorchSimBatchRelaxer,
        build_torchsim_relaxer,
    )
    from scgo.calculators.upet_helpers import UPET
    from scgo.utils.run_helpers import cleanup_torch_cuda

    pt4 = pt4_distorted()
    ethanol = ethanol_molecule()

    cases = (
        ("pet-mad-s", "1.6.0", False, pt4),
        ("pet-mad-s", "1.6.0", True, pt4),
        ("pet-mad-s", "1.5.0", False, pt4),
        ("pet-omat-s", "1.0.0", False, pt4),
        ("pet-omad-s", "1.0.0", False, pt4),
        ("pet-mols-s", "1.1.0", False, ethanol),
    )
    e_mad16_cons: float | None = None
    e_mad16_nc: float | None = None

    for model_name, version, non_conservative, sample in cases:
        calc = UPET(
            model_name=model_name,
            version=version,
            device="cuda",
            non_conservative=non_conservative,
        )
        assert calc.device == "cuda"

        ase_atoms = sample.copy()
        ase_atoms.calc = calc
        e_ase = float(ase_atoms.get_potential_energy())
        f_ase = np.asarray(ase_atoms.get_forces(), dtype=np.float64)
        assert np.isfinite(e_ase)
        assert np.all(np.isfinite(f_ase))

        # 1) Live-model extraction path via build_torchsim_relaxer(calc, ...).
        relaxer = build_torchsim_relaxer(
            calc,
            fmax=0.05,
            max_steps=10,
            expected_max_atoms=32,
        )
        assert str(relaxer.device).startswith("cuda")
        # Live AtomisticModel must be shared directly (no redundant checkpoint reload).
        meta_calc = getattr(calc._inner, "calculator", None)
        assert meta_calc is not None
        assert getattr(relaxer.model, "_model", None) is meta_calc.model()
        [(e_ts, ts_atoms)] = relaxer.relax_batch([sample.copy()], steps=0)
        f_ts = np.asarray(ts_atoms.arrays["forces"], dtype=np.float64)
        assert ts_atoms.cell.sum() != 0.0
        assert e_ts == pytest.approx(e_ase, abs=1e-3)
        np.testing.assert_allclose(f_ts, f_ase, atol=1e-3, rtol=1e-3)

        # 2) Standalone TorchSimBatchRelaxer reload + short relaxation on default v1.6.0.
        if model_name == "pet-mad-s" and version == "1.6.0" and not non_conservative:
            standalone = TorchSimBatchRelaxer(
                device="cuda",
                model_kind="upet",
                upet_model_name=model_name,
                upet_version=version,
                force_tol=0.05,
                max_steps=5,
                expected_max_atoms=32,
                max_atoms_to_try=32,
            )
            [(e_reload, reload_atoms)] = standalone.relax_batch(
                [sample.copy()], steps=0
            )
            assert e_reload == pytest.approx(e_ase, abs=1e-3)
            np.testing.assert_allclose(
                reload_atoms.arrays["forces"], f_ase, atol=1e-3, rtol=1e-3
            )
            [(e_rel, rel_atoms)] = standalone.relax_batch([sample.copy()], steps=3)
            assert np.isfinite(e_rel)
            assert e_rel <= e_ase + 1e-4
            assert np.all(np.isfinite(rel_atoms.get_positions()))
            del standalone

        if model_name == "pet-mad-s" and version == "1.6.0":
            if non_conservative:
                e_mad16_nc = e_ase
            else:
                e_mad16_cons = e_ase

        del relaxer, calc, ase_atoms
        cleanup_torch_cuda()

    assert e_mad16_cons is not None and e_mad16_nc is not None
    # Direct-force mode shares the energy head with conservative mode.
    assert e_mad16_nc == pytest.approx(e_mad16_cons, abs=1e-3)

    # Also verify PET-OMOL v1.0.0 ASE evaluation on CUDA (charge/spin-aware checkpoint).
    omol_calc = UPET(model_name="pet-omol-s", version="1.0.0", device="cuda")
    omol_ethanol = ethanol.copy()
    omol_ethanol.calc = omol_calc
    assert np.isfinite(float(omol_ethanol.get_potential_energy()))
    assert np.all(np.isfinite(omol_ethanol.get_forces()))
    del omol_ethanol, omol_calc
    cleanup_torch_cuda()


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_parallel_nebbatch_matches_serial_ase_neb_gpu(
    cu3_triangle: Atoms, cu3_linear: Atoms, cu3_bent: Atoms
) -> None:
    """Two distinct Cu3 bands through GPU relax_neb_bands match serial ASE UPET NEB."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.calculators.upet_helpers import UPET

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        model_kind="upet",
        upet_model_name=DEFAULT_UPET_MODEL,
        upet_version=DEFAULT_UPET_VERSION,
        force_tol=0.05,
        max_steps=100,
    )
    assert_parallel_nebbatch_matches_serial_ase_neb(
        cu3_triangle,
        cu3_linear,
        cu3_bent,
        relaxer=relaxer,
        calc_factory=lambda: UPET(
            model_name=DEFAULT_UPET_MODEL,
            version=DEFAULT_UPET_VERSION,
            device="cuda",
        ),
        backend_label="UPET",
    )


@pytest.mark.gpu_smoke
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_run_go_gpu_smoke(tmp_path: Path) -> None:
    """Short UPET (pet-mad-s v1.6.0) GO campaign on GPU (gas Pt4) for Kaggle CI."""
    from scgo.param_presets import get_low_effort_upet_ga_params

    params = get_low_effort_upet_ga_params(system_type="gas_cluster", seed=42)
    assert_gpu_run_go(
        params,
        output_dir=tmp_path / "upet_go",
        model_kind="upet",
        require_autobatcher=True,
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_graphite_stacking_and_defected_relaxation_gpu() -> None:
    """Bernal AB HOPG energetics (including ASE UPET on CUDA) and defected relaxation."""
    from scgo.calculators.upet_helpers import UPET
    from tests.integration.gpu_smoke_common import (
        assert_graphite_stacking_and_defected_relaxation_gpu,
    )

    calc = UPET(
        model_name=DEFAULT_UPET_MODEL,
        version=DEFAULT_UPET_VERSION,
        device="cuda",
    )
    relaxer = build_cuda_relaxer(
        **_UPET_RELAXER,
        force_tol=0.05,
        max_steps=120,
        expected_max_atoms=160,
        max_atoms_to_try=160,
    )
    assert_graphite_stacking_and_defected_relaxation_gpu(
        calc, relaxer, backend_label="UPET"
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_upet
def test_upet_get_hessian_matches_finite_difference_and_geodesic_curvature_gpu(
    tmp_path: Path,
) -> None:
    """``UPET.get_hessian`` (conservative & non-conservative) and ``TorchSimBatchRelaxer.get_hessian`` match FD, geodesic curvature, and TS vibrations."""
    from ase.build import fcc111

    from scgo.calculators.upet_helpers import UPET
    from scgo.surface.pbc import normalize_slab_pbc
    from scgo.utils.run_helpers import cleanup_torch_cuda
    from tests.integration.gpu_smoke_common import (
        assert_analytical_hessian_matches_fd_and_geodesic,
        assert_pt_adatom_hop_ts_vibrations_gpu,
        build_stretched_pt3oh_fixture,
    )

    # 1) Conservative UPET (d^2 E / dx_i dx_j) and non-conservative UPET (-dF_i / dx_j) vs FD + geodesic
    h_cons: np.ndarray | None = None
    for nc in (False, True):
        calc = UPET(
            model_name=DEFAULT_UPET_MODEL,
            version=DEFAULT_UPET_VERSION,
            device="cuda",
            non_conservative=nc,
        )
        h_mat = assert_analytical_hessian_matches_fd_and_geodesic(
            calc,
            fd_delta=1e-3,
            h_atol=5e-3,
            geod_atol=5e-3,
            geod_eps=2e-3,
        )
        if not nc:
            h_cons = h_mat
        del calc
        cleanup_torch_cuda()
    assert h_cons is not None

    # 2) TorchSimBatchRelaxer.get_hessian parity + 2D periodic slab (>12 mobile atoms) + CI-NEB TS vibrations
    relaxer = build_cuda_relaxer(
        **_UPET_RELAXER,
        force_tol=0.05,
        max_steps=150,
        expected_max_atoms=64,
        max_atoms_to_try=64,
    )
    pt3oh = build_stretched_pt3oh_fixture()
    h_rel = relaxer.get_hessian(pt3oh)
    assert h_rel is not None
    np.testing.assert_allclose(h_rel, h_cons, atol=1e-4)

    slab_2d = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    normalize_slab_pbc(slab_2d)
    h_slab = relaxer.get_hessian(slab_2d)
    assert h_slab is not None and h_slab.shape == (3 * len(slab_2d), 3 * len(slab_2d))
    assert np.all(np.isfinite(h_slab))

    assert_pt_adatom_hop_ts_vibrations_gpu(relaxer, tmp_path / "upet_ts")
