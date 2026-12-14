"""GPU smoke and latest-model parity tests for UMA + TorchSim."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from scgo.constants import DEFAULT_UMA_MODEL, DEFAULT_UMA_TASK
from tests.integration.gpu_smoke_common import (
    assert_cuda_autobatcher,
    assert_fixatoms_and_fixbondlengths_gpu,
    assert_gpu_run_go,
    assert_parallel_nebbatch_matches_serial_ase_neb,
    assert_relax_batch,
    build_cuda_relaxer,
    ethanol_molecule,
    pt4_cluster,
)

_UMA_RELAXER = {
    "model_kind": "fairchem",
    "fairchem_model_name": DEFAULT_UMA_MODEL,
    "fairchem_task_name": DEFAULT_UMA_TASK,
}


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_torchsim_batch_relaxer_uses_cuda_and_autobatcher() -> None:
    """UMA TorchSim relaxer (uma-s-1p2p1) must land on CUDA with InFlight autobatching."""
    relaxer = build_cuda_relaxer(
        **_UMA_RELAXER,
        force_tol=0.1,
        max_steps=5,
        expected_max_atoms=40,
        max_atoms_to_try=40,
    )
    assert_cuda_autobatcher(relaxer)


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_torchsim_relax_batch_gpu() -> None:
    """Batched GPU relaxation for a tiny Pt4 population under uma-s-1p2p1."""
    relaxer = build_cuda_relaxer(
        **_UMA_RELAXER,
        force_tol=0.2,
        max_steps=20,
        expected_max_atoms=20,
        max_atoms_to_try=20,
    )
    assert_relax_batch(relaxer, steps=20)


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_torchsim_relax_batch_fixatoms_and_fixbondlengths_gpu() -> None:
    """Constrained batched UMA GPU relaxation (FixAtoms + FixBondLengths)."""
    relaxer = build_cuda_relaxer(
        **_UMA_RELAXER,
        force_tol=0.15,
        max_steps=12,
        expected_max_atoms=24,
        max_atoms_to_try=24,
    )
    assert_fixatoms_and_fixbondlengths_gpu(relaxer)


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_latest_models_and_torchsim_parity_gpu() -> None:
    """All latest uma-s-1p2p1 checkpoints evaluate on CUDA with ASE <-> TorchSim parity."""
    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer
    from scgo.calculators.uma_helpers import UMA
    from scgo.utils.run_helpers import cleanup_torch_cuda

    ethanol_triplet = ethanol_molecule()
    ethanol_triplet.info["charge"] = 0
    ethanol_triplet.info["spin"] = 3

    cases = (
        ("uma-s-1p2p1", "oc25", pt4_cluster(0)),
        ("uma-s-1p2p1-ft-d4rev", "omol", ethanol_molecule()),
        ("uma-s-1p2p1-ft-d4rev", "omol", ethanol_triplet),
        ("uma-s-1p2p1-ft-r2scan", "omat", pt4_cluster(1)),
    )
    for model_name, task_name, sample in cases:
        calc_batch = UMA(
            model_name=model_name,
            task_name=task_name,
            device="cuda",
            inference_settings="batch",
        )
        assert calc_batch.device == "cuda"

        ase_atoms = sample.copy()
        ase_atoms.calc = calc_batch
        e_ase = float(ase_atoms.get_potential_energy())
        f_ase = np.asarray(ase_atoms.get_forces(), dtype=np.float64)
        assert np.isfinite(e_ase)
        assert np.all(np.isfinite(f_ase))

        relaxer = build_torchsim_relaxer(
            calc_batch,
            fmax=0.05,
            max_steps=10,
            expected_max_atoms=32,
        )
        assert str(relaxer.device).startswith("cuda")
        # Non-Nitro ("batch") UMA calculators share their live FairChem predictor.
        predictor = getattr(calc_batch._inner, "predictor", None)
        assert predictor is not None
        assert getattr(relaxer.model, "predictor", None) is predictor

        [(e_ts, ts_atoms)] = relaxer.relax_batch([sample.copy()], steps=0)
        f_ts = np.asarray(ts_atoms.arrays["forces"], dtype=np.float64)
        assert e_ts == pytest.approx(e_ase, abs=1e-3)
        np.testing.assert_allclose(f_ts, f_ase, atol=1e-3, rtol=1e-3)
        del relaxer, calc_batch, ase_atoms
        cleanup_torch_cuda()

    # Also verify default single-system Nitro UMA calculator agrees with batch mode.
    default_calc = UMA(
        model_name="uma-s-1p2p1",
        task_name="oc25",
        device="cuda",
        inference_settings="default",
    )
    pt4_default = pt4_cluster(0)
    pt4_default.calc = default_calc
    e_default = float(pt4_default.get_potential_energy())
    f_default = np.asarray(pt4_default.get_forces(), dtype=np.float64)
    del pt4_default, default_calc
    cleanup_torch_cuda()

    batch_calc = UMA(
        model_name="uma-s-1p2p1",
        task_name="oc25",
        device="cuda",
        inference_settings="batch",
    )
    pt4_batch = pt4_cluster(0)
    pt4_batch.calc = batch_calc
    assert e_default == pytest.approx(float(pt4_batch.get_potential_energy()), abs=5e-3)
    np.testing.assert_allclose(f_default, pt4_batch.get_forces(), atol=5e-3, rtol=5e-3)
    del pt4_batch, batch_calc
    cleanup_torch_cuda()


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_parallel_nebbatch_matches_serial_ase_neb_gpu(
    cu3_triangle: Atoms, cu3_linear: Atoms, cu3_bent: Atoms
) -> None:
    """Two distinct Cu3 bands through GPU relax_neb_bands match serial ASE UMA NEB."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.calculators.uma_helpers import UMA

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        model_kind="fairchem",
        fairchem_model_name=DEFAULT_UMA_MODEL,
        fairchem_task_name=DEFAULT_UMA_TASK,
        force_tol=0.05,
        max_steps=100,
    )
    assert_parallel_nebbatch_matches_serial_ase_neb(
        cu3_triangle,
        cu3_linear,
        cu3_bent,
        relaxer=relaxer,
        calc_factory=lambda: UMA(
            model_name=DEFAULT_UMA_MODEL,
            task_name=DEFAULT_UMA_TASK,
            device="cuda",
            inference_settings="batch",
        ),
        backend_label="UMA",
    )


@pytest.mark.gpu_smoke
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_run_go_gpu_smoke(tmp_path: Path) -> None:
    """Short UMA (uma-s-1p2p1) GO campaign on GPU (gas Pt4)."""
    from scgo.param_presets import get_low_effort_uma_ga_params

    params = get_low_effort_uma_ga_params(system_type="gas_cluster", seed=42)
    assert_gpu_run_go(
        params,
        output_dir=tmp_path / "uma_go",
        model_kind="fairchem",
        require_autobatcher=True,
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_graphite_stacking_and_defected_relaxation_gpu() -> None:
    """Bernal AB HOPG energetics and defected-graphite top-layer relaxation under UMA."""
    from scgo.calculators.uma_helpers import UMA
    from tests.integration.gpu_smoke_common import (
        assert_graphite_stacking_and_defected_relaxation_gpu,
    )

    calc = UMA(
        model_name=DEFAULT_UMA_MODEL,
        task_name=DEFAULT_UMA_TASK,
        device="cuda",
        inference_settings="batch",
    )
    relaxer = build_cuda_relaxer(
        **_UMA_RELAXER,
        force_tol=0.05,
        max_steps=120,
        expected_max_atoms=160,
        max_atoms_to_try=160,
    )
    assert_graphite_stacking_and_defected_relaxation_gpu(
        calc, relaxer, backend_label="UMA"
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_get_hessian_matches_finite_difference_and_geodesic_curvature_gpu(
    tmp_path: Path,
) -> None:
    """``UMA.get_hessian`` and ``TorchSimBatchRelaxer.get_hessian`` match FD, geodesic curvature, and TS vibrations."""
    from scgo.calculators.uma_helpers import UMA, build_uma_hessian_calculator
    from scgo.utils.run_helpers import cleanup_torch_cuda
    from tests.integration.gpu_smoke_common import (
        assert_analytical_hessian_matches_fd_and_geodesic,
        assert_pt_adatom_hop_ts_vibrations_gpu,
        build_stretched_pt3oh_fixture,
    )

    # 1) Exact float64 non-Nitro UMA analytical Hessian vs float64 central FD & Riemannian geodesic
    calc_f64 = UMA(
        model_name=DEFAULT_UMA_MODEL,
        task_name=DEFAULT_UMA_TASK,
        device="cuda",
        inference_settings=build_uma_hessian_calculator(
            DEFAULT_UMA_MODEL,
            task_name=DEFAULT_UMA_TASK,
            device="cuda",
            dtype="float64",
        ).predictor.inference_settings,
    )
    h_f64 = assert_analytical_hessian_matches_fd_and_geodesic(
        calc_f64,
        fd_delta=1e-4,
        h_atol=1e-3,
        geod_atol=1e-3,
        geod_eps=1e-3,
        hessian_kwargs={"dtype": "float64"},
    )
    # Default float32 (tf32=False) analytical Hessian matches float64 to < 1e-4 eV/A^2
    pt3oh = build_stretched_pt3oh_fixture()
    h_f32 = calc_f64.get_hessian(pt3oh, dtype="float32")
    np.testing.assert_allclose(h_f32, h_f64, atol=1e-4)
    del calc_f64
    cleanup_torch_cuda()

    # 2) omol charge/spin analytical Hessian (OH- singlet)
    calc_omol = UMA(
        model_name=DEFAULT_UMA_MODEL,
        task_name="omol",
        device="cuda",
        inference_settings="batch",
    )
    oh_ion = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    oh_ion.info["charge"] = -1
    oh_ion.info["spin"] = 1
    h_omol = calc_omol.get_hessian(oh_ion, dtype="float64")
    assert h_omol.shape == (6, 6)
    eigs_omol = np.linalg.eigvalsh(h_omol)
    assert np.allclose(eigs_omol[:3], 0.0, atol=1e-4)
    assert float(eigs_omol[-1]) > 50.0
    del calc_omol
    cleanup_torch_cuda()

    # 3) TorchSimBatchRelaxer.get_hessian + end-to-end UMA CI-NEB TS vibrational characterization
    relaxer = build_cuda_relaxer(
        **_UMA_RELAXER,
        force_tol=0.05,
        max_steps=150,
        expected_max_atoms=64,
        max_atoms_to_try=64,
    )
    h_rel = relaxer.get_hessian(pt3oh)
    assert h_rel is not None
    np.testing.assert_allclose(h_rel, h_f64, atol=1e-4)

    assert_pt_adatom_hop_ts_vibrations_gpu(relaxer, tmp_path / "uma_ts")
