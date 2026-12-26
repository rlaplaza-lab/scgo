"""GPU smoke tests for MACE + TorchSim (Kaggle ``gpu_smoke`` / MACE suite)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from scgo.calculators.dispersion import MATPES_R2SCAN_MODEL
from tests.integration.gpu_smoke_common import (
    assert_analytical_hessian_matches_fd_and_geodesic,
    assert_cuda_autobatcher,
    assert_fixatoms_and_fixbondlengths_gpu,
    assert_gpu_run_go,
    assert_parallel_nebbatch_matches_serial_ase_neb,
    assert_pt_adatom_hop_ts_vibrations_gpu,
    assert_relax_batch,
    build_cuda_relaxer,
    build_stretched_pt3oh_fixture,
    ethanol_molecule,
    pt4_distorted,
)

_MACE_RELAXER = {
    "model_kind": "mace",
    "mace_model_name": MATPES_R2SCAN_MODEL,
}


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_torchsim_batch_relaxer_uses_cuda_and_autobatcher() -> None:
    """MACE TorchSim relaxer must land on CUDA with InFlight autobatching."""
    relaxer = build_cuda_relaxer(
        **_MACE_RELAXER,
        force_tol=0.1,
        max_steps=5,
        expected_max_atoms=40,
        max_atoms_to_try=40,
    )
    assert_cuda_autobatcher(relaxer)


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_torchsim_relax_batch_gpu() -> None:
    """Batched GPU relaxation for a tiny Pt4 cluster population."""
    relaxer = build_cuda_relaxer(
        **_MACE_RELAXER,
        force_tol=0.2,
        max_steps=20,
        expected_max_atoms=20,
        max_atoms_to_try=20,
    )
    assert_relax_batch(relaxer, steps=20)


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_torchsim_relax_batch_fixatoms_gpu() -> None:
    """Constrained batched MACE GO on GPU (FixAtoms + FixBondLengths + split/pop)."""
    relaxer = build_cuda_relaxer(
        **_MACE_RELAXER,
        force_tol=0.15,
        max_steps=12,
        expected_max_atoms=24,
        max_atoms_to_try=24,
    )
    assert_fixatoms_and_fixbondlengths_gpu(relaxer)


@pytest.mark.gpu_smoke
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_run_go_gpu_smoke(tmp_path: Path) -> None:
    """Short MACE GO campaign on GPU (gas Pt4) for Kaggle smoke CI."""
    from scgo.param_presets import get_low_effort_torchsim_ga_params

    params = get_low_effort_torchsim_ga_params(system_type="gas_cluster", seed=42)
    assert_gpu_run_go(
        params,
        output_dir=tmp_path / "mace_go",
        model_kind="mace",
        require_autobatcher=True,
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_latest_foundation_models_and_torchsim_parity_gpu() -> None:
    """Latest MACE foundation checkpoints evaluate on CUDA with ASE <-> TorchSim parity."""
    import torch

    from scgo.calculators.mace_helpers import MACE
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.utils.cuda import release_gpu_memory

    pt4 = pt4_distorted()
    ethanol = ethanol_molecule()

    cases = (
        (MATPES_R2SCAN_MODEL, "r2scan", pt4),
        (MATPES_R2SCAN_MODEL, None, pt4),
        ("mace_mpa_medium", None, pt4),
        ("medium-omat-0", None, pt4),
        ("mace_mp_small", None, pt4),
        ("mace_off_small", None, ethanol),
    )
    e_matpes_d3: float | None = None
    e_matpes_raw: float | None = None
    for model_name, dispersion_xc, sample in cases:
        calc = MACE(
            model_name=model_name,
            device="cuda",
            default_dtype="float64",
            dispersion_xc=dispersion_xc,
        )
        assert calc.device == "cuda"

        ase_atoms = sample.copy()
        ase_atoms.calc = calc
        e_ase = float(ase_atoms.get_potential_energy())
        f_ase = np.asarray(ase_atoms.get_forces(), dtype=np.float64)
        assert np.isfinite(e_ase)
        assert np.all(np.isfinite(f_ase))

        relaxer = TorchSimBatchRelaxer(
            device="cuda",
            model_kind="mace",
            mace_model_name=model_name,
            dispersion_xc=dispersion_xc,
            dtype=torch.float64,
            force_tol=0.05,
            max_steps=5,
            expected_max_atoms=32,
            max_atoms_to_try=32,
        )
        assert str(relaxer.device).startswith("cuda")
        [(e_ts, ts_atoms)] = relaxer.relax_batch([sample.copy()], steps=0)
        f_ts = np.asarray(ts_atoms.arrays["forces"], dtype=np.float64)
        assert e_ts == pytest.approx(e_ase, rel=1e-6, abs=1e-5)
        np.testing.assert_allclose(f_ts, f_ase, rtol=1e-5, atol=1e-4)

        # Short batched relaxation must remain finite on CUDA.
        [(e_rel, rel_atoms)] = relaxer.relax_batch([sample.copy()], steps=3)
        assert np.isfinite(e_rel)
        assert e_rel <= e_ase + 1e-4
        assert np.all(np.isfinite(rel_atoms.get_positions()))

        if model_name == MATPES_R2SCAN_MODEL and dispersion_xc == "r2scan":
            e_matpes_d3 = e_ase
        elif model_name == MATPES_R2SCAN_MODEL and dispersion_xc is None:
            e_matpes_raw = e_ase

        del relaxer, calc, ase_atoms
        release_gpu_memory()

    assert e_matpes_d3 is not None and e_matpes_raw is not None
    # Attractive r2SCAN DFT-D3(BJ) contribution lowers total energy on Pt4.
    assert e_matpes_d3 < e_matpes_raw - 1e-3


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_graphite_stacking_and_defected_relaxation_gpu() -> None:
    """Bernal AB HOPG energetics and defected-graphite top-layer relaxation under MACE+D3."""
    from scgo.calculators.mace_helpers import MACE
    from tests.integration.gpu_smoke_common import (
        assert_graphite_stacking_and_defected_relaxation_gpu,
    )

    calc = MACE(model_name=MATPES_R2SCAN_MODEL, device="cuda", default_dtype="float64")
    relaxer = build_cuda_relaxer(
        model_kind="mace",
        mace_model_name=MATPES_R2SCAN_MODEL,
        force_tol=0.05,
        max_steps=120,
        expected_max_atoms=160,
        max_atoms_to_try=160,
    )
    assert_graphite_stacking_and_defected_relaxation_gpu(
        calc, relaxer, backend_label="MACE"
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_parallel_nebbatch_matches_serial_ase_neb_gpu(
    cu3_triangle: Atoms, cu3_linear: Atoms, cu3_bent: Atoms
) -> None:
    """Two distinct Cu3 bands through GPU relax_neb_bands match serial ASE MACE NEB."""
    from scgo.calculators.mace_helpers import MACE
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        model_kind="mace",
        mace_model_name=MATPES_R2SCAN_MODEL,
        force_tol=0.05,
        max_steps=100,
    )
    assert_parallel_nebbatch_matches_serial_ase_neb(
        cu3_triangle,
        cu3_linear,
        cu3_bent,
        relaxer=relaxer,
        calc_factory=lambda: MACE(
            model_name=MATPES_R2SCAN_MODEL,
            device="cuda",
            default_dtype="float64",
        ),
        backend_label="MACE",
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_hessian_and_pt_adatom_hop_ts_vibrations_gpu(
    tmp_path: Path,
) -> None:
    """MACE (+ r2SCAN-D3) analytical Hessian matches central FD/geodesic and characterizes Pt adatom hop TS."""
    from scgo.calculators.mace_helpers import MACE
    from scgo.utils.cuda import release_gpu_memory

    calc = MACE(
        model_name=MATPES_R2SCAN_MODEL,
        device="cuda",
        default_dtype="float64",
        dispersion_xc="r2scan",
    )
    h_f64 = assert_analytical_hessian_matches_fd_and_geodesic(
        calc,
        fd_delta=1e-4,
        h_atol=1e-3,
        geod_atol=1e-3,
        geod_eps=1e-3,
    )
    del calc
    release_gpu_memory()

    pt3oh = build_stretched_pt3oh_fixture()
    relaxer = build_cuda_relaxer(
        **_MACE_RELAXER,
        force_tol=0.05,
        max_steps=150,
        expected_max_atoms=64,
        max_atoms_to_try=64,
    )
    h_rel = relaxer.get_hessian(pt3oh)
    assert h_rel is not None
    np.testing.assert_allclose(h_rel, h_f64, atol=1e-3)

    assert_pt_adatom_hop_ts_vibrations_gpu(relaxer, tmp_path / "mace_ts")
