"""Parametrized GPU smoke and parity tests for MACE, UMA, and UPET + TorchSim."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator

from scgo.calculators.dispersion import MATPES_R2SCAN_MODEL
from scgo.constants import (
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    DEFAULT_UPET_MODEL,
    DEFAULT_UPET_VERSION,
)
from tests.integration.gpu_smoke_common import (
    assert_analytical_hessian_matches_fd_and_geodesic,
    assert_cuda_autobatcher,
    assert_fixatoms_and_fixbondlengths_gpu,
    assert_gpu_run_go,
    assert_graphite_stacking_and_defected_relaxation_gpu,
    assert_parallel_nebbatch_matches_serial_ase_neb,
    assert_point_group_and_alloy_go_gpu,
    assert_pt_adatom_hop_ts_vibrations_gpu,
    assert_relax_batch,
    build_cuda_relaxer,
    build_stretched_pt3oh_fixture,
    ethanol_molecule,
    pt2oh_slab_2d,
    pt4_cluster,
    pt4_distorted,
)

_RELAXER_SPECS: dict[str, dict[str, Any]] = {
    "mace": {"model_kind": "mace", "mace_model_name": MATPES_R2SCAN_MODEL},
    "uma": {
        "model_kind": "fairchem",
        "fairchem_model_name": DEFAULT_UMA_MODEL,
        "fairchem_task_name": DEFAULT_UMA_TASK,
    },
    "upet": {
        "model_kind": "upet",
        "upet_model_name": DEFAULT_UPET_MODEL,
        "upet_version": DEFAULT_UPET_VERSION,
    },
}


def _make_relaxer(
    backend: str,
    *,
    force_tol: float,
    max_steps: int,
    max_atoms: int,
    **extra: Any,
) -> Any:
    return build_cuda_relaxer(
        **_RELAXER_SPECS[backend],
        force_tol=force_tol,
        max_steps=max_steps,
        expected_max_atoms=max_atoms,
        max_atoms_to_try=max_atoms,
        **extra,
    )


def _make_cuda_calc(backend: str) -> Calculator:
    if backend == "mace":
        from scgo.calculators.mace_helpers import MACE

        return MACE(
            model_name=MATPES_R2SCAN_MODEL, device="cuda", default_dtype="float64"
        )
    if backend == "uma":
        from scgo.calculators.uma_helpers import UMA

        return UMA(
            model_name=DEFAULT_UMA_MODEL,
            task_name=DEFAULT_UMA_TASK,
            device="cuda",
            inference_settings="batch",
        )
    from scgo.calculators.upet_helpers import UPET

    return UPET(
        model_name=DEFAULT_UPET_MODEL,
        version=DEFAULT_UPET_VERSION,
        device="cuda",
    )


def _low_effort_go_params(backend: str) -> tuple[Any, str]:
    from scgo.param_presets import get_low_effort_torchsim_ga_params

    specs: dict[str, tuple[str, str]] = {
        "mace": ("MACE", "mace"),
        "uma": ("UMA", "fairchem"),
        "upet": ("UPET", "upet"),
    }
    calculator, model_kind = specs[backend]
    return (
        get_low_effort_torchsim_ga_params(
            calculator, system_type="gas_cluster", seed=42
        ),
        model_kind,
    )


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_torchsim_batch_relaxer_uses_cuda_and_autobatcher(backend: str) -> None:
    """MLIP TorchSim relaxer must land on CUDA with InFlight autobatching."""
    assert_cuda_autobatcher(
        _make_relaxer(backend, force_tol=0.1, max_steps=5, max_atoms=40)
    )


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_torchsim_relax_batch_gpu(backend: str) -> None:
    """Batched GPU relaxation for a tiny Pt4 population."""
    relaxer = _make_relaxer(backend, force_tol=0.2, max_steps=20, max_atoms=20)
    assert_relax_batch(relaxer, steps=20, check_restored_cell=(backend == "upet"))


@pytest.mark.gpu_smoke
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_torchsim_relax_batch_fixatoms_and_fixbondlengths_gpu(
    backend: str,
) -> None:
    """Constrained batched GPU relaxation (FixAtoms + FixBondLengths + 2D PBC)."""
    relaxer = _make_relaxer(backend, force_tol=0.15, max_steps=12, max_atoms=30)
    assert_fixatoms_and_fixbondlengths_gpu(
        relaxer, check_restored_cell=(backend == "upet")
    )
    slab_like = pt2oh_slab_2d(constrained=True)
    mic_oh = float(slab_like.get_distance(2, 3, mic=True))
    assert mic_oh == pytest.approx(0.97, abs=1e-6)
    [(e_pbc, rel_pbc)] = relaxer.relax_batch([slab_like.copy()], steps=10)
    assert np.isfinite(e_pbc)
    np.testing.assert_allclose(
        rel_pbc.get_positions()[:2], slab_like.get_positions()[:2], atol=1e-6
    )
    assert float(rel_pbc.cell[2, 2]) == pytest.approx(20.0, abs=1e-8)
    assert float(rel_pbc.get_distance(2, 3, mic=True)) == pytest.approx(
        mic_oh, abs=1e-5
    )


@pytest.mark.gpu_smoke
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_point_group_projection_and_alloy_go_gpu(
    backend: str, tmp_path: Path
) -> None:
    """CUDA TorchSimPointGroupProjection (+ FixBondLengths) and C2v Au2Pt2 alloy GO."""
    params, _ = _low_effort_go_params(backend)
    assert_point_group_and_alloy_go_gpu(
        _make_relaxer(
            backend,
            force_tol=0.1,
            max_steps=15,
            max_atoms=20,
            target_point_group="C2v",
            symmetry_tol=0.05,
        ),
        params,
        output_dir=tmp_path / f"{backend}_pg_alloy_go",
    )


@pytest.mark.gpu_smoke
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_run_go_gpu_smoke(backend: str, tmp_path: Path) -> None:
    """Short MLIP GO campaign on GPU (gas Pt4)."""
    params, model_kind = _low_effort_go_params(backend)
    assert_gpu_run_go(
        params,
        output_dir=tmp_path / f"{backend}_go",
        model_kind=model_kind,
        require_autobatcher=True,
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_graphite_stacking_and_defected_relaxation_gpu(backend: str) -> None:
    """Bernal AB HOPG energetics and defected-graphite top-layer relaxation on GPU."""
    calc = _make_cuda_calc(backend)
    relaxer = _make_relaxer(backend, force_tol=0.05, max_steps=120, max_atoms=160)
    assert_graphite_stacking_and_defected_relaxation_gpu(
        calc, relaxer, backend_label=backend.upper()
    )


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_parallel_nebbatch_matches_serial_ase_neb_gpu(
    backend: str,
    cu3_triangle: Atoms,
    cu3_linear: Atoms,
    cu3_bent: Atoms,
) -> None:
    """Two distinct Cu3 bands through GPU relax_neb_bands match serial ASE NEB."""
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

    relaxer = TorchSimBatchRelaxer(
        device="cuda",
        **_RELAXER_SPECS[backend],
        force_tol=0.05,
        max_steps=100,
    )
    assert_parallel_nebbatch_matches_serial_ase_neb(
        cu3_triangle,
        cu3_linear,
        cu3_bent,
        relaxer=relaxer,
        calc_factory=lambda: _make_cuda_calc(backend),
        backend_label=backend.upper(),
    )


def _assert_ase_torchsim_parity(
    calc: Calculator,
    sample: Atoms,
    relaxer: Any,
    *,
    abs_e: float,
    atol_f: float,
    rtol_f: float,
    rel_e: float | None = None,
    check_cell: bool = False,
) -> tuple[float, np.ndarray]:
    """Assert ASE energy/forces are finite and match TorchSim steps=0 output."""
    ase_atoms = sample.copy()
    ase_atoms.calc = calc
    e_ase = float(ase_atoms.get_potential_energy())
    f_ase = np.asarray(ase_atoms.get_forces(), dtype=np.float64)
    assert np.isfinite(e_ase) and np.all(np.isfinite(f_ase))
    assert str(relaxer.device).startswith("cuda")
    [(e_ts, ts_atoms)] = relaxer.relax_batch([sample.copy()], steps=0)
    if check_cell:
        assert ts_atoms.cell.sum() != 0.0
    assert e_ts == pytest.approx(e_ase, rel=rel_e, abs=abs_e)
    np.testing.assert_allclose(
        np.asarray(ts_atoms.arrays["forces"], dtype=np.float64),
        f_ase,
        rtol=rtol_f,
        atol=atol_f,
    )
    return e_ase, f_ase


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_mace
def test_mace_latest_foundation_models_and_torchsim_parity_gpu() -> None:
    """Latest MACE foundation checkpoints evaluate on CUDA with ASE <-> TorchSim parity."""
    import torch

    from scgo.calculators.mace_helpers import MACE
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
    from scgo.utils.cuda import release_gpu_memory

    pt4, ethanol = pt4_distorted(), ethanol_molecule()
    matpes_e: dict[str | None, float] = {}
    for model_name, dispersion_xc, sample in (
        (MATPES_R2SCAN_MODEL, "r2scan", pt4),
        (MATPES_R2SCAN_MODEL, None, pt4),
        ("mace_mpa_medium", None, pt4),
        ("medium-omat-0", None, pt4),
        ("mace_mp_small", None, pt4),
        ("mace_off_small", None, ethanol),
    ):
        calc = MACE(
            model_name=model_name,
            device="cuda",
            default_dtype="float64",
            dispersion_xc=dispersion_xc,
        )
        assert calc.device == "cuda"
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
        e_ase, _ = _assert_ase_torchsim_parity(
            calc, sample, relaxer, rel_e=1e-6, abs_e=1e-5, rtol_f=1e-5, atol_f=1e-4
        )
        [(e_rel, rel_atoms)] = relaxer.relax_batch([sample.copy()], steps=3)
        assert (
            np.isfinite(e_rel)
            and e_rel <= e_ase + 1e-4
            and np.all(np.isfinite(rel_atoms.get_positions()))
        )
        if model_name == MATPES_R2SCAN_MODEL:
            matpes_e[dispersion_xc] = e_ase
        del relaxer, calc
        release_gpu_memory()

    assert matpes_e["r2scan"] < matpes_e[None] - 1e-3


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.requires_uma
def test_uma_latest_models_and_torchsim_parity_gpu() -> None:
    """All latest uma-s-1p2p1 checkpoints evaluate on CUDA with ASE <-> TorchSim parity."""
    from scgo.calculators.torchsim_helpers import build_torchsim_relaxer
    from scgo.calculators.uma_helpers import UMA
    from scgo.utils.cuda import release_gpu_memory

    ethanol_triplet = ethanol_molecule()
    ethanol_triplet.info.update({"charge": 0, "spin": 3})
    for model_name, task_name, sample in (
        ("uma-s-1p2p1", "oc25", pt4_cluster(0)),
        ("uma-s-1p2p1", "oc25", pt2oh_slab_2d()),
        ("uma-s-1p2p1-ft-d4rev", "omol", ethanol_molecule()),
        ("uma-s-1p2p1-ft-d4rev", "omol", ethanol_triplet),
        ("uma-s-1p2p1-ft-r2scan", "omat", pt4_cluster(1)),
    ):
        calc = UMA(
            model_name=model_name,
            task_name=task_name,
            device="cuda",
            inference_settings="batch",
        )
        assert calc.device == "cuda"
        relaxer = build_torchsim_relaxer(
            calc, fmax=0.05, max_steps=10, expected_max_atoms=32
        )
        predictor = getattr(calc._inner, "predictor", None)
        assert (
            predictor is not None
            and getattr(relaxer.model, "predictor", None) is predictor
        )
        _assert_ase_torchsim_parity(
            calc, sample, relaxer, abs_e=1e-3, rtol_f=1e-3, atol_f=1e-3
        )
        del relaxer, calc
        release_gpu_memory()

    e_by_mode: dict[str, tuple[float, np.ndarray]] = {}
    for mode in ("default", "batch"):
        calc = UMA(
            model_name="uma-s-1p2p1",
            task_name="oc25",
            device="cuda",
            inference_settings=mode,
        )
        a = pt4_cluster(0)
        a.calc = calc
        e_by_mode[mode] = (
            float(a.get_potential_energy()),
            np.asarray(a.get_forces(), dtype=np.float64),
        )
        del a, calc
        release_gpu_memory()
    assert e_by_mode["default"][0] == pytest.approx(e_by_mode["batch"][0], abs=5e-3)
    np.testing.assert_allclose(
        e_by_mode["default"][1], e_by_mode["batch"][1], atol=5e-3, rtol=5e-3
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
    from scgo.utils.cuda import release_gpu_memory

    pt4, ethanol = pt4_distorted(), ethanol_molecule()
    e_mad16: dict[bool, float] = {}
    for model_name, version, non_conservative, sample in (
        ("pet-mad-s", "1.6.0", False, pt4),
        ("pet-mad-s", "1.6.0", True, pt4),
        ("pet-mad-s", "1.5.0", False, pt4),
        ("pet-omat-s", "1.0.0", False, pt4),
        ("pet-omad-s", "1.0.0", False, pt4),
        ("pet-mols-s", "1.1.0", False, ethanol),
    ):
        calc = UPET(
            model_name=model_name,
            version=version,
            device="cuda",
            non_conservative=non_conservative,
        )
        assert calc.device == "cuda"
        relaxer = build_torchsim_relaxer(
            calc, fmax=0.05, max_steps=10, expected_max_atoms=32
        )
        meta_calc = getattr(calc._inner, "calculator", None)
        assert (
            meta_calc is not None
            and getattr(relaxer.model, "_model", None) is meta_calc.model()
        )
        e_ase, f_ase = _assert_ase_torchsim_parity(
            calc, sample, relaxer, abs_e=1e-3, rtol_f=1e-3, atol_f=1e-3, check_cell=True
        )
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
            assert (
                np.isfinite(e_rel)
                and e_rel <= e_ase + 1e-4
                and np.all(np.isfinite(rel_atoms.get_positions()))
            )
            del standalone
        if model_name == "pet-mad-s" and version == "1.6.0":
            e_mad16[non_conservative] = e_ase
        del relaxer, calc
        release_gpu_memory()

    assert e_mad16[True] == pytest.approx(e_mad16[False], abs=1e-3)
    omol_calc = UPET(model_name="pet-omol-s", version="1.0.0", device="cuda")
    omol_eth = ethanol.copy()
    omol_eth.calc = omol_calc
    assert np.isfinite(float(omol_eth.get_potential_energy())) and np.all(
        np.isfinite(omol_eth.get_forces())
    )
    del omol_eth, omol_calc
    release_gpu_memory()


@pytest.mark.slow
@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("mace", marks=pytest.mark.requires_mace),
        pytest.param("uma", marks=pytest.mark.requires_uma),
        pytest.param("upet", marks=pytest.mark.requires_upet),
    ],
)
def test_mlip_hessian_and_pt_adatom_hop_ts_vibrations_gpu(
    backend: str, tmp_path: Path
) -> None:
    """Analytical Hessian matches FD/geodesic curvature and characterizes Pt adatom hop TS."""
    from scgo.utils.cuda import release_gpu_memory

    pt3oh = build_stretched_pt3oh_fixture()
    if backend == "mace":
        from scgo.calculators.mace_helpers import MACE

        calc = MACE(
            model_name=MATPES_R2SCAN_MODEL,
            device="cuda",
            default_dtype="float64",
            dispersion_xc="r2scan",
        )
        h_ref = assert_analytical_hessian_matches_fd_and_geodesic(
            calc, fd_delta=1e-4, h_atol=1e-3, geod_atol=1e-3, geod_eps=1e-3
        )
        del calc
        release_gpu_memory()
        rel_atol = 1e-3
    elif backend == "uma":
        from scgo.calculators.uma_helpers import UMA, build_uma_hessian_calculator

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
        h_ref = assert_analytical_hessian_matches_fd_and_geodesic(
            calc_f64,
            fd_delta=1e-4,
            h_atol=1e-3,
            geod_atol=1e-3,
            geod_eps=1e-3,
            hessian_kwargs={"dtype": "float64"},
        )
        np.testing.assert_allclose(
            calc_f64.get_hessian(pt3oh, dtype="float32"), h_ref, atol=1e-4
        )
        del calc_f64
        release_gpu_memory()

        calc_omol = UMA(
            model_name=DEFAULT_UMA_MODEL,
            task_name="omol",
            device="cuda",
            inference_settings="batch",
        )
        oh_ion = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
        oh_ion.info.update({"charge": -1, "spin": 1})
        h_omol = calc_omol.get_hessian(oh_ion, dtype="float64")
        assert h_omol.shape == (6, 6)
        eigs = np.linalg.eigvalsh(h_omol)
        assert np.allclose(eigs[:3], 0.0, atol=1e-4) and float(eigs[-1]) > 50.0
        del calc_omol
        release_gpu_memory()
        rel_atol = 1e-4
    else:
        from scgo.calculators.upet_helpers import UPET

        h_ref_opt: np.ndarray | None = None
        for nc in (False, True):
            upet_calc = UPET(
                model_name=DEFAULT_UPET_MODEL,
                version=DEFAULT_UPET_VERSION,
                device="cuda",
                non_conservative=nc,
            )
            h_mat = assert_analytical_hessian_matches_fd_and_geodesic(
                upet_calc, fd_delta=1e-3, h_atol=5e-3, geod_atol=5e-3, geod_eps=2e-3
            )
            if not nc:
                h_ref_opt = h_mat
            del upet_calc
            release_gpu_memory()
        assert h_ref_opt is not None
        h_ref = h_ref_opt
        rel_atol = 1e-4

    relaxer = _make_relaxer(backend, force_tol=0.05, max_steps=150, max_atoms=64)
    h_rel = relaxer.get_hessian(pt3oh)
    assert h_rel is not None
    np.testing.assert_allclose(h_rel, h_ref, atol=rel_atol)
    if backend == "upet":
        from ase.build import fcc111

        from scgo.surface import normalize_slab_pbc

        slab_2d = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
        normalize_slab_pbc(slab_2d)
        h_slab = relaxer.get_hessian(slab_2d)
        assert h_slab is not None and h_slab.shape == (
            3 * len(slab_2d),
            3 * len(slab_2d),
        )
        assert np.all(np.isfinite(h_slab))

    assert_pt_adatom_hop_ts_vibrations_gpu(relaxer, tmp_path / f"{backend}_ts")
