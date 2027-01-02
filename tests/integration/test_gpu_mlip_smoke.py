"""Parametrized GPU smoke and parity tests for MACE, UMA, and UPET + TorchSim."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms, FixBondLengths

from scgo import run_go
from scgo.calculators.dispersion import MATPES_R2SCAN_MODEL
from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
from scgo.constants import (
    DEFAULT_UMA_MODEL,
    DEFAULT_UMA_TASK,
    DEFAULT_UPET_MODEL,
    DEFAULT_UPET_VERSION,
)
from tests.helpers import assert_e2e_minima_list


def build_cuda_relaxer(**relaxer_kwargs: Any) -> TorchSimBatchRelaxer:
    import torch

    assert torch.cuda.is_available()
    return TorchSimBatchRelaxer(**relaxer_kwargs)


def assert_cuda_autobatcher(relaxer: TorchSimBatchRelaxer) -> None:
    """Relaxer landed on CUDA with InFlight + Binning autobatching."""
    import torch_sim as ts

    assert str(relaxer.device).startswith("cuda")
    assert isinstance(relaxer._runner_kwargs.get("autobatcher"), ts.InFlightAutoBatcher)
    assert isinstance(relaxer._static_batcher, ts.BinningAutoBatcher)
    model_device = getattr(relaxer.model, "device", None)
    assert model_device is not None
    assert str(model_device).startswith("cuda")


def pt4_cluster(seed: int, *, fix_first: bool = False) -> Atoms:
    import torch

    rng = torch.Generator().manual_seed(seed)
    pos = (torch.rand(4, 3, generator=rng) * 2.5).numpy()
    atoms = Atoms("Pt4", positions=pos)
    atoms.center(vacuum=5.0)
    atoms.pbc = False
    if fix_first:
        atoms.set_constraint(FixAtoms(indices=[0]))
    return atoms


def pt4_distorted() -> Atoms:
    """Slightly distorted Pt4 tetrahedron with realistic interatomic distances."""
    atoms = Atoms(
        "Pt4",
        positions=[
            [0.00, 0.00, 0.00],
            [2.62, 0.05, 0.00],
            [1.28, 2.24, 0.08],
            [1.31, 0.76, 2.18],
        ],
    )
    atoms.center(vacuum=6.0)
    atoms.pbc = False
    return atoms


def ethanol_molecule() -> Atoms:
    """Small organic molecule (C2H5OH) for molecular MLIP GPU evaluations."""
    atoms = Atoms(
        "C2H6O",
        positions=[
            [0.000, 0.000, 0.000],
            [1.512, 0.000, 0.000],
            [2.035, 1.320, 0.000],
            [-0.390, 1.022, 0.000],
            [-0.380, -0.520, 0.885],
            [-0.380, -0.520, -0.885],
            [1.880, -0.545, 0.875],
            [1.880, -0.545, -0.875],
            [2.995, 1.285, 0.000],
        ],
    )
    atoms.center(vacuum=6.0)
    atoms.pbc = False
    return atoms


def pt2oh_slab_2d(*, constrained: bool = False) -> Atoms:
    """4-atom 2D-PBC Pt2OH slab with MIC-straddling OH bond (0.97 A)."""
    atoms = Atoms(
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
    if constrained:
        atoms.set_constraint([FixAtoms(indices=[0, 1]), FixBondLengths([(2, 3)])])
    return atoms


def assert_relax_batch(
    relaxer: TorchSimBatchRelaxer,
    *,
    steps: int,
    fix_first: bool = False,
    check_restored_cell: bool = False,
) -> None:
    initial_batch = [
        pt4_cluster(0, fix_first=fix_first),
        pt4_cluster(1, fix_first=fix_first),
    ]
    results = relaxer.relax_batch(
        [atoms.copy() for atoms in initial_batch],
        steps=steps,
    )
    assert len(results) == 2
    for init_atoms, (energy, atoms) in zip(initial_batch, results, strict=True):
        assert isinstance(energy, float)
        assert np.isfinite(energy)
        assert len(atoms) == 4
        assert np.all(np.isfinite(atoms.get_positions()))
        if fix_first:
            np.testing.assert_allclose(
                atoms.get_positions()[0], init_atoms.get_positions()[0], atol=1e-6
            )
            mobile_disp = float(
                np.linalg.norm(
                    atoms.get_positions()[1:] - init_atoms.get_positions()[1:]
                )
            )
            assert mobile_disp > 1e-4
        if check_restored_cell:
            assert atoms.cell.sum() != 0.0


def assert_fixatoms_and_fixbondlengths_gpu(
    relaxer: TorchSimBatchRelaxer,
    *,
    check_restored_cell: bool = False,
) -> None:
    """Assert FixAtoms and FixBondLengths hold across batched GPU relaxations."""
    assert_relax_batch(
        relaxer,
        steps=10,
        fix_first=True,
        check_restored_cell=check_restored_cell,
    )

    batch: list[Atoms] = []
    for z_offset in (0.0, 0.15):
        atoms = Atoms(
            "Pt3OH",
            positions=[
                [0.0, 0.0, 0.0],
                [2.60, 0.0, 0.0],
                [1.30, 2.25, 0.0],
                [1.30, 0.75, 2.05 + z_offset],
                [1.30, 0.75, 3.02 + z_offset],
            ],
        )
        atoms.center(vacuum=6.0)
        atoms.pbc = False
        atoms.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(3, 4)])])
        batch.append(atoms)

    target_oh = float(batch[0].get_distance(3, 4))
    results = relaxer.relax_batch([a.copy() for a in batch], steps=12)
    assert len(results) == 2
    for init_atoms, (energy, relaxed) in zip(batch, results, strict=True):
        assert np.isfinite(energy)
        if check_restored_cell:
            assert relaxed.cell.sum() != 0.0
        np.testing.assert_allclose(
            relaxed.get_positions()[0], init_atoms.get_positions()[0], atol=1e-6
        )
        assert float(relaxed.get_distance(3, 4)) == pytest.approx(target_oh, abs=1e-5)
        mobile_disp = float(
            np.linalg.norm(
                relaxed.get_positions()[1:3] - init_atoms.get_positions()[1:3]
            )
        )
        assert mobile_disp > 1e-4


def assert_parallel_nebbatch_matches_serial_ase_neb(
    cu3_triangle: Atoms,
    cu3_linear: Atoms,
    cu3_bent: Atoms,
    *,
    relaxer: TorchSimBatchRelaxer,
    calc_factory: Callable[[], Calculator],
    backend_label: str,
    steps: int = 6,
) -> None:
    """Assert two Cu3 bands through native GPU ``relax_neb_bands`` match serial ASE NEB."""
    from ase.mep import NEB as AseNEB
    from ase.optimize import FIRE as AseFIRE

    from scgo.ts_search.neb_finalize import neb_max_atom_force
    from scgo.ts_search.neb_interpolation import interpolate_path

    images_a = interpolate_path(cu3_triangle, cu3_linear, n_images=5, method="idpp")
    images_b = interpolate_path(cu3_linear, cu3_bent, n_images=5, method="idpp")

    def _ase_reference(
        images: list[Atoms],
    ) -> tuple[float, np.ndarray, list[float]]:
        band = [img.copy() for img in images]
        for img in band:
            img.calc = calc_factory()
        neb = AseNEB(band, k=0.1, method="improvedtangent")
        fmax0 = neb_max_atom_force(neb.get_forces())
        AseFIRE(neb, logfile=None).run(fmax=1e-6, steps=steps)  # type: ignore[arg-type]
        positions = np.array([img.get_positions() for img in band])
        energies = [float(img.get_potential_energy()) for img in band]
        return fmax0, positions, energies

    refs = [_ase_reference(images_a), _ase_reference(images_b)]

    step0_outs = relaxer.relax_neb_bands(
        [[img.copy() for img in images_a], [img.copy() for img in images_b]],
        fmax=1e-6,
        max_steps=0,
        spring_constant=0.1,
        climb=False,
    )
    outs = relaxer.relax_neb_bands(
        [[img.copy() for img in images_a], [img.copy() for img in images_b]],
        fmax=1e-6,
        max_steps=steps,
        spring_constant=0.1,
        climb=False,
    )

    for neb_idx, out in enumerate(outs):
        assert not out.failed
        assert out.steps_taken == steps
        ref_fmax0, ref_positions, ref_energies = refs[neb_idx]
        assert step0_outs[neb_idx].final_fmax == pytest.approx(
            ref_fmax0, abs=1e-3, rel=1e-3
        )

        positions = np.array([img.get_positions() for img in out.images])
        drift = float(np.abs(positions - ref_positions).max())
        assert drift < 5e-3, (
            f"{backend_label} band {neb_idx} trajectory drifted {drift:.2e} A"
        )

        for img, ref_e in zip(out.images, ref_energies, strict=True):
            assert float(img.get_potential_energy()) == pytest.approx(ref_e, abs=5e-3)


def apply_smoke_ga_budget(ga: dict[str, Any]) -> None:
    ga["niter"] = 2
    ga["population_size"] = 6
    ga["niter_local_relaxation"] = 40
    ga["n_jobs_population_init"] = 1
    ga["early_stopping_niter"] = 0
    ga["write_timing_json"] = False
    ga["detailed_timing"] = False


def assert_gpu_run_go(
    params: Mapping[str, Any],
    *,
    output_dir: Path,
    model_kind: str,
    require_autobatcher: bool = False,
) -> None:
    import torch

    assert torch.cuda.is_available()
    ga = params["optimizer_params"]["ga"]
    apply_smoke_ga_budget(ga)

    relaxer = ga.get("relaxer")
    if relaxer is not None:
        assert getattr(relaxer, "model_kind", None) == model_kind
        assert str(relaxer.device).startswith("cuda")
    elif require_autobatcher:
        assert (ga.get("torchsim_params") or {}).get("autobatcher") is True

    results = run_go(
        ["Pt"] * 4,
        params=params,
        seed=42,
        system_type="gas_cluster",
        output_dir=output_dir,
        verbosity=0,
    )
    assert_e2e_minima_list(
        results,
        expected_n_atoms=4,
        output_dir=output_dir,
    )


def assert_point_group_and_alloy_go_gpu(
    relaxer: TorchSimBatchRelaxer,
    go_params: dict[str, Any],
    *,
    output_dir: Path,
) -> None:
    """Assert CUDA TorchSimPointGroupProjection (+ FixBondLengths) and C2v Au2Pt2 GO."""
    from collections import Counter

    from scgo.symmetry.analyze import analyze_cluster_symmetry
    from scgo.symmetry.constraints import build_point_group_representation
    from scgo.symmetry.policy import contains_required_point_group
    from scgo.utils.cuda import release_gpu_memory

    def _c2v_au2pt2() -> Atoms:
        atoms = Atoms(
            "Au2Pt2",
            positions=[
                [-1.50, 0.0, 0.02],
                [1.50, 0.0, 0.0],
                [0.0, -1.40, 1.70],
                [0.0, 1.40, 1.70],
            ],
        )
        atoms.center(vacuum=6.0)
        atoms.pbc = False
        return atoms

    free_c2v, bonded_c2v = _c2v_au2pt2(), _c2v_au2pt2()
    bonded_c2v.set_constraint(FixBondLengths([(0, 1)]))
    built = build_point_group_representation(
        list(bonded_c2v.get_atomic_numbers()),
        bonded_c2v.get_positions(),
        "C2v",
        tol=0.05,
    )
    assert built is not None
    snapped_d01 = float(np.linalg.norm(built[1][1] - built[1][0]))

    results = relaxer.relax_batch([free_c2v.copy(), bonded_c2v.copy()], steps=10)
    del relaxer
    release_gpu_memory()

    assert len(results) == 2
    for idx, (init_atoms, (energy, rel)) in enumerate(
        zip((free_c2v, bonded_c2v), results, strict=True)
    ):
        assert np.isfinite(energy) and np.all(np.isfinite(rel.get_positions()))
        disp = float(np.linalg.norm(rel.get_positions() - init_atoms.get_positions()))
        assert disp > 1e-4
        sym = analyze_cluster_symmetry(rel, tol=1e-2)
        assert contains_required_point_group(
            sym.point_group, "C2v", detected_subgroups=sym.subgroups
        )
        if idx == 1:
            assert float(rel.get_distance(0, 1)) == pytest.approx(snapped_d01, abs=1e-4)

    go_params["target_point_group"] = "C2v"
    go_params["symmetry_tol"] = 1e-2
    apply_smoke_ga_budget(go_params["optimizer_params"]["ga"])
    minima = run_go(
        ["Au", "Au", "Pt", "Pt"],
        params=go_params,
        seed=42,
        system_type="gas_cluster",
        output_dir=output_dir,
        verbosity=0,
    )
    assert_e2e_minima_list(minima, expected_n_atoms=4, output_dir=output_dir)
    for _e, atoms in minima:
        assert Counter(atoms.get_chemical_symbols()) == {"Au": 2, "Pt": 2}
        sym = analyze_cluster_symmetry(atoms, tol=1e-2)
        assert contains_required_point_group(
            sym.point_group, "C2v", detected_subgroups=sym.subgroups
        )


def assert_graphite_stacking_and_defected_relaxation_gpu(
    calc: Calculator,
    relaxer: TorchSimBatchRelaxer,
    *,
    backend_label: str,
) -> None:
    """Assert Bernal AB < AA energy on HOPG 5x5x3 and intact AB registry after defected top-layer relaxation."""
    from ase.geometry import find_mic

    from scgo.surface.constraints import attach_slab_constraints_from_surface_config
    from scgo.surface.presets import (
        GRAPHITE_INTERLAYER_DISTANCE,
        build_graphite_slab,
        make_defected_graphite_surface_config,
    )

    ab_slab = build_graphite_slab()
    aa_slab = ab_slab.copy()
    aa_pos = aa_slab.get_positions()
    aa_pos[50:100, :2] = aa_pos[:50, :2]
    aa_pos[100:150, :2] = aa_pos[:50, :2]
    aa_slab.set_positions(aa_pos)

    ab_eval = ab_slab.copy()
    ab_eval.calc = calc
    e_ab = float(ab_eval.get_potential_energy())
    f_ab = np.asarray(ab_eval.get_forces(), dtype=np.float64)

    aa_eval = aa_slab.copy()
    aa_eval.calc = calc
    e_aa = float(aa_eval.get_potential_energy())

    assert e_ab < e_aa - 0.25, (
        f"{backend_label}: Bernal AB ({e_ab:.4f} eV) not >=0.25 eV below AA ({e_aa:.4f} eV)"
    )
    max_fxy_ab = float(np.max(np.linalg.norm(f_ab[:, :2], axis=1)))
    assert max_fxy_ab < 0.02, (
        f"{backend_label}: unexpected lateral force on Bernal AB HOPG ({max_fxy_ab:.4f} eV/A)"
    )

    cfg = make_defected_graphite_surface_config(n_vacancies=1, seed=42)
    defected = cfg.slab.copy()
    attach_slab_constraints_from_surface_config(defected, cfg)
    [(e_rel, relaxed)] = relaxer.relax_batch([defected], steps=120)

    assert np.isfinite(e_rel)
    assert float(relaxed.cell[2, 2]) == pytest.approx(
        float(cfg.slab.cell[2, 2]), abs=1e-6
    )
    pos = relaxed.get_positions()
    np.testing.assert_allclose(pos[:100], cfg.slab.get_positions()[:100], atol=1e-6)

    dz_01 = float(np.mean(pos[50:100, 2]) - np.mean(pos[:50, 2]))
    assert dz_01 == pytest.approx(GRAPHITE_INTERLAYER_DISTANCE, abs=1e-6)

    l1 = pos[50:100]
    l2 = pos[100:]
    dz_12 = float(np.mean(l2[:, 2]) - np.mean(l1[:, 2]))
    assert 3.25 <= dz_12 <= 3.80, (
        f"{backend_label}: unphysical relaxed top-layer spacing dz_12={dz_12:.3f} A"
    )
    assert float(np.max(l2[:, 2]) - np.min(l2[:, 2])) < 0.25

    pbc_xy = [True, True, False]
    raw = (l2[:, None, :] - l2[None, :, :]).reshape(-1, 3)
    _, d_flat = find_mic(raw, relaxed.cell, pbc=pbc_xy)
    d22 = np.asarray(d_flat, dtype=float).reshape(len(l2), len(l2))
    np.fill_diagonal(d22, 99.0)
    coord = np.sum(d22 < 1.75, axis=1)
    assert bool(np.all((coord == 2) | (coord == 3)))
    assert int(np.sum(coord == 3)) >= 46

    c_c_bond = 2.46 / np.sqrt(3.0)
    deltas_12, _ = find_mic(
        (l2[:, None, :] - l1[None, :, :]).reshape(-1, 3), relaxed.cell, pbc=pbc_xy
    )
    dxy = np.min(
        np.linalg.norm(deltas_12[:, :2], axis=1).reshape(len(l2), len(l1)), axis=1
    )
    n_ab = int(np.sum((dxy < 0.20) | (np.abs(dxy - c_c_bond) < 0.20)))
    assert n_ab >= 46, (
        f"{backend_label}: relaxed defected top layer lost Bernal AB registry ({n_ab}/49)"
    )


def build_stretched_pt3oh_fixture() -> Atoms:
    """Return a 5-atom ``Pt3OH`` geometry with stretched ``FixBondLengths([[3, 4]])``."""
    atoms = Atoms(
        "Pt3OH",
        positions=[
            [0.0, 0.0, 0.0],
            [2.52, 0.0, 0.0],
            [1.26, 2.15, 0.10],
            [1.26, 0.85, 1.85],
            [1.26, 0.85, 2.88],
        ],
    )
    atoms.set_constraint(FixBondLengths([[3, 4]]))
    return atoms


def assert_analytical_hessian_matches_fd_and_geodesic(
    calc: Any,
    *,
    fd_delta: float = 1e-3,
    h_atol: float = 5e-3,
    geod_atol: float = 5e-3,
    geod_eps: float = 2e-3,
    hessian_kwargs: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Assert ``calc.get_hessian`` matches central FD forces and Riemannian ``FixBondLengths`` geodesic curvature."""
    from scgo.ts_search.neb_surface import constrained_vibrational_spectrum

    atoms = build_stretched_pt3oh_fixture()
    eval_atoms = atoms.copy()
    eval_atoms.calc = calc
    f0 = np.asarray(eval_atoms.get_forces(apply_constraint=False), dtype=np.float64)

    h_analytic = np.asarray(
        calc.get_hessian(atoms, **(dict(hessian_kwargs) if hessian_kwargs else {})),
        dtype=np.float64,
    )
    n_dof = 3 * len(atoms)
    assert h_analytic.shape == (n_dof, n_dof)
    np.testing.assert_allclose(h_analytic, h_analytic.T, atol=1e-10)

    pos0 = atoms.get_positions().copy()
    h_fd = np.zeros((n_dof, n_dof), dtype=np.float64)
    for i in range(len(atoms)):
        for c in range(3):
            col = 3 * i + c
            ap = atoms.copy()
            ap.constraints = []
            p_p = pos0.copy()
            p_p[i, c] += fd_delta
            ap.set_positions(p_p)
            ap.calc = calc
            fp = np.asarray(ap.get_forces(), dtype=np.float64).ravel()

            am = atoms.copy()
            am.constraints = []
            p_m = pos0.copy()
            p_m[i, c] -= fd_delta
            am.set_positions(p_m)
            am.calc = calc
            fm = np.asarray(am.get_forces(), dtype=np.float64).ravel()

            h_fd[:, col] = (fm - fp) / (2.0 * fd_delta)
    h_fd = 0.5 * (h_fd + h_fd.T)
    assert float(np.max(np.abs(h_analytic - h_fd))) < h_atol

    d0 = float(np.linalg.norm(pos0[4] - pos0[3]))
    mid = 0.5 * (pos0[3] + pos0[4])
    tangential_derivs: list[float] = []
    for sign in (+1.0, -1.0):
        theta = sign * geod_eps
        ag = atoms.copy()
        ag.constraints = []
        p_g = pos0.copy()
        half_b = 0.5 * np.array([d0 * np.sin(theta), 0.0, d0 * np.cos(theta)])
        p_g[3] = mid - half_b
        p_g[4] = mid + half_b
        ag.set_positions(p_g)
        ag.calc = calc
        f_g = np.asarray(ag.get_forces(), dtype=np.float64).ravel()
        t_vec = np.zeros(n_dof, dtype=np.float64)
        tangent_half = 0.5 * np.array([np.cos(theta), 0.0, -np.sin(theta)])
        t_vec[9:12] = -tangent_half
        t_vec[12:15] = +tangent_half
        tangential_derivs.append(float(-np.dot(f_g, t_vec)))
    d2e_geod = (tangential_derivs[0] - tangential_derivs[1]) / (2.0 * d0 * geod_eps)

    u = (pos0[4] - pos0[3]) / d0
    g_oh = np.zeros(n_dof, dtype=np.float64)
    g_oh[9:12] = -u
    g_oh[12:15] = +u
    lam = -float(np.dot(f0.ravel(), g_oh) / np.dot(g_oh, g_oh))
    v = np.zeros(n_dof, dtype=np.float64)
    v[9] = -0.5
    v[12] = +0.5
    d2e_riem = float(v @ h_analytic @ v - lam / d0)
    assert d2e_riem == pytest.approx(d2e_geod, abs=geod_atol)

    spec = constrained_vibrational_spectrum(atoms, h_analytic, forces=f0)
    assert spec["freqs_cm"].size == n_dof - 6 - 1
    return h_analytic


def assert_pt_adatom_hop_ts_vibrations_gpu(
    relaxer: TorchSimBatchRelaxer,
    output_dir: Path,
) -> None:
    """Assert CI-NEB on a ``Pt`` adatom ``fcc -> hcp`` hop on ``Pt(111)`` converges to a true ``N_imag == 1`` TS."""
    from ase.build import add_adsorbate, fcc111

    from scgo.surface import normalize_slab_pbc
    from scgo.ts_search.transition_state import find_transition_state

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    normalize_slab_pbc(slab)
    n_slab = len(slab)

    a_fcc = slab.copy()
    add_adsorbate(a_fcc, "Pt", height=1.9, position="fcc")
    a_fcc.set_constraint(FixAtoms(indices=list(range(n_slab))))

    a_hcp = slab.copy()
    add_adsorbate(a_hcp, "Pt", height=1.9, position="hcp")
    a_hcp.set_constraint(FixAtoms(indices=list(range(n_slab))))

    [(_e1, r_min), (_e2, p_min)] = relaxer.relax_batch([a_fcc, a_hcp], steps=80)
    ts_res = find_transition_state(
        r_min,
        p_min,
        calculator=None,
        output_dir=str(output_dir),
        pair_id="0_1",
        n_images=5,
        spring_constant=0.2,
        fmax=0.05,
        neb_steps=150,
        use_torchsim=True,
        relaxer=relaxer,
        climb=True,
        neb_interpolation_mic=True,
        n_slab=n_slab,
        system_type="surface_cluster",
        verbosity=0,
    )
    assert ts_res["status"] == "success"
    assert ts_res["n_imaginary_modes"] == 1
    assert (
        ts_res["ts_imaginary_freq_cm"] is not None
        and ts_res["ts_imaginary_freq_cm"] < -15.0
    )
    assert (
        ts_res["ts_mode_tangent_overlap"] is not None
        and ts_res["ts_mode_tangent_overlap"] > 0.90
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

    # Verify FD-Hessian fallback on GPU when analytical Hessian raises NotImplementedError.
    from scgo.ts_search.neb_finalize import (
        _evaluate_ts_hessian,
        _make_neb_hessian_evaluators,
    )

    fd_force_fn, _ = _make_neb_hessian_evaluators(relaxer=relaxer)

    def _no_analytic(_a: Atoms) -> np.ndarray | None:
        raise NotImplementedError("force FD fallback")

    h_fd_gpu, _f0, skip_reason = _evaluate_ts_hessian(
        pt3oh,
        "fd_fallback",
        0,
        len(pt3oh),
        (fd_force_fn, _no_analytic),
        (True, len(pt3oh)),
        None,
    )
    assert skip_reason is None and h_fd_gpu is not None
    np.testing.assert_allclose(h_fd_gpu, h_ref, atol=1e-2)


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
def test_mlip_ga_and_parallel_neb_resume_and_targeted_go_ts_gpu(
    backend: str, tmp_path: Path
) -> None:
    """GPU E2E: two-pass ``clean=False`` GA resume, parallel NEB resume, and frozen-core targeted GO+TS."""
    from scgo import get_low_effort_ts_search_params, run_go_ts, run_ts_search
    from scgo.database import get_connection
    from scgo.utils.cuda import release_gpu_memory

    # 1. Two-pass GA resume (clean=False) + parallel TorchSim NEB checkpoint resume.
    res_dir = tmp_path / f"{backend}_resume"
    go_params, _ = _low_effort_go_params(backend)
    ga = go_params["optimizer_params"]["ga"]
    ga.update(
        {
            "niter": 1,
            "population_size": 4,
            "niter_local_relaxation": 40,
            "early_stopping_niter": 0,
            "write_timing_json": False,
            "detailed_timing": False,
            "previous_search_glob": str(res_dir / "**" / "*.db"),
        }
    )
    m1 = run_go(
        ["Pt"] * 4,
        params=go_params,
        seed=42,
        system_type="gas_cluster",
        output_dir=res_dir,
        run_id="run_gpu_resume",
        verbosity=0,
    )
    assert len(m1) >= 1
    db_file = res_dir / "Pt4_searches" / "run_gpu_resume" / "ga_go.db"
    with get_connection(db_file) as da:
        n1 = len(da.get_all_relaxed_candidates())

    ga["niter"] = 2
    m2 = run_go(
        ["Pt"] * 4,
        params=go_params,
        seed=42,
        system_type="gas_cluster",
        output_dir=res_dir,
        run_id="run_gpu_resume",
        clean=False,
        verbosity=0,
    )
    assert len(m2) >= 1
    with get_connection(db_file) as da:
        n2 = len(da.get_all_relaxed_candidates())
    assert n2 > n1

    calc_name = {"mace": "MACE", "uma": "UMA", "upet": "UPET"}[backend]
    ts_params = get_low_effort_ts_search_params(
        calc_name, system_type="gas_cluster", seed=42, max_pairs=1
    )
    ts_params["require_first_order_saddle"] = False
    ts_1 = run_ts_search(
        ["Pt"] * 4,
        ts_params=ts_params,
        seed=42,
        system_type="gas_cluster",
        output_dir=res_dir,
        run_id="run_gpu_resume",
        verbosity=0,
    )
    if ts_1 and ts_1[0]["status"] == "success":
        ts_2 = run_ts_search(
            ["Pt"] * 4,
            ts_params=ts_params,
            seed=42,
            system_type="gas_cluster",
            output_dir=res_dir,
            run_id="run_gpu_resume",
            verbosity=0,
        )
        assert len(ts_2) == len(ts_1) and ts_2[0]["status"] == "success"
        assert ts_2[0].get("resumed") is True
    release_gpu_memory()

    # 2. Frozen-core targeted GO+TS (go_target_mode + ts_target_mode = adsorbate_repositioning).
    tgt_dir = tmp_path / f"{backend}_targeted"
    go_tgt, _ = _low_effort_go_params(backend)
    go_tgt["freeze_core_geometry"] = True
    go_tgt["freeze_adsorbate_internal_geometry"] = True
    go_tgt["go_target_mode"] = "adsorbate_repositioning"
    apply_smoke_ga_budget(go_tgt["optimizer_params"]["ga"])
    go_tgt["optimizer_params"]["ga"]["previous_search_glob"] = str(
        tgt_dir / "**" / "*.db"
    )
    ts_tgt = get_low_effort_ts_search_params(
        calc_name,
        system_type="gas_cluster_adsorbate",
        seed=42,
        max_pairs=2,
        ts_target_mode="adsorbate_repositioning",
        freeze_core_geometry=True,
    )
    ts_tgt["require_first_order_saddle"] = False
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    summary = run_go_ts(
        ["Pt"] * 3,
        go_params=go_tgt,
        ts_params=ts_tgt,
        seed=42,
        verbosity=0,
        output_dir=tgt_dir,
        system_type="gas_cluster_adsorbate",
        adsorbates=[oh],
        log_summary=False,
    )
    assert len(summary["go_minima"]) >= 1
    ref_core = summary["go_minima"][0][1].get_positions()[:3]
    for _e, st in summary["go_minima"]:
        np.testing.assert_allclose(st.get_positions()[:3], ref_core, atol=1e-5)
    release_gpu_memory()
