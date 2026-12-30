"""Shared helpers for the MACE, UMA, and UPET GPU smoke and parity modules.

Each suite keeps its own test module so ``requires_mace``, ``requires_uma``, and
``requires_upet`` stay file-local while sharing common fixtures and assertions.
"""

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
from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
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

    # Declarative MLIP presets leave ga['relaxer']=None so ga_go builds a single
    # weight-sharing TorchSimBatchRelaxer from the loaded calculator.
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
            [1.26, 0.85, 2.88],  # stretched OH = 1.03 A so bond tension != 0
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

    # Riemannian geodesic curvature check along symmetric O-H rotation preserving ||r_H - r_O|| = d0.
    # Differentiating tangential geodesic force -F(gamma(s)) . gamma'(s) avoids float32 energy cancellation.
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
