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
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms, FixBondLengths

from scgo import run_go
from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer
from tests.helpers import assert_e2e_minima_list


def build_cuda_relaxer(**relaxer_kwargs: Any) -> TorchSimBatchRelaxer:
    assert torch.cuda.is_available()
    return TorchSimBatchRelaxer(**relaxer_kwargs)


def assert_cuda_autobatcher(relaxer: TorchSimBatchRelaxer) -> None:
    """Relaxer landed on CUDA with InFlight autobatching."""
    assert str(relaxer.device).startswith("cuda")
    assert "autobatcher" in relaxer._runner_kwargs
    model_device = getattr(relaxer.model, "device", None)
    assert model_device is not None
    assert str(model_device).startswith("cuda")


def pt4_cluster(seed: int, *, fix_first: bool = False) -> Atoms:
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
    """Assert two Cu3 bands through GPU ParallelNEBBatch match serial ASE NEB."""
    from ase.mep import NEB as AseNEB
    from ase.optimize import FIRE as AseFIRE

    from scgo.ts_search.parallel_neb import ParallelNEBBatch
    from scgo.ts_search.transition_state import TorchSimNEB, interpolate_path

    images_a = interpolate_path(cu3_triangle, cu3_linear, n_images=5, method="idpp")
    images_b = interpolate_path(cu3_linear, cu3_bent, n_images=5, method="idpp")

    def _ase_reference(
        images: list[Atoms],
    ) -> tuple[np.ndarray, np.ndarray, list[float]]:
        band = [img.copy() for img in images]
        for img in band:
            img.calc = calc_factory()
        neb = AseNEB(band, k=0.1, method="improvedtangent")
        forces0 = np.array(neb.get_forces())
        AseFIRE(neb, logfile=None).run(steps=steps)  # type: ignore[arg-type]
        positions = np.array([img.get_positions() for img in band])
        energies = [float(img.get_potential_energy()) for img in band]
        return forces0, positions, energies

    refs = [_ase_reference(images_a), _ase_reference(images_b)]

    nebs = [
        TorchSimNEB(
            [img.copy() for img in imgs], relaxer, k=0.1, method="improvedtangent"
        )
        for imgs in (images_a, images_b)
    ]
    batch = ParallelNEBBatch(nebs, relaxer, max_total_steps=steps)
    summaries = batch.run_optimization(fmax=1e-6, max_steps=steps)

    for neb_idx, neb in enumerate(nebs):
        assert not summaries[neb_idx].get("failed", False)
        assert summaries[neb_idx]["steps_taken"] == steps
        ref_forces0, ref_positions, ref_energies = refs[neb_idx]

        start_band = [img.copy() for img in (images_a if neb_idx == 0 else images_b)]
        start_neb = TorchSimNEB(start_band, relaxer, k=0.1, method="improvedtangent")
        np.testing.assert_allclose(
            np.array(start_neb.get_forces()), ref_forces0, atol=1e-3, rtol=1e-3
        )

        positions = np.array([img.get_positions() for img in neb.images])
        drift = float(np.abs(positions - ref_positions).max())
        assert drift < 5e-3, (
            f"{backend_label} band {neb_idx} trajectory drifted {drift:.2e} A"
        )

        for img, ref_e in zip(neb.images, ref_energies, strict=True):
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
    assert torch.cuda.is_available()
    ga = params["optimizer_params"]["ga"]
    apply_smoke_ga_budget(ga)

    relaxer = ga.get("relaxer")
    assert relaxer is not None
    assert getattr(relaxer, "model_kind", None) == model_kind
    assert str(relaxer.device).startswith("cuda")
    if require_autobatcher:
        assert "autobatcher" in relaxer._runner_kwargs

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
        build_hopg_5x5_graphite_slab,
        make_hopg_5x5_defected_graphite_surface_config,
    )

    ab_slab = build_hopg_5x5_graphite_slab()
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

    cfg = make_hopg_5x5_defected_graphite_surface_config(n_vacancies=1, seed=42)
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
