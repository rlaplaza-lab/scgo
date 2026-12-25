"""NEB interpolation MIC flag (`neb_interpolation_mic`) for periodic endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from scgo.ts_search.neb_interpolation import (
    _slerp_rigid_fragment_about_com,
    interpolate_path,
)
from scgo.ts_search.transition_state import find_transition_state


def test_find_transition_state_records_neb_interpolation_mic(
    h2_reactant: Atoms, h2_product: Atoms, tmp_path: Path
) -> None:
    """MIC interpolation wraps across periodic cell boundaries and records the flag."""
    out = str(tmp_path / "neb_mic")
    result = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=out,
        pair_id="mic_default",
        n_images=3,
        fmax=0.5,
        neb_steps=5,
        verbosity=0,
    )
    assert result.get("neb_interpolation_mic") is False

    # Periodic adatom hopping across x=0/x=10 boundary with a fixed anchor:
    # MIC path crosses the boundary (~0.4 A hop, midpoint near x=0/10) instead
    # of cutting 9.6 A through the middle of the cell (x ~ 5.0).
    a_pbc = Atoms(
        "Cu2",
        positions=[[5.0, 5.0, 0.0], [0.2, 5.0, 3.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=(True, True, False),
    )
    b_pbc = Atoms(
        "Cu2",
        positions=[[5.0, 5.0, 0.0], [9.8, 5.0, 3.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=(True, True, False),
    )
    imgs_mic = interpolate_path(
        a_pbc, b_pbc, n_images=3, method="linear", mic=True, align_endpoints=False
    )
    mid_mic_x = float(imgs_mic[2].positions[1, 0]) % 10.0
    assert min(mid_mic_x, 10.0 - mid_mic_x) < 0.25
    a_open = a_pbc.copy()
    b_open = b_pbc.copy()
    a_open.pbc = (False, False, False)
    b_open.pbc = (False, False, False)
    imgs_open = interpolate_path(
        a_open, b_open, n_images=3, method="linear", mic=False, align_endpoints=False
    )
    assert abs(float(imgs_open[2].positions[1, 0]) - 5.0) < 0.25

    result_mic = find_transition_state(
        h2_reactant,
        h2_product,
        calculator=EMT(),
        output_dir=out,
        pair_id="mic_true",
        n_images=3,
        fmax=0.5,
        neb_steps=5,
        verbosity=0,
        neb_interpolation_mic=True,
    )
    assert result_mic.get("neb_interpolation_mic") is True


@pytest.mark.slow
def test_find_transition_state_slab_emt_runs_with_mic(
    tmp_path: Path,
) -> None:
    """Small slab + one Pt adsorbate: two lateral positions, EMT NEB runs to completion."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = True
    z0 = slab.get_positions()[:, 2].max() + 1.5

    a = slab.copy() + Atoms("Pt", positions=[[1.0, 1.0, z0]])
    a.calc = EMT()

    b = slab.copy() + Atoms("Pt", positions=[[2.0, 2.0, z0]])
    b.calc = EMT()

    out = tmp_path / "neb_slab"
    out.mkdir(parents=True, exist_ok=True)

    result = find_transition_state(
        a,
        b,
        calculator=EMT(),
        output_dir=str(out),
        pair_id="slab_pt",
        n_images=3,
        fmax=0.3,
        neb_steps=30,
        verbosity=0,
        neb_interpolation_mic=True,
        climb=False,
    )

    assert "status" in result
    assert result.get("neb_interpolation_mic") is True
    assert result.get("n_images") == 3


def test_interpolate_path_mic_alignment_uses_periodic_displacements() -> None:
    """MIC alignment should keep endpoint displacement local under PBC."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = True
    z0 = slab.get_positions()[:, 2].max() + 1.5

    # Endpoint pair differs by nearly one full in-plane cell vector.
    # Without MIC-aware alignment this can produce a long Cartesian jump.
    a = slab.copy() + Atoms("Pt", positions=[[0.1, 0.1, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[slab.cell[0, 0] - 0.1, 0.1, z0]])

    images = interpolate_path(
        a,
        b,
        n_images=3,
        method="idpp",
        mic=True,
        align_endpoints=True,
        n_slab=len(slab),
        system_type="surface_cluster",
    )

    disp = images[-1].get_positions() - images[0].get_positions()
    # Adsorbate shift should be wrapped to the short MIC path.
    assert abs(float(disp[-1, 0])) < 0.5


def test_interpolate_path_mic_alignment_anchors_fixed_slab_atoms() -> None:
    """MIC alignment should keep fixed slab atoms nearly stationary."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = True
    z0 = slab.get_positions()[:, 2].max() + 1.5
    fixed_idx = list(range(len(slab)))

    a = slab.copy() + Atoms("Pt", positions=[[0.1, 0.1, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[slab.cell[0, 0] - 0.1, 0.1, z0]])
    a.set_constraint(FixAtoms(indices=fixed_idx))
    b.set_constraint(FixAtoms(indices=fixed_idx))

    images = interpolate_path(
        a,
        b,
        n_images=3,
        method="idpp",
        mic=True,
        align_endpoints=True,
        n_slab=len(slab),
        system_type="surface_cluster",
    )

    disp = images[-1].get_positions() - images[0].get_positions()
    slab_disp = np.linalg.norm(disp[fixed_idx], axis=1)
    assert float(np.max(slab_disp)) < 1e-2


def test_interpolate_path_mic_with_n_slab_anchors_slab_prefix() -> None:
    """Slab prefix stays registered when ``n_slab`` is passed without FixAtoms."""
    from ase.build import fcc111

    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z0 = slab.get_positions()[:, 2].max() + 1.5

    a = slab.copy() + Atoms("Pt", positions=[[0.2, 0.2, z0]])
    b = slab.copy() + Atoms("Pt", positions=[[slab.cell[0, 0] - 0.2, 0.2, z0]])

    images = interpolate_path(
        a,
        b,
        n_images=2,
        method="linear",
        mic=True,
        align_endpoints=True,
        n_slab=n_slab,
    )

    disp = images[-1].get_positions() - images[0].get_positions()
    slab_disp = np.linalg.norm(disp[:n_slab], axis=1)
    assert float(np.max(slab_disp)) < 1e-2
    assert abs(float(disp[-1, 0])) < 0.5


# ---------------------------------------------------------------------------
# Core RMS displacement uses ase.geometry.find_mic for skewed cells
# ---------------------------------------------------------------------------


def test_core_rms_displacement_uses_find_mic_for_skewed_cell() -> None:
    """Hand-rolled fractional-round MIC over-estimates displacement in skewed cells.

    For a strongly skewed triclinic cell the nearest fractional image is not the
    nearest Cartesian image, so ``round(frac)`` picks a longer vector than
    ``find_mic``. The gate must report the true (``find_mic``) displacement.
    """
    from ase.geometry import find_mic

    from scgo.ts_search.transition_state_io import _pair_overlay_metrics

    cell = np.array(
        [
            [4.0, 0.0, 0.0],
            [3.6, 1.6, 0.0],
            [0.0, 0.0, 20.0],
        ]
    )
    pbc = [True, True, False]
    slab = np.array([[0.0, 0.0, 0.0]])
    pos_i = np.array([[0.0, 0.0, 10.0]])
    pos_j = np.array([[3.7, 0.8, 10.0]])
    atoms_i = Atoms(
        numbers=[78, 29], positions=np.vstack([slab, pos_i]), cell=cell, pbc=pbc
    )
    atoms_j = Atoms(
        numbers=[78, 29], positions=np.vstack([slab, pos_j]), cell=cell, pbc=pbc
    )

    rms, _ = _pair_overlay_metrics(atoms_i, atoms_j, n_slab=1, n_core=1, use_mic=True)

    dlt_mic, _ = find_mic(pos_j - pos_i, cell, pbc)
    expected = float(np.sqrt(np.mean(np.sum(dlt_mic**2, axis=1))))
    assert rms == pytest.approx(expected, abs=1e-9)

    # The naive fractional-round MIC (the previous implementation) is strictly
    # longer here, so the fix is observable.
    inv = np.linalg.inv(cell)
    frac = (pos_j - pos_i) @ inv.T
    frac -= np.round(frac)
    dlt_naive = frac @ cell
    naive = float(np.sqrt(np.mean(np.sum(dlt_naive**2, axis=1))))
    assert naive > expected + 1e-3


def test_slerp_rigid_fragment_about_com_mic_wraps_shortest_path() -> None:
    react = Atoms(
        "CO",
        positions=[[0.2, 5.0, 5.0], [0.2, 5.0, 6.15]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    prod = Atoms(
        "CO",
        positions=[[9.8, 5.0, 5.0], [9.8, 5.0, 6.15]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    images = [react, react.copy(), prod]
    _slerp_rigid_fragment_about_com(
        images,
        np.array([0, 1], dtype=int),
        reactant_pos=react.get_positions(),
        product_pos=prod.get_positions(),
        mic=True,
    )
    # Shortest MIC path from x=0.2 to x=9.8 in 10 Å cell is -0.4 Å -> midpoint at x=0.0.
    assert float(images[1].positions[:, 0].mean()) == pytest.approx(0.0, abs=1e-6)
