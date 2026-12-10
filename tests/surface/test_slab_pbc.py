"""Slab periodic boundary normalization."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.geometry import find_mic

from scgo.exceptions import SCGOValidationError
from scgo.surface import make_surface_config
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.pbc import normalize_slab_pbc
from scgo.surface.presets import (
    GRAPHITE_INTERLAYER_DISTANCE,
    build_defected_graphite_slab,
    build_graphite_slab,
    build_monovacancy_graphene_slab,
    make_defected_graphite_surface_config,
    make_graphene_surface_config,
    make_graphite_surface_config,
    make_n_doped_graphite_surface_config,
)


def test_normalize_slab_pbc_clears_vacuum_axis():
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    normalize_slab_pbc(slab)
    assert list(slab.pbc) == [True, True, False]


def test_fcc111_slab_unchanged_by_normalize():
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    expected = list(slab.pbc)
    normalize_slab_pbc(slab)
    assert list(slab.pbc) == expected


def test_normalize_slab_pbc_disables_degenerate_in_plane_axis():
    """A zero-length in-plane cell vector must not stay periodic."""
    slab = Atoms(
        "Pt",
        positions=[[0, 0, 0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=True,
    )
    normalize_slab_pbc(slab)
    assert list(slab.pbc) == [True, False, False]


def test_surface_system_config_rejects_all_open_pbc():
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=False)
    with pytest.raises(SCGOValidationError, match="periodic"):
        SurfaceSystemConfig(slab=slab)


def test_surface_system_config_rejects_degenerate_in_plane_cell():
    slab = Atoms(
        "Pt",
        positions=[[0, 0, 0]],
        cell=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 15.0]],
        pbc=[False, False, True],
    )
    with pytest.raises(SCGOValidationError, match="periodic"):
        SurfaceSystemConfig(slab=slab)


def test_surface_system_config_validates_attempts_vacuum_and_layers():
    slab = Atoms(
        "Pt", positions=[[0, 0, 0]], cell=[10, 10, 15], pbc=[True, True, False]
    )
    with pytest.raises(SCGOValidationError, match="max_placement_attempts"):
        SurfaceSystemConfig(slab=slab, max_placement_attempts=0)
    with pytest.raises(SCGOValidationError, match="cluster_init_vacuum"):
        SurfaceSystemConfig(slab=slab, cluster_init_vacuum=0.0)
    with pytest.raises(SCGOValidationError, match="incompatible"):
        SurfaceSystemConfig(
            slab=slab, fix_all_slab_atoms=True, n_fix_bottom_slab_layers=1
        )


def test_surface_system_config_normalizes_3d_pbc():
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    cfg = SurfaceSystemConfig(slab=slab)
    assert list(cfg.slab.pbc) == [True, True, False]


def test_make_surface_config_normalizes_before_config():
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    cfg = make_surface_config(slab)
    assert list(cfg.slab.pbc) == [True, True, False]


def test_graphite_preset_is_slab_periodic():
    slab = build_graphite_slab(layers=2, vacuum=8.0, repeat_xy=2)
    assert list(slab.pbc) == [True, True, False]


@pytest.mark.parametrize("repeat_xy", [1, 2, 3, 5])
def test_graphite_preset_uses_ab_bernal_stacking(repeat_xy: int):
    """Bernal AB stacking: half of layer 1 sits atop layer 0 (0 Å), half at hollow (1.42 Å)."""
    vacuum = 12.0
    slab = build_graphite_slab(layers=3, vacuum=vacuum, repeat_xy=repeat_xy)
    n_per_layer = 2 * repeat_xy * repeat_xy
    assert len(slab) == 3 * n_per_layer

    pos = slab.get_positions()
    layer0 = pos[:n_per_layer]
    layer1 = pos[n_per_layer : 2 * n_per_layer]
    layer2 = pos[2 * n_per_layer :]
    cell = np.asarray(slab.get_cell(), dtype=float)
    pbc_xy = [True, True, False]

    # Stack is centered along z with exact interlayer spacing.
    assert np.allclose(layer0[:, 2], vacuum / 2.0, atol=1e-9)
    assert np.allclose(
        layer1[:, 2], vacuum / 2.0 + GRAPHITE_INTERLAYER_DISTANCE, atol=1e-9
    )
    assert np.allclose(
        layer2[:, 2], vacuum / 2.0 + 2.0 * GRAPHITE_INTERLAYER_DISTANCE, atol=1e-9
    )

    # Layer 0 -> Layer 1: exact Bernal AB (half 0.0 Å atop, half 1.4203 Å C-C bond).
    c_c_bond = 2.46 / np.sqrt(3.0)
    min_xy_01 = sorted(
        min(
            float(np.linalg.norm(find_mic(p1 - p0, cell, pbc=pbc_xy)[0][:2]))
            for p1 in layer1
        )
        for p0 in layer0
    )
    half = n_per_layer // 2
    assert all(d < 1e-6 for d in min_xy_01[:half])
    assert all(d == pytest.approx(c_c_bond, abs=1e-3) for d in min_xy_01[half:])

    # Layer 2 (A) overlays Layer 0 (A).
    for p0 in layer0:
        min_d = min(
            float(np.linalg.norm(find_mic(p2 - p0, cell, pbc=pbc_xy)[0][:2]))
            for p2 in layer2
        )
        assert min_d < 1e-6


def test_graphite_builder_validates_arguments():
    with pytest.raises(SCGOValidationError, match="layers"):
        build_graphite_slab(layers=0)
    with pytest.raises(SCGOValidationError, match="repeat_xy"):
        build_graphite_slab(repeat_xy=0)
    with pytest.raises(SCGOValidationError, match="vacuum"):
        build_graphite_slab(vacuum=0.0)


def test_graphite_and_graphene_presets_use_covalent_height_window():
    for cfg in (
        make_graphene_surface_config(nx=2, ny=2),
        make_graphene_surface_config(nx=2, ny=2, monovacancy=True),
        make_graphite_surface_config(slab_layers=2, slab_repeat_xy=2),
        make_defected_graphite_surface_config(slab_layers=2, slab_repeat_xy=2),
        make_n_doped_graphite_surface_config(slab_layers=2, slab_repeat_xy=2),
    ):
        assert cfg.adsorption_height_min is None
        assert cfg.adsorption_height_max is None


def test_defected_graphite_records_all_vacancies_and_reconstruct_uses_mic():
    slab = build_defected_graphite_slab(layers=2, repeat_xy=3, n_vacancies=2, seed=4)
    vacs = slab.info["vacancies_cartesian_angstrom"]
    assert len(vacs) == 2
    assert vacs[0] == slab.info["vacancy_cartesian_angstrom"]
    assert not np.allclose(vacs[0], vacs[1])
    z_top = float(np.max(slab.get_positions()[:, 2]))
    for vac in vacs:
        assert float(vac[2]) == pytest.approx(z_top, abs=1e-9)

    # 2x2 monovacancy with reconstruct=True shifts the 2 nearest neighbors by 0.10 Å via MIC.
    unreconstructed = build_monovacancy_graphene_slab(nx=2, ny=2, reconstruct=False)
    mono = build_monovacancy_graphene_slab(
        nx=2, ny=2, reconstruct=True, reconstruction_shift=0.10
    )
    assert len(mono) == len(unreconstructed) == 7
    vac_pos = np.asarray(mono.info["vacancy_cartesian_angstrom"], dtype=float)
    _, vac_dists = find_mic(
        unreconstructed.get_positions() - vac_pos, mono.cell, mono.pbc
    )
    neighbors = np.argsort(vac_dists)
    _, shift_dists = find_mic(
        mono.get_positions() - unreconstructed.get_positions(), mono.cell, mono.pbc
    )
    assert shift_dists[neighbors[0]] == pytest.approx(0.10, abs=1e-9)
    assert shift_dists[neighbors[1]] == pytest.approx(0.10, abs=1e-9)
    assert np.allclose(shift_dists[neighbors[2:]], 0.0, atol=1e-12)


def test_surface_and_cluster_adsorbate_packages_defer_heavy_exports():
    """Heavy names stay behind package ``__getattr__`` (thin ``__init__`` graph)."""
    import scgo.cluster_adsorbate as ca
    import scgo.surface as surface

    assert "create_deposited_cluster" in surface._LAZY_ATTRS
    assert "SurfaceSystemConfig" in surface.__dict__
    assert "build_hierarchical_core_fragment_cluster" in ca._LAZY_ATTRS
    assert "ClusterAdsorbateConfig" in ca.__dict__
    # Former cycle edge: hierarchical ↔ system_types ↔ deposition must co-import.
    assert callable(surface.create_deposited_cluster)
    assert callable(ca.build_hierarchical_core_fragment_cluster)
