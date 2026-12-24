"""Slab periodic boundary normalization and surface config helpers."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, graphene
from ase.geometry import find_mic

from scgo.exceptions import SCGOValidationError
from scgo.surface import make_surface_config
from scgo.surface.composition import full_adsorbate_slab_composition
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
from scgo.utils.helpers import get_cluster_formula


def test_normalize_slab_pbc_clears_vacuum_axis() -> None:
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    normalize_slab_pbc(slab)
    assert list(slab.pbc) == [True, True, False]


def test_fcc111_slab_unchanged_by_normalize() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    expected = list(slab.pbc)
    normalize_slab_pbc(slab)
    assert list(slab.pbc) == expected


def test_normalize_slab_pbc_disables_degenerate_in_plane_axis() -> None:
    """A zero-length in-plane cell vector must not stay periodic."""
    slab = Atoms(
        "Pt",
        positions=[[0, 0, 0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=True,
    )
    normalize_slab_pbc(slab)
    assert list(slab.pbc) == [True, False, False]


def test_surface_system_config_rejects_all_open_pbc() -> None:
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=False)
    with pytest.raises(SCGOValidationError, match="periodic"):
        SurfaceSystemConfig(slab=slab)


def test_surface_system_config_rejects_degenerate_in_plane_cell() -> None:
    slab = Atoms(
        "Pt",
        positions=[[0, 0, 0]],
        cell=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 15.0]],
        pbc=[False, False, True],
    )
    with pytest.raises(SCGOValidationError, match="periodic"):
        SurfaceSystemConfig(slab=slab)


def test_surface_system_config_validates_attempts_vacuum_and_layers() -> None:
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


def test_surface_system_config_normalizes_3d_pbc() -> None:
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    cfg = SurfaceSystemConfig(slab=slab)
    assert list(cfg.slab.pbc) == [True, True, False]


def test_make_surface_config_normalizes_before_config() -> None:
    slab = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    cfg = make_surface_config(slab)
    assert list(cfg.slab.pbc) == [True, True, False]


def test_graphite_preset_is_slab_periodic() -> None:
    slab = build_graphite_slab(layers=2, vacuum=8.0, repeat_xy=2)
    assert list(slab.pbc) == [True, True, False]


def _min_in_plane_mic_distances(
    query_pos: np.ndarray, ref_pos: np.ndarray, cell: object
) -> np.ndarray:
    """Minimum in-plane (xy) MIC distance from each row in ``query_pos`` to ``ref_pos``."""
    raw = (query_pos[:, None, :] - ref_pos[None, :, :]).reshape(-1, 3)
    deltas, _ = find_mic(raw, cell, pbc=[True, True, False])
    d_xy = np.linalg.norm(deltas[:, :2], axis=1).reshape(len(query_pos), len(ref_pos))
    return np.min(d_xy, axis=1)


@pytest.mark.parametrize("layers", [3, 4])
@pytest.mark.parametrize("repeat_xy", [1, 2, 3, 5])
def test_graphite_preset_uses_ab_bernal_stacking(layers: int, repeat_xy: int) -> None:
    """Bernal AB... stacking: half of each layer sits atop (0 Å), half at hollow (1.42 Å)."""
    vacuum = 12.0
    slab = build_graphite_slab(layers=layers, vacuum=vacuum, repeat_xy=repeat_xy)
    n_per_layer = 2 * repeat_xy * repeat_xy
    assert len(slab) == layers * n_per_layer

    pos = slab.get_positions()
    layer_slices = [pos[k * n_per_layer : (k + 1) * n_per_layer] for k in range(layers)]
    for k, layer_pos in enumerate(layer_slices):
        assert np.allclose(
            layer_pos[:, 2],
            vacuum / 2.0 + k * GRAPHITE_INTERLAYER_DISTANCE,
            atol=1e-9,
        )

    c_c_bond = 2.46 / np.sqrt(3.0)
    half = n_per_layer // 2
    for k in range(layers - 1):
        min_xy = np.sort(
            _min_in_plane_mic_distances(layer_slices[k + 1], layer_slices[k], slab.cell)
        )
        assert np.all(min_xy[:half] < 1e-6)
        assert np.allclose(min_xy[half:], c_c_bond, atol=1e-4)

    for k in range(layers - 2):
        assert np.all(
            _min_in_plane_mic_distances(layer_slices[k + 2], layer_slices[k], slab.cell)
            < 1e-6
        )

    if layers == 4 and repeat_xy == 3:
        from ase.lattice.hexagonal import Graphite

        bulk = Graphite(
            "C",
            latticeconstant={"a": 2.46, "c": 2.0 * GRAPHITE_INTERLAYER_DISTANCE},
            size=(3, 3, 2),
        )
        assert len(slab) == len(bulk) == 72
        # Nearest-neighbor 3D bond + interlayer distances match bulk Bernal graphite.
        slab_d = np.sort(slab.get_all_distances(mic=True), axis=1)[:, 1:5]
        bulk_d = np.sort(bulk.get_all_distances(mic=True), axis=1)[:, 1:5]
        np.testing.assert_allclose(slab_d[:, :3], bulk_d[:, :3], atol=1e-4)


@pytest.mark.parametrize("layers", [2, 3, 4])
@pytest.mark.parametrize("n_vacancies", [1, 3])
def test_defected_graphite_preserves_interlayer_spacing_and_ab_registry(
    layers: int, n_vacancies: int
) -> None:
    """Vacancy builder preserves exact 3.35 Å spacing, Bernal AB sites, and sublattice tags."""
    vacuum = 16.0
    repeat_xy = 5
    n_per_layer = 2 * repeat_xy * repeat_xy
    c_c_bond = 2.46 / np.sqrt(3.0)

    defected = build_defected_graphite_slab(
        layers=layers,
        vacuum=vacuum,
        repeat_xy=repeat_xy,
        n_vacancies=n_vacancies,
        seed=7,
    )
    assert len(defected) == layers * n_per_layer - n_vacancies
    pos = defected.get_positions()
    z_expected = [
        vacuum / 2.0 + k * GRAPHITE_INTERLAYER_DISTANCE for k in range(layers)
    ]
    np.testing.assert_allclose(
        sorted(np.unique(np.round(pos[:, 2], 6))), z_expected, atol=1e-9
    )

    lower = pos[np.isclose(pos[:, 2], z_expected[-2], atol=1e-4)]
    top = pos[np.isclose(pos[:, 2], z_expected[-1], atol=1e-4)]
    assert len(lower) == n_per_layer
    assert len(top) == n_per_layer - n_vacancies

    dxy_top = _min_in_plane_mic_distances(top, lower, defected.cell)
    n_alpha = int(np.sum(dxy_top < 1e-6))
    n_beta = int(np.sum(np.abs(dxy_top - c_c_bond) < 1e-4))
    assert n_alpha + n_beta == len(top)

    sublattices = defected.info["vacancies_sublattice"]
    removed_indices = defected.info["vacancies_removed_original_indices_zero_based"]
    assert len(sublattices) == len(removed_indices) == n_vacancies
    assert n_alpha + sublattices.count("alpha") == n_per_layer // 2
    assert n_beta + sublattices.count("beta") == n_per_layer // 2


@pytest.mark.parametrize("layers", [2, 3, 4])
def test_n_doped_graphite_preserves_interlayer_spacing_and_ab_registry(
    layers: int,
) -> None:
    """N-doped builder keeps all atoms on exact 3.35 Å z-planes and Bernal AB sites."""
    from scgo.surface.presets import build_n_doped_graphite_slab

    vacuum = 16.0
    repeat_xy = 5
    n_per_layer = 2 * repeat_xy * repeat_xy
    c_c_bond = 2.46 / np.sqrt(3.0)
    z_expected = [
        vacuum / 2.0 + k * GRAPHITE_INTERLAYER_DISTANCE for k in range(layers)
    ]

    doped = build_n_doped_graphite_slab(
        layers=layers, vacuum=vacuum, repeat_xy=repeat_xy, n_dopants=2, seed=7
    )
    assert len(doped) == layers * n_per_layer
    pos = doped.get_positions()
    np.testing.assert_allclose(
        sorted(np.unique(np.round(pos[:, 2], 6))), z_expected, atol=1e-9
    )
    lower = pos[np.isclose(pos[:, 2], z_expected[-2], atol=1e-4)]
    top = pos[np.isclose(pos[:, 2], z_expected[-1], atol=1e-4)]
    dxy = _min_in_plane_mic_distances(top, lower, doped.cell)
    assert int(np.sum(dxy < 1e-6)) == n_per_layer // 2
    assert int(np.sum(np.abs(dxy - c_c_bond) < 1e-4)) == n_per_layer // 2


def test_defected_graphite_allows_adjacent_multivacancies() -> None:
    """Multi-vacancy sampling allows nearest-neighbor C-C divacancies."""
    c_c_bond = 2.46 / np.sqrt(3.0)
    assert any(
        abs(
            float(
                find_mic(
                    np.diff(
                        np.asarray(
                            slab.info["vacancies_cartesian_angstrom"], dtype=float
                        ),
                        axis=0,
                    )[0],
                    slab.cell,
                    slab.pbc,
                )[1]
            )
            - c_c_bond
        )
        < 1e-3
        for slab in (
            build_defected_graphite_slab(
                layers=2, vacuum=12.0, repeat_xy=5, n_vacancies=2, seed=seed
            )
            for seed in range(50)
        )
    )


def test_graphite_builder_validates_arguments() -> None:
    with pytest.raises(SCGOValidationError, match="layers"):
        build_graphite_slab(layers=0)
    with pytest.raises(SCGOValidationError, match="repeat_xy"):
        build_graphite_slab(repeat_xy=0)
    with pytest.raises(SCGOValidationError, match="vacuum"):
        build_graphite_slab(vacuum=0.0)


def test_graphite_and_graphene_presets_use_covalent_height_window() -> None:
    for cfg in (
        make_graphene_surface_config(nx=2, ny=2),
        make_graphene_surface_config(nx=2, ny=2, monovacancy=True),
        make_graphite_surface_config(slab_layers=2, slab_repeat_xy=2),
        make_defected_graphite_surface_config(slab_layers=2, slab_repeat_xy=2),
        make_n_doped_graphite_surface_config(slab_layers=2, slab_repeat_xy=2),
    ):
        assert cfg.adsorption_height_min is None
        assert cfg.adsorption_height_max is None


def test_defected_graphite_records_all_vacancies_and_reconstruct_uses_mic() -> None:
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


def test_surface_and_cluster_adsorbate_packages_defer_heavy_exports() -> None:
    """Heavy names stay behind package ``__getattr__`` (thin ``__init__`` graph)."""
    import scgo.cluster_adsorbate as ca
    import scgo.surface as surface

    assert "create_deposited_cluster" in surface._LAZY_ATTRS
    assert "SurfaceSystemConfig" in surface.__dict__
    assert "build_hierarchical_core_fragment_cluster" in ca._LAZY_ATTRS
    assert "ClusterAdsorbateConfig" in ca.__dict__
    assert callable(surface.create_deposited_cluster)
    assert callable(ca.build_hierarchical_core_fragment_cluster)


def _graphene_slab() -> Atoms:
    return graphene(size=(3, 3, 1), vacuum=12.0)


def _pt_slab() -> Atoms:
    return fcc111("Pt", size=(2, 2, 3), vacuum=10.0)


class TestMakeSurfaceConfig:
    def test_slab_is_stored(self) -> None:
        slab = _graphene_slab()
        cfg = make_surface_config(slab)
        assert len(cfg.slab) == len(slab)
        np.testing.assert_array_equal(cfg.slab.get_positions(), slab.get_positions())

    def test_defaults(self) -> None:
        cfg = make_surface_config(_graphene_slab())
        assert cfg.fix_all_slab_atoms is True
        assert cfg.comparator_use_mic is True
        assert cfg.adsorption_height_min is None
        assert cfg.adsorption_height_max is None
        assert cfg.max_placement_attempts == 200

    def test_custom_kwargs(self) -> None:
        cfg = make_surface_config(
            _graphene_slab(),
            adsorption_height_min=1.5,
            adsorption_height_max=4.0,
            fix_all_slab_atoms=False,
            comparator_use_mic=False,
            max_placement_attempts=200,
        )
        assert cfg.adsorption_height_min == 1.5
        assert cfg.adsorption_height_max == 4.0
        assert cfg.fix_all_slab_atoms is False
        assert cfg.comparator_use_mic is False
        assert cfg.max_placement_attempts == 200

    def test_works_with_metal_slab(self) -> None:
        cfg = make_surface_config(_pt_slab())
        assert isinstance(cfg, SurfaceSystemConfig)
        assert "Pt" in cfg.slab.get_chemical_symbols()
        assert list(cfg.slab.pbc) == [True, True, False]


def test_full_adsorbate_slab_composition_matches_ga_template_order() -> None:
    """Same ordering as ga_go surface Atoms: slab symbols then adsorbate."""
    slab = _graphene_slab()
    cfg = make_surface_config(slab)
    adsorbate = ["Pt", "Pt", "Pt"]
    full = full_adsorbate_slab_composition(adsorbate, cfg)
    from_ga_style = list(slab.get_chemical_symbols()) + adsorbate
    assert full == from_ga_style
    assert get_cluster_formula(full) == get_cluster_formula(from_ga_style)


def test_graphite_slab_pbc_and_1d_pbc_preservation() -> None:
    slab = build_graphite_slab(layers=2, vacuum=10.0, repeat_xy=2)
    assert list(slab.pbc) == [True, True, False]

    wire = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[5.0, 10.0, 10.0])
    wire.pbc = [True, False, False]
    assert tuple(bool(x) for x in normalize_slab_pbc(wire).pbc) == (True, False, False)


def test_surface_system_config_tilted_cell_vacuum_gap_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Tilted c-vector has norm ~14.4 Å, but perpendicular height is only 4.0 Å (< 6 Å).
    slab = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [0.0, 2.8, 0.0],
            [2.8, 2.8, 0.0],
        ],
        cell=[[5.6, 0.0, 0.0], [0.0, 5.6, 0.0], [13.8, 0.0, 4.0]],
        pbc=[True, True, False],
    )
    with caplog.at_level(logging.WARNING, logger="scgo.surface.config"):
        SurfaceSystemConfig(slab=slab)
    assert any(
        "vacuum gap" in rec.message and "cell=4.00" in rec.message
        for rec in caplog.records
    )
