"""Slab periodic boundary normalization and surface config helpers."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, graphene
from ase.geometry import find_mic

from scgo.exceptions import SCGOValidationError
from scgo.surface import normalize_slab_pbc
from scgo.surface.config import SurfaceSystemConfig, full_adsorbate_slab_composition
from scgo.surface.layers import (
    _exposed_surface_atom_indices,
    _is_collinear_in_plane,
)
from scgo.surface.presets import (
    GRAPHITE_INTERLAYER_DISTANCE,
    build_defected_graphite_slab,
    build_graphite_slab,
    make_defected_graphite_surface_config,
    make_graphene_surface_config,
    make_graphite_surface_config,
    make_n_doped_graphite_surface_config,
)
from scgo.utils.helpers import get_cluster_formula


def test_normalize_slab_pbc_cases() -> None:
    """normalize_slab_pbc clears vacuum/degenerate axes and preserves valid 1D/2D PBC."""
    slab3d = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    normalize_slab_pbc(slab3d)
    assert list(slab3d.pbc) == [True, True, False]

    fcc = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    expected = list(fcc.pbc)
    normalize_slab_pbc(fcc)
    assert list(fcc.pbc) == expected

    degen = Atoms(
        "Pt",
        positions=[[0, 0, 0]],
        cell=[[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=True,
    )
    normalize_slab_pbc(degen)
    assert list(degen.pbc) == [True, False, False]

    wire = Atoms(
        "Pt2",
        positions=[[0, 0, 0], [2.5, 0, 0]],
        cell=[5.0, 10.0, 10.0],
        pbc=[True, False, False],
    )
    assert tuple(bool(x) for x in normalize_slab_pbc(wire).pbc) == (True, False, False)
    assert list(build_graphite_slab(layers=2, vacuum=10.0, repeat_xy=2).pbc) == [
        True,
        True,
        False,
    ]


def test_surface_system_config_validation_and_3d_pbc_normalization() -> None:
    for bad_slab in (
        Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=False),
        Atoms(
            "Pt",
            positions=[[0, 0, 0]],
            cell=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 15.0]],
            pbc=[False, False, True],
        ),
    ):
        with pytest.raises(SCGOValidationError, match="periodic"):
            SurfaceSystemConfig(slab=bad_slab)

    slab3d = Atoms("Pt", positions=[[0, 0, 0]], cell=[10, 10, 15], pbc=True)
    cfg = SurfaceSystemConfig(slab=slab3d)
    assert list(cfg.slab.pbc) == [True, True, False]

    for bad in (0, True, 1.5):
        with pytest.raises(SCGOValidationError, match="max_placement_attempts"):
            SurfaceSystemConfig(slab=cfg.slab, max_placement_attempts=bad)  # type: ignore[arg-type]
    with pytest.raises(SCGOValidationError, match="cluster_init_vacuum"):
        SurfaceSystemConfig(slab=cfg.slab, cluster_init_vacuum=0.0)
    with pytest.raises(SCGOValidationError, match="incompatible"):
        SurfaceSystemConfig(
            slab=cfg.slab, fix_all_slab_atoms=True, n_fix_bottom_slab_layers=1
        )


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
    from scgo.surface.presets import build_graphene_slab, build_n_doped_graphite_slab

    for bad in (0, True, 1.5):
        with pytest.raises(SCGOValidationError, match="layers"):
            build_graphite_slab(layers=bad)  # type: ignore[arg-type]
        with pytest.raises(SCGOValidationError, match="repeat_xy"):
            build_graphite_slab(repeat_xy=bad)  # type: ignore[arg-type]
        with pytest.raises(SCGOValidationError, match="nx"):
            build_graphene_slab(nx=bad)  # type: ignore[arg-type]
        with pytest.raises(SCGOValidationError, match="n_vacancies"):
            build_defected_graphite_slab(n_vacancies=bad)  # type: ignore[arg-type]
        with pytest.raises(SCGOValidationError, match="n_dopants"):
            build_n_doped_graphite_slab(n_dopants=bad)  # type: ignore[arg-type]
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


def test_surface_system_config_defaults_custom_and_metal_slab() -> None:
    slab = graphene(size=(3, 3, 1), vacuum=12.0)
    cfg = SurfaceSystemConfig(slab=slab)
    assert len(cfg.slab) == len(slab)
    np.testing.assert_array_equal(cfg.slab.get_positions(), slab.get_positions())
    assert cfg.fix_all_slab_atoms is True
    assert cfg.comparator_use_mic is True
    assert cfg.adsorption_height_min is None
    assert cfg.adsorption_height_max is None
    assert cfg.max_placement_attempts == 200

    custom = SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=1.5,
        adsorption_height_max=4.0,
        fix_all_slab_atoms=False,
        comparator_use_mic=False,
        max_placement_attempts=100,
    )
    assert (
        custom.adsorption_height_min,
        custom.adsorption_height_max,
        custom.fix_all_slab_atoms,
        custom.comparator_use_mic,
        custom.max_placement_attempts,
    ) == (1.5, 4.0, False, False, 100)

    pt_cfg = SurfaceSystemConfig(slab=fcc111("Pt", size=(2, 2, 3), vacuum=10.0))
    assert isinstance(pt_cfg, SurfaceSystemConfig)
    assert "Pt" in pt_cfg.slab.get_chemical_symbols()
    assert list(pt_cfg.slab.pbc) == [True, True, False]

    adsorbate = ["Pt", "Pt", "Pt"]
    full = full_adsorbate_slab_composition(adsorbate, cfg)
    from_ga_style = list(slab.get_chemical_symbols()) + adsorbate
    assert full == from_ga_style
    assert get_cluster_formula(full) == get_cluster_formula(from_ga_style)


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


def test_is_collinear_in_plane_detects_pbc_wrapped_stepped_row() -> None:
    """A stepped row wrapped across an in-plane periodic boundary is collinear with PBC."""
    cell = np.diag([10.0, 10.0, 15.0])
    # Tilted line y = 0.5*x + 0.25 with third atom wrapped across both x and y boundaries:
    # unwrapped (-1.5, -0.5) wraps to (8.5, 9.5) in [0, 10)^2.
    pos = np.array(
        [
            [0.5, 0.5, 5.0],
            [2.5, 1.5, 5.0],
            [8.5, 9.5, 5.0],
        ],
        dtype=float,
    )
    assert _is_collinear_in_plane(pos, axis=2) is False
    assert (
        _is_collinear_in_plane(pos, axis=2, cell=cell, pbc=[True, True, False]) is True
    )


def test_exposed_surface_atom_indices_excludes_buried_bernal_graphite_layer() -> None:
    """Bernal AB graphite layer-2 atoms (3.35 A below top) are excluded as buried."""
    slab = build_graphite_slab(layers=3, repeat_xy=2)
    z_top = float(slab.positions[:, 2].max())
    expected_top = [
        i for i, z in enumerate(slab.positions[:, 2]) if abs(z - z_top) < 1e-4
    ]
    exposed = _exposed_surface_atom_indices(slab, axis=2)
    assert sorted(exposed) == expected_top
    assert len(exposed) == 2 * 2 * 2


def test_supported_deposit_validation_ignores_3d_pbc_vacuum_wrap_and_exposes_step_terrace() -> (
    None
):
    """3D-PBC slabs never wrap across vacuum; stepped vdW graphite exposes lower terrace."""
    from scgo.surface.validation import validate_supported_cluster_deposit
    from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc

    # 1) Slab with pbc=(True, True, True) and atom floating near top of cell (within 1 A of
    #    bottom image via z-wrap) must NOT register as contacting/clashing with the slab.
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, True]
    z_cell = float(slab.cell[2, 2])
    z_bot = float(slab.positions[:, 2].min())
    floating = Atoms(
        "Pt",
        positions=[[1.0, 1.0, z_cell + z_bot - 1.5]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = concatenate_inherit_cell_pbc(slab, floating)
    ok, msg = validate_supported_cluster_deposit(
        combined, len(slab), surface_normal_axis=2, use_mic=True
    )
    assert not ok
    assert "no mobile-slab contact" in msg.lower()

    # 2) Stepped 2-layer graphite (half of top layer removed) exposes both terraces.
    stepped = build_graphite_slab(layers=2, repeat_xy=3)
    z_max = float(stepped.positions[:, 2].max())
    x_mid = float(np.median(stepped.positions[:, 0]))
    keep = [
        i
        for i, p in enumerate(stepped.positions)
        if not (abs(p[2] - z_max) < 0.2 and p[0] > x_mid)
    ]
    stepped = stepped[keep]
    exposed = _exposed_surface_atom_indices(stepped, axis=2)
    exposed_zs = {round(float(stepped.positions[i, 2]), 1) for i in exposed}
    assert len(exposed_zs) == 2


def test_surface_config_effective_vacuum_warning_and_relax_top_layer_incompatibility(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Effective vacuum warning fires for both adsorption_height_max and min-only; fix_all rejects n_relax_top."""
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=4.0)
    # cell_height ~ 8.0 Å (>= 6 Å raw), but subtracting 3.0 Å leaves 5.0 Å (< 6 Å).
    with caplog.at_level(logging.WARNING, logger="scgo.surface.config"):
        SurfaceSystemConfig(slab=slab, adsorption_height_max=3.0)
    assert any("adsorption_height_max=3.00" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="scgo.surface.config"):
        SurfaceSystemConfig(slab=slab, adsorption_height_min=3.0)
    assert any("adsorption_height_min=3.00" in rec.message for rec in caplog.records)

    with pytest.raises(
        SCGOValidationError,
        match="n_relax_top_slab_layers is incompatible with fix_all_slab_atoms=True",
    ):
        SurfaceSystemConfig(
            slab=slab, fix_all_slab_atoms=True, n_relax_top_slab_layers=1
        )
