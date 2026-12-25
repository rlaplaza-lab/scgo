"""Tests for graphene/graphite vacancy builders and defect-biased deposition."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.data import atomic_numbers
from ase.geometry import find_mic
from numpy.random import Generator, default_rng

from scgo.cluster_adsorbate.helpers import resolve_fragment_local_anchor_and_bond_axis
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.surface import (
    build_defected_graphite_slab,
    build_graphene_slab,
    build_graphite_slab,
    build_monovacancy_graphene_slab,
    create_deposited_cluster,
    make_defected_graphite_surface_config,
    make_graphene_surface_config,
    make_graphite_surface_config,
    make_hopg_5x5_defected_graphite_surface_config,
    make_hopg_5x5_graphite_surface_config,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.layers import top_slab_layer_indices
from scgo.surface.presets import (
    GRAPHITE_INTERLAYER_DISTANCE,
    HOPG_5X5_CELL_HEIGHT_ANGSTROM,
    HOPG_5X5_REPEAT_XY,
    HOPG_5X5_VACUUM,
    _central_atom_index,
    _classify_graphite_top_sublattice,
    build_hopg_5x5_graphite_slab,
    make_n_doped_graphite_surface_config,
)

_NO_DB_GLOB = "tests/__no_such_db__.db"


def _pt_blmin(slab: Atoms, composition: list[str]) -> dict[tuple[int, int], float]:
    zs = list(slab.get_atomic_numbers()) + [atomic_numbers[s] for s in composition]
    return build_blmin_from_zs(zs, ratio=0.7)


def _deposit(
    composition: list[str],
    slab: Atoms,
    blmin: dict[tuple[int, int], float],
    rng: Generator,
    cfg: SurfaceSystemConfig,
) -> Atoms | None:
    return create_deposited_cluster(
        composition,
        slab,
        blmin,
        rng,
        cfg,
        previous_search_glob=_NO_DB_GLOB,
        emit_diagnostics=False,
        verbosity=0,
    )


def test_build_graphene_slab_is_monolayer() -> None:
    slab = build_graphene_slab(nx=4, ny=4)
    assert len(slab) == 2 * 4 * 4
    assert set(slab.get_chemical_symbols()) == {"C"}
    assert list(slab.pbc) == [True, True, False]
    assert np.allclose(slab.get_positions()[:, 2], slab.cell[2, 2] / 2.0)


def test_monovacancy_removes_one_and_records_info() -> None:
    pristine = build_graphene_slab(nx=4, ny=4)
    defective = build_monovacancy_graphene_slab(nx=4, ny=4)
    assert len(defective) == len(pristine) - 1
    removed = defective.info["vacancy_removed_original_index_zero_based"]
    assert isinstance(removed, int)
    assert 0 <= removed < len(pristine)
    vac = defective.info["vacancy_cartesian_angstrom"]
    assert isinstance(vac, list)
    assert len(vac) == 3
    assert np.allclose(vac, pristine.get_positions()[removed])


def test_reconstruct_does_not_change_count() -> None:
    pristine = build_graphene_slab(nx=4, ny=4)
    unreconstructed = build_monovacancy_graphene_slab(nx=4, ny=4, reconstruct=False)
    defective = build_monovacancy_graphene_slab(
        nx=4, ny=4, reconstruct=True, reconstruction_shift=0.10
    )
    assert len(defective) == len(pristine) - 1 == len(unreconstructed)
    vac = np.asarray(defective.info["vacancy_cartesian_angstrom"], dtype=float)
    _, vac_dists = find_mic(
        unreconstructed.get_positions() - vac, defective.cell, defective.pbc
    )
    neighbors = np.argsort(vac_dists)
    _, shift_dists = find_mic(
        defective.get_positions() - unreconstructed.get_positions(),
        defective.cell,
        defective.pbc,
    )
    assert shift_dists[neighbors[0]] == pytest.approx(0.10, abs=1e-9)
    assert shift_dists[neighbors[1]] == pytest.approx(0.10, abs=1e-9)
    assert np.allclose(shift_dists[neighbors[2:]], 0.0, atol=1e-12)


def test_make_graphene_surface_config_monovacancy() -> None:
    cfg = make_graphene_surface_config(nx=4, ny=4, monovacancy=True)
    assert isinstance(cfg, SurfaceSystemConfig)
    assert len(cfg.slab) == 31
    assert cfg.defect_bias_probability == 0.5
    assert cfg.slab.info["vacancy_cartesian_angstrom"] is not None
    assert cfg.name == "graphene_monovacancy"


def test_defected_graphite_records_vacancy() -> None:
    slab = build_defected_graphite_slab(n_vacancies=2, seed=0)
    assert "vacancy_cartesian_angstrom" in slab.info
    assert "vacancy_removed_original_index_zero_based" in slab.info
    vacs = slab.info["vacancies_cartesian_angstrom"]
    assert len(vacs) == 2
    assert vacs[0] == slab.info["vacancy_cartesian_angstrom"]
    assert not np.allclose(vacs[0], vacs[1])
    z_top = float(np.max(slab.get_positions()[:, 2]))
    for vac in vacs:
        assert float(vac[2]) == pytest.approx(z_top, abs=1e-9)

    cfg = make_defected_graphite_surface_config(
        slab_layers=3, slab_repeat_xy=2, n_vacancies=1, seed=0
    )
    assert cfg.defect_bias_probability == 0.5
    assert "vacancy_cartesian_angstrom" in cfg.slab.info
    assert (
        make_defected_graphite_surface_config(
            slab_layers=3,
            slab_repeat_xy=2,
            n_vacancies=1,
            seed=0,
            defect_bias_probability=0.0,
        ).defect_bias_probability
        == 0.0
    )


def test_graphite_vacuum_is_total_padding() -> None:
    mono = build_graphite_slab(layers=1, vacuum=12.0, repeat_xy=2)
    assert mono.cell[2, 2] == pytest.approx(12.0, abs=1e-9)
    assert np.allclose(mono.get_positions()[:, 2], 6.0, atol=1e-9)
    bi = build_graphite_slab(layers=2, vacuum=12.0, repeat_xy=2)
    assert bi.cell[2, 2] == pytest.approx(GRAPHITE_INTERLAYER_DISTANCE + 12.0, abs=1e-9)
    assert float(bi.get_positions()[:, 2].min()) == pytest.approx(6.0, abs=1e-9)
    assert float(bi.cell[2, 2] - bi.get_positions()[:, 2].max()) == pytest.approx(
        6.0, abs=1e-9
    )


def test_hopg_5x5_benchmark_slab_size() -> None:
    slab = build_hopg_5x5_graphite_slab()
    assert len(slab) == 150
    assert slab.cell[2, 2] == pytest.approx(HOPG_5X5_CELL_HEIGHT_ANGSTROM, abs=1e-9)
    assert slab.cell[2, 2] == pytest.approx(
        HOPG_5X5_VACUUM + 2 * GRAPHITE_INTERLAYER_DISTANCE, abs=1e-9
    )
    in_plane = np.linalg.norm(np.asarray(slab.cell)[:2], axis=1)
    assert in_plane[0] == pytest.approx(in_plane[1], abs=1e-9)
    assert in_plane[0] == pytest.approx(HOPG_5X5_REPEAT_XY * 2.46, abs=1e-9)
    positions = slab.get_positions()
    z_min = float(positions[:, 2].min())
    z_top_clearance = float(slab.cell[2, 2] - positions[:, 2].max())
    assert z_min == pytest.approx(HOPG_5X5_VACUUM / 2.0, abs=1e-9)
    assert z_top_clearance == pytest.approx(HOPG_5X5_VACUUM / 2.0, abs=1e-9)

    hopg_cfg = make_hopg_5x5_graphite_surface_config()
    default_graphite = make_graphite_surface_config()
    assert len(hopg_cfg.slab) == len(slab)
    assert len(default_graphite.slab) == len(slab)
    assert hopg_cfg.slab.cell[2, 2] == pytest.approx(slab.cell[2, 2])
    assert default_graphite.slab.cell[2, 2] == pytest.approx(slab.cell[2, 2])

    default_graphene = make_graphene_surface_config()
    assert default_graphene.slab.cell[2, 2] == pytest.approx(
        HOPG_5X5_CELL_HEIGHT_ANGSTROM
    )

    cfg = make_hopg_5x5_defected_graphite_surface_config(n_vacancies=1, seed=0)
    assert len(cfg.slab) == 149
    assert cfg.slab.info["vacancy_cartesian_angstrom"] is not None

    default_defected = make_defected_graphite_surface_config(n_vacancies=1, seed=0)
    assert len(default_defected.slab) == len(cfg.slab)
    assert default_defected.slab.cell[2, 2] == pytest.approx(cfg.slab.cell[2, 2])


def test_placement_bias_lands_on_defect() -> None:
    cfg = make_graphene_surface_config(
        nx=4, ny=4, monovacancy=True, defect_bias_probability=1.0
    )
    slab = cfg.slab
    blmin = _pt_blmin(slab, ["Pt", "Pt", "Pt", "Pt", "Pt"])
    vac = np.array(slab.info["vacancy_cartesian_angstrom"])
    in_plane = [0, 1]
    tol = 1.5

    rng = default_rng(0)
    n_total = 8
    landed = 0
    for _ in range(n_total):
        struct = _deposit(["Pt", "Pt", "Pt", "Pt", "Pt"], slab, blmin, rng, cfg)
        assert struct is not None
        mobile = struct[len(slab) :].get_positions()
        centroid = mobile.mean(axis=0)
        if np.linalg.norm(centroid[in_plane] - vac[in_plane]) < tol:
            landed += 1
    assert landed == n_total

    # Default 0.5 probability gives a strictly positive defect fraction.
    cfg_half = make_graphene_surface_config(
        nx=4, ny=4, monovacancy=True, defect_bias_probability=0.5
    )
    rng2 = default_rng(1)
    n_half = 24
    landed_half = 0
    for _ in range(n_half):
        struct = _deposit(["Pt", "Pt", "Pt", "Pt", "Pt"], slab, blmin, rng2, cfg_half)
        assert struct is not None
        mobile = struct[len(slab) :].get_positions()
        centroid = mobile.mean(axis=0)
        if np.linalg.norm(centroid[in_plane] - vac[in_plane]) < tol:
            landed_half += 1
    assert landed_half / n_half > 0.2


def test_multi_vacancy_graphite_placement_samples_all_vacancies() -> None:
    cfg = make_defected_graphite_surface_config(
        slab_layers=3,
        slab_repeat_xy=5,
        n_vacancies=2,
        seed=0,
        defect_bias_probability=1.0,
    )
    slab = cfg.slab
    vacs = np.asarray(slab.info["vacancies_cartesian_angstrom"], dtype=float)
    assert len(vacs) == 2
    blmin = _pt_blmin(slab, ["Pt"])
    rng = default_rng(123)
    hit_counts = [0, 0]
    for _ in range(24):
        struct = _deposit(["Pt"], slab, blmin, rng, cfg)
        assert struct is not None
        deltas, _ = find_mic(vacs - struct[-1].position, slab.cell, slab.pbc)
        xy_dists = np.linalg.norm(deltas[:, :2], axis=1)
        nearest = int(np.argmin(xy_dists))
        assert float(xy_dists[nearest]) < 1.0
        hit_counts[nearest] += 1
    assert hit_counts[0] >= 5
    assert hit_counts[1] >= 5


def test_placement_backward_compat() -> None:
    cfg = make_graphene_surface_config(nx=4, ny=4, monovacancy=False)
    slab = cfg.slab
    assert "vacancy_cartesian_angstrom" not in slab.info
    blmin = _pt_blmin(slab, ["Pt", "Pt", "Pt", "Pt", "Pt"])

    rng = default_rng(7)
    x_centers: list[float] = []
    n_total = 8
    for _ in range(n_total):
        struct = _deposit(["Pt", "Pt", "Pt", "Pt", "Pt"], slab, blmin, rng, cfg)
        assert struct is not None
        mobile = struct[len(slab) :].get_positions()
        x_centers.append(float(mobile.mean(axis=0)[0]))
    # Placements are spread across the slab, not pinned to one in-plane point.
    assert max(x_centers) - min(x_centers) > 4.0


def test_defect_bias_probability_out_of_range() -> None:
    slab = build_graphene_slab(nx=3, ny=3)
    for bad in (1.5, -0.1, True):
        with pytest.raises(SCGOValidationError, match="defect_bias_probability"):
            SurfaceSystemConfig(
                slab=slab,
                name="graphene",
                defect_bias_probability=bad,  # type: ignore[arg-type]
            )


def test_surface_presets_top_layer_and_anchor_clamping() -> None:
    """Graphene preset, N-doped defect bias, canonical top layer, and anchor clamping."""
    g_cfg = make_graphene_surface_config()
    assert g_cfg.n_relax_top_slab_layers is None
    assert g_cfg.fix_all_slab_atoms is False

    nd_cfg = make_n_doped_graphite_surface_config()
    assert nd_cfg.defect_bias_probability == pytest.approx(0.5)

    # 3-layer Pt(111): top_slab_layer_indices must select ONLY the 4 top-layer atoms.
    pt_slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    top_idx = top_slab_layer_indices(pt_slab.get_positions(), axis=2)
    assert len(top_idx) == 4
    z_top = float(pt_slab.positions[:, 2].max())
    assert all(abs(pt_slab.positions[i, 2] - z_top) < 0.1 for i in top_idx)

    # Valid non-negative indices exceeding a shorter heterogeneous fragment fall back cleanly.
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    eff_anchor, eff_axis = resolve_fragment_local_anchor_and_bond_axis(oh, 5, [0, 2])
    assert eff_anchor == 0
    assert eff_axis is None

    # Structurally invalid anchor/bond_axis specs or empty fragments are rejected.
    with pytest.raises(SCGOValidationError, match="anchor"):
        resolve_fragment_local_anchor_and_bond_axis(oh, -1, None)
    with pytest.raises(SCGOValidationError, match="anchor"):
        resolve_fragment_local_anchor_and_bond_axis(oh, True, None)  # type: ignore[arg-type]
    with pytest.raises(SCGOValidationError, match="bond_axis"):
        resolve_fragment_local_anchor_and_bond_axis(oh, 0, [0, 0])
    with pytest.raises(SCGOValidationError, match="bond_axis"):
        resolve_fragment_local_anchor_and_bond_axis(oh, 0, [-1, 1])
    with pytest.raises(SCGOValidationError, match="at least one atom"):
        resolve_fragment_local_anchor_and_bond_axis(Atoms(), 0, None)


def test_hexagonal_central_atom_index_and_normal_axis_sublattice() -> None:
    """_central_atom_index uses Cartesian distance; graphite sublattice honors normal axis."""
    hex_cell = np.array(
        [[2.0, 0.0, 0.0], [-2.5, 2.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 10.0]]
    )
    hex_atoms = Atoms(
        "C2",
        scaled_positions=[[0.6, 0.6, 0.5], [0.4, 0.6, 0.5]],
        cell=hex_cell,
        pbc=[True, True, False],
    )
    assert (
        _central_atom_index(hex_atoms) == 0
    )  # closer in Cartesian than (0.4, 0.6) in 120° cell
    slab_x = Atoms(
        "C2",
        positions=[[0.0, 0.0, 0.0], [3.35, 0.0, 0.0]],
        cell=[10.0, 4.0, 4.0],
        pbc=[False, True, True],
    )
    assert _classify_graphite_top_sublattice(
        slab_x, [1], layers=2, surface_normal_axis=0
    ) == ["alpha"]


def test_defected_graphite_rejects_removing_entire_top_layer() -> None:
    """n_vacancies == len(top_idx) must be rejected so the top layer is not emptied."""
    pristine = build_graphite_slab(layers=2, repeat_xy=2)
    n_top = len(top_slab_layer_indices(pristine.get_positions(), 2))
    with pytest.raises(SCGOValidationError, match="n_vacancies"):
        build_defected_graphite_slab(layers=2, repeat_xy=2, n_vacancies=n_top, seed=0)
