"""Tests for slab + cluster deposition and GA wiring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.geometry import find_mic
from numpy.random import default_rng

from scgo.algorithms.ga_operators import create_ga_pairing
from scgo.ase_ga_patches.cutandsplicepairing import CutAndSplicePairing
from scgo.cluster_adsorbate.sites import unwrap_core_for_hull_sites
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import set_tags
from scgo.surface import deposition as deposition_module
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import (
    _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE,
    _build_slab_deposition_context,
    _ray_cast_drop_interval,
    _try_place_cluster_above_slab,
    create_deposited_cluster,
    create_deposited_cluster_batch,
)
from scgo.surface.presets import (
    make_graphene_surface_config,
    make_n_doped_graphite_surface_config,
)
from scgo.surface.validation import validate_supported_cluster_deposit
from scgo.symmetry.operators import FragmentThenStructuralPairing
from scgo.system_types import AdsorbateDefinition
from scgo.utils.combine_atoms import slab_surface_extreme
from tests.helpers import adsorbates_oh, blmin_for_atoms, make_pt111_surface_config


def _build_surface_template(slab: Atoms, composition: list[str]) -> Atoms:
    n_adsorbate = len(composition)
    padded_positions = np.vstack([slab.get_positions(), np.zeros((n_adsorbate, 3))])
    return Atoms(
        symbols=list(slab.get_chemical_symbols()) + composition,
        positions=padded_positions,
        cell=slab.cell,
        pbc=slab.pbc,
    )


def test_create_deposited_cluster_len_and_order() -> None:
    composition = ["Pt", "Pt"]
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=500,
    )
    slab = cfg.slab
    n_slab = len(slab)
    blmin = blmin_for_atoms(slab)
    rng = default_rng(12345)
    ads_sys = create_deposited_cluster(composition, slab, blmin, rng, cfg)
    assert ads_sys is not None
    assert len(ads_sys) == n_slab + len(composition)
    syms = ads_sys.get_chemical_symbols()
    assert syms[:n_slab] == list(slab.get_chemical_symbols())
    assert syms[n_slab:] == composition
    # Adsorbate atoms must lie above slab top within configured height band and bind validly.
    z_top_slab = slab_surface_extreme(slab, 2, upper=True)
    ads_z = ads_sys.get_positions()[n_slab:, 2]
    assert 1.0 - 1e-6 <= float(np.min(ads_z) - z_top_slab) <= 2.5 + 1e-6
    ok, msg = validate_supported_cluster_deposit(
        ads_sys, n_slab, surface_normal_axis=cfg.surface_normal_axis, use_mic=True
    )
    assert ok, msg


def test_place_cluster_above_slab_samples_the_configured_height_range() -> None:
    """Height is uniform on the covalent window intersected with the user band."""
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=3.0,
        max_placement_attempts=50,
    )
    pt_slab = cfg.slab
    r_pt = get_covalent_radius("Pt")
    covalent_sum = 2.0 * r_pt
    assert cfg.adsorption_height_min is not None
    assert cfg.adsorption_height_max is not None
    low_user = float(cfg.adsorption_height_min)
    steric_3d = BLMIN_RATIO_DEFAULT * covalent_sum
    high = min(cfg.adsorption_height_max, CONNECTIVITY_FACTOR * covalent_sum)
    slab_top = slab_surface_extreme(pt_slab, 2, upper=True)
    slab_pos = pt_slab.get_positions()
    cluster = Atoms(
        "Pt2", positions=[[0.0, 0.0, -1.2], [0.0, 0.0, 1.2]], cell=[20, 20, 20]
    )
    centered = cluster.get_positions() - cluster.get_positions().mean(axis=0)

    gaps: list[float] = []
    min_3d_dists: list[float] = []
    for seed in range(40):
        placed = _try_place_cluster_above_slab(
            cluster_positions=centered.copy(),
            slab=pt_slab,
            slab_top=slab_top,
            axis=2,
            rng=default_rng(seed),
            config=cfg,
            cluster_atomic_numbers=cluster.get_atomic_numbers(),
        )
        assert placed is not None
        gaps.append(float(np.min(placed[:, 2])) - slab_top)
        from scgo.utils.geometry_math import pairwise_distances

        d_mic = pairwise_distances(
            placed,
            slab_pos,
            cell=pt_slab.get_cell(),
            pbc=pt_slab.get_pbc(),
            use_mic=True,
        )
        min_3d_dists.append(float(np.min(d_mic)))

    assert min(gaps) >= low_user - 1e-9
    assert min(min_3d_dists) >= steric_3d - 1e-9
    assert max(gaps) <= high + 1e-9
    assert len({round(g, 4) for g in gaps}) >= 10
    assert max(gaps) - min(gaps) > 0.4


def test_create_ga_pairing_surface_requires_matching_template(
    pt_slab_small: Atoms,
) -> None:
    composition = ["Pt"]
    n_slab = len(pt_slab_small)
    wrong = Atoms(
        "Pt",
        positions=[[0, 0, 0]],
        cell=pt_slab_small.cell,
        pbc=pt_slab_small.pbc,
    )
    with pytest.raises(SCGOValidationError, match="surface GA"):
        create_ga_pairing(
            wrong,
            len(composition),
            default_rng(0),
            slab_atoms=pt_slab_small,
            system_type="surface_cluster",
        )

    tmpl = _build_surface_template(pt_slab_small, composition)
    pairing = create_ga_pairing(
        tmpl,
        len(composition),
        default_rng(0),
        slab_atoms=pt_slab_small,
        system_type="surface_cluster",
    )
    assert isinstance(pairing, FragmentThenStructuralPairing)
    assert isinstance(pairing.structural, CutAndSplicePairing)
    assert pairing.structural.exploratory_probability > 0.0
    assert len(pairing.structural.slab) == n_slab


def test_create_deposited_cluster_batch_threaded_is_seed_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    composition = ["Pt", "Pt"]
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=50,
    )
    pt_slab = cfg.slab
    blmin = blmin_for_atoms(pt_slab)

    def _fake_create_deposited_cluster(
        composition: list[str],
        slab: Atoms,
        blmin: dict,
        rng: np.random.Generator,
        config: SurfaceSystemConfig,
        previous_search_glob: str = "**/*.db",
        **kwargs: object,
    ) -> Atoms:
        _ = (composition, blmin, config, previous_search_glob, kwargs)
        marker = float(rng.integers(0, 1_000_000))
        out = slab.copy()
        out.info["task_marker"] = marker
        return out

    monkeypatch.setattr(
        "scgo.surface.deposition.create_deposited_cluster",
        _fake_create_deposited_cluster,
    )

    rng1 = default_rng(2026)
    rng2 = default_rng(2026)
    batch1 = create_deposited_cluster_batch(
        composition,
        pt_slab,
        blmin,
        n_structures=12,
        rng=rng1,
        config=cfg,
        n_jobs=4,
    )
    batch2 = create_deposited_cluster_batch(
        composition,
        pt_slab,
        blmin,
        n_structures=12,
        rng=rng2,
        config=cfg,
        n_jobs=4,
    )

    marks1 = [atoms.info["task_marker"] for atoms in batch1]
    marks2 = [atoms.info["task_marker"] for atoms in batch2]
    assert len(marks1) == 12
    assert len(set(marks1)) > 1
    assert marks1 == marks2


def test_create_deposited_cluster_batch_preserves_adsorbate_symbol_order_with_two_oh() -> (
    None
):
    composition = ["Pt", "Pt", "Pt", "Pt", "Pt", "O", "H", "O", "H"]
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=500,
    )
    pt_slab = cfg.slab
    n_slab = len(pt_slab)
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt"] * 5,
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    batch = create_deposited_cluster_batch(
        composition,
        pt_slab,
        blmin_for_atoms(pt_slab + Atoms(composition)),
        n_structures=4,
        rng=default_rng(2026),
        config=cfg,
        n_jobs=2,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=adsorbates_oh(n=2),
    )
    assert len(batch) == 4
    for atoms in batch:
        assert atoms.get_chemical_symbols()[n_slab:] == composition


def test_parallel_batch_updates_shared_site_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel workers receive a read-only snapshot; main thread updates counts."""
    composition = ["Pt"]
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=20,
    )
    pt_slab = cfg.slab
    blmin = blmin_for_atoms(pt_slab)
    site_counts = {"vertex": 0, "edge": 0, "facet": 0}
    call_count = {"n": 0}

    def _fake_create_deposited_cluster(*_args: Any, **kwargs: Any) -> Atoms:
        call_count["n"] += 1
        passed = kwargs.get("batch_site_counts")
        assert passed == {"vertex": 0, "edge": 0, "facet": 0}
        assert passed is not site_counts
        mobile = Atoms("Pt", positions=[[0, 0, 3.0]])
        combined = pt_slab + mobile
        set_tags(combined, adsorbate_site_type="vertex")
        return combined

    monkeypatch.setattr(
        deposition_module, "create_deposited_cluster", _fake_create_deposited_cluster
    )

    batch = create_deposited_cluster_batch(
        composition,
        pt_slab,
        blmin,
        n_structures=3,
        rng=default_rng(7),
        config=cfg,
        n_jobs=2,
        batch_site_counts=site_counts,
    )
    assert len(batch) == 3
    assert call_count["n"] == 3
    assert site_counts["vertex"] == 3


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_create_deposited_cluster_batch_bounds_outer_retries(
    monkeypatch: pytest.MonkeyPatch, n_jobs: int
) -> None:
    """Outer retries must stay bounded (no max_placement_attempts**2 blowup)."""
    composition = ["Pt"]
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=500,
    )
    pt_slab = cfg.slab
    blmin = blmin_for_atoms(pt_slab)
    calls = {"n": 0}

    def _always_fail(*_args: Any, **_kwargs: Any) -> None:
        calls["n"] += 1
        return None

    monkeypatch.setattr(deposition_module, "create_deposited_cluster", _always_fail)

    n_structures = 2
    expected_msg = r"Could only generate 0 of 2"
    with pytest.raises(SCGORuntimeError, match=expected_msg):
        create_deposited_cluster_batch(
            composition,
            pt_slab,
            blmin,
            n_structures=n_structures,
            rng=default_rng(0),
            config=cfg,
            n_jobs=n_jobs,
        )
    assert calls["n"] == n_structures * _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE


def test_connectivity_factor_propagates_to_ca_when_ca_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cluster_adsorbate_config is omitted, surface connectivity_factor propagates."""
    custom_cf = 1.45
    cfg = make_pt111_surface_config(
        max_placement_attempts=1,
        structure_connectivity_factor=custom_cf,
    )
    pt_slab = cfg.slab
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]])
    seen_cf: list[float] = []

    def _spy_place(
        _core: Any,
        _frags: Any,
        _rng: Any,
        ca_cfg: Any,
        **_kwargs: Any,
    ) -> None:
        seen_cf.append(float(ca_cfg.structure_connectivity_factor.global_factor))
        return None

    monkeypatch.setattr(deposition_module, "place_fragments_on_core", _spy_place)
    blmin = blmin_for_atoms(pt_slab + Atoms(["Pt", "Pt", "O", "H"]))
    assert (
        create_deposited_cluster(
            ["Pt", "Pt", "O", "H"],
            pt_slab,
            blmin,
            default_rng(0),
            cfg,
            adsorbate_definition=ads_def,
            adsorbate_fragment_template=[oh],
        )
        is None
    )
    assert seen_cf == [pytest.approx(custom_cf)]


def test_single_atom_defect_bias_has_positive_lateral_jitter() -> None:
    cfg = make_graphene_surface_config(
        nx=3, ny=3, monovacancy=True, defect_bias_probability=1.0
    )
    slab = cfg.slab
    vac = np.asarray(slab.info["vacancy_cartesian_angstrom"], dtype=float)
    slab_top = slab_surface_extreme(slab, 2, upper=True)
    placed = _try_place_cluster_above_slab(
        cluster_positions=np.zeros((1, 3), dtype=float),
        slab=slab,
        slab_top=slab_top,
        axis=2,
        rng=default_rng(11),
        config=cfg,
        cluster_atomic_numbers=np.array([78], dtype=int),
    )
    assert placed is not None
    lateral_offset = float(np.linalg.norm(placed[0, :2] - vac[:2]))
    assert lateral_offset == pytest.approx(0.2, abs=1e-9)


def test_unwrap_core_for_hull_sites_periodic_chain_wider_than_half_cell() -> None:
    # 4-atom open Pt chain (bond 2.2 Å, span 6.6 Å > L/2 = 5.0 Å) wrapped across x=0/10.
    raw_x = np.array([8.5, 0.7, 2.9, 5.1])
    chain = Atoms(
        "Pt4",
        positions=[[x, 5.0, 5.0] for x in raw_x],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    unwrapped = unwrap_core_for_hull_sites(chain)
    assert not any(unwrapped.pbc)
    pos = unwrapped.get_positions()
    dists = [float(np.linalg.norm(pos[i + 1] - pos[i])) for i in range(3)]
    assert all(d == pytest.approx(2.2, abs=1e-6) for d in dists)


def test_ray_cast_drop_interval_admits_hollow_h_on_au111() -> None:
    slab = fcc111("Au", size=(2, 2, 3), vacuum=10.0, orthogonal=True)
    slab.pbc = [True, True, False]
    cfg = SurfaceSystemConfig(slab=slab)
    slab_ctx = _build_slab_deposition_context(slab, axis=2, config=cfg)
    top_pos = slab.get_positions()[list(slab_ctx.top_idx)]
    # Pick centroid of 3 nearest top-layer Au atoms (a 3-fold hollow site).
    d0 = np.linalg.norm(top_pos - top_pos[0], axis=1)
    tri = top_pos[np.argsort(d0)[:3]]
    hollow_xy = tri[:, :2].mean(axis=0)
    slab_top = float(top_pos[:, 2].max())
    h_pos = np.array([[hollow_xy[0], hollow_xy[1], slab_top]])
    h_radii = np.array([get_covalent_radius("H")], dtype=float)

    dz_floor, dz_ceil = _ray_cast_drop_interval(
        h_pos, ["H"], h_radii, slab, slab_top, axis=2, slab_context=slab_ctx
    )
    assert dz_floor == pytest.approx(0.0, abs=1e-6)
    r_xy = float(np.linalg.norm(tri[0, :2] - hollow_xy))
    d_bond = (get_covalent_radius("Au") + get_covalent_radius("H")) * 1.2
    expected_ceil = float(np.sqrt(max(0.0, d_bond * d_bond - r_xy * r_xy)))
    assert dz_ceil == pytest.approx(expected_ceil, abs=1e-3)
    assert dz_ceil > 0.5


def test_adsorbate_only_physisorption_height_and_site_counts() -> None:
    """Physisorption heights above covalent ceiling succeed on vdW slabs and tally site counts."""
    slab = make_graphene_surface_config(nx=3, ny=3).slab
    cfg = SurfaceSystemConfig(
        slab=slab,
        name="graphene_phys",
        adsorption_height_min=2.8,
        adsorption_height_max=3.4,
        max_placement_attempts=60,
    )
    co = Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.13]])
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["C", "O"],
        adsorbate_fragment_lengths=[2],
        fragment_anchor_index=0,
    )
    counts: dict[str, int] = {}
    placed = create_deposited_cluster(
        ["C", "O"],
        slab,
        blmin_for_atoms(slab + co),
        default_rng(7),
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[co],
        batch_site_counts=counts,
        emit_diagnostics=False,
        verbosity=0,
    )
    assert placed is not None
    from tests.helpers import assert_deposition_height_in_bounds

    assert_deposition_height_in_bounds(placed, slab, 2.8, 3.4, n_slab=len(slab), axis=2)
    assert placed.get_distance(len(slab), len(slab) + 1, mic=True) == pytest.approx(
        1.13, abs=1e-4
    )
    assert sum(counts.values()) == 1


def test_n_doped_graphite_defect_bias_hits_dopant_near_100_percent() -> None:
    """N-doped graphite with defect_bias_probability=1.0 targets N dopant via excess weights."""
    cfg = make_n_doped_graphite_surface_config(
        slab_layers=2,
        slab_repeat_xy=3,
        n_dopants=1,
        seed=0,
        defect_bias_probability=1.0,
    )
    slab = cfg.slab
    n_idx = [i for i, s in enumerate(slab.get_chemical_symbols()) if s == "N"]
    assert len(n_idx) == 1
    n_pos = slab.get_positions()[n_idx[0]]
    slab_top = slab_surface_extreme(slab, 2, upper=True)
    slab_ctx = _build_slab_deposition_context(slab, axis=2, config=cfg)
    rng = default_rng(42)

    hits = 0
    trials = 25
    for _ in range(trials):
        placed = _try_place_cluster_above_slab(
            cluster_positions=np.zeros((1, 3), dtype=float),
            slab=slab,
            slab_top=slab_top,
            axis=2,
            rng=rng,
            config=cfg,
            cluster_atomic_numbers=np.array([78], dtype=int),
            slab_context=slab_ctx,
        )
        assert placed is not None
        delta, _ = find_mic(placed[0] - n_pos, slab.cell, slab.pbc)
        if float(np.linalg.norm(delta[:2])) < 0.5:
            hits += 1
    assert hits == trials


def test_ray_cast_drop_interval_respects_custom_stricter_blmin() -> None:
    """Custom stricter blmin raises dz_floor above the default 0.7 steric clearance."""
    cfg = make_pt111_surface_config()
    slab = cfg.slab
    slab_ctx = _build_slab_deposition_context(slab, axis=2, config=cfg)
    top_pos = slab.get_positions()[list(slab_ctx.top_idx)]
    slab_top = float(top_pos[:, 2].max())
    pt_xy = top_pos[0, :2]
    base_pos = np.array([[pt_xy[0], pt_xy[1], slab_top]])
    pt_radii = np.array([get_covalent_radius("Pt")], dtype=float)

    floor_default, _ = _ray_cast_drop_interval(
        base_pos, ["Pt"], pt_radii, slab, slab_top, axis=2, slab_context=slab_ctx
    )
    strict_blmin = {(78, 78): 2.55}
    floor_strict, _ = _ray_cast_drop_interval(
        base_pos,
        ["Pt"],
        pt_radii,
        slab,
        slab_top,
        axis=2,
        slab_context=slab_ctx,
        blmin=strict_blmin,
    )
    assert floor_strict >= 2.55 - 1e-9
    assert floor_strict > floor_default + 0.4


def test_surface_system_config_rejects_invalid_init_mode() -> None:
    """SurfaceSystemConfig validates init_mode against supported initialization modes."""
    with pytest.raises(SCGOValidationError, match="init_mode"):
        make_pt111_surface_config(init_mode="not_a_mode")


def test_place_adsorbates_primary_cell_shift_exposed_sites_and_seeded_batch() -> None:
    """Cover #55 primary-cell COM shift after unwrap and #118 exposed_deposited_core_sites / run_core_seeded_fragment_batch."""
    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.cluster_adsorbate.hierarchical import run_core_seeded_fragment_batch
    from scgo.cluster_adsorbate.sites import exposed_deposited_core_sites
    from scgo.surface.deposition import (
        _build_slab_deposition_context,
        _place_adsorbates_on_deposited_core,
    )

    cfg = make_pt111_surface_config(size=(4, 4, 3), vacuum=12.0)
    slab = cfg.slab
    cell = slab.get_cell()
    slab_top = float(slab.get_positions()[:, 2].max())

    # Build a valid Pt4 tetrahedron (2.7 A edges) straddling x=0/1 so unwrapping
    # from atom 0 places its unwrapped COM past frac_x >= 1.0 (one lattice shift out).
    z_base = slab_top + 2.5
    a_vec = cell.array[0]
    b_vec = cell.array[1]
    base_origin = 0.92 * a_vec + 0.45 * b_vec
    tet_offsets = np.array(
        [
            [0.0, 0.0, z_base],
            [2.7, 0.0, z_base],
            [1.35, 2.338, z_base],
            [1.35, 0.779, z_base + 2.205],
        ]
    )
    cart_pts = base_origin + tet_offsets
    cart_pts[:, 2] = tet_offsets[:, 2]
    core_split = Atoms("Pt4", positions=cart_pts, cell=cell, pbc=slab.get_pbc())
    core_split.wrap(pbc=[True, True, False])

    # #118: exposed_deposited_core_sites returns upward-facing site candidates.
    sites = exposed_deposited_core_sites(core_split, axis=2)
    all_sites = [s for lst in sites.values() for s in lst]
    assert len(all_sites) > 0
    assert all(float(s.normal[2]) > 0.0 for s in all_sites)

    # #55: _place_adsorbates_on_deposited_core shifts mobile COM back into [0, 1) on periodic axes.
    from scgo.system_types.connectivity_factor import normalize_connectivity_factor

    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]])
    slab_ctx = _build_slab_deposition_context(slab, axis=2, config=cfg)
    combined = _place_adsorbates_on_deposited_core(
        core_split,
        slab,
        [oh],
        0,
        (0, 1),
        {},
        np.random.default_rng(11),
        cfg,
        ClusterAdsorbateConfig(),
        normalize_connectivity_factor(1.35),
        [2],
        None,
        max_attempts=16,
        slab_context=slab_ctx,
        slab_stacking_cutoff_a=None,
    )
    assert combined is not None
    mobile = combined[len(slab) :]
    com_scaled = cell.scaled_positions(mobile.get_center_of_mass().reshape(1, 3))[0]
    assert 0.0 <= float(com_scaled[0]) < 1.0
    assert 0.0 <= float(com_scaled[1]) < 1.0

    # #118: run_core_seeded_fragment_batch covers both fixed_core and fresh-core retry paths.
    fixed_out = run_core_seeded_fragment_batch(
        n_structures=2,
        rng=np.random.default_rng(0),
        fixed_core=core_split,
        sites_per_core=1,
        build_initial_cores=lambda _n: [],
        place_on_core=lambda core, _rng, _sc, _rec: core.copy(),
        build_fresh_core=lambda _i, _rng: None,
        max_extra_cores=0,
        n_jobs=1,
    )
    assert len(fixed_out) == 2

    calls = {"n": 0}

    def _flaky_place(core: Atoms, _rng, _sc, _rec) -> Atoms | None:
        calls["n"] += 1
        return None if calls["n"] == 1 else core.copy()

    retry_out = run_core_seeded_fragment_batch(
        n_structures=2,
        rng=np.random.default_rng(1),
        fixed_core=None,
        sites_per_core=1,
        build_initial_cores=lambda n: [core_split.copy() for _ in range(n)],
        place_on_core=_flaky_place,
        build_fresh_core=lambda _i, _rng: core_split.copy(),
        max_extra_cores=2,
        n_jobs=1,
    )
    assert len(retry_out) == 2
    assert calls["n"] == 3


def test_deposition_attempts_cap_terrace_dopant_remap_and_vacuum_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Attempt cap/clamp warning, stepped terrace exposure, dopant remap, N-doped weights, and vacuum warning."""
    import logging

    from ase.build import fcc111

    from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.surface.deposition import (
        _bounded_outer_trials,
        _build_slab_deposition_context,
        _resolve_deposition_ca_and_cf,
    )
    from scgo.surface.layers import slab_exposed_top_layer_indices
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.surface.presets import make_n_doped_graphite_surface_config

    slab = Atoms(
        "Pt4",
        positions=[[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0], [2.7, 2.7, 0]],
        cell=[5.4, 5.4, 15.0],
        pbc=(True, True, False),
    )
    ca, _ = _resolve_deposition_ca_and_cf(
        SurfaceSystemConfig(slab=slab, max_placement_attempts=350), None
    )
    assert ca.max_placement_attempts == ClusterAdsorbateConfig().max_placement_attempts
    ca_small, _ = _resolve_deposition_ca_and_cf(
        SurfaceSystemConfig(slab=slab, max_placement_attempts=25), None
    )
    assert ca_small.max_placement_attempts == 25
    with caplog.at_level(logging.WARNING, logger="scgo.surface.deposition"):
        assert _bounded_outer_trials(350, 32, "test-clamp") == 32
    assert any("Clamped test-clamp" in rec.message for rec in caplog.records)

    # Partial upper terrace triggers unoccluded-atom exposure.
    slab_full = fcc111("Pt", size=(4, 4, 3), vacuum=8.0, orthogonal=True)
    z_max = float(slab_full.positions[:, 2].max())
    x_mid = float(np.median(slab_full.positions[:, 0]))
    terrace = slab_full.copy()
    del terrace[
        [
            i
            for i, pos in enumerate(slab_full.positions)
            if pos[2] > z_max - 0.3 and pos[0] < x_mid
        ]
    ]
    exposed = slab_exposed_top_layer_indices(terrace, axis=2)
    assert len(exposed) > int(
        np.sum(terrace.positions[:, 2] > terrace.positions[:, 2].max() - 0.3)
    )

    # Reorder remaps dopant_atom_indices; high-coverage N-doped graphite biases weights.
    nd_cfg = make_n_doped_graphite_surface_config(
        slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
    )
    reordered_cfg, _ = prepare_slab_search_surface_config(nd_cfg)
    dop_idxs = reordered_cfg.slab.info.get("dopant_atom_indices")
    assert dop_idxs is not None
    syms = reordered_cfg.slab.get_chemical_symbols()
    assert all(syms[int(i)] == "N" for i in dop_idxs)

    cfg_nd4 = make_n_doped_graphite_surface_config(
        slab_layers=2, slab_repeat_xy=2, n_dopants=4, seed=0
    )
    ctx_nd = _build_slab_deposition_context(cfg_nd4.slab, axis=2, config=cfg_nd4)
    assert np.max(ctx_nd.defect_weights) > np.min(ctx_nd.defect_weights)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="scgo.surface.config"):
        SurfaceSystemConfig(
            slab=fcc111("Pt", size=(2, 2, 2), vacuum=4.0, orthogonal=True)
        )
    assert any("per-side vacuum" in r.getMessage() for r in caplog.records)
