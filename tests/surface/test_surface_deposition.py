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
from scgo.ase_ga_patches.cutandsplicepairing import DualCutAndSplicePairing
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import set_tags
from scgo.surface import deposition as deposition_module
from scgo.surface.config import SurfaceSystemConfig, adsorption_energy
from scgo.surface.deposition import (
    _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE,
    _build_slab_deposition_context,
    _ray_cast_drop_interval,
    _try_place_cluster_above_slab,
    create_deposited_cluster,
    create_deposited_cluster_batch,
    slab_surface_extreme,
    unwrap_core_for_hull_sites,
)
from scgo.surface.presets import (
    make_graphene_surface_config,
    make_n_doped_graphite_surface_config,
)
from scgo.surface.validation import validate_supported_cluster_deposit
from scgo.symmetry.operators import FragmentThenStructuralPairing
from scgo.system_types import AdsorbateDefinition
from tests.helpers import blmin_for_atoms, make_pt111_surface_config


def _build_surface_template(slab: Atoms, composition: list[str]) -> Atoms:
    n_adsorbate = len(composition)
    padded_positions = np.vstack([slab.get_positions(), np.zeros((n_adsorbate, 3))])
    return Atoms(
        symbols=list(slab.get_chemical_symbols()) + composition,
        positions=padded_positions,
        cell=slab.cell,
        pbc=slab.pbc,
    )


def test_slab_surface_extreme(pt_slab_small: Atoms) -> None:
    zmax = slab_surface_extreme(pt_slab_small, 2, upper=True)
    assert zmax == pytest.approx(np.max(pt_slab_small.get_positions()[:, 2]))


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
        diffs = placed[:, None, :] - slab_pos[None, :, :]
        min_3d_dists.append(float(np.min(np.linalg.norm(diffs, axis=-1))))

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
    assert isinstance(pairing.structural, DualCutAndSplicePairing)
    assert len(pairing.structural.primary.slab) == n_slab
    assert len(pairing.structural.exploratory.slab) == n_slab


def test_adsorption_energy_sign() -> None:
    e = adsorption_energy(-10.0, -5.0, -4.0)
    assert e == pytest.approx(-1.0)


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
    assert marks1 == marks2


def _two_oh_setup() -> tuple[
    list[str], Atoms, dict, SurfaceSystemConfig, AdsorbateDefinition, list[Atoms]
]:
    composition = ["Pt", "Pt", "Pt", "Pt", "Pt", "O", "H", "O", "H"]
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=500,
    )
    slab = cfg.slab
    blmin = blmin_for_atoms(slab + Atoms(composition))
    adsorbate_definition = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    oh1 = Atoms(
        symbols=["O", "H"],
        positions=[[0, 0, 0], [1.0, 0, 0]],
        cell=[10, 10, 10],
        pbc=False,
    )
    oh2 = Atoms(
        symbols=["O", "H"],
        positions=[[0, 1.0, 0], [1.0, 1.0, 0]],
        cell=[10, 10, 10],
        pbc=False,
    )
    return composition, slab, blmin, cfg, adsorbate_definition, [oh1, oh2]


def test_create_deposited_cluster_preserves_adsorbate_symbol_order_with_two_oh() -> (
    None
):
    composition, pt_slab, blmin, cfg, ads_def, templates = _two_oh_setup()
    n_slab = len(pt_slab)
    ads_sys = create_deposited_cluster(
        composition,
        pt_slab,
        blmin,
        default_rng(2026),
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=templates,
    )
    assert ads_sys is not None
    assert ads_sys.get_chemical_symbols()[n_slab:] == composition


def test_create_deposited_cluster_batch_preserves_adsorbate_symbol_order_with_two_oh() -> (
    None
):
    composition, pt_slab, blmin, cfg, ads_def, templates = _two_oh_setup()
    n_slab = len(pt_slab)
    batch = create_deposited_cluster_batch(
        composition,
        pt_slab,
        blmin,
        n_structures=5,
        rng=default_rng(2026),
        config=cfg,
        n_jobs=2,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=templates,
    )
    assert len(batch) == 5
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
    assert dz_floor <= dz_ceil
    assert dz_floor >= 0.0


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
    assert (
        float(
            placed.positions[len(slab), 2] - slab_surface_extreme(slab, 2, upper=True)
        )
        >= 2.75
    )
    assert sum(counts.values()) == 1


def test_multi_fragment_co_n2_skips_intra_fragment_self_clash() -> None:
    """Short intra-fragment triple bonds (CO/N2) are exempted from mobile self-clash."""
    cfg = make_pt111_surface_config(max_placement_attempts=60)
    pt_slab = cfg.slab
    n2 = Atoms("N2", positions=[[0, 0, 0], [0, 0, 1.10]])
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["N"] * 4,
        adsorbate_fragment_lengths=[2, 2],
        fragment_anchor_index=0,
    )
    blmin = blmin_for_atoms(pt_slab + n2, ratio=0.90)
    placed = create_deposited_cluster(
        ["N"] * 4,
        pt_slab,
        blmin,
        default_rng(13),
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[n2, n2.copy()],
        emit_diagnostics=False,
        verbosity=0,
    )
    assert placed is not None and len(placed) == len(pt_slab) + 4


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
