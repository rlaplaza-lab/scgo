"""Hierarchical (core + fragment) surface deposition, site diversity, and validation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from numpy.random import Generator, default_rng

from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.exceptions import SCGOValidationError
from scgo.initialization import create_initial_cluster
from scgo.metadata.atoms import get_tag
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import (
    create_deposited_cluster,
    create_deposited_cluster_batch,
)
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import (
    build_graphite_slab,
    make_n_doped_graphite_surface_config,
)
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    validate_structure_for_system_type,
)
from scgo.utils.combine_atoms import slab_surface_extreme
from tests.helpers import (
    assert_supported_cluster_binding,
    blmin_for_atoms,
    make_pt111_surface_config,
    oh_template,
    write_minima_db,
)

_SITE_COUNTER_KEYS = ("vertex", "edge", "facet", "directional_fallback")
_HULL_SITE_KEYS = {"vertex", "edge", "facet"}


def _small_slab() -> SurfaceSystemConfig:
    return make_pt111_surface_config(
        adsorption_height_min=1.5,
        adsorption_height_max=3.0,
        fix_all_slab_atoms=True,
        max_placement_attempts=400,
    )


def test_hierarchical_deposition_ordering_and_slab_prefix(rng: Generator) -> None:
    cfg = _small_slab()
    slab = cfg.slab
    n_slab = len(slab)
    mobile = ["Pt", "Pt", "Pt", "O", "H", "O", "H"]
    ads_def = AdsorbateDefinition(
        adsorbate_symbols=["O", "H", "O", "H"],
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_fragment_lengths=[2, 2],
    )
    blmin = blmin_for_atoms(slab + Atoms(mobile))
    oh = oh_template()
    out = create_deposited_cluster(
        mobile,
        slab,
        blmin,
        rng,
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh, oh.copy()],
    )
    assert out is not None
    sym = out.get_chemical_symbols()
    assert sym[:n_slab] == list(slab.get_chemical_symbols())
    assert sym[n_slab:] == mobile
    assert_supported_cluster_binding(
        out,
        cfg,
        n_core_mobile=len(ads_def.core_symbols),
    )


def test_surface_deposition_accepts_empty_core_symbols(rng: Generator) -> None:
    cfg = _small_slab()
    slab = cfg.slab
    n_slab = len(slab)
    mobile = ["O", "H", "O", "H"]
    ads_def = AdsorbateDefinition(
        adsorbate_symbols=["O", "H", "O", "H"],
        core_symbols=[],
        adsorbate_fragment_lengths=[2, 2],
    )
    blmin = blmin_for_atoms(slab + Atoms(mobile))
    oh = oh_template()
    out = create_deposited_cluster(
        mobile,
        slab,
        blmin,
        rng,
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh, oh.copy()],
    )
    assert out is not None
    sym = out.get_chemical_symbols()
    assert sym[:n_slab] == list(slab.get_chemical_symbols())
    assert sym[n_slab:] == mobile
    assert out.get_distance(n_slab, n_slab + 1, mic=True) == pytest.approx(
        oh.get_distance(0, 1), abs=1e-4
    )
    assert out.get_distance(n_slab + 2, n_slab + 3, mic=True) == pytest.approx(
        oh.get_distance(0, 1), abs=1e-4
    )
    assert_supported_cluster_binding(
        out,
        cfg,
        n_core_mobile=0,
        adsorbate_fragment_lengths=ads_def.adsorbate_fragment_lengths,
        allow_cluster_fragmentation=True,
    )


def test_empty_core_forwards_surface_heights_unless_ca_overrides(
    rng: Generator,
) -> None:
    """Empty-core deposition forwards config heights and lets explicit CA override."""
    slab = build_graphite_slab(layers=2, repeat_xy=2)
    z_top = slab_surface_extreme(slab, 2, upper=True)
    ads_def = AdsorbateDefinition(adsorbate_symbols=["O", "H"], core_symbols=[])
    oh = oh_template()
    blmin = blmin_for_atoms(slab + oh)

    cfg = SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=1.35,
        adsorption_height_max=1.50,
        max_placement_attempts=100,
    )
    for _ in range(5):
        out = create_deposited_cluster(
            ["O", "H"],
            slab,
            blmin,
            rng,
            cfg,
            adsorbate_definition=ads_def,
            adsorbate_fragment_template=[oh],
        )
        assert out is not None
        dz = float(out.get_positions()[len(slab), 2] - z_top)
        assert 1.35 - 1e-6 <= dz <= 1.50 + 1e-6

    ca_override = ClusterAdsorbateConfig(height_min=1.60, height_max=1.68)
    for _ in range(5):
        out = create_deposited_cluster(
            ["O", "H"],
            slab,
            blmin,
            rng,
            cfg,
            adsorbate_definition=ads_def,
            adsorbate_fragment_template=[oh],
            cluster_adsorbate_config=ca_override,
        )
        assert out is not None
        dz = float(out.get_positions()[len(slab), 2] - z_top)
        assert 1.60 - 1e-6 <= dz <= 1.68 + 1e-6


def test_surface_deposition_empty_core_on_graphite(rng: Generator) -> None:
    """Planar graphite top layers need planar site fallback (no 3D hull)."""
    cfg = make_n_doped_graphite_surface_config(
        slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=7
    )
    cfg, _part = prepare_slab_search_surface_config(cfg)
    cfg = SurfaceSystemConfig(
        slab=cfg.slab,
        name=cfg.name,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        max_placement_attempts=40,
    )
    ads_def = AdsorbateDefinition(
        adsorbate_symbols=["O", "H"],
        core_symbols=[],
        adsorbate_fragment_lengths=[2],
    )
    oh = oh_template()
    blmin = blmin_for_atoms(cfg.slab + oh)
    out = create_deposited_cluster(
        ["O", "H"],
        cfg.slab,
        blmin,
        rng,
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh],
    )
    assert out is not None
    n_slab = len(cfg.slab)
    assert len(out) == n_slab + 2
    assert out.get_chemical_symbols()[-2:] == ["O", "H"]
    assert out.get_distance(n_slab, n_slab + 1, mic=True) == pytest.approx(
        oh.get_distance(0, 1), abs=1e-4
    )
    assert_supported_cluster_binding(
        out,
        cfg,
        n_core_mobile=0,
        adsorbate_fragment_lengths=ads_def.adsorbate_fragment_lengths,
        allow_cluster_fragmentation=True,
    )


def test_create_deposited_cluster_core_bearing_one_build_per_outer_attempt(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """Deposit-core-first builds the bare metal core once and retries slab poses."""
    from scgo.initialization import create_initial_cluster as real_create_cluster

    cfg = make_pt111_surface_config(
        fix_all_slab_atoms=True,
        max_placement_attempts=5,
    )
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    tmpl = oh_template()
    blmin = blmin_for_atoms(cfg.slab + tmpl)
    core_builds: list[int] = []
    frag_calls: list[int] = []

    def _spy_core(*args: Any, **kwargs: Any) -> Atoms:
        core_builds.append(1)
        return real_create_cluster(*args, **kwargs)

    def _spy_frag(*_a: Any, **_kw: Any) -> None:
        frag_calls.append(1)

    monkeypatch.setattr("scgo.surface.deposition.create_initial_cluster", _spy_core)
    monkeypatch.setattr(
        "scgo.surface.deposition.place_fragments_on_core",
        _spy_frag,
    )
    assert (
        create_deposited_cluster(
            ["Pt", "Pt", "O", "H"],
            cfg.slab,
            blmin,
            rng,
            cfg,
            adsorbate_definition=ads_def,
            adsorbate_fragment_template=[tmpl],
        )
        is None
    )
    assert len(core_builds) == 1
    assert 1 <= len(frag_calls) <= cfg.max_placement_attempts


def test_surface_deposition_reuses_exact_prior_minimum(
    rng: Generator, tmp_path: Path
) -> None:
    """A prior same-composition gas-phase minimum is reused above the slab.

    The reused seed must not leak the source ``final_unique_minimum`` tag into
    the new combined slab structure.
    """
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.5,
        adsorption_height_max=3.0,
        fix_all_slab_atoms=True,
        max_placement_attempts=200,
        init_mode="smart",
    )
    slab = cfg.slab
    n_slab = len(slab)
    mobile = ["Pt"] * 5

    pt5 = create_initial_cluster(mobile, mode="random_spherical", rng=rng)
    db_path = tmp_path / "Pt5_searches" / "run_001" / "cluster.db"
    write_minima_db(db_path, [(pt5, 15.0, {"gaid": 1})])
    glob = str(tmp_path / "**" / "*.db")

    blmin = blmin_for_atoms(slab)
    out = create_deposited_cluster(
        mobile,
        slab,
        blmin,
        rng,
        cfg,
        previous_search_glob=glob,
        allocation=("exact", None),
    )
    assert out is not None
    sym = out.get_chemical_symbols()
    assert sym[:n_slab] == list(slab.get_chemical_symbols())
    assert sym[n_slab:] == mobile
    assert get_tag(out, "final_unique_minimum") is None
    # Verify the deposited cluster actually reuses pt5's geometry (rigid translation/rotation).
    import numpy as np
    from scipy.spatial.distance import pdist

    assert np.allclose(
        np.sort(pdist(out.get_positions()[n_slab:])),
        np.sort(pdist(pt5.get_positions())),
        atol=1e-6,
    )


def test_adsorbate_only_explicit_anchor_and_omitted_bond_axis_preserved(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """AdsorbateDefinition anchor_index=1 with bond_axis=None propagates cleanly."""
    cfg = _small_slab()
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        fragment_anchor_index=1,
        fragment_bond_axis=None,
    )
    seen_anchors: list[int] = []
    seen_axes: list[tuple[int, int] | None] = []
    from scgo.cluster_adsorbate import placement as placement_mod

    real_place = placement_mod.place_fragments_on_core

    def _spy_place(*args: Any, **kwargs: Any) -> Any:
        seen_anchors.append(int(kwargs["anchor_index"]))
        seen_axes.append(kwargs["bond_axis"])
        return real_place(*args, **kwargs)

    monkeypatch.setattr("scgo.surface.deposition.place_fragments_on_core", _spy_place)
    oh = oh_template()
    out = create_deposited_cluster(
        ["O", "H"],
        cfg.slab,
        blmin_for_atoms(cfg.slab + oh),
        rng,
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh],
        emit_diagnostics=False,
        verbosity=0,
    )
    assert out is not None
    assert seen_anchors and all(a == 1 for a in seen_anchors)
    assert all(ax is None for ax in seen_axes)


def _deposit_batch_with_counters(
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition,
    *,
    n_structures: int,
    seed: int,
) -> tuple[list[Atoms], dict[str, int]]:
    cfg = make_pt111_surface_config(
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=200,
    )
    slab = cfg.slab
    counts = dict.fromkeys(_SITE_COUNTER_KEYS, 0)
    batch = create_deposited_cluster_batch(
        composition,
        slab,
        blmin_for_atoms(slab + Atoms(composition)),
        n_structures,
        default_rng(seed),
        cfg,
        adsorbate_definition=adsorbate_definition,
        adsorbate_fragment_template=[oh_template()],
        batch_site_counts=counts,
        n_jobs=1,
    )
    return batch, counts


@pytest.mark.parametrize(
    ("composition", "core_symbols", "seed"),
    [
        (["Pt", "Pt", "Pt", "Pt", "O", "H"], ["Pt", "Pt", "Pt", "Pt"], 3),
        (["O", "H"], [], 5),
    ],
)
def test_deposited_batch_stamps_site_type(
    composition: list[str], core_symbols: list[str], seed: int
) -> None:
    """Both cluster-seed and adsorbate-only slab deposition must stamp site metadata."""
    ads_def = AdsorbateDefinition(
        core_symbols=core_symbols,
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    batch, counts = _deposit_batch_with_counters(
        composition, ads_def, n_structures=4, seed=seed
    )
    assert len(batch) == 4
    observed: list[str] = []
    for atoms in batch:
        site_type = get_tag(atoms, "adsorbate_site_type")
        assert site_type in _HULL_SITE_KEYS
        assert get_tag(atoms, "adsorbate_site_types_json") == [site_type]
        observed.append(site_type)
    assert len(set(observed)) >= 2
    assert {k: v for k, v in counts.items() if v > 0} == dict(Counter(observed))
    assert sum(counts.values()) == len(batch)


@pytest.mark.parametrize("n_frags", [1, 2])
def test_rigid_triple_bonded_n2_succeeds_at_high_min_distance_factor(
    n_frags: int,
) -> None:
    """Rigid N2 (1.10 A < 0.90 * 1.42 A) succeeds and passes minimum gate at 0.90."""
    cfg = make_pt111_surface_config(size=(3, 4, 2), max_placement_attempts=80)
    slab = cfg.slab
    n2 = Atoms("N2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.10]], pbc=False)
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["N"] * (2 * n_frags),
        adsorbate_fragment_lengths=[2] * n_frags,
        fragment_anchor_index=0,
        fragment_bond_axis=[0, 1],
    )
    ca_cfg = ClusterAdsorbateConfig(
        blmin_ratio=0.90, structure_min_distance_factor=0.90
    )
    blmin = blmin_for_atoms(slab + n2, ratio=0.90)
    out = create_deposited_cluster(
        ads_def.adsorbate_symbols,
        slab,
        blmin,
        default_rng(7 + n_frags),
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[n2.copy() for _ in range(n_frags)],
        cluster_adsorbate_config=ca_cfg,
        emit_diagnostics=False,
        verbosity=0,
    )
    assert out is not None and len(out) == len(slab) + 2 * n_frags
    for k in range(n_frags):
        assert out.get_distance(
            len(slab) + 2 * k, len(slab) + 2 * k + 1, mic=True
        ) == pytest.approx(1.10, abs=1e-6)
    validate_structure_for_system_type(
        out,
        system_type="surface_cluster_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads_def,
        validation=StructureValidationPolicy(cluster_adsorbate_config=ca_cfg),
    )


def test_deposited_batch_validates_fixed_core_upfront_and_reuses_sites() -> None:
    """fixed_deposited_core symbol mismatch raises SCGOValidationError upfront; sites_per_core=2 works."""
    cfg = _small_slab()
    slab = cfg.slab
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    oh = oh_template()
    blmin = blmin_for_atoms(slab + Atoms(["Pt", "Pt", "O", "H"]))

    bad_core = Atoms("Au2", positions=[[0, 0, 0], [2.5, 0, 0]])
    with pytest.raises(SCGOValidationError, match="fixed_deposited_core"):
        create_deposited_cluster_batch(
            ["Pt", "Pt", "O", "H"],
            slab,
            blmin,
            n_structures=2,
            rng=default_rng(0),
            config=cfg,
            n_jobs=2,
            adsorbate_definition=ads_def,
            adsorbate_fragment_template=[oh],
            fixed_deposited_core=bad_core,
        )

    batch = create_deposited_cluster_batch(
        ["Pt", "Pt", "O", "H"],
        slab,
        blmin,
        n_structures=2,
        rng=default_rng(11),
        config=cfg,
        n_jobs=1,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh],
        sites_per_core=2,
        verbosity=0,
    )
    assert len(batch) == 2
    assert all(len(a) == len(slab) + 4 for a in batch)


def test_seeded_deposition_batch_forwards_resolved_ca_to_core_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_seeded_deposition_batch forwards env.resolved_ca to initial and fresh core builders."""
    from scgo.surface import deposition as dep_mod

    cfg = _small_slab()
    slab = cfg.slab
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    oh = oh_template()
    blmin = blmin_for_atoms(slab + Atoms(["Pt", "Pt", "O", "H"]))
    custom_ca = ClusterAdsorbateConfig(
        structure_min_distance_factor=0.62,
        blmin_ratio=0.62,
    )

    seen_ca: list[ClusterAdsorbateConfig | None] = []
    real_create = dep_mod.create_deposited_cluster

    def _spy_create(*args: Any, **kwargs: Any) -> Atoms | None:
        seen_ca.append(kwargs.get("cluster_adsorbate_config"))
        return real_create(*args, **kwargs)

    monkeypatch.setattr(dep_mod, "create_deposited_cluster", _spy_create)

    # Force one core placement failure so _build_fresh_core is also exercised.
    place_calls = {"n": 0}
    real_place = dep_mod._place_adsorbates_on_deposited_core

    def _flaky_place(*args: Any, **kwargs: Any) -> Atoms | None:
        place_calls["n"] += 1
        if place_calls["n"] <= 6:
            return None
        return real_place(*args, **kwargs)

    monkeypatch.setattr(dep_mod, "_place_adsorbates_on_deposited_core", _flaky_place)

    batch = create_deposited_cluster_batch(
        ["Pt", "Pt", "O", "H"],
        slab,
        blmin,
        n_structures=2,
        rng=default_rng(17),
        config=cfg,
        n_jobs=1,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[oh],
        cluster_adsorbate_config=custom_ca,
        sites_per_core=2,
        verbosity=0,
    )
    assert len(batch) == 2
    assert len(seen_ca) >= 2
    assert all(
        ca is not None and ca.structure_min_distance_factor == pytest.approx(0.62)
        for ca in seen_ca
    )
