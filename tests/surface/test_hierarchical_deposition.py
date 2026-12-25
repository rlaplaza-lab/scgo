"""Hierarchical (core + fragment) surface deposition, site diversity, and validation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.build import fcc111
from ase.data import atomic_numbers
from ase.db import connect
from numpy.random import Generator, default_rng

from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.initialization import create_initial_cluster
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.metadata.atoms import get_tag, set_tags
from scgo.metadata.db_stamp import stamp_db
from scgo.surface.config import SurfaceSystemConfig, describe_surface_config
from scgo.surface.deposition import (
    _build_adsorbate_fragments_on_slab,
    create_deposited_cluster,
    create_deposited_cluster_batch,
    slab_surface_extreme,
)
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import (
    build_graphite_slab,
    make_n_doped_graphite_surface_config,
)
from scgo.system_types import AdsorbateDefinition
from tests.helpers import (
    assert_supported_cluster_binding,
    build_pt111_slab,
    oh_template,
)

_SITE_COUNTER_KEYS = ("vertex", "edge", "facet", "directional_fallback")
_HULL_SITE_KEYS = {"vertex", "edge", "facet"}


def _small_slab() -> SurfaceSystemConfig:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, True]
    return SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=1.5,
        adsorption_height_max=3.0,
        fix_all_slab_atoms=True,
        max_placement_attempts=400,
    )


def _blmin_with_zs(slab: Atoms, extra_zs: set[int]) -> dict[tuple[int, int], float]:
    return build_blmin_from_zs(
        list({int(z) for z in slab.numbers} | extra_zs),
        ratio=0.7,
    )


def test_describe_surface_config_smoke() -> None:
    cfg = _small_slab()
    s = describe_surface_config(cfg)
    assert "adsorption_height" in s
    assert "n_slab=" in s
    assert "structure_connectivity_factor=" in s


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
    blmin = _blmin_with_zs(slab, {78, 8, 1})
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
    blmin = _blmin_with_zs(slab, {8, 1})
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


def test_empty_core_forwards_surface_heights_unless_ca_overrides(
    rng: Generator,
) -> None:
    """Empty-core deposition forwards config heights and lets explicit CA override."""
    slab = build_graphite_slab(layers=2, repeat_xy=2)
    z_top = slab_surface_extreme(slab, 2, upper=True)
    ads_def = AdsorbateDefinition(adsorbate_symbols=["O", "H"], core_symbols=[])
    blmin = _blmin_with_zs(slab, {8, 1})
    oh = oh_template()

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
    blmin = _blmin_with_zs(cfg.slab, {8, 1})
    oh = oh_template()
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
    assert len(out) == len(cfg.slab) + 2
    assert out.get_chemical_symbols()[-2:] == ["O", "H"]


def test_create_deposited_cluster_core_bearing_one_build_per_outer_attempt(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """Deposit-core-first builds the bare metal core once and retries slab poses."""
    from scgo.initialization import create_initial_cluster as real_create_cluster

    cfg = SurfaceSystemConfig(
        slab=_small_slab().slab,
        fix_all_slab_atoms=True,
        max_placement_attempts=5,
    )
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    tmpl = oh_template()
    blmin = _blmin_with_zs(cfg.slab, {78, 8, 1})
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
    assert len(frag_calls) <= cfg.max_placement_attempts * 2


def test_surface_deposition_reuses_exact_prior_minimum(
    rng: Generator, tmp_path: Path
) -> None:
    """A prior same-composition gas-phase minimum is reused above the slab.

    The reused seed must not leak the source ``final_unique_minimum`` tag into
    the new combined slab structure.
    """
    cfg = _small_slab()
    slab = cfg.slab
    n_slab = len(slab)
    mobile = ["Pt"] * 5

    pt5 = create_initial_cluster(mobile, mode="random_spherical", rng=rng)
    db_path = tmp_path / "Pt5_searches" / "run_001" / "cluster.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    set_tags(pt5, final_unique_minimum=True, raw_score=-15.0)
    with connect(db_path) as dbobj:
        dbobj.write(
            pt5,
            relaxed=True,
            gaid=1,
            key_value_pairs={"raw_score": -15.0, "final_unique_minimum": True},
        )
    stamp_db(db_path)
    glob = str(tmp_path / "**" / "*.db")

    blmin = build_blmin_from_zs(slab.numbers, ratio=0.7)
    cfg = SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=1.5,
        adsorption_height_max=3.0,
        fix_all_slab_atoms=True,
        max_placement_attempts=200,
        init_mode="smart",
    )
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


def test_build_adsorbate_fragments_on_slab_explicit_none_bond_axis_preserves_anchor(
    monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """Explicit bond_axis=None must neither re-resolve metadata nor overwrite anchor."""
    cfg = _small_slab()
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        fragment_anchor_index=0,
        fragment_bond_axis=[0, 1],
    )
    seen_anchors: list[int] = []
    seen_axes: list[tuple[int, int] | None] = []

    def _boom(_ads_def: Any) -> Any:
        raise AssertionError("resolve_fragment_anchor_and_bond_axis should not run")

    monkeypatch.setattr(
        "scgo.surface.deposition.resolve_fragment_anchor_and_bond_axis", _boom
    )

    from scgo.cluster_adsorbate import placement as placement_mod

    real_place = placement_mod.place_fragments_on_core

    def _spy_place(*args: Any, **kwargs: Any) -> Any:
        seen_anchors.append(int(kwargs["anchor_index"]))
        seen_axes.append(kwargs["bond_axis"])
        return real_place(*args, **kwargs)

    monkeypatch.setattr("scgo.surface.deposition.place_fragments_on_core", _spy_place)
    out = _build_adsorbate_fragments_on_slab(
        cfg.slab,
        [oh_template()],
        ads_def,
        rng,
        None,
        None,
        axis=2,
        max_placement_attempts=5,
        anchor=1,
        bond_axis=None,
    )
    assert out is not None
    assert seen_anchors and all(a == 1 for a in seen_anchors)
    assert all(ax is None for ax in seen_axes)


def _blmin_for(slab: Atoms, composition: list[str]) -> dict[tuple[int, int], float]:
    zs = list(slab.get_atomic_numbers()) + [atomic_numbers[s] for s in composition]
    return build_blmin_from_zs(zs, ratio=0.7)


def _deposit_batch_with_counters(
    composition: list[str],
    adsorbate_definition: AdsorbateDefinition,
    *,
    n_structures: int,
    seed: int,
) -> tuple[list[Atoms], dict[str, int]]:
    slab = build_pt111_slab()
    cfg = SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=1.0,
        adsorption_height_max=2.5,
        max_placement_attempts=200,
    )
    counts = dict.fromkeys(_SITE_COUNTER_KEYS, 0)
    batch = create_deposited_cluster_batch(
        composition,
        slab,
        _blmin_for(slab, composition),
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


def test_single_rigid_triple_bonded_n2_succeeds_at_high_blmin_ratio() -> None:
    """Single rigid N2 (1.10 A < 0.90 * 1.42 A) must not self-clash at blmin_ratio=0.90."""
    slab = fcc111("Pt", size=(3, 4, 2), vacuum=8.0, orthogonal=True)
    cfg = SurfaceSystemConfig(slab=slab, max_placement_attempts=80)
    n2 = Atoms("N2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.10]], pbc=False)
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["N", "N"],
        adsorbate_fragment_lengths=[2],
        fragment_anchor_index=0,
        fragment_bond_axis=[0, 1],
    )
    blmin = build_blmin_from_zs([78, 7], ratio=0.90)
    out = create_deposited_cluster(
        ["N", "N"],
        slab,
        blmin,
        default_rng(7),
        cfg,
        adsorbate_definition=ads_def,
        adsorbate_fragment_template=[n2],
        cluster_adsorbate_config=ClusterAdsorbateConfig(blmin_ratio=0.90),
        emit_diagnostics=False,
        verbosity=0,
    )
    assert out is not None
    assert len(out) == len(slab) + 2
    assert out.get_distance(len(slab), len(slab) + 1, mic=True) == pytest.approx(
        1.10, abs=1e-6
    )
