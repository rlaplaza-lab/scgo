"""Surface hull-site diversity for adsorbate placement on slab-supported clusters."""

from __future__ import annotations

from collections import Counter

from ase import Atoms
from ase.data import atomic_numbers
from numpy.random import default_rng

from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.metadata.atoms import get_tag
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import create_deposited_cluster_batch
from scgo.system_types import AdsorbateDefinition
from tests.helpers import build_pt111_slab, oh_template

_SITE_COUNTER_KEYS = ("vertex", "edge", "facet", "directional_fallback")
_HULL_SITE_KEYS = {"vertex", "edge", "facet"}


def _blmin_for(slab: Atoms, composition: list[str]) -> dict:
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


def test_deposited_batch_stamps_site_type_for_cluster_seed_path() -> None:
    """The bare ``Atoms`` rebuild must not drop the seed's site metadata."""
    composition = ["Pt", "Pt", "Pt", "Pt", "O", "H"]
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    batch, counts = _deposit_batch_with_counters(
        composition, ads_def, n_structures=4, seed=3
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


def test_deposited_batch_stamps_site_type_for_fragments_on_slab_path() -> None:
    """Adsorbate-only deposition (no metal core) must also stamp site metadata."""
    composition = ["O", "H"]
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    batch, counts = _deposit_batch_with_counters(
        composition, ads_def, n_structures=4, seed=5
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
