"""GA/BH targeting for slab-as-search-target system types."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.algorithms.ga_common import (
    SurfaceSlabStartGenerator,
    create_ga_pairing,
    create_mutation_operators,
)
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import (
    prepare_slab_search_surface_config,
    resolve_slab_search_partition,
)
from scgo.symmetry.operators import FragmentThenStructuralPairing
from scgo.system_types import AdsorbateDefinition, get_system_policy
from scgo.utils import geometric_prefilter as prefilter_mod
from scgo.utils.geometric_prefilter import fails_fast_geometric_prefilter


def _layered_slab(n_per_layer: int = 2, n_layers: int = 3) -> Atoms:
    pos = np.zeros((n_per_layer * n_layers, 3))
    symbols: list[str] = []
    for layer in range(n_layers):
        for j in range(n_per_layer):
            idx = layer * n_per_layer + j
            pos[idx, 0] = j * 1.5
            pos[idx, 2] = float(layer)
            symbols.append("C" if layer < n_layers - 1 or j == 0 else "N")
    return Atoms(
        symbols=symbols,
        positions=pos,
        cell=[8, 8, 12],
        pbc=[True, True, False],
    )


def test_slab_search_operators_exclude_cluster_shape_ops() -> None:
    slab = _layered_slab()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    ops, names = create_mutation_operators(
        composition=list(part.mobile_slab_symbols),
        n_to_optimize=part.n_mobile_slab,
        blmin={(6, 6): 1.2, (6, 7): 1.1, (7, 7): 1.0},
        system_type="surface",
        n_slab=part.n_fixed,
        use_adaptive=True,
    )
    assert "rattle" in names
    assert "in_plane_slide" in names
    assert "flattening" not in names
    assert "rotational" not in names
    assert "breathing" not in names
    assert "fragment_reposition" not in names
    assert "in_plane_rotate" in names
    assert len(ops) == len(names)


def test_surface_adsorbate_registers_fragment_reposition() -> None:
    slab = _layered_slab()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    ads = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    comp = list(part.mobile_slab_symbols) + ["O", "H"]
    ops, names = create_mutation_operators(
        composition=comp,
        n_to_optimize=part.n_mobile_slab + 2,
        blmin={(6, 6): 1.2, (6, 7): 1.1, (7, 7): 1.0, (6, 8): 1.0, (8, 8): 0.9},
        system_type="surface_adsorbate",
        n_slab=part.n_fixed,
        use_adaptive=True,
        adsorbate_definition=ads,
    )
    assert "fragment_reposition" in names
    assert "flattening" not in names
    assert "in_plane_rotate" in names


def test_create_ga_pairing_uses_fixed_prefix_only() -> None:
    slab = _layered_slab()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    template = cfg.slab.copy()
    pairing = create_ga_pairing(
        template,
        part.n_mobile_slab,
        rng=np.random.default_rng(0),
        slab_atoms=cfg.slab[: part.n_fixed],
        system_type="surface",
        composition=list(part.mobile_slab_symbols),
        exploratory_crossover_probability=0.0,
    )
    assert isinstance(pairing, FragmentThenStructuralPairing)
    assert len(pairing.structural.slab) == part.n_fixed
    assert pairing.structural.n_top == part.n_mobile_slab


def test_surface_slab_start_generator_rattles_only_mobile() -> None:
    slab = _layered_slab()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    gen = SurfaceSlabStartGenerator(
        cfg.slab, n_fixed=part.n_fixed, population_size=2, rng=np.random.default_rng(0)
    )
    cand = gen.get_new_candidate()
    assert np.allclose(
        cand.get_positions()[: part.n_fixed], cfg.slab.get_positions()[: part.n_fixed]
    )
    assert not np.allclose(
        cand.get_positions()[part.n_fixed :], cfg.slab.get_positions()[part.n_fixed :]
    )


def test_bh_movable_indices_for_slab_search() -> None:
    """Resolve movable indices the same way bh_go does for surface search."""
    slab = _layered_slab(n_per_layer=1, n_layers=3)
    slab.set_chemical_symbols(["C", "C", "C"])
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        name="toy",
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    atoms = cfg.slab.copy()
    policy = get_system_policy("surface")
    assert policy.slab_is_search_target
    resolved = resolve_slab_search_partition(cfg)
    movable = list(range(resolved.n_fixed, len(atoms)))
    assert movable == list(range(part.n_fixed, len(atoms)))
    assert part.n_fixed == resolved.n_fixed
    assert 0 not in movable


def test_prefilter_frozen_prefix_enables_bare_surface_clash() -> None:
    """For bare-surface slab search the template *is* the whole slab, so the frozen
    prefix (``n_fixed``), not the full slab length, must bound the mobile region.

    Passing the full slab length makes ``n_mobile == 0`` and silently disables the
    clash prefilter (the original bug); passing the frozen prefix lets the top
    layers be clash-checked against the frozen bottom.
    """
    # 2 frozen bottom atoms + 1 mobile top atom overlapping the frozen region.
    slab = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.2]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    n_fixed = 2
    n_slab_full = 3
    blmin = {(78, 78): 2.0}  # operator table; the prefilter uses 0.4 × (r_Pt + r_Pt)

    # Full slab length disables the gate (n_mobile == 0).
    assert fails_fast_geometric_prefilter(slab, blmin, n_slab=n_slab_full) is False
    # Frozen prefix enables mobile-region clash detection.
    assert fails_fast_geometric_prefilter(slab, blmin, n_slab=n_fixed) is True

    # Same blmin object reuses the per-generation threshold cache.
    prefilter_mod.clear_blmin_threshold_cache()
    zs = np.array([78, 78], dtype=int)
    t1, z_to_i1 = prefilter_mod._blmin_threshold_matrix(zs, blmin)
    t2, z_to_i2 = prefilter_mod._blmin_threshold_matrix(zs, blmin)
    assert t1 is t2
    assert z_to_i1 is z_to_i2
    assert len(prefilter_mod._BLMIN_THRESH_CACHE) == 1
    prefilter_mod.clear_blmin_threshold_cache()
    assert len(prefilter_mod._BLMIN_THRESH_CACHE) == 0
