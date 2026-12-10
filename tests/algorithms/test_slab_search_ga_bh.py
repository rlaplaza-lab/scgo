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


def test_bh_movable_indices_for_slab_search(tmp_path, monkeypatch) -> None:
    """bh_go resolves movable_indices to the top mobile slab layers for surface search."""
    from ase.build import fcc111
    from ase.calculators.emt import EMT

    from scgo.algorithms import basinhopping_go

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        name="toy_pt",
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    atoms = cfg.slab.copy()
    atoms.calc = EMT()
    policy = get_system_policy("surface")
    assert policy.slab_is_search_target

    seen_movable: list[list[int] | None] = []
    real_move = basinhopping_go._move_atoms

    def _spy_move(atoms_in: Atoms, *args: object, **kwargs: object):
        seen_movable.append(kwargs.get("movable_indices"))  # type: ignore[arg-type]
        return real_move(atoms_in, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(basinhopping_go, "_move_atoms", _spy_move)

    basinhopping_go.bh_go(
        atoms=atoms,
        output_dir=str(tmp_path / "bh_slab"),
        niter=2,
        dr=0.2,
        niter_local_relaxation=2,
        system_type="surface",
        surface_config=cfg,
        n_slab=0,
        verbosity=0,
        rng=np.random.default_rng(0),
    )

    resolved = resolve_slab_search_partition(cfg)
    expected = list(range(resolved.n_fixed, len(atoms)))
    assert seen_movable
    assert all(m == expected for m in seen_movable)
    assert all(0 not in (m or []) for m in seen_movable)


def test_bh_surface_adsorbate_resolves_default_n_slab_before_tagging(
    tmp_path, monkeypatch
) -> None:
    """bh_go with n_slab=0 on surface_adsorbate resolves n_slab before tagging mobile ads."""
    from ase.build import fcc111
    from ase.calculators.emt import EMT

    from scgo.algorithms import basinhopping_go

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        adsorption_height_min=1.0,
        adsorption_height_max=3.0,
        comparator_use_mic=True,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    n_full = len(cfg.slab)
    z_top = float(np.max(cfg.slab.positions[:, 2]))
    xy = np.mean(cfg.slab.positions[part.n_fixed :, :2], axis=0)
    oh = Atoms(
        "OH",
        positions=[
            [xy[0], xy[1], z_top + 1.8],
            [xy[0], xy[1], z_top + 2.76],
        ],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    combined = cfg.slab.copy() + oh
    combined.calc = EMT()
    ads = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    seen_ads_movable: list[list[int] | None] = []
    real_move = basinhopping_go._move_atoms

    def _spy_move(atoms_in: Atoms, *args: object, **kwargs: object):
        seen_ads_movable.append(kwargs.get("adsorbate_movable_indices"))  # type: ignore[arg-type]
        return real_move(atoms_in, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(basinhopping_go, "_move_atoms", _spy_move)

    basinhopping_go.bh_go(
        atoms=combined,
        output_dir=str(tmp_path / "bh_surf_ads"),
        niter=1,
        dr=0.1,
        niter_local_relaxation=1,
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads,
        n_slab=0,
        verbosity=0,
        rng=np.random.default_rng(3),
    )

    # Adsorbate atoms (indices n_full, n_full + 1) must be tagged 1; slab stays 0.
    assert list(combined.get_tags()[:n_full]) == [0] * n_full
    assert list(combined.get_tags()[n_full:]) == [1, 1]
    assert seen_ads_movable == [[n_full, n_full + 1]]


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
