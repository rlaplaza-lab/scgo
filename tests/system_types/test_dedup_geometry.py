"""Type-aware uniqueness geometry resolution tests."""

from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_SUPPORTED_SLAB_WEIGHT,
    SUPPORTED_CLUSTER_PAIR_COR_MAX,
)
from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.system_types import AdsorbateDefinition
from scgo.system_types.dedup_geometry import resolve_uniqueness_geometry
from scgo.utils.comparators import UniquenessSettings, create_geometry_comparator


def _layered_slab(n_per_layer: int = 2, n_layers: int = 3) -> Atoms:
    pos = np.zeros((n_per_layer * n_layers, 3))
    symbols: list[str] = []
    for layer in range(n_layers):
        for j in range(n_per_layer):
            idx = layer * n_per_layer + j
            pos[idx, 0] = j * 1.5
            pos[idx, 2] = float(layer)
            symbols.append("C")
    return Atoms(
        symbols=symbols,
        positions=pos,
        cell=[8, 8, 12],
        pbc=[True, True, False],
    )


def _ads(n_ads: int = 2) -> AdsorbateDefinition:
    return AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O"] * n_ads,
        adsorbate_fragment_lengths=[n_ads],
    )


# --- Slab-as-target types ------------------------------------------------------


def test_surface_adsorbate_full_slab_weight_and_generic_gates() -> None:
    cfg, part = prepare_slab_search_surface_config(
        SurfaceSystemConfig(
            slab=_layered_slab(), fix_all_slab_atoms=False, n_relax_top_slab_layers=1
        )
    )
    geo = resolve_uniqueness_geometry(
        system_type="surface_adsorbate",
        n_atoms=len(cfg.slab) + 2,
        surface_config=cfg,
        adsorbate_definition=_ads(2),
    )
    assert geo.blocks is not None
    roles = [b.role for b in geo.blocks.blocks]
    assert roles == ["mobile_slab", "adsorbate"]
    assert len(geo.blocks.blocks[0].indices) == part.n_mobile_slab
    # Top layers are the region of interest: full weight, C/O radii-scaled generic gate.
    assert geo.component_weights["mobile_slab"] == 1.0
    assert geo.settings.comparator_tol == DEFAULT_COMPARATOR_TOL
    assert geo.settings.comparator_pair_cor_max is not None
    assert float(geo.settings.comparator_pair_cor_max) == pytest.approx(
        (0.7 / 2.72) * 1.42
    )


def test_bare_surface_type_has_single_role_no_blocks() -> None:
    cfg, _part = prepare_slab_search_surface_config(
        SurfaceSystemConfig(
            slab=_layered_slab(), fix_all_slab_atoms=False, n_relax_top_slab_layers=1
        )
    )
    geo = resolve_uniqueness_geometry(
        system_type="surface",
        n_atoms=len(cfg.slab),
        surface_config=cfg,
    )
    assert geo.blocks is None


def test_slab_target_ranges_uses_reordered_suffix_when_config_slab_unreordered() -> (
    None
):
    """Unreordered surface_config.slab (top layer first) still maps mobile_slab to n_fixed..n_slab."""
    # Top layer (z=2.0) sits at indices (0, 1) in the raw slab, not at the end.
    pos = np.array(
        [
            [0.0, 0.0, 2.0],
            [1.8, 0.0, 2.0],
            [0.0, 0.0, 1.0],
            [1.8, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.8, 0.0, 0.0],
        ],
        dtype=float,
    )
    unreordered_slab = Atoms(
        "C6",
        positions=pos,
        cell=[8.0, 8.0, 12.0],
        pbc=[True, True, False],
    )
    unreordered_cfg = SurfaceSystemConfig(
        slab=unreordered_slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    geo = resolve_uniqueness_geometry(
        system_type="surface_adsorbate",
        n_atoms=8,
        surface_config=unreordered_cfg,
        adsorbate_definition=_ads(2),
    )
    assert geo.blocks is not None
    assert [(b.role, b.indices) for b in geo.blocks.blocks] == [
        ("mobile_slab", (4, 5)),
        ("adsorbate", (6, 7)),
    ]

    # Stored structures are ordered [fixed (0..3)][mobile_slab (4..5)][ads (6..7)].
    # Perturbing only mobile_slab (indices 4..5) must make two structures distinct.
    reordered_cfg, part = prepare_slab_search_surface_config(unreordered_cfg)
    assert part.n_fixed == 4
    ads = Atoms(
        "O2",
        positions=[[0.9, 0.0, 3.6], [2.7, 0.0, 3.6]],
        cell=reordered_cfg.slab.cell,
        pbc=reordered_cfg.slab.pbc,
    )
    s1 = reordered_cfg.slab.copy() + ads
    s2 = s1.copy()
    s2.positions[5, 0] += 1.2
    comp = geo.build_comparator(n_top=4, mic=True)
    assert not comp.looks_like(s1, s2)


# --- Supported-deposit types ----------------------------------------------------


def test_supported_deposit_includes_relaxed_support_at_low_weight() -> None:
    cfg = SurfaceSystemConfig(
        slab=_layered_slab(),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    n_total = len(cfg.slab) + 4 + 2
    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster_adsorbate",
        n_atoms=n_total,
        surface_config=cfg,
        adsorbate_definition=_ads(2),
    )
    assert geo.blocks is not None
    roles = [b.role for b in geo.blocks.blocks]
    assert roles == ["mobile_slab", "deposit", "adsorbate"]
    # Union of mobile top layer + top 2 registry layers preserves fcc/hcp & Bernal registry.
    assert len(geo.blocks.blocks[0].indices) == 4
    assert geo.component_weights["mobile_slab"] == pytest.approx(
        DEFAULT_SUPPORTED_SLAB_WEIGHT
    )
    # Shared cumulative tolerance; tighter radii-scaled max-distance gate for supported clusters.
    # Without explicit symbols or core_symbols, reference diameter 2.72 A applies cleanly.
    assert geo.settings.comparator_tol == DEFAULT_COMPARATOR_TOL
    assert geo.settings.comparator_pair_cor_max is not None
    assert float(geo.settings.comparator_pair_cor_max) == pytest.approx(
        SUPPORTED_CLUSTER_PAIR_COR_MAX
    )

    geo_explicit = resolve_uniqueness_geometry(
        system_type="surface_cluster_adsorbate",
        n_atoms=n_total,
        surface_config=cfg,
        adsorbate_definition=_ads(2),
        symbols=list(cfg.slab.get_chemical_symbols()) + ["Pt"] * 4 + ["O", "H"],
    )
    expected_d_cov = (4 * 2.72 + 1.32 + 0.62) / 6.0
    assert geo_explicit.settings.comparator_pair_cor_max is not None
    assert float(geo_explicit.settings.comparator_pair_cor_max) == pytest.approx(
        (SUPPORTED_CLUSTER_PAIR_COR_MAX / 2.72) * expected_d_cov
    )


def test_frozen_support_included_for_registry_and_pair_cor_tightens() -> None:
    cfg = SurfaceSystemConfig(slab=_layered_slab())  # fix_all_slab_atoms=True
    n_total = len(cfg.slab) + 4 + 2
    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster_adsorbate",
        n_atoms=n_total,
        surface_config=cfg,
        adsorbate_definition=_ads(2),
        symbols=list(cfg.slab.get_chemical_symbols()) + ["Pt"] * 4 + ["H", "H"],
    )
    assert geo.blocks is not None
    roles = [b.role for b in geo.blocks.blocks]
    assert roles == ["mobile_slab", "deposit", "adsorbate"]
    # Top 2 crystallographic layers (4 atoms) of the 3-layer slab suffice for registry.
    assert len(geo.blocks.blocks[0].indices) == 4
    assert geo.component_weights["mobile_slab"] == pytest.approx(
        DEFAULT_SUPPORTED_SLAB_WEIGHT
    )
    assert geo.settings.comparator_tol == DEFAULT_COMPARATOR_TOL
    expected_d_cov = (4 * 2.72 + 2 * 0.62) / 6.0
    assert geo.settings.comparator_pair_cor_max is not None
    assert float(geo.settings.comparator_pair_cor_max) == pytest.approx(
        (SUPPORTED_CLUSTER_PAIR_COR_MAX / 2.72) * expected_d_cov
    )


def test_frozen_slab_matches_lattice_shift_and_rejects_other_sites() -> None:
    """Registry lives in slab–deposit distances, not in the deposit alone."""
    slab = fcc111("Pt", size=(4, 4, 2), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    z = float(slab.positions[:, 2].max()) + 2.2
    # Pt–O, not Pt–Pt: sorted Pt–slab distances on a symmetric slab barely
    # change under rotation, while the unique O atom's registry does.
    dimer = np.array([[2.2, 1.5, z], [2.2, 3.4, z]], dtype=float)
    symbols = ["Pt"] * n_slab + ["Pt", "O"]

    def _placed(deposit: np.ndarray) -> Atoms:
        pos = np.vstack([slab.get_positions(), deposit])
        return Atoms(symbols=symbols, positions=pos, cell=slab.cell, pbc=slab.pbc)

    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=n_slab + 2,
        surface_config=SurfaceSystemConfig(slab=slab),
        counts=(2, 0),
    )
    mic = geo.build_comparator(n_top=2, mic=True)
    base = _placed(dimer)
    other_site = _placed(dimer + np.array([1.8, -0.6, 0.5]))
    lattice = _placed(dimer + np.asarray(slab.cell[0], dtype=float))
    theta = np.deg2rad(80.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = dimer[:, :2].mean(axis=0)
    rotated = dimer.copy()
    rotated[:, :2] = (dimer[:, :2] - center) @ rot.T + center
    turned = _placed(rotated)

    assert mic.looks_like(base, lattice)
    assert not mic.looks_like(base, other_site)
    assert not mic.looks_like(base, turned)
    cartesian = geo.build_comparator(n_top=2, mic=False)
    assert not cartesian.looks_like(base, lattice)


def test_layer_frozen_slab_keeps_distinct_sites() -> None:
    """Freezing bottom layers keeps the registry support block for site distinction."""
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    n_slab = len(slab)
    config = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
    )
    z = float(slab.positions[:, 2].max()) + 2.2
    dimer = np.array([[2.2, 1.5, z], [2.2, 3.4, z]], dtype=float)
    symbols = ["Pt"] * n_slab + ["Pt", "O"]

    def _placed(deposit: np.ndarray) -> Atoms:
        pos = np.vstack([slab.get_positions(), deposit])
        return Atoms(symbols=symbols, positions=pos, cell=slab.cell, pbc=slab.pbc)

    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=n_slab + 2,
        surface_config=config,
        counts=(2, 0),
    )
    assert geo.blocks is not None
    support = geo.blocks.blocks[0]
    assert support.role == "mobile_slab"
    # Top 2 crystallographic layers (indices 16..47) are always kept for registry.
    assert support.indices == tuple(range(16, n_slab))
    mic = geo.build_comparator(n_top=2, mic=True)
    base = _placed(dimer)
    other_site = _placed(dimer + np.array([1.8, -0.6, 0.5]))
    assert not mic.looks_like(base, other_site)


def test_explicit_tolerance_disables_tightening() -> None:
    cfg = SurfaceSystemConfig(slab=_layered_slab())
    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=len(cfg.slab) + 4,
        surface_config=cfg,
        settings=UniquenessSettings(comparator_tol=0.02, comparator_pair_cor_max=0.6),
    )
    assert geo.settings.comparator_tol == 0.02
    assert geo.settings.comparator_pair_cor_max == 0.6


def test_counts_override_adsorbate_definition() -> None:
    cfg = SurfaceSystemConfig(slab=_layered_slab())
    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster_adsorbate",
        n_atoms=len(cfg.slab) + 3 + 2,
        surface_config=cfg,
        counts=(3, 2),
    )
    assert geo.blocks is not None
    sizes = {b.role: len(b.indices) for b in geo.blocks.blocks}
    assert sizes["deposit"] == 3
    assert sizes["adsorbate"] == 2


def test_unknown_weight_role_rejected() -> None:
    with pytest.raises(SCGOValidationError, match="has no 'mobile_slab' block"):
        resolve_uniqueness_geometry(
            system_type="gas_cluster_adsorbate",
            n_atoms=5,
            adsorbate_definition=AdsorbateDefinition(
                core_symbols=["Pt"],
                adsorbate_symbols=["O", "H", "H"],
                adsorbate_fragment_lengths=[3],
            ),
            settings=UniquenessSettings(component_weights={"mobile_slab": 0.5}),
        )


def test_gas_pure_cluster_resolves_no_blocks() -> None:
    geo = resolve_uniqueness_geometry(system_type="gas_cluster", n_atoms=13)
    assert geo.blocks is None


def test_gas_core_adsorbate_splits_blocks() -> None:
    geo = resolve_uniqueness_geometry(
        system_type="gas_cluster_adsorbate",
        n_atoms=5,
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=["Pt"],
            adsorbate_symbols=["O", "H", "H", "H"],
            adsorbate_fragment_lengths=[4],
        ),
    )
    assert geo.blocks is not None
    sizes = {b.role: len(b.indices) for b in geo.blocks.blocks}
    assert sizes["deposit"] == 1
    assert sizes["adsorbate"] == 4


def test_settings_component_weights_propagated_and_safe_for_single_role() -> None:
    """Multi-role settings carry resolved weights; single-role settings keep None."""
    cfg = SurfaceSystemConfig(slab=_layered_slab())
    multi = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=len(cfg.slab) + 4,
        surface_config=cfg,
    )
    assert multi.blocks is not None
    assert multi.settings.component_weights is not None
    assert multi.settings.component_weights["mobile_slab"] == pytest.approx(
        DEFAULT_SUPPORTED_SLAB_WEIGHT
    )
    comp_multi = create_geometry_comparator(
        n_top=4, mic=True, settings=multi.settings, blocks=multi.blocks
    )
    assert comp_multi.component_weights["mobile_slab"] == pytest.approx(
        DEFAULT_SUPPORTED_SLAB_WEIGHT
    )

    single = resolve_uniqueness_geometry(system_type="gas_cluster", n_atoms=6)
    assert single.blocks is None
    assert single.settings.component_weights is None
    comp_single = create_geometry_comparator(
        n_top=6, mic=False, settings=single.settings, blocks=single.blocks
    )
    assert comp_single.component_weights == {}


def test_layer_frozen_slab_keeps_mobile_slab_block_for_empty_core_adsorbate() -> None:
    """Empty-core surface_cluster_adsorbate on layer-frozen slab keeps support block."""
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0, orthogonal=True)
    slab.pbc = [True, True, False]
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
    )
    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster_adsorbate",
        n_atoms=len(slab) + 2,
        surface_config=cfg,
        adsorbate_definition=_ads(2),
    )
    assert geo.blocks is not None
    roles = [b.role for b in geo.blocks.blocks]
    assert roles == ["mobile_slab", "adsorbate"]
    assert len(geo.blocks.blocks[0].indices) > 0


def test_bare_surface_rejects_atom_count_mismatch() -> None:
    cfg, _part = prepare_slab_search_surface_config(
        SurfaceSystemConfig(
            slab=_layered_slab(), fix_all_slab_atoms=False, n_relax_top_slab_layers=1
        )
    )
    with pytest.raises(
        SCGOValidationError, match="expected \\[slab\\]\\[adsorbates\\]"
    ):
        resolve_uniqueness_geometry(
            system_type="surface",
            n_atoms=len(cfg.slab) + 1,
            surface_config=cfg,
        )


def test_counts_and_cross_weight_validation() -> None:
    cfg = SurfaceSystemConfig(slab=_layered_slab())
    n_slab = len(cfg.slab)

    with pytest.raises(SCGOValidationError, match="non-negative"):
        resolve_uniqueness_geometry(
            system_type="surface_cluster",
            n_atoms=n_slab + 2,
            surface_config=cfg,
            counts=(-1, 0),
        )
    with pytest.raises(SCGOValidationError, match="does not have adsorbates"):
        resolve_uniqueness_geometry(
            system_type="surface_cluster",
            n_atoms=n_slab + 2,
            surface_config=cfg,
            counts=(1, 1),
        )
    with pytest.raises(SCGOValidationError, match="inconsistent"):
        resolve_uniqueness_geometry(
            system_type="surface_cluster",
            n_atoms=n_slab + 3,
            surface_config=cfg,
            counts=(2, 0),
        )
    with pytest.raises(SCGOValidationError, match="inconsistent"):
        resolve_uniqueness_geometry(
            system_type="gas_cluster",
            n_atoms=4,
            counts=(2, 0),
        )
    for bad_cross in (-0.1, math.nan, math.inf, True):
        with pytest.raises(SCGOValidationError, match="comparator_cross_weight"):
            resolve_uniqueness_geometry(
                system_type="gas_cluster",
                n_atoms=4,
                settings=UniquenessSettings(cross_weight=bad_cross),  # type: ignore[arg-type]
            )

    # MappingProxyType accepted as component_weights override.
    geo = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=n_slab + 2,
        surface_config=cfg,
        settings=UniquenessSettings(
            component_weights=MappingProxyType({"mobile_slab": 0.4})
        ),
    )
    assert geo.component_weights["mobile_slab"] == pytest.approx(0.4)


def test_single_layer_relaxation_preserves_fcc_hcp_and_bernal_registry() -> None:
    """Default 1-layer slab relaxation must still distinguish fcc/hcp and Bernal alpha/beta."""
    from scgo.surface.presets import build_graphite_slab

    # 1) 3-layer Pt(111): fcc vs hcp hollow site differs only via layer 2.
    pt = fcc111("Pt", size=(3, 3, 3), vacuum=8.0)
    pt.pbc = [True, True, False]
    pt_cfg = SurfaceSystemConfig(
        slab=pt, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    z_pt = float(pt.positions[:, 2].max())
    layer2 = pt.positions[
        np.isclose(
            pt.positions[:, 2], np.unique(np.round(pt.positions[:, 2], 4))[-2], atol=0.1
        )
    ]
    layer1 = pt.positions[np.isclose(pt.positions[:, 2], z_pt, atol=0.1)]
    # Pick an hcp hollow directly above a layer-2 atom and an fcc hollow directly above a layer-0 atom.
    layer0 = pt.positions[
        np.isclose(
            pt.positions[:, 2], np.unique(np.round(pt.positions[:, 2], 4))[0], atol=0.1
        )
    ]
    hcp_xy = layer2[0, :2]
    fcc_xy = layer0[0, :2]
    assert len(layer1) == 9
    pt_hcp = pt + Atoms("O", positions=[[hcp_xy[0], hcp_xy[1], z_pt + 1.4]])
    pt_fcc = pt + Atoms("O", positions=[[fcc_xy[0], fcc_xy[1], z_pt + 1.4]])
    pt_geo = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=len(pt) + 1,
        surface_config=pt_cfg,
        counts=(1, 0),
    )
    pt_comp = pt_geo.build_comparator(n_top=1, mic=True)
    assert not pt_comp.looks_like(pt_hcp, pt_fcc)

    # 2) 3-layer Bernal graphite: alpha vs beta top C site differs only via layer 2.
    gr = build_graphite_slab(layers=3, repeat_xy=3, vacuum=12.0)
    gr_cfg = SurfaceSystemConfig(
        slab=gr, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    z_gr = float(gr.positions[:, 2].max())
    gr_top = gr.positions[np.isclose(gr.positions[:, 2], z_gr, atol=0.1)]
    gr_mid = gr.positions[np.isclose(gr.positions[:, 2], z_gr - 3.35, atol=0.2)]
    alpha_xy = next(
        p[:2]
        for p in gr_top
        if float(np.min(np.linalg.norm(gr_mid[:, :2] - p[:2], axis=1))) < 0.1
    )
    beta_xy = next(
        p[:2]
        for p in gr_top
        if float(np.min(np.linalg.norm(gr_mid[:, :2] - p[:2], axis=1))) > 1.0
    )
    gr_alpha = gr + Atoms("Pt", positions=[[alpha_xy[0], alpha_xy[1], z_gr + 2.2]])
    gr_beta = gr + Atoms("Pt", positions=[[beta_xy[0], beta_xy[1], z_gr + 2.2]])
    gr_geo = resolve_uniqueness_geometry(
        system_type="surface_cluster",
        n_atoms=len(gr) + 1,
        surface_config=gr_cfg,
        counts=(1, 0),
    )
    gr_comp = gr_geo.build_comparator(n_top=1, mic=True)
    assert not gr_comp.looks_like(gr_alpha, gr_beta)
