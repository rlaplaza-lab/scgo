"""Unit tests for slab FixAtoms layering helpers and SurfaceSystemConfig rules."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths

from scgo.cluster_adsorbate.constraints import prepare_atoms_for_local_relax
from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.constraints import (
    attach_slab_constraints,
    attach_slab_constraints_from_surface_config,
    surface_slab_constraint_summary,
)
from scgo.surface.partition import resolve_slab_search_partition
from scgo.system_types import AdsorbateDefinition
from tests.helpers import build_layered_slab, build_pt111_slab, oh_template


def _slab_with_ads(ads: Atoms | None = None) -> tuple[Atoms, Atoms]:
    slab = build_layered_slab()
    if ads is None:
        ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=slab.pbc)
    return slab, slab + ads


def _fix_indices(combined: Atoms) -> list[int]:
    fix = [c for c in combined.constraints if isinstance(c, FixAtoms)]
    assert len(fix) == 1
    return sorted(int(i) for i in fix[0].index)


def test_attach_slab_constraints_layer_modes() -> None:
    slab, combined = _slab_with_ads()
    attach_slab_constraints(
        combined,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=None,
        surface_normal_axis=2,
    )
    assert combined.constraints == []

    attach_slab_constraints(
        combined,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
        surface_normal_axis=2,
    )
    assert _fix_indices(combined) == [0, 1, 2, 3]

    _, c1 = _slab_with_ads()
    attach_slab_constraints(
        c1,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=1,
        surface_normal_axis=2,
    )
    _, c2 = _slab_with_ads()
    attach_slab_constraints(
        c2,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=2,
        surface_normal_axis=2,
    )
    assert _fix_indices(c1) == _fix_indices(c2) == [0, 1]


def test_attach_slab_constraints_rejects_invalid_layer_policies() -> None:
    slab, combined = _slab_with_ads()
    with pytest.raises(SCGOValidationError, match="n_relax_top_slab_layers"):
        attach_slab_constraints(
            combined,
            len(slab),
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=None,
            n_relax_top_slab_layers=3,
            surface_normal_axis=2,
        )
    with pytest.raises(SCGOValidationError, match="at most one"):
        attach_slab_constraints(
            combined,
            len(slab),
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=1,
            n_relax_top_slab_layers=1,
            surface_normal_axis=2,
        )
    for bad in (0, True, 1.5):
        with pytest.raises(SCGOValidationError, match="n_relax_top_slab_layers"):
            attach_slab_constraints(
                combined,
                len(slab),
                fix_all_slab_atoms=False,
                n_fix_bottom_slab_layers=None,
                n_relax_top_slab_layers=bad,  # type: ignore[arg-type]
                surface_normal_axis=2,
            )
    pt1 = build_pt111_slab(size=(2, 2, 1), vacuum=6.0)
    with pytest.raises(SCGOValidationError, match="at most one"):
        SurfaceSystemConfig(
            slab=pt1,
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=1,
            n_relax_top_slab_layers=1,
        )


def test_attach_slab_constraints_from_surface_config_and_summary() -> None:
    slab, c_cfg = _slab_with_ads()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_fix_bottom_slab_layers=2
    )
    attach_slab_constraints_from_surface_config(c_cfg, cfg)
    _, c_exp = _slab_with_ads()
    attach_slab_constraints(
        c_exp,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
        n_relax_top_slab_layers=None,
        surface_normal_axis=2,
    )
    assert _fix_indices(c_cfg) == _fix_indices(c_exp)

    cfg_top = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=2
    )
    s = surface_slab_constraint_summary(cfg_top)
    assert s["n_slab_atoms"] == len(slab)
    assert s["surface_normal_axis"] == 2
    assert s["fix_all_slab_atoms"] is False
    assert s["n_fix_bottom_slab_layers"] is None
    assert s["n_relax_top_slab_layers"] == 2


def test_attach_slab_constraints_preserves_fixbondlength() -> None:
    slab = build_layered_slab()
    ads = Atoms(
        "CO", positions=[[0.0, 0.0, 5.0], [0.0, 0.0, 6.1]], cell=slab.cell, pbc=slab.pbc
    )
    combined = slab + ads
    n_slab = len(slab)
    combined.set_constraint(FixBondLengths([(n_slab, n_slab + 1)]))
    attach_slab_constraints(
        combined,
        n_slab,
        fix_all_slab_atoms=True,
        n_fix_bottom_slab_layers=None,
        surface_normal_axis=2,
    )
    bond = [c for c in combined.constraints if isinstance(c, FixBondLengths)]
    assert len(bond) == 1
    assert [tuple(int(x) for x in pair) for pair in bond[0].pairs] == [
        (n_slab, n_slab + 1)
    ]
    assert _fix_indices(combined) == list(range(n_slab))


def test_prepare_atoms_for_local_relax_attaches_fixatoms() -> None:
    slab, cand = _slab_with_ads()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    out = prepare_atoms_for_local_relax(
        cand,
        surface_mode=True,
        surface_config=cfg,
        n_slab=len(slab),
        freeze_adsorbate_internal_geometry=False,
        adsorbate_definition=None,
        adsorbate_fragment_templates=None,
    )
    assert out is not cand
    assert _fix_indices(out) == [0, 1, 2, 3]


def test_attach_slab_constraints_from_surface_config_handles_buckled_top_layer() -> (
    None
):
    """Buckled top-layer atoms must not cause the rest of the top layer to freeze."""
    slab, buckled = _slab_with_ads()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    bpos = buckled.get_positions()
    bpos[5, 2] += 1.0
    buckled.set_positions(bpos)

    attach_slab_constraints_from_surface_config(buckled, cfg)
    assert _fix_indices(buckled) == [0, 1, 2, 3]


def test_prepare_atoms_for_local_relax_keeps_buckled_top_layer_mobile_with_omitted_lengths() -> (
    None
):
    """Buckled top-layer atom (> 0.5 Å) stays co-mobile and omitted fragment lengths work."""
    slab = build_layered_slab()
    cfg = SurfaceSystemConfig(
        slab=slab, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    oh = Atoms(
        "OH",
        positions=[[0.0, 0.0, 4.0], [0.0, 0.0, 4.96]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    buckled = slab + oh
    bpos = buckled.get_positions()
    bpos[5, 2] += 0.8
    buckled.set_positions(bpos)

    ads_def = AdsorbateDefinition(
        core_symbols=[], adsorbate_symbols=["O", "H"], adsorbate_fragment_lengths=[]
    )
    prepared = prepare_atoms_for_local_relax(
        buckled,
        surface_mode=True,
        surface_config=cfg,
        n_slab=len(slab),
        freeze_adsorbate_internal_geometry=True,
        adsorbate_definition=ads_def,
        adsorbate_fragment_templates=[oh_template()],
    )
    assert _fix_indices(prepared) == [0, 1, 2, 3]
    bonds = [c for c in prepared.constraints if isinstance(c, FixBondLengths)]
    assert len(bonds) == 1
    assert [tuple(int(x) for x in pair) for pair in bonds[0].pairs] == [(6, 7)]


def test_attach_slab_constraints_rejects_invalid_counts_and_handles_single_atom() -> (
    None
):
    single = Atoms(
        "Pt", positions=[[0.0, 0.0, 5.0]], cell=[10, 10, 15], pbc=[True, True, False]
    )
    with pytest.raises(SCGOValidationError, match="n_slab must be >= 0"):
        attach_slab_constraints(
            single,
            -1,
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=None,
            surface_normal_axis=2,
        )
    with pytest.raises(SCGOValidationError, match="n_relax_top_slab_layers"):
        attach_slab_constraints(
            single,
            1,
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=None,
            n_relax_top_slab_layers=0,
            surface_normal_axis=2,
        )
    with pytest.raises(SCGOValidationError, match="n_fix_bottom_slab_layers"):
        attach_slab_constraints(
            single,
            1,
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=0,
            surface_normal_axis=2,
        )
    # 1-atom slab with n_relax_top_slab_layers=1 exceeds strict < detected_layers bound.
    with pytest.raises(SCGOValidationError, match="n_relax_top_slab_layers"):
        attach_slab_constraints(
            single,
            1,
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=None,
            n_relax_top_slab_layers=1,
            surface_normal_axis=2,
        )
    attach_slab_constraints(
        single,
        1,
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=None,
        surface_normal_axis=2,
    )
    assert single.constraints == []


def test_adaptive_layer_cluster_threshold_auto_handles_rumpled_slab() -> None:
    """Adaptive 'auto' layer clustering keeps a 0.45 A rumpled top layer intact across constraints & partition."""
    # 3 layers at z ~ 0.0, 2.3, 4.6, with top layer rumpled by 0.46 A.
    positions = [
        [0.0, 0.0, 0.00],
        [2.7, 0.0, 0.02],
        [0.0, 2.7, 2.30],
        [2.7, 2.7, 2.33],
        [0.0, 0.0, 4.60],
        [2.7, 0.0, 5.06],
    ]
    slab = Atoms(
        "Pt6",
        positions=positions,
        cell=[5.4, 5.4, 18.0],
        pbc=[True, True, False],
    )
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    part = resolve_slab_search_partition(cfg)
    assert part.mobile_slab_indices == (4, 5)
    assert part.fixed_indices == (0, 1, 2, 3)

    work = slab.copy()
    attach_slab_constraints(
        work,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=1,
        surface_normal_axis=2,
    )
    fixed = next(c for c in work.constraints if isinstance(c, FixAtoms))
    assert sorted(int(i) for i in fixed.index) == [0, 1, 2, 3]


def test_surface_and_cluster_adsorbate_guards_and_helpers() -> None:
    """Cover prepare_atoms_for_local_relax surface_config=None guard, retry budget clamp, slab_layers=1, and deposit policy."""
    from scgo.cluster_adsorbate.hierarchical import _fixed_core_retry_budget
    from scgo.cluster_adsorbate.sites import count_site_candidates
    from scgo.surface.deposition import outward_slab_site_candidates
    from scgo.surface.presets import make_graphite_surface_config
    from scgo.surface.validation import _effective_deposit_validation_policy
    from scgo.system_types import StructureValidationPolicy

    slab = build_layered_slab()
    with pytest.raises(SCGOValidationError, match="requires surface_config"):
        prepare_atoms_for_local_relax(
            slab,
            surface_mode=True,
            surface_config=None,
            n_slab=len(slab),
            freeze_adsorbate_internal_geometry=False,
            adsorbate_definition=None,
            adsorbate_fragment_templates=None,
        )

    assert _fixed_core_retry_budget(200, 1) == 1
    assert _fixed_core_retry_budget(200, 3) == 8
    assert _fixed_core_retry_budget(4, 3) == 4

    pol_single = _effective_deposit_validation_policy(
        StructureValidationPolicy(),
        n_core_mobile=0,
        adsorbate_fragment_lengths=[2],
    )
    assert pol_single.allow_adsorbate_surface_detachment is False
    pol_multi = _effective_deposit_validation_policy(
        StructureValidationPolicy(),
        n_core_mobile=0,
        adsorbate_fragment_lengths=[2, 2],
    )
    assert pol_multi.allow_adsorbate_surface_detachment is True

    # slab_layers == 1 sets n_relax_top_slab_layers=None cleanly.
    g1 = make_graphite_surface_config(slab_layers=1, slab_repeat_xy=2)
    assert g1.n_relax_top_slab_layers is None

    # Non-periodic coplanar slab triggers 2.5D fallback in outward_slab_site_candidates.
    non_pbc_slab = Atoms(
        "C4",
        positions=[[0, 0, 5.0], [2.5, 0, 5.0], [0, 2.5, 5.0], [2.5, 2.5, 5.0]],
        cell=[10, 10, 15],
        pbc=False,
    )
    sites = outward_slab_site_candidates(non_pbc_slab, axis=2)
    assert count_site_candidates(sites) > 0
    assert len(sites["facet"]) > 0
