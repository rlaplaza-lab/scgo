"""Unit tests for slab FixAtoms layering helpers and SurfaceSystemConfig rules."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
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
from tests.helpers import oh_template


def _three_layer_slab_positions() -> np.ndarray:
    """Six atoms: two per layer at z=0, 1, 2 (axis 2)."""
    pos = np.zeros((6, 3))
    pos[0:2, 2] = 0.0
    pos[2:4, 2] = 1.0
    pos[4:6, 2] = 2.0
    return pos


def _fix_indices(combined: Atoms) -> list[int]:
    fix = [c for c in combined.constraints if isinstance(c, FixAtoms)]
    assert len(fix) == 1
    return sorted(int(i) for i in fix[0].index)


def test_attach_slab_constraints_nothing_frozen() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=True)
    combined = slab + ads
    attach_slab_constraints(
        combined,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=None,
        surface_normal_axis=2,
    )
    assert combined.constraints == []


def test_attach_slab_constraints_fix_bottom_two_layers() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=True)
    combined = slab + ads
    attach_slab_constraints(
        combined,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
        surface_normal_axis=2,
    )
    assert _fix_indices(combined) == [0, 1, 2, 3]


def test_attach_slab_constraints_relax_top_two_matches_fix_bottom_one() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=True)

    c1 = slab + ads
    attach_slab_constraints(
        c1,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=1,
        surface_normal_axis=2,
    )
    idx_bottom = _fix_indices(c1)

    c2 = slab + ads
    attach_slab_constraints(
        c2,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=2,
        surface_normal_axis=2,
    )
    idx_top_mode = _fix_indices(c2)

    assert idx_bottom == idx_top_mode == [0, 1]


def test_attach_slab_constraints_relax_top_all_layers_rejected() -> None:
    """Setting n_relax_top_slab_layers >= detected layers raises instead of silently freeing the slab."""
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=True)
    combined = slab + ads
    with pytest.raises(SCGOValidationError, match="n_relax_top_slab_layers"):
        attach_slab_constraints(
            combined,
            len(slab),
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=None,
            n_relax_top_slab_layers=3,
            surface_normal_axis=2,
        )
    # Documented contract for all-mobile slab: leave both layer counts None.
    attach_slab_constraints(
        combined,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=None,
        n_relax_top_slab_layers=None,
        surface_normal_axis=2,
    )
    assert combined.constraints == []


def test_attach_slab_constraints_both_layer_modes_rejected() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    combined = slab + Atoms("Pt", positions=[[0, 0, 5]], cell=slab.cell, pbc=True)
    with pytest.raises(SCGOValidationError, match="at most one"):
        attach_slab_constraints(
            combined,
            len(slab),
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=1,
            n_relax_top_slab_layers=1,
            surface_normal_axis=2,
        )


def test_surface_config_relax_top_with_fix_all_rejected() -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    with pytest.raises(SCGOValidationError, match="incompatible"):
        SurfaceSystemConfig(
            slab=slab,
            fix_all_slab_atoms=True,
            n_relax_top_slab_layers=1,
        )


def test_surface_config_both_layer_specs_rejected() -> None:
    slab = fcc111("Pt", size=(2, 2, 1), vacuum=6.0, orthogonal=True)
    with pytest.raises(SCGOValidationError, match="at most one"):
        SurfaceSystemConfig(
            slab=slab,
            fix_all_slab_atoms=False,
            n_fix_bottom_slab_layers=1,
            n_relax_top_slab_layers=1,
        )


def test_attach_slab_constraints_from_surface_config_matches_explicit() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=True)
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
    )
    c_cfg = slab + ads
    attach_slab_constraints_from_surface_config(c_cfg, cfg)
    c_exp = slab + ads
    attach_slab_constraints(
        c_exp,
        len(slab),
        fix_all_slab_atoms=False,
        n_fix_bottom_slab_layers=2,
        n_relax_top_slab_layers=None,
        surface_normal_axis=2,
    )
    assert _fix_indices(c_cfg) == _fix_indices(c_exp)


def test_surface_slab_constraint_summary_json_safe() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=2,
    )
    s = surface_slab_constraint_summary(cfg)
    assert s["n_slab_atoms"] == len(slab)
    assert s["surface_normal_axis"] == 2
    assert s["fix_all_slab_atoms"] is False
    assert s["n_fix_bottom_slab_layers"] is None
    assert s["n_relax_top_slab_layers"] == 2


def test_attach_slab_constraints_preserves_fixbondlength() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms(
        "CO", positions=[[0.0, 0.0, 5.0], [0.0, 0.0, 6.1]], cell=slab.cell, pbc=True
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
    fix = [c for c in combined.constraints if isinstance(c, FixAtoms)]
    assert len(bond) == 1
    assert [tuple(int(x) for x in pair) for pair in bond[0].pairs] == [
        (n_slab, n_slab + 1)
    ]
    assert len(fix) == 1
    assert sorted(int(i) for i in fix[0].index) == list(range(n_slab))


def test_prepare_atoms_for_local_relax_attaches_fixatoms() -> None:
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 10], pbc=True)
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=True)
    cand = slab + ads
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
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
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 15], pbc=[True, True, False])
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    ads = Atoms("Pt", positions=[[0.0, 0.0, 5.0]], cell=slab.cell, pbc=slab.pbc)
    buckled = slab + ads
    # Pull one top-layer atom (index 5) up by 1.0 Å (> layer threshold 0.4 Å),
    # simulating relaxation / NEB surface buckling.
    bpos = buckled.get_positions()
    bpos[5, 2] += 1.0
    buckled.set_positions(bpos)

    attach_slab_constraints_from_surface_config(buckled, cfg)
    assert _fix_indices(buckled) == [0, 1, 2, 3]


def test_prepare_atoms_for_local_relax_keeps_buckled_top_layer_mobile_with_omitted_lengths() -> (
    None
):
    """Buckled top-layer atom (> 0.5 Å) stays co-mobile and omitted fragment lengths work."""
    pos = _three_layer_slab_positions()
    slab = Atoms("Pt6", positions=pos, cell=[10, 10, 15], pbc=[True, True, False])
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    oh = Atoms(
        "OH",
        positions=[[0.0, 0.0, 4.0], [0.0, 0.0, 4.96]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    buckled = slab + oh
    bpos = buckled.get_positions()
    bpos[5, 2] += 0.8  # > 0.5 Å buckling on one top-layer atom
    buckled.set_positions(bpos)

    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[],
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
    # Both top-layer atoms (4 and 5) remain mobile; only bottom 2 layers (0..3) fixed.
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
