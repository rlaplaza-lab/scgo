"""Tests for supported-cluster deposit, slab-first prefix, and mobile symbol validation."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import graphene

from scgo.exceptions import SCGOValidationError
from scgo.initialization.geometry_helpers import get_covalent_radius
from scgo.metadata.atoms import set_tags
from scgo.surface.constraints import attach_slab_constraints_from_surface_config
from scgo.surface.layers import slab_exposed_top_layer_indices
from scgo.surface.presets import make_graphite_surface_config
from scgo.surface.validation import (
    _mobile_indices_touch_slab,
    resolve_slab_stacking_cutoff,
    validate_stored_mobile_partition_metadata,
    validate_stored_slab_adsorbate_metadata,
    validate_supported_cluster_deposit,
    validate_surface_config_slab_prefix,
)
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    validate_structure_for_system_type,
)
from scgo.system_types.validation import (
    validate_mobile_symbols_match_adsorbate_definition,
)
from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc, slab_surface_extreme
from scgo.utils.geometry_math import pairwise_distances
from tests.helpers import build_pt111_slab, make_pt111_surface_config


def _z(pt_slab: Atoms) -> float:
    return slab_surface_extreme(pt_slab, 2, upper=True)


def _combined_with_mobile(pt_slab: Atoms, mobile_positions: list[list[float]]) -> Atoms:
    ads = Atoms(
        symbols=["Pt"] * len(mobile_positions),
        positions=mobile_positions,
        cell=pt_slab.cell,
        pbc=pt_slab.pbc,
    )
    return concatenate_inherit_cell_pbc(pt_slab, ads)


def _combined_core_ads_mobile(
    pt_slab: Atoms,
    core_positions: list[list[float]],
    ads_positions: list[list[float]],
    *,
    core_symbols: list[str] | None = None,
    ads_symbols: list[str] | None = None,
) -> Atoms:
    core_syms = core_symbols or ["Pt"] * len(core_positions)
    ads_syms = ads_symbols or ["O"] * len(ads_positions)
    mobile = Atoms(
        symbols=core_syms + ads_syms,
        positions=core_positions + ads_positions,
        cell=pt_slab.cell,
        pbc=pt_slab.pbc,
    )
    return concatenate_inherit_cell_pbc(pt_slab, mobile)


def _top_xy(pt_slab: Atoms) -> np.ndarray:
    """In-plane coordinates of the top slab layer."""
    z = _z(pt_slab)
    pos = pt_slab.get_positions()
    return pos[pos[:, 2] > z - 0.3, :2]


def _build_single(pt_slab: Atoms, offsets: list[tuple[float, float, float]]) -> Atoms:
    z = _z(pt_slab)
    positions = [[x, y, z + dz] for (x, y, dz) in offsets]
    return _combined_with_mobile(pt_slab, positions)


def _build_core_ads(
    pt_slab: Atoms,
    core_offsets: list[tuple[float, float, float]],
    ads_offsets: list[tuple[float, float, float]],
    core_symbols: list[str],
    ads_symbols: list[str],
) -> Atoms:
    z = _z(pt_slab)
    core = [[x, y, z + dz] for (x, y, dz) in core_offsets]
    ads = [[x, y, z + dz] for (x, y, dz) in ads_offsets]
    return _combined_core_ads_mobile(
        pt_slab, core, ads, core_symbols=core_symbols, ads_symbols=ads_symbols
    )


# (id, builder, flags, expected_ok, expected_message_substr_or_None)
FLAG_MATRIX = [
    (
        "typical_deposit",
        lambda s: _build_single(s, [(0.0, 0.0, 2.0)]),
        {},
        True,
        None,
    ),
    (
        "rejects_no_surface_contact",
        lambda s: _build_single(s, [(0.0, 0.0, 12.0)]),
        {},
        False,
        "No mobile-slab contact",
    ),
    (
        "rejects_disconnected_adsorbate",
        lambda s: _build_single(s, [(0.0, 0.0, 2.0), (0.0, 0.0, 4.0), (5.0, 5.0, 2.0)]),
        {},
        False,
        "Mobile-region validation failed",
    ),
    (
        "rejects_penetration",
        lambda s: _build_single(s, [(0.0, 0.0, -1.0)]),
        {},
        False,
        "penetrates",
    ),
    (
        "fragmentation_accepts_two_slab_bound_core_subgroups",
        lambda s: _build_single(
            s,
            [
                (float(_top_xy(s)[0, 0]), float(_top_xy(s)[0, 1]), 2.3),
                (float(_top_xy(s)[0, 0]), float(_top_xy(s)[0, 1]), 4.6),
                (float(_top_xy(s)[-1, 0]), float(_top_xy(s)[-1, 1]), 2.3),
                (float(_top_xy(s)[-1, 0]), float(_top_xy(s)[-1, 1]), 4.6),
            ],
        ),
        {"allow_cluster_fragmentation": True},
        True,
        None,
    ),
    (
        "fragmentation_rejects_adsorbate_only_subgroup",
        lambda s: _build_core_ads(
            s,
            [(0.0, 0.0, 2.0), (0.0, 0.0, 4.0)],
            [(5.0, 5.0, 2.0), (5.0, 5.0, 4.0)],
            ["Pt", "Pt"],
            ["O", "O"],
        ),
        {
            "n_core_mobile": 2,
            "allow_cluster_fragmentation": True,
            "allow_adsorbate_surface_detachment": False,
        },
        False,
        "adsorbate-only",
    ),
    (
        "both_relaxations_reject_subgroup_not_touching_slab",
        lambda s: _build_single(
            s,
            [(0.0, 0.0, 2.0), (0.0, 0.0, 4.0), (5.0, 5.0, 12.0), (5.0, 5.0, 14.0)],
        ),
        {
            "allow_cluster_fragmentation": True,
            "allow_adsorbate_surface_detachment": True,
        },
        False,
        "Every mobile subgroup must touch the slab",
    ),
    (
        "detachment_accepts_detached_ads_on_slab",
        lambda s: _build_core_ads(
            s,
            [
                (float(_top_xy(s)[0, 0]), float(_top_xy(s)[0, 1]), 2.3),
                (float(_top_xy(s)[0, 0]), float(_top_xy(s)[0, 1]), 4.6),
            ],
            [
                (float(_top_xy(s)[-1, 0]), float(_top_xy(s)[-1, 1]), 1.7),
                (float(_top_xy(s)[-1, 0]) + 1.2, float(_top_xy(s)[-1, 1]), 1.7),
            ],
            ["Pt", "Pt"],
            ["O", "O"],
        ),
        {
            "n_core_mobile": 2,
            "allow_cluster_fragmentation": False,
            "allow_adsorbate_surface_detachment": True,
        },
        True,
        None,
    ),
    (
        "detachment_rejects_multiple_core_subgroups",
        lambda s: _build_single(
            s,
            [(0.0, 0.0, 2.0), (0.0, 0.0, 4.0), (5.0, 5.0, 2.0), (5.0, 5.0, 4.0)],
        ),
        {
            "allow_cluster_fragmentation": False,
            "allow_adsorbate_surface_detachment": True,
        },
        False,
        "Exactly one core-connected mobile component",
    ),
]


@pytest.mark.parametrize("case", FLAG_MATRIX, ids=[c[0] for c in FLAG_MATRIX])
def test_validate_supported_cluster_deposit_flag_matrix(
    pt_slab_small: Atoms, case: Any
) -> None:
    """Parametrized matrix over mobile layouts and contact/connectivity flags."""
    _name, build, flags, expect_ok, expect_msg = case
    n_slab = len(pt_slab_small)
    combined = build(pt_slab_small)
    call_flags = dict(flags)
    policy_keys = (
        "allow_cluster_fragmentation",
        "allow_adsorbate_surface_detachment",
    )
    policy_kwargs = {
        key: call_flags.pop(key) for key in policy_keys if key in call_flags
    }
    ok, msg = validate_supported_cluster_deposit(
        combined,
        n_slab,
        surface_normal_axis=2,
        use_mic=False,
        validation=StructureValidationPolicy(**policy_kwargs),
        **call_flags,
    )
    if expect_ok:
        assert ok, msg
    else:
        assert not ok
        if expect_msg is not None:
            assert expect_msg.lower() in msg.lower(), msg


def test_validate_structure_for_system_type_respects_connectivity_flags() -> None:
    surface_config = make_pt111_surface_config(
        size=(4, 4, 2), vacuum=6.0, comparator_use_mic=False
    )
    wide_slab = surface_config.slab
    n_slab = len(wide_slab)
    z_top = slab_surface_extreme(wide_slab, 2, upper=True)
    cell_arr = wide_slab.cell.array
    xy_a = np.zeros(2, dtype=float)
    xy_b = (0.5 * cell_arr[0] + 0.5 * cell_arr[1])[:2]
    combined = _combined_with_mobile(
        wide_slab,
        [
            [float(xy_a[0]), float(xy_a[1]), z_top + 2.3],
            [float(xy_a[0]), float(xy_a[1]), z_top + 4.6],
            [float(xy_b[0]), float(xy_b[1]), z_top + 2.3],
            [float(xy_b[0]), float(xy_b[1]), z_top + 4.6],
        ],
    )

    with pytest.raises(SCGOValidationError, match="Mobile-region validation failed"):
        validate_structure_for_system_type(
            combined,
            system_type="surface_cluster",
            surface_config=surface_config,
            n_slab=n_slab,
            validation=StructureValidationPolicy(
                allow_cluster_fragmentation=False,
                allow_adsorbate_surface_detachment=False,
            ),
        )

    validate_structure_for_system_type(
        combined,
        system_type="surface_cluster",
        surface_config=surface_config,
        n_slab=n_slab,
        validation=StructureValidationPolicy(
            allow_cluster_fragmentation=True,
            allow_adsorbate_surface_detachment=False,
        ),
    )


def _slab_with_buried_atom() -> Atoms:
    """Three-atom slab: two spread-out surface atoms plus one buried atom.

    A mobile atom placed over the middle is within bonding distance of the
    buried atom only; the surface (top-layer) atoms are too far away.
    """
    return Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.0, -3.0]],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )


def test_contact_with_buried_slab_atom_is_rejected_in_both_paths() -> None:
    """Bonding a buried slab atom is not slab contact, split path included."""
    slab = _slab_with_buried_atom()
    mobile = Atoms(
        "Pt2",
        positions=[[5.0, 0.0, 0.5], [5.0, 0.0, 3.0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = concatenate_inherit_cell_pbc(slab, mobile)

    ok_strict, msg_strict = validate_supported_cluster_deposit(
        combined,
        len(slab),
        surface_normal_axis=2,
        use_mic=False,
    )
    assert not ok_strict
    assert "No mobile-slab contact" in msg_strict

    ok_split, msg_split = validate_supported_cluster_deposit(
        combined,
        len(slab),
        surface_normal_axis=2,
        use_mic=False,
        validation=StructureValidationPolicy(
            allow_cluster_fragmentation=True,
            allow_adsorbate_surface_detachment=True,
        ),
    )
    assert not ok_split
    assert "Every mobile subgroup must touch the slab" in msg_split


def test_two_and_three_atom_disconnected_mobile_share_one_message() -> None:
    """``n_ads == 2`` must use the same connectivity owner (and text) as ``n_ads == 3``."""
    slab = _slab_with_buried_atom()
    two = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 2.0], [10.0, 0.0, 2.0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    three = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 2.0], [0.0, 0.0, 4.4], [10.0, 0.0, 2.0]],
        cell=slab.cell,
        pbc=slab.pbc,
    )

    messages = []
    for mobile in (two, three):
        ok, msg = validate_supported_cluster_deposit(
            concatenate_inherit_cell_pbc(slab, mobile),
            len(slab),
            surface_normal_axis=2,
            use_mic=False,
        )
        assert not ok
        messages.append(msg)

    assert all(m.startswith("Mobile-region validation failed: ") for m in messages)
    assert all("not connected" in m for m in messages)


@pytest.mark.parametrize("enforce_integrity", [True, False])
def test_validate_supported_cluster_deposit_dissociation_integrity_toggle(
    pt_slab_small: Atoms, enforce_integrity: bool
) -> None:
    n_slab = len(pt_slab_small)
    z_top = slab_surface_extreme(pt_slab_small, 2, upper=True)
    xy = _top_xy(pt_slab_small)
    combined = _combined_core_ads_mobile(
        pt_slab_small,
        [
            [float(xy[1, 0]), float(xy[1, 1]), z_top + 2.3],
            [float(xy[1, 0]), float(xy[1, 1]), z_top + 4.6],
        ],
        [
            [float(xy[0, 0]), float(xy[0, 1]), z_top + 2.0],
            [float(xy[0, 0]), float(xy[0, 1]), z_top + 2.97],
            [float(xy[-1, 0]), float(xy[-1, 1]), z_top + 2.0],
            [float(xy[2, 0]), float(xy[2, 1]), z_top + 1.8],
        ],
        core_symbols=["Pt", "Pt"],
        ads_symbols=["O", "H", "O", "H"],
    )
    ok, msg = validate_supported_cluster_deposit(
        combined,
        n_slab,
        surface_normal_axis=2,
        use_mic=False,
        n_core_mobile=2,
        adsorbate_fragment_lengths=[2, 2],
        validation=StructureValidationPolicy(
            allow_cluster_fragmentation=True,
            allow_adsorbate_surface_detachment=True,
            enforce_adsorbate_subgraph_integrity=enforce_integrity,
        ),
    )
    if enforce_integrity:
        assert not ok and "fragment integrity check failed" in msg
    else:
        assert ok, msg


def test_validate_supported_cluster_deposit_rejects_cross_fragment_adsorbate_bonding(
    pt_slab_small: Atoms,
) -> None:
    n_slab = len(pt_slab_small)
    z_top = slab_surface_extreme(pt_slab_small, 2, upper=True)
    combined = _combined_core_ads_mobile(
        pt_slab_small,
        [[0.0, 0.0, z_top + 2.0], [0.0, 0.0, z_top + 4.0]],
        [
            [2.2, 0.4, z_top + 1.5],  # O (fragment 0)
            [2.2, 0.4, z_top + 2.46],  # H (fragment 0) connected
            [3.0, 0.4, z_top + 1.5],  # H (fragment 1) bonded to O (unwanted merge)
        ],
        core_symbols=["Pt", "Pt"],
        ads_symbols=["O", "H", "H"],
    )
    ok, msg = validate_supported_cluster_deposit(
        combined,
        n_slab,
        surface_normal_axis=2,
        use_mic=False,
        n_core_mobile=2,
        adsorbate_fragment_lengths=[2, 1],
        validation=StructureValidationPolicy(
            allow_cluster_fragmentation=True,
            allow_adsorbate_surface_detachment=True,
        ),
    )
    assert not ok
    assert "bonded to fragment" in msg


def _assert_mobile_touch_matches_bruteforce(
    combined: Atoms, n_slab: int, cf: float
) -> bool:
    mobile_global = [n_slab]
    touches, min_dist = _mobile_indices_touch_slab(
        combined,
        n_slab,
        mobile_global,
        connectivity_factor=cf,
        use_mic=True,
        surface_normal_axis=2,
    )
    top_idx = slab_exposed_top_layer_indices(combined[:n_slab], 2)
    in_plane_pbc = np.asarray(combined.pbc, dtype=bool).copy()
    in_plane_pbc[2] = False
    dist = pairwise_distances(
        combined.get_positions()[mobile_global],
        combined.get_positions()[top_idx],
        cell=combined.cell,
        pbc=in_plane_pbc,
        use_mic=True,
    )
    symbols = combined.get_chemical_symbols()
    r_m = np.array([get_covalent_radius(symbols[i]) for i in mobile_global])
    r_s = np.array([get_covalent_radius(symbols[j]) for j in top_idx])
    ref_touch = bool(np.any(dist <= (r_m[:, None] + r_s[None, :]) * cf))
    assert touches is ref_touch
    assert min_dist == pytest.approx(float(np.min(dist)), abs=1e-9)
    return touches


def test_mobile_touch_slab_kdtree_matches_bruteforce() -> None:
    slab = Atoms(
        "Cu8",
        positions=[
            [x, y, z] for z in (0.0, 1.8) for y in (0.0, 1.8) for x in (0.0, 1.8)
        ],
        cell=[3.6, 3.6, 3.6],
        pbc=[True, True, True],
    )
    combined = slab + Atoms("Cu", positions=[[0.9, 0.9, 2.3]])
    combined.center(vacuum=0.0)
    _assert_mobile_touch_matches_bruteforce(combined, len(slab), cf=1.4)


@pytest.mark.parametrize(
    "slab_builder",
    [
        lambda: graphene(size=(3, 3, 1), vacuum=10.0),
        lambda: build_pt111_slab(
            size=(3, 3, 2), vacuum=10.0, pbc=(True, True, False), orthogonal=False
        ),
    ],
    ids=["graphene_120deg", "fcc111_60deg"],
)
def test_mobile_touch_slab_mic_non_orthogonal_and_unwrapped(
    slab_builder: Callable[[], Atoms],
) -> None:
    """Non-orthogonal cells and unwrapped coordinates >= 1 cell match exact MIC."""
    slab = slab_builder()
    cell = np.asarray(slab.cell, dtype=float)
    z_top = slab_surface_extreme(slab, 2, upper=True)
    anchor_xy = slab.get_positions()[-1, :2]
    unwrapped_mob_pos = (
        np.array([anchor_xy[0] + 0.25, anchor_xy[1] - 0.15, z_top + 1.8])
        + 4.0 * cell[0]
        - 3.0 * cell[1]
    )
    shifted_slab = slab.copy()
    shifted_slab.set_positions(
        shifted_slab.get_positions() - 2.0 * cell[0] + 5.0 * cell[1]
    )
    mobile = Atoms("Pt", positions=[unwrapped_mob_pos], cell=slab.cell, pbc=slab.pbc)
    combined = concatenate_inherit_cell_pbc(shifted_slab, mobile)
    assert _assert_mobile_touch_matches_bruteforce(combined, len(shifted_slab), cf=1.25)


def test_validation_edge_cases_n_slab_empty_top_and_stored_mobile_metadata() -> None:
    atoms = Atoms("Pt2O", positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 2.0]])
    ok, msg = validate_supported_cluster_deposit(atoms, 0, surface_normal_axis=2)
    assert not ok and "Invalid n_slab=0" in msg

    # Empty precomputed_top_slab_idx falls back to slab_top without crashing on argmin.
    ok_empty, msg_empty = validate_supported_cluster_deposit(
        atoms, 2, surface_normal_axis=2, precomputed_top_slab_idx=[]
    )
    assert not ok_empty and "No mobile-slab contact" in msg_empty

    for tag_kw, match in (
        (
            {
                "system_type": "gas_cluster_adsorbate",
                "n_core_atoms": -1,
                "n_adsorbate_fragment_atoms": 1,
            },
            "n_core_atoms >= 0",
        ),
        (
            {
                "system_type": "surface_cluster_adsorbate",
                "n_slab_atoms": 0,
                "n_core_atoms": 2,
                "n_adsorbate_fragment_atoms": 1,
            },
            "n_slab_atoms > 0",
        ),
        (
            {
                "system_type": "gas_cluster_adsorbate",
                "n_core_atoms": 1,
                "n_adsorbate_fragment_atoms": 1,
            },
            "does not match",
        ),
        (
            {
                "system_type": "gas_cluster_adsorbate",
                "n_core_atoms": 2,
                "n_adsorbate_fragment_atoms": 1,
                "adsorbate_fragment_chemical_symbols_json": '["H"]',
            },
            "adsorbate_fragment_chemical_symbols_json",
        ),
    ):
        cand = atoms.copy()
        set_tags(cand, **tag_kw)
        with pytest.raises(SCGOValidationError, match=match):
            validate_stored_mobile_partition_metadata(cand)


def test_validate_supported_cluster_deposit_exempts_intra_fragment_rigid_n2(
    pt_slab_small: Atoms,
) -> None:
    """Rigid N2 (1.10 A < 0.90 * 1.42 A) passes at high min_distance_factor when fragment_lengths is set."""
    z_top = _z(pt_slab_small)
    xy = _top_xy(pt_slab_small)
    n2_mobile = Atoms(
        "N2",
        positions=[
            [float(xy[0, 0]), float(xy[0, 1]), z_top + 2.0],
            [float(xy[0, 0]), float(xy[0, 1]), z_top + 3.10],
        ],
        cell=pt_slab_small.cell,
        pbc=pt_slab_small.pbc,
    )
    combined = concatenate_inherit_cell_pbc(pt_slab_small, n2_mobile)
    ok, msg = validate_supported_cluster_deposit(
        combined,
        len(pt_slab_small),
        surface_normal_axis=2,
        use_mic=True,
        min_distance_factor=0.90,
        n_core_mobile=0,
        adsorbate_fragment_lengths=[2],
    )
    assert ok, msg
    # Inter-fragment clash between two separate N atoms at 1.10 A is still rejected.
    ok_inter, msg_inter = validate_supported_cluster_deposit(
        combined,
        len(pt_slab_small),
        surface_normal_axis=2,
        use_mic=True,
        min_distance_factor=0.90,
        n_core_mobile=0,
        adsorbate_fragment_lengths=[1, 1],
    )
    assert not ok_inter and "Atomic clashes detected" in msg_inter


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("valid", None),
        ("swapped", "Slab-first ordering contract"),
        ("short", "at least"),
    ],
)
def test_validate_surface_config_slab_prefix_matrix(
    mode: str, match: str | None
) -> None:
    cfg = make_pt111_surface_config(size=(2, 2, 1), vacuum=6.0)
    slab = cfg.slab
    ads = Atoms("Au", positions=[[1.0, 1.0, 8.0]], cell=slab.cell, pbc=slab.pbc)
    if mode == "valid":
        validate_surface_config_slab_prefix(
            concatenate_inherit_cell_pbc(slab, ads), cfg
        )
    else:
        bad = (
            ads + slab.copy()
            if mode == "swapped"
            else Atoms("Pt", positions=[[0.0, 0.0, 0.0]], cell=slab.cell, pbc=slab.pbc)
        )
        with pytest.raises(SCGOValidationError, match=match):
            validate_surface_config_slab_prefix(bad, cfg)


def test_attach_slab_constraints_from_surface_config_validates_first() -> None:
    cfg = make_pt111_surface_config(size=(2, 2, 1), vacuum=6.0)
    slab = cfg.slab
    ads = Atoms("Au", positions=[[1.0, 1.0, 8.0]], cell=slab.cell, pbc=slab.pbc)
    bad = ads + slab.copy()
    with pytest.raises(SCGOValidationError, match="Slab-first ordering contract"):
        attach_slab_constraints_from_surface_config(bad, cfg)


def test_validate_stored_slab_adsorbate_metadata_with_json() -> None:
    slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=(True, True, False))
    ads = Atoms("Cu", positions=[[1.0, 1.0, 8.0]], cell=slab.cell, pbc=slab.pbc)
    combined = concatenate_inherit_cell_pbc(slab, ads)
    syms = slab.get_chemical_symbols()
    set_tags(
        combined,
        n_slab_atoms=len(slab),
        system_type="surface_cluster_adsorbate",
        slab_chemical_symbols_json=json.dumps(syms),
    )
    validate_stored_slab_adsorbate_metadata(combined)

    combined2 = combined.copy()
    nums = combined2.get_atomic_numbers()
    nums[0] = 79  # Au vs Pt
    combined2.set_atomic_numbers(nums)
    with pytest.raises(SCGOValidationError, match="slab_chemical_symbols_json"):
        validate_stored_slab_adsorbate_metadata(combined2)


def test_validate_stored_slab_adsorbate_metadata_fails_closed_without_json() -> None:
    slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=(True, True, False))
    ads = Atoms("Cu", positions=[[1.0, 1.0, 8.0]], cell=slab.cell, pbc=slab.pbc)
    combined = concatenate_inherit_cell_pbc(slab, ads)
    set_tags(
        combined,
        n_slab_atoms=len(slab),
        system_type="surface_cluster_adsorbate",
    )
    with pytest.raises(SCGOValidationError, match="slab_chemical_symbols_json"):
        validate_stored_slab_adsorbate_metadata(combined)


def test_metadata_validation_keeps_adsorbate_order_for_pt5_two_oh() -> None:
    slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=(True, True, False))
    ads = Atoms(
        "Pt5OHOH",
        positions=[
            [1.0, 1.0, 8.0],
            [2.0, 1.0, 8.2],
            [3.0, 1.0, 8.4],
            [1.5, 2.0, 8.6],
            [2.5, 2.0, 8.8],
            [1.2, 1.2, 9.3],
            [1.6, 1.2, 9.7],
            [2.2, 1.2, 9.4],
            [2.6, 1.2, 9.8],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = concatenate_inherit_cell_pbc(slab, ads)
    set_tags(
        combined,
        n_slab_atoms=len(slab),
        n_core_atoms=5,
        n_adsorbate_fragment_atoms=4,
        system_type="surface_cluster_adsorbate",
        slab_chemical_symbols_json=json.dumps(slab.get_chemical_symbols()),
        core_chemical_symbols_json=json.dumps(["Pt"] * 5),
        adsorbate_fragment_chemical_symbols_json=json.dumps(["O", "H", "O", "H"]),
    )
    validate_stored_slab_adsorbate_metadata(combined)
    validate_stored_mobile_partition_metadata(combined)

    swapped = combined.copy()
    syms = swapped.get_chemical_symbols()
    syms[-2], syms[-1] = syms[-1], syms[-2]
    swapped.set_chemical_symbols(syms)
    with pytest.raises(
        SCGOValidationError, match="adsorbate_fragment_chemical_symbols_json"
    ):
        validate_stored_mobile_partition_metadata(swapped)


def _def_pt5_oh() -> AdsorbateDefinition:
    return AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
    )


def _well_spaced_pt5_oh_positions() -> np.ndarray:
    o_pos = np.array([1.0, 0.5, 3.2])
    h_pos = o_pos + np.array([0.0, 0.0, 0.95])
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [2.6, 0.0, 0.0],
            [0.0, 2.8, 0.0],
            [2.6, 2.8, 0.0],
            [1.3, 1.4, 2.0],
            o_pos,
            h_pos,
        ],
        dtype=float,
    )


@pytest.mark.parametrize(
    ("with_slab", "formula", "ads_syms", "expect_ok"),
    [
        (False, "Pt5OH", ["O", "H"], True),
        (False, "OHPt5", ["O", "H"], False),
        (True, "Pt5OHOH", ["O", "H", "O", "H"], True),
        (True, "OHOHPt5", ["O", "H", "O", "H"], False),
    ],
)
def test_validate_mobile_symbols_match_matrix(
    with_slab: bool, formula: str, ads_syms: list[str], expect_ok: bool
) -> None:
    ad_def = AdsorbateDefinition(core_symbols=["Pt"] * 5, adsorbate_symbols=ads_syms)
    if with_slab:
        slab = build_pt111_slab(size=(2, 2, 1), vacuum=6.0, pbc=(True, True, False))
        mobile = Atoms(
            formula,
            positions=[[1.0, 1.0, 10.0 + 0.2 * i] for i in range(5 + len(ads_syms))],
            cell=slab.get_cell(),
            pbc=slab.get_pbc(),
        )
        atoms, n_s = concatenate_inherit_cell_pbc(slab, mobile), len(slab)
    else:
        atoms = Atoms(
            formula,
            positions=[[0, 0, 0]] * (5 + len(ads_syms)),
            cell=[20, 20, 20],
            pbc=False,
        )
        n_s = 0
    if expect_ok:
        validate_mobile_symbols_match_adsorbate_definition(atoms, n_s, ad_def)
    else:
        with pytest.raises(SCGOValidationError, match="Mobile symbols mismatch"):
            validate_mobile_symbols_match_adsorbate_definition(atoms, n_s, ad_def)


def test_validate_structure_gas_adsorbate_accepts() -> None:
    positions = _well_spaced_pt5_oh_positions()
    atoms = Atoms(
        "Pt5OH",
        positions=positions,
        cell=[24, 24, 24],
        pbc=False,
    )
    validate_structure_for_system_type(
        atoms,
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=_def_pt5_oh(),
    )

    broken_oh = atoms.copy()
    broken_oh.positions[6] += np.array([0.0, 0.0, 5.0])
    with pytest.raises(SCGOValidationError, match="not connected"):
        validate_structure_for_system_type(
            broken_oh,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=_def_pt5_oh(),
        )

    wrong_order = atoms[[5, 6, 0, 1, 2, 3, 4]]
    with pytest.raises(SCGOValidationError, match="Mobile symbols mismatch"):
        validate_structure_for_system_type(
            wrong_order,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=_def_pt5_oh(),
        )


def test_graphite_physisorbed_deposit_validation_and_narrow_cell_mic() -> None:
    """Physisorbed Pt cluster on graphite validates; narrow-cell MIC finds contact."""
    g_cfg = make_graphite_surface_config(slab_layers=2, slab_repeat_xy=3)
    slab = g_cfg.slab.copy()
    z_top = float(slab.positions[:, 2].max())
    # Place Pt2 at 3.1 A above graphite (vdW physisorption, beyond Pt-C covalent ~2.54 A).
    cluster = Atoms("Pt2", positions=[[1.5, 1.5, z_top + 3.1], [4.0, 1.5, z_top + 3.1]])
    combined = slab + cluster
    validate_structure_for_system_type(
        combined,
        system_type="surface_cluster",
        surface_config=g_cfg,
        n_slab=len(slab),
    )

    # Narrow cell with x-altitude = 1.5 A < 2.5 A cutoff: mobile atom shifted by
    # +3.0 A (2 images away) must fail with use_mic=False and touch with use_mic=True.
    narrow_slab = Atoms(
        "Pt",
        positions=[[0.0, 0.0, 0.0]],
        cell=[1.5, 10.0, 12.0],
        pbc=(True, True, False),
    )
    narrow_combined = narrow_slab + Atoms("Pt", positions=[[3.0, 0.0, 2.4]])
    touches_nomic, _ = _mobile_indices_touch_slab(
        narrow_combined,
        1,
        [1],
        connectivity_factor=1.2,
        use_mic=False,
        surface_normal_axis=2,
    )
    assert touches_nomic is False
    touches, _d = _mobile_indices_touch_slab(
        narrow_combined,
        1,
        [1],
        connectivity_factor=1.2,
        use_mic=True,
        surface_normal_axis=2,
    )
    assert touches is True

    # 3D-PBC vacuum wrap-around must NOT fabricate bonds across the surface-normal axis.
    pbc3_slab = Atoms(
        "Pt4",
        positions=[[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [0.0, 2.7, 0.0], [2.7, 2.7, 0.0]],
        cell=[5.4, 5.4, 8.0],
        pbc=(True, True, True),
    )
    pbc3_combined = pbc3_slab + Atoms(
        "PtO", positions=[[0.0, 0.0, 2.4], [0.0, 0.0, 8.4]]
    )
    ok_pbc3, _msg_pbc3 = validate_supported_cluster_deposit(
        pbc3_combined,
        len(pbc3_slab),
        surface_normal_axis=2,
        use_mic=True,
        connectivity_factor=1.2,
    )
    assert ok_pbc3 is False


def test_resolve_slab_stacking_cutoff_metallic_requires_physisorbed_height_min(
    pt_slab_small: Atoms,
) -> None:
    """Metallic Pt(111) keeps None for covalent height_min; height_min > cov triggers vdW."""
    assert (
        resolve_slab_stacking_cutoff(
            pt_slab_small,
            surface_normal_axis=2,
            connectivity_factor=1.2,
            use_mic=True,
            mobile_symbols=["Pt"],
            adsorption_height_min=1.5,
        )
        is None
    )
    cutoff = resolve_slab_stacking_cutoff(
        pt_slab_small,
        surface_normal_axis=2,
        connectivity_factor=1.2,
        use_mic=True,
        mobile_symbols=["Pt"],
        adsorption_height_min=4.0,
    )
    assert cutoff is not None and cutoff > 4.0


def test_physisorbed_adsorbate_only_vs_detached_ads_on_vdw_slab() -> None:
    """n_core_mobile=0 honors slab_stacking_cutoff_a; detached ads with n_core_mobile>0 require covalent contact."""
    g_cfg = make_graphite_surface_config(slab_layers=2, slab_repeat_xy=3)
    slab = g_cfg.slab.copy()
    n_slab = len(slab)
    z_top = float(slab.positions[:, 2].max())
    cell_arr = slab.cell.array
    xy_a = np.zeros(2, dtype=float)
    xy_b = (0.5 * cell_arr[0] + 0.5 * cell_arr[1])[:2]

    stack_cut = resolve_slab_stacking_cutoff(
        slab,
        surface_normal_axis=2,
        connectivity_factor=1.2,
        use_mic=True,
        mobile_symbols=["O", "H"],
    )
    assert stack_cut is not None and stack_cut > 3.1

    # Pure adsorbate-only (n_core_mobile=0): two physisorbed OH molecules at 3.0 A above graphite.
    ads_only_mobile = Atoms(
        "OHOH",
        positions=[
            [float(xy_a[0]), float(xy_a[1]), z_top + 3.0],
            [float(xy_a[0]), float(xy_a[1]), z_top + 3.97],
            [float(xy_b[0]), float(xy_b[1]), z_top + 3.0],
            [float(xy_b[0]), float(xy_b[1]), z_top + 3.97],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    ok_ads_only, msg_ads_only = validate_supported_cluster_deposit(
        concatenate_inherit_cell_pbc(slab, ads_only_mobile),
        n_slab,
        surface_normal_axis=2,
        use_mic=True,
        n_core_mobile=0,
        adsorbate_fragment_lengths=[2, 2],
        validation=StructureValidationPolicy(allow_adsorbate_surface_detachment=True),
        slab_stacking_cutoff_a=stack_cut,
    )
    assert ok_ads_only, msg_ads_only

    # With a metal core (n_core_mobile > 0), a detached ads_only subgroup at vdW distance (3.0 A)
    # still requires covalent slab contact and must be rejected.
    core_and_detached_ads = Atoms(
        "Pt2OH",
        positions=[
            [float(xy_a[0]), float(xy_a[1]), z_top + 3.0],
            [float(xy_a[0]) + 2.5, float(xy_a[1]), z_top + 3.0],
            [float(xy_b[0]), float(xy_b[1]), z_top + 3.0],
            [float(xy_b[0]), float(xy_b[1]), z_top + 3.97],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    ok_detached, msg_detached = validate_supported_cluster_deposit(
        concatenate_inherit_cell_pbc(slab, core_and_detached_ads),
        n_slab,
        surface_normal_axis=2,
        use_mic=True,
        n_core_mobile=2,
        adsorbate_fragment_lengths=[2],
        validation=StructureValidationPolicy(allow_adsorbate_surface_detachment=True),
        slab_stacking_cutoff_a=stack_cut,
    )
    assert not ok_detached
    assert "Every mobile subgroup must touch the slab" in msg_detached


def test_check_mobile_self_clash_rejects_malformed_fragment_lengths(
    pt_slab_small: Atoms,
) -> None:
    """Malformed adsorbate_fragment_lengths must fail validation instead of being swallowed."""
    z_top = _z(pt_slab_small)
    xy = _top_xy(pt_slab_small)
    oh_mobile = Atoms(
        "OH",
        positions=[
            [float(xy[0, 0]), float(xy[0, 1]), z_top + 2.0],
            [float(xy[0, 0]), float(xy[0, 1]), z_top + 2.97],
        ],
        cell=pt_slab_small.cell,
        pbc=pt_slab_small.pbc,
    )
    combined = concatenate_inherit_cell_pbc(pt_slab_small, oh_mobile)
    ok, msg = validate_supported_cluster_deposit(
        combined,
        len(pt_slab_small),
        surface_normal_axis=2,
        use_mic=True,
        n_core_mobile=0,
        adsorbate_fragment_lengths=[0],
    )
    assert not ok
    assert "positive" in msg.lower()


def test_detect_vdw_layered_slab_monolayer_tmd_doped_graphene_and_metal_rejection() -> (
    None
):
    """Monolayer TMDs and lightly doped graphene are vdW-layered; metal monolayers are not."""
    from ase.build import fcc111, mx2

    from scgo.surface.validation import _detect_vdw_layered_slab

    mos2 = mx2("MoS2", size=(2, 2, 1), vacuum=10.0)
    is_vdw_tmd, interlayer_tmd = _detect_vdw_layered_slab(
        mos2,
        surface_normal_axis=2,
        connectivity_factor={"Mo": 1.25, "S": 1.2},
        use_mic=True,
    )
    assert is_vdw_tmd is True
    assert interlayer_tmd is None
    tmd_cut = resolve_slab_stacking_cutoff(
        mos2,
        surface_normal_axis=2,
        connectivity_factor=1.2,
        use_mic=True,
        mobile_symbols=["Pt"],
    )
    assert tmd_cut is not None and tmd_cut > 3.0

    doped_gr = graphene(size=(3, 3, 1), vacuum=10.0)
    doped_gr.symbols[0] = "P"
    assert _detect_vdw_layered_slab(
        doped_gr, surface_normal_axis=2, connectivity_factor=1.2, use_mic=True
    ) == (True, None)

    doped_mos2 = mx2(
        formula="MoS2", kind="2H", a=3.18, thickness=3.19, size=(3, 3, 1), vacuum=10.0
    )
    doped_mos2.symbols[0] = "Co"
    assert _detect_vdw_layered_slab(
        doped_mos2, surface_normal_axis=2, connectivity_factor=1.2, use_mic=True
    ) == (True, None)

    for metal in ("Pt", "Au", "Cu"):
        mono = fcc111(metal, size=(3, 3, 1), vacuum=10.0)
        assert _detect_vdw_layered_slab(
            mono, surface_normal_axis=2, connectivity_factor=1.2, use_mic=True
        ) == (False, None)


def test_validate_supported_cluster_deposit_default_n_core_mobile_with_fragments() -> (
    None
):
    """Default n_core_mobile=None infers n_core from adsorbate_fragment_lengths."""
    from ase.build import fcc111

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0)
    slab.pbc = [True, True, False]
    top_pos = slab.positions[int(np.argmax(slab.positions[:, 2]))]
    # Rigid N2 (1.10 A < 0.85 * 1.42 A) adsorbed directly on slab (n_core=0).
    n2 = Atoms(
        "N2",
        positions=[top_pos + [0.0, 0.0, 2.0], top_pos + [0.0, 0.0, 3.10]],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    combined = slab + n2
    ok_default, msg_default = validate_supported_cluster_deposit(
        combined,
        len(slab),
        surface_normal_axis=2,
        use_mic=True,
        min_distance_factor=0.85,
        adsorbate_fragment_lengths=[2],
    )
    assert ok_default, msg_default

    # Explicit mismatched n_core_mobile + adsorbate_fragment_lengths fails cleanly instead of skipping fusion floor.
    ok_bad, msg_bad = validate_supported_cluster_deposit(
        combined,
        len(slab),
        surface_normal_axis=2,
        use_mic=True,
        n_core_mobile=1,
        adsorbate_fragment_lengths=[2],
    )
    assert not ok_bad
    assert "adsorbate_fragment_lengths" in msg_bad


def test_mobile_clash_fusion_floor_and_unreordered_nonprefix_surface_validation() -> (
    None
):
    """_check_mobile_self_clash enforces CLASH_HARD_CAP_FACTOR; unreordered non-prefix slabs pass validation."""
    from ase.build import fcc111

    from scgo.surface.config import SurfaceSystemConfig
    from scgo.surface.validation import _check_mobile_self_clash
    from scgo.system_types.validation import validate_structure_for_system_type

    ok_fused, _ = _check_mobile_self_clash(
        np.array([1.0, 1.0]),
        d_mob=np.array([[0.0, 0.6], [0.6, 0.0]]),
        min_distance_factor=0.25,
        n_core_eff=0,
        adsorbate_fragment_lengths=[2],
    )
    assert ok_fused is False
    ok_intra, _ = _check_mobile_self_clash(
        np.array([1.0, 1.0]),
        d_mob=np.array([[0.0, 0.9], [0.9, 0.0]]),
        min_distance_factor=0.70,
        n_core_eff=0,
        adsorbate_fragment_lengths=[2],
    )
    assert ok_intra is True

    # Unreordered 3-layer slab (top layer first, bottom layers last) with non-prefix fixed partition
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    z = slab.get_positions()[:, 2]
    top_idx = [i for i, zi in enumerate(z) if zi > float(np.max(z)) - 0.5]
    bot_idx = [i for i in range(len(slab)) if i not in set(top_idx)]
    unreordered = slab[top_idx + bot_idx]
    cfg = SurfaceSystemConfig(
        slab=unreordered, fix_all_slab_atoms=False, n_relax_top_slab_layers=1
    )
    validate_structure_for_system_type(
        unreordered, system_type="surface", surface_config=cfg
    )
