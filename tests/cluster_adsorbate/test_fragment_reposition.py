"""Fragment reposition mutation preserves internal geometry."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from numpy.random import default_rng

import scgo.cluster_adsorbate.reposition as reposition_mod
from scgo.algorithms.partition_metadata import apply_mobile_core_ads_tags
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import make_n_doped_graphite_surface_config
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    validate_minimum_structure,
)
from tests.helpers import oh_template


def _pt3_oh_system() -> tuple[Atoms, Atoms]:
    core = Atoms(
        "Pt3",
        positions=[
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [1.25, 2.165, 0.0],
        ],
        pbc=False,
    )
    oh = Atoms("OH", positions=[[1.25, 1.0, 2.0], [1.25, 1.0, 2.96]], pbc=False)
    combined = core + oh
    combined.set_cell([20, 20, 20])
    combined.set_pbc(False)
    apply_mobile_core_ads_tags(combined, n_slab=0, n_core=3, ads_fragment_lengths=[2])
    return combined, oh


def test_fragment_reposition_preserves_bond_length() -> None:
    combined, oh_template = _pt3_oh_system()
    template_bond = float(
        np.linalg.norm(oh_template.positions[1] - oh_template.positions[0])
    )
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    blmin = build_blmin_from_zs(combined.numbers, ratio=0.7)
    op = FragmentRepositionMutation(
        blmin,
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_template],
        rng=default_rng(3),
    )
    for seed in range(30):
        op.rng = default_rng(seed)
        out = op.mutate(combined)
        if out is None:
            continue
        o_pos = out.positions[3]
        h_pos = out.positions[4]
        bond = float(np.linalg.norm(h_pos - o_pos))
        assert abs(bond - template_bond) < 1e-6
        assert not np.allclose(out.positions, combined.positions)
        return
    raise AssertionError("fragment_reposition did not succeed within 30 seeds")


def test_fragment_reposition_changes_relative_pose(monkeypatch) -> None:
    combined, oh_template = _pt3_oh_system()
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    blmin = build_blmin_from_zs(combined.numbers, ratio=0.7)
    op = FragmentRepositionMutation(
        blmin,
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_template],
        rng=default_rng(11),
    )
    out = op.mutate(combined)
    assert out is not None
    assert not np.allclose(out.positions[3:5], combined.positions[3:5])

    # Failed mutate uses a single place_fragment call with a capped budget.
    calls: list[int] = []

    def _fake_place(*args, **kwargs):
        cfg = kwargs.get("config", args[3] if len(args) > 3 else None)
        calls.append(int(cfg.max_placement_attempts))
        return None

    monkeypatch.setattr(reposition_mod, "place_fragment_on_cluster", _fake_place)
    ca = ClusterAdsorbateConfig(max_placement_attempts=80)
    fail_op = FragmentRepositionMutation(
        blmin,
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_template],
        cluster_adsorbate_config=ca,
        rng=default_rng(0),
    )
    assert fail_op.mutate(combined) is None
    assert calls == [80]


def test_fragment_reposition_does_not_move_core_on_surface() -> None:
    slab = fcc111("Pt", size=(4, 4, 2), vacuum=6.0, orthogonal=True)
    n_slab = len(slab)
    z_top = float(np.max(slab.positions[:, 2]))
    xy = np.mean(slab.positions[:, :2], axis=0)
    cluster = Atoms(
        symbols=["Pt", "Pt", "Pt", "O", "H"],
        positions=[
            [xy[0], xy[1], z_top + 2.2],
            [xy[0] + 2.6, xy[1], z_top + 2.2],
            [xy[0] + 1.3, xy[1] + 2.25, z_top + 2.2],
            [xy[0] + 1.3, xy[1] + 2.25, z_top + 4.2],
            [xy[0] + 1.3, xy[1] + 2.25, z_top + 5.16],
        ],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    apply_mobile_core_ads_tags(cluster, n_slab=0, n_core=3, ads_fragment_lengths=[2])
    full = slab + cluster
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    oh = oh_template()
    op = FragmentRepositionMutation(
        build_blmin_from_zs(full.numbers, ratio=0.7),
        n_top=5,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh],
        rng=default_rng(3),
    )
    core_parent = full.positions[n_slab : n_slab + 3].copy()
    for seed in range(40):
        op.rng = default_rng(seed)
        out = op.mutate(full)
        if out is None:
            continue
        np.testing.assert_allclose(
            out.positions[n_slab : n_slab + 3], core_parent, atol=1e-12
        )
        assert not np.allclose(
            out.positions[n_slab + 3 :], full.positions[n_slab + 3 :]
        )
        return
    raise AssertionError("fragment_reposition did not succeed within 40 seeds")


def test_fragment_reposition_invalid_n_top_returns_none() -> None:
    combined, oh_template = _pt3_oh_system()
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    blmin = build_blmin_from_zs(combined.numbers, ratio=0.7)
    for bad_n_top in (0, -1, len(combined) + 1):
        op = FragmentRepositionMutation(
            blmin,
            bad_n_top,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=ads_def,
            fragment_templates=[oh_template],
            rng=default_rng(0),
        )
        assert op.mutate(combined) is None


def test_fragment_reposition_rejects_cross_fragment_bonding(monkeypatch) -> None:
    core = Atoms(
        "Pt3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
        pbc=False,
    )
    oh = Atoms("OH", positions=[[1.25, 0.7, 1.9], [1.25, 0.7, 2.86]], pbc=False)
    h_atom = Atoms("H", positions=[[0.0, 0.0, -1.7]], pbc=False)
    combined = core + oh + h_atom
    combined.set_cell([20, 20, 20])
    combined.set_pbc(False)
    apply_mobile_core_ads_tags(
        combined, n_slab=0, n_core=3, ads_fragment_lengths=[2, 1]
    )

    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H", "H"],
        adsorbate_fragment_lengths=[2, 1],
    )
    blmin = build_blmin_from_zs(combined.numbers, ratio=0.7)
    op = FragmentRepositionMutation(
        blmin,
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh, h_atom],
        rng=default_rng(0),
    )

    # Always move whichever fragment is chosen directly adjacent to the other fragment
    # (within O-H bonding distance, outside hard clash) so fragment integrity must fail.
    def _fake_place(_core, frag_tmpl, _rng, _cfg, **_kwargs):
        placed = frag_tmpl.copy()
        if len(placed) == 1:
            # Put H at 0.96 A from O of the OH fragment -> cross-fragment bond.
            placed.set_positions([[2.21, 0.7, 1.9]])
        else:
            # Put OH with O at 0.96 A from the separate H fragment -> cross-fragment bond.
            placed.set_positions([[0.96, 0.0, -1.7], [0.96, 0.0, -2.66]])
        return placed

    monkeypatch.setattr(reposition_mod, "place_fragment_on_cluster", _fake_place)
    assert op.mutate(combined) is None


def test_fragment_reposition_succeeds_on_surface_adsorbate_graphite_omitted_lengths() -> (
    None
):
    """surface_adsorbate on 3-layer graphite succeeds even with omitted fragment lengths."""
    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    n_slab = len(cfg.slab)
    z_top = float(np.max(cfg.slab.positions[:, 2]))
    top_atom_xy = cfg.slab.positions[part.n_fixed, :2]
    oh = Atoms(
        "OH",
        positions=[
            [top_atom_xy[0], top_atom_xy[1], z_top + 1.45],
            [top_atom_xy[0], top_atom_xy[1], z_top + 2.41],
        ],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    parent = cfg.slab.copy() + oh
    tags = np.zeros(len(parent), dtype=int)
    tags[n_slab:] = 1
    parent.set_tags(tags)

    # Leave adsorbate_fragment_lengths=[] omitted to exercise effective_fragment_lengths.
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[],
    )
    op = FragmentRepositionMutation(
        build_blmin_from_zs(parent.numbers, ratio=0.7),
        n_top=part.n_mobile_slab + 2,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_template()],
        rng=default_rng(0),
    )

    slab_parent = parent.positions[:n_slab].copy()
    for seed in range(25):
        op.rng = default_rng(seed)
        out = op.mutate(parent)
        if out is None:
            continue
        np.testing.assert_allclose(out.positions[:n_slab], slab_parent, atol=1e-12)
        assert not np.allclose(out.positions[n_slab:], parent.positions[n_slab:])
        assert out.get_distance(n_slab, n_slab + 1, mic=True) == pytest.approx(
            0.96, abs=1e-6
        )
        assert float(np.min(out.positions[n_slab:, 2])) > z_top
        validate_minimum_structure(
            out,
            system_type="surface_adsorbate",
            surface_config=cfg,
            adsorbate_definition=ads_def,
            validation=StructureValidationPolicy(n_slab_deposit=part.n_fixed),
        )
        return
    raise AssertionError(
        "FragmentRepositionMutation did not succeed on graphite surface_adsorbate within 25 seeds"
    )


def test_fragment_reposition_mutation_adsorbate_only_on_fixed_slab() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=10.0, orthogonal=True)
    slab.pbc = [True, True, False]
    slab.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    z_top = float(slab.positions[:, 2].max())
    ads = Atoms("CO", positions=[[0.0, 0.0, z_top + 1.85], [0.0, 0.0, z_top + 3.0]])
    ads.set_tags([1, 1])
    slab.set_tags([0] * len(slab))
    combined = slab + ads
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["C", "O"],
        adsorbate_fragment_lengths=[2],
        fragment_anchor_index=0,
    )
    mut = FragmentRepositionMutation(
        blmin={(78, 78): 1.5, (78, 6): 1.2, (78, 8): 1.2, (6, 8): 0.8},
        n_top=2,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads_def,
        rng=default_rng(7),
    )
    out = mut.mutate(combined.copy())
    assert out is not None
    assert len(out) == len(combined)
    disp = np.linalg.norm(
        out.positions[len(slab) :] - combined.positions[len(slab) :], axis=1
    )
    assert float(np.max(disp)) > 1e-2


def test_fragment_reposition_forwards_layer_cluster_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom layer_cluster_threshold_ang is forwarded to layer, cutoff, and deposit helpers."""
    import scgo.cluster_adsorbate._fragment_mutation as frag_mut_mod

    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    n_slab = len(cfg.slab)
    z_top = float(np.max(cfg.slab.positions[:, 2]))
    xy = cfg.slab.positions[part.n_fixed, :2]
    parent = cfg.slab.copy() + Atoms(
        "OH",
        positions=[[xy[0], xy[1], z_top + 1.5], [xy[0], xy[1], z_top + 2.46]],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    tags = np.zeros(len(parent), dtype=int)
    tags[n_slab:] = 1
    parent.set_tags(tags)
    seen: dict[str, list[object]] = {"layer": [], "cutoff": [], "validate": []}
    for key, mod, attr in (
        ("layer", reposition_mod, "slab_surface_layer"),
        ("cutoff", frag_mut_mod, "resolve_slab_stacking_cutoff"),
        ("validate", frag_mut_mod, "validate_supported_cluster_deposit"),
    ):
        orig = getattr(mod, attr)

        def _spy(*a, _k=key, _o=orig, **kw):
            seen[_k].append(kw.get("layer_cluster_threshold_ang"))
            return _o(*a, **kw)

        monkeypatch.setattr(mod, attr, _spy)
    op = FragmentRepositionMutation(
        build_blmin_from_zs(parent.numbers, ratio=0.7),
        n_top=part.n_mobile_slab + 2,
        system_type="surface_adsorbate",
        adsorbate_definition=AdsorbateDefinition(
            core_symbols=[],
            adsorbate_symbols=["O", "H"],
            adsorbate_fragment_lengths=[2],
        ),
        fragment_templates=[oh_template()],
        layer_cluster_threshold_ang=0.75,
        rng=default_rng(1),
    )
    assert op.mutate(parent) is not None
    assert all(vals == [0.75] for vals in seen.values())


def test_fragment_reposition_2layer_mos2_passes_full_slab_to_stacking_cutoff() -> None:
    """2-layer MoS2 surface_adsorbate detects vdW layering across fixed+mobile layers."""
    from ase.build import mx2

    from scgo.surface.config import SurfaceSystemConfig

    layer1 = mx2("MoS2", size=(3, 3, 1), vacuum=10.0)
    layer2 = layer1.copy()
    layer2.positions[:, 2] += 6.15
    bilayer = layer1 + layer2
    bilayer.cell[2, 2] = (
        float(bilayer.positions[:, 2].max() - bilayer.positions[:, 2].min()) + 16.0
    )
    bilayer.center(axis=2)
    bilayer.pbc = [True, True, False]

    cfg, part = prepare_slab_search_surface_config(
        SurfaceSystemConfig(
            slab=bilayer,
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            layer_cluster_threshold_ang=2.5,
        )
    )
    n_slab = len(cfg.slab)
    z_top = float(cfg.slab.positions[:, 2].max())
    xy = cfg.slab.positions[part.n_fixed, :2]
    # Physisorbed CO at 2.8 A above top S layer (outside covalent S-C ~2.17 A, inside vdW ~4.1 A).
    co = Atoms(
        "CO",
        positions=[[xy[0], xy[1], z_top + 2.8], [xy[0], xy[1], z_top + 3.95]],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    parent = cfg.slab.copy() + co
    tags = np.zeros(len(parent), dtype=int)
    tags[n_slab:] = 1
    parent.set_tags(tags)

    co_tmpl = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]], pbc=False)
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["C", "O"],
        adsorbate_fragment_lengths=[2],
        fragment_anchor_index=0,
        fragment_bond_axis=[0, 1],
    )
    op = FragmentRepositionMutation(
        build_blmin_from_zs(parent.numbers, ratio=0.7),
        n_top=part.n_mobile_slab + 2,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[co_tmpl],
        layer_cluster_threshold_ang=2.5,
        rng=default_rng(0),
    )
    for seed in range(25):
        op.rng = default_rng(seed)
        out = op.mutate(parent)
        if out is not None:
            assert out.get_distance(n_slab, n_slab + 1, mic=True) == pytest.approx(
                1.15, abs=1e-6
            )
            return
    raise AssertionError("FragmentRepositionMutation failed on 2-layer MoS2")
