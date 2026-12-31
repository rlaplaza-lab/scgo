"""Fragment reposition mutation preserves internal geometry."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from numpy.random import default_rng

import scgo.cluster_adsorbate.detach as detach_mod
import scgo.cluster_adsorbate.reposition as reposition_mod
from scgo.algorithms.partition_metadata import apply_mobile_core_ads_tags
from scgo.cluster_adsorbate.config import ClusterAdsorbateConfig
from scgo.cluster_adsorbate.detach import FragmentDetachMutation
from scgo.cluster_adsorbate.reposition import FragmentRepositionMutation
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import make_n_doped_graphite_surface_config
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    validate_minimum_structure,
)
from tests.helpers import blmin_for_atoms, build_pt111_slab, oh_template, pt3_triangle


def _pt3_oh_system() -> tuple[Atoms, Atoms]:
    core = pt3_triangle()
    oh = Atoms("OH", positions=[[1.25, 1.0, 2.0], [1.25, 1.0, 2.96]], pbc=False)
    combined = core + oh
    combined.set_cell([20, 20, 20])
    combined.set_pbc(False)
    apply_mobile_core_ads_tags(combined, n_slab=0, n_core=3, ads_fragment_lengths=[2])
    return combined, oh


def test_fragment_reposition_preserves_bond_length() -> None:
    combined, oh_tmpl = _pt3_oh_system()
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    op = FragmentRepositionMutation(
        blmin_for_atoms(combined, ratio=0.7),
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_tmpl],
        rng=default_rng(3),
    )
    successes = 0
    for seed in range(10):
        op.rng = default_rng(seed)
        out = op.mutate(combined)
        if out is None:
            continue
        successes += 1
        assert out.get_distance(3, 4) == pytest.approx(0.96, abs=1e-6)
        assert not np.allclose(out.positions, combined.positions)
    assert successes >= 8, f"Low gas reposition rate: {successes}/10"


def test_fragment_reposition_failure_respects_attempt_budget(monkeypatch) -> None:
    """Failed mutate uses a single place_fragment call with a capped budget."""
    combined, oh_tmpl = _pt3_oh_system()
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    calls: list[int] = []

    def _fake_place(*args, **kwargs):
        cfg = kwargs.get("config", args[3] if len(args) > 3 else None)
        calls.append(int(cfg.max_placement_attempts))
        return None

    monkeypatch.setattr(reposition_mod, "place_fragment_on_cluster", _fake_place)
    fail_op = FragmentRepositionMutation(
        blmin_for_atoms(combined, ratio=0.7),
        len(combined),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_tmpl],
        cluster_adsorbate_config=ClusterAdsorbateConfig(max_placement_attempts=80),
        rng=default_rng(0),
    )
    assert fail_op.mutate(combined) is None
    assert calls == [80]


def test_fragment_reposition_does_not_move_core_on_surface() -> None:
    slab = build_pt111_slab(size=(4, 4, 2), vacuum=6.0, pbc=(True, True, False))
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
    op = FragmentRepositionMutation(
        blmin_for_atoms(full, ratio=0.7),
        n_top=5,
        system_type="surface_cluster_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_template()],
        rng=default_rng(3),
    )
    core_parent = full.positions[n_slab : n_slab + 3].copy()
    successes = 0
    for seed in range(10):
        op.rng = default_rng(seed)
        out = op.mutate(full)
        if out is None:
            continue
        successes += 1
        np.testing.assert_allclose(
            out.positions[n_slab : n_slab + 3], core_parent, atol=1e-12
        )
        assert not np.allclose(
            out.positions[n_slab + 3 :], full.positions[n_slab + 3 :]
        )
    assert successes >= 8, f"Low surface reposition rate: {successes}/10"


def test_fragment_reposition_invalid_n_top_returns_none() -> None:
    combined, oh_tmpl = _pt3_oh_system()
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    blmin = blmin_for_atoms(combined, ratio=0.7)
    for bad_n_top in (0, -1, len(combined) + 1):
        op = FragmentRepositionMutation(
            blmin,
            bad_n_top,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=ads_def,
            fragment_templates=[oh_tmpl],
            rng=default_rng(0),
        )
        assert op.mutate(combined) is None


def test_fragment_reposition_rejects_cross_fragment_bonding(monkeypatch) -> None:
    core = pt3_triangle()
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
    op = FragmentRepositionMutation(
        blmin_for_atoms(combined, ratio=0.7),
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
        blmin_for_atoms(parent, ratio=0.7),
        n_top=part.n_mobile_slab + 2,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[oh_template()],
        rng=default_rng(0),
    )

    slab_parent = parent.positions[:n_slab].copy()
    successes = 0
    for seed in range(10):
        op.rng = default_rng(seed)
        out = op.mutate(parent)
        if out is None:
            continue
        successes += 1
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
    assert successes >= 7, f"Low graphite surface_adsorbate rate: {successes}/10"


def test_fragment_reposition_mutation_adsorbate_only_on_fixed_slab() -> None:
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=10.0, pbc=(True, True, False))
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
    assert np.allclose(out.positions[: len(slab)], slab.positions)
    assert out.get_distance(len(slab), len(slab) + 1, mic=True) == pytest.approx(
        1.15, abs=1e-6
    )
    disp = np.linalg.norm(
        out.positions[len(slab) :] - combined.positions[len(slab) :], axis=1
    )
    assert float(np.max(disp)) > 1e-2


@pytest.mark.parametrize("op_kind", ["reposition", "detach"])
def test_fragment_mutations_forward_layer_threshold_and_height_min(
    monkeypatch: pytest.MonkeyPatch, op_kind: str
) -> None:
    """Both FragmentRepositionMutation and FragmentDetachMutation forward threshold & adsorption_height_min."""
    import scgo.cluster_adsorbate._fragment_mutation as frag_mut_mod

    seen: dict[str, list[object]] = {
        "layer": [],
        "cutoff": [],
        "height_min": [],
        "validate": [],
    }
    layer_mod = reposition_mod if op_kind == "reposition" else detach_mod
    for key, mod, attr in (
        ("layer", layer_mod, "slab_surface_layer"),
        ("cutoff", frag_mut_mod, "resolve_slab_stacking_cutoff"),
        ("validate", frag_mut_mod, "validate_supported_cluster_deposit"),
    ):
        orig = getattr(mod, attr)

        def _spy(*a, _k=key, _o=orig, **kw):
            seen[_k].append(kw.get("layer_cluster_threshold_ang"))
            if _k == "cutoff":
                seen["height_min"].append(kw.get("adsorption_height_min"))
            return _o(*a, **kw)

        monkeypatch.setattr(mod, attr, _spy)

    if op_kind == "reposition":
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
        op: FragmentRepositionMutation | FragmentDetachMutation = (
            FragmentRepositionMutation(
                blmin_for_atoms(parent, ratio=0.7),
                n_top=part.n_mobile_slab + 2,
                system_type="surface_adsorbate",
                adsorbate_definition=AdsorbateDefinition(
                    core_symbols=[],
                    adsorbate_symbols=["O", "H"],
                    adsorbate_fragment_lengths=[2],
                ),
                fragment_templates=[oh_template()],
                layer_cluster_threshold_ang=0.75,
                adsorption_height_min=2.4,
                rng=default_rng(1),
            )
        )
        assert op.mutate(parent) is not None
    else:
        slab = build_pt111_slab(size=(6, 6, 2), vacuum=8.0, pbc=(True, True, False))
        z_top = float(np.max(slab.positions[:, 2]))
        xy = np.mean(slab.positions[:, :2], axis=0)
        cz = z_top + 2.2
        mobile = Atoms(
            "Pt3OH",
            positions=[
                [xy[0], xy[1], cz],
                [xy[0] + 2.6, xy[1], cz],
                [xy[0] + 1.3, xy[1] + 2.25, cz],
                [xy[0] + 1.3, xy[1] + 0.75, cz + 1.5],
                [xy[0] + 1.3, xy[1] + 0.75, cz + 2.46],
            ],
            cell=slab.cell,
            pbc=slab.pbc,
        )
        apply_mobile_core_ads_tags(mobile, n_slab=0, n_core=3, ads_fragment_lengths=[2])
        parent = slab + mobile
        op = FragmentDetachMutation(
            blmin_for_atoms(parent, ratio=0.7),
            n_top=5,
            system_type="surface_cluster_adsorbate",
            adsorbate_definition=AdsorbateDefinition(
                core_symbols=["Pt", "Pt", "Pt"],
                adsorbate_symbols=["O", "H"],
                adsorbate_fragment_lengths=[2],
            ),
            fragment_templates=[oh_template()],
            layer_cluster_threshold_ang=0.75,
            adsorption_height_min=2.4,
            rng=default_rng(0),
        )
        found = False
        for s in range(10):
            op.rng = default_rng(s)
            if op.mutate(parent) is not None:
                found = True
                break
        assert found
    assert all(0.75 in vals for k, vals in seen.items() if k != "height_min")
    assert 2.4 in seen["height_min"]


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
        blmin_for_atoms(parent, ratio=0.7),
        n_top=part.n_mobile_slab + 2,
        system_type="surface_adsorbate",
        adsorbate_definition=ads_def,
        fragment_templates=[co_tmpl],
        layer_cluster_threshold_ang=2.5,
        rng=default_rng(0),
    )
    successes = 0
    top_s_z = float(np.max(parent.positions[:n_slab, 2]))
    for seed in range(10):
        op.rng = default_rng(seed)
        out = op.mutate(parent)
        if out is not None:
            assert out.get_distance(n_slab, n_slab + 1, mic=True) == pytest.approx(
                1.15, abs=1e-6
            )
            assert np.allclose(
                out.positions[: part.n_fixed], parent.positions[: part.n_fixed]
            )
            co_min_z = float(np.min(out.positions[n_slab:, 2]))
            assert top_s_z < co_min_z < top_s_z + 5.0
            successes += 1
    assert successes >= 6, f"Low 2-layer MoS2 reposition rate: {successes}/10"


def test_core_reposition_ignores_slab_height_min_and_vdw_detach_succeeds() -> None:
    """Slab adsorption_height_min must not block metal-core reposition; vdW detach places covalently."""
    from scgo.surface.presets import make_graphite_surface_config

    slab = make_graphite_surface_config(slab_layers=2, slab_repeat_xy=3).slab.copy()
    x0, y0 = np.mean(slab.positions[:, :2], axis=0)
    cz = float(np.max(slab.positions[:, 2])) + 2.8
    mobile = Atoms(
        "Pt3OH",
        positions=[
            [x0, y0, cz],
            [x0 + 2.6, y0, cz],
            [x0 + 1.3, y0 + 2.25, cz],
            [x0 + 1.3, y0 + 0.75, cz + 1.85],
            [x0 + 1.3, y0 + 0.75, cz + 2.81],
        ],
        cell=slab.cell,
        pbc=slab.pbc,
    )
    apply_mobile_core_ads_tags(mobile, n_slab=0, n_core=3, ads_fragment_lengths=[2])
    parent = slab + mobile
    blmin = blmin_for_atoms(parent, ratio=0.7)
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    ops: tuple[tuple[str, FragmentRepositionMutation | FragmentDetachMutation], ...] = (
        (
            "reposition",
            FragmentRepositionMutation(
                blmin,
                n_top=5,
                system_type="surface_cluster_adsorbate",
                adsorbate_definition=ads_def,
                fragment_templates=[oh_template()],
                adsorption_height_min=2.8,
            ),
        ),
        (
            "detach",
            FragmentDetachMutation(
                blmin,
                n_top=5,
                system_type="surface_cluster_adsorbate",
                adsorbate_definition=ads_def,
                fragment_templates=[oh_template()],
            ),
        ),
    )
    n_slab_g = len(slab)
    slab_top_z = float(np.max(slab.positions[:, 2]))
    for label, op in ops:
        ok = 0
        for s in range(10):
            op.rng = default_rng(s)
            out = op.mutate(parent)
            if out is None:
                continue
            ok += 1
            assert np.allclose(out.positions[:n_slab_g], slab.positions)
            assert out.get_distance(
                n_slab_g + 3, n_slab_g + 4, mic=True
            ) == pytest.approx(0.96, abs=1e-2)
            assert float(np.min(out.positions[n_slab_g + 3 :, 2])) > slab_top_z
            if label == "reposition":
                min_pt_o = min(
                    float(out.get_distance(n_slab_g + k, n_slab_g + 3, mic=True))
                    for k in range(3)
                )
                assert min_pt_o < 3.0
        assert ok >= 7, f"Low vdW graphite {label} rate: {ok}/10"
