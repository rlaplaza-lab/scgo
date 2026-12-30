"""Tests for shared GA helpers, storage validation, metadata, and result collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import get_all_atom_types
from numpy.random import Generator

from scgo.algorithms.partition_metadata import (
    slab_ga_metadata_extras,
    validate_structure_for_ga_storage,
)
from scgo.algorithms.search_context import (
    collect_run_minima,
    setup_diversity_scorer,
)
from scgo.constants import DEFAULT_VDW_STACKING_SCALE
from scgo.database import close_data_connection, setup_database
from scgo.initialization.atomic_radii import build_blmin_from_zs, pair_vdw_threshold
from scgo.metadata.atoms import get_tag, set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import create_deposited_cluster_batch
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.surface.presets import make_n_doped_graphite_surface_config
from scgo.surface.validation import layer_stacking_cutoff_from_template
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
)
from scgo.utils.helpers import extract_energy_from_atoms
from scgo.utils.logging import get_logger
from tests.helpers import build_pt111_slab, make_pt111_surface_config


def test_setup_diversity_scorer_uses_base_dir(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure setup_diversity_scorer resolves reference DBs from base_dir."""
    searches = tmp_path / "Pt3_searches"
    run_dir = searches / "run_001"
    run_dir.mkdir(parents=True)

    atoms = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.0, 0]])
    da = setup_database(run_dir, "ref_1.db", atoms, initial_candidate=atoms)

    for i in range(3):
        a = atoms.copy()
        a.positions += rng.random((3, 3)) * 0.1
        a.info["key_value_pairs"] = {"raw_score": -30.0 - i}
        a.info["data"] = {"tag": f"test_{i}"}
        if i == 0:
            a.info.setdefault("key_value_pairs", {})["final_unique_minimum"] = True
        da.add_relaxed_step(a)

    close_data_connection(da)
    del da

    from scgo.utils.comparators import create_geometry_comparator

    monkeypatch.chdir(tmp_path)
    scorer = setup_diversity_scorer(
        fitness_strategy="diversity",
        diversity_reference_db="run_*/ref_*.db",
        composition=["Pt", "Pt", "Pt"],
        diversity_max_references=10,
        logger=get_logger(__name__),
        base_dir=str(searches),
        comparator=create_geometry_comparator(n_top=3, symbols=["Pt", "Pt", "Pt"]),
    )
    assert scorer is not None
    assert len(scorer.reference_structures) == 1


def test_validate_structure_for_ga_storage_uses_canonical_frame() -> None:
    """Storage validation canonicalizes periodic mobile COM into [0, 1) and validates with physical slab PBC."""
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=6.0)
    n_slab = len(slab)
    blmin = build_blmin_from_zs(get_all_atom_types(slab, [78]), ratio=0.7)

    # Physical PBC validation is decoupled from comparator_use_mic, so both
    # comparator_use_mic=True and comparator_use_mic=False canonicalize mobile
    # COM into [0, 1) fractional coordinates and accept every valid deposit.
    for comp_mic in (True, False):
        cfg = SurfaceSystemConfig(
            slab=slab,
            adsorption_height_min=1.0,
            adsorption_height_max=2.8,
            fix_all_slab_atoms=True,
            comparator_use_mic=comp_mic,
            max_placement_attempts=400,
        )
        batch = create_deposited_cluster_batch(
            ["Pt", "Pt"],
            slab,
            blmin,
            6,
            np.random.default_rng(42),
            cfg,
            n_jobs=1,
        )
        for atoms in batch:
            storage_copy = atoms.copy()
            storage_copy.positions[n_slab:] += slab.cell.array[0]
            storage_err = validate_structure_for_ga_storage(
                storage_copy,
                surface_mode=True,
                n_slab=n_slab,
                system_type="surface_cluster",
                surface_config=cfg,
            )
            assert storage_err is None
            scaled_mob = storage_copy.get_scaled_positions(wrap=False)[n_slab:]
            mob_com = np.average(
                scaled_mob, axis=0, weights=storage_copy.get_masses()[n_slab:]
            )
            assert 0.0 <= mob_com[0] < 1.0
            assert 0.0 <= mob_com[1] < 1.0


def test_core_adsorbate_partition_allow_empty_core() -> None:
    from scgo.algorithms.partition_metadata import core_adsorbate_partition_details

    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    assert (
        core_adsorbate_partition_details("gas_cluster_adsorbate", ["O", "H"], ads_def)
        is None
    )
    details = core_adsorbate_partition_details(
        "gas_cluster_adsorbate", ["O", "H"], ads_def, allow_empty_core=True
    )
    assert details == (0, [2])
    assert sum(details[1]) == 2


def test_ga_storage_slab_search_empty_core_uses_deposit_prefix() -> None:
    """Empty-core surface_adsorbate needs n_slab=full and n_slab_deposit=n_fixed."""
    cfg = make_pt111_surface_config(
        size=(2, 2, 3),
        vacuum=8.0,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        adsorption_height_min=1.0,
        adsorption_height_max=3.0,
        comparator_use_mic=True,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    n_fixed = int(part.n_fixed)
    n_full = len(cfg.slab)
    assert n_fixed < n_full

    z_top = float(np.max(cfg.slab.positions[:, 2]))
    xy = np.mean(cfg.slab.positions[n_fixed:, :2], axis=0)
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
    tags = np.zeros(len(combined), dtype=int)
    tags[n_full:] = 1
    combined.set_tags(tags)
    ads = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    wrong = validate_structure_for_ga_storage(
        combined.copy(),
        surface_mode=True,
        n_slab=n_fixed,
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads,
    )
    assert wrong is not None

    right = validate_structure_for_ga_storage(
        combined.copy(),
        surface_mode=True,
        n_slab=n_full,
        validation=StructureValidationPolicy(n_slab_deposit=n_fixed),
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads,
    )
    assert right is None, right


def test_ga_storage_slab_search_accepts_graphite_vdw_stacking() -> None:
    """Mobile graphene on a frozen graphite prefix is stacked, not covalently bound."""
    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    n_fixed = int(part.n_fixed)
    n_full = len(cfg.slab)
    z_top = float(np.max(cfg.slab.positions[:, 2]))
    xy = np.mean(cfg.slab.positions[n_fixed:, :2], axis=0)
    oh = Atoms(
        "OH",
        positions=[
            [xy[0], xy[1], z_top + 1.5],
            [xy[0], xy[1], z_top + 2.46],
        ],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    combined = cfg.slab.copy() + oh
    tags = np.zeros(len(combined), dtype=int)
    tags[n_full:] = 1
    combined.set_tags(tags)
    ads = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    err = validate_structure_for_ga_storage(
        combined.copy(),
        surface_mode=True,
        n_slab=n_full,
        validation=StructureValidationPolicy(n_slab_deposit=n_fixed),
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads,
    )
    assert err is None, err

    desorbed = combined.copy()
    desorbed.positions[n_fixed:] += np.array([0.0, 0.0, 10.0])
    desorbed_err = validate_structure_for_ga_storage(
        desorbed,
        surface_mode=True,
        n_slab=n_full,
        validation=StructureValidationPolicy(n_slab_deposit=n_fixed),
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads,
    )
    assert desorbed_err is not None


def test_surface_adsorbate_mobile_top_layer_vdw_contact_and_penetration() -> None:
    """Mobile top-layer surface_adsorbate uses vdW contact on graphite and blocks burrowing."""
    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    n_fixed = int(part.n_fixed)
    n_full = len(cfg.slab)
    top_pos = cfg.slab.positions[n_full - 1].copy()
    ads = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    def _build_with_oh(z_offset: float) -> Atoms:
        oh = Atoms(
            "OH",
            positions=[
                top_pos + np.array([0.0, 0.0, z_offset]),
                top_pos + np.array([0.0, 0.0, z_offset + 0.96]),
            ],
            cell=cfg.slab.cell,
            pbc=cfg.slab.pbc,
        )
        comb = cfg.slab.copy() + oh
        tags = np.zeros(len(comb), dtype=int)
        tags[n_full:] = 1
        comb.set_tags(tags)
        return comb

    def _validate(
        comb: Atoms,
        *,
        s_cfg: SurfaceSystemConfig = cfg,
        n_s: int = n_full,
        n_dep: int = n_fixed,
        ads_def: AdsorbateDefinition = ads,
    ) -> str | None:
        return validate_structure_for_ga_storage(
            comb,
            surface_mode=True,
            n_slab=n_s,
            validation=StructureValidationPolicy(n_slab_deposit=n_dep),
            system_type="surface_adsorbate",
            surface_config=s_cfg,
            adsorbate_definition=ads_def,
        )

    # Physisorbed OH at C-O = 2.60 A passes; desorbed (5.0 A) & buried (-2.0 A) fail.
    assert _validate(_build_with_oh(2.60)) is None
    assert _validate(_build_with_oh(5.0)) is not None
    assert _validate(_build_with_oh(-2.0)) is not None

    # Metallic Pt(111) with mobile top layer stays strictly covalent at cf=1.2.
    pt_cfg, pt_part = prepare_slab_search_surface_config(
        make_pt111_surface_config(
            size=(2, 2, 3),
            vacuum=8.0,
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            comparator_use_mic=True,
        )
    )
    pt_top = pt_cfg.slab.positions[len(pt_cfg.slab) - 1].copy()
    oh_far_pt = Atoms(
        "OH",
        positions=[
            pt_top + np.array([0.0, 0.0, 2.65]),
            pt_top + np.array([0.0, 0.0, 3.61]),
        ],
        cell=pt_cfg.slab.cell,
        pbc=pt_cfg.slab.pbc,
    )
    pt_comb = pt_cfg.slab.copy() + oh_far_pt
    pt_tags = np.zeros(len(pt_comb), dtype=int)
    pt_tags[len(pt_cfg.slab) :] = 1
    pt_comb.set_tags(pt_tags)
    assert (
        _validate(
            pt_comb, s_cfg=pt_cfg, n_s=len(pt_cfg.slab), n_dep=int(pt_part.n_fixed)
        )
        is not None
    )

    # Multi-adsorbate (2 OH) on N-doped graphite passes when both contact, fails if one desorbs.
    top_a, top_b = (
        cfg.slab.positions[n_full - 1].copy(),
        cfg.slab.positions[n_fixed].copy(),
    )
    two_oh = Atoms(
        "OHOH",
        positions=[
            top_a + np.array([0.0, 0.0, 1.55]),
            top_a + np.array([0.0, 0.0, 2.51]),
            top_b + np.array([0.0, 0.0, 2.50]),
            top_b + np.array([0.0, 0.0, 3.46]),
        ],
        cell=cfg.slab.cell,
        pbc=cfg.slab.pbc,
    )
    comb_two = cfg.slab.copy() + two_oh
    tags_two = np.zeros(len(comb_two), dtype=int)
    tags_two[n_full : n_full + 2] = 1
    tags_two[n_full + 2 :] = 2
    comb_two.set_tags(tags_two)
    ads_two = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H", "O", "H"],
        adsorbate_fragment_lengths=[2, 2],
    )
    assert _validate(comb_two, ads_def=ads_two) is None
    comb_two_desorbed = comb_two.copy()
    comb_two_desorbed.positions[n_full + 2 :, 2] += 5.0
    assert _validate(comb_two_desorbed, ads_def=ads_two) is not None


def test_layer_stacking_cutoff_follows_template_physics() -> None:
    """Metals stay covalent; graphite cutoff is the template gap, not a magic length."""
    graphite, gpart = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=3, slab_repeat_xy=2, n_dopants=1, seed=0
        )
    )
    g_cut = layer_stacking_cutoff_from_template(
        graphite.slab,
        int(gpart.n_fixed),
        surface_normal_axis=graphite.surface_normal_axis,
        connectivity_factor=graphite.structure_connectivity_factor,
        use_mic=bool(graphite.comparator_use_mic),
    )
    assert g_cut is not None
    axis = graphite.surface_normal_axis
    n_fixed = int(gpart.n_fixed)
    gap = float(
        np.min(graphite.slab.positions[n_fixed:, axis])
        - np.max(graphite.slab.positions[:n_fixed, axis])
    )
    syms = graphite.slab.get_chemical_symbols()
    expected_vdw = max(
        pair_vdw_threshold(sa, sb, scale=DEFAULT_VDW_STACKING_SCALE)
        for sa in set(syms[:n_fixed])
        for sb in set(syms[n_fixed:])
    )
    assert g_cut == pytest.approx(max(expected_vdw, gap * 1.15), rel=1e-6)

    pt_cfg, pt_part = prepare_slab_search_surface_config(
        make_pt111_surface_config(
            size=(2, 2, 3),
            vacuum=8.0,
            fix_all_slab_atoms=False,
            n_relax_top_slab_layers=1,
            adsorption_height_min=1.0,
            adsorption_height_max=3.0,
            comparator_use_mic=True,
        )
    )
    pt_cut = layer_stacking_cutoff_from_template(
        pt_cfg.slab,
        int(pt_part.n_fixed),
        surface_normal_axis=pt_cfg.surface_normal_axis,
        connectivity_factor=pt_cfg.structure_connectivity_factor,
        use_mic=True,
    )
    assert pt_cut is None


def test_mutation_draw_probabilities_zero_weight_stays_zero() -> None:
    """Uniform exploration floor applies only to positive-weight operators."""
    from ase_ga.offspring_creator import OperationSelector

    from scgo.algorithms.ga_operators import (
        _mutation_draw_probabilities,
        draw_successful_mutation,
    )

    probs = _mutation_draw_probabilities(np.array([0.75, 0.25, 0.0, 0.0]))
    assert probs[0] == pytest.approx(0.8 * 0.75 + 0.2 / 2)
    assert probs[1] == pytest.approx(0.8 * 0.25 + 0.2 / 2)
    assert probs[2] == 0.0
    assert probs[3] == 0.0
    assert float(np.sum(probs)) == pytest.approx(1.0)

    single = _mutation_draw_probabilities(np.array([1.0, 0.0, 0.0, 0.0]))
    assert single[0] == pytest.approx(1.0)
    assert single[1:] == pytest.approx(0.0)
    assert _mutation_draw_probabilities(np.array([0.0, 0.0])) == pytest.approx(0.0)

    # Zero-weight operators must never be drawn even if all active operators fail.
    class _FailOp:
        def __init__(self) -> None:
            self.calls = 0

        def mutate(self, atoms: Atoms) -> Atoms | None:
            self.calls += 1
            return None

    active_op, zero_op = _FailOp(), _FailOp()
    selector = OperationSelector(
        [1.0, 0.0], [active_op, zero_op], rng=np.random.default_rng(0)
    )
    parent = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    mutant, tried = draw_successful_mutation(
        selector, parent, {0: "rattle", 1: "in_plane_rotate"}, max_tries=3
    )
    assert mutant is None
    assert tried == ["rattle"]
    assert active_op.calls == 1
    assert zero_op.calls == 0


def test_apply_adaptive_operator_params_preserves_adsorbate_move_scale() -> None:
    """Adaptive parameter updates keep policy.adsorbate_move_scale on non-partitioned ads ops."""
    from scgo.algorithms.ga_operators import (
        apply_adaptive_operator_params,
        create_mutation_operators,
    )
    from scgo.system_types import get_system_policy

    # Non-partitioned surface_adsorbate (adsorbate_definition=None) applies
    # policy.adsorbate_move_scale < 1.0 to rattle / anisotropic_rattle.
    policy = get_system_policy("surface_adsorbate")
    assert policy.constrain_adsorbate_moves
    assert policy.adsorbate_move_scale < 1.0

    # Use a cluster system type with constrain_adsorbate_moves (or surface_cluster_adsorbate
    # without adsorbate_definition) where anisotropic_rattle is also registered.
    cluster_policy = get_system_policy("surface_cluster_adsorbate")
    assert cluster_policy.constrain_adsorbate_moves
    scale = cluster_policy.adsorbate_move_scale
    assert scale < 1.0

    ops, name_map = create_mutation_operators(
        composition=["O", "H"],
        n_to_optimize=2,
        blmin={(1, 1): 0.5, (1, 8): 0.7, (8, 8): 0.9},
        rng=np.random.default_rng(0),
        system_type="surface_cluster_adsorbate",
        n_slab=4,
        adsorbate_definition=None,
    )
    assert "rattle" in name_map
    assert "anisotropic_rattle" in name_map

    apply_adaptive_operator_params(
        ops,
        name_map,
        {
            "rattle_strength": 0.9,
            "rattle_prop": 0.5,
            "anisotropic_in_plane_strength": 1.2,
            "anisotropic_normal_strength": 0.3,
            "anisotropic_rattle_prop": 0.6,
        },
    )
    rattle_op = ops[name_map["rattle"]]
    aniso_op = ops[name_map["anisotropic_rattle"]]
    assert rattle_op.rattle_strength == pytest.approx(0.9 * scale)
    assert rattle_op.rattle_prop == pytest.approx(0.5 * scale)
    assert aniso_op.in_plane_strength == pytest.approx(1.2 * scale)
    assert aniso_op.normal_strength == pytest.approx(0.3 * scale)
    assert aniso_op.rattle_prop == pytest.approx(0.6 * scale)


def test_extract_constraint_index_lists_empty_and_deduplicates_bonds() -> None:
    """Empty Atoms does not ZeroDivisionError; duplicate FixBondLengths pairs deduplicate."""
    from ase.constraints import FixBondLengths

    from scgo.algorithms.partition_metadata import extract_constraint_index_lists

    assert extract_constraint_index_lists(Atoms()) == {
        "fix_atoms_indices": [],
        "fix_bond_lengths_pairs": [],
    }

    dimer = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    dimer.set_constraint([FixBondLengths([(0, 1), (1, 0), (0, -1)])])
    extracted = extract_constraint_index_lists(dimer)
    assert extracted["fix_bond_lengths_pairs"] == [[0, 1]]


class _FakeDA:
    def __init__(self, candidates: list[Atoms]) -> None:
        self._candidates = candidates

    def get_all_relaxed_candidates(self) -> list[Atoms]:
        return list(self._candidates)


def _cand(
    energy: float,
    *,
    run_id: str | None = None,
    ga_eligible: bool | None = None,
) -> Atoms:
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [1.0, 0, 0]])
    set_tags(atoms, raw_score=-energy, potential_energy=energy)
    if run_id is not None:
        set_tags(atoms, run_id=run_id)
    if ga_eligible is not None:
        set_tags(atoms, ga_eligible=ga_eligible)
    return atoms


def test_collect_run_minima_filters_run_id_and_ga_eligible() -> None:
    cands = [
        _cand(-1.0, run_id="run_a", ga_eligible=True),
        _cand(-2.0, run_id="run_b", ga_eligible=True),
        _cand(-0.5, run_id="run_a", ga_eligible=False),
        _cand(-3.0, run_id="run_a"),
    ]
    minima = collect_run_minima(
        _FakeDA(cands),  # type: ignore[arg-type]
        run_id="run_a",
        ga_eligible_default=True,
    )
    assert len(minima) == 2
    energies = {e for e, _ in minima}
    assert energies == {
        extract_energy_from_atoms(cands[0]),
        extract_energy_from_atoms(cands[3]),
    }


def test_collect_run_minima_ga_default_excludes_untagged() -> None:
    cands = [
        _cand(-1.0, run_id="run_a", ga_eligible=True),
        _cand(-2.0, run_id="run_a"),
    ]
    minima = collect_run_minima(
        _FakeDA(cands),  # type: ignore[arg-type]
        run_id="run_a",
        ga_eligible_default=False,
    )
    assert len(minima) == 1
    assert minima[0][0] == extract_energy_from_atoms(cands[0])


def test_slab_ga_metadata_extras_empty_without_surface() -> None:
    assert slab_ga_metadata_extras(None, 4, "gas_cluster") == {
        "system_type": "gas_cluster"
    }
    slab = Atoms("Pt2", positions=[[0, 0, 0], [2.0, 0, 0]], cell=[20, 20, 20], pbc=True)
    cfg = SurfaceSystemConfig(slab=slab)
    assert slab_ga_metadata_extras(cfg, 0, "surface_cluster") == {
        "system_type": "surface_cluster"
    }


def test_slab_ga_metadata_extras_and_set_tags(pt_slab_small: Atoms) -> None:
    slab = pt_slab_small
    cfg = SurfaceSystemConfig(slab=slab)
    n_slab = len(slab)
    ads = Atoms(
        "Pt",
        positions=[[0, 0, 3.0]],
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
    )
    combined = slab + ads
    extra = slab_ga_metadata_extras(cfg, n_slab, "surface_cluster_adsorbate")
    set_tags(combined, run_id="run_test", **extra)
    assert get_tag(combined, "n_slab_atoms") == n_slab
    assert get_tag(combined, "system_type") == "surface_cluster_adsorbate"
    assert (
        get_tag(combined, "slab_chemical_symbols_json") == slab.get_chemical_symbols()
    )
    assert get_tag(combined, "run_id") == "run_test"


def test_in_plane_slide_max_displacement_honors_explicit_small_cap() -> None:
    """Explicit in_plane_slide_max_displacement overrides the 10 Å auto default."""
    from scgo.algorithms.ga_operators import create_mutation_operators

    blmin = {(78, 78): 1.9}
    ops_default, names_default = create_mutation_operators(
        ["Pt", "Pt", "Pt"],
        n_to_optimize=3,
        blmin=blmin,
        rng=np.random.default_rng(0),
        system_type="surface_cluster",
        n_slab=4,
    )
    assert ops_default[names_default["in_plane_slide"]].max_displacement >= 10.0

    ops_capped, names_capped = create_mutation_operators(
        ["Pt", "Pt", "Pt"],
        n_to_optimize=3,
        blmin=blmin,
        rng=np.random.default_rng(0),
        system_type="surface_cluster",
        n_slab=4,
        in_plane_slide_max_displacement=2.5,
    )
    assert ops_capped[names_capped["in_plane_slide"]].max_displacement == pytest.approx(
        2.5
    )


@pytest.mark.parametrize(("prior_best", "epoch_max"), [(0.2, 0.85), (0.9, 0.4)])
def test_diversity_epoch_refresh_resets_best_value_to_epoch_max(
    prior_best: float, epoch_max: float
) -> None:
    """Diversity epoch refresh resets best_value to max(epoch_scores) unconditionally."""
    from types import SimpleNamespace

    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        _update_ga_generation_metrics,
    )
    from scgo.utils.fitness_strategies import FitnessStrategy, set_fitness_in_atoms

    a1, a2 = Atoms("Pt2"), Atoms("Pt2")
    set_fitness_in_atoms(a1, epoch_max - 0.1, FitnessStrategy.DIVERSITY)
    set_fitness_in_atoms(a2, epoch_max, FitnessStrategy.DIVERSITY)
    pop = SimpleNamespace(
        pop=[a1, a2],
        _diversity_epoch=2,
        _last_pre_refresh_max_fitness=prior_best,
    )
    best, epoch, stag, stop = _update_ga_generation_metrics(
        population=pop,
        fitness_strategy=FitnessStrategy.DIVERSITY,
        best_value=prior_best,
        last_diversity_epoch=1,
        generations_without_improvement=0,
        early_stopping_niter=5,
        use_adaptive_mutations=True,
        resolved_ga_energy_tol=0.05,
        verbosity=0,
    )
    assert best == pytest.approx(epoch_max)
    assert epoch == 2
    assert stag == 1
    assert stop is False


def test_execute_offspring_jobs_recovers_from_broken_process_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BrokenProcessPool tears down the broken pool and finishes remaining jobs serially."""
    from concurrent.futures.process import BrokenProcessPool

    import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod

    shutdown_calls: list[bool] = []

    class _DeadPool:
        def submit(self, _fn: Any, _job: Any) -> Any:
            raise BrokenProcessPool("worker killed by OOM")

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            shutdown_calls.append(cancel_futures)

    monkeypatch.setattr(
        ga_mod,
        "_build_offspring_worker",
        lambda job: {"index": job["index"], "ok": True},
    )
    state = ga_mod._OffspringWaveState(
        max_attempts=10, n_offspring=2, max_parent_selection_misses=4
    )
    results = ga_mod._execute_offspring_jobs(
        jobs=[{"index": 0}, {"index": 1}],
        state=state,
        n_jobs_offspring=2,
        offspring_executor=_DeadPool(),  # type: ignore[arg-type]
        generation=1,
        profile_counters={},
    )
    assert state.pool_broken is True
    assert shutdown_calls == [True]
    assert sorted(results.keys()) == [0, 1]


def test_execute_offspring_jobs_broken_pool_skips_already_failed_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BrokenProcessPool fallback must not re-run jobs that already raised expected errors."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    from scgo.algorithms import geneticalgorithm_go_torchsim as ga_mod

    class _PartialFailThenDeadPool:
        def submit(self, _fn: Any, job: dict[str, Any]) -> Future[Any]:
            fut: Future[Any] = Future()
            if job["index"] == 0:
                fut.set_exception(ValueError("bad geometry"))
            else:
                fut.set_exception(BrokenProcessPool("worker died"))
            return fut

        def shutdown(self, wait: bool = False, cancel_futures: bool = False) -> None:
            _ = (wait, cancel_futures)

    serial_seen: list[int] = []

    def _serial_fail(job: dict[str, Any]) -> dict[str, Any]:
        serial_seen.append(int(job["index"]))
        raise ValueError("serial failure")

    monkeypatch.setattr(ga_mod, "_build_offspring_worker", _serial_fail)
    monkeypatch.setattr(ga_mod, "as_completed", lambda futs: list(futs))
    state = ga_mod._OffspringWaveState(
        max_attempts=10, n_offspring=2, max_parent_selection_misses=4
    )
    counters: dict[str, int] = {}
    results = ga_mod._execute_offspring_jobs(
        jobs=[{"index": 0}, {"index": 1}],
        state=state,
        n_jobs_offspring=2,
        offspring_executor=_PartialFailThenDeadPool(),  # type: ignore[arg-type]
        generation=1,
        profile_counters=counters,
    )
    assert results == {}
    assert serial_seen == [1]
    assert counters["offspring_worker_failures"] == 2
    assert state.consecutive_failed_waves == 1


def test_auto_budget_resolvers_and_surface_start_generator() -> None:
    from scgo.algorithms.search_context import (
        resolve_auto_relax_budget,
        resolve_auto_search_budgets,
    )
    from scgo.algorithms.start_generators import SurfaceClusterStartGenerator
    from scgo.constants import SURFACE_GA_MIN_LOCAL_RELAX_STEPS
    from scgo.utils.run_helpers import resolve_auto_params
    from tests.helpers import make_pt111_surface_config

    cfg = make_pt111_surface_config(size=(2, 2, 1), fix_all_slab_atoms=True)
    comp = ["Pt", "Pt", "Pt"]
    via_helpers = resolve_auto_params(
        {"niter": "auto", "population_size": "auto", "niter_local_relaxation": "auto"},
        comp,
        "ga",
        system_type="surface_cluster",
        surface_config=cfg,
    )
    niter, nlr, pop = resolve_auto_search_budgets(
        algorithm="ga",
        niter="auto",
        niter_local_relaxation="auto",
        population_size="auto",
        composition=comp,
        system_type="surface_cluster",
        fmax=0.05,
        surface_config=cfg,
        min_surface_steps=SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
    )
    assert (
        via_helpers["niter_local_relaxation"] == nlr >= SURFACE_GA_MIN_LOCAL_RELAX_STEPS
    )
    assert (via_helpers["niter"], via_helpers["population_size"]) == (niter, pop)
    assert (
        resolve_auto_relax_budget(
            "auto", composition=comp, system_type="gas_cluster", fmax=0.05
        )
        >= 1
    )
    gen = SurfaceClusterStartGenerator(
        composition=["Pt", "Pt"],
        slab=cfg.slab.copy(),
        surface_config=cfg,
        blmin={(78, 78): 1.9},
        rng=np.random.default_rng(11),
        verbosity=0,
    )
    cand = gen.get_new_candidate()
    assert cand is not None and len(cand) == len(cfg.slab) + 2
