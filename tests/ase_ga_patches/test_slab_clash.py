"""Tests for _slab_clash: cached slab clash helpers for CutAndSplicePairing.

Coverage:
- SlabClashChecker.is_too_close is boolean-equivalent to
  ase_ga.utilities.atoms_too_close_two_sets on 2D-PBC graphite-like slabs.
- A mobile atom that penetrates a *buried* graphite layer is rejected and would
  be missed by a hypothetical top-layer-only approach.
- mobile_self_clash_arrays reproduces both untagged and tagged branches of atoms_too_close.
- CutAndSplicePairing produces valid, no-clash children with the cached helpers.
- Mobile-only payload round-trip: strip → reconstruct preserves atoms and info.
- Worker result includes pairing_attempt_count > 0 on a successful pairing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, graphene
from ase_ga.utilities import (
    atoms_too_close,
    atoms_too_close_two_sets,
)

from scgo.algorithms.geneticalgorithm_go_torchsim import (
    _OFFSPRING_WORKER_STATE,
    _build_offspring_worker,
    _load_offspring_worker_state,
    _mobile_only_copy,
    _reconstruct_full_frame,
)
from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    _pbc_neighbour_ranges,
    build_same_moiety_mask,
    gather_positions_by_tag,
    mobile_self_clash_arrays,
)
from scgo.ase_ga_patches.cutandsplicepairing import CutAndSplicePairing
from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.utils.geometry_math import append_unique_unit_vector
from tests.algorithms.ga_acceptance_helpers import make_gas_offspring_context
from tests.helpers import blmin_for_atoms, build_pt111_slab

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _graphite_slab(layers: int = 3, repeat_xy: int = 3) -> Atoms:
    """Multi-layer graphene slab with 2D PBC (xy periodic, z open)."""
    layer = graphene(formula="C2", vacuum=0.0)
    layer = layer.repeat((repeat_xy, repeat_xy, 1))
    all_pos = layer.get_positions().copy()
    all_sym = list(layer.get_chemical_symbols())
    cell = layer.get_cell().copy()
    interlayer = 3.35
    for li in range(1, layers):
        shift = np.array([0.0, 0.0, li * interlayer])
        if li % 2 == 1:
            shift = shift + (cell[0] + cell[1]) / 3.0  # Bernal AB stacking
        all_pos = np.vstack([all_pos, layer.get_positions() + shift])
        all_sym += list(layer.get_chemical_symbols())
    cell[2, 2] = (layers - 1) * interlayer + 20.0
    return Atoms(symbols=all_sym, positions=all_pos, cell=cell, pbc=[True, True, False])


def _make_checker(slab: Atoms, bl: dict[Any, float]) -> SlabClashChecker:
    return SlabClashChecker(
        slab_numbers=slab.get_atomic_numbers(),
        slab_positions=slab.get_positions(),
        cell=slab.get_cell(),
        pbc=slab.get_pbc(),
        blmin=bl,
    )


# ---------------------------------------------------------------------------
# 1. SlabClashChecker equivalence vs atoms_too_close_two_sets
# ---------------------------------------------------------------------------


class TestSlabCheckerEquivalence:
    """is_too_close must match atoms_too_close_two_sets and assert expected direction."""

    def _assert_equiv(
        self, slab: Atoms, mobile: Atoms, bl: dict[Any, float], *, expect: bool
    ) -> None:
        ase_result = atoms_too_close_two_sets(slab, mobile, bl)
        checker_result = _make_checker(slab, bl).is_too_close(
            mobile.get_atomic_numbers(), mobile.get_positions()
        )
        assert ase_result == expect
        assert checker_result == expect

    @pytest.mark.parametrize(
        ("case", "expect"),
        [
            ("clear", False),
            ("top_clash", True),
            ("buried_clash", True),
            ("pbc_boundary", True),
        ],
    )
    def test_graphite_slab_cases(self, case: str, expect: bool) -> None:
        slab = _graphite_slab(
            layers=1 if case == "pbc_boundary" else 3,
            repeat_xy=2 if case == "pbc_boundary" else 3,
        )
        slab_top = float(slab.positions[:, 2].max())
        if case == "clear":
            mobile = Atoms(
                "Pt3",
                positions=[
                    [3.0, 3.0, slab_top + 3.0],
                    [5.0, 3.0, slab_top + 3.5],
                    [4.0, 5.0, slab_top + 4.0],
                ],
                cell=slab.cell,
                pbc=slab.pbc,
            )
        elif case == "top_clash":
            c = slab.positions[slab.positions[:, 2] > slab_top - 0.1][0]
            mobile = Atoms(
                "Pt",
                positions=[[c[0], c[1], c[2] + 0.5]],
                cell=slab.cell,
                pbc=slab.pbc,
            )
        elif case == "buried_clash":
            buried_z = np.sort(np.unique(np.round(slab.positions[:, 2], 2)))[1]
            c = slab.positions[np.abs(slab.positions[:, 2] - buried_z) < 0.1][0]
            mobile = Atoms(
                "Pt",
                positions=[[c[0] + 0.3, c[1], c[2] + 0.5]],
                cell=slab.cell,
                pbc=slab.pbc,
            )
        else:
            c = slab.positions[slab.positions[:, 0] < 0.5][0]
            mobile = Atoms(
                "Pt",
                positions=[[c[0] + slab.cell[0, 0] - 0.3, c[1], slab_top + 0.5]],
                cell=slab.cell,
                pbc=slab.pbc,
            )
        self._assert_equiv(slab, mobile, blmin_for_atoms(slab + mobile), expect=expect)

    @pytest.mark.parametrize("seed", range(10))
    def test_random_placements_graphite(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        slab = _graphite_slab(layers=2, repeat_xy=2)
        slab_top = float(slab.positions[:, 2].max())
        z = slab_top + (
            rng.uniform(3.0, 5.0) if seed % 2 == 0 else rng.uniform(0.3, 0.8)
        )
        mobile = Atoms(
            "Pt",
            positions=[
                [rng.uniform(0, slab.cell[0, 0]), rng.uniform(0, slab.cell[1, 1]), z]
            ],
            cell=slab.cell,
            pbc=slab.pbc,
        )
        bl = blmin_for_atoms(slab + mobile)
        assert _make_checker(slab, bl).is_too_close(
            mobile.get_atomic_numbers(), mobile.get_positions()
        ) == atoms_too_close_two_sets(slab, mobile, bl)

    def test_empty_and_fcc111_3d_pbc(self) -> None:
        empty_checker = SlabClashChecker(
            np.array([], dtype=int),
            np.zeros((0, 3)),
            np.diag([10.0, 10.0, 20.0]),
            np.array([True, True, False]),
            {(78, 6): 1.5},
        )
        assert (
            empty_checker.is_too_close(np.array([78]), np.array([[5.0, 5.0, 5.0]]))
            is False
        )

        slab = build_pt111_slab(size=(2, 2, 3), vacuum=8.0)
        slab_top = float(slab.positions[:, 2].max())
        mobile_clear = Atoms(
            "Pt2",
            positions=[[3.0, 3.0, slab_top + 2.5], [5.0, 3.0, slab_top + 3.0]],
            cell=slab.cell,
            pbc=slab.pbc,
        )
        bl = blmin_for_atoms(slab + mobile_clear)
        self._assert_equiv(slab, mobile_clear, bl, expect=False)
        top_pt = slab.positions[slab.positions[:, 2] > slab_top - 0.1][0]
        mobile_clash = Atoms(
            "Pt",
            positions=[[top_pt[0], top_pt[1], top_pt[2] + 0.5]],
            cell=slab.cell,
            pbc=slab.pbc,
        )
        self._assert_equiv(slab, mobile_clash, bl, expect=True)


def test_buried_layer_missed_by_top_layer_only() -> None:
    """Buried graphite clash is caught by full SlabClashChecker but missed by top-layer-only."""
    slab = _graphite_slab(layers=3, repeat_xy=3)
    z_layers = np.sort(np.unique(np.round(slab.positions[:, 2], 2)))
    buried_c = slab.positions[np.abs(slab.positions[:, 2] - z_layers[1]) < 0.1][0]
    pt_pos = np.array([[buried_c[0], buried_c[1], buried_c[2] + 0.4]])
    bl = blmin_for_atoms(
        slab + Atoms("Pt", positions=pt_pos, cell=slab.cell, pbc=slab.pbc)
    )
    assert _make_checker(slab, bl).is_too_close(np.array([78]), pt_pos)
    top_slab = slab[slab.positions[:, 2] > z_layers[-1] - 0.1]
    assert not _make_checker(top_slab, bl).is_too_close(np.array([78]), pt_pos)


# ---------------------------------------------------------------------------
# 3. mobile_self_clash_arrays equivalence (untagged) and both return values
# ---------------------------------------------------------------------------


class TestMobileSelfClashArraysUntagged:
    """mobile_self_clash_arrays matches atoms_too_close(use_tags=False) in both directions."""

    def _assert_equiv(
        self, atoms: Atoms, bl: dict[Any, float], *, expect: bool
    ) -> None:
        ase_result = atoms_too_close(atoms, bl, use_tags=False)
        got = mobile_self_clash_arrays(
            atoms.get_atomic_numbers(),
            atoms.get_positions(),
            atoms.get_pbc(),
            atoms.get_cell(),
            bl,
        )
        assert ase_result == expect and got == expect

    @pytest.mark.parametrize(
        ("symbols", "positions", "pbc", "bl", "expect"),
        [
            ("Pt", [[0, 0, 0]], False, {(78, 78): 2.5}, False),
            ("Pt2", [[0, 0, 0], [0.5, 0, 0]], False, {(78, 78): 2.5}, True),
            ("Pt2", [[0, 0, 0], [3.0, 0, 0]], False, {(78, 78): 2.5}, False),
            ("Pt2", [[0.1, 5, 5], [9.9, 5, 5]], True, {(78, 78): 2.5}, True),
            ("Pt2", [[0.1, 5, 5], [9.9, 5, 5]], False, {(78, 78): 2.5}, False),
            (
                "PtCu",
                [[0, 0, 0], [3.0, 0, 0]],
                False,
                {(78, 78): 2.5, (29, 29): 2.0, (29, 78): 2.2, (78, 29): 2.2},
                False,
            ),
        ],
    )
    def test_untagged_cases(
        self, symbols: str, positions: list, pbc: bool, bl: dict, expect: bool
    ) -> None:
        a = Atoms(symbols, positions=positions, cell=[10, 10, 10], pbc=pbc)
        self._assert_equiv(a, bl, expect=expect)

    @pytest.mark.parametrize("seed", range(6))
    def test_random_cluster_both_outcomes(self, seed: int) -> None:
        n = int(np.random.default_rng(seed).integers(2, 5))
        dense = seed % 2 == 0
        pos = np.zeros((n, 3))
        pos[:, 0] = np.arange(n) * (0.4 if dense else 3.5)
        a = Atoms("Pt" * n, positions=pos, cell=[max(20, n * 4), 10, 10], pbc=False)
        self._assert_equiv(a, {(78, 78): 2.5}, expect=dense)


def test_cut_and_splice_surface_children_pass_clash_check() -> None:
    """Cut-and-splice children on a slab pass atoms_too_close_two_sets."""
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=8.0)
    n_slab, n_top = len(slab), 4
    slab_top = float(slab.positions[:, 2].max())
    blmin = blmin_for_atoms(
        slab
        + Atoms("Cu4", positions=[[0, 0, 0]] * n_top, cell=slab.cell, pbc=slab.pbc),
        ratio=0.5,
    )

    def _make_parent(seed: int) -> Atoms:
        r = np.random.default_rng(seed)
        pos = [
            [
                r.uniform(1, slab.cell[0, 0] - 1),
                r.uniform(1, slab.cell[1, 1] - 1),
                slab_top + 2.5 + i * 2.5,
            ]
            for i in range(n_top)
        ]
        combined = slab + Atoms("Cu4", positions=pos, cell=slab.cell, pbc=slab.pbc)
        combined.info["confid"] = seed
        return combined

    pairing = CutAndSplicePairing(
        slab,
        n_top,
        blmin,
        test_dist_to_slab=True,
        system_type="surface_cluster",
        rng=np.random.default_rng(0),
    )
    successes = 0
    for p1_seed, p2_seed in [(10, 20), (30, 40), (50, 60), (70, 80)]:
        child, _ = pairing.get_new_individual(
            [_make_parent(p1_seed), _make_parent(p2_seed)]
        )
        if child is None:
            continue
        successes += 1
        assert not atoms_too_close_two_sets(slab, child[n_slab:], blmin)
        assert len(child) == n_slab + n_top
        assert np.allclose(child.positions[:n_slab], slab.positions)
    assert successes >= 2


def test_mobile_only_copy_and_reconstruct() -> None:
    """_mobile_only_copy and _reconstruct_full_frame round-trip positions and info."""
    slab = build_pt111_slab(size=(2, 2, 2), vacuum=8.0)
    n_slab, n_top = len(slab), 3
    slab_top = float(slab.positions[:, 2].max())
    ads_pos = [[3.0, 3.0, slab_top + 2.5 + i * 2.5] for i in range(n_top)]
    full = slab + Atoms("Cu3", positions=ads_pos, cell=slab.cell, pbc=slab.pbc)
    full.info["confid"] = 42
    full.info["key_value_pairs"] = {"extinct": 0}

    mobile = _mobile_only_copy(full, n_slab)
    assert len(mobile) == n_top
    assert list(mobile.get_chemical_symbols()) == ["Cu"] * n_top
    assert mobile.info["confid"] == 42 and mobile.calc is None
    assert np.allclose(mobile.positions, ads_pos)

    reconstructed = _reconstruct_full_frame(mobile, slab)
    assert len(reconstructed) == n_slab + n_top and reconstructed.info["confid"] == 42
    assert np.allclose(reconstructed.positions[:n_slab], slab.positions)
    assert np.allclose(reconstructed.positions[n_slab:], ads_pos)


def _make_offspring_parents(
    shift: list[float],
) -> tuple[Atoms, Atoms, dict[str, Any]]:
    ctx, atoms_template, adaptive_config = make_gas_offspring_context(attach_emt=True)
    _OFFSPRING_WORKER_STATE.clear()
    _load_offspring_worker_state(ctx)
    p1 = atoms_template.copy()
    p1.calc = None
    p1.info = {"confid": 1, "key_value_pairs": {}, "data": {}}
    p2 = atoms_template.copy()
    p2.positions = p2.positions + np.array(shift)
    p2.calc = None
    p2.info = {"confid": 2, "key_value_pairs": {}, "data": {}}
    return p1, p2, adaptive_config


def test_pairing_attempt_count_in_worker_result() -> None:
    """_build_offspring_worker returns 'pairing_attempt_count' > 0 on successful pairing."""
    p1, p2, adaptive_config = _make_offspring_parents([0.5, 0.3, 0.1])
    successful = []
    try:
        for seed in range(10):
            result = _build_offspring_worker(
                {
                    "index": 0,
                    "a1": p1,
                    "a2": p2,
                    "mobile_only": False,
                    "task_seed": seed * 1000 + 1,
                    "operators_epoch": 0,
                    "adaptive_config": adaptive_config,
                    "current_mutation_probability": 0.0,
                }
            )
            assert isinstance(result["pairing_attempt_count"], int)
            if result["child"] is not None:
                successful.append(result)
    finally:
        _OFFSPRING_WORKER_STATE.clear()
    assert successful and all(r["pairing_attempt_count"] > 0 for r in successful)


def test_unary_failure_falls_back_to_crossover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missed twist or kick still yields the ordinary cut-and-splice child."""
    p1, p2, adaptive_config = _make_offspring_parents([0.4, -0.2, 0.3])
    monkeypatch.setattr(
        "scgo.algorithms.geneticalgorithm_go_torchsim.apply_unary_exploration",
        lambda *_args, **_kwargs: (None, ["rotational"]),
    )
    children = []
    try:
        for seed in range(8):
            result = _build_offspring_worker(
                {
                    "index": 0,
                    "a1": p1,
                    "a2": p2,
                    "mobile_only": False,
                    "mutation_only": True,
                    "task_seed": seed * 17 + 3,
                    "operators_epoch": 1,
                    "adaptive_config": adaptive_config,
                    "current_mutation_probability": 0.0,
                }
            )
            assert result["failure_reason"] != "mutation_failed"
            assert result["pairing_attempt_count"] > 0
            if result["child"] is not None:
                children.append(result)
        monkeypatch.setattr(
            "scgo.algorithms.geneticalgorithm_go_torchsim.draw_successful_mutation",
            lambda *_args, **_kwargs: (None, ["rattle"]),
        )
        forced = _build_offspring_worker(
            {
                "index": 0,
                "a1": p1,
                "a2": p2,
                "mobile_only": False,
                "mutation_only": True,
                "forced_mutation_only": True,
                "task_seed": 3,
                "operators_epoch": 1,
                "adaptive_config": adaptive_config,
                "current_mutation_probability": 0.0,
            }
        )
        assert forced["child"] is None
        assert forced["failure_reason"] == "mutation_failed"
    finally:
        _OFFSPRING_WORKER_STATE.clear()
    assert children and all(child["mutation_applied"] is False for child in children)


class TestMobileSelfClashArraysTagged:
    @staticmethod
    def _check_tagged(
        atoms: Atoms, blmin: dict[Any, float], *, skip_tag: int | None = None
    ) -> bool:
        src = atoms.copy()
        src.set_constraint()
        tags = np.asarray(src.get_tags(), dtype=int)
        pos = src.get_positions()
        if bool(np.any(src.get_pbc())):
            pos, _ = gather_positions_by_tag(
                pos, tags, src.cell.array, src.pbc, skip_tag=skip_tag
            )
        return mobile_self_clash_arrays(
            src.get_atomic_numbers(),
            pos,
            src.get_pbc(),
            src.get_cell(),
            blmin,
            skip_mask=build_same_moiety_mask(tags, split_tag_zero=True),
            tags=tags,
            split_tag_zero=True,
        )

    @pytest.mark.parametrize(
        ("symbols", "positions", "cell", "pbc", "tags", "blmin", "skip_tag", "expect"),
        [
            (
                "OH",
                [[0, 0, 0], [0.96, 0, 0]],
                [20, 20, 20],
                False,
                [1, 1],
                {(8, 8): 150.0, (8, 1): 150.0, (1, 1): 150.0},
                None,
                False,
            ),
            (
                "OHOH",
                [[0, 0, 0], [0.96, 0, 0], [0.5, 0, 0], [1.46, 0, 0]],
                [20, 20, 20],
                False,
                [1, 1, 2, 2],
                {(8, 8): 1.2, (8, 1): 1.1, (1, 1): 1.0},
                None,
                True,
            ),
            (
                "Pt2",
                [[0.2, 5, 5], [9.8, 5, 5]],
                [10, 10, 10],
                True,
                [1, 2],
                {(78, 78): 2.0},
                None,
                True,
            ),
            (
                "C2",
                [[0, 0, 0], [4, 0, 0]],
                [8, 8, 15],
                [True, True, False],
                [0, 0],
                {(6, 6): 1.2},
                0,
                False,
            ),
        ],
    )
    def test_tagged_cases(
        self, symbols, positions, cell, pbc, tags, blmin, skip_tag, expect
    ) -> None:
        atoms = Atoms(symbols, positions=positions, cell=cell, pbc=pbc, tags=tags)
        assert self._check_tagged(atoms, blmin, skip_tag=skip_tag) is expect


def test_append_unique_unit_vector_does_not_mutate_caller_array() -> None:
    vec = np.array([3.0, 4.0, 0.0])
    original = vec.copy()
    candidates: list[np.ndarray] = []
    append_unique_unit_vector(candidates, vec)
    assert np.array_equal(vec, original)
    assert len(candidates) == 1
    assert np.allclose(candidates[0], [0.6, 0.8, 0.0])


def test_pbc_neighbour_ranges_widens_for_sub_cutoff_altitude() -> None:
    narrow_cell = np.diag([1.4, 10.0, 20.0])
    ranges = _pbc_neighbour_ranges([True, True, False], narrow_cell, max_cutoff=2.2)
    assert ranges[0] == [-2, -1, 0, 1, 2]
    assert ranges[1] == [-1, 0, 1]
    assert ranges[2] == [0]


def test_mobile_self_clash_arrays_matches_ase_ga_standard_and_narrow_cells() -> None:
    """Array-first self-clash matches ASE-GA across non-PBC, standard PBC, and narrow cells."""
    rng = np.random.default_rng(42)
    blmin = build_blmin_from_zs([78, 79, 8, 1], ratio=0.7)

    # 1) Non-PBC and standard 2D PBC cells (fast single-pass pdist / MIC path)
    for cell, pbc in (
        (np.diag([20.0, 20.0, 20.0]), np.array([False, False, False])),
        (
            fcc111("Cu", size=(4, 4, 3), vacuum=12.0).cell.array.copy(),
            np.array([True, True, False]),
        ),
    ):
        for _ in range(25):
            pos = rng.uniform(0.0, 8.0, size=(8, 3))
            atoms = Atoms("Pt4Au4", positions=pos, cell=cell, pbc=pbc)
            ref = bool(atoms_too_close(atoms, blmin, use_tags=False))
            got = mobile_self_clash_arrays(
                atoms.get_atomic_numbers(), pos, pbc, cell, blmin
            )
            assert got is ref

    # 2) Narrow sub-blmin periodic cell (multi-image fallback must detect self-image clash!)
    narrow_cell = np.diag([1.6, 12.0, 18.0])
    narrow_pbc = np.array([True, True, False])
    narrow_atoms = Atoms(
        "Pt2",
        positions=[[0.2, 4.0, 9.0], [0.8, 9.0, 9.0]],
        cell=narrow_cell,
        pbc=narrow_pbc,
    )
    # Periodic x-width 1.6 < Pt-Pt blmin (~1.904) -> atom 0 clashes with its own x-image!
    assert (
        mobile_self_clash_arrays(
            narrow_atoms.get_atomic_numbers(),
            narrow_atoms.get_positions(),
            narrow_pbc,
            narrow_cell,
            blmin,
        )
        is True
    )

    # 3) Tagged moieties: intra-moiety OH bond (0.96 A < blmin) is masked, inter-moiety clashes
    oh_pair = Atoms(
        "OHOH",
        positions=[
            [0.0, 0.0, 10.0],
            [0.96, 0.0, 10.0],
            [4.0, 4.0, 10.0],
            [4.96, 4.0, 10.0],
        ],
        cell=np.diag([10.0, 10.0, 20.0]),
        pbc=(True, True, False),
        tags=[1, 1, 2, 2],
    )
    tags = np.asarray(oh_pair.get_tags(), dtype=int)
    same_mask = tags[:, None] == tags[None, :]
    assert (
        mobile_self_clash_arrays(
            oh_pair.get_atomic_numbers(),
            oh_pair.get_positions(),
            np.asarray(oh_pair.pbc, dtype=bool),
            oh_pair.cell.array,
            blmin,
            skip_mask=same_mask,
            tags=tags,
        )
        is False
    )
    # Move second OH within 0.8 A of first across periodic boundary -> must detect clash
    clashing_pos = oh_pair.get_positions().copy()
    clashing_pos[2] = [9.5, 0.0, 10.0]
    clashing_pos[3] = [10.46, 0.0, 10.0]
    assert (
        mobile_self_clash_arrays(
            oh_pair.get_atomic_numbers(),
            clashing_pos,
            np.asarray(oh_pair.pbc, dtype=bool),
            oh_pair.cell.array,
            blmin,
            skip_mask=same_mask,
            tags=tags,
        )
        is True
    )
    # Array-level gather_positions_by_tag unwraps split moieties across PBC.
    split_pos = np.array([[0.2, 0.0, 5.0], [9.4, 0.0, 5.0], [5.0, 5.0, 5.0]])
    gathered, changed = gather_positions_by_tag(
        split_pos, np.array([1, 1, 0]), np.diag([10.0, 10.0, 10.0]), [True, True, False]
    )
    assert changed is True
    assert abs(float(np.linalg.norm(gathered[1] - gathered[0])) - 0.8) < 1e-8


def test_mobile_self_clash_arrays_empty_blmin_and_sheet_pbc_exemption() -> None:
    """Empty blmin short-circuits False; periodic sheet tag==0 is exempted across all image shifts."""
    atoms = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    assert (
        mobile_self_clash_arrays(
            atoms.get_atomic_numbers(),
            atoms.get_positions(),
            atoms.get_pbc(),
            atoms.get_cell(),
            {},
        )
        is False
    )

    # SlabChecker defensively copies blmin so external mutations don't affect it.
    bl_mut = {(78, 78): 2.0}
    checker = SlabClashChecker(
        np.array([78]),
        np.array([[5.0, 5.0, 5.0]]),
        np.diag([10.0, 10.0, 10.0]),
        np.array([True, True, False]),
        bl_mut,
    )
    bl_mut.clear()
    assert checker.is_too_close(np.array([78]), np.array([[5.0, 5.0, 5.5]])) is True

    # Periodic tag==0 sheet with split_tag_zero=False spanning the cell triggers the
    # multi-image loop: tag==0 <-> tag==0 across T != 0 must NOT false-positive,
    # while a finite tag==1 moiety clashing with its own image at T != 0 MUST be caught.
    cell = np.diag([4.0, 10.0, 15.0])
    pbc = np.array([True, True, False])
    sheet_pos = np.array([[0.2, 5.0, 5.0], [3.8, 5.0, 5.0], [2.0, 5.0, 8.0]])
    sheet_num = np.array([6, 6, 8])
    sheet_tags = np.array([0, 0, 1])
    skip = build_same_moiety_mask(sheet_tags, split_tag_zero=False)
    bl_sheet = {(6, 6): 1.2, (6, 8): 1.2, (8, 8): 1.2}
    # C0 at x=0.2 and C1 at x=3.8 are 0.4 A apart across PBC, but both are tag==0 with split_tag_zero=False!
    assert (
        mobile_self_clash_arrays(
            sheet_num,
            sheet_pos,
            pbc,
            cell,
            bl_sheet,
            skip_mask=skip,
            tags=sheet_tags,
            split_tag_zero=False,
        )
        is False
    )
    # Now give finite tag==1 moiety a 3-atom chain (anchor in the middle so star-gather
    # keeps all 3 atoms unfolded at x=0.2, 1.8, 3.4 in the 4 A cell -> end-to-image dist 0.8 A < 1.2 A).
    oh_self_img_pos = np.array(
        [
            [0.2, 5.0, 5.0],
            [3.8, 5.0, 5.0],
            [1.8, 5.0, 8.0],
            [0.2, 5.0, 8.0],
            [3.4, 5.0, 8.0],
        ]
    )
    oh_num = np.array([6, 6, 8, 8, 8])
    oh_tags = np.array([0, 0, 1, 1, 1])
    skip_oh = build_same_moiety_mask(oh_tags, split_tag_zero=False)
    assert (
        mobile_self_clash_arrays(
            oh_num,
            oh_self_img_pos,
            pbc,
            cell,
            bl_sheet,
            skip_mask=skip_oh,
            tags=oh_tags,
            split_tag_zero=False,
        )
        is True
    )
