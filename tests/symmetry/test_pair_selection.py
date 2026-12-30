"""AU-compatible parent selection and representative blending for exact-gas crossover."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from numpy.random import Generator

from scgo.symmetry._frames import principal_axis, validated_linear_axis
from scgo.symmetry.analyze import analyze_cluster_symmetry
from scgo.symmetry.pair_selection import (
    _matched_coords,
    au_record,
    paired_rmsd,
    select_symmetric_parent_pair,
)
from scgo.symmetry.representatives import (
    blend_core_representatives,
    displace_core_representatives_along_free_axes,
)
from scgo.utils.comparators import PureInteratomicDistanceComparator
from tests.symmetry_fixtures import (
    SYMMETRY_TEST_TOL,
    build_case_cluster,
    kabsch_rmsd,
)


def _oh_case() -> Any:
    from tests.symmetry_fixtures import SYMMETRY_CLUSTER_CASES

    return next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")


def _boxed_atoms(
    symbols: str | list[str],
    positions: Any,
    *,
    cell: float = 20.0,
) -> Atoms:
    return Atoms(symbols, positions=positions, cell=[cell, cell, cell], pbc=False)


class _Pop:
    def __init__(
        self,
        pop: list[Atoms],
        *,
        pairs: set[tuple[int, int]] | None = None,
        fitness: list[float] | None = None,
    ) -> None:
        self.pop = pop
        self.pairs: set[tuple[int, int]] = set(pairs) if pairs is not None else set()
        self.rng = np.random.default_rng(0)
        self._fitness = fitness

    def update(
        self,
        *,
        _write_log: bool = True,
        _from_selection: bool = False,
    ) -> None:
        self.last_update_kwargs = {
            "_write_log": _write_log,
            "_from_selection": _from_selection,
        }
        return None

    def __get_fitness__(
        self, indices: list[int], with_history: bool = True
    ) -> list[float]:
        assert with_history is False
        if self._fitness is not None:
            return [self._fitness[i] for i in indices]
        return [1.0 for _ in indices]


def test_au_self_pair_matches(rng: Generator) -> None:
    case = _oh_case()
    atoms = build_case_cluster(case, rng)
    record = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record is not None
    assert record.multiplicities == (6,)
    assert isinstance(record.atomic_numbers, tuple)
    assert isinstance(record.representatives, tuple)
    assert not record.positions.flags.writeable
    matched = _matched_coords(
        record, record, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
    )
    assert matched is not None and len(matched[0]) == len(record.representatives)


def test_one_rep_paired_rmsd_nonzero_on_scaled_cluster(rng: Generator) -> None:
    case = _oh_case()
    base = build_case_cluster(case, rng)
    scaled = base.copy()
    pos = scaled.get_positions()
    com = pos.mean(axis=0)
    scaled.set_positions(com + 1.35 * (pos - com))

    rec_base = au_record(base, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    rec_scaled = au_record(scaled, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    assert rec_base is not None and rec_scaled is not None
    assert rec_base.representatives is not None and len(rec_base.representatives) == 1
    assert rec_base.com is not None and rec_scaled.com is not None
    assert (
        rec_scaled.representatives is not None and len(rec_scaled.representatives) == 1
    )

    r_base = float(
        np.linalg.norm(rec_base.positions[rec_base.representatives[0]] - rec_base.com)
    )
    r_scaled = float(
        np.linalg.norm(
            rec_scaled.positions[rec_scaled.representatives[0]] - rec_scaled.com
        )
    )
    expected = abs(r_base - r_scaled)
    assert expected > 0.3
    got = paired_rmsd(
        rec_base,
        rec_scaled,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert np.isclose(got, expected, atol=1e-8)


def test_au_rejects_unequal_rep_counts(rng: Generator) -> None:
    case = _oh_case()
    atoms = build_case_cluster(case, rng)
    record_a = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record_a is not None
    assert record_a.representatives is not None and len(record_a.representatives) >= 1
    record_b = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record_b is not None
    assert record_b.representatives is not None and len(record_b.representatives) >= 1
    record_b = replace(
        record_b,
        representatives=record_b.representatives[:-1],
    )
    assert (
        _matched_coords(
            record_a, record_b, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
        )
        is None
    )


def test_select_prefers_diverse_when_available(rng: Generator) -> None:
    case = _oh_case()
    base = build_case_cluster(case, rng)
    near = base.copy()
    far = base.copy()
    pos = far.get_positions()
    com = pos.mean(axis=0)
    far.set_positions(com + 1.35 * (pos - com))

    pop = [base, near, far]
    for i, member in enumerate(pop):
        member.info["raw_score"] = -1.0
        member.info.setdefault("key_value_pairs", {})
        member.info["confid"] = i + 1

    population = _Pop(pop)
    record_near = au_record(near, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    record_far = au_record(far, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    record_base = au_record(base, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    assert (
        record_near is not None and record_far is not None and record_base is not None
    )
    rmsd_near = paired_rmsd(
        record_base,
        record_near,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    rmsd_far = paired_rmsd(
        record_base,
        record_far,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    rmsd_max = max(rmsd_near, SYMMETRY_TEST_TOL)
    assert rmsd_near <= SYMMETRY_TEST_TOL
    assert rmsd_far > rmsd_max

    chosen = select_symmetric_parent_pair(
        population,
        population.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=rmsd_max,
    )
    assert chosen is not None
    a, b = chosen
    dist_to_far = min(
        kabsch_rmsd(a.get_positions(), far.get_positions()),
        kabsch_rmsd(b.get_positions(), far.get_positions()),
    )
    assert dist_to_far < 1e-8
    assert population.pairs == set()


def test_select_returns_near_clone_when_only_compatible(rng: Generator) -> None:
    case = _oh_case()
    a = build_case_cluster(case, rng)
    b = a.copy()
    for atoms, confid in ((a, 1), (b, 2)):
        atoms.info["raw_score"] = -1.0
        atoms.info["confid"] = confid

    population = _Pop([a, b], pairs={(1, 2)})
    pairs_before = set(population.pairs)
    chosen = select_symmetric_parent_pair(
        population,
        population.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=0.0,
    )
    assert chosen is not None and len(chosen) == 2
    assert population.pairs == pairs_before


def test_select_sanitizes_negative_and_nonfinite_fitness(rng: Generator) -> None:
    case = _oh_case()
    a = build_case_cluster(case, rng)
    b = a.copy()
    c = a.copy()
    pos = c.get_positions()
    com = pos.mean(axis=0)
    c.set_positions(com + 1.3 * (pos - com))
    for i, atoms in enumerate((a, b, c), start=1):
        atoms.info["raw_score"] = -1.0
        atoms.info["confid"] = i

    # Negative fitnesses must not multiply into a positive weight, and NaN/Inf
    # must not fail rng.choice.
    pop = _Pop([a, b, c], fitness=[-5.0, -4.0, float("nan")])
    chosen = select_symmetric_parent_pair(
        pop,
        pop.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=0.0,
    )
    assert chosen is not None and len(chosen) == 2

    # Only (b, c) has positive sanitized fitness product; must never select (a, b).
    pop_mixed = _Pop([a, b, c], fitness=[-10.0, 2.0, 3.0])
    chosen_mixed = select_symmetric_parent_pair(
        pop_mixed,
        pop_mixed.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=0.0,
    )
    assert chosen_mixed is not None
    ids = {m.info["confid"] for m in chosen_mixed}
    assert ids == {2, 3}


def test_select_none_when_no_compatible(rng: Generator) -> None:
    case = _oh_case()
    a = build_case_cluster(case, rng)
    # Different size / composition cannot match AU representatives.
    b = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    for atoms, confid in ((a, 1), (b, 2)):
        atoms.info["raw_score"] = -1.0
        atoms.info["confid"] = confid

    assert (
        select_symmetric_parent_pair(
            _Pop([a, b]),
            np.random.default_rng(0),
            point_group=case.point_group,
            tol=SYMMETRY_TEST_TOL,
            rmsd_max=0.05,
        )
        is None
    )


def test_cinfv_perpendicular_and_antiparallel_blending_and_rmsd() -> None:
    """Linear heteronuclear Cinfv chains align across perpendicular and flipped axes."""
    parent_a = _boxed_atoms(
        "PtAuAg", [[-2.6, 0.0, 0.0], [0.0, 0.0, 0.0], [2.8, 0.0, 0.0]]
    )
    # Rotated 90 deg to y-axis and flipped, with slightly stretched bonds.
    parent_b = _boxed_atoms(
        "PtAuAg", [[0.0, 2.9, 0.0], [0.0, 0.0, 0.0], [0.0, -3.1, 0.0]]
    )
    child, n_tried = blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(12),
        point_group="Cinfv",
        tol=1e-2,
        rmsd_max=0.5,
    )
    assert child is not None and n_tried >= 1
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "Cinfv"
    # Atoms remain well-separated along parent_a's x-axis without collapsing.
    xs = child.get_positions()[:, 0]
    assert xs[0] < xs[1] < xs[2]
    assert abs(xs[1] - xs[0]) > 2.4
    assert abs(xs[2] - xs[1]) > 2.6

    # Identical 90-deg rotated + flipped Cinfv has zero paired_rmsd.
    parent_a_rot = _boxed_atoms(
        "PtAuAg", [[0.0, 2.6, 0.0], [0.0, 0.0, 0.0], [0.0, -2.8, 0.0]]
    )
    rec_a = au_record(parent_a, point_group="Cinfv", tol=1e-2)
    rec_a_rot = au_record(parent_a_rot, point_group="Cinfv", tol=1e-2)
    rec_b = au_record(parent_b, point_group="Cinfv", tol=1e-2)
    assert rec_a is not None and rec_a_rot is not None and rec_b is not None
    assert paired_rmsd(rec_a, rec_a_rot, point_group="Cinfv", tol=1e-2) < 1e-8
    assert paired_rmsd(rec_a, rec_b, point_group="Cinfv", tol=1e-2) > 0.15


def test_dinfh_perpendicular_blending_and_center_cutoff() -> None:
    """Linear Dinfh Pt3 parents blend across perpendicular axes with small center noise."""
    parent_a = _boxed_atoms(
        "Pt3", [[-2.6, 0.0, 0.0], [1e-5, 0.0, 0.0], [2.6, 0.0, 0.0]]
    )
    parent_b = _boxed_atoms(
        "Pt3", [[0.0, -3.0, 0.0], [0.0, -1e-5, 0.0], [0.0, 3.0, 0.0]]
    )
    child, n_tried = blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(19),
        point_group="Dinfh",
        tol=1e-2,
        rmsd_max=0.5,
    )
    assert child is not None and n_tried >= 1
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "Dinfh"
    xs = np.sort(child.get_positions()[:, 0])
    assert 2.6 < (xs[2] - xs[1]) < 3.0
    assert abs((xs[1] - xs[0]) - (xs[2] - xs[1])) < 1e-4

    rec_a = au_record(parent_a, point_group="Dinfh", tol=1e-2)
    rec_b = au_record(parent_b, point_group="Dinfh", tol=1e-2)
    assert rec_a is not None and rec_b is not None
    assert paired_rmsd(rec_a, rec_b, point_group="Dinfh", tol=1e-2) > 0.2


def test_principal_axis_none_for_coincident_points() -> None:
    assert principal_axis(np.zeros((4, 3))) is None
    assert principal_axis(np.full((3, 3), 2.5)) is None


def test_kabsch_rmsd_zero_on_90_degree_rotation() -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.4, 0.3, -0.5],
            [-1.1, 2.2, 0.8],
            [0.7, -1.6, 2.1],
            [-2.0, -0.9, -1.4],
        ],
        dtype=np.float64,
    )
    rot_90_z = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    rotated = pts @ rot_90_z.T + np.array([3.5, -2.0, 1.2])
    assert kabsch_rmsd(pts, rotated) < 1e-12


@pytest.mark.parametrize("pg", ["Cinfv", "Dinfh"])
def test_infinite_groups_reject_nonfinite_planar_square_and_bent_triangles(
    pg: str,
) -> None:
    rng = np.random.default_rng(101)
    tol = 1e-2

    # 1. NaN / Inf positions return clean None / (None, 0) without LinAlgError.
    valid_linear = _boxed_atoms("Pt2", [[0.0, 0.0, -1.35], [0.0, 0.0, 1.35]])
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_pos = np.array([[0.0, 0.0, 0.0], [bad_val, 0.0, 2.7]])
        assert principal_axis(bad_pos) is None
        assert (
            validated_linear_axis(
                bad_pos, point_group=pg, tol=tol, atomic_numbers=[78, 78]
            )
            is None
        )
        bad_atoms = _boxed_atoms("Pt2", bad_pos)
        assert au_record(bad_atoms, point_group=pg, tol=tol) is None
        assert blend_core_representatives(
            bad_atoms, valid_linear, rng, point_group=pg, tol=tol, rmsd_max=0.5
        ) == (None, 0)
        assert blend_core_representatives(
            valid_linear, bad_atoms, rng, point_group=pg, tol=tol, rmsd_max=0.5
        ) == (None, 0)
        assert (
            displace_core_representatives_along_free_axes(
                bad_atoms, rng, strength=0.2, tol=tol, point_group=pg
            )
            is None
        )

    # 2. 2D D4h square never passes as Cinfv/Dinfh or collapses onto 1D.
    square_a = _boxed_atoms(
        "Pt4",
        [
            [1.35, 1.35, 0.0],
            [1.35, -1.35, 0.0],
            [-1.35, 1.35, 0.0],
            [-1.35, -1.35, 0.0],
        ],
    )
    square_b = square_a.copy()
    square_b.set_positions(square_a.get_positions() * 1.15)
    assert analyze_cluster_symmetry(square_a, tol=tol).point_group == "D4h"
    assert au_record(square_a, point_group=pg, tol=tol) is None
    assert blend_core_representatives(
        square_a, square_b, rng, point_group=pg, tol=tol, rmsd_max=0.5
    ) == (None, 0)
    assert (
        displace_core_representatives_along_free_axes(
            square_a, rng, strength=0.2, tol=tol, point_group=pg
        )
        is None
    )

    # 3. Bent Cs triangles (homonuclear scalene and heteronuclear) never collapse onto 1D.
    bent_pt3 = _boxed_atoms(
        "Pt3", [[0.0, 0.0, 0.0], [2.65, 0.0, 0.0], [0.75, 2.25, 0.0]]
    )
    bent_hetero = _boxed_atoms(
        "PtAuAg", [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [0.85, 2.2, 0.0]]
    )
    for bent in (bent_pt3, bent_hetero):
        assert analyze_cluster_symmetry(bent, tol=tol).point_group == "Cs"
        bent_scaled = bent.copy()
        bent_scaled.set_positions(bent.get_positions() * 1.1)
        assert au_record(bent, point_group=pg, tol=tol) is None
        assert blend_core_representatives(
            bent, bent_scaled, rng, point_group=pg, tol=tol, rmsd_max=0.5
        ) == (None, 0)
        assert (
            displace_core_representatives_along_free_axes(
                bent, rng, strength=0.2, tol=tol, point_group=pg
            )
            is None
        )


def test_dinfh_rejects_heteronuclear_linear_chain() -> None:
    rng = np.random.default_rng(77)
    co_a = _boxed_atoms("CO", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]])
    co_b = _boxed_atoms("CO", [[0.0, 0.0, 0.0], [0.0, 0.0, 1.28]])
    co_rec = au_record(co_a, point_group="Cinfv", tol=1e-2)
    assert co_rec is not None and co_rec.infinite is True
    assert co_rec.atomic_numbers == (6, 8)
    assert au_record(co_a, point_group="Dinfh", tol=1e-2) is None
    assert blend_core_representatives(
        co_a, co_b, rng, point_group="Dinfh", tol=1e-2, rmsd_max=0.5
    ) == (None, 0)
    assert (
        displace_core_representatives_along_free_axes(
            co_a, rng, strength=0.2, tol=1e-2, point_group="Dinfh"
        )
        is None
    )


def test_paired_rmsd_and_blend_core_representatives_permuted_c4v_pt8() -> None:
    r1, r2 = 1.8, 2.5
    a = _boxed_atoms(
        "Pt8",
        [
            [r1, 0.0, 0.0],
            [0.0, r1, 0.0],
            [-r1, 0.0, 0.0],
            [0.0, -r1, 0.0],
            [r2, 0.0, 2.4],
            [0.0, r2, 2.4],
            [-r2, 0.0, 2.4],
            [0.0, -r2, 2.4],
        ],
    )
    b = a[[5, 2, 7, 0, 3, 6, 1, 4]]
    rec_a = au_record(a, point_group="C4v", tol=0.1)
    rec_b = au_record(b, point_group="C4v", tol=0.1)
    assert rec_a is not None and rec_b is not None
    assert paired_rmsd(rec_a, rec_b, point_group="C4v", tol=0.1) == pytest.approx(
        0.0, abs=1e-8
    )

    child, _tried = blend_core_representatives(
        a, b, np.random.default_rng(0), point_group="C4v", tol=0.1
    )
    assert child is not None
    assert PureInteratomicDistanceComparator(tol=1e-4, pair_cor_max=1e-3).looks_like(
        a, child
    )


def test_polar_c2v_projection_and_blend_preserve_signed_polar_axis() -> None:
    """Multiplicity-1 polar sites project with signed dot product, not forced +|r|."""
    from scgo.symmetry.representatives import _project_aligned_reps_to_free_manifold

    pos_a = np.array(
        [[0, 0, 1.8], [1.4, 0, -0.6], [-1.4, 0, -0.6], [0, 0, -0.6]], dtype=np.float64
    )
    aligned_b_reps = np.array([[0.0, 0.0, -1.2], [1.6, 0.0, -0.6]], dtype=np.float64)
    free_axes = [[[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]]
    assert _project_aligned_reps_to_free_manifold(
        pos_a, [0, 1], aligned_b_reps, free_axes, mults_a=[1, 2]
    )[0, 2] == pytest.approx(-1.2, abs=1e-12)
    assert (
        _project_aligned_reps_to_free_manifold(
            pos_a, [0, 1], aligned_b_reps, free_axes, mults_a=[2, 2]
        )[0, 2]
        > 0.0
    )

    parent_a = _boxed_atoms("AuPt2", [[0, 0, 2.0], [1.35, 0, 0], [-1.35, 0, 0]])
    parent_b = _boxed_atoms("AuPt2", [[0, 0, -2.0], [1.45, 0, 0], [-1.45, 0, 0]])
    child, tried = blend_core_representatives(
        parent_a,
        parent_b,
        np.random.default_rng(7),
        point_group="C2v",
        tol=1e-2,
        rmsd_max=0.5,
    )
    assert child is not None and tried >= 1
    assert analyze_cluster_symmetry(child, tol=1e-2).point_group == "C2v"


def test_au_record_and_paired_rmsd_caches_are_content_keyed(rng: Generator) -> None:
    """In-place position mutations never return stale AuRecord or paired_rmsd entries."""
    case = _oh_case()
    atoms = build_case_cluster(case, rng)
    ref = atoms.copy()
    rec1 = au_record(atoms, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    assert rec1 is not None and rec1 is au_record(
        atoms, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
    )
    assert paired_rmsd(
        rec1, rec1, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
    ) == pytest.approx(0.0, abs=1e-12)

    pos = atoms.get_positions()
    atoms.set_positions(pos.mean(axis=0) + 1.25 * (pos - pos.mean(axis=0)))
    rec2 = au_record(atoms, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    rec_ref = au_record(ref, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
    assert rec2 is not None and rec_ref is not None and rec2 is not rec1
    assert (
        paired_rmsd(rec_ref, rec2, point_group=case.point_group, tol=SYMMETRY_TEST_TOL)
        > 0.2
    )


def test_dinfh_inversion_pairs_rejects_multiple_origin_atoms() -> None:
    """Two atoms near the inversion center cannot both be un-paired center atoms."""
    from scgo.symmetry._frames import dinfh_inversion_pairs

    pos = np.array(
        [[-2.5, 0.0, 0.0], [0.0, 0.0, 0.0], [1e-4, 0.0, 0.0], [2.5, 0.0, 0.0]],
        dtype=np.float64,
    )
    assert dinfh_inversion_pairs(pos, [78, 78, 78, 78], tol=1e-2) is None


def test_dinfh_inversion_pairs_bipartite_succeeds_where_greedy_fails() -> None:
    """Exact matching finds valid Dinfh pairing when greedy index order stalls."""
    from scgo.symmetry._frames import dinfh_inversion_pairs

    # Center-of-mass is exactly 0.0. With tol=0.10:
    # - atom 0 (-1.00) is closest to atom 4 (+0.98, d=0.02), which greedily
    #   steals atom 1's (-0.90) only valid partner (d=0.08 vs atom 5 d=0.17).
    # - exact matching pairs (0, 5) d=0.07 and (1, 4) d=0.08.
    xs = [-1.00, -0.90, -3.00, -5.00, 0.98, 1.07, 2.925, 4.925]
    pos = np.array([[x, 0.0, 0.0] for x in xs], dtype=np.float64)
    pairs = dinfh_inversion_pairs(pos, [78] * len(xs), tol=0.10)
    assert pairs == [(0, 5), (1, 4), (2, 6), (3, 7)]


def test_select_symmetric_parent_pair_passes_silent_update_flags(
    rng: Generator,
) -> None:
    """Selection-triggered population.update must not log or advance generation count."""
    pop = _Pop([])
    assert (
        select_symmetric_parent_pair(
            pop, rng, point_group="Td", tol=SYMMETRY_TEST_TOL, rmsd_max=0.05
        )
        is None
    )
    assert pop.last_update_kwargs == {
        "_write_log": False,
        "_from_selection": True,
    }


def test_paired_rmsd_returns_inf_for_empty_or_missing_ops_finite_record() -> None:
    """Finite AU records with empty reps or missing ops_world are incompatible (inf)."""
    from scgo.symmetry.pair_selection import AuRecord

    empty_rec = AuRecord(
        positions=np.zeros((0, 3), dtype=np.float64),
        atomic_numbers=(),
        representatives=(),
        infinite=False,
        ops_world=np.eye(3, dtype=np.float64)[None, :, :],
        symmetry_center=np.zeros(3, dtype=np.float64),
    )
    assert paired_rmsd(empty_rec, empty_rec, point_group="Td", tol=0.05) == float("inf")

    no_ops_rec = AuRecord(
        positions=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        atomic_numbers=(78, 78),
        representatives=(0,),
        infinite=False,
        ops_world=None,
    )
    assert paired_rmsd(no_ops_rec, no_ops_rec, point_group="Ci", tol=0.05) == float(
        "inf"
    )


def test_homotop_orbit_swap_preserves_outward_adsorbate_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All symmetry fragment_moves paths handle adsorbate_definition cleanly (drag vs homotop swap)."""
    from scgo.symmetry import fragment_moves as fm_mod
    from scgo.system_types.composition import AdsorbateDefinition

    # Symmetric D2h Pt2Au2 square core + OH adsorbate attached outward along +x
    # above atom 0 (Pt at [+1.5, 0, 0]).
    core_pos = np.array(
        [
            [1.5, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, -1.5, 0.0],
        ],
        dtype=np.float64,
    )
    ads_pos = np.array([[3.5, 0.0, 0.0], [4.47, 0.0, 0.0]], dtype=np.float64)
    atoms = Atoms(
        "Pt2Au2OH",
        positions=np.vstack([core_pos, ads_pos]),
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    atoms.set_tags([0, 0, 0, 0, 1, 1])
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt", "Au", "Au"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    # 1) Free-axis core move drags attached OH smoothly alongside its host atom.
    child_drag = fm_mod.mutate_core_fragment(
        atoms,
        np.random.default_rng(7),
        point_group="D2h",
        n_core=4,
        adsorbate_definition=ads_def,
        tol=0.05,
        rmsd_max=0.05,
    )
    assert child_drag is not None
    assert float(np.min(child_drag.get_all_distances(mic=False)[:4, 4:])) > 1.5
    assert np.isclose(child_drag.get_distance(4, 5), 0.97, atol=1e-6)

    # 2) exchange_core_fragments with adsorbate_definition drags OH cleanly.
    parent_b = atoms.copy()
    pb_pos = parent_b.get_positions()
    pb_pos[0, 0], pb_pos[1, 0] = 1.75, -1.75
    pb_pos[2, 1], pb_pos[3, 1] = 1.35, -1.35
    parent_b.set_positions(pb_pos)
    child_x = fm_mod.exchange_core_fragments(
        atoms,
        parent_b,
        np.random.default_rng(11),
        point_group="D2h",
        n_core=4,
        adsorbate_definition=ads_def,
        tol=0.05,
        rmsd_max=0.05,
    )
    assert child_x is not None
    assert float(np.min(child_x.get_all_distances(mic=False)[:4, 4:])) > 1.5
    assert np.isclose(child_x.get_distance(4, 5), 0.97, atol=1e-6)

    # 3) mutate_core_operators (unconstrained subgroup drop) drags OH cleanly.
    child_op = fm_mod.mutate_core_operators(
        atoms,
        np.random.default_rng(13),
        n_core=4,
        adsorbate_definition=ads_def,
        tol=0.05,
    )
    assert child_op is not None
    assert float(np.min(child_op.get_all_distances(mic=False)[:4, 4:])) > 1.5
    assert np.isclose(child_op.get_distance(4, 5), 0.97, atol=1e-6)

    # 4) Force branch 2 (homotop orbit swap) by disabling branch 1 linear steps:
    # Pt/Au coordinates permute in place while OH stays intact & outward-facing.
    monkeypatch.setattr(fm_mod, "_solve_reconstructed_rep_step", lambda *_a, **_k: None)
    child_swap = fm_mod.mutate_core_fragment(
        atoms,
        np.random.default_rng(7),
        point_group="D2h",
        n_core=4,
        adsorbate_definition=ads_def,
        tol=0.05,
        rmsd_max=0.05,
    )
    assert child_swap is not None
    assert np.allclose(child_swap.get_positions()[:2], core_pos[2:4], atol=1e-2)
    assert np.allclose(child_swap.get_positions()[4:], ads_pos, atol=1e-6)
    assert float(np.min(child_swap.get_all_distances(mic=False)[:4, 4:])) > 1.5


def test_polar_projection_uses_explicit_center_a() -> None:
    """_project_aligned_reps_to_free_manifold anchors 1D axes at center_a when given."""
    from scgo.symmetry.representatives import _project_aligned_reps_to_free_manifold

    pos_a = np.array([[0.0, 0.0, 2.0], [1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]])
    # Non-polar 1D ray along x (mult=2) anchored at center_a = [0, 0, 1.0],
    # where unweighted pos_a.mean(0) = [0, 0, 0.667] differs from center_a.
    center_a = np.array([0.0, 0.0, 0.0])
    aligned_b = np.array([[0.0, 0.0, 2.5], [2.0, 0.0, 0.0]])
    free_axes = [[[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]]
    proj = _project_aligned_reps_to_free_manifold(
        pos_a, [0, 1], aligned_b, free_axes, mults_a=[1, 2], center_a=center_a
    )
    # With center_a=[0,0,0], site 1 has fixed_perp=0 so it rescales cleanly to x=2.0.
    assert proj[1, 0] == pytest.approx(2.0, abs=1e-12)
    assert proj[1, 2] == pytest.approx(0.0, abs=1e-12)


def test_solve_clash_free_linear_step_respects_right_boundary_epsilon() -> None:
    """Linear step nudges past f_hi by +1e-6 and never returns a clashing step."""
    from scgo.symmetry.fragment_moves import _solve_clash_free_linear_step

    # Two Pt atoms (2*r_cov=2.72, clash_ratio=0.5 -> d_min=1.36) pass through
    # each other around t=0.5 along v.
    x0 = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    v = np.array([[4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]], dtype=np.float64)
    # Clashes when |(-2 + 4t) - (2 - 4t)| = |8t - 4| < 1.36 -> t in (0.33, 0.67).
    # Restrict max_t to right at f_hi + 5e-7 (within the +1e-6 safety margin):
    # only the left segment [t_lo, 0.33 - 1e-6] should be returned.
    t_star = _solve_clash_free_linear_step(
        x0, v, [78, 78], clash_ratio=0.5, min_rms=0.05, max_t=0.67 + 5e-7
    )
    assert t_star is not None
    assert t_star <= 0.33
    moved = x0 + t_star * v
    assert float(np.linalg.norm(moved[0] - moved[1])) >= 1.36


def test_mutate_core_operators_scores_without_repeated_molsymm_analyze(
    rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mutate_core_operators scores subgroups via subgroup_assembly without 8x analyze."""
    from scgo.symmetry import fragment_moves as fm_mod

    atoms = build_case_cluster(_oh_case(), rng)
    analyze_calls = 0
    real_try = fm_mod.try_molsymm_analysis_for_core

    def _spy_try(*args: Any, **kwargs: Any) -> Any:
        nonlocal analyze_calls
        analyze_calls += 1
        return real_try(*args, **kwargs)

    monkeypatch.setattr(fm_mod, "try_molsymm_analysis_for_core", _spy_try)
    child = fm_mod.mutate_core_operators(atoms, rng, tol=SYMMETRY_TEST_TOL)
    assert child is not None and len(child) == len(atoms)
    assert np.all(np.isfinite(child.get_positions()))
    # Initial analysis + at most 1 fallback analysis (never 1 + 8 subgroup probes).
    assert analyze_calls <= 2


def test_alloy_paired_rmsd_symmetric_across_different_atom_orders() -> None:
    """Alloy parents with different atom orders use each parent's own atomic_numbers."""
    parent_a = _boxed_atoms(
        ["Pt", "Pt", "Au", "Au"],
        [[1.4, 0.0, 0.0], [-1.4, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, -1.5, 0.0]],
    )
    # Same geometry with interleaved atom order ["Au", "Pt", "Au", "Pt"]
    perm = [2, 0, 3, 1]
    parent_b_same = parent_a[perm]
    parent_b_scaled = parent_b_same.copy()
    parent_b_scaled.set_positions(parent_b_same.get_positions() * 1.2)

    rec_a = au_record(parent_a, point_group="D2h", tol=SYMMETRY_TEST_TOL)
    rec_b_same = au_record(parent_b_same, point_group="D2h", tol=SYMMETRY_TEST_TOL)
    rec_b_scaled = au_record(parent_b_scaled, point_group="D2h", tol=SYMMETRY_TEST_TOL)
    assert rec_a is not None and rec_b_same is not None and rec_b_scaled is not None
    assert rec_a.atomic_numbers != rec_b_same.atomic_numbers

    assert paired_rmsd(
        rec_a, rec_b_same, point_group="D2h", tol=SYMMETRY_TEST_TOL
    ) == pytest.approx(0.0, abs=1e-8)
    assert paired_rmsd(
        rec_b_same, rec_a, point_group="D2h", tol=SYMMETRY_TEST_TOL
    ) == pytest.approx(0.0, abs=1e-8)

    d_ab = paired_rmsd(rec_a, rec_b_scaled, point_group="D2h", tol=SYMMETRY_TEST_TOL)
    d_ba = paired_rmsd(rec_b_scaled, rec_a, point_group="D2h", tol=SYMMETRY_TEST_TOL)
    assert np.isfinite(d_ab) and d_ab > 0.2
    assert d_ab == pytest.approx(d_ba, abs=1e-8)


def test_mutate_core_operators_works_at_loose_tol(rng: Generator) -> None:
    """mutate_core_operators scales step budget so loose tol >= 0.05 succeeds."""
    from scgo.symmetry.analyze import analyze_cluster_symmetry
    from scgo.symmetry.fragment_moves import mutate_core_operators

    atoms = build_case_cluster(_oh_case(), rng)
    child = mutate_core_operators(atoms, rng, tol=0.1)
    assert child is not None
    sym = analyze_cluster_symmetry(child, tol=0.1)
    assert sym.point_group != "Oh"
    assert sym.point_group != "C1"


def test_solve_reconstructed_rep_step_preserves_symmetry_on_noisy_d2h_core() -> None:
    """Anchoring linear step at frag.reconstruct(base_reps) keeps exact symmetry for t_star < 1."""
    from scgo.symmetry.analyze import analyze_positions, try_molsymm_analysis_for_core
    from scgo.symmetry.fragment_moves import _solve_reconstructed_rep_step

    # D2h cuboid (general-position orbit) with small asymmetric noise on all atoms.
    rng_noise = np.random.default_rng(7)
    base_coords = np.array(
        [
            [sx * 1.4, sy * 1.9, sz * 2.4]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    noisy_coords = base_coords + rng_noise.uniform(
        -0.002, 0.002, size=base_coords.shape
    )
    noisy = _boxed_atoms("Pt8", noisy_coords)
    ctx = try_molsymm_analysis_for_core(noisy, tol=0.05, point_group="D2h")
    assert ctx is not None
    analysis, start, end = ctx
    frag = analysis.fragmentation()
    reps = [int(i) for i in frag.representatives]
    pos = np.asarray(noisy.get_positions()[start:end], dtype=np.float64)
    zs = [int(z) for z in noisy.get_atomic_numbers()]

    target = pos[reps[0]] * 1.3
    full = _solve_reconstructed_rep_step(
        pos, reps, frag, 0, target, zs, clash_ratio=0.7, max_t=0.5
    )
    assert full is not None
    sym = analyze_positions(zs, full, tol=1e-5)
    assert sym.point_group == "D2h"


@pytest.mark.parametrize("pg", [None, "C1"])
def test_symmetrize_or_tag_core_non_mutating_on_c1_or_none(
    pg: str | None, pt3_atoms: Atoms
) -> None:
    """symmetrize_or_tag_core returns a copy without mutating caller atoms/info."""
    from scgo.symmetry.metadata import TAG_POINT_GROUP
    from scgo.symmetry.representatives import symmetrize_or_tag_core

    atoms = pt3_atoms.copy()
    atoms.info["key_value_pairs"] = {"existing": 1}
    out = symmetrize_or_tag_core(atoms, point_group=pg, tol=SYMMETRY_TEST_TOL)
    assert out is not None
    assert out is not atoms
    assert TAG_POINT_GROUP in out.info["key_value_pairs"]
    assert TAG_POINT_GROUP not in atoms.info["key_value_pairs"]
    assert atoms.info["key_value_pairs"] == {"existing": 1}


def test_displace_along_free_axes_anchors_jacobian_at_reconstruct_base() -> None:
    """Internal step in _displace_along_free_axes anchors at reconstruct_fn(out) and removes rigid motion."""
    from scgo.symmetry.representatives import _displace_along_free_axes

    # C2v AuPt2: rep 0 = Au on z-axis (mult 1), rep 1 = Pt on +x (mult 2).
    rep_pos = np.array([[0.0, 0.0, 1.5], [1.4, 0.0, -0.75]], dtype=np.float64)
    free_axes = [[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]]

    def _reconstruct(reps: np.ndarray) -> np.ndarray:
        return np.array(
            [reps[0], reps[1], [-reps[1, 0], reps[1, 1], reps[1, 2]]], dtype=np.float64
        )

    displaced = _displace_along_free_axes(
        rep_pos,
        free_axes,
        np.random.default_rng(11),
        strength=0.2,
        move_frac=1.0,
        reconstruct_fn=_reconstruct,
    )
    # Parameter-space displacement must be orthogonal to pure rigid translation (1, 1).
    delta_q = (displaced - rep_pos)[:, 2]
    assert abs(float(delta_q[0] + delta_q[1])) < 1e-10
    assert float(np.linalg.norm(delta_q)) > 1e-3


def test_build_point_group_representation_logs_linear_supergroup_lock(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Finite axial subgroup on a diatomic logs DEBUG and locks Dinfh; n>=3 rejects lock."""
    import logging

    from scgo.symmetry.constraints import build_point_group_representation

    pos_n3 = np.array(
        [[-2.6, 0.0, 0.0], [0.0, 0.0, 0.0], [2.6, 0.0, 0.0]], dtype=np.float64
    )
    assert (
        build_point_group_representation([78, 78, 78], pos_n3, "D2h", tol=1e-2) is None
    )

    pos_n2 = np.array([[-1.3, 0.0, 0.0], [1.3, 0.0, 0.0]], dtype=np.float64)
    with caplog.at_level(logging.DEBUG, logger="scgo.symmetry.constraints"):
        built = build_point_group_representation([78, 78], pos_n2, "D2h", tol=1e-2)
    assert built is not None
    rep, sym_pos = built
    assert rep.point_group == "Dinfh"
    assert sym_pos.shape == (2, 3)
    assert any("linear supergroup lock" in rec.message for rec in caplog.records)


def test_paired_rmsd_cache_is_canonical_under_argument_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """paired_rmsd(a, b) and paired_rmsd(b, a) share a single canonical cache entry."""
    from scgo.symmetry import pair_selection as ps_mod

    a = _boxed_atoms(
        "Pt4", [[1.4, 1.4, 0], [1.4, -1.4, 0], [-1.4, 1.4, 0], [-1.4, -1.4, 0]]
    )
    b = a.copy()
    b.set_positions(a.get_positions() * 1.18)
    rec_a = au_record(a, point_group="D4h", tol=SYMMETRY_TEST_TOL)
    rec_b = au_record(b, point_group="D4h", tol=SYMMETRY_TEST_TOL)
    assert rec_a is not None and rec_b is not None

    ps_mod._PAIRED_RMSD_CACHE.clear()
    calls = 0
    real_match = ps_mod._matched_coords

    def _spy(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_match(*args, **kwargs)

    monkeypatch.setattr(ps_mod, "_matched_coords", _spy)
    d_ab = paired_rmsd(rec_a, rec_b, point_group="D4h", tol=SYMMETRY_TEST_TOL)
    d_ba = paired_rmsd(rec_b, rec_a, point_group="D4h", tol=SYMMETRY_TEST_TOL)
    assert d_ab == pytest.approx(d_ba, abs=1e-12)
    assert calls == 1


def test_solve_clash_free_linear_step_clamps_clash_ratio_to_hard_cap() -> None:
    """_solve_clash_free_linear_step applies effective_clash_factor matching positions_geometry_ok."""
    from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
    from scgo.symmetry.fragment_moves import _solve_clash_free_linear_step

    # Two Pt atoms (2*r_cov=2.72). With hard cap 0.4, d_min = 1.088.
    # Start at x=+-0.4 (d=0.8 < 1.088) and move apart along v -> must reject stationary clash
    # or only accept t where d >= 1.088 even when clash_ratio=0.1 is requested.
    x0 = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    v = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float64)
    # At t=1.0, atoms coincide (d=0). Hard cap forbids d < 2.72 * 0.4 = 1.088 -> t <= (4 - 1.088)/4 = 0.728.
    t_star = _solve_clash_free_linear_step(
        x0, v, [78, 78], clash_ratio=0.1, min_rms=0.05, max_t=1.0
    )
    assert t_star is not None
    moved = x0 + t_star * v
    assert (
        float(np.linalg.norm(moved[0] - moved[1]))
        >= 2.72 * CLASH_HARD_CAP_FACTOR - 1e-4
    )


def test_paired_rmsd_rejects_invalid_tol_and_symmetry_helpers_covered() -> None:
    """paired_rmsd returns inf on NaN/negative tol; cover is_symmetry_broken and has_enumerable_wyckoff_plans."""
    from types import SimpleNamespace

    from scgo.metadata.atoms import set_tags
    from scgo.symmetry.assembly import has_enumerable_wyckoff_plans
    from scgo.symmetry.metadata import TAG_POINT_GROUP_BROKEN, is_symmetry_broken
    from scgo.symmetry.operators import parent_allows_detected_symmetry

    at = Atoms("Pt4", positions=[[0, 0, 0], [2.5, 0, 0], [2.5, 2.5, 0], [0, 2.5, 0]])
    rec = au_record(at, point_group="D4h", tol=SYMMETRY_TEST_TOL)
    assert rec is not None
    for bad_tol in (float("nan"), -1e-3, 0.0, float("inf")):
        assert paired_rmsd(rec, rec, point_group="D4h", tol=bad_tol) == float("inf")

    assert is_symmetry_broken(at) is False
    assert parent_allows_detected_symmetry(at) is True
    set_tags(at, point_group="D4h", point_group_order=16)
    assert parent_allows_detected_symmetry(at) is True
    set_tags(at, **{TAG_POINT_GROUP_BROKEN: True})
    assert is_symmetry_broken(at) is True
    assert parent_allows_detected_symmetry(at) is False

    at_c1 = at.copy()
    set_tags(
        at_c1, point_group="C1", point_group_order=1, **{TAG_POINT_GROUP_BROKEN: False}
    )
    assert parent_allows_detected_symmetry(at_c1) is False

    sites = [
        SimpleNamespace(multiplicity=1, degrees_of_freedom=0),
        SimpleNamespace(multiplicity=4, degrees_of_freedom=1),
    ]
    assert has_enumerable_wyckoff_plans(sites, [78, 78, 78, 78]) is True
    assert has_enumerable_wyckoff_plans(sites, [78, 78]) is False


def test_symmetry_rng_warning_empty_tag_omitted_and_fragment_alignment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cover #24 unseeded RNG warning, #42 empty sentinel omission, and #113 fragment/AU helpers."""
    from scgo.metadata.atoms import get_tag, set_tags
    from scgo.symmetry.analyze import analyze_positions
    from scgo.symmetry.fragment_moves import exchange_core_fragments
    from scgo.symmetry.metadata import (
        TAG_POINT_GROUP,
        apply_symmetry_tags,
        read_symmetry_tags,
    )
    from scgo.symmetry.operators import SymmetryOperatorMutation
    from scgo.symmetry.representatives import (
        align_finite_au_analyses,
        try_molsymm_analysis_for_core,
    )

    # #24: Constructing a symmetry operator with rng=None logs a reproducibility warning.
    with caplog.at_level("WARNING", logger="scgo.symmetry.operators"):
        SymmetryOperatorMutation(
            system_type="gas_cluster", target_point_group="Td", rng=None
        )
    assert any("without rng" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level("WARNING", logger="scgo.symmetry.operators"):
        SymmetryOperatorMutation(
            system_type="gas_cluster",
            target_point_group="Td",
            rng=np.random.default_rng(7),
        )
    assert not caplog.records

    # #42: Zero-atom "empty" sentinel is never written or returned by symmetry metadata helpers.
    empty_sym = analyze_positions([], np.zeros((0, 3)))
    holder = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    set_tags(holder, point_group="Td")
    apply_symmetry_tags(holder, empty_sym)
    assert get_tag(holder, TAG_POINT_GROUP, None) is None
    assert TAG_POINT_GROUP not in read_symmetry_tags(holder)

    set_tags(holder, point_group="empty")
    assert TAG_POINT_GROUP not in read_symmetry_tags(holder)

    # #113: align_finite_au_analyses and exchange_core_fragments on two 2-orbit D4h Pt8 clusters.
    def _d4h_pt8(r_inner: float, r_outer: float) -> Atoms:
        pts = [
            [r_inner, 0.0, 0.0],
            [-r_inner, 0.0, 0.0],
            [0.0, r_inner, 0.0],
            [0.0, -r_inner, 0.0],
            [r_outer, r_outer, 0.0],
            [-r_outer, r_outer, 0.0],
            [-r_outer, -r_outer, 0.0],
            [r_outer, -r_outer, 0.0],
        ]
        return Atoms("Pt8", positions=pts)

    pa = _d4h_pt8(1.85, 2.2)
    pb = _d4h_pt8(1.95, 2.4)
    ctx_a = try_molsymm_analysis_for_core(pa, tol=SYMMETRY_TEST_TOL, point_group="D4h")
    ctx_b = try_molsymm_analysis_for_core(pb, tol=SYMMETRY_TEST_TOL, point_group="D4h")
    assert ctx_a is not None and ctx_b is not None
    aligned = align_finite_au_analyses(
        pa,
        pb,
        ctx_a[0],
        ctx_b[0],
        start_a=ctx_a[1],
        end_a=ctx_a[2],
        start_b=ctx_b[1],
        end_b=ctx_b[2],
        tol=SYMMETRY_TEST_TOL,
    )
    assert aligned is not None
    assert len(aligned.reps_a) == 2
    assert aligned.aligned_b_reps.shape == (2, 3)

    child = exchange_core_fragments(
        pa,
        pb,
        np.random.default_rng(0),
        point_group="D4h",
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=1.5,
    )
    assert child is not None
    assert len(child) == 8
    assert child.get_chemical_symbols() == ["Pt"] * 8
    assert np.all(np.isfinite(child.get_positions()))
