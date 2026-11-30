"""AU-compatible parent selection for exact-gas crossover."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from ase import Atoms

from scgo.symmetry.pair_selection import (
    _matched_coords,
    au_record,
    paired_rmsd,
    select_symmetric_parent_pair,
)
from tests.symmetry_fixtures import (
    SYMMETRY_TEST_TOL,
    build_case_cluster,
    kabsch_rmsd,
)


def _oh_case():
    from tests.symmetry_fixtures import SYMMETRY_CLUSTER_CASES

    return next(c for c in SYMMETRY_CLUSTER_CASES if c.label == "Pt6_Oh")


def test_au_self_pair_matches(rng) -> None:
    case = _oh_case()
    atoms = build_case_cluster(case, rng)
    record = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record is not None
    assert (
        _matched_coords(
            record, record, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
        )
        is not None
    )


def test_au_rejects_unequal_rep_counts(rng) -> None:
    case = _oh_case()
    atoms = build_case_cluster(case, rng)
    record_a = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record_a is not None
    assert record_a.representatives is not None
    record_b = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record_b is not None
    assert record_b.representatives is not None
    record_b = replace(
        record_b,
        representatives=list(record_b.representatives)[:-1],
    )
    assert (
        _matched_coords(
            record_a, record_b, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
        )
        is None
    )


def test_select_prefers_diverse_when_available(rng) -> None:
    case = _oh_case()
    base = build_case_cluster(case, rng)
    near = base.copy()
    far = build_case_cluster(case, np.random.default_rng(91_001))
    for atoms in (base, near, far):
        atoms.info["raw_score"] = -1.0
        atoms.info.setdefault("key_value_pairs", {})
    pop = [base, near, far]
    for i, member in enumerate(pop):
        member.info["confid"] = i + 1

    class _Pop:
        def __init__(self) -> None:
            self.pop = pop
            self.pairs: set[tuple[int, int]] = set()
            self.rng = np.random.default_rng(0)

        def update(self) -> None:
            return None

        def __get_fitness__(self, indices, with_history=True):
            assert with_history is False
            return [1.0 for _ in indices]

    population = _Pop()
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
    assert rmsd_near <= SYMMETRY_TEST_TOL or rmsd_near < rmsd_far

    chosen = select_symmetric_parent_pair(
        population,
        population.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=max(rmsd_near, SYMMETRY_TEST_TOL),
    )
    assert chosen is not None
    a, b = chosen
    dist_to_far = min(
        kabsch_rmsd(a.get_positions(), far.get_positions()),
        kabsch_rmsd(b.get_positions(), far.get_positions()),
    )
    if rmsd_far > max(rmsd_near, SYMMETRY_TEST_TOL):
        assert dist_to_far < 1e-8
    assert population.pairs == set()


def test_select_returns_near_clone_when_only_compatible(rng) -> None:
    case = _oh_case()
    a = build_case_cluster(case, rng)
    b = a.copy()
    for atoms, confid in ((a, 1), (b, 2)):
        atoms.info["raw_score"] = -1.0
        atoms.info["confid"] = confid

    class _Pop:
        def __init__(self) -> None:
            self.pop = [a, b]
            self.pairs = {(1, 2)}
            self.rng = np.random.default_rng(0)

        def update(self) -> None:
            return None

        def __get_fitness__(self, indices, with_history=True):
            assert with_history is False
            return [1.0 for _ in indices]

    population = _Pop()
    pairs_before = set(population.pairs)
    chosen = select_symmetric_parent_pair(
        population,
        population.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=0.0,
    )
    assert chosen is not None
    assert population.pairs == pairs_before


def test_select_none_when_no_compatible(rng) -> None:
    case = _oh_case()
    a = build_case_cluster(case, rng)
    # Different size / composition cannot match AU representatives.
    b = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    for atoms, confid in ((a, 1), (b, 2)):
        atoms.info["raw_score"] = -1.0
        atoms.info["confid"] = confid

    class _Pop:
        def __init__(self) -> None:
            self.pop = [a, b]
            self.pairs: set[tuple[int, int]] = set()
            self.rng = np.random.default_rng(0)

        def update(self) -> None:
            return None

        def __get_fitness__(self, indices, with_history=True):
            return [1.0 for _ in indices]

    assert (
        select_symmetric_parent_pair(
            _Pop(),
            np.random.default_rng(0),
            point_group=case.point_group,
            tol=SYMMETRY_TEST_TOL,
            rmsd_max=0.05,
        )
        is None
    )
