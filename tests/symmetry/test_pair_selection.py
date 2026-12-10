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

    def update(self) -> None:
        return None

    def __get_fitness__(self, indices, with_history=True):
        assert with_history is False
        if self._fitness is not None:
            return [self._fitness[i] for i in indices]
        return [1.0 for _ in indices]


def test_au_self_pair_matches(rng) -> None:
    case = _oh_case()
    atoms = build_case_cluster(case, rng)
    record = au_record(
        atoms,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert record is not None
    assert record.shell_radii is not None
    assert record.multiplicities == [6]
    assert (
        _matched_coords(
            record, record, point_group=case.point_group, tol=SYMMETRY_TEST_TOL
        )
        is not None
    )


def test_one_rep_paired_rmsd_nonzero_on_scaled_cluster(rng) -> None:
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
    assert rec_base.shell_radii is not None and rec_scaled.shell_radii is not None

    expected = abs(float(rec_base.shell_radii[0]) - float(rec_scaled.shell_radii[0]))
    assert expected > 0.3
    got = paired_rmsd(
        rec_base,
        rec_scaled,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
    )
    assert np.isclose(got, expected, atol=1e-8)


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


def test_select_returns_near_clone_when_only_compatible(rng) -> None:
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
    assert chosen is not None
    assert population.pairs == pairs_before


def test_select_sanitizes_negative_and_nonfinite_fitness(rng) -> None:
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

    # Two negative fitnesses must not multiply into a positive weight, and NaN/Inf
    # must not crash rng.choice.
    pop = _Pop([a, b, c], fitness=[-5.0, -4.0, float("nan")])
    chosen = select_symmetric_parent_pair(
        pop,
        pop.rng,
        point_group=case.point_group,
        tol=SYMMETRY_TEST_TOL,
        rmsd_max=0.0,
    )
    assert chosen is not None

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


def test_select_none_when_no_compatible(rng) -> None:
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
