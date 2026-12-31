from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase_ga.data import DataConnection
from numpy.random import Generator

import scgo.algorithms.geneticalgorithm_go_torchsim as ga_mod
from scgo.ase_ga_patches.population import FitnessStrategyPopulation, Population
from scgo.database import close_data_connection, setup_database
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.comparators import (
    EnergyAndStructureComparator,
    PureInteratomicDistanceComparator,
)
from scgo.utils.diversity_scorer import DiversityScorer
from tests.helpers import create_paired_rngs, create_preparedb


class SymbolsComparator:
    """Minimal comparator: candidates with the same formula look alike."""

    def looks_like(self, a: Atoms, b: Atoms) -> bool:
        return bool(a.get_chemical_symbols() == b.get_chemical_symbols())


class FakeDC:
    def __init__(self, candidates: list[Atoms]) -> None:
        self._cands = candidates
        self.already_returned: set[Any] = set()

    def get_all_relaxed_candidates(self, **_kwargs: Any) -> list[Atoms]:
        return list(self._cands)

    def get_participation_in_pairing(self) -> tuple[dict[Any, Any], set[Any]]:
        # No history for this simple fake
        return ({}, set())


def _make_candidate(
    symbols: list[str], raw_score: float, confid: Any, relax_id: int
) -> Atoms:
    a = Atoms(symbols)
    a.set_cell([10.0, 10.0, 10.0])
    a.set_pbc(False)
    set_tags(a, raw_score=raw_score, ga_eligible=True)
    a.info["confid"] = confid
    a.info["relax_id"] = relax_id
    return a


def test_get_two_candidates_is_deterministic_with_seeded_rng() -> None:
    # Create three candidates with different raw scores
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid="c1", relax_id=1)
    c2 = _make_candidate(["Pt", "Pt", "Pt"], raw_score=-10.0, confid="c2", relax_id=2)
    c3 = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid="c3", relax_id=3)

    dc = FakeDC([c1, c2, c3])

    rng1, rng2 = create_paired_rngs(1234)

    pop1 = Population(dc, population_size=3, rng=rng1)
    pop2 = Population(dc, population_size=3, rng=rng2)

    pair1 = pop1.get_two_candidates()
    pair2 = pop2.get_two_candidates()

    assert pair1 is not None and pair2 is not None
    ids1 = tuple(sorted([pair1[0].info["confid"], pair1[1].info["confid"]]))
    ids2 = tuple(sorted([pair2[0].info["confid"], pair2[1].info["confid"]]))

    assert ids1 == ids2


def test_population_constructor_rejects_legacy_randomstate() -> None:
    import numpy as _np

    dc = FakeDC([])
    with pytest.raises(
        SCGOValidationError, match="rng must be an instance of numpy.random.Generator"
    ):
        Population(dc, population_size=2, rng=_np.random.RandomState(1))  # type: ignore[arg-type]


def test_population_update_stable_tie_order(rng: Generator) -> None:
    """Tied raw_score candidates are processed in relax_id/confid order."""
    pop = Population(FakeDC([]), population_size=3, rng=rng)
    tie_high = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=20, relax_id=2)
    tie_low = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=10, relax_id=1)

    for input_order in ([tie_high, tie_low], [tie_low, tie_high]):
        ordered = list(input_order)
        ordered.sort(key=pop._candidate_sort_key)
        assert [a.info["relax_id"] for a in ordered] == [1, 2]


def test_add_candidate_on_empty_population_does_not_raise(rng: Generator) -> None:
    """Adding to an empty population must not index ``self.pop[-1]``."""
    pop = Population(FakeDC([]), population_size=3, rng=rng)
    assert pop.pop == []

    candidate = _make_candidate(["Pt", "Pt"], raw_score=-4.0, confid="c1", relax_id=1)
    pop._add_candidate(candidate)

    assert [a.info["confid"] for a in pop.pop] == ["c1"]


@pytest.mark.parametrize(
    ("new_score", "expect_top"),
    [(-1.0, "c4"), (-3.0, "c3")],
    ids=["strictly_better_replaces_elite", "tie_keeps_incumbent"],
)
def test_duplicate_elite_replacement_and_tie_handling(
    new_score: float, expect_top: str, rng: Generator
) -> None:
    """Strictly better duplicate replaces top elite; tied duplicate keeps incumbent."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid="c1", relax_id=1)
    c2 = _make_candidate(["Pt", "Pt", "Pt"], raw_score=-10.0, confid="c2", relax_id=2)
    c3 = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid="c3", relax_id=3)
    pop = Population(
        FakeDC([c1, c2, c3]),
        population_size=3,
        comparator=SymbolsComparator(),
        rng=rng,
    )
    pop._add_candidate(
        _make_candidate(["Au", "Pt"], raw_score=new_score, confid="c4", relax_id=4)
    )
    assert pop.pop[0].info["confid"] == expect_top
    assert len(pop.pop) == 3


def test_add_candidate_evicts_worst_tie_by_relax_id(rng: Generator) -> None:
    """Equal raw scores evict the higher relax_id, matching init/update ordering."""
    pop = Population(
        FakeDC([]),
        population_size=2,
        comparator=SymbolsComparator(),
        rng=rng,
    )
    for confid, rid, syms in (
        ("worse", 9, ["Pt", "Pt"]),
        ("better", 1, ["Au", "Au"]),
        ("new", 3, ["Pd", "Pd"]),
    ):
        pop._add_candidate(
            _make_candidate(syms, raw_score=-5.0, confid=confid, relax_id=rid)
        )
    assert {a.info["confid"] for a in pop.pop} == {"better", "new"}


def test_get_two_candidates_returns_distinct_confids_for_two_candidate_pool(
    rng: Generator,
) -> None:
    """Sampling without replacement rules out confid collisions."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid="c1", relax_id=1)
    c2 = _make_candidate(["Pt", "Pt", "Pt"], raw_score=-10.0, confid="c2", relax_id=2)

    pop = Population(FakeDC([c1, c2]), population_size=2, rng=rng)
    for _ in range(10):
        pair = pop.get_two_candidates()
        assert pair is not None
        assert pair[0].info["confid"] != pair[1].info["confid"]


# ---------------------------------------------------------------------------
# Tests for in-memory update (new_cand=...) path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_candidate", [True, False])
def test_update_with_new_cand_skips_db_read(
    with_candidate: bool, rng: Generator
) -> None:
    """Passing new_cand (populated or empty) must not trigger a DB read."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=1, relax_id=1)
    dc = FakeDC([c1])
    pop = Population(dc, population_size=3, rng=rng)
    call_log: list[str] = []

    def _fake_get_relaxed(*_a: Any, **_k: Any) -> list[Atoms]:
        call_log.append("called")
        return []

    dc.get_all_relaxed_candidates = _fake_get_relaxed  # type: ignore[method-assign]

    new_cand = (
        [_make_candidate(["Pt", "Pt"], raw_score=-3.0, confid=2, relax_id=2)]
        if with_candidate
        else []
    )
    pop.update(new_cand=new_cand)
    assert not call_log
    assert any(a.info["confid"] == 2 for a in pop.pop) is with_candidate
    if not with_candidate:
        assert len(pop.pop) == 1


def test_update_with_new_cand_syncs_already_returned_prevents_db_refetch(
    tmp_path: Path, rng: Generator
) -> None:
    """After update(new_cand=[...]), a fallback update() must not re-fetch the same gaids.

    Uses a real DataConnection so that ``already_returned`` and ``only_new=True``
    behave as they do in a live GA run.
    """
    pt2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pt2.center(vacuum=5.0)
    db_path = tmp_path / "nodup.db"
    prep = create_preparedb(pt2, db_path, population_size=5)

    cand = pt2.copy()
    set_tags(cand, raw_score=-1.0)
    prep.add_unrelaxed_candidate(cand, description="cand:0")
    da = DataConnection(str(db_path))

    # Build Population BEFORE adding confid=2 to DB so confid=2 is genuinely new.
    pop = Population(da, population_size=5, rng=rng)
    assert 2 not in da.already_returned

    rel = pt2.copy()
    rel.info["confid"] = 2
    rel.info["key_value_pairs"] = {"raw_score": -1.0, "ga_eligible": True}
    rel.info["data"] = {}
    rel.calc = SinglePointCalculator(rel, energy=-1.0)
    da.add_relaxed_step(rel)

    pop.update(new_cand=[rel])
    assert 2 in da.already_returned

    added: list[int] = []
    orig_add = pop._add_candidate

    def _spy_add(a: Atoms) -> None:
        added.append(int(a.info.get("confid", -1)))
        orig_add(a)

    pop._add_candidate = _spy_add  # type: ignore[method-assign]
    pop.update(new_cand=None)
    assert added == []


def test_update_with_new_cand_ineligible_excluded(rng: Generator) -> None:
    """Candidates tagged ga_eligible=False must be filtered out by update(new_cand=...)."""
    c_good = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=1, relax_id=1)
    c_bad = _make_candidate(["Pt", "Pt"], raw_score=-3.0, confid=2, relax_id=2)
    set_tags(c_bad, ga_eligible=False)
    dc = FakeDC([c_good])
    pop = Population(dc, population_size=5, rng=rng)

    pop.update(new_cand=[c_good, c_bad])

    confids = [a.info["confid"] for a in pop.pop]
    assert 2 not in confids, "ga_eligible=False candidate must not enter pop"


def test_fitness_strategy_population_update_accepts_new_cand(
    rng: Generator,
) -> None:
    """FitnessStrategyPopulation.update must accept new_cand without TypeError."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=1, relax_id=1)
    dc = FakeDC([c1])
    pop = FitnessStrategyPopulation(
        data_connection=dc,
        population_size=3,
        fitness_strategy="low_energy",
        rng=rng,
    )
    c2 = _make_candidate(["Pt", "Pt"], raw_score=-3.0, confid=2, relax_id=2)
    pop.update(new_cand=[c2])
    assert any(a.info["confid"] == 2 for a in pop.pop)


def test_fitness_strategy_population_diversity_update_with_new_cand(
    rng: Generator,
) -> None:
    """FitnessStrategyPopulation with DIVERSITY strategy increments generation count."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=1, relax_id=1)
    c1.set_positions([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    c1.set_cell([10.0, 10.0, 10.0])
    dc = FakeDC([c1])

    comparator = PureInteratomicDistanceComparator(n_top=2)
    # Empty DiversityScorer evaluates to False via __len__, so Population.update
    # must check ``is not None`` rather than truthiness.
    scorer = DiversityScorer(reference_structures=[], comparator=comparator)
    assert not scorer
    pop = FitnessStrategyPopulation(
        data_connection=dc,
        population_size=5,
        fitness_strategy="diversity",
        diversity_scorer=scorer,
        diversity_update_interval=1,
        rng=rng,
    )
    assert pop._generation_count == 0

    c2 = _make_candidate(["Pt", "Pt"], raw_score=-3.0, confid=2, relax_id=2)
    c2.set_positions([[0.1, 0.0, 0.0], [2.6, 0.0, 0.0]])
    c2.set_cell([10.0, 10.0, 10.0])
    pop.update(new_cand=[c2])

    assert pop._generation_count == 1
    assert len(scorer.reference_structures) == 1


def test_relax_unrelaxed_candidates_ineligible_not_in_pop(
    tmp_path: Path, rng: Generator
) -> None:
    """Ineligible structures written to DB must stay out of the population."""
    pt3 = Atoms(
        "Pt3",
        positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]],
        cell=[10] * 3,
    )
    db_path = tmp_path / "ineligible_pop.db"
    prep = create_preparedb(pt3, db_path, population_size=10)
    cand = pt3.copy()
    set_tags(cand, raw_score=-1.0)
    prep.add_unrelaxed_candidate(cand, description="cand:0")

    da = DataConnection(str(db_path))

    class _DisconnectedRelaxer:
        def relax_batch(self, batch: list[Atoms]) -> list[tuple[float, Atoms]]:
            return [
                (
                    -999.0,
                    Atoms(
                        symbols=a.get_chemical_symbols(),
                        positions=[[0, 0, 0], [50, 0, 0], [100, 0, 0]],
                        cell=a.get_cell(),
                        pbc=a.get_pbc(),
                    ),
                )
                for a in batch
            ]

    pop = Population(da, population_size=5, rng=rng)
    assert len(pop.pop) == 0

    called_db_read: list[str] = []
    original_garc = da.get_all_relaxed_candidates

    def _track_garc(*args: Any, **kwargs: Any) -> Any:
        called_db_read.append("garc")
        return original_garc(*args, **kwargs)

    da.get_all_relaxed_candidates = _track_garc

    ga_mod._relax_unrelaxed_candidates(
        da,
        _DisconnectedRelaxer(),  # type: ignore[arg-type]
        population=pop,
        write_ctx=ga_mod._build_ga_write_context(
            composition=["Pt", "Pt", "Pt"],
            system_type="gas_cluster",
            validation=StructureValidationPolicy(),
        ),
    )

    assert len(pop.pop) == 0
    assert not called_db_read


# ---------------------------------------------------------------------------
# O(pop) uniqueness: looks_like counter tests
# ---------------------------------------------------------------------------


class CountingComparator:
    """Comparator that tracks call count and delegates to SymbolsComparator."""

    def __init__(self) -> None:
        self.call_count = 0

    def looks_like(self, a: Atoms, b: Atoms) -> bool:
        self.call_count += 1
        return bool(a.get_chemical_symbols() == b.get_chemical_symbols())


def test_looks_like_counter_rules_for_unique_reject_replace(rng: Generator) -> None:
    """Unique starts at 0; reject increments incumbent; replacement carries L+1."""
    comp = SymbolsComparator()
    base = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid=1, relax_id=1)
    pop = Population(FakeDC([base]), population_size=2, comparator=comp, rng=rng)
    assert pop.pop[0].info.get("looks_like") == 0

    # Rejected duplicate increments incumbent
    reject = _make_candidate(["Au", "Pt"], raw_score=-4.0, confid=2, relax_id=2)
    pop._add_candidate(reject)
    assert pop.pop[0].info["looks_like"] == 1
    assert pop.pop[0].info["confid"] == 1

    # Replacement keeps and increments discovery history (L+1)
    pop.pop[0].info["looks_like"] = 3
    replace = _make_candidate(["Au", "Pt"], raw_score=-1.0, confid=3, relax_id=3)
    pop._add_candidate(replace)
    assert pop.pop[0].info["confid"] == 3
    assert pop.pop[0].info["looks_like"] == 4


def test_count_looks_like_stays_o_pop(rng: Generator) -> None:
    """_add_candidate compares only against current pop members (no unbounded history list)."""
    comp = CountingComparator()
    c1 = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid=1, relax_id=1)
    c2 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=2, relax_id=2)
    pop = Population(FakeDC([c1, c2]), population_size=2, comparator=comp, rng=rng)
    assert not hasattr(pop, "all_cand")
    pop_size = len(pop.pop)

    for i in range(3, 20):
        pop._add_candidate(
            _make_candidate(["Au", "Pt"], raw_score=-10.0, confid=i, relax_id=i)
        )

    comp.call_count = 0
    new = _make_candidate(["Au", "Pt"], raw_score=-2.0, confid=99, relax_id=99)
    pop._add_candidate(new)
    assert comp.call_count <= pop_size


def test_init_pop_looks_like_counts_duplicates_in_remaining(rng: Generator) -> None:
    """_initialize_pop: duplicates beyond pop_size must still increment incumbent."""
    comp = SymbolsComparator()
    # pop_size=1, two identical candidates beyond that
    c1 = _make_candidate(["Au", "Pt"], raw_score=-1.0, confid=1, relax_id=1)
    c2 = _make_candidate(["Au", "Pt"], raw_score=-2.0, confid=2, relax_id=2)
    c3 = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid=3, relax_id=3)

    pop = Population(
        FakeDC([c1, c2, c3]),
        population_size=1,
        comparator=comp,
        rng=rng,
    )
    assert len(pop.pop) == 1
    # Two duplicates were seen (c2 and c3 look like c1)
    assert pop.pop[0].info["looks_like"] == 2


@pytest.mark.parametrize("strategy", ["high_energy", "diversity"])
def test_fitness_strategy_get_two_candidates_two_member_and_tied_pools(
    strategy: str, rng: Generator
) -> None:
    """get_two_candidates must not fail on 2-member or tied-min fitness pools."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=1, relax_id=1)
    c1.set_positions([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    c2 = _make_candidate(["Au", "Pt"], raw_score=-10.0, confid=2, relax_id=2)
    c2.set_positions([[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]])
    c3 = _make_candidate(["Pd", "Pt"], raw_score=-10.0, confid=3, relax_id=3)
    c3.set_positions([[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]])

    scorer = (
        DiversityScorer(
            reference_structures=[c2],
            comparator=PureInteratomicDistanceComparator(n_top=2),
        )
        if strategy == "diversity"
        else None
    )

    # 2-candidate pool with distinct scores
    pop2 = FitnessStrategyPopulation(
        data_connection=FakeDC([c1, c2]),
        population_size=2,
        fitness_strategy=strategy,
        diversity_scorer=scorer,
        rng=rng,
    )
    pair2 = pop2.get_two_candidates()
    assert pair2 is not None
    assert pair2[0].info["confid"] != pair2[1].info["confid"]

    # 3-candidate pool with tied minimum fitness
    pop3 = FitnessStrategyPopulation(
        data_connection=FakeDC([c1, c2, c3]),
        population_size=3,
        fitness_strategy=strategy,
        diversity_scorer=scorer,
        rng=rng,
    )
    pair3 = pop3.get_two_candidates()
    assert pair3 is not None
    assert pair3[0].info["confid"] != pair3[1].info["confid"]

    # All-tied negative scores under high_energy
    c4 = _make_candidate(["Ag", "Pt"], raw_score=-5.0, confid=4, relax_id=4)
    c4.set_positions([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    pop_tied = FitnessStrategyPopulation(
        data_connection=FakeDC([c1, c4]),
        population_size=2,
        fitness_strategy=strategy,
        diversity_scorer=scorer,
        rng=rng,
    )
    pair_tied = pop_tied.get_two_candidates()
    assert pair_tied is not None
    assert pair_tied[0].info["confid"] != pair_tied[1].info["confid"]


@pytest.mark.parametrize("bad_interval", [0, -1, False])
def test_fitness_strategy_rejects_invalid_diversity_update_interval(
    bad_interval: int, rng: Generator
) -> None:
    with pytest.raises(SCGOValidationError, match="diversity_update_interval"):
        FitnessStrategyPopulation(
            data_connection=FakeDC([]),
            population_size=3,
            fitness_strategy="diversity",
            diversity_update_interval=bad_interval,
            rng=rng,
        )


def test_add_candidate_does_not_evict_better_tied_incumbent(rng: Generator) -> None:
    """Equal raw_score newcomer with worse relax_id must not evict incumbent."""
    pop = Population(
        FakeDC([]),
        population_size=2,
        comparator=SymbolsComparator(),
        rng=rng,
    )
    first = _make_candidate(["Au", "Au"], raw_score=-5.0, confid="first", relax_id=1)
    second = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid="second", relax_id=3)
    worse_tie = _make_candidate(
        ["Pd", "Pd"], raw_score=-5.0, confid="worse", relax_id=9
    )
    pop._add_candidate(first)
    pop._add_candidate(second)
    pop._add_candidate(worse_tie)

    assert [a.info["confid"] for a in pop.pop] == ["first", "second"]


def test_add_candidate_matches_init_looks_like_for_worse_duplicates(
    rng: Generator,
) -> None:
    """Worse duplicates arriving after pop is full still increment looks_like."""
    comp = SymbolsComparator()
    c1 = _make_candidate(["Au", "Pt"], raw_score=-1.0, confid=1, relax_id=1)
    c2 = _make_candidate(["Au", "Pt"], raw_score=-2.0, confid=2, relax_id=2)
    c3 = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid=3, relax_id=3)

    pop_init = Population(
        FakeDC([c1, c2, c3]), population_size=1, comparator=comp, rng=rng
    )
    pop_inc = Population(
        FakeDC([c1.copy()]), population_size=1, comparator=comp, rng=rng
    )
    pop_inc.update(new_cand=[c2.copy(), c3.copy()])

    assert pop_inc.pop[0].info["looks_like"] == pop_init.pop[0].info["looks_like"] == 2


def test_get_two_candidates_and_write_log_handle_missing_ids(
    tmp_path: Path, rng: Generator
) -> None:
    """Missing confid and relax_id must not raise TypeError or KeyError."""
    c1 = _make_candidate(["Pt", "Pt"], raw_score=-5.0, confid=None, relax_id=1)
    c2 = _make_candidate(["Au", "Pt"], raw_score=-3.0, confid=2, relax_id=2)
    c1.info.pop("relax_id")
    logfile = tmp_path / "pop.log"
    pop = Population(FakeDC([c1, c2]), population_size=2, logfile=str(logfile), rng=rng)
    pop._write_log()
    assert logfile.exists()
    log_line = logfile.read_text().strip()
    assert log_line.endswith(": 2,0")
    pair = pop.get_two_candidates()
    assert pair is not None
    assert {pair[0].info.get("confid"), pair[1].info.get("confid")} == {None, 2}


def test_fitness_strategy_high_energy_eviction_and_duplicate_replacement(
    rng: Generator,
) -> None:
    """high_energy keeps the highest-energy structures and replaces worse duplicates."""
    # raw_score = -energy, so raw_score=-9 => E=+9 (highest energy).
    c_e1 = _make_candidate(["Pt", "Pt"], raw_score=-1.0, confid=1, relax_id=1)
    c_e3 = _make_candidate(["Au", "Au"], raw_score=-3.0, confid=2, relax_id=2)
    c_e7 = _make_candidate(["Pd", "Pd"], raw_score=-7.0, confid=3, relax_id=3)
    c_e9 = _make_candidate(["Ag", "Ag"], raw_score=-9.0, confid=4, relax_id=4)

    pop = FitnessStrategyPopulation(
        data_connection=FakeDC([c_e1, c_e3]),
        population_size=2,
        fitness_strategy="high_energy",
        comparator=SymbolsComparator(),
        rng=rng,
    )
    assert [a.info["confid"] for a in pop.pop] == [2, 1]
    assert [a.info["fitness"] for a in pop.pop] == [3.0, 1.0]

    # Admission + eviction of lower-energy incumbents when 2 higher-energy ones arrive.
    pop.update(new_cand=[c_e7, c_e9])
    assert [a.info["confid"] for a in pop.pop] == [4, 3]
    assert [a.info["fitness"] for a in pop.pop] == [9.0, 7.0]

    # Duplicate of e9 (confid=4) with LOWER energy (+5.0 => raw_score=-5.0) is rejected.
    worse_dup = _make_candidate(["Ag", "Ag"], raw_score=-5.0, confid=5, relax_id=5)
    pop._add_candidate(worse_dup)
    assert [a.info["confid"] for a in pop.pop] == [4, 3]
    assert pop.pop[0].info["looks_like"] == 1

    # Duplicate of e7 (confid=3) with HIGHER energy (+12.0 => raw_score=-12.0) replaces -> #1.
    better_dup = _make_candidate(["Pd", "Pd"], raw_score=-12.0, confid=6, relax_id=6)
    pop._add_candidate(better_dup)
    assert [a.info["confid"] for a in pop.pop] == [6, 4]
    assert [a.info["fitness"] for a in pop.pop] == [12.0, 9.0]
    assert pop.pop[0].info["looks_like"] == 1


def test_fitness_strategy_diversity_eviction_duplicate_and_reference_refresh(
    rng: Generator,
) -> None:
    """diversity ranks/evicts by diversity and refreshes fitness + order on ref update."""

    def _pt2(bond: float, raw_score: float, confid: int, relax_id: int) -> Atoms:
        a = _make_candidate(
            ["Pt", "Pt"], raw_score=raw_score, confid=confid, relax_id=relax_id
        )
        a.set_positions([[0.0, 0.0, 0.0], [bond, 0.0, 0.0]])
        return a

    ref = _pt2(2.0, raw_score=-1.0, confid=100, relax_id=0)
    comparator = PureInteratomicDistanceComparator(n_top=2, tol=0.05, pair_cor_max=0.05)
    scorer = DiversityScorer(reference_structures=[ref], comparator=comparator)

    # Assign raw_score inversely to diversity so raw_score ranking would pick d1, d2.
    d1 = _pt2(2.1, raw_score=-1.0, confid=1, relax_id=1)  # |d - 2.0| = 0.1
    d2 = _pt2(2.5, raw_score=-3.0, confid=2, relax_id=2)  # |d - 2.0| = 0.5
    d3 = _pt2(0.8, raw_score=-7.0, confid=3, relax_id=3)  # |d - 2.0| = 1.2
    d4 = _pt2(4.0, raw_score=-10.0, confid=4, relax_id=4)  # |d - 2.0| = 2.0

    pop = FitnessStrategyPopulation(
        data_connection=FakeDC([d1, d2]),
        population_size=2,
        fitness_strategy="diversity",
        diversity_scorer=scorer,
        diversity_update_interval=2,
        comparator=comparator,
        rng=rng,
    )
    assert [a.info["confid"] for a in pop.pop] == [2, 1]

    # First update (gen 1 < interval 2): admits d3 & d4, evicting less-diverse d1 & d2.
    pop.update(new_cand=[d3, d4])
    assert [a.info["confid"] for a in pop.pop] == [4, 3]
    fit_d4_before = pop.pop[0].info["fitness"]
    fit_d3_before = pop.pop[1].info["fitness"]
    assert fit_d4_before > fit_d3_before > 0.0

    # Near-duplicate of d3 (within tol=0.05): more diverse (0.78 -> |d-2|=1.22) replaces d3,
    # while less diverse (0.80 -> |d-2|=1.20) is rejected despite better raw_score.
    d3_better = _pt2(0.78, raw_score=-9.0, confid=5, relax_id=5)
    assert comparator.looks_like(d3_better, d3)
    pop._add_candidate(d3_better)
    assert [a.info["confid"] for a in pop.pop] == [4, 5]
    d3_worse = _pt2(0.80, raw_score=-0.5, confid=6, relax_id=6)
    assert comparator.looks_like(d3_worse, d3_better)
    pop._add_candidate(d3_worse)
    assert [a.info["confid"] for a in pop.pop] == [4, 5]

    # Second update (gen 2 == interval 2): adds best=d4 (confid=4), NOT highest raw_score,
    # to references -> references become [2.0, 4.0], dropping d4's diversity below d3_better
    # and refreshing both atoms.info["fitness"] and self.pop order in-place!
    pop.update(new_cand=[])
    assert len(scorer.reference_structures) == 2
    assert scorer.reference_structures[-1].info["confid"] == 4
    assert [a.info["confid"] for a in pop.pop] == [5, 4]
    assert pop.pop[0].info["fitness"] == pytest.approx(scorer.score(pop.pop[0]))
    assert pop.pop[1].info["fitness"] == pytest.approx(scorer.score(pop.pop[1]))
    assert pop.pop[1].info["fitness"] < fit_d4_before


def test_population_outlier_invariance_and_unused_pair_mask() -> None:
    class _StubDC:
        def __init__(self, cands: list[Atoms], pairs: set[tuple[int, int]]) -> None:
            self._cands = cands
            self._pairs = pairs
            self.already_returned: set[Any] = set()

        def get_all_relaxed_candidates(self, **_kw: Any) -> list[Atoms]:
            return list(self._cands)

        def get_participation_in_pairing(
            self,
        ) -> tuple[dict[Any, Any], set[tuple[int, int]]]:
            return ({}, set(self._pairs))

    cands = []
    for idx, score in enumerate([-10.0, -10.1, -10.2, -5000.0], start=1):
        a = Atoms(f"Pt{idx + 1}")
        a.set_cell([10.0, 10.0, 10.0])
        set_tags(a, raw_score=score, ga_eligible=True)
        a.info["confid"] = idx
        a.info["relax_id"] = idx
        cands.append(a)

    # Mark all pairs except (1, 3) as already used -> O(1) masked draw must pick {1, 3}
    used = {(1, 2), (1, 4), (2, 3), (2, 4), (3, 4)}
    pop = Population(
        _StubDC(cands, used), population_size=4, rng=np.random.default_rng(9)
    )
    fits = pop.get_fitness(list(range(4)), with_history=False)
    # Top 3 candidates stay clearly discriminated despite -5000 outlier
    assert fits[0] > fits[1] > fits[2] > fits[3]
    assert fits[0] - fits[2] > 0.25
    pair = pop.get_two_candidates()
    assert pair is not None
    p1, p2 = pair
    assert {p1.info["confid"], p2.info["confid"]} == {1, 3}


def test_fitness_population_selection_does_not_increment_generation_count(
    tmp_path: Path, pt2_atoms: Atoms
) -> None:
    da = setup_database(tmp_path, "ga_go.db", pt2_atoms, initial_candidate=pt2_atoms)
    try:
        for idx, offset in enumerate((0.0, 0.5, 1.0)):
            cand = Atoms(
                "Pt2",
                positions=[[0.0, 0.0, 0.0], [2.5 + offset, 0.0, 0.0]],
                cell=[10, 10, 10],
            )
            cand.info["data"] = {}
            set_tags(cand, raw_score=-(1.0 + 0.1 * idx), generation=0, ga_eligible=True)
            da.add_unrelaxed_candidate(cand, description="mutation: init")
            da.add_relaxed_step(cand)
        pop = FitnessStrategyPopulation(
            data_connection=da,
            population_size=3,
            comparator=EnergyAndStructureComparator(
                energy_tolerance=0.01,
                structure_comparator=PureInteratomicDistanceComparator(),
            ),
            fitness_strategy="high_energy",
            rng=np.random.default_rng(0),
        )
        gen_before = pop._generation_count
        pair = pop.get_two_candidates()
        assert pair is not None
        p1, p2 = pair
        assert p1 is not None and p2 is not None
        assert pop._generation_count == gen_before
    finally:
        close_data_connection(da)


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_population_rejects_non_finite_raw_score(
    bad_score: float, rng: Generator
) -> None:
    """Population._raw_score must reject NaN / infinite raw_score values."""
    from scgo.exceptions import SCGOValidationError

    bad = _make_candidate(["Pt", "Pt"], raw_score=-1.0, confid=1, relax_id=1)
    bad.info["key_value_pairs"]["raw_score"] = bad_score
    with pytest.raises(SCGOValidationError, match="non-finite raw_score"):
        Population(FakeDC([bad]), population_size=2, rng=rng)


def test_single_member_get_two_candidates_does_not_spam_population_log(
    tmp_path: Path, rng: Generator
) -> None:
    """Calling get_two_candidates() on a 1-member pop must not append to population.log."""
    log_path = tmp_path / "population.log"
    sole = _make_candidate(["Pt", "Pt"], raw_score=-1.0, confid=1, relax_id=1)
    pop = Population(FakeDC([sole]), population_size=4, logfile=str(log_path), rng=rng)
    pop._write_log()
    lines_before = log_path.read_text().splitlines()
    for _ in range(5):
        assert pop.get_two_candidates() is None
    assert log_path.read_text().splitlines() == lines_before


def test_population_copy_false_eligibility_and_strip_parent_tags(
    tmp_path: Path,
) -> None:
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    from scgo.ase_ga_patches.mutations._operator_base import strip_parent_db_tags
    from scgo.database.helpers import setup_database
    from scgo.metadata.atoms import get_tag, set_tags

    tmpl = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    with setup_database(
        tmp_path, "pop_untagged.db", tmpl, initial_candidate=None
    ) as da:
        a = Atoms("Pt2", positions=[[0, 0, 0], [2.4, 0, 0]], cell=[10, 10, 10])
        a.calc = SinglePointCalculator(a, energy=-2.0, forces=np.zeros((2, 3)))
        set_tags(a, raw_score=2.0, run_id="run_1")
        da.add_unrelaxed_candidate(a, description="test:seed")
        da.add_relaxed_step(a)
        assert len(Population(da, 5, rng=np.random.default_rng(0)).pop) == 0

    with setup_database(tmp_path, "pop.db", tmpl, initial_candidate=None) as da:
        for idx, d in enumerate((2.4, 2.6)):
            a = Atoms("Pt2", positions=[[0, 0, 0], [d, 0, 0]], cell=[10, 10, 10])
            a.calc = SinglePointCalculator(
                a, energy=-2.0 - idx, forces=np.zeros((2, 3))
            )
            set_tags(a, raw_score=2.0 + idx, run_id="run_1", ga_eligible=True)
            da.add_unrelaxed_candidate(a, description="test:seed")
            da.add_relaxed_step(a)

        pop_open = Population(da, 5, rng=np.random.default_rng(0))
        assert len(pop_open.pop) == 2
        p1, p2 = pop_open.get_two_candidates(copy=False) or (None, None)
        assert p1 is not None and p2 is not None
        assert any(p1 is m for m in pop_open.pop) and any(p2 is m for m in pop_open.pop)

        child = p1.copy()
        set_tags(child, final_unique_minimum=True, final_rank=1, final_written="x.xyz")
        strip_parent_db_tags(child)
        assert get_tag(child, "final_unique_minimum") is None


def test_diversity_population_skips_non_finite_reference_and_ga_metrics_handles_nan() -> (
    None
):
    """Non-finite scores never get added as diversity references, and GA metrics advance stagnation."""
    from types import SimpleNamespace

    from scgo.algorithms.geneticalgorithm_go_torchsim import (
        _update_ga_generation_metrics,
    )
    from scgo.utils.fitness_strategies import FitnessStrategy

    class _StubScorer:
        def __init__(self) -> None:
            self.refs: list[Atoms] = []

        def score(self, atoms: Atoms) -> float:
            return float(atoms.info.get("fake_div_score", 0.5))

        def add_reference(self, atoms: Atoms) -> None:
            self.refs.append(atoms)

    scorer = _StubScorer()
    a_nan = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
    a_nan.info["fake_div_score"] = float("nan")
    a_nan.info["key_value_pairs"] = {"raw_score": -10.0, "ga_eligible": True}
    a_nan.info["confid"] = 1
    a_ok = Atoms("Pt2", positions=[[0, 0, 0], [2.6, 0, 0]])
    a_ok.info["fake_div_score"] = 0.7
    a_ok.info["key_value_pairs"] = {"raw_score": -9.0, "ga_eligible": True}
    a_ok.info["confid"] = 2

    class _FakeDC:
        def get_all_relaxed_candidates(self, **_kw: Any) -> list[Atoms]:
            return [a_nan, a_ok]

        def get_participation_in_pairing(
            self,
        ) -> tuple[dict[Any, Any], set[tuple[int, int]]]:
            return ({}, set())

    pop = FitnessStrategyPopulation(
        data_connection=_FakeDC(),  # type: ignore[arg-type]
        population_size=2,
        fitness_strategy=FitnessStrategy.DIVERSITY,
        diversity_scorer=scorer,  # type: ignore[arg-type]
        diversity_update_interval=1,
        rng=np.random.default_rng(0),
    )
    pop.update(new_cand=[])
    assert len(scorer.refs) == 1
    assert scorer.refs[0].info["confid"] == 2

    # When pre_refresh_max is None (all non-finite) and post-refresh is empty, stagnation increments and best resets.
    fake_pop = SimpleNamespace(
        _diversity_epoch=2,
        _last_pre_refresh_max_fitness=None,
        pop=[],
    )
    best_val, last_ep, stag, stop = _update_ga_generation_metrics(
        population=fake_pop,  # type: ignore[arg-type]
        fitness_strategy=FitnessStrategy.DIVERSITY,
        best_value=0.8,
        last_diversity_epoch=1,
        generations_without_improvement=1,
        early_stopping_niter=2,
        use_adaptive_mutations=False,
        resolved_ga_energy_tol=0.05,
        verbosity=0,
    )
    assert best_val is None
    assert last_ep == 2
    assert stag == 2
    assert stop is True


def test_get_two_candidates_exclude_pairs_honors_exclusions_and_returns_none_on_exhaustion() -> (
    None
):
    """exclude_pairs blocks both (a,b) and (b,a) and returns None when all pairs are excluded."""
    from types import SimpleNamespace

    members = []
    for cid, e in ((10, -3.0), (20, -2.5), (30, -2.0)):
        at = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        at.info["confid"] = cid
        at.info["key_value_pairs"] = {"raw_score": -e, "ga_eligible": True}
        members.append(at)

    class _FakeDC:
        def get_all_relaxed_candidates(self, **_kw: Any) -> list[Atoms]:
            return list(members)

        def get_participation_in_pairing(
            self,
        ) -> tuple[dict[Any, Any], set[tuple[int, int]]]:
            return ({}, set())

    pop = Population(
        data_connection=_FakeDC(),  # type: ignore[arg-type]
        population_size=3,
        comparator=SimpleNamespace(looks_like=lambda _a, _b: False),
        rng=np.random.default_rng(7),
    )
    pop.update(new_cand=[])

    # Excluding two pairs leaves only {20, 30} regardless of order.
    excl = {(10, 20), (30, 10)}
    for _ in range(10):
        pair = pop.get_two_candidates(copy=False, exclude_pairs=excl)
        assert pair is not None
        assert {pair[0].info["confid"], pair[1].info["confid"]} == {20, 30}

    # Excluding all 3 unordered pairs returns None rather than defeating exclude_pairs.
    all_excl = {(10, 20), (10, 30), (20, 30)}
    assert pop.get_two_candidates(copy=False, exclude_pairs=all_excl) is None


def test_population_real_db_pairing_history_and_extinct_filtering(
    tmp_path: Path,
) -> None:
    """Real DataConnection persists pairing=1/parents so history penalty & pair dedup fire, and extinct rows are excluded."""
    from types import SimpleNamespace

    from ase.db import connect

    from scgo.ase_ga_patches.cutandsplicepairing import CutAndSplicePairing
    from scgo.database.helpers import close_data_connection, setup_database
    from scgo.initialization.atomic_radii import build_blmin_from_zs
    from scgo.metadata.atoms import set_tags

    p0 = Atoms(
        "Pt3",
        positions=[[5, 5, 5], [7.6, 5, 5], [6.3, 7.2, 5]],
        cell=[14, 14, 14],
        pbc=False,
    )
    da = setup_database(tmp_path, "pair_hist.db", p0, initial_candidate=None)
    try:
        stored: list[Atoms] = []
        for idx, shift in enumerate((0.0, 0.35, 0.70)):
            cand = p0.copy()
            cand.positions[2, 2] += shift
            set_tags(cand, raw_score=-10.0 - 0.1 * idx, ga_eligible=True, run_id="r1")
            da.add_unrelaxed_candidate(cand, description="init:seed")
            da.add_relaxed_step(cand)
            stored.append(cand)

        c1, c2, c3 = stored[0], stored[1], stored[2]
        blmin = build_blmin_from_zs([78], ratio=0.5)
        pairing = CutAndSplicePairing(
            Atoms(cell=p0.cell, pbc=False),
            n_top=3,
            blmin=blmin,
            system_type="gas_cluster",
            rng=np.random.default_rng(0),
        )
        child, desc = pairing.get_new_individual([c1, c2])
        assert child is not None and desc.startswith("pairing:")
        da.add_unrelaxed_candidate(child, description=desc)

        pop = Population(
            data_connection=da,
            population_size=5,
            comparator=SimpleNamespace(looks_like=lambda _a, _b: False),
            rng=np.random.default_rng(0),
            run_id="r1",
        )
        by_cid = {int(a.info["confid"]): a for a in pop.pop}
        assert len(by_cid) == 3
        assert by_cid[c1.info["confid"]].info["n_paired"] == 1
        assert by_cid[c2.info["confid"]].info["n_paired"] == 1
        assert by_cid[c3.info["confid"]].info["n_paired"] == 0
        expected_pair = tuple(sorted([c1.info["confid"], c2.info["confid"]]))
        assert expected_pair in pop.pairs

        indices = list(range(len(pop.pop)))
        fit_no_hist = pop.get_fitness(indices, with_history=False)
        fit_with_hist = pop.get_fitness(indices, with_history=True)
        for i, a in enumerate(pop.pop):
            expected_factor = 1.0 / np.sqrt(1.0 + a.info["n_paired"])
            assert fit_with_hist[i] == pytest.approx(fit_no_hist[i] * expected_factor)

        # Killing c3 sets extinct=1; Population(use_extinct=True) must drop c3
        # while keeping c1/c2 even though they lack an explicit extinct=0 tag.
        da.kill_candidate(int(c3.info["confid"]))
        pop_ext = Population(
            data_connection=da,
            population_size=5,
            comparator=SimpleNamespace(looks_like=lambda _a, _b: False),
            rng=np.random.default_rng(0),
            run_id="r1",
            use_extinct=True,
        )
        assert {int(a.info["confid"]) for a in pop_ext.pop} == {
            int(c1.info["confid"]),
            int(c2.info["confid"]),
        }
        with connect(tmp_path / "pair_hist.db") as raw_db:
            assert raw_db.count("pairing=1") == 1
    finally:
        close_data_connection(da)


def test_normalized_rank_quantiles_ties_and_edges() -> None:
    """_normalized_rank_quantiles averages ties and handles empty/singleton/constant arrays."""
    from scgo.ase_ga_patches.population import _normalized_rank_quantiles

    assert _normalized_rank_quantiles([]) == []
    assert np.allclose(_normalized_rank_quantiles([42.0]), [1.0])
    assert np.allclose(_normalized_rank_quantiles([3.0, 3.0, 3.0]), [1.0, 1.0, 1.0])
    assert np.allclose(
        _normalized_rank_quantiles([1.0, 2.0, 2.0, 5.0]), [0.0, 0.5, 0.5, 1.0]
    )
    assert np.allclose(_normalized_rank_quantiles([1.0, 1.0, 5.0]), [0.0, 0.0, 1.0])
