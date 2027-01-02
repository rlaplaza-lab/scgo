"""Implementation of a population for maintaining a GA population and
proposing structures to pair.
"""

from __future__ import annotations

from math import isfinite, sqrt, tanh
from typing import Any

import numpy as np
from ase import Atoms
from ase.db.core import now

from scgo.constants import DEFAULT_DIVERSITY_UPDATE_INTERVAL
from scgo.exceptions import SCGOValidationError
from scgo.metadata.atoms import filter_by_tags, get_tag, pop_tags
from scgo.symmetry.pair_selection import select_symmetric_parent_pair
from scgo.system_types.composition import AdsorbateDefinition
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.fitness_strategies import (
    FitnessStrategy,
    calculate_fitness,
    resolve_fitness_strategy,
    set_fitness_in_atoms,
)
from scgo.utils.geometry_math import triu_indices_cached
from scgo.utils.logging import get_logger
from scgo.utils.rng_helpers import ensure_rng_or_create
from scgo.utils.validation import validate_int_bounds

logger = get_logger(__name__)


def _apply_pairing_history_penalty(fitness_values, pop, indices):
    """Scale fitness by ``1/sqrt(1+n_paired) * 1/sqrt(1+looks_like)``."""
    M = [float(pop[i].info.get("n_paired", 0)) for i in indices]
    L = [float(pop[i].info.get("looks_like", 0)) for i in indices]
    return [
        fitness_values[j] * 1.0 / sqrt(1.0 + M[j]) * 1.0 / sqrt(1.0 + L[j])
        for j in range(len(fitness_values))
    ]


def _raw_score(a):
    """Return finite GA raw_score from structure tags.

    Raises:
        SCGOValidationError: If the candidate carries no ``raw_score`` tag or
            if its ``raw_score`` is non-finite.
    """
    raw = get_tag(a, "raw_score", default=None)
    if raw is None:
        raise SCGOValidationError(
            "Population candidate missing raw_score in key_value_pairs",
        )
    val = float(raw)
    if not isfinite(val):
        raise SCGOValidationError(
            f"Population candidate has non-finite raw_score: {raw!r}",
        )
    return val


def _population_tie_id(a: Atoms) -> int:
    """Stable integer tie-breaker from ``relax_id`` (or integer ``confid``, else 0)."""
    for key in ("relax_id", "confid"):
        val = a.info.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
    return 0


def _normalized_rank_quantiles(values: list[float]) -> list[float]:
    """Outlier-invariant normalized rank quantiles in ``[0, 1]`` (1 = highest, ties equal)."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    arr = np.asarray(values, dtype=float)
    if float(np.max(arr) - np.min(arr)) <= 1e-12:
        return [1.0] * n
    # Average rank per unique value so ties receive identical selection weights.
    ranks = np.empty(n, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    start = 0
    while start < n:
        end = start + 1
        while end < n and abs(sorted_vals[end] - sorted_vals[start]) <= 1e-12:
            end += 1
        avg_rank = 0.5 * (start + end - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    r_min = float(np.min(ranks))
    r_max = float(np.max(ranks))
    if r_max - r_min <= 1e-12:
        return [1.0] * n
    return [float((r - r_min) / (r_max - r_min)) for r in ranks]


def _pair_was_used(c1id: Any, c2id: Any, pairs: set[Any]) -> bool:
    """Check whether ``(c1id, c2id)`` appears in ``pairs`` (supports any consistent hashable ID type)."""
    if c1id is None or c2id is None or not pairs:
        return False
    return (c1id, c2id) in pairs or (c2id, c1id) in pairs


class Population:
    """Maintains the fittest unique GA population and proposes parent pairs."""

    def __init__(
        self,
        data_connection: Any,
        population_size: int,
        comparator: Any = None,
        logfile: str | None = None,
        rng: Any = None,
        run_id: str | None = None,
    ) -> None:
        self.dc = data_connection
        self.population_size = population_size
        if comparator is None:
            from ase_ga.standard_comparators import AtomsComparator

            comparator = AtomsComparator()
        self.comparator = comparator
        self.logfile = logfile
        self.rng = ensure_rng_or_create(rng)
        self.run_id = run_id
        self.pop: list[Any] = []
        self.pairs: set[Any] = set()
        self._pair_prob_cache: dict[
            tuple[bool, int],
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                tuple[Any, ...],
                dict[tuple[Any, Any], list[int]],
            ],
        ] = {}
        self._initialize_pop()

    def _invalidate_pair_cache(self) -> None:
        self._pair_prob_cache.clear()

    def _filter_candidates_by_run_id(self, candidates):
        if self.run_id is None:
            return candidates
        return filter_by_tags(candidates, run_id=self.run_id)

    def _filter_candidates_by_ga_eligibility(self, candidates):
        """Filter candidates by ``ga_eligible`` (fail-closed when tag is missing)."""
        kept = []
        n_missing = 0
        n_ineligible = 0
        for cand in candidates:
            raw_tag = get_tag(cand, "ga_eligible", default=None)
            if raw_tag is None:
                n_missing += 1
            elif not bool(raw_tag):
                n_ineligible += 1
            else:
                kept.append(cand)
        if n_missing or n_ineligible:
            logger.debug(
                "Population GA eligibility filter excluded %d candidate(s) "
                "(missing ga_eligible tag=%d, ga_eligible=False=%d).",
                n_missing + n_ineligible,
                n_missing,
                n_ineligible,
            )
        return kept

    def _filter_candidates_by_extinct(self, candidates):
        return [c for c in candidates if not bool(get_tag(c, "extinct", default=0))]

    def _filter_candidates(self, candidates):
        candidates = self._filter_candidates_by_run_id(candidates)
        candidates = self._filter_candidates_by_extinct(candidates)
        return self._filter_candidates_by_ga_eligibility(candidates)

    def _get_all_relaxed_candidates(self, *, only_new=False):
        return self._filter_candidates(
            self.dc.get_all_relaxed_candidates(only_new=only_new)
        )

    def _candidate_rank_score(self, atoms: Atoms) -> float:
        """Return scalar ranking score for ``atoms`` (higher is better)."""
        return _raw_score(atoms)

    def _candidate_sort_key(self, atoms: Atoms) -> tuple[float, int]:
        """Sort key placing higher-ranked candidates first with stable tie-breaking."""
        return (-self._candidate_rank_score(atoms), _population_tie_id(atoms))

    def _initialize_pop(self):
        """Private method that initializes the population when
        the population is created.
        """
        # Get all relaxed candidates from the database
        all_cand = self._get_all_relaxed_candidates()
        all_cand.sort(key=self._candidate_sort_key)

        # Fill the population with the fittest unique candidates.
        # Each new candidate is checked only against the already-accepted pop
        # (O(pop) per candidate).  When a duplicate is found the matching
        # pop member's rediscovery counter is incremented in-place so the
        # full O(history) rescan below is no longer needed.
        i = 0
        while i < len(all_cand) and len(self.pop) < self.population_size:
            c = all_cand[i]
            i += 1
            duplicate_of = None
            for a in self.pop:
                if self.comparator.looks_like(a, c):
                    duplicate_of = a
                    break
            if duplicate_of is None:
                c.info["looks_like"] = 0
                self.pop.append(c)
            else:
                duplicate_of.info["looks_like"] = (
                    int(duplicate_of.info.get("looks_like", 0)) + 1
                )

        # Any remaining all_cand (beyond population_size) that were never
        # checked in the loop above are also counted as duplicates only if
        # they are identical to a pop member.  These come after the worst
        # pop member in score order so they would not have been accepted.
        # Count them to keep looks_like consistent with the historical meaning.
        while i < len(all_cand):
            c = all_cand[i]
            i += 1
            for a in self.pop:
                if self.comparator.looks_like(a, c):
                    a.info["looks_like"] = int(a.info.get("looks_like", 0)) + 1
                    break

        self._max_generation: int | None = None
        for c in all_cand:
            self._record_generation(c)
        self._calc_participation()

    def _record_generation(self, atoms: Atoms) -> None:
        gen = get_tag(atoms, "generation", default=None)
        if gen is None:
            return
        try:
            gen_i = int(gen)
        except (TypeError, ValueError):
            return
        if self._max_generation is None or gen_i > self._max_generation:
            self._max_generation = gen_i

    def _calc_participation(self) -> None:
        """Determines, from the database, how many times each
        candidate has been used to generate new candidates.
        """
        (participation, pairs) = self.dc.get_participation_in_pairing()
        for a in self.pop:
            if a.info.get("confid") in participation:
                a.info["n_paired"] = participation[a.info.get("confid")]
            else:
                a.info["n_paired"] = 0
        self.pairs = set(pairs)
        self._invalidate_pair_cache()

    def update(
        self, new_cand=None, *, _write_log: bool = True, _from_selection: bool = False
    ):
        """New candidates can be added to the database
        after the population object has been created.
        This method extracts these new candidates from the
        database and includes them in the population.

        When ``new_cand`` is provided the database is not read; the caller
        supplies already-in-memory Atoms (e.g. from a just-completed relax
        batch).  Passing an empty list is valid and skips reading candidates
        from the database (participation counts and logfile are still
        refreshed).  ``None`` falls back to the database path.
        """
        if not self.pop and new_cand is None:
            self._initialize_pop()
            if _write_log:
                self._write_log()
            return

        mark_already_returned = False
        if new_cand is None:
            new_cand = self._get_all_relaxed_candidates(only_new=True)
        else:
            new_cand = self._filter_candidates(new_cand)
            mark_already_returned = True

        new_cand.sort(key=self._candidate_sort_key)
        already = (
            getattr(self.dc, "already_returned", None)
            if mark_already_returned
            else None
        )

        for a in new_cand:
            self._add_candidate(a)
            self._record_generation(a)
            if already is not None:
                gaid = a.info.get("confid")
                if gaid is not None:
                    already.add(int(gaid))
        self._calc_participation()
        if _write_log:
            self._write_log()

    def _add_candidate(self, a):
        """Adds a single candidate to the population."""
        score_a = self._candidate_rank_score(a)

        # An empty population accepts the candidate unconditionally.
        if not self.pop:
            a.info["looks_like"] = 0
            a.info["_scgo_entered_unique"] = True
            self.pop.append(a)
            self._invalidate_pair_cache()
            return

        # Check duplicates against current population members first so
        # looks_like rediscovery counts match _initialize_pop even when a
        # worse duplicate arrives after the population is full.
        for i, b in enumerate(self.pop):
            if self.comparator.looks_like(a, b):
                # Replace a duplicate only when the newcomer is strictly better;
                # elites are no exception, otherwise a better copy of the best
                # candidate would be discarded and the population could never
                # improve past it. Ties keep the incumbent.
                if self._candidate_rank_score(b) < score_a:
                    # Newcomer inherits the incumbent's rediscovery count + 1
                    # so the fitness penalty is not reset on replacement.
                    a.info["looks_like"] = int(b.info.get("looks_like", 0)) + 1
                    a.info["_scgo_entered_unique"] = False
                    del self.pop[i]
                    self.pop.append(a)
                    self.pop.sort(key=self._candidate_sort_key)
                else:
                    # Incumbent keeps its seat; count this as another rediscovery.
                    b.info["looks_like"] = int(b.info.get("looks_like", 0)) + 1
                self._invalidate_pair_cache()
                return

        # The newcomer is unique; check whether it beats the worst incumbent.
        if len(self.pop) == self.population_size:
            if (-score_a, _population_tie_id(a)) >= self._candidate_sort_key(
                self.pop[-1]
            ):
                return
            # Remove the worst candidate (best-first).
            del self.pop[-1]

        # add the new candidate
        a.info["looks_like"] = 0
        a.info["_scgo_entered_unique"] = True
        self.pop.append(a)
        self.pop.sort(key=self._candidate_sort_key)
        self._invalidate_pair_cache()

    def _rank_fitness_from_scores(
        self, scores: list[float], indices: Any, with_history: bool, transform: Any
    ) -> list[float]:
        if isinstance(indices, int):
            indices = [indices]
        quantiles = _normalized_rank_quantiles(scores)
        if not quantiles or max(scores) - min(scores) <= 1e-12:
            f = [1.0 for _ in indices]
        else:
            f = [transform(quantiles[i]) for i in indices]
        if with_history:
            f = _apply_pairing_history_penalty(f, self.pop, indices)
        return f

    def get_fitness(self, indices, with_history=True):
        """Outlier-invariant rank-quantile Vilhelmsen fitness (maximizing ``raw_score``)."""
        scores = [_raw_score(x) for x in self.pop]
        return self._rank_fitness_from_scores(
            scores,
            indices,
            with_history,
            lambda q: 0.5 * (1.0 - tanh(2.0 * (1.0 - q) - 1.0)),
        )

    def get_two_candidates(
        self,
        with_history: bool = True,
        *,
        copy: bool = True,
        exclude_pairs: set[tuple[Any, Any]] | None = None,
    ) -> tuple[Atoms, Atoms] | None:
        """Select two distinct parent candidates in O(1) via masked upper-triangle weights."""
        if len(self.pop) < 2:
            self.update(_write_log=False, _from_selection=True)

        n_pop = len(self.pop)
        if n_pop < 2:
            return None

        cache_key = (bool(with_history), len(self.pairs))
        cached = self._pair_prob_cache.get(cache_key)
        if cached is not None:
            iu, ju, probs, _confids, pair_index_map = cached
        else:
            fit = self.get_fitness(range(n_pop), with_history)
            p = np.clip(np.asarray(fit, dtype=float), 0.0, None)
            if not np.all(np.isfinite(p)) or int(np.count_nonzero(p > 0.0)) < 2:
                p = np.ones(n_pop, dtype=float)

            iu, ju = triu_indices_cached(n_pop)
            base_weights = p[iu] * p[ju]
            if float(np.sum(base_weights)) <= 1e-18:
                base_weights = np.ones(len(iu), dtype=float)

            confids = tuple(a.info.get("confid") for a in self.pop)
            unused_mask = np.empty(len(iu), dtype=bool)
            pair_index_map = {}
            for k, (i_val, j_val) in enumerate(zip(iu, ju, strict=True)):
                ci, cj = confids[int(i_val)], confids[int(j_val)]
                unused_mask[k] = not _pair_was_used(ci, cj, self.pairs)
                pair_index_map.setdefault((ci, cj), []).append(k)
                if ci != cj:
                    pair_index_map.setdefault((cj, ci), []).append(k)
            masked_weights = np.where(unused_mask, base_weights, 0.0)
            masked_total = float(np.sum(masked_weights))
            weights = masked_weights if masked_total > 1e-18 else base_weights
            probs = weights / float(np.sum(weights))
            self._pair_prob_cache[cache_key] = (iu, ju, probs, confids, pair_index_map)

        draw_probs = probs
        if exclude_pairs:
            excluded_idx: list[int] = []
            for pair in exclude_pairs:
                hits = pair_index_map.get(pair)
                if hits:
                    excluded_idx.extend(hits)
            if excluded_idx:
                wave_weights = probs.copy()
                wave_weights[excluded_idx] = 0.0
                wave_total = float(np.sum(wave_weights))
                if wave_total <= 1e-18:
                    logger.debug(
                        "All %d candidate parent pairs excluded by exclude_pairs",
                        len(iu),
                    )
                    return None
                draw_probs = wave_weights / wave_total

        pair_idx = int(self.rng.choice(len(iu), p=draw_probs))
        i_sel, j_sel = int(iu[pair_idx]), int(ju[pair_idx])
        if self.rng.random() < 0.5:
            i_sel, j_sel = j_sel, i_sel
        if copy:
            return (copy_atoms(self.pop[i_sel]), copy_atoms(self.pop[j_sel]))
        return (self.pop[i_sel], self.pop[j_sel])

    def get_two_symmetric_candidates(
        self,
        *,
        point_group: str,
        tol: float,
        rmsd_max: float,
        n_slab: int = 0,
        n_core: int | None = None,
        adsorbate_definition: AdsorbateDefinition | None = None,
    ):
        """Fitness-weighted AU-compatible parents for exact-gas crossover."""
        return select_symmetric_parent_pair(
            self,
            self.rng,
            point_group=point_group,
            tol=tol,
            rmsd_max=rmsd_max,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )

    def _write_log(self) -> None:
        """Writes the population to a logfile.

        The format is::

            timestamp: generation(if available): id1,id2,id3...
        """
        if self.logfile is not None:
            ids = [str(a.info.get("relax_id", 0)) for a in self.pop]
            # Always touch the logfile so it exists even if the population is empty.
            max_gen: int | str = (
                self._max_generation if self._max_generation is not None else " "
            )
            # Opening in append mode will create the file if it doesn't exist.
            with open(self.logfile, "a") as fd:
                if ids:
                    fd.write(f"{now()}: {max_gen}: {','.join(ids)}\n")


class FitnessStrategyPopulation(Population):
    """Population supporting ``low_energy``, ``high_energy``, and ``diversity`` strategies."""

    def __init__(
        self,
        data_connection: Any,
        population_size: int,
        fitness_strategy: str | FitnessStrategy = "low_energy",
        diversity_scorer: Any = None,
        diversity_update_interval: int = DEFAULT_DIVERSITY_UPDATE_INTERVAL,
        comparator: Any = None,
        logfile: str | None = None,
        rng: Any = None,
        run_id: str | None = None,
    ) -> None:
        """Initialize fitness strategy population."""
        self.fitness_strategy: FitnessStrategy = resolve_fitness_strategy(
            fitness_strategy, allow_none=False
        )
        self.diversity_scorer = diversity_scorer
        self.diversity_update_interval = validate_int_bounds(
            "diversity_update_interval", diversity_update_interval, min_val=1
        )
        self._generation_count = 0
        self._diversity_epoch = 0
        self._last_pre_refresh_max_fitness: float | None = None
        self._last_pre_refresh_epoch: int | None = None

        # Call parent constructor
        super().__init__(
            data_connection,
            population_size,
            comparator=comparator,
            logfile=logfile,
            rng=rng,
            run_id=run_id,
        )

    def _candidate_rank_score(self, atoms: Atoms) -> float:
        """Compute and stamp strategy-specific fitness for ``atoms`` (higher is better)."""
        if self.fitness_strategy == FitnessStrategy.DIVERSITY:
            cached = atoms.info.get("_scgo_cached_diversity_fitness")
            if (
                isinstance(cached, tuple)
                and len(cached) == 2
                and cached[0] == self._diversity_epoch
            ):
                return float(cached[1])
        fitness = calculate_fitness(
            energy=-_raw_score(atoms),
            atoms=atoms,
            strategy=self.fitness_strategy,
            diversity_scorer=self.diversity_scorer,
        )
        if isfinite(fitness):
            if (
                get_tag(atoms, "fitness", default=None) != fitness
                or get_tag(atoms, "fitness_strategy", default=None)
                != self.fitness_strategy
            ):
                set_fitness_in_atoms(atoms, fitness, self.fitness_strategy)
        else:
            pop_tags(atoms, "fitness")
        if self.fitness_strategy == FitnessStrategy.DIVERSITY:
            atoms.info["_scgo_cached_diversity_fitness"] = (
                self._diversity_epoch,
                float(fitness),
            )
        return float(fitness)

    def get_fitness(self, indices, with_history=True):
        """Calculate fitness based on configured strategy."""
        if self.fitness_strategy == FitnessStrategy.LOW_ENERGY:
            return super().get_fitness(indices, with_history)
        all_scores = [self._candidate_rank_score(a) for a in self.pop]
        return self._rank_fitness_from_scores(
            all_scores, indices, with_history, lambda q: 0.1 + 0.9 * q
        )

    def update(
        self, new_cand=None, *, _write_log: bool = True, _from_selection: bool = False
    ):
        """Update population and periodically add new references."""
        will_refresh = (
            not _from_selection
            and self.fitness_strategy == FitnessStrategy.DIVERSITY
            and self.diversity_scorer is not None
        )
        super().update(
            new_cand=new_cand,
            _write_log=(_write_log and not will_refresh),
            _from_selection=_from_selection,
        )

        # Periodic reference update for diversity strategy
        if will_refresh:
            self._generation_count += 1

            if (
                self._generation_count % self.diversity_update_interval == 0
                and self.pop
            ):
                # Snapshot pre-refresh max diversity fitness so GA early-stopping
                # can judge whether this generation improved before the reference
                # pool shifts the scoring baseline.
                scored = [(a, self._candidate_rank_score(a)) for a in self.pop]
                finite_scored = [(a, s) for a, s in scored if isfinite(s)]
                self._last_pre_refresh_max_fitness = (
                    max(s for _, s in finite_scored) if finite_scored else None
                )
                self._last_pre_refresh_epoch = self._diversity_epoch
                # Add best finite-scored structure under the active strategy to
                # references, then refresh fitnesses and population ordering.
                if finite_scored:
                    best = max(finite_scored, key=lambda item: item[1])[0]
                    self.diversity_scorer.add_reference(best)
                    self._diversity_epoch += 1
                    for atoms in self.pop:
                        self._candidate_rank_score(atoms)
                    self.pop.sort(key=self._candidate_sort_key)
                    self._invalidate_pair_cache()
            if _write_log:
                self._write_log()
