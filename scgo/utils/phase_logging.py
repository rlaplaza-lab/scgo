"""Phase-oriented logging helpers for SCGO runs (headers, summaries, collectors)."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from scgo.utils.mutation_weights import (
    DEFAULT_OPERATOR_CREDIT_MIN_TRIALS,
    operator_credit_weight_factor,
)

if TYPE_CHECKING:
    from logging import Logger


def log_phase_header(
    logger: Logger,
    title: str,
    *,
    verbosity: int,
    level: int = 1,
) -> None:
    """Emit a visible phase banner when ``verbosity >= level``."""
    if verbosity < level:
        return
    line = "=" * 60
    logger.info(line)
    logger.info(title)
    logger.info(line)


def log_phase_subheader(
    logger: Logger,
    title: str,
    *,
    verbosity: int,
    level: int = 1,
) -> None:
    """Emit a lighter sub-phase banner (e.g. per generation)."""
    if verbosity < level:
        return
    logger.info("--- %s ---", title)


def format_count_summary(counts: Mapping[str, int]) -> str:
    """Format outcome counts as ``N label, ...``.

    Highest counts come first. Underscores in a label are written as spaces.
    """
    parts = [
        f"{count} {str(label).replace('_', ' ')}"
        for label, count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        if count > 0
    ]
    return ", ".join(parts) if parts else ""


def format_count_of(
    count: int,
    total: int,
    *,
    before: str = "",
    after: str = "",
) -> str:
    """Return ``8 succeeded of 10`` or ``0 of 12 pairs``."""
    left = f"{count} {before}".rstrip()
    right = f"{total} {after}".rstrip()
    return f"{left} of {right}"


def format_counted(count: int, singular: str, plural: str | None = None) -> str:
    """Return ``1 seed`` or ``2 seeds``."""
    word = (
        singular if count == 1 else (plural if plural is not None else f"{singular}s")
    )
    return f"{count} {word}"


def with_detail(text: str, detail: str) -> str:
    """Append `` (detail)`` when ``detail`` is non-empty."""
    if not detail:
        return text
    return f"{text} ({detail})"


def compact_neb_pair_reason(message: str) -> str:
    """Short label for grouping NEB skip/fail reasons (strip wrappers and numbers)."""
    text = str(message).strip()
    for prefix in (
        "Initial NEB path rejected (energy profile): ",
        "Initial NEB path rejected (clashing/discontinuous interpolation): ",
        "Initial NEB path rejected: ",
    ):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
            break

    lower = text.lower()
    if "idpp barrier" in lower and "exceeds" in lower:
        return "IDPP barrier exceeds limit"
    if "aligned product energy drifted" in lower:
        return "aligned product energy drifted"
    if "aligned reactant energy drifted" in lower:
        return "aligned reactant energy drifted"
    if "highest-energy image is an endpoint" in lower:
        return "highest-energy image is an endpoint"
    if "neb barrier" in lower and "exceeds" in lower:
        return "NEB barrier too high"
    if "non-finite image energies" in lower:
        return "non-finite image energies"
    if "interior max prominence" in lower:
        return "interior max prominence too low"
    if "min mobile distance" in lower:
        return "clashing interior image"
    if "aligned endpoint mobile max displacement" in lower:
        return "endpoint displacement too large"

    text = text.split(" (", 1)[0].strip().rstrip(".")
    return text or "unknown"


def compact_ga_ineligible_reason(message: str) -> str:
    """Short label for grouping GA post-relax ineligibility reasons."""
    text = str(message).strip()
    lower = text.lower()
    if "not connected" in lower or "connected components" in lower:
        return "disconnected"
    if "clash" in lower or "too close" in lower:
        return "clash"
    return text.split(" (", 1)[0].strip().rstrip(".") or "unknown"


def log_neb_search_summaries(
    logger: Logger,
    ts_results: Sequence[Mapping[str, Any]],
    *,
    verbosity: int,
    run_dir: str,
) -> None:
    """Emit v1 NEB outcome/artifact summaries; per-pair skip/fail detail at v2+."""
    if verbosity < 1:
        return

    n_total = len(ts_results)
    n_success = 0
    skipped_reasons: dict[str, int] = {}
    failed_reasons: dict[str, int] = {}
    n_ts = 0
    n_reactant = 0
    n_product = 0

    for result in ts_results:
        status = str(result.get("status") or "")
        if status == "success":
            n_success += 1
            if result.get("transition_state") is not None:
                n_ts += 1
        else:
            reason = compact_neb_pair_reason(str(result.get("error") or "unknown"))
            bucket = skipped_reasons if status == "skipped" else failed_reasons
            bucket[reason] = bucket.get(reason, 0) + 1

        if result.get("reactant_structure") is not None:
            n_reactant += 1
        if result.get("product_structure") is not None:
            n_product += 1

    n_skipped = sum(skipped_reasons.values())
    n_failed = sum(failed_reasons.values())
    parts = [format_count_of(n_success, n_total, before="succeeded")]
    if n_skipped:
        parts.append(
            with_detail(f"{n_skipped} skipped", format_count_summary(skipped_reasons))
        )
    if n_failed:
        parts.append(
            with_detail(f"{n_failed} failed", format_count_summary(failed_reasons))
        )
    logger.info("NEB search: %s", "; ".join(parts))
    logger.info(
        "Saved NEB artifacts under %s: %s",
        run_dir,
        format_count_summary(
            {
                "TS": n_ts,
                "reactant": n_reactant,
                "product": n_product,
                "metadata": n_total,
            }
        )
        or "none",
    )

    if verbosity < 2:
        return

    for result in ts_results:
        status = str(result.get("status") or "")
        if status == "success":
            continue
        verb = "Skipping" if status == "skipped" else "Failed"
        logger.debug(
            "%s pair %s: %s",
            verb,
            result.get("pair_id", "?"),
            result.get("error") or status,
        )


class InitDiagnosticsCollector:
    """Thread- and context-safe accumulator for initialization diagnostics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._instance_fallbacks: list[tuple[str, str]] = []
        self._instance_placement_failures: list[tuple[str, str]] = []
        self._instance_seed_failures: list[tuple[str, str]] = []

    def clear_instance(self) -> None:
        with self._lock:
            self._instance_fallbacks.clear()
            self._instance_placement_failures.clear()
            self._instance_seed_failures.clear()

    def record_fallback_instance(self, used_strategy: str, from_strategy: str) -> None:
        with self._lock:
            self._instance_fallbacks.append((used_strategy, from_strategy))

    def record_placement_failure_instance(
        self, compact_line: str, detail_msg: str
    ) -> None:
        with self._lock:
            self._instance_placement_failures.append((compact_line, detail_msg))

    def record_seed_failure_instance(self, formula: str, reason: str) -> None:
        with self._lock:
            self._instance_seed_failures.append((formula, reason))

    def emit_seed_failures_instance(self, logger: Logger) -> None:
        """Emit one INFO rollup for recorded seed-sampling failures and clear them."""
        with self._lock:
            failures = list(self._instance_seed_failures)
            self._instance_seed_failures.clear()
        if not failures:
            return
        by_reason: dict[str, int] = {}
        for _formula, reason in failures:
            by_reason[reason] = by_reason.get(reason, 0) + 1
        summary = ", ".join(
            f"{reason}x{cnt}" for reason, cnt in sorted(by_reason.items())
        )
        logger.info(
            "Seed sampling: %d attempt(s) fell back (%s)",
            len(failures),
            summary,
        )

    def emit_instance(
        self,
        logger: Logger,
        *,
        verbosity: int,
        n_structures: int,
        prefix: str = "Population initialization",
        extra: str = "",
    ) -> None:
        """Emit one INFO summary at v1+ and per-record DEBUG detail at v2+.

        Clears accumulated records after copying.
        """
        with self._lock:
            fallbacks = list(self._instance_fallbacks)
            placement_failures = list(self._instance_placement_failures)
            self._instance_fallbacks.clear()
            self._instance_placement_failures.clear()

        if verbosity < 1:
            return

        fallback_counts: dict[tuple[str, str], int] = {}
        for used, fb in fallbacks:
            fallback_counts[(fb, used)] = fallback_counts.get((fb, used), 0) + 1

        extras: list[str] = []
        for (fb, used), count in sorted(fallback_counts.items()):
            if used == "random_spherical" and fb == "template":
                extras.append(
                    f"{format_counted(count, 'template')} fell back to random"
                )
            elif used == "random_spherical" and fb == "seed+growth":
                extras.append(f"{format_counted(count, 'seed')} fell back to random")
            else:
                target = "random" if used == "random_spherical" else used
                extras.append(f"{count} {fb} fell back to {target}")
        if placement_failures:
            extras.append(format_counted(len(placement_failures), "placement failure"))
        if extra:
            extras.append(extra)

        summary = with_detail(
            f"built {format_counted(n_structures, 'candidate')}",
            ", ".join(extras),
        )
        logger.info("%s: %s", prefix, summary)

        if verbosity < 2:
            return

        for used, fb in fallbacks:
            logger.debug("Init fallback: %s→%s", fb, used)
        for compact, detail in placement_failures:
            logger.debug("Placement failure: %s", compact)
            if detail != compact:
                logger.debug("%s", detail)

    @classmethod
    def _current(cls) -> InitDiagnosticsCollector:
        active = _ACTIVE_INIT_DIAGNOSTICS.get()
        return active if active is not None else _DEFAULT_INIT_DIAGNOSTICS

    @classmethod
    def reset(cls) -> None:
        cls._current().clear_instance()

    @classmethod
    def record_fallback(cls, used_strategy: str, from_strategy: str) -> None:
        cls._current().record_fallback_instance(used_strategy, from_strategy)

    @classmethod
    def record_placement_failure(cls, compact_line: str, detail_msg: str) -> None:
        cls._current().record_placement_failure_instance(compact_line, detail_msg)

    @classmethod
    def record_seed_failure(cls, formula: str, reason: str) -> None:
        cls._current().record_seed_failure_instance(formula, reason)

    @classmethod
    def emit_seed_failures(cls, logger: Logger) -> None:
        cls._current().emit_seed_failures_instance(logger)

    @classmethod
    def fallback_records(cls) -> list[tuple[str, str]]:
        """Return a thread-safe snapshot of recorded strategy fallbacks in the active context."""
        inst = cls._current()
        with inst._lock:
            return list(inst._instance_fallbacks)

    @classmethod
    def placement_failures(cls) -> list[tuple[str, str]]:
        """Return a thread-safe snapshot of recorded placement failures in the active context."""
        inst = cls._current()
        with inst._lock:
            return list(inst._instance_placement_failures)

    @classmethod
    def emit_summary(
        cls,
        logger: Logger,
        *,
        verbosity: int,
        n_structures: int,
        prefix: str = "Population initialization",
        extra: str = "",
    ) -> None:
        cls._current().emit_instance(
            logger,
            verbosity=verbosity,
            n_structures=n_structures,
            prefix=prefix,
            extra=extra,
        )


_DEFAULT_INIT_DIAGNOSTICS = InitDiagnosticsCollector()
_ACTIVE_INIT_DIAGNOSTICS: contextvars.ContextVar[InitDiagnosticsCollector | None] = (
    contextvars.ContextVar("_active_init_diagnostics", default=None)
)


def log_generation_offspring_summaries(
    logger: Logger,
    *,
    verbosity: int,
    job_results: Sequence[Mapping[str, Any]],
    total_jobs: int,
    created: int,
    n_offspring: int,
    attempts: int,
) -> None:
    """Log v1 generation crossover/mutation/offspring summaries and v2 per-job detail."""
    if verbosity >= 1:
        failures: dict[str, int] = {}
        mutation_applied = 0
        pairing_ok = 0
        unary_ok = 0
        for result in job_results:
            reason = result.get("failure_reason")
            if reason:
                failures[str(reason)] = failures.get(str(reason), 0) + 1
            elif str(result.get("desc") or "").startswith("mutation:"):
                unary_ok += 1
            else:
                pairing_ok += 1
            if result.get("mutation_applied"):
                mutation_applied += 1

        if total_jobs > 0:
            detail_parts = []
            failure_summary = format_count_summary(failures)
            if failure_summary:
                detail_parts.append(failure_summary)
            if unary_ok:
                detail_parts.append(f"{unary_ok} unary")
            logger.info(
                "Crossover: %s",
                with_detail(
                    format_count_of(pairing_ok, total_jobs, before="succeeded"),
                    ", ".join(detail_parts),
                ),
            )
            logger.info(
                "Mutation: %s",
                format_count_of(
                    mutation_applied,
                    total_jobs,
                    before="applied",
                    after="offspring",
                ),
            )
        logger.info(
            "Offspring: %s (%d attempts)",
            format_count_of(created, n_offspring, before="created"),
            attempts,
        )

    if verbosity < 2:
        return

    for result in job_results:
        logger.debug(
            "%s",
            format_offspring_outcome_line(
                int(result["index"]) + 1,
                failure_reason=result.get("failure_reason"),
                desc=result.get("desc"),
                mutation_applied=bool(result.get("mutation_applied")),
                validation_error=result.get("validation_error"),
            ),
        )


def log_initial_population_summary(
    logger: Logger,
    *,
    verbosity: int,
    population_size: int,
    eligible: int,
    discarded: int,
    ineligible: int,
    reasons: Mapping[str, int],
) -> None:
    """Log the relaxed initial population as one info line."""
    if verbosity < 1:
        return
    relaxed = eligible + ineligible
    text = (
        f"Initial population: {format_counted(population_size, 'structure')}, "
        f"{format_count_of(eligible, relaxed, before='eligible', after='relaxed')}, "
        f"{discarded} discarded before relaxation, "
        f"{ineligible} ineligible after relaxation"
    )
    logger.info("%s", with_detail(text, format_count_summary(reasons)))


def log_relaxation_summary(
    logger: Logger,
    *,
    verbosity: int,
    eligible: int,
    ineligible: int,
    reasons: Mapping[str, int],
) -> None:
    """Log how many relaxed offspring stayed eligible for the GA."""
    if verbosity < 1 or eligible + ineligible <= 0:
        return
    total = eligible + ineligible
    text = (
        f"{format_count_of(eligible, total, before='eligible')}, "
        f"{ineligible} ineligible"
    )
    logger.info(
        "Relaxation: %s",
        with_detail(text, format_count_summary(reasons)),
    )


def _mutation_yield_detail(
    name: str,
    raw_unique: int,
    raw_trials: int,
    *,
    include_selection: bool,
    decayed_unique: float = 0.0,
    decayed_trials: float = 0.0,
    decayed_improved: float = 0.0,
    total_decayed_trials: float | None = None,
) -> str:
    """One operator line: counts, percent new, and optional selection effect."""
    percent = round(100.0 * raw_unique / raw_trials)
    line = (
        f"{name}: {format_count_of(raw_unique, raw_trials, before='new', after='relaxed')} "
        f"({percent}% new)"
    )
    if not include_selection:
        return line
    factor = operator_credit_weight_factor(
        decayed_unique,
        decayed_trials,
        improved=decayed_improved,
        total_trials=total_decayed_trials,
        min_trials=DEFAULT_OPERATOR_CREDIT_MIN_TRIALS,
    )
    if factor is None:
        note = "too few relaxations to change how often it is picked"
    elif factor < 1.0:
        note = f"picked less often (weight x{factor:.2f})"
    elif factor > 1.0:
        note = f"picked more often (weight x{factor:.2f})"
    else:
        note = f"picked about as often (weight x{factor:.2f})"
    return f"{line}; {note}"


def log_mutation_structure_yield(
    logger: Logger,
    stats: Mapping[str, Mapping[str, int | float]],
    *,
    verbosity: int,
) -> None:
    """Log how many relaxed mutants of each operator were new structures.

    Verbosity 1 prints one summary. Verbosity 2 adds each operator's share
    of new structures. Verbosity 3 also reports whether that share changes
    how often the operator is picked.
    """
    if verbosity < 1 or not stats:
        return
    active: list[tuple[str, int, int, Mapping[str, int | float]]] = []
    for name, record in sorted(stats.items()):
        raw_trials = int(
            round(float(record.get("raw_trials", record.get("trials", 0))))
        )
        if raw_trials > 0:
            raw_unique = int(
                round(float(record.get("raw_unique", record.get("unique", 0))))
            )
            active.append((name, raw_unique, raw_trials, record))
    if not active:
        return
    summary = "New structures by mutation: " + ", ".join(
        f"{name} {format_count_of(raw_unique, raw_trials, before='new', after='relaxed')}"
        for name, raw_unique, raw_trials, _record in active
    )
    logger.info("%s", summary)
    if verbosity < 2:
        return
    include_selection = verbosity >= 3
    total_decayed_trials = (
        sum(float(r.get("trials", 0.0)) for r in stats.values())
        if include_selection
        else None
    )
    for name, raw_unique, raw_trials, record in active:
        logger.debug(
            "%s",
            _mutation_yield_detail(
                name,
                raw_unique,
                raw_trials,
                include_selection=include_selection,
                decayed_unique=float(record.get("unique", 0.0)),
                decayed_trials=float(record.get("trials", 0.0)),
                decayed_improved=float(record.get("improved", 0.0)),
                total_decayed_trials=total_decayed_trials,
            ),
        )


def format_offspring_outcome_line(
    index: int,
    *,
    failure_reason: str | None,
    desc: str | None,
    mutation_applied: bool,
    validation_error: str | None,
) -> str:
    """One-line DEBUG summary for a single offspring build attempt."""
    if failure_reason == "pairing_failed":
        return f"Offspring {index}: crossover failed"
    if failure_reason == "too_close_prefilter":
        return f"Offspring {index}: rejected (atoms too close before relaxation)"
    if failure_reason == "validation_failed":
        err = (validation_error or "validation failed").splitlines()[0]
        return f"Offspring {index}: validation failed ({err})"
    if desc and str(desc).startswith("mutation:"):
        tokens = str(desc).split("mutation:", 1)[1].strip().split()
        op = tokens[0] if tokens else "unknown"
        return f"Offspring {index}: unary mutation {op}, eligible"
    mutation = "mutation applied" if mutation_applied else "no mutation"
    return f"Offspring {index}: crossover succeeded, {mutation}, eligible"
