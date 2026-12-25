"""Database candidate discovery for cluster initialization.

This module handles scanning database files for suitable seed candidates
based on composition subsets and structural validation.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from scipy.spatial.distance import pdist

from scgo.database.discovery import discover_db_files
from scgo.database.helpers import extract_minima_from_database_file
from scgo.exceptions import SCGODatabaseError
from scgo.metadata.atoms import get_tag as _get_db_tag
from scgo.metadata.run_dir import resolve_run_id_from_db_path
from scgo.utils.cache import get_global_cache
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.geometry_math import triu_indices_cached
from scgo.utils.helpers import (
    energy_bin_index,
    get_cluster_formula,
    get_composition_counts,
)
from scgo.utils.logging import get_logger, log_info_v

from .initialization_config import (
    _COMPOSITION_CACHE_NS,
    _FIND_SMALLER_CANDIDATES_CACHE_VERSION,
    _MAX_CANDIDATES_PER_FORMULA,
)

logger = get_logger(__name__)

CandidateEntry = tuple[tuple[str, ...], float, Atoms]
StructureSignature = tuple[float, ...] | tuple[tuple[str, str, float], ...]

_VALID_ELEMENT_SYMBOLS: frozenset[str] = frozenset(
    sym for sym in atomic_numbers if sym != "X"
)
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_NON_FORMULA_PATH_TOKENS: frozenset[str] = frozenset(
    {
        "BH",
        "GA",
        "GO",
        "MC",
        "MD",
        "NEB",
        "PSO",
        "PT",
        "TS",
        "DFT",
        "ML",
        "MLIP",
        "MACE",
        "EMT",
        "XTB",
        "UMA",
        "VASP",
        "ORCA",
    }
)
_SURFACE_FACET_SEGMENT_RE = re.compile(
    r"^[A-Z][a-z]?(?:100|110|111|210|211|221|311|321|0001|1010|1120)$"
)


def is_composition_subset(
    subset_counts: Counter[str] | dict[str, int],
    target_counts: Counter[str] | dict[str, int],
) -> bool:
    """Check if subset_counts is a subset of target_counts."""
    return all(
        subset_counts.get(el, 0) <= target_counts.get(el, 0) for el in subset_counts
    )


def _safe_file_stat(path: str) -> tuple[int, int] | None:
    """Return ``(st_mtime_ns, st_size)`` for ``path``, or ``None`` on OSError."""
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _load_candidates_from_file(
    db_file: str,
    *,
    require_final: bool = True,
) -> list[CandidateEntry]:
    """Load minima from a single database file.

    Args:
        db_file: Path to the database file to read.
        require_final: When True (default), load only rows tagged
            ``final_unique_minimum``.

    Returns:
        List of ``(symbols, energy, atoms)`` entries, or an empty list if the
        file could not be read. Each atoms object is stamped with provenance
        tags (``scgo_source_db`` / ``scgo_source_run_id``) so reused seeds are
        traceable back to the originating database.
    """
    try:
        run_id = resolve_run_id_from_db_path(db_file)
        minima = extract_minima_from_database_file(
            db_file,
            run_id or "",
            require_final=require_final,
        )
        results: list[CandidateEntry] = []
        for energy, atoms in minima:
            symbols = tuple(atoms.get_chemical_symbols())
            atoms.info.pop("scgo_validation_complete", None)
            if db_file:
                atoms.info.setdefault("key_value_pairs", {})["scgo_source_db"] = db_file
            if run_id is not None:
                atoms.info.setdefault("key_value_pairs", {})["scgo_source_run_id"] = (
                    run_id
                )
            results.append((symbols, energy, atoms))
        return results
    except (sqlite3.DatabaseError, OSError, ValueError, SCGODatabaseError) as e:
        logger.debug("Failed to load candidates from %s: %s", db_file, e)
        return []


def _load_db_candidates(
    db_file: str,
    *,
    require_final: bool = True,
    clone: bool = True,
) -> tuple[float, list[CandidateEntry]]:
    """Load candidates from a database with ``(abspath, mtime_ns, size)`` caching."""
    stat_sig = _safe_file_stat(db_file)
    if stat_sig is None:
        return 0.0, []

    mtime_ns, file_size = stat_sig
    abs_path = os.path.abspath(db_file)
    cache_key = (abs_path, mtime_ns, file_size, require_final)

    cached: list[CandidateEntry] = get_global_cache().get_or_compute(
        "db_candidates",
        cache_key,
        lambda: _load_candidates_from_file(db_file, require_final=require_final),
    )
    if not clone:
        return mtime_ns / 1e9, cached
    cloned = [(symbols, energy, copy_atoms(atoms)) for symbols, energy, atoms in cached]
    return mtime_ns / 1e9, cloned


def _symbols_from_formula_segment(segment: str) -> Counter[str] | None:
    """Parse one chemical-formula segment into element counts, or ``None``.

    Rejects tokens containing unknown element symbols (including dummy ``"X"``),
    non-formula characters, or zero counts. Stores counts directly without
    expanding ``[symbol] * count`` so large numbers in directory names cannot
    exhaust memory.
    """
    if not segment or not segment[0].isupper():
        return None
    matches = list(_FORMULA_TOKEN_RE.finditer(segment))
    if not matches:
        return None
    covered = "".join(m.group(0) for m in matches)
    if covered != segment:
        return None

    counts: Counter[str] = Counter()
    for match in matches:
        symbol = match.group(1)
        if symbol not in _VALID_ELEMENT_SYMBOLS:
            return None
        count_str = match.group(2)
        if len(count_str) > 6:
            return None
        count = int(count_str) if count_str else 1
        if count < 1:
            return None
        counts[symbol] += count
    return counts


def _parse_composition_from_path(path: str) -> Counter[str] | None:
    """Parse mobile composition counts from the innermost ``*_searches`` directory.

    Accepts component path keys (``Pt5_OH_OH_graphite_searches``) and pure
    cluster formulas (``Pt5_searches``, ``Au2Pt3_searches``). Non-formula tokens
    such as surface names (``graphite``, ``slab``, ``Cu111``) or algorithm tags
    (``GA``, ``BH``, ``PSO``) are skipped.
    """
    for part in reversed(Path(path).parts):
        if not part.endswith("_searches"):
            continue
        comp_str = part[: -len("_searches")]
        if not comp_str:
            continue
        counts: Counter[str] = Counter()
        parsed_any = False
        segments = comp_str.split("_")
        for seg_idx, segment in enumerate(segments):
            if (len(segments) > 1 and segment in _NON_FORMULA_PATH_TOKENS) or (
                seg_idx > 0 and _SURFACE_FACET_SEGMENT_RE.match(segment) is not None
            ):
                if parsed_any:
                    break
                continue
            seg_counts = _symbols_from_formula_segment(segment)
            if seg_counts is None:
                if parsed_any:
                    break
                continue
            counts.update(seg_counts)
            parsed_any = True
        if parsed_any:
            return counts
    return None


def _path_relevance_status(
    path: str,
    target_counts: Counter[str],
) -> tuple[bool, bool]:
    """Return (is_relevant, is_parseable) for candidate discovery path filtering."""
    path_counts = _parse_composition_from_path(path)
    if path_counts is None:
        return False, False

    return is_composition_subset(path_counts, target_counts), True


def _compute_files_signature(
    files: list[str],
) -> tuple[tuple[str, int, int], ...]:
    """Compute a signature for a list of files based on abspath, mtime_ns, and size."""
    entries: list[tuple[str, int, int]] = []
    for f in files:
        abs_path = os.path.abspath(f)
        stat_sig = _safe_file_stat(f)
        if stat_sig is None:
            entries.append((abs_path, 0, 0))
        else:
            entries.append((abs_path, stat_sig[0], stat_sig[1]))
    entries.sort()
    return tuple(entries)


def get_structure_signature(
    atoms: Atoms,
    precision: int = 4,
) -> StructureSignature:
    """Create a rotation- and permutation-invariant structure signature.

    For single-element clusters, returns sorted rounded interatomic distances.
    For multi-element clusters, includes canonical element-pair labels
    ``(elem_a, elem_b, distance)`` so distinct homotops are not collapsed as
    duplicates.
    """
    positions = atoms.get_positions()
    n = len(positions)
    if n <= 1:
        return ()
    distances = np.round(pdist(positions), precision)
    symbols = atoms.get_chemical_symbols()
    unique_syms = sorted(set(symbols))
    if len(unique_syms) <= 1:
        return tuple(np.sort(distances).tolist())

    sym_to_id = {sym: idx for idx, sym in enumerate(unique_syms)}
    sym_ids = np.fromiter((sym_to_id[s] for s in symbols), dtype=np.int32, count=n)
    iu, ju = triu_indices_cached(n)
    a_ids = sym_ids[iu]
    b_ids = sym_ids[ju]
    first_ids = np.minimum(a_ids, b_ids)
    second_ids = np.maximum(a_ids, b_ids)
    order = np.lexsort((distances, second_ids, first_ids))
    return tuple(
        zip(
            (unique_syms[i] for i in first_ids[order].tolist()),
            (unique_syms[j] for j in second_ids[order].tolist()),
            distances[order].tolist(),
            strict=True,
        )
    )


def deduplicate_seed_candidates(
    entries: list[tuple[float, Atoms]],
    precision: int = 4,
    energy_bin: float | None = None,
) -> list[tuple[float, Atoms]]:
    """Deduplicate seed candidates by geometry signature.

    Candidates are first grouped into energy bins (width ``energy_bin``) and
    then reduced to one entry per interatomic-distance signature within each
    bin. When ``energy_bin`` is ``None`` it defaults to one hundredth of the
    energy range; a bin width of zero deduplicates by signature only.

    Args:
        entries: List of ``(energy, atoms)`` candidates.
        precision: Decimal places used when rounding the distance signature.
        energy_bin: Optional energy bin width; ``None`` derives it from the
            energy range and non-positive values disable binning.

    Returns:
        Deduplicated list of ``(energy, atoms)`` candidates (unordered).
    """
    if len(entries) <= 1:
        return entries

    if energy_bin is None:
        e_arr = np.asarray([energy for energy, _ in entries], dtype=float)
        finite_e = e_arr[np.isfinite(e_arr)]
        if finite_e.size >= 2:
            e_min = float(np.min(finite_e))
            robust_span = float(np.quantile(finite_e, 0.75)) - e_min
            if robust_span <= 0.0:
                robust_span = float(np.max(finite_e)) - e_min
            energy_bin = robust_span / 100.0 if robust_span > 0.0 else 0.0
        else:
            energy_bin = 0.0
    elif energy_bin <= 0:
        energy_bin = 0.0

    def _dedup_signatures(
        items: list[tuple[float, Atoms]],
    ) -> list[tuple[float, Atoms]]:
        unique: dict[StructureSignature, tuple[float, Atoms]] = {}
        for energy, atoms in items:
            signature = get_structure_signature(atoms, precision=precision)
            if signature not in unique:
                unique[signature] = (energy, atoms)
        return list(unique.values())

    if energy_bin == 0.0:
        return _dedup_signatures(entries)

    binned: dict[int, list[tuple[float, Atoms]]] = {}
    non_finite: list[tuple[float, Atoms]] = []
    for energy, atoms in entries:
        if not np.isfinite(energy):
            non_finite.append((energy, atoms))
            continue
        energy_key = energy_bin_index(energy, energy_bin, round_nearest=True)
        binned.setdefault(energy_key, []).append((energy, atoms))

    deduped: list[tuple[float, Atoms]] = []
    for bucket in binned.values():
        deduped.extend(_dedup_signatures(bucket))
    if non_finite:
        deduped.extend(_dedup_signatures(non_finite))

    return deduped


def _postprocess_candidate_bucket(
    candidates_by_formula: dict[str, list[tuple[float, Atoms]]],
) -> dict[str, list[tuple[float, Atoms]]]:
    """Sort, deduplicate and cap a formula->candidates bucket.

    Mirrors the ordering used by the historical ``_find_smaller_candidates``:
    candidates are grouped by formula, filtered to finite energies, sorted by
    energy, deduplicated by geometry signature (energy-binned), re-sorted by
    energy, and truncated to ``_MAX_CANDIDATES_PER_FORMULA`` entries per formula.
    """
    processed: dict[str, list[tuple[float, Atoms]]] = {}
    for formula, entries in candidates_by_formula.items():
        finite_entries = [(e, a) for e, a in entries if np.isfinite(e)]
        if not finite_entries:
            continue
        sorted_entries = sorted(finite_entries, key=lambda e: e[0])
        deduped_entries = deduplicate_seed_candidates(sorted_entries)

        # Deduplication groups by energy bin and geometry signature, so the
        # surviving entries come back in an arbitrary (dict/bucket) order.
        # Re-sort by energy so truncation keeps the lowest-energy candidates.
        deduped_entries = sorted(deduped_entries, key=lambda e: e[0])

        if len(deduped_entries) > _MAX_CANDIDATES_PER_FORMULA:
            deduped_entries = deduped_entries[:_MAX_CANDIDATES_PER_FORMULA]
        processed[formula] = deduped_entries
    return processed


def _copy_candidate_buckets(
    buckets: tuple[
        dict[str, list[tuple[float, Atoms]]],
        dict[str, list[tuple[float, Atoms]]],
    ],
) -> tuple[
    dict[str, list[tuple[float, Atoms]]],
    dict[str, list[tuple[float, Atoms]]],
]:
    """Deep-copy the atoms and metadata in a cached ``(sub, exact)`` tuple for callers."""
    sub, exact = buckets
    return (
        {
            formula: [(energy, copy_atoms(atom)) for energy, atom in entries]
            for formula, entries in sub.items()
        },
        {
            formula: [(energy, copy_atoms(atom)) for energy, atom in entries]
            for formula, entries in exact.items()
        },
    )


def _discover_all_candidates(
    target_composition: list[str],
    db_glob_pattern: str,
    verbosity: int = 1,
) -> tuple[
    dict[str, list[tuple[float, Atoms]]],
    dict[str, list[tuple[float, Atoms]]],
]:
    """Scan DB candidates once and split into sub- and exact-match buckets.

    The single glob scan + mtime cache is reused for both tiers. Entries must
    be tagged ``final_unique_minimum``. Two buckets are produced:

    - ``sub``: strict sub-compositions with strictly fewer atoms than the
      target (the historical seed tier).
    - ``exact``: full composition matches (identical element counts) with the
      same number of atoms as the target.

    Both buckets are grouped by formula, sorted by energy, deduplicated by
    geometry, and truncated to ``_MAX_CANDIDATES_PER_FORMULA`` entries per
    formula.

    Args:
        target_composition: Target composition as a list of element symbols.
        db_glob_pattern: Glob pattern (relative to the current working
            directory) used to locate database files.

    Returns:
        Tuple of ``(sub_dict, exact_dict)``. Atoms objects are copied so callers
        can mutate them safely.
    """
    if not target_composition:
        return {}, {}

    cwd = os.getcwd()
    discovered = discover_db_files(
        cwd,
        pattern=db_glob_pattern,
        merge_registry=False,
        require_scgo=False,
    )
    matches = [str(p) for p in discovered]
    sub_by_formula: dict[str, list[tuple[float, Atoms]]] = {}
    exact_by_formula: dict[str, list[tuple[float, Atoms]]] = {}
    target_counts = get_composition_counts(target_composition)
    n_target_atoms = len(target_composition)

    skipped_unparseable = 0
    filtered_matches: list[str] = []
    for db_file in matches:
        is_relevant, is_parseable = _path_relevance_status(db_file, target_counts)
        if not is_parseable:
            skipped_unparseable += 1
            logger.debug(
                "Cannot parse composition from path %s; skipping candidate discovery scan",
                db_file,
            )
            continue
        if is_relevant:
            filtered_matches.append(db_file)

    if matches:
        log_info_v(
            logger,
            "Candidate discovery: %d DB path(s) matched glob, "
            "%d relevant after composition filter, "
            "%d skipped (unparseable *_searches path)",
            len(matches),
            len(filtered_matches),
            skipped_unparseable,
            verbosity=verbosity,
        )

    signature_tuple = _compute_files_signature(filtered_matches)
    cache_key = (
        _FIND_SMALLER_CANDIDATES_CACHE_VERSION,
        tuple(sorted(target_counts.items())),
        db_glob_pattern,
        signature_tuple,
    )
    cached_entry = get_global_cache().get(_COMPOSITION_CACHE_NS, cache_key)
    if cached_entry is not None:
        return _copy_candidate_buckets(cached_entry)

    for db_file in filtered_matches:
        try:
            _mtime, entries = _load_db_candidates(db_file, clone=False)
        except (sqlite3.Error, OSError, RuntimeError) as exc:
            logger.debug("Skipping unreadable candidate DB %s: %s", db_file, exc)
            continue

        for symbols, energy, atoms in entries:
            if not _get_db_tag(atoms, "final_unique_minimum", False):
                continue

            n_symbols = len(symbols)
            row_counts = get_composition_counts(list(symbols))

            if n_symbols < n_target_atoms and is_composition_subset(
                row_counts, target_counts
            ):
                formula = get_cluster_formula(list(symbols))
                sub_by_formula.setdefault(formula, []).append((energy, atoms))
            elif n_symbols == n_target_atoms and dict(row_counts) == dict(
                target_counts
            ):
                formula = get_cluster_formula(list(symbols))
                exact_by_formula.setdefault(formula, []).append((energy, atoms))
            # Larger-than-target candidates are excluded (unchanged behaviour).

    sub = _postprocess_candidate_bucket(sub_by_formula)
    exact = _postprocess_candidate_bucket(exact_by_formula)

    get_global_cache().set(_COMPOSITION_CACHE_NS, cache_key, (sub, exact))

    return _copy_candidate_buckets((sub, exact))


def _find_smaller_candidates(
    target_composition: list[str],
    db_glob_pattern: str,
    verbosity: int = 1,
) -> dict[str, list[tuple[float, Atoms]]]:
    """Find all relaxed database candidates that are sub-compositions of target.

    Only entries tagged as ``final_unique_minimum`` and holding strictly fewer
    atoms than the target are kept. Results are grouped by cluster formula,
    sorted by energy, deduplicated by geometry, and truncated to
    ``_MAX_CANDIDATES_PER_FORMULA`` entries per formula.

    This is the historical seed tier; the exact-match tier is the second
    return value of :func:`_discover_all_candidates`.

    Args:
        target_composition: Target composition as a list of element symbols.
        db_glob_pattern: Glob pattern (relative to the current working
            directory) used to locate database files.
        verbosity: Verbosity level (0 suppresses INFO discovery logs).

    Returns:
        Mapping of cluster formula to ``(energy, atoms)`` candidates, with the
        atoms objects copied so callers can mutate them safely.
    """
    sub, _exact = _discover_all_candidates(
        target_composition, db_glob_pattern, verbosity=verbosity
    )
    return sub
