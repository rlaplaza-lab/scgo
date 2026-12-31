"""Transition-state DB integration and connectivity utilities."""

from __future__ import annotations

import contextlib
import math
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from scgo.database import database_transaction, get_connection
from scgo.database.discovery import list_discovered_db_paths_with_run
from scgo.database.sync import PRESET_HPC, database_retry
from scgo.exceptions import SCGODatabaseError, SCGOValidationError
from scgo.metadata.atoms import _decode_tag_value, get_tag, set_tags
from scgo.metadata.provenance import output_json_provenance
from scgo.ts_search.neb_checkpoint import minima_provenance_dict
from scgo.ts_search.neb_finalize import compute_ts_statistics
from scgo.utils.atomic_json import atomic_write_json
from scgo.utils.helpers import (
    finite_float_or_none as _finite_float_or_none,
)
from scgo.utils.helpers import (
    get_cluster_formula,
    validate_pair_id,
)
from scgo.utils.logging import get_logger
from scgo.utils.output_paths import resolve_run_path_key

logger = get_logger(__name__)


_STALE_MINIMUM_KVP_KEYS: frozenset[str] = frozenset(
    {
        "final_unique_minimum",
        "final_id",
        "final_rank",
        "final_written",
        "systems_row_id",
        "generation",
        "gaid",
        "unique_id",
        "confid",
        "fitness",
        "fitness_strategy",
        "final_fmax",
        "relax_converged",
        "relaxation_steps",
        "source_db",
        "source_db_relpath",
    }
)


def _strip_stale_ts_metadata(ts_atoms: Atoms) -> None:
    """Remove inherited GO-minimum and transient NEB metadata before DB insert."""
    kvp = ts_atoms.info.get("key_value_pairs")
    if isinstance(kvp, dict):
        for stale_key in [
            k for k in kvp if k in _STALE_MINIMUM_KVP_KEYS or str(k).startswith("scgo_")
        ]:
            kvp.pop(stale_key, None)
    for info_key in [k for k in ts_atoms.info if str(k).startswith("scgo_")]:
        ts_atoms.info.pop(info_key, None)


def _stamp_ts_metadata(
    ts_atoms: Atoms,
    *,
    ts_energy: float,
    minima_idx_1: int,
    minima_idx_2: int,
    pair_id: str,
    barrier_height: float,
    neb_converged: bool,
    canonical_ts: bool,
    endpoint_provenance: list[dict[str, Any]] | None,
    n_imaginary_modes: int | None = None,
) -> None:
    """Stamp TS annotations into structure tags (``key_value_pairs``).

    Non-scalars and ASE-ambiguous strings are handled by :func:`set_tags`.
    """
    _strip_stale_ts_metadata(ts_atoms)
    tags: dict[str, Any] = {
        "source": "ts_search",
        "connects": [minima_idx_1, minima_idx_2],
        "pair_id": pair_id,
        "potential_energy": ts_energy,
        "ts_connects_minima": f"{minima_idx_1}_{minima_idx_2}",
        "ts_pair_id": pair_id,
        "ts_barrier_height": barrier_height,
        "is_transition_state": True,
        "ts_neb_converged": neb_converged,
        "raw_score": -float(ts_energy),
    }
    if canonical_ts:
        tags["final_unique_ts"] = True
    if n_imaginary_modes is not None:
        tags["n_imaginary_modes"] = int(n_imaginary_modes)

    if endpoint_provenance is not None:
        tags["ts_endpoint_provenance_json"] = [dict(p) for p in endpoint_provenance]

    set_tags(ts_atoms, **tags)
    ts_atoms.info.setdefault("data", {})


def _is_periodic_or_surface_atoms(atoms: Atoms) -> bool:
    """True when ``atoms`` carries PBC or surface/slab metadata or FixAtoms."""
    if bool(np.any(atoms.pbc)):
        return True
    if any(isinstance(c, FixAtoms) for c in atoms.constraints):
        return True
    n_slab = get_tag(atoms, "n_slab_atoms")
    if n_slab is not None:
        with contextlib.suppress(TypeError, ValueError):
            if int(n_slab) > 0:
                return True
    sys_type = get_tag(atoms, "system_type")
    return isinstance(sys_type, str) and sys_type.startswith("surface")


def _write_ts_candidate(
    da: Any,
    ts_atoms: Atoms,
    *,
    ts_energy: float,
    minima_idx_1: int,
    minima_idx_2: int,
    pair_id: str,
    barrier_height: float,
    neb_converged: bool,
    canonical_ts: bool,
    endpoint_provenance: list[dict[str, Any]] | None,
    n_imaginary_modes: int | None = None,
    use_retry: bool = True,
) -> None:
    """Stamp metadata and insert one TS candidate through an open DB connection."""
    _stamp_ts_metadata(
        ts_atoms,
        ts_energy=ts_energy,
        minima_idx_1=minima_idx_1,
        minima_idx_2=minima_idx_2,
        pair_id=pair_id,
        barrier_height=barrier_height,
        neb_converged=neb_converged,
        canonical_ts=canonical_ts,
        endpoint_provenance=endpoint_provenance,
        n_imaginary_modes=n_imaginary_modes,
    )

    def _add() -> None:
        ts_db_atoms = ts_atoms.copy()
        for id_key in ("confid", "relax_id", "id"):
            ts_db_atoms.info.pop(id_key, None)
        if not _is_periodic_or_surface_atoms(ts_db_atoms):
            ts_db_atoms.center()
        if "tags" in ts_db_atoms.arrays:
            del ts_db_atoms.arrays["tags"]
        da.add_relaxed_candidate(ts_db_atoms)

    if not use_retry:
        _add()
        return
    database_retry(
        _add,
        config=PRESET_HPC,
        exception_types=(sqlite3.OperationalError, OSError),
    )


def add_ts_to_database(
    ts_structure: Atoms | None,
    ts_energy: float,
    minima_idx_1: int,
    minima_idx_2: int,
    db_file: str,
    pair_id: str,
    barrier_height: float,
    endpoint_provenance: list[dict[str, Any]] | None = None,
    *,
    canonical_ts: bool = False,
    neb_converged: bool = True,
    n_imaginary_modes: int | None = None,
    connection: Any | None = None,
) -> bool:
    """Add a transition-state structure and metadata tags to ``db_file``."""
    if connection is None and not os.path.exists(db_file):
        logger.error("Database file not found: %s", db_file)
        return False
    if ts_structure is None:
        logger.error("Cannot add TS %s: transition-state structure is missing", pair_id)
        return False
    ts_energy_f, barrier_height_f = float(ts_energy), float(barrier_height)
    if not math.isfinite(ts_energy_f):
        raise SCGOValidationError(
            f"Cannot add TS {pair_id}: ts_energy must be finite, got {ts_energy!r}"
        )
    if not math.isfinite(barrier_height_f):
        raise SCGOValidationError(
            f"Cannot add TS {pair_id}: barrier_height must be finite, got {barrier_height!r}"
        )
    if barrier_height_f < 0:
        logger.warning(
            "TS barrier height is negative (%.4f eV) for pair %s; storing anyway.",
            barrier_height_f,
            pair_id,
        )
    try:
        ts_atoms = ts_structure.copy()
        ts_atoms.calc = None
        conn_ctx = (
            contextlib.nullcontext(connection)
            if connection is not None
            else get_connection(db_file)
        )
        with conn_ctx as da:
            _write_ts_candidate(
                da,
                ts_atoms,
                ts_energy=ts_energy_f,
                minima_idx_1=minima_idx_1,
                minima_idx_2=minima_idx_2,
                pair_id=pair_id,
                barrier_height=barrier_height_f,
                neb_converged=neb_converged,
                canonical_ts=canonical_ts,
                endpoint_provenance=endpoint_provenance,
                n_imaginary_modes=n_imaginary_modes,
                use_retry=(connection is None),
            )
        logger.debug(
            "Added TS %s (E=%.6f eV) to DB (minima %s-%s)",
            pair_id,
            ts_energy_f,
            minima_idx_1,
            minima_idx_2,
        )
        return True
    except (sqlite3.OperationalError, OSError):
        if connection is not None:
            raise
        logger.exception("Error adding TS %s to database", pair_id)
        return False
    except (sqlite3.DatabaseError, SCGODatabaseError, ValueError):
        logger.exception("Error adding TS %s to database", pair_id)
        return False


_TS_REPLACEMENT_ENERGY_TOL_EV: float = 1e-5


class _TSWriteAborted(Exception):
    """Internal sentinel to roll back a canonical TS transaction when insert returns False."""


def _canonical_ts_pair_keys(
    *,
    pair_id: str | None,
    minima_unique_ids: Any = None,
    minima_confids: Any = None,
) -> tuple[tuple[str, ...], ...]:
    """Return canonical pair keys in priority order: ``unique_ids`` -> ``confids`` -> ``pair_id``."""
    keys: list[tuple[str, ...]] = []
    if (
        isinstance(minima_unique_ids, (list, tuple))
        and len(minima_unique_ids) == 2
        and all(u is not None and str(u) != "" for u in minima_unique_ids)
    ):
        a, b = sorted((str(minima_unique_ids[0]), str(minima_unique_ids[1])))
        keys.append(("unique_ids", a, b))
    if (
        isinstance(minima_confids, (list, tuple))
        and len(minima_confids) == 2
        and all(c is not None and str(c) != "" for c in minima_confids)
    ):
        a, b = sorted((str(minima_confids[0]), str(minima_confids[1])))
        keys.append(("confids", a, b))
    if pair_id is not None and str(pair_id) != "":
        pid_str = str(pair_id)
        parts = pid_str.split("_")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            a_i, b_i = int(parts[0]), int(parts[1])
            pid_str = f"{min(a_i, b_i)}_{max(a_i, b_i)}"
        keys.append(("pair_id", pid_str))
    if not keys:
        keys.append(("pair_id", ""))
    return tuple(keys)


def _row_tag(row: Any, key: str) -> Any:
    """Read a decoded tag from either an ``Atoms`` instance or an ASE DB ``AtomsRow``."""
    if isinstance(row, Atoms):
        return get_tag(row, key)
    kvp = getattr(row, "key_value_pairs", None)
    if isinstance(kvp, dict) and key in kvp:
        return _decode_tag_value(kvp[key])
    return None


def _row_ts_energy(row: Any) -> float | None:
    """Extract a finite TS energy from a DB row's tags."""
    pot = _finite_float_or_none(_row_tag(row, "potential_energy"))
    if pot is not None:
        return pot
    raw_score = _finite_float_or_none(_row_tag(row, "raw_score"))
    if raw_score is not None:
        return -raw_score
    return None


_CANONICAL_TS_KEY_PRIORITY: tuple[str, ...] = ("unique_ids", "confids", "pair_id")


@dataclass(frozen=True)
class _CanonicalTsRow:
    """Existing canonical TS row with its priority-ordered identity keys."""

    row_id: int | None
    energy: float | None
    keys_by_kind: dict[str, tuple[str, ...]]
    run_id: str | None = None

    def all_keys(self) -> tuple[tuple[str, ...], ...]:
        return tuple(self.keys_by_kind.values()) or (("pair_id", ""),)


def _keys_by_kind(
    keys: tuple[tuple[str, ...], ...],
) -> dict[str, tuple[str, ...]]:
    return {k[0]: k for k in keys if k}


def _normalize_optional_run_id(raw: Any) -> str | None:
    """Return a stripped non-empty run_id string, or ``None`` if absent/blank."""
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def _canonical_ts_keys_match(
    cand_by_kind: dict[str, tuple[str, ...]],
    existing: _CanonicalTsRow,
    *,
    cand_run_id: str | None = None,
) -> bool:
    """Priority-ordered canonical identity match: stronger keys never fall back on mismatch.

    Bare index-based ``pair_id`` fallback never cross-matches rows from two
    distinct non-empty ``run_id``s (whose minima indices can refer to unrelated
    structures), while still superseding legacy ``run_id=None`` or same-run rows.
    """
    norm_cand_run = _normalize_optional_run_id(cand_run_id)
    norm_exist_run = _normalize_optional_run_id(existing.run_id)
    for kind in _CANONICAL_TS_KEY_PRIORITY:
        c_key = cand_by_kind.get(kind)
        e_key = existing.keys_by_kind.get(kind)
        if c_key is not None and e_key is not None:
            if (
                kind == "pair_id"
                and norm_cand_run is not None
                and norm_exist_run is not None
                and norm_cand_run != norm_exist_run
            ):
                return False
            return c_key == e_key
    return False


def _existing_canonical_ts_entries(
    da: Any,
) -> dict[tuple[str, ...], list[_CanonicalTsRow]]:
    """Return existing ``final_unique_ts=True`` rows keyed by canonical pair identity.

    Reads through :func:`database_retry` with :data:`PRESET_HPC` and fails
    closed on unrecoverable errors so callers never write duplicates blind.
    """
    rows = database_retry(
        lambda: list(da.c.select(relaxed=1, final_unique_ts=True)),
        config=PRESET_HPC,
        operation_name="read existing canonical TS entries",
        exception_types=(sqlite3.OperationalError, OSError),
    )
    existing: dict[tuple[str, ...], list[_CanonicalTsRow]] = defaultdict(list)
    for row in rows:
        if not bool(_row_tag(row, "final_unique_ts")):
            continue
        pid = _row_tag(row, "ts_pair_id") or _row_tag(row, "pair_id")
        unique_ids = _row_tag(row, "minima_unique_ids")
        confids = _row_tag(row, "minima_confids")
        if pid is None and unique_ids is None and confids is None:
            continue
        keys = _canonical_ts_pair_keys(
            pair_id=str(pid) if pid is not None else None,
            minima_unique_ids=unique_ids,
            minima_confids=confids,
        )
        raw_row_id = (
            row.info.get("relax_id")
            or get_tag(row, "systems_row_id")
            or row.info.get("id")
            if isinstance(row, Atoms)
            else getattr(row, "id", None) or _row_tag(row, "systems_row_id")
        )
        if raw_row_id is None:
            logger.warning(
                "Existing canonical TS row for key %s is missing row_id metadata; "
                "cannot demote it automatically on supersession",
                keys[0],
            )
            row_id = None
        else:
            row_id = int(raw_row_id)
        entry_val = _CanonicalTsRow(
            row_id=row_id,
            energy=_row_ts_energy(row),
            keys_by_kind=_keys_by_kind(keys),
            run_id=_normalize_optional_run_id(_row_tag(row, "run_id")),
        )
        for key in keys:
            existing[key].append(entry_val)
    return dict(existing)


def _persist_canonical_ts_entry(
    da: Any,
    *,
    atoms_for_db: Atoms | None,
    entry: dict[str, Any],
    db_candidate: str,
    row_ids_to_demote: list[int],
) -> bool:
    """Atomically insert a canonical TS (demoting superseded rows)."""
    add_kwargs: dict[str, Any] = {
        "ts_structure": atoms_for_db,
        "ts_energy": float(entry["ts_energy"]),
        "minima_idx_1": entry["i"],
        "minima_idx_2": entry["j"],
        "db_file": db_candidate,
        "pair_id": entry["pair_id"],
        "barrier_height": entry["barrier"],
        "endpoint_provenance": entry["endpoint_prov"],
        "canonical_ts": True,
        "neb_converged": entry["neb_conv"],
        "n_imaginary_modes": entry["n_imaginary_modes"],
    }

    def _atomic_write() -> None:
        with database_transaction(da):
            for demote_id in row_ids_to_demote:
                da.c.update(int(demote_id), final_unique_ts=False)
            if not add_ts_to_database(**add_kwargs, connection=da):
                raise _TSWriteAborted()

    try:
        database_retry(
            _atomic_write,
            config=PRESET_HPC,
            operation_name="persist canonical TS entry",
            exception_types=(sqlite3.OperationalError, OSError),
        )
        return True
    except _TSWriteAborted:
        return False


def tag_unique_ts_in_databases(
    unique_ts: list[dict[str, Any]],
    minima: list,
    base_dir: str,
) -> int:
    """Persist unique TS edges into the DB that owns an endpoint minimum (idempotent)."""
    discovered = list_discovered_db_paths_with_run(base_dir)
    relpath_to_path: dict[str, str] = {}
    basename_to_paths: dict[str, list[str]] = {}
    for abs_path, _run in discovered:
        try:
            rel = os.path.relpath(abs_path, base_dir)
        except ValueError:
            rel = abs_path
        relpath_to_path[rel] = abs_path
        basename_to_paths.setdefault(os.path.basename(abs_path), []).append(abs_path)

    added = 0
    missing_db_pairs: list[str] = []

    def _get_min_id(idx: int, key: str) -> Any:
        if not (0 <= idx < len(minima)):
            return None
        return get_tag(minima[idx][1], key)

    def _resolve_db_for_endpoints(i: int, j: int) -> str | None:
        for idx in (i, j):
            rel = _get_min_id(idx, "source_db_relpath")
            if isinstance(rel, str) and rel in relpath_to_path:
                return relpath_to_path[rel]
        for idx in (i, j):
            base = _get_min_id(idx, "source_db")
            if not isinstance(base, str):
                continue
            paths = basename_to_paths.get(base) or []
            if not paths:
                continue
            if len(paths) == 1:
                return paths[0]
            run = _get_min_id(idx, "run_id")
            if isinstance(run, str):
                needle = f"{os.sep}{run}{os.sep}"
                for path in paths:
                    if needle in path:
                        return path
        return None

    edges_by_db: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item in unique_ts:
        ts_energy = item.get("ts_energy")
        atoms_obj = item.get("_atoms_obj")
        edge_list: list[dict[str, Any]] = list(item.get("connected_edges") or [])
        if not edge_list:
            logger.warning(
                "Skipping unique TS without connected_edges while tagging DB: %s",
                item.get("filename"),
            )
            continue

        for edge in edge_list:
            pair_id = edge.get("pair_id")
            mi = edge.get("minima_indices")
            if pair_id is None or not isinstance(mi, (list, tuple)) or len(mi) != 2:
                continue
            i, j = int(mi[0]), int(mi[1])
            edge_ts_energy = edge.get("ts_energy")
            raw_ts_energy = edge_ts_energy if edge_ts_energy is not None else ts_energy
            barrier = edge.get("barrier_height")
            neb_conv = edge.get("neb_converged")
            endpoint_prov = edge.get("minima_provenance")
            ts_energy_f = _finite_float_or_none(raw_ts_energy)
            barrier_f = _finite_float_or_none(barrier)
            if ts_energy_f is None or barrier_f is None:
                logger.warning(
                    "Skipping TS %s for DB tag due to missing or non-finite energies: "
                    "ts=%s barrier=%s",
                    pair_id,
                    raw_ts_energy,
                    barrier,
                )
                continue

            db_candidate = _resolve_db_for_endpoints(i, j)
            if db_candidate is None:
                missing_db_pairs.append(str(pair_id))
                continue

            raw_n_imag = edge.get("n_imaginary_modes")
            if raw_n_imag is None:
                raw_n_imag = item.get("n_imaginary_modes")
            n_imag = int(raw_n_imag) if raw_n_imag is not None else None

            edges_by_db[db_candidate].append(
                {
                    "pair_id": str(pair_id),
                    "i": i,
                    "j": j,
                    "ts_energy": ts_energy_f,
                    "barrier": barrier_f,
                    "neb_conv": bool(neb_conv),
                    "endpoint_prov": endpoint_prov,
                    "n_imaginary_modes": n_imag,
                    "atoms_obj": atoms_obj,
                }
            )

    def _prepare_atoms(entry: dict[str, Any]) -> Atoms | None:
        atoms_obj = entry["atoms_obj"]
        if atoms_obj is None:
            return None
        i, j = entry["i"], entry["j"]
        atoms_for_db = atoms_obj.copy()
        run_id_src = _get_min_id(i, "run_id") or _get_min_id(j, "run_id")
        if run_id_src is not None:
            set_tags(atoms_for_db, run_id=run_id_src)
        set_tags(
            atoms_for_db,
            minima_source_db=[
                _get_min_id(i, "source_db"),
                _get_min_id(j, "source_db"),
            ],
            minima_confids=[
                _get_min_id(i, "confid"),
                _get_min_id(j, "confid"),
            ],
            minima_unique_ids=[
                _get_min_id(i, "unique_id"),
                _get_min_id(j, "unique_id"),
            ],
        )
        return atoms_for_db

    def _entry_pair_keys(entry: dict[str, Any]) -> tuple[tuple[str, ...], ...]:
        i, j = entry["i"], entry["j"]
        return _canonical_ts_pair_keys(
            pair_id=entry["pair_id"],
            minima_unique_ids=[
                _get_min_id(i, "unique_id"),
                _get_min_id(j, "unique_id"),
            ],
            minima_confids=[
                _get_min_id(i, "confid"),
                _get_min_id(j, "confid"),
            ],
        )

    for db_candidate, raw_entries in edges_by_db.items():
        # Process lowest-energy candidates first (pair_id breaks ties deterministically).
        entries = sorted(
            raw_entries,
            key=lambda e: (float(e["ts_energy"]), str(e["pair_id"])),
        )
        try:
            with get_connection(db_candidate) as da:
                existing_entries = _existing_canonical_ts_entries(da)
                for entry in entries:
                    pid = entry["pair_id"]
                    candidate_keys = _entry_pair_keys(entry)
                    cand_by_kind = _keys_by_kind(candidate_keys)
                    cand_run_id = _normalize_optional_run_id(
                        _get_min_id(entry["i"], "run_id")
                        or _get_min_id(entry["j"], "run_id")
                    )
                    new_e = float(entry["ts_energy"])
                    prior: list[_CanonicalTsRow] = []
                    seen_prior: set[int] = set()
                    for ck in candidate_keys:
                        for row_entry in existing_entries.get(ck) or ():
                            if id(row_entry) in seen_prior:
                                continue
                            if _canonical_ts_keys_match(
                                cand_by_kind, row_entry, cand_run_id=cand_run_id
                            ):
                                seen_prior.add(id(row_entry))
                                prior.append(row_entry)
                    row_ids_to_demote: list[int] = []
                    if prior:
                        known_energies = [
                            r.energy for r in prior if r.energy is not None
                        ]
                        best_existing = min(known_energies) if known_energies else None
                        if (
                            best_existing is not None
                            and new_e < best_existing - _TS_REPLACEMENT_ENERGY_TOL_EV
                        ):
                            missing_row_ids = sum(1 for r in prior if r.row_id is None)
                            if missing_row_ids:
                                logger.warning(
                                    "Skipping canonical TS %s insert/supersession in %s: "
                                    "%d existing canonical row(s) missing row_id "
                                    "(preserving existing canonical row to prevent duplicates)",
                                    pid,
                                    db_candidate,
                                    missing_row_ids,
                                )
                                continue
                            row_ids_to_demote = list(
                                dict.fromkeys(
                                    int(r.row_id) for r in prior if r.row_id is not None
                                )
                            )
                            logger.info(
                                "Replacing canonical TS %s in %s (%.6f eV < %.6f eV)",
                                pid,
                                db_candidate,
                                new_e,
                                best_existing,
                            )
                        elif best_existing is None:
                            logger.warning(
                                "Skipping canonical TS %s insert/supersession in %s: "
                                "%d existing canonical row(s) missing energy "
                                "(preserving existing canonical row to prevent duplicates)",
                                pid,
                                db_candidate,
                                len(prior),
                            )
                            continue
                        else:
                            logger.debug(
                                "Skipping already-tagged canonical TS %s in %s",
                                pid,
                                db_candidate,
                            )
                            continue
                    atoms_for_db = _prepare_atoms(entry)
                    success = _persist_canonical_ts_entry(
                        da,
                        atoms_for_db=atoms_for_db,
                        entry=entry,
                        db_candidate=db_candidate,
                        row_ids_to_demote=row_ids_to_demote,
                    )
                    if success:
                        superseded_ids = {id(r) for r in prior}
                        for superseded in prior:
                            for sk in superseded.all_keys():
                                bucket = existing_entries.get(sk)
                                if not bucket:
                                    continue
                                remaining = [
                                    r for r in bucket if id(r) not in superseded_ids
                                ]
                                if remaining:
                                    existing_entries[sk] = remaining
                                else:
                                    existing_entries.pop(sk, None)
                        # Entries are sorted ascending by ts_energy, so no later
                        # entry in this batch can supersede new_row.
                        new_row = _CanonicalTsRow(
                            row_id=None,
                            energy=new_e,
                            keys_by_kind=cand_by_kind,
                            run_id=cand_run_id,
                        )
                        for ck in candidate_keys:
                            existing_entries.setdefault(ck, []).append(new_row)
                        added += 1
                    else:
                        logger.warning(
                            "add_ts_to_database returned False for %s -> %s",
                            pid,
                            db_candidate,
                        )
        except (sqlite3.DatabaseError, SCGODatabaseError, OSError, ValueError):
            logger.exception(
                "Failed to tag TS entries in DB %s",
                db_candidate,
            )

    if missing_db_pairs:
        logger.warning(
            "No minima DB found to tag TS for %d edge(s) under %s. Sample pair_ids=%s",
            len(missing_db_pairs),
            base_dir,
            missing_db_pairs[:5],
        )

    if added:
        logger.info("Added %d unique TS to DB", added)

    return added


def save_ts_network_metadata(
    ts_results: list[dict[str, Any]],
    output_dir: str,
    composition: list[str],
    minima_count: int,
    minima: list | None = None,
    minima_base_dir: str | None = None,
    run_context: dict[str, Any] | None = None,
    path_key: str | None = None,
    run_id: str | None = None,
) -> str:
    """Write ``ts_network_metadata.json`` (edges, barriers, optional provenance).

    ``path_key`` is the component-aware directory identity; when omitted it is
    derived from ``composition`` and ``run_context['system_type']``. For
    slab-target runs (empty ``composition``) ``formula`` falls back to it so it
    is never empty.
    """
    os.makedirs(output_dir, exist_ok=True)

    resolved_path_key = path_key or resolve_run_path_key(
        composition,
        system_type=(run_context or {}).get("system_type"),
        params=run_context,
    )
    formula = get_cluster_formula(composition) or resolved_path_key

    network: dict[str, Any] = output_json_provenance(extra=run_context or {})
    network.update(
        {
            "path_key": resolved_path_key,
            "composition": composition,
            "formula": formula,
            "num_minima": minima_count,
            "current_run_id": run_id,
            "run_metadata_relpath": (
                f"{run_id}/metadata.json" if run_id is not None else None
            ),
            "ts_connections": [],
        }
    )

    for result in ts_results:
        if result.get("status") != "success":
            continue

        # Validate required numeric fields are present and finite; skip and warn otherwise.
        reactant_energy = _finite_float_or_none(result.get("reactant_energy"))
        product_energy = _finite_float_or_none(result.get("product_energy"))
        ts_energy = _finite_float_or_none(result.get("ts_energy"))
        barrier_height = _finite_float_or_none(result.get("barrier_height"))

        if (
            reactant_energy is None
            or product_energy is None
            or ts_energy is None
            or barrier_height is None
        ):
            logger.warning(
                "Skipping malformed successful TS result for pair %s: "
                "reactant=%s product=%s ts=%s barrier=%s",
                result.get("pair_id"),
                result.get("reactant_energy"),
                result.get("product_energy"),
                result.get("ts_energy"),
                result.get("barrier_height"),
            )
            continue

        try:
            min_idx_1, min_idx_2 = validate_pair_id(result.get("pair_id"))  # type: ignore[arg-type]
        except SCGOValidationError as e:
            logger.warning("Could not parse pair_id %r: %s", result.get("pair_id"), e)
            continue

        try:
            n_images_i = int(result.get("n_images") or 0)
        except (TypeError, ValueError):
            n_images_i = 0

        connection = {
            "status": "success",
            "pair_id": result["pair_id"],
            "minima_indices": [min_idx_1, min_idx_2],
            "reactant_energy": reactant_energy,
            "product_energy": product_energy,
            "ts_energy": ts_energy,
            "barrier_height": barrier_height,
            "barrier_forward": _finite_float_or_none(result.get("barrier_forward")),
            "barrier_reverse": _finite_float_or_none(result.get("barrier_reverse")),
            "neb_converged": bool(result.get("neb_converged")),
            "n_images": n_images_i,
            "n_imaginary_modes": result.get("n_imaginary_modes"),
            "saddle_verified": bool(result.get("saddle_verified", False)),
            "ts_mechanism": result.get("ts_mechanism"),
        }
        if minima is not None:
            connection["minima_provenance"] = [
                minima_provenance_dict(minima, min_idx_1),
                minima_provenance_dict(minima, min_idx_2),
            ]

        network["ts_connections"].append(connection)

    network["statistics"] = compute_ts_statistics(network["ts_connections"])

    if minima_base_dir is not None:
        network["minima_base_dir"] = minima_base_dir

    # Save network metadata
    network_path = os.path.join(output_dir, "ts_network_metadata.json")
    atomic_write_json(network_path, network)

    n_conn = len(network["ts_connections"])
    stats = network["statistics"]
    if stats.get("min_barrier") is not None:
        logger.info(
            "Wrote %s (%d edges, barriers %.4f-%.4f eV, mean %.4f eV)",
            network_path,
            n_conn,
            stats["min_barrier"],
            stats["max_barrier"],
            stats["avg_barrier"],
        )
    else:
        logger.info("Wrote %s (%d edges, no barrier stats)", network_path, n_conn)

    return network_path
