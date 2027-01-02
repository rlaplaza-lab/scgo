"""AU-compatible parent selection for exact-gas crossover."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.symmetry._frames import (
    validated_linear_axis,
    world_group_ops_and_center,
)
from scgo.symmetry.analyze import (
    _validate_tol,
    resolve_core_bounds,
    try_analyze_positions,
)
from scgo.symmetry.policy import INFINITE_POINT_GROUPS, normalize_point_group
from scgo.symmetry.representatives import (
    _align_infinite_group_cores,
    _match_and_align_finite_au,
    _representative_multiplicities,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.utils.cache import BoundedLRUCache

_CACHE_MISS: Any = object()
_RecordKey = tuple[bytes, bytes, bool, tuple[int, ...]]
_AU_RECORD_CACHE: BoundedLRUCache[tuple[bytes, bytes, str, float], AuRecord | None] = (
    BoundedLRUCache(256)
)
_PAIRED_RMSD_CACHE: BoundedLRUCache[
    tuple[_RecordKey, _RecordKey, str, float], float
] = BoundedLRUCache(4096)


def clear_symmetry_caches() -> None:
    """Clear symmetry AU-record, paired-RMSD, and Wyckoff-chamber LRU caches."""
    from scgo.symmetry.assembly import clear_chamber_info_cache

    _AU_RECORD_CACHE.clear()
    _PAIRED_RMSD_CACHE.clear()
    clear_chamber_info_cache()


def _freeze(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64).copy()
    out.setflags(write=False)
    return out


def _record_cache_key(record: AuRecord) -> _RecordKey:
    return record.cache_key


@dataclass(frozen=True)
class AuRecord:
    """Cached asymmetric-unit (or axial) fingerprint for one population member."""

    positions: np.ndarray
    atomic_numbers: tuple[int, ...]
    representatives: tuple[int, ...] | None
    infinite: bool
    multiplicities: tuple[int, ...] | None = None
    com: np.ndarray | None = None
    ops_world: np.ndarray | None = None
    symmetry_center: np.ndarray | None = None
    cache_key: _RecordKey = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        key: _RecordKey = (
            np.ascontiguousarray(self.positions, dtype=np.float64).tobytes(),
            np.asarray(self.atomic_numbers, dtype=np.int64).tobytes(),
            bool(self.infinite),
            tuple(self.representatives) if self.representatives is not None else (),
        )
        object.__setattr__(self, "cache_key", key)


def au_record(
    atoms: Atoms,
    *,
    point_group: str,
    tol: float,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> AuRecord | None:
    """Analyze ``atoms`` onto ``point_group``; return a matchable AU record."""
    pg = normalize_point_group(point_group)
    if pg is None or pg == "Kh":
        return None
    start, end = resolve_core_bounds(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
    )
    if end <= start:
        return None
    pos = np.ascontiguousarray(atoms.arrays["positions"][start:end], dtype=np.float64)
    if not np.all(np.isfinite(pos)):
        return None
    nums = np.ascontiguousarray(atoms.arrays["numbers"][start:end], dtype=np.int64)
    try:
        tol_f = _validate_tol(tol)
    except SCGOValidationError:
        return None
    cache_key = (pos.tobytes(), nums.tobytes(), pg, tol_f)
    cached = _AU_RECORD_CACHE.get(cache_key, _CACHE_MISS)
    if cached is not _CACHE_MISS:
        return cached
    zs = [int(z) for z in nums]
    if any(z <= 0 for z in zs):
        return None

    record: AuRecord | None = None
    if pg in INFINITE_POINT_GROUPS:
        linear = validated_linear_axis(
            pos, point_group=pg, tol=tol_f, atomic_numbers=zs
        )
        if linear is not None:
            com, _axis = linear
            record = AuRecord(
                positions=_freeze(pos),
                atomic_numbers=tuple(zs),
                representatives=None,
                infinite=True,
                com=_freeze(com),
            )
    else:
        analysis = try_analyze_positions(zs, pos, tol=tol_f, point_group=pg)
        if analysis is None:
            return _AU_RECORD_CACHE.put(cache_key, None)
        try:
            frag = analysis.fragmentation()
        except RuntimeError:
            return _AU_RECORD_CACHE.put(cache_key, None)
        reps = [int(i) for i in frag.representatives]
        if reps:
            com = pos.mean(axis=0)
            mults = _representative_multiplicities(analysis, frag, tol=tol_f)
            ops_world, sym_center = world_group_ops_and_center(analysis, pos)
            record = AuRecord(
                positions=_freeze(pos),
                atomic_numbers=tuple(zs),
                representatives=tuple(reps),
                infinite=False,
                multiplicities=tuple(mults),
                com=_freeze(com),
                ops_world=_freeze(ops_world),
                symmetry_center=_freeze(sym_center),
            )
    return _AU_RECORD_CACHE.put(cache_key, record)


def _matched_coords(
    record_a: AuRecord,
    record_b: AuRecord,
    *,
    point_group: str,
    tol: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    if normalize_point_group(point_group) is None:
        return None
    if record_a.representatives is None or record_b.representatives is None:
        return None
    aligned = _match_and_align_finite_au(
        record_a.positions,
        record_a.atomic_numbers,
        record_a.representatives,
        record_b.positions,
        record_b.atomic_numbers,
        record_b.representatives,
        mults_a=record_a.multiplicities,
        mults_b=record_b.multiplicities,
        ops_a=record_a.ops_world,
        ops_b=record_b.ops_world,
        center_a=record_a.symmetry_center,
        center_b=record_b.symmetry_center,
        tol=tol,
    )
    if aligned is None:
        return None
    reps_a_idx, aligned_b = aligned
    return record_a.positions[reps_a_idx], aligned_b


def _compute_paired_rmsd(
    record_a: AuRecord,
    record_b: AuRecord,
    *,
    pg: str,
    tol_f: float,
) -> float:
    """Compute uncached AU (or axial) RMSD between ``record_a`` and ``record_b``."""
    if record_a.infinite or record_b.infinite:
        if pg not in INFINITE_POINT_GROUPS:
            return float("inf")
        aligned_lin = _align_infinite_group_cores(
            record_a.positions,
            record_a.atomic_numbers,
            record_b.positions,
            record_b.atomic_numbers,
            point_group=pg,
            tol=tol_f,
        )
        if aligned_lin is None:
            return float("inf")
        if aligned_lin.cinfv is not None:
            order_a, order_b, sign = aligned_lin.cinfv
            if not order_a:
                return float("inf")
            sa = (record_a.positions[order_a] - aligned_lin.com_a) @ aligned_lin.axis_a
            sb = sign * (
                (record_b.positions[order_b] - aligned_lin.com_b) @ aligned_lin.axis_b
            )
            diff_1d = sa - sb
            return float(np.sqrt(float(np.dot(diff_1d, diff_1d)) / float(len(sa))))
        if aligned_lin.dinfh is None:
            return float("inf")
        matched_shells, center_matches = aligned_lin.dinfh
        n_total = 2 * len(matched_shells) + len(center_matches)
        if n_total == 0:
            return float("inf")
        sq_sum = sum(2.0 * (pa - pb) ** 2 for _, _, pa, _, _, pb in matched_shells)
        return float(np.sqrt(sq_sum / float(n_total)))

    if record_a.ops_world is None or record_b.ops_world is None:
        return float("inf")
    matched = _matched_coords(record_a, record_b, point_group=pg, tol=tol_f)
    if matched is None:
        return float("inf")
    coords_a, coords_b = matched
    if len(coords_a) == 0:
        return float("inf")
    diff = coords_a - coords_b
    return float(np.sqrt(float(np.sum(diff * diff)) / float(len(coords_a))))


def paired_rmsd(
    record_a: AuRecord,
    record_b: AuRecord,
    *,
    point_group: str,
    tol: float,
) -> float:
    """Symmetry-frame-aligned RMSD of matched AU (or axial) coordinates."""
    pg = normalize_point_group(point_group)
    if pg is None:
        return float("inf")
    try:
        tol_f = _validate_tol(tol)
    except SCGOValidationError:
        return float("inf")
    key_a = _record_cache_key(record_a)
    key_b = _record_cache_key(record_b)
    if key_a > key_b:
        record_a, record_b = record_b, record_a
        key_a, key_b = key_b, key_a
    cache_key = (key_a, key_b, pg, tol_f)
    cached = _PAIRED_RMSD_CACHE.get(cache_key, _CACHE_MISS)
    if cached is not _CACHE_MISS:
        return cached
    val = _compute_paired_rmsd(record_a, record_b, pg=pg, tol_f=tol_f)
    return _PAIRED_RMSD_CACHE.put(cache_key, val)


def select_symmetric_parent_pair(
    population: Any,
    rng: Generator,
    *,
    point_group: str,
    tol: float,
    rmsd_max: float,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
) -> tuple[Atoms, Atoms] | None:
    """Fitness-weighted AU-compatible parents; ignores pairing history.

    Prefers pairs with AU RMSD above ``rmsd_max`` (diversity floor); if none
    qualify, falls back to any AU-compatible scored pair.
    """
    if len(population.pop) < 2:
        population.update(_write_log=False, _from_selection=True)
    if len(population.pop) < 2:
        return None

    records: list[AuRecord | None] = [
        au_record(
            member,
            point_group=point_group,
            tol=tol,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        for member in population.pop
    ]
    scored: list[tuple[int, int, float]] = []
    for i, rec_i in enumerate(records):
        if rec_i is None:
            continue
        for j in range(i + 1, len(records)):
            rec_j = records[j]
            if rec_j is None:
                continue
            rmsd = paired_rmsd(rec_i, rec_j, point_group=point_group, tol=tol)
            if np.isfinite(rmsd):
                scored.append((i, j, rmsd))
    if not scored:
        return None

    diverse = [entry for entry in scored if entry[2] > float(rmsd_max)]
    pool = diverse if diverse else scored
    raw_fitness = np.asarray(
        population.get_fitness(range(len(population.pop)), with_history=False),
        dtype=float,
    )
    fitness = np.clip(
        np.nan_to_num(raw_fitness, nan=0.0, posinf=0.0, neginf=0.0),
        0.0,
        None,
    )
    weights = np.asarray(
        [float(fitness[i]) * float(fitness[j]) for i, j, _rmsd in pool],
        dtype=float,
    )
    total = float(weights.sum())
    choice = (
        int(rng.integers(0, len(pool)))
        if (not np.isfinite(total) or total <= 0.0)
        else int(rng.choice(len(pool), p=weights / total))
    )
    i, j, _rmsd = pool[choice]
    return population.pop[i].copy(), population.pop[j].copy()
