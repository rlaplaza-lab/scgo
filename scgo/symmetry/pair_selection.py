"""AU-compatible parent selection for exact-gas crossover."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    _atomic_numbers_from_atoms,
    _select_point_group_on_analysis,
    molsymm_analysis_for_core,
    resolve_core_bounds,
)
from scgo.symmetry.policy import INFINITE_POINT_GROUPS, normalize_point_group
from scgo.symmetry.representatives import (
    _align_matched_reps,
    _kabsch_align_about_origin,
    _match_infinite_group_cores,
    _match_reps_by_element_and_shell,
    _representative_multiplicities,
    _world_group_ops_and_center,
    validated_linear_axis,
)
from scgo.system_types.composition import AdsorbateDefinition


@dataclass(frozen=True)
class AuRecord:
    """Cached asymmetric-unit (or axial) fingerprint for one population member."""

    positions: np.ndarray
    atomic_numbers: list[int]
    representatives: list[int] | None
    infinite: bool
    multiplicities: list[int] | None = None
    shell_radii: np.ndarray | None = None
    com: np.ndarray | None = None
    ops_world: np.ndarray | None = None
    symmetry_center: np.ndarray | None = None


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
    if pg in INFINITE_POINT_GROUPS:
        start, end = resolve_core_bounds(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        core = atoms[start:end]
        if len(core) == 0:
            return None
        pos = np.asarray(core.get_positions(), dtype=np.float64)
        zs = _atomic_numbers_from_atoms(core)
        linear = validated_linear_axis(pos, point_group=pg, tol=tol, atomic_numbers=zs)
        if linear is None:
            return None
        com, _axis = linear
        return AuRecord(
            positions=pos,
            atomic_numbers=zs,
            representatives=None,
            infinite=True,
            com=com,
        )
    try:
        analysis, start, end = molsymm_analysis_for_core(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
        )
        _select_point_group_on_analysis(analysis, pg)
        frag = analysis.fragmentation()
    except (RuntimeError, SCGOValidationError):
        return None
    reps = [int(i) for i in frag.representatives]
    if not reps:
        return None
    core = atoms[start:end]
    pos = np.asarray(core.get_positions(), dtype=np.float64)
    com = pos.mean(axis=0)
    shell_radii = np.linalg.norm(pos[reps] - com, axis=1)
    mults = _representative_multiplicities(analysis, frag, tol=tol)
    ops_world, sym_center = _world_group_ops_and_center(analysis, pos)
    return AuRecord(
        positions=pos,
        atomic_numbers=_atomic_numbers_from_atoms(core),
        representatives=reps,
        infinite=False,
        multiplicities=mults,
        shell_radii=shell_radii,
        com=com,
        ops_world=ops_world,
        symmetry_center=sym_center,
    )


def _matched_coords(
    record_a: AuRecord,
    record_b: AuRecord,
    *,
    point_group: str,
    tol: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    pg = normalize_point_group(point_group)
    if pg is None:
        return None
    if record_a.infinite or record_b.infinite:
        if pg not in {"Cinfv", "Dinfh"}:
            return None
        return _match_infinite_group_cores(
            record_a.positions,
            record_a.atomic_numbers,
            record_b.positions,
            record_b.atomic_numbers,
            point_group=pg,
            tol=tol,
        )
    reps_a = record_a.representatives
    reps_b = record_b.representatives
    if reps_a is None or reps_b is None or len(reps_a) != len(reps_b):
        return None
    mults_a = (
        record_a.multiplicities
        if record_a.multiplicities is not None
        and len(record_a.multiplicities) == len(reps_a)
        else None
    )
    mults_b = (
        record_b.multiplicities
        if record_b.multiplicities is not None
        and len(record_b.multiplicities) == len(reps_b)
        else None
    )
    radii_a = (
        record_a.shell_radii
        if record_a.shell_radii is not None and len(record_a.shell_radii) == len(reps_a)
        else None
    )
    radii_b = (
        record_b.shell_radii
        if record_b.shell_radii is not None and len(record_b.shell_radii) == len(reps_b)
        else None
    )
    matched_b = _match_reps_by_element_and_shell(
        record_a.positions,
        record_a.atomic_numbers,
        reps_a,
        record_b.positions,
        record_b.atomic_numbers,
        reps_b,
        mults_a=mults_a,
        mults_b=mults_b,
        radii_a=radii_a,
        radii_b=radii_b,
    )
    if matched_b is None:
        return None
    if record_a.ops_world is not None and record_b.ops_world is not None:
        aligned_b = _align_matched_reps(
            record_b.positions,
            matched_b,
            record_a.positions,
            reps_a,
            ops_a=record_a.ops_world,
            ops_b=record_b.ops_world,
            center_a=record_a.symmetry_center,
            center_b=record_b.symmetry_center,
            zs_a=record_a.atomic_numbers,
            mults_a=mults_a,
            zs_b=record_b.atomic_numbers,
        )
        return record_a.positions[reps_a], aligned_b
    return record_a.positions[reps_a], record_b.positions[matched_b]


def paired_rmsd(
    record_a: AuRecord,
    record_b: AuRecord,
    *,
    point_group: str,
    tol: float,
) -> float:
    """Symmetry-frame-aligned RMSD of matched AU (or axial) coordinates."""
    matched = _matched_coords(record_a, record_b, point_group=point_group, tol=tol)
    if matched is None:
        return float("inf")
    coords_a, coords_b = matched
    if len(coords_a) == 0:
        return 0.0
    if (
        not (record_a.infinite or record_b.infinite)
        and record_a.ops_world is not None
        and record_b.ops_world is not None
    ):
        diff = coords_a - coords_b
        return float(np.sqrt(float(np.sum(diff * diff)) / float(len(coords_a))))
    com_a = (
        record_a.com if record_a.com is not None else record_a.positions.mean(axis=0)
    )
    com_b = (
        record_b.com if record_b.com is not None else record_b.positions.mean(axis=0)
    )
    a0 = coords_a - com_a
    b0 = coords_b - com_b
    if len(a0) == 1:
        return float(abs(float(np.linalg.norm(a0[0])) - float(np.linalg.norm(b0[0]))))
    aligned_b0 = _kabsch_align_about_origin(b0, a0)
    diff = a0 - aligned_b0
    return float(np.sqrt(float(np.sum(diff * diff)) / float(len(a0))))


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
        population.update()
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
        population.__get_fitness__(range(len(population.pop)), with_history=False),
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
