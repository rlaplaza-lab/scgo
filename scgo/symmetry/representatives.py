"""Operate on asymmetric-unit representatives and reconstruct the core."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    ClusterSymmetry,
    _atomic_numbers_from_atoms,
    analyze_cluster_symmetry,
    molsymm_analysis_for_core,
    resolve_core_bounds,
)
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import normalize_point_group
from scgo.system_types.composition import AdsorbateDefinition


def _select_point_group_on_analysis(analysis: Any, point_group: str | None) -> None:
    """Narrow ``analysis`` to ``point_group`` when it is a proper subgroup."""
    req = normalize_point_group(point_group)
    if req is None:
        return
    detected = normalize_point_group(str(analysis.point_group))
    if req == detected:
        return
    subgroups = [normalize_point_group(s) or s for s in analysis.subgroups]
    if req not in subgroups:
        raise SCGOValidationError(
            f"Cannot select point group {req!r} on detected "
            f"{analysis.point_group!r} (subgroups={list(analysis.subgroups)})."
        )
    analysis.select_subgroup(req)


_INFINITE_POINT_GROUPS = frozenset({"Cinfv", "Dinfh", "Kh"})
# Mid blend first, then parent-leaning extremes (no random resampling).
_BLEND_WEIGHTS = (0.5, 0.35, 0.65)


def _principal_axis(positions: np.ndarray) -> np.ndarray | None:
    """Return the unit principal axis of ``positions``, or ``None`` if undefined."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.shape[0] < 2:
        return None
    centered = pos - pos.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    axis = np.asarray(vt[0], dtype=np.float64)
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-12:
        return None
    return axis / nrm


def _dinfh_inversion_pairs(
    positions: np.ndarray,
    atomic_numbers: Sequence[int] | None,
    *,
    tol: float,
) -> list[tuple[int, int]] | None:
    """Return inversion-through-COM pairs for ``Dinfh``, matched by element.

    Near-miss partners within ``tol`` are accepted. Returns ``None`` when any
    off-center atom lacks an opposite partner of the same atomic number.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    zs: list[int] | None = None
    if atomic_numbers is not None:
        zs = [int(z) for z in atomic_numbers]
        if len(zs) != n:
            return None
    com = pos.mean(axis=0)
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    pair_tol = max(float(tol), 1e-3)
    for i in range(n):
        if i in used:
            continue
        ri = pos[i] - com
        if float(np.linalg.norm(ri)) < 1e-8:
            used.add(i)
            continue
        target = 2.0 * com - pos[i]
        best_j: int | None = None
        best_d = float("inf")
        for j in range(n):
            if j == i or j in used:
                continue
            if zs is not None and zs[j] != zs[i]:
                continue
            d = float(np.linalg.norm(pos[j] - target))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is None or best_d > pair_tol:
            return None
        pairs.append((i, best_j))
        used.add(i)
        used.add(best_j)
    return pairs


def _signed_step(rng: Generator, strength: float, *, min_frac: float = 0.5) -> float:
    """Signed step with magnitude in ``[min_frac, 1] * |strength|`` (no near-zeros)."""
    s = abs(float(strength))
    if s < 1e-12:
        return 0.0
    lo = max(0.0, float(min_frac)) * s
    mag = float(rng.uniform(lo, s)) if lo < s else s
    return mag if rng.random() < 0.5 else -mag


def _symmetrize_blended_child(
    child: Atoms,
    *,
    point_group: str,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
    tol: float,
    rmsd_max: float | None,
) -> Atoms | None:
    """Project a blended child onto ``point_group``, or ``None`` if snap fails."""
    try:
        rewritten, _rms, _sym = symmetrize_cluster_core(
            child,
            point_group=point_group,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
            target_point_group=point_group,
            update_tags=True,
        )
    except SCGOValidationError:
        return None
    return rewritten


def _displace_infinite_group_core(
    positions: np.ndarray,
    point_group: str,
    rng: Generator,
    *,
    strength: float,
    move_frac: float = 1.0,
    atomic_numbers: Sequence[int] | None = None,
    tol: float = 1e-3,
) -> np.ndarray | None:
    """Axial-only displace for ``Cinfv`` / ``Dinfh``; ``Kh`` and singles return None."""
    pg = normalize_point_group(point_group)
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    if pg is None or pg == "Kh" or n <= 1:
        return None
    axis = _principal_axis(pos)
    if axis is None:
        return None
    out = pos.copy()
    if pg == "Cinfv":
        n_move = max(1, int(round(n * float(move_frac))))
        idxs = list(rng.choice(n, size=min(n_move, n), replace=False))
        for i in idxs:
            out[i] = out[i] + _signed_step(rng, strength) * axis
        return out
    if pg == "Dinfh":
        com = out.mean(axis=0)
        pairs = _dinfh_inversion_pairs(out, atomic_numbers, tol=tol)
        if pairs is None or not pairs:
            return None
        n_move = max(1, int(round(len(pairs) * float(move_frac))))
        n_move = min(n_move, len(pairs))
        chosen = list(rng.choice(len(pairs), size=n_move, replace=False))
        for pair_i in chosen:
            i, j = pairs[int(pair_i)]
            s = _signed_step(rng, strength)
            pi = float(np.dot(out[i] - com, axis))
            pj = float(np.dot(out[j] - com, axis))
            si = 1.0 if abs(pi) < 1e-12 else float(np.sign(pi))
            sj = -1.0 if abs(pj) < 1e-12 else float(np.sign(pj))
            out[i] = com + (pi + s * si) * axis
            out[j] = com + (pj + s * sj) * axis
        return out
    return None


def _displace_along_free_axes(
    positions: np.ndarray,
    free_axes: Sequence[Sequence[Sequence[float]]],
    rng: Generator,
    *,
    strength: float,
    move_frac: float = 1.0,
) -> np.ndarray:
    """Displace selected sites only along listed free axes (input frame)."""
    out = np.asarray(positions, dtype=np.float64).copy()
    n = len(out)
    if n == 0:
        return out
    movable = [
        i
        for i in range(n)
        if i < len(free_axes)
        and free_axes[i]
        and any(
            float(np.linalg.norm(np.asarray(ax, dtype=np.float64))) > 1e-12
            for ax in free_axes[i]
        )
    ]
    if not movable:
        return out
    n_move = max(1, int(round(len(movable) * float(move_frac))))
    n_move = min(n_move, len(movable))
    idxs = list(rng.choice(movable, size=n_move, replace=False))
    for i in idxs:
        for axis in free_axes[i]:
            vec = np.asarray(axis, dtype=np.float64)
            nrm = float(np.linalg.norm(vec))
            if nrm < 1e-12:
                continue
            out[i] = out[i] + _signed_step(rng, strength) * (vec / nrm)
    return out


def _write_core_positions(
    atoms: Atoms,
    core_start: int,
    core_end: int,
    positions: np.ndarray,
) -> Atoms:
    """Return a copy of ``atoms`` with core positions replaced (ignores constraints)."""
    out = atoms.copy()
    pos = out.get_positions()
    n_core = core_end - core_start
    xyz = np.asarray(positions, dtype=np.float64)
    if xyz.shape != (n_core, 3):
        raise SCGOValidationError(
            f"Core positions shape {xyz.shape} != expected ({n_core}, 3)."
        )
    pos[core_start:core_end] = xyz
    out.set_positions(pos, apply_constraint=False)
    return out


def mutate_core_representatives(
    atoms: Atoms,
    mutate_fn: Callable[[Atoms], Atoms | None],
    *,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    point_group: str | None = None,
) -> Atoms | None:
    """Extract representative atoms, run ``mutate_fn``, then reconstruct.

    ``mutate_fn`` receives a temporary ``Atoms`` containing only the
    representative sites (same order as ``fragmentation().representatives``)
    and must return mutated representatives or ``None``. When free axes are
    available they are attached as ``rep_atoms.info["symmetry_free_axes"]``.
    """
    analysis, start, end = molsymm_analysis_for_core(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
        tol=tol,
    )
    _select_point_group_on_analysis(analysis, point_group)
    target_pg = normalize_point_group(point_group)
    detected_pg = normalize_point_group(str(analysis.point_group)) or str(
        analysis.point_group
    )

    # Infinite / trivial groups cannot use molsymm fragmentation. With a target,
    # never fall through to an unconstrained 3D rattle (axial moves go through
    # displace_core_representatives_along_free_axes). Without a target, keep the
    # historical full-core mutate_fn path for C1 / order <= 1 only.
    if (
        int(analysis.order) <= 1
        or detected_pg in _INFINITE_POINT_GROUPS
        or detected_pg == "C1"
    ):
        if target_pg is not None and target_pg != "C1":
            return None
        core = atoms[start:end].copy()
        mutated = mutate_fn(core)
        if mutated is None:
            return None
        return _write_core_positions(atoms, start, end, mutated.get_positions())

    try:
        frag = analysis.fragmentation()
    except RuntimeError:
        return None

    core_pos = atoms.get_positions()[start:end]
    rep_idx = [int(i) for i in frag.representatives]
    rep_atoms = atoms[start:end][rep_idx].copy()
    rep_atoms.info["symmetry_free_axes"] = list(frag.free_axes)
    mutated_reps = mutate_fn(rep_atoms)
    if mutated_reps is None:
        return None
    if len(mutated_reps) != len(rep_idx):
        raise SCGOValidationError(
            "Representative mutation changed atom count "
            f"({len(mutated_reps)} != {len(rep_idx)})."
        )
    try:
        full = np.asarray(
            frag.reconstruct(mutated_reps.get_positions()), dtype=np.float64
        )
    except RuntimeError as exc:
        raise SCGOValidationError(f"Symmetry reconstruct failed: {exc}") from exc
    if full.shape[0] != core_pos.shape[0]:
        raise SCGOValidationError(
            f"Reconstructed core size {full.shape[0]} != {core_pos.shape[0]}."
        )
    return _write_core_positions(atoms, start, end, full)


def displace_core_representatives_along_free_axes(
    atoms: Atoms,
    rng: Generator,
    *,
    strength: float,
    move_frac: float = 1.0,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    point_group: str | None = None,
) -> Atoms | None:
    """Kick asymmetric-unit sites only along ``fragmentation().free_axes``.

    For ``Cinfv`` / ``Dinfh`` targets, displace only along the molecular axis.
    ``Kh`` and single-atom cores return ``None`` (no meaningful move).
    """
    target_pg = normalize_point_group(point_group)
    if target_pg in _INFINITE_POINT_GROUPS:
        start, end = resolve_core_bounds(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        core = atoms[start:end]
        core_pos = np.asarray(core.get_positions(), dtype=np.float64)
        new_pos = _displace_infinite_group_core(
            core_pos,
            target_pg,
            rng,
            strength=float(strength),
            move_frac=float(move_frac),
            atomic_numbers=_atomic_numbers_from_atoms(core),
            tol=float(tol),
        )
        if new_pos is None or np.allclose(new_pos, core_pos):
            return None
        return _write_core_positions(atoms, start, end, new_pos)

    def _mutate(rep_atoms: Atoms) -> Atoms | None:
        axes = rep_atoms.info.get("symmetry_free_axes")
        if axes is None:
            # Unconstrained path only when no target group was requested.
            pos = np.asarray(rep_atoms.get_positions(), dtype=np.float64).copy()
            n = len(pos)
            if n == 0:
                return rep_atoms
            n_move = max(1, int(round(n * float(move_frac))))
            idxs = list(rng.choice(n, size=min(n_move, n), replace=False))
            pos[idxs] += rng.uniform(-strength, strength, size=(len(idxs), 3))
            out = rep_atoms.copy()
            out.set_positions(pos)
            return out
        new_pos = _displace_along_free_axes(
            rep_atoms.get_positions(),
            axes,
            rng,
            strength=float(strength),
            move_frac=float(move_frac),
        )
        if np.allclose(new_pos, rep_atoms.get_positions()):
            return None
        out = rep_atoms.copy()
        out.set_positions(new_pos)
        return out

    try:
        return mutate_core_representatives(
            atoms,
            _mutate,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            point_group=point_group,
        )
    except SCGOValidationError:
        return None


def _match_reps_by_element_and_shell(
    pos_a: np.ndarray,
    zs_a: Sequence[int],
    reps_a: Sequence[int],
    pos_b: np.ndarray,
    zs_b: Sequence[int],
    reps_b: Sequence[int],
) -> list[int] | None:
    """Permute ``reps_b`` to match ``reps_a`` by Z then distance-to-COM.

    Returns the reordered ``reps_b`` indices, or ``None`` when the multisets
    of (Z, shell radius) cannot be paired one-to-one.
    """
    if len(reps_a) != len(reps_b) or len(reps_a) == 0:
        return None
    com_a = pos_a.mean(axis=0)
    com_b = pos_b.mean(axis=0)
    shells_a = [
        (int(zs_a[i]), float(np.linalg.norm(pos_a[i] - com_a)), int(i)) for i in reps_a
    ]
    shells_b = [
        (int(zs_b[i]), float(np.linalg.norm(pos_b[i] - com_b)), int(i)) for i in reps_b
    ]
    used = [False] * len(shells_b)
    matched: list[int] = []
    for za, ra, _ia in shells_a:
        best_k: int | None = None
        best_d = float("inf")
        for k, (zb, rb, _ib) in enumerate(shells_b):
            if used[k] or zb != za:
                continue
            d = abs(rb - ra)
            if d < best_d:
                best_d = d
                best_k = k
        if best_k is None:
            return None
        used[best_k] = True
        matched.append(shells_b[best_k][2])
    return matched


def _first_geometry_ok_blend(
    rng: Generator,
    build_at_weight: Callable[[float], Atoms | None],
    *,
    start: int,
    end: int,
) -> tuple[Atoms | None, int]:
    """Try shuffled blend weights; return the first geometry-ok child and trial count."""
    weights = list(_BLEND_WEIGHTS)
    rng.shuffle(weights)
    tried = 0
    for weight in weights:
        tried += 1
        child = build_at_weight(weight)
        if child is not None and child_geometry_ok(child, start=start, end=end):
            return child, tried
    return None, tried


def _cinfv_axial_orders(
    pos_a: np.ndarray,
    zs_a: Sequence[int],
    pos_b: np.ndarray,
    zs_b: Sequence[int],
    *,
    axis: np.ndarray,
    com_a: np.ndarray,
    com_b: np.ndarray,
) -> tuple[list[int], list[int]] | None:
    """Element + |axial| sort orders for Cinfv, or ``None`` if Z sequences differ."""
    order_a = sorted(
        range(len(pos_a)),
        key=lambda i: (zs_a[i], abs(float(np.dot(pos_a[i] - com_a, axis)))),
    )
    order_b = sorted(
        range(len(pos_b)),
        key=lambda i: (zs_b[i], abs(float(np.dot(pos_b[i] - com_b, axis)))),
    )
    if [zs_a[i] for i in order_a] != [zs_b[i] for i in order_b]:
        return None
    return order_a, order_b


def _dinfh_shell_matches(
    pos_a: np.ndarray,
    zs_a: Sequence[int],
    pos_b: np.ndarray,
    zs_b: Sequence[int],
    *,
    axis: np.ndarray,
    com_a: np.ndarray,
    com_b: np.ndarray,
    tol: float,
) -> list[tuple[int, int, float, int, int | None, float]] | None:
    """Dinfh shell matches: ``(i_a, j_a, pa, k_b, partner_b, pb)``."""
    pairs = _dinfh_inversion_pairs(pos_a, zs_a, tol=tol)
    if pairs is None:
        return None
    shell_a: list[tuple[int, float, int, int]] = []
    for i, j in pairs:
        zi = int(zs_a[i])
        pa = abs(float(np.dot(pos_a[i] - com_a, axis)))
        shell_a.append((zi, pa, i, j))
    shell_a.sort(key=lambda t: (t[0], t[1]))
    used_b: set[int] = set()
    matched: list[tuple[int, int, float, int, int | None, float]] = []
    for zi, pa, i, j in shell_a:
        best_k: int | None = None
        best_pb = 0.0
        best_d = float("inf")
        for k in range(len(pos_b)):
            if k in used_b or int(zs_b[k]) != zi:
                continue
            pb_k = abs(float(np.dot(pos_b[k] - com_b, axis)))
            d = abs(pb_k - pa)
            if d < best_d:
                best_d = d
                best_pb = pb_k
                best_k = k
        if best_k is None:
            return None
        used_b.add(best_k)
        partner_b: int | None = None
        for k2 in range(len(pos_b)):
            if k2 == best_k or k2 in used_b or int(zs_b[k2]) != zi:
                continue
            pb2 = abs(float(np.dot(pos_b[k2] - com_b, axis)))
            if abs(pb2 - best_pb) < max(tol, 1e-8):
                used_b.add(k2)
                partner_b = k2
                break
        matched.append((i, j, pa, best_k, partner_b, best_pb))
    return matched


def _match_infinite_group_cores(
    pos_a: np.ndarray,
    zs_a: Sequence[int],
    pos_b: np.ndarray,
    zs_b: Sequence[int],
    *,
    point_group: str,
    tol: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ordered core coords of A and matched coords of B, or ``None``."""
    pg = normalize_point_group(point_group)
    if pg not in {"Cinfv", "Dinfh"}:
        return None
    if len(pos_a) != len(pos_b) or len(pos_a) == 0 or list(zs_a) != list(zs_b):
        return None
    axis = _principal_axis(pos_a)
    if axis is None:
        return None
    com_a = pos_a.mean(axis=0)
    com_b = pos_b.mean(axis=0)

    if pg == "Cinfv":
        orders = _cinfv_axial_orders(
            pos_a, zs_a, pos_b, zs_b, axis=axis, com_a=com_a, com_b=com_b
        )
        if orders is None:
            return None
        order_a, order_b = orders
        coords_a = pos_a[order_a].copy()
        coords_b = pos_b[order_b].copy()
        for k, (ia, ib) in enumerate(zip(order_a, order_b, strict=True)):
            pa = float(np.dot(pos_a[ia] - com_a, axis))
            pb = float(np.dot(pos_b[ib] - com_b, axis))
            if abs(pa) > 1e-12 and abs(pb) > 1e-12 and pa * pb < 0:
                coords_b[k] = com_b - (pos_b[ib] - com_b)
        return coords_a, coords_b

    matched = _dinfh_shell_matches(
        pos_a, zs_a, pos_b, zs_b, axis=axis, com_a=com_a, com_b=com_b, tol=tol
    )
    if not matched:
        return None
    coords_a_rows: list[np.ndarray] = []
    coords_b_rows: list[np.ndarray] = []
    for i, j, _pa, best_k, partner_b, _pb in matched:
        coords_a_rows.append(pos_a[i].copy())
        coords_a_rows.append(pos_a[j].copy())
        coords_b_rows.append(pos_b[best_k].copy())
        if partner_b is None:
            coords_b_rows.append(com_b - (pos_b[best_k] - com_b))
        else:
            coords_b_rows.append(pos_b[partner_b].copy())
    return np.asarray(coords_a_rows, dtype=np.float64), np.asarray(
        coords_b_rows, dtype=np.float64
    )


def _blend_infinite_group_cores(
    parent_a: Atoms,
    parent_b: Atoms,
    rng: Generator,
    *,
    point_group: str,
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
    tol: float,
    rmsd_max: float | None,
    n_slab: int,
    n_core: int | None,
    adsorbate_definition: AdsorbateDefinition | None,
) -> tuple[Atoms | None, int]:
    """Interpolate axial coordinates for ``Cinfv`` / ``Dinfh`` parents."""
    pg = normalize_point_group(point_group)
    if pg not in {"Cinfv", "Dinfh"}:
        return None, 0
    core_a = parent_a[start_a:end_a]
    core_b = parent_b[start_b:end_b]
    zs_a = _atomic_numbers_from_atoms(core_a)
    zs_b = _atomic_numbers_from_atoms(core_b)
    pos_a = np.asarray(core_a.get_positions(), dtype=np.float64)
    pos_b = np.asarray(core_b.get_positions(), dtype=np.float64)
    axis = _principal_axis(pos_a)
    if axis is None or list(zs_a) != list(zs_b) or len(pos_a) != len(pos_b):
        return None, 0
    com_a = pos_a.mean(axis=0)
    com_b = pos_b.mean(axis=0)

    if pg == "Cinfv":
        orders = _cinfv_axial_orders(
            pos_a, zs_a, pos_b, zs_b, axis=axis, com_a=com_a, com_b=com_b
        )
        if orders is None:
            return None, 0
        order_a, order_b = orders

        def _build_cinfv(weight: float) -> Atoms | None:
            out = pos_a.copy()
            for ia, ib in zip(order_a, order_b, strict=True):
                pa = float(np.dot(pos_a[ia] - com_a, axis))
                pb = float(np.dot(pos_b[ib] - com_b, axis))
                if abs(pa) > 1e-12 and abs(pb) > 1e-12 and pa * pb < 0:
                    pb = -pb
                p = (1.0 - weight) * pa + weight * pb
                out[ia] = com_a + p * axis
            return _symmetrize_blended_child(
                _write_core_positions(parent_a, start_a, end_a, out),
                point_group=pg,
                n_slab=n_slab,
                n_core=n_core,
                adsorbate_definition=adsorbate_definition,
                tol=tol,
                rmsd_max=rmsd_max,
            )

        return _first_geometry_ok_blend(rng, _build_cinfv, start=start_a, end=end_a)

    matched = _dinfh_shell_matches(
        pos_a, zs_a, pos_b, zs_b, axis=axis, com_a=com_a, com_b=com_b, tol=tol
    )
    if not matched:
        return None, 0

    def _build_dinfh(weight: float) -> Atoms | None:
        out = pos_a.copy()
        for i, j, pa, _k, _partner, pb in matched:
            p = (1.0 - weight) * pa + weight * pb
            si = float(np.sign(np.dot(pos_a[i] - com_a, axis)))
            sj = float(np.sign(np.dot(pos_a[j] - com_a, axis)))
            if abs(si) < 1e-12:
                si = 1.0
            if abs(sj) < 1e-12:
                sj = -1.0
            out[i] = com_a + si * p * axis
            out[j] = com_a + sj * p * axis
        return _symmetrize_blended_child(
            _write_core_positions(parent_a, start_a, end_a, out),
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
        )

    return _first_geometry_ok_blend(rng, _build_dinfh, start=start_a, end=end_a)


def blend_core_representatives(
    parent_a: Atoms,
    parent_b: Atoms,
    rng: Generator,
    *,
    point_group: str,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    rmsd_max: float | None = 0.05,
) -> tuple[Atoms | None, int]:
    """Blend Kabsch-aligned representative coordinates from two parents.

    Representatives are matched by atomic number and distance-to-center before
    mixing. Snaps that exceed ``rmsd_max`` are rejected. Infinite groups use
    axial interpolation instead of fragmentation. Returns ``(child, n_tried)``.
    """
    pg = normalize_point_group(point_group)
    if pg is None:
        return None, 0

    if pg in _INFINITE_POINT_GROUPS:
        if pg == "Kh":
            return None, 0
        start_a, end_a = resolve_core_bounds(
            parent_a,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        start_b, end_b = resolve_core_bounds(
            parent_b,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )
        return _blend_infinite_group_cores(
            parent_a,
            parent_b,
            rng,
            point_group=pg,
            start_a=start_a,
            end_a=end_a,
            start_b=start_b,
            end_b=end_b,
            tol=tol,
            rmsd_max=rmsd_max,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
        )

    try:
        analysis_a, start_a, end_a = molsymm_analysis_for_core(
            parent_a,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
        )
        analysis_b, start_b, end_b = molsymm_analysis_for_core(
            parent_b,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
        )
        _select_point_group_on_analysis(analysis_a, pg)
        _select_point_group_on_analysis(analysis_b, pg)
        frag_a = analysis_a.fragmentation()
        frag_b = analysis_b.fragmentation()
    except (RuntimeError, SCGOValidationError):
        return None, 0

    reps_a = [int(i) for i in frag_a.representatives]
    reps_b = [int(i) for i in frag_b.representatives]
    if len(reps_a) == 0 or len(reps_a) != len(reps_b):
        return None, 0

    pos_a = np.asarray(parent_a.get_positions()[start_a:end_a], dtype=np.float64)
    pos_b = np.asarray(parent_b.get_positions()[start_b:end_b], dtype=np.float64)
    zs_a = _atomic_numbers_from_atoms(parent_a[start_a:end_a])
    zs_b = _atomic_numbers_from_atoms(parent_b[start_b:end_b])
    matched_b = _match_reps_by_element_and_shell(
        pos_a, zs_a, reps_a, pos_b, zs_b, reps_b
    )
    if matched_b is None:
        return None, 0

    pos_b_aligned = _kabsch_align(pos_b, pos_a)

    def _build_finite(weight: float) -> Atoms | None:
        blended = (1.0 - weight) * pos_a[reps_a] + weight * pos_b_aligned[matched_b]
        try:
            full = np.asarray(frag_a.reconstruct(blended), dtype=np.float64)
        except RuntimeError:
            return None
        return _symmetrize_blended_child(
            _write_core_positions(parent_a, start_a, end_a, full),
            point_group=pg,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
            rmsd_max=rmsd_max,
        )

    return _first_geometry_ok_blend(rng, _build_finite, start=start_a, end=end_a)


def _kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rigidly align ``mobile`` onto ``target`` (centroids + rotation)."""
    a = np.asarray(mobile, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        return a
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    a0 = a - ca
    b0 = b - cb
    corr = a0.T @ b0
    u, _s, vt = np.linalg.svd(corr)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1
        rot = vt.T @ u.T
    return (a0 @ rot.T) + cb


def symmetrize_cluster_core(
    atoms: Atoms,
    *,
    point_group: str | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = 1e-3,
    rmsd_max: float | None = None,
    target_point_group: str | None = None,
    update_tags: bool = True,
) -> tuple[Atoms, float, ClusterSymmetry]:
    """Project the core onto ``point_group`` (or detected group) and return RMS.

    Raises:
        SCGOValidationError: If symmetrize fails or RMS exceeds ``rmsd_max``.
    """
    start, end = resolve_core_bounds(
        atoms,
        n_slab=n_slab,
        n_core=n_core,
        adsorbate_definition=adsorbate_definition,
    )
    core = atoms[start:end]
    if len(core) == 0:
        sym = analyze_cluster_symmetry(
            atoms,
            n_slab=n_slab,
            n_core=n_core,
            adsorbate_definition=adsorbate_definition,
            tol=tol,
        )
        return atoms.copy(), 0.0, sym

    zs = _atomic_numbers_from_atoms(core)
    pos = np.asarray(core.get_positions(), dtype=np.float64)
    pg = normalize_point_group(point_group)
    try:
        analysis = molsymm.analyze(zs, pos, primary=float(tol))
    except RuntimeError as exc:
        raise SCGOValidationError(
            f"Point-group analysis failed during symmetrize: {exc}"
        ) from exc
    _select_point_group_on_analysis(analysis, pg)
    try:
        rms, xyz = analysis.symmetrize()
    except RuntimeError as exc:
        raise SCGOValidationError(f"Symmetrize failed: {exc}") from exc
    rms_f = float(rms)
    xyz_arr = np.asarray(xyz, dtype=np.float64)

    if rmsd_max is not None and rms_f > float(rmsd_max):
        raise SCGOValidationError(
            f"Symmetrize RMS {rms_f:.4g} Å exceeds symmetry_rmsd_max={rmsd_max}."
        )

    result = _write_core_positions(atoms, start, end, xyz_arr)
    sym = analyze_cluster_symmetry(
        result,
        n_slab=n_slab,
        n_core=n_core if n_core is not None else (end - start),
        adsorbate_definition=adsorbate_definition,
        tol=tol,
    )
    if update_tags:
        apply_symmetry_tags(
            result,
            sym,
            target_point_group=target_point_group or point_group,
            broken=False,
        )
    return result, rms_f, sym
