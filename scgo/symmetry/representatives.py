"""Operate on asymmetric-unit representatives and reconstruct the core."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    ClusterSymmetry,
    _atomic_numbers_from_atoms,
    _prepare_molsymm_positions,
    _validate_tol,
    analyze_cluster_symmetry,
    molsymm_analysis_for_core,
    resolve_core_bounds,
)
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    _INFINITE_POINT_GROUPS,
    contains_required_point_group,
    normalize_point_group,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.utils.geometry_math import kabsch_rotation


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


# Mid blend first, then parent-leaning extremes (no random resampling).
_BLEND_WEIGHTS = (0.5, 0.35, 0.65)
_LOOSENED_TOL_CAP = 0.5


def _principal_axis(positions: np.ndarray) -> np.ndarray | None:
    """Return the unit principal axis of ``positions``, or ``None`` if undefined."""
    pos = np.asarray(positions, dtype=np.float64)
    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or pos.shape[0] < 2
        or not np.all(np.isfinite(pos))
    ):
        return None
    centered = pos - pos.mean(axis=0)
    try:
        _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s.size == 0 or float(s[0]) < 1e-12:
        return None
    axis = np.asarray(vt[0], dtype=np.float64)
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-12:
        return None
    return axis / nrm


def _representative_multiplicities(analysis: Any, frag: Any) -> list[int]:
    """Return orbit multiplicity (number of core atoms) per AU representative."""
    reps = [int(i) for i in frag.representatives]
    if not reps:
        return []
    fxyz = np.asarray(analysis.frame_xyz, dtype=np.float64)
    ops = np.asarray(analysis.operations, dtype=np.float64)
    zs = np.asarray(analysis.atomic_numbers, dtype=np.int64)
    if fxyz.ndim != 2 or ops.ndim != 3 or len(ops) == 0 or len(zs) != len(fxyz):
        return [1] * len(reps)
    mults: list[int] = []
    for rep in reps:
        same_z = np.flatnonzero(zs == zs[rep])
        if same_z.size == 0:
            mults.append(1)
            continue
        imgs = ops @ fxyz[rep]
        dists = np.linalg.norm(fxyz[same_z][None, :, :] - imgs[:, None, :], axis=2)
        hit = np.unique(np.argmin(dists, axis=1))
        mults.append(int(hit.size))
    return mults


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
    pair_tol = float(tol)
    if not np.isfinite(pair_tol) or pair_tol <= 0.0:
        return None
    center_tol = 0.5 * pair_tol
    for i in range(n):
        if i in used:
            continue
        ri = pos[i] - com
        if float(np.linalg.norm(ri)) < center_tol:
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


def validated_linear_axis(
    pos: np.ndarray,
    *,
    point_group: str,
    tol: float,
    atomic_numbers: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate finite collinearity (and ``Dinfh`` inversion) and return ``(com, axis)``."""
    pg = normalize_point_group(point_group)
    if pg not in {"Cinfv", "Dinfh"}:
        return None
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        return None
    arr = np.asarray(pos, dtype=np.float64)
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) == 0
        or not np.all(np.isfinite(arr))
    ):
        return None
    com = arr.mean(axis=0)
    centered = arr - com
    if len(arr) <= 1 or float(np.max(np.linalg.norm(centered, axis=1))) <= tol_f:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        pa = _principal_axis(arr)
        if pa is None:
            return None
        axis = pa
    if len(arr) > 1:
        radial_err = float(
            np.max(np.linalg.norm(centered - (centered @ axis)[:, None] * axis, axis=1))
        )
        if radial_err > tol_f:
            return None
    if pg == "Dinfh" and _dinfh_inversion_pairs(arr, atomic_numbers, tol=tol_f) is None:
        return None
    return com, axis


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
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> np.ndarray | None:
    """Axial-only displace for ``Cinfv`` / ``Dinfh``; ``Kh`` and singles return None."""
    pg = normalize_point_group(point_group)
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    if pg is None or pg == "Kh" or n <= 1:
        return None
    linear = validated_linear_axis(
        pos, point_group=pg, tol=tol, atomic_numbers=atomic_numbers
    )
    if linear is None:
        return None
    com, axis = linear
    out = pos.copy()
    if pg == "Cinfv":
        n_move = max(1, round(n * float(move_frac)))
        idxs = list(rng.choice(n, size=min(n_move, n), replace=False))
        for i in idxs:
            out[i] = out[i] + _signed_step(rng, strength) * axis
        return out
    if pg == "Dinfh":
        pairs = _dinfh_inversion_pairs(out, atomic_numbers, tol=tol)
        if pairs is None or not pairs:
            return None
        n_move = max(1, round(len(pairs) * float(move_frac)))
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


def _rigid_tangent_basis(full_pos: np.ndarray) -> np.ndarray:
    """Orthonormal columns ``(3N, r)`` spanning rigid translations & rotations of ``full_pos``."""
    n = len(full_pos)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    rel = np.asarray(full_pos, dtype=np.float64) - np.mean(full_pos, axis=0)
    cols: list[np.ndarray] = []
    for a in range(3):
        t_vec = np.zeros((n, 3), dtype=np.float64)
        t_vec[:, a] = 1.0
        cols.append(t_vec.ravel())
    for e_rot in np.eye(3, dtype=np.float64):
        r_vec = np.cross(np.broadcast_to(e_rot, (n, 3)), rel)
        cols.append(r_vec.ravel())
    mat = np.column_stack(cols)
    u, s, _vt = np.linalg.svd(mat, full_matrices=False)
    keep = s > 1e-8
    return u[:, keep]


def _displace_along_free_axes(
    positions: np.ndarray,
    free_axes: Sequence[Sequence[Sequence[float]]],
    rng: Generator,
    *,
    strength: float,
    move_frac: float = 1.0,
    reconstruct_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    full_core_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Displace selected sites only along listed free axes (input frame)."""
    out = np.asarray(positions, dtype=np.float64).copy()
    n = len(out)
    if n == 0:
        return out
    site_bases: list[tuple[int, np.ndarray]] = []
    for i in range(min(n, len(free_axes))):
        if not free_axes[i]:
            continue
        basis_i = _orthonormal_free_basis(free_axes[i])
        if len(basis_i) > 0:
            site_bases.append((i, basis_i))
    if not site_bases:
        return out
    n_move = max(1, round(len(site_bases) * float(move_frac)))
    n_move = min(n_move, len(site_bases))
    chosen_pos = sorted(
        rng.choice(len(site_bases), size=n_move, replace=False).tolist()
    )
    chosen = [site_bases[k] for k in chosen_pos]

    def _try_internal_step(
        active_sites: list[tuple[int, np.ndarray]],
    ) -> np.ndarray | None:
        if reconstruct_fn is None or full_core_pos is None or len(full_core_pos) < 2:
            return None
        q_draws: list[float] = []
        col_list: list[np.ndarray] = []
        site_map: list[tuple[int, np.ndarray]] = []
        for site_idx, basis_i in active_sites:
            for e_vec in basis_i:
                q_draws.append(_signed_step(rng, strength))
                pert = out.copy()
                pert[site_idx] = pert[site_idx] + e_vec
                try:
                    full_pert = np.asarray(reconstruct_fn(pert), dtype=np.float64)
                except RuntimeError:
                    return None
                col_list.append((full_pert - full_core_pos).ravel())
                site_map.append((site_idx, e_vec))
        if not col_list:
            return None
        j_full = np.column_stack(col_list)
        u_rig = _rigid_tangent_basis(full_core_pos)
        j_int = j_full - u_rig @ (u_rig.T @ j_full) if u_rig.shape[1] > 0 else j_full
        _uj, sj, vjt = np.linalg.svd(j_int, full_matrices=False)
        keep = sj > 1e-6
        if not np.any(keep):
            return None
        v_act = vjt[keep]  # (d_int, K)
        q_raw = np.asarray(q_draws, dtype=np.float64)
        q_norm = float(np.linalg.norm(q_raw))
        if q_norm < 1e-12:
            return None
        q_proj = v_act.T @ (v_act @ q_raw)
        p_norm = float(np.linalg.norm(q_proj))
        if p_norm < 1e-8:
            w = np.asarray(rng.normal(size=(v_act.shape[0],)), dtype=np.float64)
            w_norm = float(np.linalg.norm(w))
            if w_norm < 1e-12:
                w[0] = 1.0
                w_norm = 1.0
            q_int = q_norm * (v_act.T @ (w / w_norm))
        else:
            q_int = (q_norm / p_norm) * q_proj
        res = out.copy()
        for coeff, (site_idx, e_vec) in zip(q_int, site_map, strict=True):
            res[site_idx] = res[site_idx] + float(coeff) * e_vec
        return res

    internal_res = _try_internal_step(chosen)
    if internal_res is None and len(chosen) < len(site_bases):
        internal_res = _try_internal_step(site_bases)
    if internal_res is not None:
        return internal_res

    for site_idx, basis_i in chosen:
        for e_vec in basis_i:
            out[site_idx] = out[site_idx] + _signed_step(rng, strength) * e_vec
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
    tol: float = DEFAULT_SYMMETRY_TOL,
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

    core_pos = np.asarray(atoms.get_positions()[start:end], dtype=np.float64)
    rep_idx = [int(i) for i in frag.representatives]
    rep_atoms = atoms[start:end][rep_idx].copy()
    rep_atoms.info["symmetry_free_axes"] = list(frag.free_axes)
    # Keep the transient nanobind callback outside info: ASE 3.30 deep-copies it.
    setattr(rep_atoms, "_symmetry_reconstruct_fn", frag.reconstruct)  # noqa: B010
    setattr(rep_atoms, "_symmetry_full_core_pos", core_pos)  # noqa: B010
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
    tol: float = DEFAULT_SYMMETRY_TOL,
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
            n_move = max(1, round(n * float(move_frac)))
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
            reconstruct_fn=(
                getattr(rep_atoms, "_symmetry_reconstruct_fn", None)
                if int(n_slab) == 0
                else None
            ),
            full_core_pos=(
                getattr(rep_atoms, "_symmetry_full_core_pos", None)
                if int(n_slab) == 0
                else None
            ),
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
    *,
    mults_a: Sequence[int] | None = None,
    mults_b: Sequence[int] | None = None,
    radii_a: Sequence[float] | np.ndarray | None = None,
    radii_b: Sequence[float] | np.ndarray | None = None,
) -> list[int] | None:
    """Permute ``reps_b`` to match ``reps_a`` by ``(Z, orbit multiplicity, radius)``.

    Returns the reordered ``reps_b`` indices, or ``None`` when the multisets of
    ``(Z, multiplicity)`` cannot be paired one-to-one.
    """
    n_reps = len(reps_a)
    if n_reps != len(reps_b) or n_reps == 0:
        return None
    if mults_a is not None and len(mults_a) != n_reps:
        return None
    if mults_b is not None and len(mults_b) != n_reps:
        return None
    ma = [int(m) for m in mults_a] if mults_a is not None else [1] * n_reps
    mb = [int(m) for m in mults_b] if mults_b is not None else [1] * n_reps

    if radii_a is not None and len(radii_a) == n_reps:
        ra_list = [float(r) for r in radii_a]
    else:
        com_a = pos_a.mean(axis=0)
        ra_list = [float(np.linalg.norm(pos_a[int(i)] - com_a)) for i in reps_a]
    if radii_b is not None and len(radii_b) == n_reps:
        rb_list = [float(r) for r in radii_b]
    else:
        com_b = pos_b.mean(axis=0)
        rb_list = [float(np.linalg.norm(pos_b[int(i)] - com_b)) for i in reps_b]

    buckets_a: dict[tuple[int, int], list[tuple[float, int]]] = {}
    buckets_b: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for k in range(n_reps):
        key_a = (int(zs_a[int(reps_a[k])]), ma[k])
        buckets_a.setdefault(key_a, []).append((ra_list[k], k))
        key_b = (int(zs_b[int(reps_b[k])]), mb[k])
        buckets_b.setdefault(key_b, []).append((rb_list[k], int(reps_b[k])))

    if buckets_a.keys() != buckets_b.keys():
        return None

    matched = [0] * n_reps
    for key, items_a in buckets_a.items():
        items_b = buckets_b[key]
        if len(items_a) != len(items_b):
            return None
        items_a.sort(key=lambda t: t[0])
        items_b.sort(key=lambda t: t[0])
        for (_ra, idx_a), (_rb, rep_b) in zip(items_a, items_b, strict=True):
            matched[idx_a] = rep_b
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


def _cinfv_axial_alignment(
    pos_a: np.ndarray,
    zs_a: Sequence[int],
    pos_b: np.ndarray,
    zs_b: Sequence[int],
    *,
    axis_a: np.ndarray,
    axis_b: np.ndarray,
    com_a: np.ndarray,
    com_b: np.ndarray,
) -> tuple[list[int], list[int], float] | None:
    """Signed axial ordering for ``Cinfv`` picking the lower-RMSD global sign."""
    proj_a = (pos_a - com_a) @ axis_a
    proj_b = (pos_b - com_b) @ axis_b
    order_a = sorted(
        range(len(pos_a)),
        key=lambda i: (int(zs_a[i]), float(proj_a[i])),
    )
    zs_a_ord = [int(zs_a[i]) for i in order_a]

    best_order_b: list[int] | None = None
    best_sign = 1.0
    best_ssd = float("inf")
    for sign in (1.0, -1.0):
        signed_pb = sign * proj_b
        order_b = sorted(
            range(len(pos_b)),
            key=lambda i: (int(zs_b[i]), float(signed_pb[i])),
        )
        if [int(zs_b[i]) for i in order_b] != zs_a_ord:
            return None
        ssd = sum(
            (float(proj_a[ia]) - float(signed_pb[ib])) ** 2
            for ia, ib in zip(order_a, order_b, strict=True)
        )
        if ssd < best_ssd:
            best_ssd = ssd
            best_order_b = order_b
            best_sign = sign

    if best_order_b is None:
        return None
    return order_a, best_order_b, best_sign


def _dinfh_shell_matches(
    pos_a: np.ndarray,
    zs_a: Sequence[int],
    pos_b: np.ndarray,
    zs_b: Sequence[int],
    *,
    axis_a: np.ndarray,
    axis_b: np.ndarray,
    com_a: np.ndarray,
    com_b: np.ndarray,
    tol: float,
) -> tuple[list[tuple[int, int, float, int, int, float]], list[tuple[int, int]]] | None:
    """Dinfh pair and center matches along each core's own principal axis.

    Returns ``(pair_matches, center_matches)`` where each pair entry is
    ``(i_a, j_a, pa, k_b, l_b, pb)`` with ``i_a`` / ``k_b`` on the positive
    side of their respective principal axis, and each center entry is
    ``(center_a, center_b)``.
    """
    pairs_a = _dinfh_inversion_pairs(pos_a, zs_a, tol=tol)
    pairs_b = _dinfh_inversion_pairs(pos_b, zs_b, tol=tol)
    if pairs_a is None or pairs_b is None or len(pairs_a) != len(pairs_b):
        return None

    paired_a = {idx for pair in pairs_a for idx in pair}
    paired_b = {idx for pair in pairs_b for idx in pair}
    centers_a = sorted(
        (i for i in range(len(pos_a)) if i not in paired_a),
        key=lambda i: int(zs_a[i]),
    )
    centers_b = sorted(
        (i for i in range(len(pos_b)) if i not in paired_b),
        key=lambda i: int(zs_b[i]),
    )
    if [int(zs_a[i]) for i in centers_a] != [int(zs_b[i]) for i in centers_b]:
        return None
    center_matches = list(zip(centers_a, centers_b, strict=True))

    proj_a = (pos_a - com_a) @ axis_a
    proj_b = (pos_b - com_b) @ axis_b

    shell_a: list[tuple[int, float, int, int]] = []
    for i, j in pairs_a:
        if float(proj_a[i]) < float(proj_a[j]):
            i, j = j, i
        pa = 0.5 * (abs(float(proj_a[i])) + abs(float(proj_a[j])))
        shell_a.append((int(zs_a[i]), pa, i, j))
    shell_a.sort(key=lambda t: (t[0], t[1]))

    shell_b: list[tuple[int, float, int, int]] = []
    for k, m in pairs_b:
        if float(proj_b[k]) < float(proj_b[m]):
            k, m = m, k
        pb = 0.5 * (abs(float(proj_b[k])) + abs(float(proj_b[m])))
        shell_b.append((int(zs_b[k]), pb, k, m))
    shell_b.sort(key=lambda t: (t[0], t[1]))

    if [t[0] for t in shell_a] != [t[0] for t in shell_b]:
        return None

    matched = [
        (i, j, pa, k, m, pb)
        for (_za, pa, i, j), (_zb, pb, k, m) in zip(shell_a, shell_b, strict=True)
    ]
    return matched, center_matches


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
    if (
        len(pos_a) != len(pos_b)
        or len(pos_a) == 0
        or sorted(int(z) for z in zs_a) != sorted(int(z) for z in zs_b)
    ):
        return None
    linear_a = validated_linear_axis(
        pos_a, point_group=pg, tol=tol, atomic_numbers=zs_a
    )
    linear_b = validated_linear_axis(
        pos_b, point_group=pg, tol=tol, atomic_numbers=zs_b
    )
    if linear_a is None or linear_b is None:
        return None
    com_a, axis_a = linear_a
    com_b, axis_b = linear_b

    if pg == "Cinfv":
        aligned = _cinfv_axial_alignment(
            pos_a,
            zs_a,
            pos_b,
            zs_b,
            axis_a=axis_a,
            axis_b=axis_b,
            com_a=com_a,
            com_b=com_b,
        )
        if aligned is None:
            return None
        order_a, order_b, _sign = aligned
        return pos_a[order_a].copy(), pos_b[order_b].copy()

    dinfh = _dinfh_shell_matches(
        pos_a,
        zs_a,
        pos_b,
        zs_b,
        axis_a=axis_a,
        axis_b=axis_b,
        com_a=com_a,
        com_b=com_b,
        tol=tol,
    )
    if dinfh is None:
        return None
    matched, center_matches = dinfh
    if not matched:
        return None
    coords_a_rows: list[np.ndarray] = []
    coords_b_rows: list[np.ndarray] = []
    for i, j, _pa, k, m, _pb in matched:
        coords_a_rows.append(pos_a[i].copy())
        coords_a_rows.append(pos_a[j].copy())
        coords_b_rows.append(pos_b[k].copy())
        coords_b_rows.append(pos_b[m].copy())
    for ca, cb in center_matches:
        coords_a_rows.append(pos_a[ca].copy())
        coords_b_rows.append(pos_b[cb].copy())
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
    if len(pos_a) != len(pos_b) or len(pos_a) == 0 or sorted(zs_a) != sorted(zs_b):
        return None, 0
    linear_a = validated_linear_axis(
        pos_a, point_group=pg, tol=tol, atomic_numbers=zs_a
    )
    linear_b = validated_linear_axis(
        pos_b, point_group=pg, tol=tol, atomic_numbers=zs_b
    )
    if linear_a is None or linear_b is None:
        return None, 0
    com_a, axis_a = linear_a
    com_b, axis_b = linear_b

    if pg == "Cinfv":
        aligned = _cinfv_axial_alignment(
            pos_a,
            zs_a,
            pos_b,
            zs_b,
            axis_a=axis_a,
            axis_b=axis_b,
            com_a=com_a,
            com_b=com_b,
        )
        if aligned is None:
            return None, 0
        order_a, order_b, sign = aligned
        proj_a = (pos_a - com_a) @ axis_a
        proj_b = sign * ((pos_b - com_b) @ axis_b)

        def _build_cinfv(weight: float) -> Atoms | None:
            out = pos_a.copy()
            for ia, ib in zip(order_a, order_b, strict=True):
                p = (1.0 - weight) * float(proj_a[ia]) + weight * float(proj_b[ib])
                out[ia] = com_a + p * axis_a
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

    dinfh = _dinfh_shell_matches(
        pos_a,
        zs_a,
        pos_b,
        zs_b,
        axis_a=axis_a,
        axis_b=axis_b,
        com_a=com_a,
        com_b=com_b,
        tol=tol,
    )
    if dinfh is None:
        return None, 0
    matched, center_matches = dinfh
    if not matched:
        return None, 0

    def _build_dinfh(weight: float) -> Atoms | None:
        out = pos_a.copy()
        for i, j, pa, _k, _m, pb in matched:
            p = (1.0 - weight) * pa + weight * pb
            out[i] = com_a + p * axis_a
            out[j] = com_a - p * axis_a
        for ca, _cb in center_matches:
            out[ca] = com_a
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
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float | None = DEFAULT_SYMMETRY_RMSD_MAX,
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
    mults_a = _representative_multiplicities(analysis_a, frag_a)
    mults_b = _representative_multiplicities(analysis_b, frag_b)
    matched_b = _match_reps_by_element_and_shell(
        pos_a,
        zs_a,
        reps_a,
        pos_b,
        zs_b,
        reps_b,
        mults_a=mults_a,
        mults_b=mults_b,
    )
    if matched_b is None:
        return None, 0

    aligned_b_reps = _project_aligned_reps_to_free_manifold(
        pos_a,
        reps_a,
        _align_matched_reps(pos_b, matched_b, pos_a, reps_a),
        list(frag_a.free_axes),
    )

    def _build_finite(weight: float) -> Atoms | None:
        blended = (1.0 - weight) * pos_a[reps_a] + weight * aligned_b_reps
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


def _orthonormal_free_basis(raw_axes: Sequence[Sequence[float]]) -> np.ndarray:
    """Gram-Schmidt orthonormal rows ``(d, 3)`` spanning a site's Wyckoff tangent space."""
    basis: list[np.ndarray] = []
    for ax in raw_axes:
        vec = np.asarray(ax, dtype=np.float64).copy()
        for prev in basis:
            vec = vec - float(np.dot(vec, prev)) * prev
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-10:
            basis.append(vec / nrm)
    if not basis:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(basis)


def _project_aligned_reps_to_free_manifold(
    pos_a: np.ndarray,
    reps_a: Sequence[int],
    aligned_b_reps: np.ndarray,
    free_axes: Sequence[Sequence[Sequence[float]]],
) -> np.ndarray:
    """Project matched Parent-B AU targets onto Parent-A's exact Wyckoff free subspace."""
    com_a = pos_a.mean(axis=0)
    a_reps = pos_a[list(reps_a)].copy()
    projected = a_reps.copy()
    for k in range(len(a_reps)):
        raw_axes = free_axes[k] if k < len(free_axes) else []
        basis = _orthonormal_free_basis(raw_axes)
        if len(basis) == 0:
            continue
        if len(basis) == 1:
            e_hat = basis[0]
            ra_vec = a_reps[k] - com_a
            rb_vec = aligned_b_reps[k] - com_a
            ra_proj = float(np.dot(ra_vec, e_hat))
            fixed_perp = ra_vec - ra_proj * e_hat
            if np.linalg.norm(fixed_perp) < 1e-6 and abs(ra_proj) > 1e-8:
                sgn = 1.0 if ra_proj >= 0.0 else -1.0
                target_proj = sgn * float(np.linalg.norm(rb_vec))
            else:
                target_proj = float(np.dot(rb_vec, e_hat))
            projected[k] = com_a + fixed_perp + target_proj * e_hat
        else:
            delta = aligned_b_reps[k] - a_reps[k]
            projected[k] = a_reps[k] + (delta @ basis.T) @ basis
    return projected


def _kabsch_align_about_origin(
    mobile_centered: np.ndarray, target_centered: np.ndarray
) -> np.ndarray:
    """Properly rotate ``mobile_centered`` about the origin onto ``target_centered``."""
    a0 = np.asarray(mobile_centered, dtype=np.float64)
    b0 = np.asarray(target_centered, dtype=np.float64)
    if a0.shape != b0.shape or len(a0) == 0:
        return a0
    if len(a0) == 1:
        na = float(np.linalg.norm(a0[0]))
        nb = float(np.linalg.norm(b0[0]))
        if na < 1e-12 or nb < 1e-12:
            return a0.copy()
        return ((na / nb) * b0[0]).reshape(1, 3)
    rot = kabsch_rotation(b0, a0)
    return a0 @ rot.T


def _align_matched_reps(
    pos_b: np.ndarray,
    matched_b: Sequence[int],
    pos_a: np.ndarray,
    reps_a: Sequence[int],
) -> np.ndarray:
    """Align ``pos_b[matched_b]`` onto ``pos_a[reps_a]`` around each core's COM."""
    com_a = pos_a.mean(axis=0)
    com_b = pos_b.mean(axis=0)
    a0 = pos_a[list(reps_a)] - com_a
    b0 = pos_b[list(matched_b)] - com_b
    return _kabsch_align_about_origin(b0, a0) + com_a


def _loosened_tolerances(tol: float, rmsd_max: float) -> list[float]:
    """Ascending loosened primary tolerances up to ``min(1.5 * rmsd_max, 0.5)``."""
    cap = min(max(tol, rmsd_max * 1.5), _LOOSENED_TOL_CAP)
    if cap <= tol:
        return []
    cands: list[float] = []
    cur = tol * 2.0
    while cur < cap:
        cands.append(cur)
        cur *= 2.0
    for mult in (1.0, 1.5):
        val = min(rmsd_max * mult, cap)
        if val > tol:
            cands.append(val)
    out: list[float] = []
    for val in sorted(cands):
        if not out or val > out[-1] * 1.15:
            out.append(val)
    return out


def _analyze_for_symmetrize(
    zs: list[int],
    f_pos: np.ndarray,
    *,
    pg: str | None,
    tol: float,
    rmsd_max: float | None,
) -> Any:
    """Analyze ``f_pos`` and select ``pg``, escalating ``primary`` if within ``rmsd_max``."""
    first_err: Exception | None = None
    try:
        analysis = molsymm.analyze(zs, f_pos, primary=tol)
        _select_point_group_on_analysis(analysis, pg)
        return analysis
    except (RuntimeError, SCGOValidationError) as exc:
        first_err = exc

    if (
        pg is None
        or rmsd_max is None
        or not np.isfinite(float(rmsd_max))
        or float(rmsd_max) <= 0.0
    ):
        if isinstance(first_err, SCGOValidationError):
            raise first_err
        raise SCGOValidationError(
            f"Point-group analysis failed during symmetrize: {first_err}"
        ) from first_err

    for cand_tol in _loosened_tolerances(tol, float(rmsd_max)):
        try:
            analysis = molsymm.analyze(zs, f_pos, primary=cand_tol)
            _select_point_group_on_analysis(analysis, pg)
            return analysis
        except (RuntimeError, SCGOValidationError):
            continue

    if isinstance(first_err, SCGOValidationError):
        raise first_err
    raise SCGOValidationError(
        f"Point-group analysis failed during symmetrize: {first_err}"
    ) from first_err


def symmetrize_cluster_core(
    atoms: Atoms,
    *,
    point_group: str | None = None,
    n_slab: int = 0,
    n_core: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    tol: float = DEFAULT_SYMMETRY_TOL,
    rmsd_max: float | None = None,
    target_point_group: str | None = None,
    update_tags: bool = True,
) -> tuple[Atoms, float, ClusterSymmetry]:
    """Project the core onto ``point_group`` (or detected group) and return RMS.

    When ``point_group`` is not detected at strict ``tol`` and ``rmsd_max`` is
    provided, retries ``molsymm.analyze`` with escalating loosened tolerances
    before projecting, then verifies both ``rms <= rmsd_max`` and post-projection
    containment at strict ``tol``.

    Raises:
        SCGOValidationError: If symmetrize fails or RMS exceeds ``rmsd_max``.
    """
    tol_f = _validate_tol(tol)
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
            tol=tol_f,
        )
        return atoms.copy(), 0.0, sym

    zs = _atomic_numbers_from_atoms(core)
    f_pos = _prepare_molsymm_positions(core.get_positions(), len(zs))
    pg = normalize_point_group(point_group)
    analysis = _analyze_for_symmetrize(
        zs,
        f_pos,
        pg=pg,
        tol=tol_f,
        rmsd_max=rmsd_max,
    )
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
        tol=tol_f,
    )
    if pg is not None and not contains_required_point_group(
        sym.point_group, pg, detected_subgroups=sym.subgroups
    ):
        raise SCGOValidationError(
            f"Cluster point group {sym.point_group!r} does not contain "
            f"required {pg!r} at tol={tol_f} after symmetrize."
        )
    if update_tags:
        apply_symmetry_tags(
            result,
            sym,
            target_point_group=target_point_group or point_group,
            broken=False,
        )
    return result, rms_f, sym
