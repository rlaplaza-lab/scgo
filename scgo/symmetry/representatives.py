"""Operate on asymmetric-unit representatives and reconstruct the core."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from numpy.random import Generator
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import (
    ClusterSymmetry,
    _atomic_numbers_from_atoms,
    _prepare_molsymm_positions,
    _select_point_group_on_analysis,
    _validate_tol,
    analyze_cluster_symmetry,
    molsymm_analysis_for_core,
    resolve_core_bounds,
)
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.constraints import _fit_world_frame
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    INFINITE_POINT_GROUPS,
    contains_required_point_group,
    group_order_hint,
    normalize_point_group,
)
from scgo.system_types.composition import AdsorbateDefinition
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.geometry_math import (
    kabsch_rotation,
    random_rotation_matrix,
    rotation_matrix_a_to_b,
    rotation_matrix_axis_angle,
)

# Mid blend first, then parent-leaning extremes (no random resampling).
_BLEND_WEIGHTS = (0.5, 0.35, 0.65)
_LOOSENED_TOL_CAP = 0.5
_OP_MATCH_TOL = DEFAULT_SYMMETRY_TOL
_AXIS_DOT_TOL = 1e-2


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


def _representative_orbits(
    analysis: Any,
    frag: Any,
    *,
    tol: float | None = None,
) -> list[list[int]]:
    """Return sorted core atom indices in each AU representative's group orbit.

    Images are matched to same-element atoms only within ``tol_cutoff`` so
    distorted or mismatched geometries cannot snap an image to an unrelated
    distant atom and corrupt orbit memberships.
    """
    reps = [int(i) for i in frag.representatives]
    if not reps:
        return []
    fxyz = np.asarray(analysis.frame_xyz, dtype=np.float64)
    ops = np.asarray(analysis.operations, dtype=np.float64)
    zs = np.asarray(analysis.atomic_numbers, dtype=np.int64)
    if fxyz.ndim != 2 or ops.ndim != 3 or len(ops) == 0 or len(zs) != len(fxyz):
        return [[rep] for rep in reps]
    tol_cutoff = max(
        2.0 * float(tol if tol is not None else DEFAULT_SYMMETRY_TOL), 0.25
    )
    orbits: list[list[int]] = []
    for rep in reps:
        same_z = np.flatnonzero(zs == zs[rep])
        if same_z.size == 0:
            orbits.append([rep])
            continue
        imgs = ops @ fxyz[rep]
        dists = np.linalg.norm(fxyz[same_z][None, :, :] - imgs[:, None, :], axis=2)
        min_idx = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(ops)), min_idx]
        matched = same_z[min_idx[min_d <= tol_cutoff]]
        orbit = sorted({rep, *(int(idx) for idx in matched)})
        orbits.append(orbit)
    return orbits


def _representative_multiplicities(
    analysis: Any,
    frag: Any,
    *,
    tol: float | None = None,
) -> list[int]:
    """Return orbit multiplicity (number of core atoms) per AU representative."""
    return [len(orbit) for orbit in _representative_orbits(analysis, frag, tol=tol)]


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
        or detected_pg in INFINITE_POINT_GROUPS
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
    if target_pg in INFINITE_POINT_GROUPS:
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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[Atoms | None, int]:
    """Try shuffled blend weights; return the first geometry-ok child and trial count."""
    weights = list(_BLEND_WEIGHTS)
    rng.shuffle(weights)
    tried = 0
    for weight in weights:
        tried += 1
        child = build_at_weight(weight)
        if child is None:
            continue
        if not child_geometry_ok(
            child, start=start, end=end, connectivity_factor=connectivity_factor
        ):
            continue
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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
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

        return _first_geometry_ok_blend(
            rng,
            _build_cinfv,
            start=start_a,
            end=end_a,
            connectivity_factor=connectivity_factor,
        )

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

    return _first_geometry_ok_blend(
        rng,
        _build_dinfh,
        start=start_a,
        end=end_a,
        connectivity_factor=connectivity_factor,
    )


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
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[Atoms | None, int]:
    """Blend symmetry-aligned representative coordinates from two parents.

    Representatives are matched by atomic number and orbit multiplicity and
    aligned into Parent A's symmetry frame (picking the closest orbit image per
    matched site) before mixing. Snaps that exceed ``rmsd_max`` are rejected.
    Infinite groups use axial interpolation instead of fragmentation. Returns
    ``(child, n_tried)``.
    """
    pg = normalize_point_group(point_group)
    if pg is None:
        return None, 0

    if pg in INFINITE_POINT_GROUPS:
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
            connectivity_factor=connectivity_factor,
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
    mults_a = _representative_multiplicities(analysis_a, frag_a, tol=tol)
    mults_b = _representative_multiplicities(analysis_b, frag_b, tol=tol)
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

    ops_a, center_a = _world_group_ops_and_center(analysis_a, pos_a)
    ops_b, center_b = _world_group_ops_and_center(analysis_b, pos_b)
    aligned_b_reps = _project_aligned_reps_to_free_manifold(
        pos_a,
        reps_a,
        _align_matched_reps(
            pos_b,
            matched_b,
            pos_a,
            reps_a,
            ops_a=ops_a,
            ops_b=ops_b,
            center_a=center_a,
            center_b=center_b,
            zs_a=zs_a,
            mults_a=mults_a,
            zs_b=zs_b,
        ),
        list(frag_a.free_axes),
        mults_a=mults_a,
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

    return _first_geometry_ok_blend(
        rng,
        _build_finite,
        start=start_a,
        end=end_a,
        connectivity_factor=connectivity_factor,
    )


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
    mults_a: Sequence[int] | None = None,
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
            is_polar_site = (
                mults_a is not None and k < len(mults_a) and int(mults_a[k]) <= 1
            )
            if (
                not is_polar_site
                and np.linalg.norm(fixed_perp) < 1e-6
                and abs(ra_proj) > 1e-8
            ):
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


def _ops_set_equal(
    ops_a: np.ndarray, ops_b: np.ndarray, *, tol: float = _OP_MATCH_TOL
) -> bool:
    """True when ``ops_a`` and ``ops_b`` contain the same 3x3 orthogonal matrices."""
    if ops_a.shape != ops_b.shape:
        return False
    if len(ops_a) == 0:
        return True
    frob = cdist(ops_a.reshape(len(ops_a), 9), ops_b.reshape(len(ops_b), 9))
    return bool(
        np.all(np.min(frob, axis=1) <= tol) and np.all(np.min(frob, axis=0) <= tol)
    )


def _orthonormal_frame(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Right-handed orthonormal frame from two non-collinear vectors."""
    n1 = float(np.linalg.norm(a))
    if n1 < 1e-10:
        return None
    e1 = a / n1
    b_perp = b - float(np.dot(b, e1)) * e1
    n2 = float(np.linalg.norm(b_perp))
    if n2 < 1e-6:
        return None
    e2 = b_perp / n2
    return np.column_stack([e1, e2, np.cross(e1, e2)])


def _extract_operation_axes(
    ops: np.ndarray,
    *,
    tol: float = _OP_MATCH_TOL,
) -> list[tuple[int, float, np.ndarray]]:
    """Extract unique ``(det_sign, trace, axis)`` records from symmetry operations."""
    eye = np.eye(3, dtype=np.float64)
    id_tol = max(1e-4, float(tol))
    svd_tol = max(1e-3, float(tol))
    trace_tol = max(1e-3, float(np.sqrt(3.0) * tol))
    axis_cos_tol = 1.0 - max(1e-3, float(tol))
    records: list[tuple[int, float, np.ndarray]] = []
    for mat in ops:
        if np.allclose(mat, eye, atol=id_tol) or np.allclose(mat, -eye, atol=id_tol):
            continue
        det_sign = 1 if float(np.linalg.det(mat)) > 0.0 else -1
        _u, s, vt = np.linalg.svd((mat - eye) if det_sign > 0 else (mat + eye))
        if float(s[-1]) > svd_tol:
            continue
        axis = np.asarray(vt[-1], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        trace = float(np.trace(mat))
        if not any(
            d == det_sign
            and abs(tr - trace) <= trace_tol
            and abs(float(np.dot(axis, prev))) > axis_cos_tol
            for d, tr, prev in records
        ):
            records.append((det_sign, trace, axis))
    return records


def _operation_alignment_candidates(
    source_ops: np.ndarray,
    target_ops: np.ndarray,
    *,
    tol: float = _OP_MATCH_TOL,
    dedup_modulo_target: bool = True,
    first_only: bool = False,
) -> tuple[str, list[np.ndarray], np.ndarray | None]:
    """Classify and enumerate ``R in SO(3)`` such that ``R @ source_ops @ R.T == target_ops``.

    Returns ``(mode, rotations, axis)`` where ``mode`` is:
    - ``"discrete"``: ``rotations`` contains every unique coset representative of
      ``{R in SO(3) : R G_src R^T == G_tgt}`` (modulo ``G_tgt`` if requested).
    - ``"axial"``: ``rotations`` contains base rotations aligning the unique
      symmetry axis onto ``axis``; full family is ``R_axis(axis, phi) @ r0``.
    - ``"spherical"``: any rotation in ``SO(3)`` conjugates ``source_ops`` to
      ``target_ops`` (e.g. ``C1`` or ``Ci``).
    - ``"none"``: no valid conjugation exists.
    """
    src = np.asarray(source_ops, dtype=np.float64)
    tgt = np.asarray(target_ops, dtype=np.float64)
    if src.shape != tgt.shape or src.ndim != 3 or src.shape[1:] != (3, 3):
        return "none", [], None
    if len(src) <= 1:
        return "spherical", [np.eye(3, dtype=np.float64)], None

    src_records = _extract_operation_axes(src, tol=tol)
    tgt_records = _extract_operation_axes(tgt, tol=tol)
    if not tgt_records:
        if not _ops_set_equal(src, tgt, tol=tol):
            return "none", [], None
        return "spherical", [np.eye(3, dtype=np.float64)], None

    trace_tol = max(1e-3, float(np.sqrt(3.0) * tol))
    dot_tol = max(_AXIS_DOT_TOL, float(tol))

    tgt_clusters_map: dict[tuple[int, float], list[np.ndarray]] = {}
    for det_sign, trace, axis in tgt_records:
        tgt_clusters_map.setdefault((det_sign, round(trace, 3)), []).append(axis)
    tgt_clusters = [
        (det_sign, tr_key, axes)
        for (det_sign, tr_key), axes in tgt_clusters_map.items()
    ]

    def _matching_src_axes(det_sign: int, trace: float) -> list[np.ndarray]:
        return [
            ax
            for sd, strace, ax in src_records
            if sd == det_sign and abs(strace - trace) <= trace_tol
        ]

    if any(not _matching_src_axes(d, tr) for d, tr, _ in tgt_clusters):
        return "none", [], None

    def _matches(rot: np.ndarray) -> bool:
        return _ops_set_equal(np.einsum("ij,njk,lk->nil", rot, src, rot), tgt, tol=tol)

    ordered_clusters = sorted(
        tgt_clusters, key=lambda c: (len(c[2]), -c[0], -round(c[1], 6))
    )
    det_a, tr_a, axes_a = ordered_clusters[0]
    a2 = axes_a[0]
    pair_b = next(
        (
            (det_c, tr_c, vec)
            for det_c, tr_c, axes_c in ordered_clusters
            for vec in axes_c
            if abs(float(np.dot(a2, vec))) < 0.98
        ),
        None,
    )

    src_a = _matching_src_axes(det_a, tr_a)
    if pair_b is None:
        base_rots: list[np.ndarray] = []
        for a1 in src_a:
            for sign_a in (1.0, -1.0):
                rot = rotation_matrix_a_to_b(sign_a * a1, a2)
                if _matches(rot):
                    base_rots.append(rot)
                    if first_only:
                        return "axial", base_rots, a2
        return ("axial", base_rots, a2) if base_rots else ("none", [], None)

    det_b, tr_b, b2 = pair_b
    f2 = _orthonormal_frame(a2, b2)
    if f2 is None:
        return "none", [], None
    dot_tgt = float(np.dot(a2, b2))
    dot_abs = abs(dot_tgt)
    src_b = _matching_src_axes(det_b, tr_b)
    proper_tgt = (
        tgt[np.linalg.det(tgt) > 0.0]
        if dedup_modulo_target
        else np.empty((0, 3, 3), dtype=np.float64)
    )
    dedup_tol = max(1e-3, float(tol))
    rots: list[np.ndarray] = []
    for a1 in src_a:
        for b1 in src_b:
            if abs(abs(float(np.dot(a1, b1))) - dot_abs) > dot_tol:
                continue
            for sa, sb in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
                if dot_abs > 1e-3 and float(np.dot(sa * a1, sb * b1)) * dot_tgt < 0.0:
                    continue
                f1 = _orthonormal_frame(sa * a1, sb * b1)
                if f1 is None:
                    continue
                rot = f2 @ f1.T
                if not _matches(rot):
                    continue
                if first_only:
                    return "discrete", [rot], None
                if (
                    dedup_modulo_target
                    and len(proper_tgt) > 0
                    and any(
                        float(
                            np.min(
                                np.max(
                                    np.abs(proper_tgt - (rot @ prev.T)[None, :, :]),
                                    axis=(1, 2),
                                )
                            )
                        )
                        < dedup_tol
                        for prev in rots
                    )
                ):
                    continue
                rots.append(rot)
    return ("discrete", rots, None) if rots else ("none", [], None)


def align_operations_to_target(
    source_ops: np.ndarray,
    target_ops: np.ndarray,
    *,
    tol: float = _OP_MATCH_TOL,
    rng: Generator | None = None,
) -> np.ndarray | None:
    """Find ``R in SO(3)`` such that ``R @ source_ops @ R.T == target_ops``."""
    mode, rots, axis = _operation_alignment_candidates(
        source_ops, target_ops, tol=tol, dedup_modulo_target=False, first_only=True
    )
    if mode == "none" or not rots:
        return None
    if mode == "spherical":
        if len(source_ops) <= 1 or rng is None:
            return np.eye(3, dtype=np.float64)
        return random_rotation_matrix(rng)
    rot = rots[0]
    if mode == "axial" and rng is not None and axis is not None:
        composed = (
            rotation_matrix_axis_angle(axis, float(rng.uniform(0.0, 2.0 * np.pi))) @ rot
        )
        if _ops_set_equal(
            np.einsum("ij,njk,lk->nil", composed, source_ops, composed),
            target_ops,
            tol=tol,
        ):
            return composed
    return rot


def _world_group_ops_and_center(
    analysis: Any, pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return world-frame symmetry operations ``(G, 3, 3)`` and symmetry origin."""
    pos_arr = np.asarray(pos, dtype=np.float64)
    f_xyz = np.asarray(analysis.frame_xyz, dtype=np.float64)
    q_mat, center = _fit_world_frame(f_xyz, pos_arr)
    raw_ops = np.asarray(analysis.operations, dtype=np.float64)
    if raw_ops.ndim == 3 and len(raw_ops) > 0:
        ops_world = np.einsum("ij,njk,lk->nil", q_mat, raw_ops, q_mat)
    else:
        ops_world = np.eye(3, dtype=np.float64)[None, :, :]
    return ops_world, center


def _principal_frame_rotations(
    pos_a: np.ndarray,
    center_a: np.ndarray,
    pos_b: np.ndarray,
    center_b: np.ndarray,
    zs_a: Sequence[int] | None = None,
    zs_b: Sequence[int] | None = None,
) -> list[np.ndarray]:
    """Proper rotations aligning Z-weighted principal inertia frames of B onto A."""
    rel_a = np.asarray(pos_a, dtype=np.float64) - center_a
    rel_b = np.asarray(pos_b, dtype=np.float64) - center_b
    wa = (
        np.asarray(zs_a, dtype=np.float64)
        if zs_a is not None and len(zs_a) == len(rel_a)
        else np.ones(len(rel_a), dtype=np.float64)
    )
    wb = (
        np.asarray(zs_b, dtype=np.float64)
        if zs_b is not None and len(zs_b) == len(rel_b)
        else np.ones(len(rel_b), dtype=np.float64)
    )
    _, va = np.linalg.eigh((rel_a * wa[:, None]).T @ rel_a)
    _, vb = np.linalg.eigh((rel_b * wb[:, None]).T @ rel_b)
    if float(np.linalg.det(va)) < 0.0:
        va[:, 0] *= -1.0
    if float(np.linalg.det(vb)) < 0.0:
        vb[:, 0] *= -1.0
    rots: list[np.ndarray] = []
    for s1, s2 in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        signs = np.array([s1, s2, s1 * s2], dtype=np.float64)
        rots.append((va * signs[None, :]) @ vb.T)
    return rots


def _perp_to_axis(vecs: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Project rows of ``vecs`` orthogonal to unit vector ``axis``."""
    return vecs - (vecs @ axis)[:, None] * axis[None, :]


def _align_matched_reps(
    pos_b: np.ndarray,
    matched_b: Sequence[int],
    pos_a: np.ndarray,
    reps_a: Sequence[int],
    *,
    ops_a: np.ndarray | None = None,
    ops_b: np.ndarray | None = None,
    center_a: np.ndarray | None = None,
    center_b: np.ndarray | None = None,
    zs_a: Sequence[int] | None = None,
    mults_a: Sequence[int] | None = None,
    zs_b: Sequence[int] | None = None,
) -> np.ndarray:
    """Align ``pos_b[matched_b]`` onto ``pos_a[reps_a]`` in Parent A's symmetry frame.

    When world-frame group operations ``ops_a`` and ``ops_b`` are provided,
    conjugates Parent B's symmetry frame onto Parent A's across the normalizer
    cosets of the point group and, for each matched orbit (optimally assigned
    within equal ``(Z, multiplicity)`` buckets), selects the symmetry-equivalent
    orbit image ``g @ R @ (rep_b - center_b) + center_a`` closest to ``rep_a``.
    This makes alignment strictly invariant to atom index permutations.
    """
    ctr_a = (
        np.asarray(center_a, dtype=np.float64)
        if center_a is not None
        else pos_a.mean(axis=0)
    )
    ctr_b = (
        np.asarray(center_b, dtype=np.float64)
        if center_b is not None
        else pos_b.mean(axis=0)
    )
    reps_a_list = [int(i) for i in reps_a]
    matched_b_list = [int(i) for i in matched_b]
    a_rel = np.asarray(pos_a[reps_a_list], dtype=np.float64) - ctr_a
    b_rel = np.asarray(pos_b[matched_b_list], dtype=np.float64) - ctr_b

    if (
        ops_a is None
        or ops_b is None
        or ops_a.ndim != 3
        or ops_b.ndim != 3
        or ops_a.shape != ops_b.shape
        or len(ops_a) <= 1
        or len(a_rel) == 0
    ):
        return _kabsch_align_about_origin(b_rel, a_rel) + ctr_a

    # Build (Z, multiplicity) buckets so equal-radius orbit ties are resolved
    # permutation-invariantly by optimal 3D orbit-distance assignment.
    if zs_a is not None:
        bucket_map: dict[tuple[int, int], list[int]] = {}
        for k, idx_a in enumerate(reps_a_list):
            m_k = int(mults_a[k]) if mults_a is not None and k < len(mults_a) else 1
            bucket_map.setdefault((int(zs_a[idx_a]), m_k), []).append(k)
        buckets = list(bucket_map.values())
    else:
        buckets = [[k] for k in range(len(reps_a_list))]

    def _eval_rot(rot: np.ndarray) -> tuple[float, np.ndarray]:
        b_rot = b_rel @ rot.T
        imgs = np.einsum("gij,mj->mgi", ops_a, b_rot)
        aligned = np.empty_like(a_rel)
        total_ssd = 0.0
        for k_indices in buckets:
            if len(k_indices) == 1:
                k = k_indices[0]
                diff = imgs[k] - a_rel[k][None, :]
                d2 = np.sum(diff * diff, axis=1)
                g_best = int(np.argmin(d2))
                aligned[k] = imgs[k, g_best]
                total_ssd += float(d2[g_best])
            else:
                a_sub = a_rel[k_indices]
                imgs_sub = imgs[k_indices]
                diff = imgs_sub[None, :, :, :] - a_sub[:, None, None, :]
                d2_all = np.sum(diff * diff, axis=3)
                best_g = np.argmin(d2_all, axis=2)
                cost = np.take_along_axis(d2_all, best_g[:, :, None], axis=2)[:, :, 0]
                row_ind, col_ind = linear_sum_assignment(cost)
                for r_i, c_i in zip(row_ind, col_ind, strict=True):
                    r_int, c_int = int(r_i), int(c_i)
                    k_a = k_indices[r_int]
                    aligned[k_a] = imgs_sub[c_int, int(best_g[r_int, c_int])]
                    total_ssd += float(cost[r_int, c_int])
        return total_ssd, aligned

    mode, base_rots, axis = _operation_alignment_candidates(
        ops_b, ops_a, tol=_OP_MATCH_TOL, dedup_modulo_target=True
    )
    if mode == "none" or not base_rots:
        return _kabsch_align_about_origin(b_rel, a_rel) + ctr_a

    best_ssd = float("inf")
    best_aligned: np.ndarray | None = None

    if mode == "discrete":
        for rot in base_rots:
            ssd, aligned = _eval_rot(rot)
            if ssd < best_ssd:
                best_ssd = ssd
                best_aligned = aligned
    elif mode == "axial" and axis is not None:
        two_pi = 2.0 * np.pi
        a_perp = _perp_to_axis(a_rel, axis)
        a_perp_norms = np.linalg.norm(a_perp, axis=1)
        anchor_k = int(np.argmax(a_perp_norms))
        anchor_has_perp = float(a_perp_norms[anchor_k]) > 1e-8
        anchor_bucket = next((b for b in buckets if anchor_k in b), [anchor_k])
        grid_angles = [two_pi * m / 12.0 for m in range(12)]
        for r0 in base_rots:
            cand_angles = list(grid_angles)
            if anchor_has_perp:
                target_p = a_perp[anchor_k]
                b0 = b_rel @ r0.T
                for v in anchor_bucket:
                    w_perp = _perp_to_axis(ops_a @ b0[v], axis)
                    for idx_g in np.flatnonzero(np.linalg.norm(w_perp, axis=1) > 1e-8):
                        wp = w_perp[int(idx_g)]
                        cand_angles.append(
                            float(
                                np.arctan2(
                                    float(np.dot(np.cross(wp, target_p), axis)),
                                    float(np.dot(wp, target_p)),
                                )
                            )
                        )
            seen_angles: list[float] = []
            local_best_ssd = float("inf")
            local_best_phi = 0.0
            local_best_aligned: np.ndarray | None = None
            for raw_phi in cand_angles:
                phi = float(raw_phi % two_pi)
                if any(
                    abs((phi - p + np.pi) % two_pi - np.pi) < 1e-5 for p in seen_angles
                ):
                    continue
                seen_angles.append(phi)
                ssd, aligned = _eval_rot(rotation_matrix_axis_angle(axis, phi) @ r0)
                if ssd < local_best_ssd:
                    local_best_ssd = ssd
                    local_best_phi = phi
                    local_best_aligned = aligned
            # Closed-form 1D Procrustes refinement around the symmetry axis.
            phi_cur = local_best_phi
            for _ in range(3):
                if local_best_aligned is None:
                    break
                u_p = _perp_to_axis(local_best_aligned, axis)
                s_sum = float(np.sum(np.cross(u_p, a_perp) @ axis))
                c_sum = float(np.sum(u_p * a_perp))
                if s_sum * s_sum + c_sum * c_sum <= 1e-16:
                    break
                dphi = float(np.arctan2(s_sum, c_sum))
                if abs(dphi) < 1e-10:
                    break
                phi_cur = float((phi_cur + dphi) % two_pi)
                ssd, aligned = _eval_rot(rotation_matrix_axis_angle(axis, phi_cur) @ r0)
                if ssd < local_best_ssd - 1e-14:
                    local_best_ssd = ssd
                    local_best_aligned = aligned
                else:
                    break
            if local_best_aligned is not None and local_best_ssd < best_ssd:
                best_ssd = local_best_ssd
                best_aligned = local_best_aligned
    else:
        # Spherical normalizer (e.g. Ci = {I, -I}): every SO(3) rotation preserves ops.
        seed_rots: list[np.ndarray] = [
            np.eye(3, dtype=np.float64),
            *_principal_frame_rotations(
                pos_a, ctr_a, pos_b, ctr_b, zs_a=zs_a, zs_b=zs_b
            ),
        ]
        if len(a_rel) >= 2:
            seed_rots.append(
                np.asarray(kabsch_rotation(a_rel, b_rel), dtype=np.float64)
            )
        for rot_init in seed_rots:
            rot_cur = rot_init
            for _ in range(4):
                ssd, aligned = _eval_rot(rot_cur)
                if ssd < best_ssd:
                    best_ssd = ssd
                    best_aligned = aligned
                if len(a_rel) == 1:
                    na = float(np.linalg.norm(a_rel[0]))
                    nb = float(np.linalg.norm(aligned[0]))
                    if na > 1e-12 and nb > 1e-12:
                        delta_r = rotation_matrix_a_to_b(aligned[0] / nb, a_rel[0] / na)
                    else:
                        break
                else:
                    delta_r = np.asarray(
                        kabsch_rotation(a_rel, aligned), dtype=np.float64
                    )
                if np.allclose(delta_r, np.eye(3, dtype=np.float64), atol=1e-9):
                    break
                rot_cur = delta_r @ rot_cur

    if best_aligned is None:
        return _kabsch_align_about_origin(b_rel, a_rel) + ctr_a
    return best_aligned + ctr_a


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


def _symmetrize_candidate_tolerances(
    tol: float,
    pg: str | None,
    rmsd_max: float | None,
) -> list[float]:
    """Return ``[tol]`` plus ascending loosened tolerances when ``pg`` & ``rmsd_max`` are set."""
    if (
        pg is None
        or rmsd_max is None
        or not np.isfinite(float(rmsd_max))
        or float(rmsd_max) <= 0.0
    ):
        return [tol]
    return [tol, *_loosened_tolerances(tol, float(rmsd_max))]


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

    When ``point_group`` is not cleanly projected at strict ``tol`` and
    ``rmsd_max`` is provided, retries ``molsymm.analyze`` + ``symmetrize``
    across ascending loosened tolerances until a complete-order group yields
    ``rms <= rmsd_max`` and passes post-projection containment at strict ``tol``.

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
        if normalize_point_group(point_group) is not None:
            raise SCGOValidationError(
                f"Cannot symmetrize empty core to point group {point_group!r}."
            )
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
    expected_order = group_order_hint(pg) if pg is not None else None
    candidate_tols = _symmetrize_candidate_tolerances(tol_f, pg, rmsd_max)
    n_core_resolved = n_core if n_core is not None else (end - start)

    first_analysis_err: Exception | None = None
    last_symmetrize_err: SCGOValidationError | None = None

    for cand_tol in candidate_tols:
        try:
            analysis = molsymm.analyze(zs, f_pos, primary=cand_tol)
            detected = normalize_point_group(str(analysis.point_group))
            linear_supergroup = (
                pg is not None
                and detected in ("Cinfv", "Dinfh")
                and contains_required_point_group(detected, pg)
            )
            if not linear_supergroup:
                _select_point_group_on_analysis(analysis, pg)
        except (RuntimeError, SCGOValidationError) as exc:
            if first_analysis_err is None:
                first_analysis_err = exc
            continue

        # Reject incomplete boundary detections (e.g. a finite group detected
        # without all of its operations) so the ladder advances to the first
        # closed group representation. Infinite linear supergroups have order 0.
        if (
            expected_order is not None
            and not linear_supergroup
            and detected not in INFINITE_POINT_GROUPS
            and int(analysis.order) < expected_order
        ):
            last_symmetrize_err = SCGOValidationError(
                f"Point-group analysis for {pg!r} at tol={cand_tol} returned "
                f"incomplete order {int(analysis.order)} < {expected_order}."
            )
            continue

        try:
            rms, xyz = analysis.symmetrize()
        except RuntimeError as exc:
            last_symmetrize_err = SCGOValidationError(f"Symmetrize failed: {exc}")
            continue

        rms_f = float(rms)
        xyz_arr = np.asarray(xyz, dtype=np.float64)
        if not np.isfinite(rms_f) or not np.all(np.isfinite(xyz_arr)):
            last_symmetrize_err = SCGOValidationError(
                "Symmetrize produced non-finite coordinates or RMS."
            )
            continue

        if rmsd_max is not None and rms_f > float(rmsd_max):
            last_symmetrize_err = SCGOValidationError(
                f"Symmetrize RMS {rms_f:.4g} Å exceeds symmetry_rmsd_max={rmsd_max}."
            )
            continue

        result = _write_core_positions(atoms, start, end, xyz_arr)
        try:
            sym = analyze_cluster_symmetry(
                result,
                n_slab=n_slab,
                n_core=n_core_resolved,
                adsorbate_definition=adsorbate_definition,
                tol=tol_f,
            )
        except SCGOValidationError as exc:
            last_symmetrize_err = exc
            continue

        if pg is not None and (
            not contains_required_point_group(
                sym.point_group, pg, detected_subgroups=sym.subgroups
            )
            or (
                expected_order is not None
                and sym.point_group not in INFINITE_POINT_GROUPS
                and sym.order < expected_order
            )
        ):
            last_symmetrize_err = SCGOValidationError(
                f"Cluster point group {sym.point_group!r} (order={sym.order}) "
                f"does not contain required {pg!r} at tol={tol_f} after symmetrize."
            )
            continue

        if update_tags:
            apply_symmetry_tags(
                result,
                sym,
                target_point_group=target_point_group or point_group,
                broken=False,
            )
        return result, rms_f, sym

    if last_symmetrize_err is not None:
        raise last_symmetrize_err
    if isinstance(first_analysis_err, SCGOValidationError):
        raise first_analysis_err
    raise SCGOValidationError(
        f"Point-group analysis failed during symmetrize: {first_analysis_err}"
    ) from first_analysis_err
