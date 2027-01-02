"""Construct symmetric clusters via molsymm Wyckoff plans."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from math import pi, sin
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from numpy.random import Generator
from scipy.optimize import minimize
from scipy.spatial.distance import pdist

from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    get_covalent_radius_by_z,
    mean_covalent_bond_length_from_zs,
    symbols_to_atomic_numbers,
)
from scgo.initialization.geometry_helpers import (
    composition_reorder_indices,
    feasible_isotropic_scale,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    BOND_REPAIR_INSET,
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry._frames import pair_radii_and_sums
from scgo.symmetry.analyze import (
    ClusterSymmetry,
    analyze_positions,
)
from scgo.symmetry.child_geometry import positions_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    allow_linear_supergroup,
    cached_wyckoff_positions,
    contains_required_point_group,
    require_point_group_label,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_thresholds_for_pairs,
    effective_clash_factor,
    min_connectivity_scale,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import dense_mst_from_condensed
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_LINEAR_BOND_MIN_SPAN = 0.40
_LINEAR_DINFH_WINDOW_FRACS = (0.40, 0.76)
_LINEAR_CINFV_WINDOW_FRACS = (0.32, 0.80)
_WYCKOFF_SOFT_BOND_INSET = 0.94
_WYCKOFF_RESCALE_SAFE_HI_FRAC = 0.98
_WYCKOFF_MIN_RADIUS_SCALE = 0.18
_WYCKOFF_MAX_RADIUS_SCALE = 6.0
_WYCKOFF_CONN_WEIGHT = 2.0
_WYCKOFF_COMPACTNESS_WEIGHT = 1e-3


def check_composition_compatible_with_point_group(
    n_atoms: int,
    point_group: str,
) -> None:
    """Raise for clearly impossible ``(n_atoms, point_group)`` pairs.

    A single atom is only ``C1`` / ``Kh``; conversely, spherical ``Kh`` only
    applies to single-atom clusters. Finite groups of order > 1 are rejected
    for ``n_atoms == 1`` (including cyclic ``Cn``).
    """
    pg = require_point_group_label(point_group)
    if pg == "C1":
        return
    if n_atoms == 0:
        raise SCGOValidationError(
            f"Cannot build an empty cluster with point group {pg!r}."
        )
    if pg == "Kh" and n_atoms > 1:
        raise SCGOValidationError(
            f"Spherical point group 'Kh' only applies to single-atom clusters, "
            f"got {n_atoms} atoms."
        )
    if n_atoms == 1 and pg != "Kh":
        raise SCGOValidationError(
            f"Single-atom clusters cannot have point group {pg!r}."
        )


def _build_linear_axial_cluster(
    zs: list[int],
    symbols: list[str],
    point_group: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float,
    validate_fn: Callable[[Atoms], bool] | None,
    apply_tags: bool = True,
    clash_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms:
    """Constructive 1D axial builder along z-hat for ``Cinfv`` and ``Dinfh``."""
    pg = require_point_group_label(point_group)
    n = len(zs)
    counts = Counter(zs)
    odd_zs = [z for z, c in counts.items() if c % 2 == 1]
    if pg == "Dinfh" and len(odd_zs) > 1:
        raise SCGOValidationError(
            f"Stoichiometry {symbols} violates Dinfh inversion parity "
            f"(>1 element with odd count)."
        )

    by_z: dict[int, list[int]] = {}
    z_to_sym: dict[int, str] = {}
    for idx, (z, sym) in enumerate(zip(zs, symbols, strict=True)):
        z_int = int(z)
        by_z.setdefault(z_int, []).append(idx)
        z_to_sym[z_int] = sym

    cf_norm = normalize_connectivity_factor(connectivity_factor)
    clash_scale = effective_clash_factor(float(clash_factor))

    def _sample_bond_scale(
        z_a: int,
        sym_a: str,
        z_b: int,
        sym_b: str,
        lo_frac: float,
        hi_frac: float,
    ) -> float:
        r_a = get_covalent_radius_by_z(z_a)
        r_b = get_covalent_radius_by_z(z_b)
        r_sum = r_a + r_b
        max_s = pair_bond_threshold(r_a, r_b, sym_a, sym_b, cf_norm) / max(r_sum, 1e-9)
        if max_s < clash_scale - 1e-9:
            raise SCGOValidationError(
                f"Cannot assemble {pg!r} linear cluster: bond cutoff scale "
                f"{max_s:.3f} < clash floor {clash_scale:.3f}."
            )
        win_hi = min(
            max_s, max(CONNECTIVITY_FACTOR, clash_scale + _LINEAR_BOND_MIN_SPAN)
        )
        win_lo = max(
            clash_scale, min(BLMIN_RATIO_DEFAULT, win_hi - _LINEAR_BOND_MIN_SPAN)
        )
        span = max(0.0, win_hi - win_lo)
        lo_s = win_lo + lo_frac * span
        hi_s = win_lo + hi_frac * span
        return lo_s + (hi_s - lo_s) * float(rng.random())

    for _trial in range(8):
        xyz = np.zeros((n, 3), dtype=np.float64)
        if pg == "Dinfh":
            pair_pool: list[int] = []
            center_z: int | None = odd_zs[0] if odd_zs else None
            for z, c in sorted(counts.items()):
                pair_pool.extend([z] * (c // 2))
            if len(pair_pool) > 1:
                pair_pool = [pair_pool[int(i)] for i in rng.permutation(len(pair_pool))]

            used_offsets: dict[int, int] = {}
            z_cursor = 0.0
            prev_z_num: int | None = None
            if center_z is not None:
                c_idx = by_z[center_z][0]
                used_offsets[center_z] = 1
                xyz[c_idx, 2] = 0.0
                prev_z_num = center_z

            for k, pz in enumerate(pair_pool):
                off = used_offsets.get(pz, 0)
                idx_pos = by_z[pz][off]
                idx_neg = by_z[pz][off + 1]
                used_offsets[pz] = off + 2
                ref_z = pz if prev_z_num is None else prev_z_num
                bond_scale = _sample_bond_scale(
                    ref_z,
                    z_to_sym[ref_z],
                    pz,
                    z_to_sym[pz],
                    *_LINEAR_DINFH_WINDOW_FRACS,
                )
                if k == 0 and prev_z_num is None:
                    z_cursor = 0.5 * bond_scale * (2.0 * get_covalent_radius_by_z(pz))
                else:
                    z_cursor += bond_scale * (
                        get_covalent_radius_by_z(ref_z) + get_covalent_radius_by_z(pz)
                    )
                xyz[idx_pos, 2] = z_cursor
                xyz[idx_neg, 2] = -z_cursor
                prev_z_num = pz
        else:
            order = [int(i) for i in rng.permutation(n)]
            xyz[order[0], 2] = 0.0
            z_cursor = 0.0
            for pos_i in range(1, n):
                prev_i = order[pos_i - 1]
                curr_i = order[pos_i]
                # Asymmetric bond scales ensure Cinfv diversity and break inversion when n >= 3
                bond_scale = _sample_bond_scale(
                    zs[prev_i],
                    symbols[prev_i],
                    zs[curr_i],
                    symbols[curr_i],
                    *_LINEAR_CINFV_WINDOW_FRACS,
                )
                z_cursor += bond_scale * (
                    get_covalent_radius_by_z(zs[prev_i])
                    + get_covalent_radius_by_z(zs[curr_i])
                )
                xyz[curr_i, 2] = z_cursor
            xyz[:, 2] -= float(np.mean(xyz[:, 2]))

        try:
            return _finalize_symmetric_atoms(
                zs,
                symbols,
                xyz,
                pg,
                cell_side=cell_side,
                tol=tol,
                validate_fn=validate_fn,
                apply_tags=apply_tags,
                clash_factor=clash_factor,
                connectivity_factor=connectivity_factor,
            )
        except SCGOValidationError:
            continue

    raise SCGOValidationError(
        f"Failed to assemble a valid {pg!r} linear cluster for {symbols}"
    )


_CHAMBER_INFO_CACHE_MAX = 256
_CHAMBER_INFO_CACHE: BoundedLRUCache[
    tuple[int, bytes, bytes], tuple[np.ndarray, np.ndarray, np.ndarray | None, float]
] = BoundedLRUCache(_CHAMBER_INFO_CACHE_MAX)


def clear_chamber_info_cache() -> None:
    """Clear the cached Wyckoff site chamber metadata."""
    _CHAMBER_INFO_CACHE.clear()


def _cached_site_chamber_info(
    site: Any,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Return ``(dof, projector, chamber, deterministic_c0, mu0)`` cached per site geometry."""
    dof = int(site.degrees_of_freedom)
    if dof == 0:
        empty = np.empty(0, dtype=np.float64)
        return 0, empty, empty, None, 0.0
    projector = np.ascontiguousarray(site.projector, dtype=np.float64)
    chamber = np.ascontiguousarray(site.chamber, dtype=np.float64)
    key = (dof, projector.tobytes(), chamber.tobytes())
    cached = _CHAMBER_INFO_CACHE.get(key)
    if cached is not None:
        return dof, cached[0], cached[1], cached[2], cached[3]

    c0: np.ndarray | None = None
    mu0 = 1.0
    if chamber.size:
        vec = chamber.sum(axis=0)
        if projector.size:
            vec = projector @ vec
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12:
            c0_vec = vec / nrm
            # A 1-wall 2-dof chamber (e.g. D_{odd}h sigma_v mirror plane) has its
            # sole half-space normal along the C_n axis; mix an in-plane orthogonal
            # vector from Im(projector) so deterministic fallback stays off-axis.
            if dof == 2 and chamber.shape[0] == 1 and projector.size:
                u_p, s_p, _ = np.linalg.svd(projector)
                for col_i in range(min(2, len(s_p))):
                    if s_p[col_i] <= 1e-6:
                        continue
                    orth = u_p[:, col_i] - float(np.dot(u_p[:, col_i], c0_vec)) * c0_vec
                    orth_nrm = float(np.linalg.norm(orth))
                    if orth_nrm > 1e-6:
                        c0_vec = c0_vec + 0.5 * (orth / orth_nrm)
                        c0_vec = c0_vec / float(np.linalg.norm(c0_vec))
                        break
            c0 = c0_vec
            mu0 = float((chamber @ c0).min())
            c0.setflags(write=False)
    projector_ro = projector.copy()
    chamber_ro = chamber.copy()
    projector_ro.setflags(write=False)
    chamber_ro.setflags(write=False)
    entry = (projector_ro, chamber_ro, c0, mu0)
    _CHAMBER_INFO_CACHE.put(key, entry)
    return dof, projector_ro, chamber_ro, c0, mu0


def _sample_wyckoff_au_position(
    site: Any,
    scale: float,
    rng: Generator,
    *,
    sign: int | None = None,
) -> np.ndarray:
    """Sample one AU representative strictly inside a Wyckoff site's Weyl chamber.

    ``site.chamber`` holds inward Voronoi half-space normals (``H @ u >= 0``).
    Sampling candidates in ``Im(site.projector)`` with a positive wall-margin
    floor avoids mirror-plane / rotation-axis orbit collapse; 1-dof rays also
    explore ``±axis`` so polar and dual tetrahedral rays remain reachable.
    """
    dof, projector, chamber, c0_cached, mu0 = _cached_site_chamber_info(site)
    if dof == 0:
        return np.zeros(3, dtype=np.float64)

    if c0_cached is not None:
        c0 = c0_cached
    else:
        c0_fallback: np.ndarray | None = None
        for _ in range(32):
            raw = rng.normal(size=3)
            cand = projector @ raw if projector.size else raw
            nrm = float(np.linalg.norm(cand))
            if nrm > 1e-8:
                c0_fallback = cand / nrm
                break
        if c0_fallback is None:
            raise RuntimeError(
                f"Wyckoff site {site.label!r} produced a zero AU position"
            )
        c0, mu0 = c0_fallback, 1.0

    if dof == 1:
        flip = (rng.random() < 0.5) if sign is None else (sign < 0)
        return (-c0 if flip else c0) * float(scale)

    if chamber.size == 0:
        return c0 * float(scale)

    floor = 0.20 * max(mu0, 1e-6)

    def _pick_inside(raw_batch: np.ndarray) -> np.ndarray | None:
        if projector.size:
            raw_batch = raw_batch @ projector.T
        norms = np.linalg.norm(raw_batch, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        if not np.any(valid):
            return None
        cands = raw_batch[valid] / norms[valid]
        good = np.flatnonzero((cands @ chamber.T).min(axis=1) >= floor)
        return cands[int(rng.choice(good))] * float(scale) if len(good) else None

    # Try a small global batch first; only draw local fallback candidates on miss.
    picked = _pick_inside(rng.normal(size=(16, 3)))
    if picked is not None:
        return picked
    sigmas = rng.uniform(0.25, 1.25, size=(16, 1))
    picked = _pick_inside(c0[None, :] + sigmas * rng.normal(size=(16, 3)))
    return picked if picked is not None else c0 * float(scale)


def _rescale_min_pairwise(
    xyz: np.ndarray,
    target_nn: float,
    zs: Sequence[int] | None = None,
    *,
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    cf_min: float | None = None,
) -> np.ndarray:
    """Isotropically scale so min ``d_ij / (r_i + r_j)`` sits in ``[clash_floor, min(BOND_REPAIR_INSET, cf_min)]``."""
    if len(xyz) < 2:
        return xyz
    dists = pdist(xyz)
    if float(dists.min()) < 1e-12:
        raise RuntimeError("assembled positions have coincident atoms")
    if zs is not None and len(zs) == len(xyz):
        _radii, _iu, _ju, r_sum = pair_radii_and_sums(zs)
        min_ratio = float(np.min(dists / np.maximum(r_sum, 1e-9)))
        if min_ratio < 1e-12:
            raise RuntimeError("assembled positions have coincident atoms")
        lo = effective_clash_factor(float(clash_factor))
        hi = (
            BOND_REPAIR_INSET
            if cf_min is None
            else min(BOND_REPAIR_INSET, float(cf_min))
        )
        if lo >= hi:
            target_ratio = lo
        else:
            safe_hi = (
                hi
                if cf_min is None or hi < float(cf_min) - 1e-6
                else max(lo, _WYCKOFF_RESCALE_SAFE_HI_FRAC * float(cf_min))
            )
            target_ratio = float(np.clip(BOND_REPAIR_INSET, lo, safe_hi))
        return xyz * (target_ratio / min_ratio)
    return xyz * (float(target_nn) / float(dists.min()))


def _orbit_radius_hint(multiplicity: int, target_nn: float) -> float:
    """Characteristic AU radius so an m-site orbit has NN ≈ ``target_nn``."""
    m = int(multiplicity)
    if m <= 1:
        return 0.0
    if m == 2:
        return 0.55 * float(target_nn)
    return float(target_nn) / (2.0 * max(sin(pi / m), 0.2))


def pack_affine_symmetric_basis(
    x_const: np.ndarray,
    basis: np.ndarray,
    bounds: list[tuple[float, float]],
    starts: Iterable[np.ndarray],
    symbols: list[str],
    *,
    steric_floor: float = BLMIN_RATIO_DEFAULT,
    cf_norm: NormalizedConnectivityFactor | None = None,
    rigid_group_ids: np.ndarray | None = None,
    clash_weight: float = 4.0,
    allow_uniform_rescale: bool = False,
    on_feasible_params: Callable[[np.ndarray, float, np.ndarray], np.ndarray | None]
    | None = None,
    max_iter: int = 40,
    ftol: float = 1e-8,
    solve_budget: list[int] | None = None,
) -> np.ndarray | None:
    """Shared affine-linear L-BFGS-B packer for Wyckoff & seed symmetry assembly.

    Optimizes parameters ``theta`` for coordinates
    ``X(theta) = x_const + sum_k theta_k * basis[k]`` under a unified physics
    objective: pair-radii clash hinge, MST normalized-bond connectivity hinge
    (using ``bond_thresholds_for_pairs`` and ``0.94 * bond_cutoffs``), and mild
    compactness regularization.
    """
    n = len(symbols)
    if n < 2:
        return x_const.copy()

    cf_resolved = (
        cf_norm
        if cf_norm is not None
        else normalize_connectivity_factor(CONNECTIVITY_FACTOR)
    )
    zs = symbols_to_atomic_numbers(symbols)
    radii, iu, ju, r_sum = pair_radii_and_sums(zs)
    hard_clash = effective_clash_factor(float(steric_floor)) * r_sum
    bond_cutoffs = bond_thresholds_for_pairs(radii, symbols, iu, ju, cf_resolved)
    inv_bond_cutoffs = 1.0 / bond_cutoffs
    soft_bond = _WYCKOFF_SOFT_BOND_INSET * bond_cutoffs
    soft_min = np.maximum(
        hard_clash,
        np.minimum(
            (float(steric_floor) + 0.10) * r_sum,
            _WYCKOFF_RESCALE_SAFE_HI_FRAC * soft_bond,
        ),
    )

    if rigid_group_ids is not None:
        inter_mask: np.ndarray | None = (rigid_group_ids[iu] < 0) | (
            rigid_group_ids[iu] != rigid_group_ids[ju]
        )
    else:
        inter_mask = None

    def _is_feasible_xyz(coords: np.ndarray) -> bool:
        d_chk = pdist(coords)
        if float(d_chk.min()) < 1e-9 or bool(np.any(d_chk < hard_clash)):
            return False
        return dense_mst_from_condensed(d_chk * inv_bond_cutoffs, n)[0] <= 1.0

    def _check_and_finalize(t_opt: np.ndarray, xyz: np.ndarray) -> np.ndarray | None:
        d = pdist(xyz)
        min_d = float(d.min())
        if min_d < 1e-9:
            return None
        if allow_uniform_rescale:
            alpha = feasible_isotropic_scale(d, hard_clash, inv_bond_cutoffs, n)
            if alpha is None:
                return None
            cand_xyz = xyz * alpha
            if on_feasible_params is not None:
                reassembled = on_feasible_params(t_opt, alpha, cand_xyz)
                if reassembled is None:
                    return None
                return reassembled if _is_feasible_xyz(reassembled) else None
            return cand_xyz
        if bool(np.any(d < hard_clash)):
            return None
        if dense_mst_from_condensed(d * inv_bond_cutoffs, n)[0] > 1.0:
            return None
        if on_feasible_params is not None:
            reassembled = on_feasible_params(t_opt, 1.0, xyz)
            if reassembled is None:
                return None
            return reassembled if _is_feasible_xyz(reassembled) else None
        return xyz

    if not bounds:
        return _check_and_finalize(np.zeros(0, dtype=np.float64), x_const.copy())

    k_dim = len(bounds)
    n_pairs = len(iu)
    x0_diff = np.ascontiguousarray(x_const[iu] - x_const[ju], dtype=np.float64)
    basis_diff_2d = np.ascontiguousarray(
        (basis[:, iu, :] - basis[:, ju, :]).reshape(k_dim, n_pairs * 3),
        dtype=np.float64,
    )
    basis_2d = np.ascontiguousarray(basis.reshape(k_dim, n * 3), dtype=np.float64)

    # Precompute exact quadratic form for compactness regularizer:
    # 1e-3 * ||x_cen(t)||^2 = 1e-3 * (reg_c0 + 2 * reg_b @ t + t @ reg_q @ t).
    x_const_cen = (x_const - x_const.mean(axis=0, keepdims=True)).reshape(n * 3)
    basis_cen_2d = (basis - basis.mean(axis=1, keepdims=True)).reshape(k_dim, n * 3)
    reg_c0 = float(np.dot(x_const_cen, x_const_cen))
    reg_b = basis_cen_2d @ x_const_cen
    reg_q = basis_cen_2d @ basis_cen_2d.T

    lo_arr = np.asarray([b[0] for b in bounds], dtype=np.float64)
    hi_arr = np.asarray([b[1] for b in bounds], dtype=np.float64)
    cw = float(clash_weight)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        t = np.asarray(theta, dtype=np.float64)
        pair_vec = x0_diff + (t @ basis_diff_2d).reshape(n_pairs, 3)
        d_sq = np.einsum("ij,ij->i", pair_vec, pair_vec)
        d_val = np.sqrt(d_sq + 1e-12)
        raw_clash = np.maximum(0.0, soft_min - d_val)
        clash_viol = (
            np.where(inter_mask, raw_clash, 0.0)
            if inter_mask is not None
            else raw_clash
        )
        clash_loss = cw * float(np.dot(clash_viol, clash_viol))
        dloss_dd = (-2.0 * cw) * clash_viol

        conn_loss = 0.0
        for u, v, _w in dense_mst_from_condensed(d_val * inv_bond_cutoffs, n)[1]:
            a_i, b_i = (u, v) if u < v else (v, u)
            p_idx = a_i * n - (a_i * (a_i + 1)) // 2 + (b_i - a_i - 1)
            conn_viol = float(d_val[p_idx] - soft_bond[p_idx])
            if conn_viol > 0.0:
                conn_loss += _WYCKOFF_CONN_WEIGHT * conn_viol * conn_viol
                dloss_dd[p_idx] += (2.0 * _WYCKOFF_CONN_WEIGHT) * conn_viol

        qt = reg_q @ t
        reg_val = reg_c0 + 2.0 * float(np.dot(reg_b, t)) + float(np.dot(t, qt))
        loss = clash_loss + conn_loss + _WYCKOFF_COMPACTNESS_WEIGHT * reg_val
        weighted_vec = (dloss_dd / d_val)[:, None] * pair_vec
        grad = basis_diff_2d @ weighted_vec.reshape(n_pairs * 3)
        return loss, grad + (2.0 * _WYCKOFF_COMPACTNESS_WEIGHT) * (reg_b + qt)

    for raw_t0 in starts:
        if solve_budget is not None:
            if solve_budget[0] <= 0:
                break
            solve_budget[0] -= 1
        t0 = np.clip(np.asarray(raw_t0, dtype=np.float64), lo_arr, hi_arr)
        res = minimize(
            _loss_and_grad,
            t0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": ftol},
        )
        t_opt = np.clip(np.asarray(res.x, dtype=np.float64), lo_arr, hi_arr)
        xyz = x_const + (t_opt @ basis_2d).reshape(n, 3)
        cand = _check_and_finalize(t_opt, xyz)
        if cand is not None:
            return cand
    return None


def _initial_free_scales(
    plan_orbits: Sequence[Any],
    free_dirs: Sequence[np.ndarray],
    sites: dict[str, Any],
    target_nn: float,
    rng: Generator,
) -> np.ndarray:
    """Shell-stratified initial AU radii honoring chamber margins and origin clearance."""
    has_origin = any(int(o.degrees_of_freedom) == 0 for o in plan_orbits)
    ray_seen: dict[tuple[str, int], int] = {}
    plane_seen: dict[str, int] = {}
    cum_atoms = sum(
        int(o.multiplicity) for o in plan_orbits if int(o.degrees_of_freedom) == 0
    )
    hints: list[float] = []
    free_i = 0
    for orbit in plan_orbits:
        dof = int(orbit.degrees_of_freedom)
        if dof == 0:
            continue
        unit = free_dirs[free_i]
        free_i += 1
        label = str(orbit.label)
        mult = int(orbit.multiplicity)
        _dof, _proj, chamber, _c0, _mu0 = _cached_site_chamber_info(sites[label])
        r_hint = _orbit_radius_hint(mult, target_nn)
        if mult >= 2 and chamber.size:
            wall_margin = max(
                float((chamber @ unit).min()),
                float((chamber @ (-unit)).min()),
            )
            if wall_margin > 1e-4:
                d_unit_est = min(2.0 * wall_margin, 2.0)
                r_hint = max(r_hint, 0.98 * float(target_nn) / d_unit_est)
        if has_origin:
            r_hint = max(r_hint, 1.0 * float(target_nn))
        if dof == 1:
            axis_sign = 1
            if chamber.size == 0:
                nz = np.flatnonzero(np.abs(unit) > 1e-4)
                if len(nz):
                    axis_sign = 1 if float(unit[int(nz[0])]) >= 0.0 else -1
            key = (label, axis_sign)
            k = ray_seen.get(key, 0)
            ray_seen[key] = k + 1
            if (
                not has_origin
                and chamber.size == 0
                and k == 0
                and (label, -axis_sign) not in ray_seen
            ):
                r = 0.5 * float(target_nn)
            else:
                r = r_hint + k * 0.92 * float(target_nn)
        elif dof == 2 and mult >= 2:
            kp = plane_seen.get(label, 0)
            plane_seen[label] = kp + 1
            r = r_hint + kp * 0.62 * float(target_nn)
        elif mult == 1:
            r = (0.45 + 0.90 * float(rng.random())) * float(target_nn)
        else:
            r_vol = float(target_nn) * max(
                0.85, (max(cum_atoms + 0.5 * mult, 1.0) / 4.2) ** (1.0 / 3.0)
            )
            r = max(r_hint, r_vol)
        cum_atoms += mult
        hints.append(r)
    arr = np.clip(
        np.asarray(hints, dtype=np.float64),
        0.25 * float(target_nn),
        5.0 * float(target_nn),
    )
    jitter = 1.0 + 0.12 * (rng.random(len(arr)) - 0.5)
    return arr * jitter


_WYCKOFF_GEOMETRY_POOL_SIZE = 4


def _assemble_plan_reordered(
    plan: Any,
    au_rows: Sequence[np.ndarray],
    zs: Sequence[int],
    perm: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``plan`` at ``au_rows`` and reorder coordinates to match ``zs``."""
    analysis = plan.assemble(np.asfortranarray(np.vstack(au_rows), dtype=np.float64))
    raw = np.asarray(analysis.frame_xyz, dtype=np.float64)
    if perm is None:
        assembled_zs = [int(z) for z in analysis.atomic_numbers]
        if len(assembled_zs) != len(raw):
            raise SCGOValidationError(
                "Wyckoff assemble size mismatch vs requested composition"
            )
        perm = composition_reorder_indices(
            assembled_zs,
            [int(z) for z in zs],
            mismatch_msg=(
                f"Cannot map assembled Z={assembled_zs} onto target {list(zs)}"
            ),
        )
    return raw[perm], perm


def _pack_wyckoff_plan_connected(
    plan: Any,
    sites: dict[str, Any],
    zs: list[int],
    symbols: list[str],
    rng: Generator,
    *,
    target_nn: float,
    direction_trials: int,
    scale_steps: int,
    steric_floor: float = BLMIN_RATIO_DEFAULT,
    cf_norm: NormalizedConnectivityFactor | None = None,
    pool_size: int = _WYCKOFF_GEOMETRY_POOL_SIZE,
    eval_budget: list[int] | None = None,
    solve_budget: list[int] | None = None,
) -> list[np.ndarray]:
    """Optimize Wyckoff AU radial scales via shared linear-basis L-BFGS-B packing."""
    orbits = list(plan.orbits)
    free_orbits = [o for o in orbits if int(o.degrees_of_freedom) > 0]
    n_free = len(free_orbits)
    if n_free == 0:
        return []

    perm: np.ndarray | None = None
    lo = _WYCKOFF_MIN_RADIUS_SCALE * float(target_nn)
    hi = _WYCKOFF_MAX_RADIUS_SCALE * float(target_nn)
    bounds = [(lo, hi)] * n_free
    max_lbfgs_iter = min(25, max(10, int(scale_steps)))

    pool: list[np.ndarray] = []
    target_pool = max(1, int(pool_size))

    for trial in range(direction_trials):
        if eval_budget is not None and eval_budget[0] <= 0:
            return pool
        if solve_budget is not None and solve_budget[0] <= 0:
            return pool
        ray_parity: dict[str, int] = {}
        directions: list[np.ndarray | None] = []
        free_dirs: list[np.ndarray] = []
        for orbit in orbits:
            dof = int(orbit.degrees_of_freedom)
            if dof == 0:
                directions.append(None)
                continue
            label = str(orbit.label)
            site = sites[label]
            if dof == 1:
                cnt = ray_parity.get(label, trial % 2)
                ray_parity[label] = cnt + 1
                sgn = 1 if (cnt % 2 == 0) else -1
                unit = _sample_wyckoff_au_position(site, 1.0, rng, sign=sgn)
            else:
                unit = _sample_wyckoff_au_position(site, 1.0, rng)
            unit = unit / max(float(np.linalg.norm(unit)), 1e-12)
            directions.append(unit)
            free_dirs.append(unit)

        def _assemble_at(
            scale_vec: np.ndarray,
            _dirs: list[np.ndarray | None] = directions,
        ) -> np.ndarray:
            nonlocal perm
            if eval_budget is not None:
                eval_budget[0] -= 1
            au_rows: list[np.ndarray] = []
            k_i = 0
            for d_vec in _dirs:
                if d_vec is None:
                    au_rows.append(np.zeros(3, dtype=np.float64))
                else:
                    au_rows.append(d_vec * float(scale_vec[k_i]))
                    k_i += 1
            xyz_out, perm = _assemble_plan_reordered(plan, au_rows, zs, perm)
            return xyz_out

        s_ref = _initial_free_scales(orbits, free_dirs, sites, target_nn, rng)
        delta_probe = 0.05 * max(float(target_nn), 1.0)
        try:
            x_ref = _assemble_at(s_ref)
            basis_list: list[np.ndarray] = []
            frame_jump_failed = False
            for k in range(n_free):
                col_vec: np.ndarray | None = None
                for step_delta in (
                    delta_probe,
                    -delta_probe,
                    0.25 * delta_probe,
                    -0.25 * delta_probe,
                ):
                    if s_ref[k] + step_delta <= 1e-4:
                        continue
                    step_vec = s_ref.copy()
                    step_vec[k] += step_delta
                    x_step = _assemble_at(step_vec)
                    diff = x_step - x_ref
                    # In a fixed symmetry frame, shifting a single unit-direction
                    # orbit by step_delta moves each orbit atom by |step_delta| and
                    # all other atoms by 0; larger jumps indicate an inertia-frame flip.
                    max_disp = float(np.max(np.linalg.norm(diff, axis=1)))
                    if max_disp <= 1.05 * abs(step_delta) + 1e-6:
                        col_vec = diff / step_delta
                        break
                if col_vec is None:
                    frame_jump_failed = True
                    break
                basis_list.append(col_vec)
            if frame_jump_failed:
                continue
            basis = np.stack(basis_list, axis=0)  # (K, N, 3)
            x_zero = x_ref - np.einsum("k,kni->ni", s_ref, basis)  # (N, 3)
            if float(np.max(np.abs(x_zero))) > 1e-5:
                continue
        except (RuntimeError, ValueError, SCGOValidationError):
            continue

        def _reassemble_exact(
            s_opt: np.ndarray,
            alpha: float,
            _fallback_xyz: np.ndarray,
            _asm: Callable[[np.ndarray], np.ndarray] = _assemble_at,
        ) -> np.ndarray | None:
            try:
                return _asm(s_opt * alpha)
            except (RuntimeError, ValueError, SCGOValidationError) as exc:
                logger.debug("Wyckoff exact re-assemble failed: %s", exc)
                return None

        cand_xyz = pack_affine_symmetric_basis(
            x_zero,
            basis,
            bounds,
            (
                s_ref
                if idx == 0
                else np.clip(s_ref * (0.65 + 0.75 * rng.random(n_free)), lo, hi)
                for idx in range(2)
            ),
            symbols,
            steric_floor=steric_floor,
            cf_norm=cf_norm,
            rigid_group_ids=None,
            clash_weight=2.0,
            allow_uniform_rescale=True,
            on_feasible_params=_reassemble_exact,
            max_iter=max_lbfgs_iter,
            ftol=1e-7,
            solve_budget=solve_budget,
        )
        if cand_xyz is not None:
            pool.append(cand_xyz)
            if len(pool) >= target_pool:
                return pool
    return pool


def _wyckoff_plan_sort_key(
    plan: Any,
) -> tuple[int, int, int, tuple[tuple[str, int], ...]]:
    """Prefer constrained plans (fewer general-position / high-dof orbits)."""
    orbits = list(plan.orbits)
    n_general = sum(1 for o in orbits if int(o.degrees_of_freedom) >= 3)
    total_dof = sum(int(o.degrees_of_freedom) for o in orbits)
    sig = tuple(sorted((str(o.label), int(o.atomic_number)) for o in orbits))
    return (n_general, total_dof, len(orbits), sig)


def _wyckoff_pack_sort_key(
    plan: Any,
    zs: Sequence[int] | None = None,
) -> tuple[int, int, int, int, int, int, tuple[tuple[str, int], ...]]:
    """Rank plans deterministically for connected packing.

    Penalizes stacking >2 identical 1-dof ray orbits, prefers ~5 free radial
    knobs, few general-position and rigid 1-dof orbits, and (for alloys) rare
    elements on small multiplicities (``mult / count[Z]``).
    """
    orbits = list(plan.orbits)
    ray_counts = Counter(str(o.label) for o in orbits if int(o.degrees_of_freedom) == 1)
    stacked_1dof = sum(max(0, c - 2) for c in ray_counts.values())
    n_free = sum(1 for o in orbits if int(o.degrees_of_freedom) > 0)
    n_1dof = sum(1 for o in orbits if int(o.degrees_of_freedom) == 1)
    n_general = sum(1 for o in orbits if int(o.degrees_of_freedom) >= 3)
    rarity_score = 0
    if zs is not None and len({int(z) for z in zs}) > 1:
        counts = Counter(int(z) for z in zs)
        penalty = 0.0
        for orbit in orbits:
            z = int(orbit.atomic_number)
            c = max(counts.get(z, 1), 1)
            penalty += float(orbit.multiplicity) / float(c)
        rarity_score = round(1000.0 * penalty)
    sig = tuple(sorted((str(o.label), int(o.atomic_number)) for o in orbits))
    return (
        stacked_1dof,
        abs(n_free - 5),
        n_general,
        n_1dof,
        rarity_score,
        -len(orbits),
        sig,
    )


def _shuffle_top_window(items: list[Any], window: int, rng: Generator) -> list[Any]:
    """Permute the top ``window`` plans so stochastic seeds explore motifs."""
    if len(items) <= 1 or window <= 1:
        return items
    k = min(len(items), window)
    order = [int(i) for i in rng.permutation(k)]
    return [items[i] for i in order] + items[k:]


def _finalize_symmetric_atoms(
    zs: list[int],
    symbols: list[str],
    xyz: np.ndarray,
    point_group: str,
    *,
    cell_side: float,
    tol: float,
    validate_fn: Callable[[Atoms], bool] | None = None,
    apply_tags: bool = True,
    clash_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    use_known_higher_groups: bool | None = None,
    verified_sym: ClusterSymmetry | None = None,
    skip_geometry_check: bool = False,
) -> Atoms:
    """Fast raw-xyz geometry gate, NumPy centering, PG check, optional validate, and tags."""
    xyz_arr = np.asarray(xyz, dtype=np.float64)
    if not skip_geometry_check and not positions_geometry_ok(
        xyz_arr,
        zs,
        symbols,
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    ):
        raise SCGOValidationError("assembled cluster is not connected")
    if len(xyz_arr) > 0:
        bbox_mid = 0.5 * (xyz_arr.min(axis=0) + xyz_arr.max(axis=0))
        centered_xyz = xyz_arr - bbox_mid + 0.5 * float(cell_side)
    else:
        centered_xyz = xyz_arr
    atoms = Atoms(
        symbols=symbols,
        positions=centered_xyz,
        cell=[cell_side, cell_side, cell_side],
    )
    eff_use_higher = (
        allow_linear_supergroup(len(zs), point_group)
        if use_known_higher_groups is None
        else bool(use_known_higher_groups)
    )
    sym = (
        verified_sym
        if verified_sym is not None
        else _ensure_assembled_point_group(
            zs,
            atoms,
            point_group,
            tol=tol,
            use_known_higher_groups=eff_use_higher,
            compute_representatives=apply_tags,
        )
    )
    if validate_fn is not None and not validate_fn(atoms):
        raise SCGOValidationError("validate_fn rejected assembled cluster")
    if apply_tags:
        apply_symmetry_tags(atoms, sym, target_point_group=point_group, broken=False)
    return atoms


_MAX_WYCKOFF_PLANS = 10_000
_SAMPLED_WYCKOFF_PLANS_DEFAULT = 64


def _free_site_dp(free_mults: Sequence[int], count: int, cap: int) -> list[int]:
    """Unbounded knapsack counts over free Wyckoff multiplicities up to ``count``."""
    dp = [0] * (count + 1)
    dp[0] = 1
    for m in free_mults:
        if m <= 0:
            continue
        for k in range(m, count + 1):
            dp[k] = min(cap + 1, dp[k] + dp[k - m])
    return dp


def _estimate_wyckoff_plan_count(
    sites_list: Sequence[Any],
    zs: Sequence[int],
    *,
    cap: int = _MAX_WYCKOFF_PLANS,
) -> int:
    """Exact knapsack DP count of ``molsymm.wyckoff_plans(pg, zs)``, capped at ``cap + 1``.

    Tracks 0-dof fixed sites globally across species (each fixed site may be
    occupied by at most one species) so incompatible parity compositions return
    ``0`` instead of overcounting.
    """
    if not zs or not sites_list:
        return 0
    fixed_mults = [
        int(s.multiplicity) for s in sites_list if int(s.degrees_of_freedom) == 0
    ]
    free_mults = [
        int(s.multiplicity) for s in sites_list if int(s.degrees_of_freedom) > 0
    ]
    counts = Counter(int(z) for z in zs)
    dp_free = _free_site_dp(free_mults, max(counts.values()), cap)

    n_fix = len(fixed_mults)
    if n_fix == 0:
        ways = 1
        for c_z in counts.values():
            ways = min(cap + 1, ways * dp_free[c_z])
            if ways == 0:
                return 0
        return ways
    if n_fix == 1:
        m0 = fixed_mults[0]
        u0, u1 = 1, 0
        for c_z in counts.values():
            w0 = dp_free[c_z]
            w1 = dp_free[c_z - m0] if c_z >= m0 else 0
            u0, u1 = (
                min(cap + 1, u0 * w0),
                min(cap + 1, u1 * w0 + u0 * w1),
            )
            if u0 == 0 and u1 == 0:
                return 0
        return min(cap + 1, u0 + u1)
    raise SCGOValidationError(
        f"3D point groups have at most one 0-dof fixed Wyckoff site, got {n_fix}."
    )


def has_enumerable_wyckoff_plans(
    sites: Sequence[Any],
    zs: Sequence[int],
) -> bool:
    """True when ``sites`` admit at least one Wyckoff plan for ``zs``."""
    return _estimate_wyckoff_plan_count(sites, zs, cap=1) > 0


def _sample_wyckoff_plans(
    pg: str,
    raw_sites: Sequence[Any],
    zs: Sequence[int],
    rng: Generator,
    *,
    max_plans: int = _SAMPLED_WYCKOFF_PLANS_DEFAULT,
) -> list[Any]:
    """Sample a bounded set of feasible Wyckoff plans via ``molsymm.wyckoff_plan``."""
    if not zs or not raw_sites or max_plans <= 0:
        return []
    fixed_sites = [s for s in raw_sites if int(s.degrees_of_freedom) == 0]
    free_sites = sorted(
        (s for s in raw_sites if int(s.degrees_of_freedom) > 0),
        key=lambda s: (-int(s.multiplicity), int(s.degrees_of_freedom), str(s.label)),
    )
    counts = sorted(Counter(int(z) for z in zs).items(), key=lambda kv: (kv[1], kv[0]))
    n_free = len(free_sites)
    max_c = max(c_z for _z, c_z in counts)

    can = [[False] * (max_c + 1) for _ in range(n_free + 1)]
    can[n_free][0] = True
    for i in range(n_free - 1, -1, -1):
        m = int(free_sites[i].multiplicity)
        row_next = can[i + 1]
        row_cur = can[i]
        for rem in range(max_c + 1):
            if row_next[rem] or (m > 0 and rem >= m and row_cur[rem - m]):
                row_cur[rem] = True

    origin_site: Any | None = fixed_sites[0] if fixed_sites else None
    m0 = int(origin_site.multiplicity) if origin_site is not None else 0
    origin_options: list[int | None]
    if origin_site is None:
        if not all(can[0][c_z] for _z, c_z in counts):
            return []
        origin_options = [None]
    else:
        forced = [z for z, c_z in counts if not can[0][c_z]]
        if len(forced) > 1:
            return []
        count_map = dict(counts)
        if len(forced) == 1:
            z_f = forced[0]
            c_f = count_map[z_f]
            if c_f < m0 or not can[0][c_f - m0]:
                return []
            origin_options = [z_f]
        else:
            origin_options = [None] + [
                z for z, c_z in counts if c_z >= m0 and can[0][c_z - m0]
            ]

    plans: list[Any] = []
    seen_sigs: set[tuple[tuple[str, int], ...]] = set()
    max_draws = max(max_plans * 8, 32)
    for draw in range(max_draws):
        if len(plans) >= max_plans:
            break
        origin_z = (
            origin_options[draw % len(origin_options)]
            if draw < len(origin_options)
            else origin_options[int(rng.integers(len(origin_options)))]
        )
        labels: list[str] = []
        orbit_zs: list[int] = []
        if origin_z is not None and origin_site is not None:
            labels.append(str(origin_site.label))
            orbit_zs.append(origin_z)
        ok_draw = True
        for z, c_z in counts:
            rem = c_z - (m0 if z == origin_z else 0)
            for i, site in enumerate(free_sites):
                if rem == 0:
                    break
                m = int(site.multiplicity)
                if m <= 0:
                    continue
                valid_k = [k for k in range(rem // m + 1) if can[i + 1][rem - k * m]]
                if not valid_k:
                    ok_draw = False
                    break
                if draw == 0:
                    k_pick = valid_k[-1]
                elif draw < 4:
                    lo_idx = max(0, len(valid_k) - 2)
                    k_pick = valid_k[int(rng.integers(lo_idx, len(valid_k)))]
                else:
                    k_pick = valid_k[int(rng.integers(len(valid_k)))]
                if k_pick > 0:
                    labels.extend([str(site.label)] * k_pick)
                    orbit_zs.extend([z] * k_pick)
                    rem -= k_pick * m
            if not ok_draw or rem != 0:
                ok_draw = False
                break
        if not ok_draw or not labels:
            continue
        sig = tuple(sorted(zip(labels, orbit_zs, strict=True)))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        try:
            plans.append(molsymm.wyckoff_plan(pg, labels, orbit_zs))
        except (RuntimeError, ValueError):
            continue
    return plans


def _get_or_sample_wyckoff_plans(
    pg: str,
    raw_sites: Sequence[Any],
    zs: Sequence[int],
    rng: Generator,
    *,
    max_sampled: int = _SAMPLED_WYCKOFF_PLANS_DEFAULT,
    exclude_origin: bool = False,
) -> list[Any]:
    """Enumerate all Wyckoff plans when bounded, else sample feasible partitions."""
    est = _estimate_wyckoff_plan_count(raw_sites, zs, cap=_MAX_WYCKOFF_PLANS)
    if est <= 0:
        return []
    full_sites = cached_wyckoff_positions(pg) if exclude_origin else raw_sites
    full_est = (
        _estimate_wyckoff_plan_count(full_sites, zs, cap=_MAX_WYCKOFF_PLANS)
        if exclude_origin
        else est
    )
    if full_est <= _MAX_WYCKOFF_PLANS:
        try:
            plans = list(molsymm.wyckoff_plans(pg, zs))
        except (RuntimeError, ValueError):
            return []
        if exclude_origin:
            plans = [
                p
                for p in plans
                if not any(int(o.degrees_of_freedom) == 0 for o in p.orbits)
            ]
        return plans
    return _sample_wyckoff_plans(pg, raw_sites, zs, rng, max_plans=max_sampled)


def _progressive_try_wyckoff(
    plan: Any,
    sites: dict[str, Any],
    zs: list[int],
    symbols: list[str],
    rng: Generator,
    pg: str,
    *,
    cell_side: float,
    tol: float,
    target_nn: float,
    attempts_per_plan: int,
    eval_budget: list[int],
    validate_fn: Callable[[Atoms], bool] | None,
    apply_tags: bool,
    clash_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> Atoms | None:
    cf_norm = normalize_connectivity_factor(connectivity_factor)
    cf_min = min_connectivity_scale(cf_norm, symbols)
    perm: np.ndarray | None = None
    for _ in range(attempts_per_plan):
        if eval_budget[0] <= 0:
            break
        eval_budget[0] -= 1
        try:
            au_rows: list[np.ndarray] = []
            free_i = 0
            for orbit in plan.orbits:
                site = sites[str(orbit.label)]
                dof = int(orbit.degrees_of_freedom)
                if dof == 0:
                    au_rows.append(np.zeros(3, dtype=np.float64))
                    continue
                radius = float(
                    _orbit_radius_hint(int(orbit.multiplicity), target_nn)
                ) * (0.85 + 0.3 * float(rng.random()))
                if radius < 1e-8:
                    radius = float(target_nn) * (
                        BOND_REPAIR_INSET + free_i * (0.5 + 0.1 * float(rng.random()))
                    )
                free_i += 1
                au_rows.append(_sample_wyckoff_au_position(site, radius, rng))
            raw_reordered, perm = _assemble_plan_reordered(plan, au_rows, zs, perm)
            xyz = _rescale_min_pairwise(
                raw_reordered, target_nn, zs, clash_factor=clash_factor, cf_min=cf_min
            )
            return _finalize_symmetric_atoms(
                zs,
                symbols,
                xyz,
                pg,
                cell_side=cell_side,
                tol=tol,
                validate_fn=validate_fn,
                apply_tags=apply_tags,
                clash_factor=clash_factor,
                connectivity_factor=connectivity_factor,
            )
        except (RuntimeError, ValueError, SCGOValidationError):
            continue
    return None


def _pack_try_wyckoff(
    plan: Any,
    *,
    rank: int,
    sites: dict[str, Any],
    zs: list[int],
    symbols: list[str],
    rng: Generator,
    pg: str,
    cell_side: float,
    tol: float,
    target_nn: float,
    plan_budget_cap: int | None,
    eval_budget: list[int],
    solve_budget: list[int],
    validate_fn: Callable[[Atoms], bool] | None,
    apply_tags: bool,
    clash_factor: float,
    cf_norm: NormalizedConnectivityFactor,
) -> Atoms | None:
    if eval_budget[0] <= 0 or solve_budget[0] <= 0:
        return None
    n = len(zs)
    pack_pool_size = 1 if plan_budget_cap is not None else _WYCKOFF_GEOMETRY_POOL_SIZE
    if plan_budget_cap is not None:
        trials, steps = (2, 8)
    elif rank < 8:
        trials, steps = (10, 32) if n < 40 else (6, 22)
    elif rank < 32:
        trials, steps = (5, 22) if n < 40 else (3, 16)
    else:
        trials, steps = (2, 14) if n < 40 else (2, 12)
    pool = _pack_wyckoff_plan_connected(
        plan,
        sites,
        zs,
        symbols,
        rng,
        target_nn=target_nn,
        direction_trials=trials,
        scale_steps=steps,
        steric_floor=float(clash_factor),
        cf_norm=cf_norm,
        pool_size=pack_pool_size,
        eval_budget=eval_budget,
        solve_budget=solve_budget,
    )
    if not pool:
        return None
    ranked_pool = sorted(
        pool,
        key=lambda xyz: float(pdist(xyz).mean()) if len(xyz) >= 2 else 0.0,
    )
    ordered_pool = _shuffle_top_window(
        ranked_pool, max(1, (len(ranked_pool) + 1) // 2), rng
    )
    for cand_xyz in ordered_pool:
        try:
            return _finalize_symmetric_atoms(
                zs,
                symbols,
                cand_xyz,
                pg,
                cell_side=cell_side,
                tol=tol,
                validate_fn=validate_fn,
                apply_tags=apply_tags,
                clash_factor=clash_factor,
                connectivity_factor=cf_norm,
                skip_geometry_check=True,
            )
        except SCGOValidationError:
            continue
    return None


def _try_build_via_wyckoff(
    zs: list[int],
    symbols: list[str],
    rng: Generator,
    point_group: str,
    *,
    cell_side: float,
    tol: float,
    target_nn: float,
    max_attempts: int,
    validate_fn: Callable[[Atoms], bool] | None,
    plan_budget_cap: int | None = None,
    apply_tags: bool = True,
    enable_pack_search: bool = True,
    clash_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms | None:
    """Construct via ``wyckoff_plans`` + AU sampling, or ``None`` if exhausted."""
    pg = require_point_group_label(point_group)
    try:
        raw_sites = list(cached_wyckoff_positions(pg))
    except (RuntimeError, ValueError):
        return None
    sample_cap = (
        max(1, int(plan_budget_cap) * 2)
        if plan_budget_cap is not None
        else max(_SAMPLED_WYCKOFF_PLANS_DEFAULT, int(max_attempts) * 2)
    )
    plans = _get_or_sample_wyckoff_plans(pg, raw_sites, zs, rng, max_sampled=sample_cap)
    if not plans:
        return None

    sites = {str(s.label): s for s in raw_sites}
    constrained_plans = sorted(plans, key=_wyckoff_plan_sort_key)
    n = len(zs)
    n_elements = len({int(z) for z in zs})
    plan_budget = min(len(plans), max(16, max_attempts // 2))
    if plan_budget_cap is not None:
        plan_budget = min(plan_budget, max(1, plan_budget_cap))
    base_attempts = 1 if not enable_pack_search else (4 if n >= 40 else 2)
    attempts_per_plan = max(
        base_attempts, (max_attempts + plan_budget - 1) // plan_budget
    )
    max_assemble_evals = (
        max(64, int(plan_budget_cap) * 32)
        if plan_budget_cap is not None
        else max(2000, int(max_attempts) * 60)
    )
    eval_budget = [max_assemble_evals]
    max_lbfgs_solves = (
        max(12, int(plan_budget_cap) * 3)
        if plan_budget_cap is not None
        else min(128, max(32, int(max_attempts) * 2))
    )
    solve_budget = [max_lbfgs_solves]
    cf_norm = normalize_connectivity_factor(connectivity_factor)

    constrained_head = constrained_plans[:plan_budget]
    if apply_tags and plan_budget_cap is None:
        constrained_head = _shuffle_top_window(constrained_head, 4, rng)

    def _run_pack_phase() -> Atoms | None:
        pack_plans = sorted(plans, key=lambda p: _wyckoff_pack_sort_key(p, zs))
        pack_budget = min(
            len(pack_plans),
            max(128, max_attempts * 4) if n_elements > 1 else max(plan_budget, 32),
        )
        if plan_budget_cap is not None:
            pack_budget = min(pack_budget, max(1, plan_budget_cap))
        pack_plans = pack_plans[:pack_budget]
        if apply_tags and plan_budget_cap is None:
            pack_plans = _shuffle_top_window(pack_plans, 4, rng)
        for rank, plan in enumerate(pack_plans):
            if eval_budget[0] <= 0 or solve_budget[0] <= 0:
                break
            atoms = _pack_try_wyckoff(
                plan,
                rank=rank,
                sites=sites,
                zs=zs,
                symbols=symbols,
                rng=rng,
                pg=pg,
                cell_side=cell_side,
                tol=tol,
                target_nn=target_nn,
                plan_budget_cap=plan_budget_cap,
                eval_budget=eval_budget,
                solve_budget=solve_budget,
                validate_fn=validate_fn,
                apply_tags=apply_tags,
                clash_factor=clash_factor,
                cf_norm=cf_norm,
            )
            if atoms is not None:
                return atoms
        return None

    # Alloys: pack first. Mono-metal: progressive first. Pack may be disabled
    # for cheap template discovery.
    if enable_pack_search and n_elements > 1:
        atoms = _run_pack_phase()
        if atoms is not None:
            return atoms
    for plan in constrained_head:
        if eval_budget[0] <= 0:
            break
        atoms = _progressive_try_wyckoff(
            plan,
            sites,
            zs,
            symbols,
            rng,
            pg,
            cell_side=cell_side,
            tol=tol,
            target_nn=target_nn,
            attempts_per_plan=attempts_per_plan,
            eval_budget=eval_budget,
            validate_fn=validate_fn,
            apply_tags=apply_tags,
            clash_factor=clash_factor,
            connectivity_factor=cf_norm,
        )
        if atoms is not None:
            return atoms
    if enable_pack_search and n_elements <= 1:
        return _run_pack_phase()
    return None


def _ensure_assembled_point_group(
    zs: list[int],
    atoms: Atoms,
    point_group: str,
    *,
    tol: float,
    use_known_higher_groups: bool = False,
    compute_representatives: bool = True,
) -> ClusterSymmetry:
    """Return ``ClusterSymmetry`` if ``atoms`` satisfies ``point_group``."""
    sym = analyze_positions(
        zs,
        atoms.get_positions(),
        tol=tol,
        compute_representatives=compute_representatives,
    )
    if contains_required_point_group(
        sym.point_group,
        point_group,
        detected_subgroups=sym.subgroups,
        use_known_higher_groups=use_known_higher_groups,
    ):
        return sym
    raise SCGOValidationError(f"assembled {sym.point_group!r} missing {point_group!r}")


def _dispatch_special_or_wyckoff(
    zs: list[int],
    symbols: list[str],
    pg: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float,
    max_attempts: int,
    validate_fn: Callable[[Atoms], bool] | None,
    plan_budget_cap: int | None,
    apply_tags: bool,
    enable_pack_search: bool,
    allow_c1_random: bool,
    clash_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> Atoms | None:
    """Shared linear / single-atom / C1 / Wyckoff builder path."""
    if pg in ("Cinfv", "Dinfh"):
        return _build_linear_axial_cluster(
            zs,
            symbols,
            pg,
            rng,
            cell_side=cell_side,
            tol=tol,
            validate_fn=validate_fn,
            apply_tags=apply_tags,
            clash_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
    if pg == "Kh" and len(zs) == 1:
        return _finalize_symmetric_atoms(
            zs,
            symbols,
            np.zeros((1, 3), dtype=np.float64),
            pg,
            cell_side=cell_side,
            tol=tol,
            validate_fn=validate_fn,
            apply_tags=apply_tags,
            clash_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
    if allow_c1_random and pg == "C1":
        from scgo.initialization.random_spherical import random_spherical

        atoms = random_spherical(
            symbols,
            cell_side=cell_side,
            rng=rng,
            min_distance_factor=clash_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=None,
        )
        return _finalize_symmetric_atoms(
            zs,
            symbols,
            atoms.get_positions(),
            pg,
            cell_side=cell_side,
            tol=tol,
            validate_fn=validate_fn,
            apply_tags=apply_tags,
            clash_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
    return _try_build_via_wyckoff(
        zs,
        symbols,
        rng,
        pg,
        cell_side=cell_side,
        tol=tol,
        target_nn=BOND_REPAIR_INSET * mean_covalent_bond_length_from_zs(zs),
        max_attempts=max_attempts,
        validate_fn=validate_fn,
        plan_budget_cap=plan_budget_cap,
        apply_tags=apply_tags,
        enable_pack_search=enable_pack_search,
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    )


def build_wyckoff_cluster(
    composition: list[str],
    point_group: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float = DEFAULT_SYMMETRY_TOL,
    max_attempts: int = 8,
    validate_fn: Callable[[Atoms], bool] | None = None,
    plan_budget_cap: int | None = 8,
    apply_tags: bool = False,
    enable_pack_search: bool = False,
    clash_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms | None:
    """Build via Wyckoff plans only. ``None`` on failure.

    Defaults favour cheap template discovery; enable pack search for alloys.
    """
    if not composition:
        return None

    pg = require_point_group_label(point_group)
    try:
        check_composition_compatible_with_point_group(len(composition), pg)
    except SCGOValidationError:
        return None

    symbols = list(composition)
    zs = symbols_to_atomic_numbers(symbols)
    try:
        return _dispatch_special_or_wyckoff(
            zs,
            symbols,
            pg,
            rng,
            cell_side=cell_side,
            tol=tol,
            max_attempts=max(1, max_attempts),
            validate_fn=validate_fn,
            plan_budget_cap=plan_budget_cap,
            apply_tags=apply_tags,
            enable_pack_search=enable_pack_search,
            allow_c1_random=False,
            clash_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
    except SCGOValidationError:
        return None


def build_symmetric_cluster(
    composition: list[str],
    point_group: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float = DEFAULT_SYMMETRY_TOL,
    max_attempts: int = 50,
    validate_fn: Callable[[Atoms], bool] | None = None,
    clash_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms:
    """Build a cluster with ``point_group`` via Wyckoff plans and AU packing."""
    if not composition:
        return Atoms()

    pg = require_point_group_label(point_group)
    check_composition_compatible_with_point_group(len(composition), pg)

    symbols = list(composition)
    zs = symbols_to_atomic_numbers(symbols)
    n = len(zs)
    built = _dispatch_special_or_wyckoff(
        zs,
        symbols,
        pg,
        rng,
        cell_side=cell_side,
        tol=tol,
        max_attempts=max(max_attempts, 48),
        validate_fn=validate_fn,
        plan_budget_cap=None,
        apply_tags=True,
        enable_pack_search=True,
        allow_c1_random=True,
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    )
    if built is not None:
        return built
    raise SCGOValidationError(
        f"Failed to assemble a valid {pg!r} cluster of {n} atoms "
        f"after {max_attempts} attempts"
    )
