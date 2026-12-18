"""Construct symmetric clusters via molsymm Wyckoff plans / ``SubgroupAssembly``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from math import pi, sin
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from ase.cluster import Icosahedron, Octahedron
from ase.data import atomic_numbers as _symbol_to_z
from numpy.random import Generator
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.analyze import ClusterSymmetry, analyze_positions
from scgo.symmetry.child_geometry import child_geometry_ok
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    _group_order_hint,
    contains_required_point_group,
    normalize_point_group,
    require_point_group_label,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_UNSET = object()


def _symbols_to_z(symbols: list[str]) -> list[int]:
    zs: list[int] = []
    for sym in symbols:
        z = _symbol_to_z.get(sym)
        if z is None:
            raise SCGOValidationError(f"Unknown element symbol: {sym!r}")
        zs.append(int(z))
    return zs


def choose_au_subgroup(
    subgroups: list[str],
    *,
    parent: str | None = None,
    analysis: Any | None = None,
) -> str:
    """Pick a SubgroupAssembly label; prefer ``parent``, else highest-order subgroup."""
    if not subgroups:
        raise SCGOValidationError("Analysis has no subgroups for SubgroupAssembly.")
    by_canon = {(normalize_point_group(s) or s): s for s in subgroups}
    parent_n = normalize_point_group(parent) if parent else None
    if parent_n is not None and parent_n in by_canon:
        return by_canon[parent_n]

    candidates = [raw for canon, raw in by_canon.items() if canon != "C1"]
    if not candidates:
        return by_canon["C1"]
    if analysis is None or len(candidates) == 1:
        return candidates[0]

    best = candidates[0]
    best_order = -1
    best_pieces = 10**9
    for name in candidates:
        canon = normalize_point_group(name) or name
        order_hint = _group_order_hint(canon)
        try:
            n_pieces = len(analysis.subgroup_assembly(name).pieces)
        except RuntimeError:
            continue
        order = int(order_hint) if order_hint is not None else 0
        if order > best_order or (order == best_order and n_pieces < best_pieces):
            best_order = order
            best_pieces = n_pieces
            best = name
    return best


def check_composition_compatible_with_point_group(
    n_atoms: int,
    point_group: str,
) -> None:
    """Raise for clearly impossible ``(n_atoms, point_group)`` pairs.

    A single atom is only ``C1`` / ``Kh``. Finite groups of order > 1 are
    rejected for ``n_atoms == 1`` (including cyclic ``Cn``).
    """
    pg = require_point_group_label(point_group)
    if pg == "C1":
        return
    if n_atoms == 0:
        raise SCGOValidationError(
            f"Cannot build an empty cluster with point group {pg!r}."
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
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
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
    for idx, z in enumerate(zs):
        by_z.setdefault(int(z), []).append(idx)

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
                bond_scale = 0.90 + 0.18 * float(rng.random())
                if k == 0 and prev_z_num is None:
                    half_bond = 0.5 * bond_scale * (2.0 * get_covalent_radius_by_z(pz))
                    z_cursor = half_bond
                else:
                    ref_z = pz if prev_z_num is None else prev_z_num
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
                bond_scale = 0.86 + 0.24 * float(rng.random())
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


def _typical_bond(zs: list[int], *, pair: tuple[int, int] | None = None) -> float:
    """Nearest-neighbor length (~0.95 × Cordero sum) for metal ideal seeds."""
    if pair is not None:
        i, j = pair
        return 0.95 * (
            get_covalent_radius_by_z(zs[i]) + get_covalent_radius_by_z(zs[j])
        )
    mean_r = float(np.mean([get_covalent_radius_by_z(z) for z in zs]))
    return 0.95 * 2.0 * mean_r


def _mono_metal_ase_seed_positions(
    zs: list[int],
    point_group: str,
) -> np.ndarray | None:
    """ASE Octahedron / Icosahedron seeds for exact mono-metal magic sizes.

    ASE builds these as Pt; rescale to the element's covalent radius so
    connectivity checks pass for light metals.
    """
    if len(zs) == 0 or len(set(zs)) != 1:
        return None
    pg = require_point_group_label(point_group)
    n = len(zs)
    pt_z = int(_symbol_to_z["Pt"])
    scale = get_covalent_radius_by_z(int(zs[0])) / get_covalent_radius_by_z(pt_z)
    if pg in ("Oh", "O"):
        for length in range(1, 8):
            max_cutoff = (length - 1) // 2
            for cutoff in range(max_cutoff + 1):
                try:
                    cluster = Octahedron(symbol="Pt", length=length, cutoff=cutoff)
                except (ValueError, RuntimeError, TypeError):
                    continue
                if len(cluster) == n:
                    pos = np.asarray(cluster.get_positions(), dtype=np.float64)
                    return pos * scale
        return None
    if pg in ("Ih", "I"):
        for noshells in range(1, 8):
            try:
                cluster = Icosahedron(symbol="Pt", noshells=noshells)
            except (ValueError, RuntimeError, TypeError):
                continue
            if len(cluster) == n:
                pos = np.asarray(cluster.get_positions(), dtype=np.float64)
                return pos * scale
        return None
    return None


def _ideal_seed_positions(
    zs: list[int],
    point_group: str,
) -> np.ndarray | None:
    """Analytical mono-metal ASE polyhedral scaffold when Wyckoff plans are unavailable."""
    return _mono_metal_ase_seed_positions(zs, point_group)


def _chamber_interior_axis(site: Any, rng: Generator) -> tuple[np.ndarray, float]:
    """Return ``(unit_axis, min_wall_margin)`` strictly inside ``site``'s chamber."""
    projector = np.asarray(site.projector, dtype=np.float64)
    chamber = np.asarray(site.chamber, dtype=np.float64)
    if chamber.size:
        vec = chamber.sum(axis=0)
        if projector.size:
            vec = projector @ vec
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12:
            axis = vec / nrm
            return axis, float((chamber @ axis).min())
    for _ in range(32):
        raw = rng.normal(size=3)
        cand = projector @ raw if projector.size else raw
        nrm = float(np.linalg.norm(cand))
        if nrm > 1e-8:
            return cand / nrm, 1.0
    raise RuntimeError(
        f"Wyckoff site {getattr(site, 'label', '?')!r} produced a zero AU position"
    )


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
    dof = int(getattr(site, "degrees_of_freedom", 0))
    if dof == 0:
        return np.zeros(3, dtype=np.float64)

    projector = np.asarray(site.projector, dtype=np.float64)
    chamber = np.asarray(site.chamber, dtype=np.float64)
    c0, mu0 = _chamber_interior_axis(site, rng)
    if dof == 1:
        flip = (rng.random() < 0.5) if sign is None else (sign < 0)
        return (-c0 if flip else c0) * float(scale)

    if chamber.size == 0:
        return c0 * float(scale)

    raw_global = rng.normal(size=(32, 3))
    sigmas = rng.uniform(0.25, 1.25, size=(16, 1))
    raw_local = c0[None, :] + sigmas * rng.normal(size=(16, 3))
    raw = np.vstack([raw_global, raw_local])
    if projector.size:
        raw = raw @ projector.T
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    candidates = raw[valid] / norms[valid]
    margins = (candidates @ chamber.T).min(axis=1)
    n_global = int(valid[:32].sum())
    floor = 0.20 * max(mu0, 1e-6)
    good_global = np.flatnonzero(margins[:n_global] >= floor)
    if len(good_global):
        chosen = candidates[int(rng.choice(good_global))]
    else:
        good_all = np.flatnonzero(margins >= floor)
        chosen = candidates[int(rng.choice(good_all))] if len(good_all) else c0
    return chosen * float(scale)


def _z_reorder_indices(
    assembled_zs: Sequence[int],
    target_zs: Sequence[int],
) -> np.ndarray:
    """Compute index permutation mapping ``assembled_zs`` onto ``target_zs``."""
    if len(assembled_zs) != len(target_zs):
        raise SCGOValidationError(
            "Wyckoff assemble size mismatch vs requested composition"
        )
    buckets: dict[int, list[int]] = {}
    for j, zj in enumerate(assembled_zs):
        buckets.setdefault(int(zj), []).append(j)
    offsets: dict[int, int] = {}
    perm = np.empty(len(target_zs), dtype=np.intp)
    for i, z in enumerate(target_zs):
        zi = int(z)
        indices = buckets.get(zi)
        pos_in_bucket = offsets.get(zi, 0)
        if indices is None or pos_in_bucket >= len(indices):
            raise SCGOValidationError(
                f"Cannot map assembled Z={list(assembled_zs)} onto target {list(target_zs)}"
            )
        perm[i] = indices[pos_in_bucket]
        offsets[zi] = pos_in_bucket + 1
    return perm


def _rescale_min_pairwise(
    xyz: np.ndarray,
    target_nn: float,
    zs: Sequence[int] | None = None,
) -> np.ndarray:
    """Isotropically scale so the minimum pair-radii ratio ``d_ij / (r_i + r_j)`` is ``0.95``."""
    if len(xyz) < 2:
        return xyz
    dists = pdist(xyz)
    if float(dists.min()) < 1e-12:
        raise RuntimeError("assembled positions have coincident atoms")
    if zs is not None and len(zs) == len(xyz):
        radii = np.asarray(
            [get_covalent_radius_by_z(int(z)) for z in zs], dtype=np.float64
        )
        iu, ju = np.triu_indices(len(xyz), k=1)
        r_sum = radii[iu] + radii[ju]
        min_ratio = float(np.min(dists / np.maximum(r_sum, 1e-9)))
        if min_ratio < 1e-12:
            raise RuntimeError("assembled positions have coincident atoms")
        return xyz * (0.95 / min_ratio)
    return xyz * (float(target_nn) / float(dists.min()))


def _orbit_radius_hint(multiplicity: int, target_nn: float) -> float:
    """Characteristic AU radius so an m-site orbit has NN ≈ ``target_nn``."""
    m = int(multiplicity)
    if m <= 1:
        return 0.0
    if m == 2:
        return 0.55 * float(target_nn)
    return float(target_nn) / (2.0 * max(sin(pi / m), 0.2))


def _mst_bottleneck_and_bridges(
    n: int,
    norm_dist_mat: np.ndarray,
) -> tuple[float, list[tuple[int, int, float]]]:
    """Prim's MST over ``d_ij / cutoff_ij``; connected iff ``max_weight <= 1``."""
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    min_w = norm_dist_mat[0].copy()
    parent = np.zeros(n, dtype=np.intp)
    max_w = 0.0
    mst_edges: list[tuple[int, int, float]] = []
    for _ in range(n - 1):
        masked = np.where(in_tree, np.inf, min_w)
        v = int(np.argmin(masked))
        w = float(masked[v])
        u = int(parent[v])
        in_tree[v] = True
        if w > max_w:
            max_w = w
        mst_edges.append((u, v, w))
        row_v = norm_dist_mat[v]
        better = (~in_tree) & (row_v < min_w)
        min_w[better] = row_v[better]
        parent[better] = v
    return max_w, mst_edges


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
        chamber = np.asarray(sites[label].chamber, dtype=np.float64)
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


def _pack_wyckoff_plan_connected(
    plan: Any,
    sites: dict[str, Any],
    zs: list[int],
    rng: Generator,
    *,
    target_nn: float,
    direction_trials: int,
    scale_steps: int,
    pool_size: int = _WYCKOFF_GEOMETRY_POOL_SIZE,
    eval_budget: list[int] | None = None,
) -> list[np.ndarray]:
    """Optimize Wyckoff AU radial scales via linear-basis L-BFGS-B packing.

    Because assembled orbit coordinates are affine-linear in the free radial
    scales ``s = (s_1, ..., s_K)`` for fixed Weyl-chamber unit directions
    (``X(s) = X_0 + sum_k s_k B_k``), each angular trial calls ``plan.assemble``
    only ``K + 1`` times to extract the basis ``(X_0, B_k)`` and then solves a
    smooth pair-radii-normalized clash + MST-connectivity objective in pure
    NumPy via ``L-BFGS-B``.
    """
    orbits = list(plan.orbits)
    free_orbits = [o for o in orbits if int(o.degrees_of_freedom) > 0]
    n_free = len(free_orbits)
    if n_free == 0:
        return []

    n = len(zs)
    radii = np.asarray([get_covalent_radius_by_z(z) for z in zs], dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    r_sum_pairs = radii[iu] + radii[ju]
    clash_floor_pairs = (BLMIN_RATIO_DEFAULT + 0.02) * r_sum_pairs
    soft_min_pairs = 0.80 * r_sum_pairs
    bond_cutoffs = CONNECTIVITY_FACTOR * r_sum_pairs
    soft_bond_pairs = 1.15 * r_sum_pairs

    perm: np.ndarray | None = None
    lo = 0.18 * float(target_nn)
    hi = 6.0 * float(target_nn)
    bounds = [(lo, hi)] * n_free
    max_lbfgs_iter = min(25, max(10, int(scale_steps)))

    pool: list[np.ndarray] = []
    target_pool = max(1, int(pool_size))

    for trial in range(direction_trials):
        if eval_budget is not None and eval_budget[0] <= 0:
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
            analysis = plan.assemble(
                np.asfortranarray(np.vstack(au_rows), dtype=np.float64)
            )
            raw = np.asarray(analysis.frame_xyz, dtype=np.float64)
            if perm is None:
                assembled_zs = [int(z) for z in analysis.atomic_numbers]
                if len(assembled_zs) != len(raw):
                    raise SCGOValidationError(
                        "Wyckoff assemble size mismatch vs requested composition"
                    )
                perm = _z_reorder_indices(assembled_zs, zs)
            return raw[perm]

        s_ref = _initial_free_scales(orbits, free_dirs, sites, target_nn, rng)
        delta_probe = 0.05 * max(float(target_nn), 1.0)
        try:
            x_ref = _assemble_at(s_ref)
            basis_list: list[np.ndarray] = []
            for k in range(n_free):
                step_vec = s_ref.copy()
                step_vec[k] += delta_probe
                basis_list.append((_assemble_at(step_vec) - x_ref) / delta_probe)
            basis = np.stack(basis_list, axis=0)  # (K, N, 3)
            x_zero = x_ref - np.einsum("k,kni->ni", s_ref, basis)  # (N, 3)
        except (RuntimeError, ValueError, SCGOValidationError):
            continue

        basis_diff = basis[:, iu, :] - basis[:, ju, :]  # (K, P, 3)
        x0_diff = x_zero[iu] - x_zero[ju]  # (P, 3)

        basis_cen = basis - basis.mean(axis=1, keepdims=True)

        def _loss_and_grad(
            s_vec: np.ndarray,
            _x0_diff: np.ndarray = x0_diff,
            _basis_diff: np.ndarray = basis_diff,
            _x_zero: np.ndarray = x_zero,
            _basis: np.ndarray = basis,
            _basis_cen: np.ndarray = basis_cen,
        ) -> tuple[float, np.ndarray]:
            s_arr = np.asarray(s_vec, dtype=np.float64)
            pair_vec = _x0_diff + np.einsum("k,kpi->pi", s_arr, _basis_diff)  # (P, 3)
            d_sq = np.sum(pair_vec * pair_vec, axis=1)
            d_val = np.sqrt(d_sq + 1e-12)
            unit_pair = pair_vec / d_val[:, None]

            # 1) Steric clash hinge: max(0, soft_min - d)^2
            clash_viol = np.maximum(0.0, soft_min_pairs - d_val)
            loss = float(np.sum(clash_viol * clash_viol))
            dloss_dd = -2.0 * clash_viol  # (P,)

            # 2) MST connectivity hinge over normalized ratios d / bond_cutoffs
            if n >= 2:
                norm_mat = squareform(d_val / bond_cutoffs)
                np.fill_diagonal(norm_mat, np.inf)
                _max_w, mst_edges = _mst_bottleneck_and_bridges(n, norm_mat)
                for u, v, _w in mst_edges:
                    # Map (u, v) to upper-triangle index p_idx
                    a_i, b_i = (u, v) if u < v else (v, u)
                    p_idx = a_i * n - (a_i * (a_i + 1)) // 2 + (b_i - a_i - 1)
                    conn_viol = float(d_val[p_idx] - soft_bond_pairs[p_idx])
                    if conn_viol > 0.0:
                        loss += 2.0 * conn_viol * conn_viol
                        dloss_dd[p_idx] += 4.0 * conn_viol

            # 3) Mild compactness regularizer so shells stay cohesive
            x_cur = _x_zero + np.einsum("k,kni->ni", s_arr, _basis)
            x_cen = x_cur - x_cur.mean(axis=0, keepdims=True)
            loss += 1e-3 * float(np.sum(x_cen * x_cen))

            grad_pair = np.einsum("p,pi,kpi->k", dloss_dd, unit_pair, _basis_diff)
            grad_comp = 2e-3 * np.einsum("ni,kni->k", x_cen, _basis_cen)
            return loss, grad_pair + grad_comp

        found_in_trial = False
        for init_i in range(2):
            s0 = (
                s_ref
                if init_i == 0
                else np.clip(s_ref * (0.65 + 0.75 * rng.random(n_free)), lo, hi)
            )
            res = minimize(
                _loss_and_grad,
                s0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": max_lbfgs_iter, "ftol": 1e-7},
            )
            s_opt = np.clip(np.asarray(res.x, dtype=np.float64), lo, hi)
            xyz = x_zero + np.einsum("k,kni->ni", s_opt, basis)
            if n >= 2:
                d_opt = pdist(xyz)
                min_d = float(d_opt.min())
                if min_d < 1e-9:
                    continue
                alpha_min = float(np.max(clash_floor_pairs / d_opt))
                norm_mat = squareform(d_opt / bond_cutoffs)
                np.fill_diagonal(norm_mat, np.inf)
                max_w, _mst_edges = _mst_bottleneck_and_bridges(n, norm_mat)
                alpha_max = 1.0 / max(max_w, 1e-9)
                if alpha_min <= alpha_max:
                    alpha = float(np.clip(1.0, alpha_min * 1.01, alpha_max * 0.99))
                    if alpha_min * 1.01 > alpha_max * 0.99:
                        alpha = 0.5 * (alpha_min + alpha_max)
                    cand_xyz = xyz * alpha
                    # Re-assemble once via molsymm when budget allows so frame_xyz is exact
                    try:
                        cand_xyz = _assemble_at(s_opt * alpha)
                    except (RuntimeError, ValueError, SCGOValidationError) as exc:
                        logger.debug(
                            "Wyckoff exact re-assemble fallback to linear basis: %s",
                            exc,
                        )
                    pool.append(cand_xyz)
                    found_in_trial = True
                    if len(pool) >= target_pool:
                        return pool
                    break
        if found_in_trial and len(pool) >= target_pool:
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
    validate_fn: Callable[[Atoms], bool] | None,
    apply_tags: bool = True,
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms:
    """Cell, center, PG check, optional validate, and symmetry tags."""
    atoms = Atoms(symbols=symbols, positions=xyz)
    atoms.set_cell([cell_side, cell_side, cell_side])
    atoms.center()
    sym = _ensure_assembled_point_group(zs, atoms, point_group, tol=tol)
    if not child_geometry_ok(
        atoms,
        start=0,
        end=len(atoms),
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    ):
        raise SCGOValidationError("assembled cluster is not connected")
    if validate_fn is not None and not validate_fn(atoms):
        raise SCGOValidationError("validate_fn rejected assembled cluster")
    if apply_tags:
        apply_symmetry_tags(atoms, sym, target_point_group=point_group, broken=False)
    return atoms


_MAX_WYCKOFF_PLANS = 10_000


def _estimate_wyckoff_plan_count(
    sites_list: Sequence[Any],
    zs: Sequence[int],
    *,
    cap: int = _MAX_WYCKOFF_PLANS,
) -> int:
    """Exact per-species knapsack DP upper bound on ``molsymm.wyckoff_plans(pg, zs)``.

    Evaluates in O(M * N * |sites|) with ~1 KB RAM so combinatorial low-order
    groups on large multimetallic compositions never materialize millions of
    plan objects in ``libmolsymm``.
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
    total = 1
    for c_z in counts.values():
        dp = [0] * (c_z + 1)
        dp[0] = 1
        for m in fixed_mults:
            for k in range(c_z, m - 1, -1):
                dp[k] += dp[k - m]
        for m in free_mults:
            for k in range(m, c_z + 1):
                dp[k] = min(cap + 1, dp[k] + dp[k - m])
        ways = dp[c_z]
        if ways == 0:
            return 0
        total *= ways
        if total > cap:
            return cap + 1
    return total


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
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms | None:
    """Construct via ``wyckoff_plans`` + AU sampling, or ``None`` if exhausted."""
    pg = require_point_group_label(point_group)
    try:
        raw_sites = list(molsymm.wyckoff_positions(pg))
    except (RuntimeError, TypeError, ValueError):
        return None
    plan_est = _estimate_wyckoff_plan_count(raw_sites, zs)
    if plan_est == 0 or plan_est > _MAX_WYCKOFF_PLANS:
        return None
    try:
        plans = list(molsymm.wyckoff_plans(pg, zs))
    except (RuntimeError, TypeError, ValueError):
        return None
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

    def _progressive_try(plan: Any) -> Atoms | None:
        pool: list[Atoms] = []
        target_pool = min(_WYCKOFF_GEOMETRY_POOL_SIZE, max(1, attempts_per_plan))
        free_orbits = [o for o in plan.orbits if int(o.degrees_of_freedom) > 0]
        use_hints = len(free_orbits) >= 2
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
                    if use_hints:
                        radius = float(
                            _orbit_radius_hint(int(orbit.multiplicity), target_nn)
                        ) * (0.85 + 0.3 * float(rng.random()))
                        if radius < 1e-8:
                            radius = float(target_nn) * (
                                0.95 + free_i * (0.5 + 0.1 * float(rng.random()))
                            )
                    else:
                        radius = float(target_nn) * (
                            0.95 + free_i * (0.72 + 0.12 * float(rng.random()))
                        )
                    free_i += 1
                    au_rows.append(_sample_wyckoff_au_position(site, radius, rng))
                au = np.asfortranarray(np.vstack(au_rows), dtype=np.float64)
                analysis = plan.assemble(au)
                raw = np.asarray(analysis.frame_xyz, dtype=np.float64)
                if perm is None:
                    assembled_zs = [int(z) for z in analysis.atomic_numbers]
                    if len(assembled_zs) != len(raw):
                        raise SCGOValidationError(
                            "Wyckoff assemble size mismatch vs requested composition"
                        )
                    perm = _z_reorder_indices(assembled_zs, zs)
                xyz = _rescale_min_pairwise(raw[perm], target_nn, zs)
                atoms = _finalize_symmetric_atoms(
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
                pool.append(atoms)
                if len(pool) >= target_pool:
                    break
            except (RuntimeError, ValueError, SCGOValidationError):
                continue
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]

    # Rank once; alloys may have thousands of Z↔orbit assignments — search
    # deep with a pyramid budget instead of outer RNG retries.
    pack_plans = sorted(plans, key=lambda p: _wyckoff_pack_sort_key(p, zs))
    if n_elements > 1:
        pack_budget = min(len(pack_plans), max(128, max_attempts * 4))
    else:
        pack_budget = min(len(pack_plans), max(plan_budget, 32))
    if plan_budget_cap is not None:
        pack_budget = min(pack_budget, max(1, plan_budget_cap))
    pack_plans = pack_plans[:pack_budget]
    constrained_head = constrained_plans[:plan_budget]
    if apply_tags and plan_budget_cap is None:
        constrained_head = _shuffle_top_window(constrained_head, 4, rng)
        pack_plans = _shuffle_top_window(pack_plans, 4, rng)

    def _pack_try(plan: Any, *, rank: int) -> Atoms | None:
        if eval_budget[0] <= 0:
            return None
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
            rng,
            target_nn=target_nn,
            direction_trials=trials,
            scale_steps=steps,
            eval_budget=eval_budget,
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
                    connectivity_factor=connectivity_factor,
                )
            except SCGOValidationError:
                continue
        return None

    # Alloys: pack first. Mono-metal: progressive first. Pack may be disabled
    # for cheap template discovery.
    if enable_pack_search and n_elements > 1:
        for rank, plan in enumerate(pack_plans):
            if eval_budget[0] <= 0:
                break
            atoms = _pack_try(plan, rank=rank)
            if atoms is not None:
                return atoms
    for plan in constrained_head:
        if eval_budget[0] <= 0:
            break
        atoms = _progressive_try(plan)
        if atoms is not None:
            return atoms
    if enable_pack_search and n_elements <= 1:
        for rank, plan in enumerate(pack_plans):
            if eval_budget[0] <= 0:
                break
            atoms = _pack_try(plan, rank=rank)
            if atoms is not None:
                return atoms
    return None


def _scaffold_analysis(
    zs: list[int],
    point_group: str,
    *,
    tol: float,
    ideal_seed: np.ndarray | None | object = _UNSET,
) -> tuple[Any, np.ndarray]:
    """Return ``(Analysis, xyz)`` from a deterministic analytical polyhedral seed."""
    n = len(zs)
    pg = require_point_group_label(point_group)
    ideal = _ideal_seed_positions(zs, pg) if ideal_seed is _UNSET else ideal_seed
    if not isinstance(ideal, np.ndarray):
        raise SCGOValidationError(
            f"Could not scaffold point group {pg!r} for {n} atoms: "
            "no analytical Wyckoff or polyhedral seed exists."
        )
    try:
        analysis = molsymm.analyze(
            zs, np.asfortranarray(ideal, dtype=np.float64), primary=float(tol)
        )
    except RuntimeError as exc:
        raise SCGOValidationError(
            f"Could not scaffold point group {pg!r} for {n} atoms: {exc}"
        ) from exc
    detected = normalize_point_group(str(analysis.point_group))
    subgroups = [normalize_point_group(s) or s for s in analysis.subgroups]
    xyz = np.asarray(ideal, dtype=np.float64)
    if detected == pg:
        return analysis, xyz
    if pg in subgroups:
        analysis.select_subgroup(pg)
        return analysis, xyz
    raise SCGOValidationError(
        f"Could not scaffold point group {pg!r} for {n} atoms: "
        f"detected {detected!r}, need {pg!r}"
    )


def _randomize_assembly_pieces(
    asmbl: Any,
    base_positions: np.ndarray,
    rng: Generator,
    *,
    displace_scale: float,
) -> list[np.ndarray]:
    """Displace piece coordinates along listed free axes only."""
    pieces_out: list[np.ndarray] = []
    site = 0
    free_axes = list(asmbl.free_axes)
    for atom_indices in asmbl.pieces:
        idx = [int(i) for i in atom_indices]
        coords = np.asarray(base_positions[idx], dtype=np.float64).copy()
        for local_i in range(len(idx)):
            axes = free_axes[site] if site < len(free_axes) else []
            site += 1
            for axis in axes:
                vec = np.asarray(axis, dtype=np.float64)
                nrm = float(np.linalg.norm(vec))
                if nrm < 1e-12:
                    continue
                coords[local_i] = coords[local_i] + (
                    float(rng.normal()) * displace_scale * (vec / nrm)
                )
        pieces_out.append(coords)
    return pieces_out


def _ensure_assembled_point_group(
    zs: list[int],
    atoms: Atoms,
    point_group: str,
    *,
    tol: float,
) -> ClusterSymmetry:
    """Return ``ClusterSymmetry`` if ``atoms`` satisfies ``point_group``."""
    sym = analyze_positions(zs, atoms.get_positions(), tol=tol)
    if contains_required_point_group(
        sym.point_group,
        point_group,
        detected_subgroups=sym.subgroups,
        use_known_higher_groups=False,
    ):
        return sym
    raise SCGOValidationError(f"assembled {sym.point_group!r} missing {point_group!r}")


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
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms | None:
    """Build via Wyckoff plans only (no SubgroupAssembly). ``None`` on failure.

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
    zs = _symbols_to_z(symbols)
    if pg in ("Cinfv", "Dinfh"):
        try:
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
        except SCGOValidationError:
            return None
    return _try_build_via_wyckoff(
        zs,
        symbols,
        rng,
        pg,
        cell_side=cell_side,
        tol=tol,
        target_nn=_typical_bond(zs),
        max_attempts=max(1, max_attempts),
        validate_fn=validate_fn,
        plan_budget_cap=plan_budget_cap,
        apply_tags=apply_tags,
        enable_pack_search=enable_pack_search,
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    )


def build_symmetric_cluster(
    composition: list[str],
    point_group: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float = DEFAULT_SYMMETRY_TOL,
    max_attempts: int = 50,
    displace_scale: float | None = None,
    validate_fn: Callable[[Atoms], bool] | None = None,
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms:
    """Build a cluster with ``point_group`` via Wyckoff plans or SubgroupAssembly.

    Prefers libmolsymm 3.1+ ``wyckoff_plans`` + AU sampling + ``assemble``. When
    that yields no valid geometry (or no plans), falls back to analytical
    polyhedral scaffolds and ``SubgroupAssembly`` piece rattling.
    """
    if not composition:
        return Atoms()

    pg = require_point_group_label(point_group)
    check_composition_compatible_with_point_group(len(composition), pg)

    symbols = list(composition)
    zs = _symbols_to_z(symbols)
    n = len(zs)
    if pg in ("Cinfv", "Dinfh"):
        return _build_linear_axial_cluster(
            zs,
            symbols,
            pg,
            rng,
            cell_side=cell_side,
            tol=tol,
            validate_fn=validate_fn,
            apply_tags=True,
            clash_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
    if pg == "C1" or (pg == "Kh" and n == 1):
        from scgo.initialization.random_spherical import random_spherical

        atoms = random_spherical(
            symbols,
            cell_side=cell_side,
            rng=rng,
            min_distance_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
        return _finalize_symmetric_atoms(
            zs,
            symbols,
            atoms.get_positions(),
            pg,
            cell_side=cell_side,
            tol=tol,
            validate_fn=validate_fn,
            clash_factor=clash_factor,
            connectivity_factor=connectivity_factor,
        )
    target_nn = _typical_bond(zs)
    scale = max(1.0, 0.6 * (n ** (1.0 / 3.0)) * target_nn)
    last_err: Exception | None = None

    wyckoff_atoms = _try_build_via_wyckoff(
        zs,
        symbols,
        rng,
        pg,
        cell_side=cell_side,
        tol=tol,
        target_nn=target_nn,
        max_attempts=max(max_attempts, 48),
        validate_fn=validate_fn,
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    )
    if wyckoff_atoms is not None:
        return wyckoff_atoms

    # Ideal molecular seeds keep Ångström bonds; keep AU rattling modest.
    ideal_seed = _ideal_seed_positions(zs, pg)
    default_disp = 0.05 if ideal_seed is not None else 0.15 * scale
    disp = float(displace_scale) if displace_scale is not None else default_disp

    try:
        analysis, scaffold_xyz = _scaffold_analysis(
            zs,
            pg,
            tol=tol,
            ideal_seed=ideal_seed,
        )
    except SCGOValidationError as exc:
        raise SCGOValidationError(
            f"Failed to assemble a valid {pg!r} cluster of {n} atoms "
            f"after {max_attempts} attempts: {exc}"
        ) from exc

    au = choose_au_subgroup(list(analysis.subgroups), parent=pg, analysis=analysis)
    try:
        asmbl = analysis.subgroup_assembly(au)
    except RuntimeError as exc:
        raise SCGOValidationError(
            f"subgroup_assembly({au!r}) failed for {pg!r}: {exc}"
        ) from exc

    for _ in range(max_attempts):
        piece_coords = _randomize_assembly_pieces(
            asmbl, scaffold_xyz, rng, displace_scale=disp
        )
        try:
            full = np.asarray(asmbl.assemble(piece_coords), dtype=np.float64)
            return _finalize_symmetric_atoms(
                zs,
                symbols,
                full,
                pg,
                cell_side=cell_side,
                tol=tol,
                validate_fn=validate_fn,
                clash_factor=clash_factor,
                connectivity_factor=connectivity_factor,
            )
        except (SCGOValidationError, ValueError, RuntimeError) as exc:
            last_err = exc
            continue

    msg = (
        f"Failed to assemble a valid {pg!r} cluster of {n} atoms "
        f"after {max_attempts} attempts"
    )
    if last_err is not None:
        msg = f"{msg}: {last_err}"
    raise SCGOValidationError(msg)
