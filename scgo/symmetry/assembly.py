"""Construct symmetric clusters via molsymm Wyckoff plans / ``SubgroupAssembly``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from math import pi, sin
from typing import Any

import molsymm
import numpy as np
from ase import Atoms
from ase.cluster import Icosahedron, Octahedron
from ase.data import atomic_numbers as _symbol_to_z
from ase.data import covalent_radii as _covalent_radii
from numpy.random import Generator
from scipy.spatial.distance import pdist, squareform

from scgo.exceptions import SCGOValidationError
from scgo.symmetry.analyze import ClusterSymmetry, analyze_positions
from scgo.symmetry.child_geometry import _is_graph_connected
from scgo.symmetry.metadata import apply_symmetry_tags
from scgo.symmetry.policy import (
    _group_order_hint,
    contains_required_point_group,
    normalize_point_group,
    require_point_group_label,
)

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


def _unique_z_index(zs: list[int]) -> int | None:
    """Index of the sole atom whose Z appears once, else ``None``."""
    counts = Counter(zs)
    uniques = [z for z, c in counts.items() if c == 1]
    if len(uniques) != 1:
        return None
    return zs.index(uniques[0])


def _is_water_ohh(zs: list[int]) -> bool:
    return len(zs) == 3 and sorted(zs) == [1, 1, 8]


def _covalent_radius_z(z: int) -> float:
    r = float(_covalent_radii[int(z)])
    if not np.isfinite(r) or r <= 0.0:
        return 1.2
    return r


def _typical_bond(zs: list[int], *, pair: tuple[int, int] | None = None) -> float:
    """Nearest-neighbor length (~0.95 × Cordero sum) for metal ideal seeds."""
    if pair is not None:
        i, j = pair
        return 0.95 * (_covalent_radius_z(zs[i]) + _covalent_radius_z(zs[j]))
    mean_r = float(np.mean([_covalent_radius_z(z) for z in zs]))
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
    scale = _covalent_radius_z(int(zs[0])) / _covalent_radius_z(pt_z)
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
    """Known-good seeds for a few (stoichiometry, group) pairs.

    Metal seeds size themselves from covalent radii so connectivity validation
    can pass.
    """
    pg = require_point_group_label(point_group)
    n = len(zs)
    if pg == "C2v" and n == 3:
        if _is_water_ohh(zs):
            oxygen = np.array([0.0, 0.0, 0.1173], dtype=np.float64)
            hydrogens = [
                np.array([0.0, 0.7572, -0.4692], dtype=np.float64),
                np.array([0.0, -0.7572, -0.4692], dtype=np.float64),
            ]
            pts: np.ndarray = np.zeros((3, 3), dtype=np.float64)
            h_i = 0
            for i, z in enumerate(zs):
                if z == 8:
                    pts[i] = oxygen
                else:
                    pts[i] = hydrogens[h_i]
                    h_i += 1
            return pts
        apex_i = _unique_z_index(zs)
        if apex_i is None:
            return None
        base_idx = [i for i in range(3) if i != apex_i]
        bond = _typical_bond(zs, pair=(apex_i, base_idx[0]))
        half = 0.79 * bond
        drop = 0.25 * bond
        pts = np.zeros((3, 3), dtype=np.float64)
        pts[apex_i] = np.array([0.0, 0.0, 0.35 * bond], dtype=np.float64)
        pts[base_idx[0]] = np.array([0.0, half, -drop], dtype=np.float64)
        pts[base_idx[1]] = np.array([0.0, -half, -drop], dtype=np.float64)
        return pts
    if pg in ("Td", "T") and n == 4 and len(set(zs)) == 1:
        bond = _typical_bond(zs)
        a = bond / (2.0 * np.sqrt(2.0))
        return np.array(
            [
                [a, a, a],
                [a, -a, -a],
                [-a, a, -a],
                [-a, -a, a],
            ],
            dtype=np.float64,
        )
    if pg in ("Td", "T") and n == 5:
        counts = Counter(zs)
        if sorted(counts.values()) != [1, 4]:
            return None
        center_i = _unique_z_index(zs)
        if center_i is None:
            return None
        ligand_i = next(i for i in range(5) if i != center_i)
        bond = _typical_bond(zs, pair=(center_i, ligand_i))
        a = bond / np.sqrt(3.0)
        corners = [
            np.array([a, a, a], dtype=np.float64),
            np.array([a, -a, -a], dtype=np.float64),
            np.array([-a, a, -a], dtype=np.float64),
            np.array([-a, -a, a], dtype=np.float64),
        ]
        pts = np.zeros((5, 3), dtype=np.float64)
        corner_i = 0
        for i in range(5):
            if i == center_i:
                pts[i] = 0.0
            else:
                pts[i] = corners[corner_i]
                corner_i += 1
        return pts
    if pg in ("Oh", "O") and n == 6 and len(set(zs)) == 1:
        bond = _typical_bond(zs)
        a = bond / np.sqrt(2.0)
        return np.array(
            [
                [a, 0.0, 0.0],
                [-a, 0.0, 0.0],
                [0.0, a, 0.0],
                [0.0, -a, 0.0],
                [0.0, 0.0, a],
                [0.0, 0.0, -a],
            ],
            dtype=np.float64,
        )
    if pg == "D3h" and n == 3 and len(set(zs)) == 1:
        bond = _typical_bond(zs)
        a = bond / np.sqrt(3.0)
        return np.array(
            [
                [a, 0.0, 0.0],
                [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
                [-0.5 * a, -0.5 * np.sqrt(3.0) * a, 0.0],
            ],
            dtype=np.float64,
        )
    if pg == "C3v" and n == 4:
        counts = Counter(zs)
        if sorted(counts.values()) != [1, 3]:
            return None
        apex_i = _unique_z_index(zs)
        if apex_i is None:
            return None
        base_idx = [i for i in range(4) if i != apex_i]
        bond = _typical_bond(zs, pair=(apex_i, base_idx[0]))
        h = 0.65 * bond
        r = bond * np.sqrt(max(1.0 - 0.65**2, 0.25))
        z_base = -0.2 * bond
        pts = np.zeros((4, 3), dtype=np.float64)
        pts[apex_i] = np.array([0.0, 0.0, h + z_base], dtype=np.float64)
        base = [
            np.array([r, 0.0, z_base], dtype=np.float64),
            np.array([-0.5 * r, 0.5 * np.sqrt(3.0) * r, z_base], dtype=np.float64),
            np.array([-0.5 * r, -0.5 * np.sqrt(3.0) * r, z_base], dtype=np.float64),
        ]
        for j, bi in enumerate(base_idx):
            pts[bi] = base[j]
        return pts
    if pg == "Cs" and n >= 2:
        pts = np.zeros((n, 3), dtype=np.float64)
        x = 0.0
        pts[0, 1] = 0.05 * _typical_bond(zs, pair=(0, min(1, n - 1)))
        for i in range(1, n):
            bond = _typical_bond(zs, pair=(i - 1, i))
            x += bond
            pts[i, 0] = x
            pts[i, 1] = 0.08 * bond * (1 if i % 2 else -1)
        return pts
    return _mono_metal_ase_seed_positions(zs, pg)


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
    if dof == 1:
        c0, _ = _chamber_interior_axis(site, rng)
        flip = (rng.random() < 0.5) if sign is None else (sign < 0)
        return (-c0 if flip else c0) * float(scale)

    if chamber.size == 0:
        for _ in range(32):
            raw = rng.normal(size=3)
            cand = projector @ raw if projector.size else raw
            nrm = float(np.linalg.norm(cand))
            if nrm > 1e-8:
                return (cand / nrm) * float(scale)
        raise RuntimeError(
            f"Wyckoff site {getattr(site, 'label', '?')!r} produced a zero AU position"
        )

    c0, mu0 = _chamber_interior_axis(site, rng)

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


def _rescale_min_pairwise(xyz: np.ndarray, target_nn: float) -> np.ndarray:
    """Isotropically scale so the nearest-neighbor distance equals ``target_nn``."""
    if len(xyz) < 2:
        return xyz
    dmin = float(pdist(xyz).min())
    if dmin < 1e-12:
        raise RuntimeError("assembled positions have coincident atoms")
    return xyz * (float(target_nn) / dmin)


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
) -> tuple[float, float, list[tuple[int, int, float]]]:
    """Prim's MST over ``d_ij / cutoff_ij``; connected iff ``max_weight <= 1``."""
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    min_w = norm_dist_mat[0].copy()
    parent = np.zeros(n, dtype=np.intp)
    max_w = 0.0
    excess = 0.0
    bridges: list[tuple[int, int, float]] = []
    for _ in range(n - 1):
        masked = np.where(in_tree, np.inf, min_w)
        v = int(np.argmin(masked))
        w = float(masked[v])
        u = int(parent[v])
        in_tree[v] = True
        if w > max_w:
            max_w = w
        if w > 1.0:
            excess += w - 1.0
            bridges.append((u, v, w))
        row_v = norm_dist_mat[v]
        better = (~in_tree) & (row_v < min_w)
        min_w[better] = row_v[better]
        parent[better] = v
    return max_w, excess, bridges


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
    """Search AU radial scales so assembled orbits form one covalent component.

    Uses Weyl-chamber interior directions, shell-stratified initial radii, and
    Minimum Spanning Tree bridge + ``dmin``-pinch guided radial updates.
    Collects up to ``pool_size`` connected geometries across distinct angular
    trials so the caller can pick among them and retry finalization.
    """
    orbits = list(plan.orbits)
    free_orbits = [o for o in orbits if int(o.degrees_of_freedom) > 0]
    n_free = len(free_orbits)
    if n_free == 0:
        return []

    n = len(zs)
    radii = np.asarray([_covalent_radius_z(z) for z in zs], dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    bond_cutoffs = 1.2 * (radii[iu] + radii[ju])

    raw_free_idx_list: list[int] = []
    fi = 0
    for orbit in orbits:
        mult = int(orbit.multiplicity)
        if int(orbit.degrees_of_freedom) == 0:
            raw_free_idx_list.extend([-1] * mult)
        else:
            raw_free_idx_list.extend([fi] * mult)
            fi += 1
    raw_free_idx = np.asarray(raw_free_idx_list, dtype=np.intp)
    perm: np.ndarray | None = None
    reord_free_idx: np.ndarray | None = None

    lo = 0.2 * float(target_nn)
    hi = 5.5 * float(target_nn)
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
            unit = unit / float(np.linalg.norm(unit))
            directions.append(unit)
            free_dirs.append(unit)

        found_in_trial = False
        for init_i in range(3):
            if eval_budget is not None and eval_budget[0] <= 0:
                return pool
            base = _initial_free_scales(orbits, free_dirs, sites, target_nn, rng)
            if init_i == 0:
                scales = base
            elif init_i == 1:
                scales = 0.70 * base + 0.30 * float(np.median(base))
            else:
                scales = base * (0.65 + 0.70 * rng.random(n_free))
            best_scales = scales.copy()
            best_score = float("inf")
            best_bridges: list[tuple[int, int, float]] = []
            best_clash_orbits: tuple[int, int] = (-1, -1)
            best_scale_fac = 1.0
            best_radii_atom: np.ndarray | None = None
            best_conn_xyz: np.ndarray | None = None
            best_conn_compact = float("inf")
            post_conn_steps = 0

            for _step in range(scale_steps):
                if eval_budget is not None:
                    if eval_budget[0] <= 0:
                        if best_conn_xyz is not None:
                            pool.append(best_conn_xyz)
                        return pool
                    eval_budget[0] -= 1
                au_rows: list[np.ndarray] = []
                free_i = 0
                for direction in directions:
                    if direction is None:
                        au_rows.append(np.zeros(3, dtype=np.float64))
                    else:
                        au_rows.append(direction * float(scales[free_i]))
                        free_i += 1
                try:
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
                        reord_free_idx = raw_free_idx[perm]
                    reordered = raw[perm]
                    if n >= 2:
                        raw_d = pdist(reordered)
                        min_pair_k = int(np.argmin(raw_d))
                        dmin = float(raw_d[min_pair_k])
                        if dmin < 1e-12:
                            raise RuntimeError(
                                "assembled positions have coincident atoms"
                            )
                        scale_fac = float(target_nn) / dmin
                        xyz = reordered * scale_fac
                        scaled_d = raw_d * scale_fac
                        norm_d = scaled_d / bond_cutoffs
                        norm_mat = squareform(norm_d)
                        max_w, excess, bridges = _mst_bottleneck_and_bridges(
                            n, norm_mat
                        )
                        connected = max_w <= 1.0
                        compact = float(norm_d.mean())
                    else:
                        xyz = reordered
                        connected = True
                        excess = 0.0
                        compact = 0.0
                        bridges = []
                        min_pair_k = 0
                        scale_fac = 1.0
                except (RuntimeError, ValueError, SCGOValidationError):
                    if _step == 0:
                        break
                    scales = np.clip(
                        best_scales * (0.85 + 0.3 * rng.random(n_free)),
                        lo,
                        hi,
                    )
                    continue

                score = (0.0 if connected else (100.0 + 20.0 * excess)) + compact
                if score < best_score:
                    best_score = score
                    best_scales = scales.copy()
                    best_bridges = bridges
                    best_scale_fac = scale_fac
                    if n >= 2 and reord_free_idx is not None:
                        ci, cj = int(iu[min_pair_k]), int(ju[min_pair_k])
                        best_clash_orbits = (
                            int(reord_free_idx[ci]),
                            int(reord_free_idx[cj]),
                        )
                        centroid = xyz.mean(axis=0)
                        best_radii_atom = np.linalg.norm(xyz - centroid, axis=1)
                if connected:
                    if compact < best_conn_compact:
                        best_conn_compact = compact
                        best_conn_xyz = xyz.copy()
                    post_conn_steps += 1
                    if post_conn_steps >= 4:
                        break
                    scales = np.clip(
                        best_scales * (0.78 + 0.44 * rng.random(n_free)),
                        lo,
                        hi,
                    )
                    continue

                if best_conn_xyz is not None:
                    post_conn_steps += 1
                    if post_conn_steps >= 4:
                        break
                    scales = np.clip(
                        best_scales * (0.82 + 0.36 * rng.random(n_free)),
                        lo,
                        hi,
                    )
                    continue

                scales = best_scales.copy()
                if (
                    _step % 3 != 2
                    and best_bridges
                    and reord_free_idx is not None
                    and best_radii_atom is not None
                ):
                    co, cd = best_clash_orbits
                    if co == cd and co >= 0 and best_scale_fac > 1.12:
                        scales[co] *= min(best_scale_fac, 1.45) * (
                            0.97 + 0.08 * float(rng.random())
                        )
                    elif co != cd and best_scale_fac > 1.12:
                        if co == -1 and cd >= 0:
                            scales[cd] *= min(best_scale_fac, 1.35) * (
                                0.98 + 0.08 * float(rng.random())
                            )
                        elif cd == -1 and co >= 0:
                            scales[co] *= min(best_scale_fac, 1.35) * (
                                0.98 + 0.08 * float(rng.random())
                            )
                        elif co >= 0 and cd >= 0:
                            hi_o, lo_o = (
                                (co, cd) if scales[co] >= scales[cd] else (cd, co)
                            )
                            scales[hi_o] *= 1.14 + 0.08 * float(rng.random())
                            scales[lo_o] *= 0.88 + 0.06 * float(rng.random())
                    bu, bv, bw = max(best_bridges, key=lambda item: item[2])
                    ou, ov = int(reord_free_idx[bu]), int(reord_free_idx[bv])
                    ru, rv = float(best_radii_atom[bu]), float(best_radii_atom[bv])
                    o_in, o_out = (ou, ov) if ru < rv else (ov, ou)
                    pull = 1.0 / min(max(bw, 1.06), 1.45)
                    if o_out >= 0:
                        scales[o_out] *= pull * (0.96 + 0.08 * float(rng.random()))
                    if o_in >= 0 and o_in != o_out:
                        scales[o_in] *= min(1.20, (1.0 / pull) ** 0.5) * (
                            0.96 + 0.08 * float(rng.random())
                        )
                    scales = np.clip(scales, lo, hi)
                else:
                    scales = np.clip(
                        best_scales * (0.78 + 0.44 * rng.random(n_free)),
                        lo,
                        hi,
                    )
            if best_conn_xyz is not None:
                pool.append(best_conn_xyz)
                found_in_trial = True
                if len(pool) >= target_pool:
                    return pool
            if found_in_trial:
                break
    return pool


def _positions_look_connected(
    zs: Sequence[int],
    xyz: np.ndarray,
    *,
    factor: float = 1.2,
) -> bool:
    """Vectorized covalent-radii connectivity check."""
    n = len(zs)
    if n <= 1:
        return True
    pos = np.asarray(xyz, dtype=np.float64)
    if not np.all(np.isfinite(pos)):
        return False
    radii = np.asarray([_covalent_radius_z(int(z)) for z in zs], dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    dists = pdist(pos)
    bonded = dists <= float(factor) * (radii[iu] + radii[ju])
    return _is_graph_connected(n, iu[bonded], ju[bonded])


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
        rarity_score = int(round(1000.0 * penalty))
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
) -> Atoms:
    """Cell, center, PG check, optional validate, and symmetry tags."""
    atoms = Atoms(symbols=symbols, positions=xyz)
    atoms.set_cell([cell_side, cell_side, cell_side])
    atoms.center()
    sym = _ensure_assembled_point_group(zs, atoms, point_group, tol=tol)
    if not _positions_look_connected(zs, atoms.get_positions()):
        raise SCGOValidationError("assembled cluster is not connected")
    if validate_fn is not None and not validate_fn(atoms):
        raise SCGOValidationError("validate_fn rejected assembled cluster")
    if apply_tags:
        apply_symmetry_tags(atoms, sym, target_point_group=point_group, broken=False)
    return atoms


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
) -> Atoms | None:
    """Construct via ``wyckoff_plans`` + AU sampling, or ``None`` if exhausted."""
    pg = require_point_group_label(point_group)
    try:
        plans = list(molsymm.wyckoff_plans(pg, zs))
    except (RuntimeError, TypeError, ValueError):
        return None
    if not plans:
        return None

    sites = {str(s.label): s for s in molsymm.wyckoff_positions(pg)}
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
                xyz = _rescale_min_pairwise(raw[perm], target_nn)
                atoms = _finalize_symmetric_atoms(
                    zs,
                    symbols,
                    xyz,
                    pg,
                    cell_side=cell_side,
                    tol=tol,
                    validate_fn=validate_fn,
                    apply_tags=apply_tags,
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
    rng: Generator,
    point_group: str,
    *,
    tol: float,
    scale: float,
    max_attempts: int,
    ideal_seed: np.ndarray | None | object = _UNSET,
) -> tuple[Any, np.ndarray]:
    """Return ``(Analysis, xyz)`` with parent group ``point_group`` (or higher)."""
    n = len(zs)
    pg = require_point_group_label(point_group)
    last_err: Exception | None = None
    ideal = _ideal_seed_positions(zs, pg) if ideal_seed is _UNSET else ideal_seed

    def _iter_seeds() -> Iterator[np.ndarray]:
        if isinstance(ideal, np.ndarray):
            yield ideal
            for _ in range(min(8, max_attempts)):
                yield ideal + 0.02 * scale * rng.normal(size=ideal.shape)
        for _ in range(max_attempts):
            raw = rng.normal(size=(n, 3))
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            yield raw / norms * (0.5 * scale + scale * rng.random((n, 1)))

    for raw in _iter_seeds():
        try:
            analysis = molsymm.analyze(
                zs, np.asfortranarray(raw, dtype=np.float64), primary=float(tol)
            )
        except RuntimeError as exc:
            last_err = exc
            continue
        detected = normalize_point_group(str(analysis.point_group))
        subgroups = [normalize_point_group(s) or s for s in analysis.subgroups]
        xyz = np.asarray(raw, dtype=np.float64)
        if detected == pg:
            return analysis, xyz
        if pg in subgroups:
            analysis.select_subgroup(pg)
            return analysis, xyz
        last_err = RuntimeError(
            f"detected {detected!r}, need {pg!r} (or higher containing it)"
        )
    msg = f"Could not scaffold point group {pg!r} for {n} atoms"
    if last_err is not None:
        msg = f"{msg}: {last_err}"
    raise SCGOValidationError(msg)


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
    tol: float = 1e-3,
    max_attempts: int = 8,
    validate_fn: Callable[[Atoms], bool] | None = None,
    plan_budget_cap: int | None = 8,
    apply_tags: bool = False,
    enable_pack_search: bool = False,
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
    )


def build_symmetric_cluster(
    composition: list[str],
    point_group: str,
    rng: Generator,
    *,
    cell_side: float,
    tol: float = 1e-3,
    max_attempts: int = 50,
    displace_scale: float | None = None,
    validate_fn: Callable[[Atoms], bool] | None = None,
) -> Atoms:
    """Build a cluster with ``point_group`` via Wyckoff plans or SubgroupAssembly.

    Prefers libmolsymm 3.1+ ``wyckoff_plans`` + AU sampling + ``assemble``. When
    that yields no valid geometry (or no plans), falls back to ideal/ASE/random
    scaffolds and ``SubgroupAssembly`` piece rattling.
    """
    if not composition:
        return Atoms()

    pg = require_point_group_label(point_group)
    check_composition_compatible_with_point_group(len(composition), pg)

    symbols = list(composition)
    zs = _symbols_to_z(symbols)
    n = len(zs)
    scale = max(1.0, 0.6 * (n ** (1.0 / 3.0)) * 2.5)
    target_nn = _typical_bond(zs)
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
            rng,
            pg,
            tol=tol,
            scale=scale,
            max_attempts=max_attempts,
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
