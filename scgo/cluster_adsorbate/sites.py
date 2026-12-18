"""Convex-hull adsorption site discovery for cluster and slab placement."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers as _symbol_to_z
from scipy.spatial import Delaunay, QhullError, Voronoi, cKDTree

from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.geometry_helpers import resolve_cluster_extent
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    connectivity_factor_cache_key,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.geometry_math import (
    gauss_reduce_2d_vectors,
    kabsch_rotation,
    normalize_or,
)
from scgo.utils.logging import get_logger
from scgo.utils.validation import validate_surface_normal_axis

logger = get_logger(__name__)

SiteType = Literal["vertex", "edge", "facet"]


@dataclass(frozen=True)
class SurfaceSiteCandidate:
    site_type: SiteType
    anchor: np.ndarray
    normal: np.ndarray
    site_index: int | None = None  # atom index when ``anchor`` is that atom's position


# Call-stack / placement-session cache: identical site-core geometries reuse Qhull.
_SITE_CANDIDATE_CACHE: dict[object, dict[SiteType, list[SurfaceSiteCandidate]]] = {}
# Planar-layer (graphene/graphite) hollow-site cache, keyed by raw positions,
# surface normal axis, cell bytes, and PBC so the periodic Voronoi branch is
# reproducible and reused across placement attempts per structure.
_PLANAR_SITE_CACHE: dict[
    tuple[
        tuple[int, ...],
        bytes,
        tuple[int, ...],
        int,
        bytes,
        tuple[bool, ...],
        object,
    ],
    dict[SiteType, list[SurfaceSiteCandidate]],
] = {}
_SITE_CACHE_LOCK = threading.Lock()
_SITE_CACHE_MAX = 64

_PERIODIC_SHIFTS_2D = np.array(
    [
        [-1, -1],
        [-1, 0],
        [-1, 1],
        [0, -1],
        [0, 0],
        [0, 1],
        [1, -1],
        [1, 0],
        [1, 1],
    ],
    dtype=float,
)
_OCTAHEDRAL_AXES = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)


def _empty_sites() -> dict[SiteType, list[SurfaceSiteCandidate]]:
    return {"vertex": [], "edge": [], "facet": []}


def _planar_cache_key(
    layer: Atoms,
    axis: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> tuple[
    tuple[int, ...],
    bytes,
    tuple[int, ...],
    int,
    bytes,
    tuple[bool, ...],
    object,
]:
    """Cache key for a planar layer: raw positions, atomic numbers, axis, cell, PBC, and connectivity factor."""
    pos = np.ascontiguousarray(layer.get_positions(), dtype=np.float64)
    zs = tuple(int(z) for z in layer.get_atomic_numbers())
    cell = np.ascontiguousarray(layer.cell.array, dtype=np.float64)
    pbc = tuple(bool(p) for p in layer.get_pbc())
    cf_key = connectivity_factor_cache_key(
        normalize_connectivity_factor(connectivity_factor)
    )
    return (pos.shape, pos.tobytes(), zs, int(axis), cell.tobytes(), pbc, cf_key)


def _cached_sites(cache, key, factory):
    with _SITE_CACHE_LOCK:
        cached = cache.get(key)
        if cached is not None:
            return cached
    result = factory()
    with _SITE_CACHE_LOCK:
        cached = cache.get(key)
        if cached is not None:
            return cached
        if len(cache) >= _SITE_CACHE_MAX:
            # Drop the oldest inserted entry (dicts preserve insertion order).
            cache.pop(next(iter(cache)))
        cache[key] = result
        return result


def clear_surface_site_cache() -> None:
    """Drop cached hull and planar-layer site candidates (e.g. between sessions)."""
    with _SITE_CACHE_LOCK:
        _SITE_CANDIDATE_CACHE.clear()
        _PLANAR_SITE_CACHE.clear()


def get_or_compute_surface_site_candidates(
    core: Atoms,
    *,
    dedupe_symmetry_orbits: bool = False,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Return surface sites for ``core``, caching by geometry, PBC, and options.

    When ``dedupe_symmetry_orbits`` is True, keep one candidate per core
    point-group orbit. Off by default (no target point group).
    """
    pos = np.ascontiguousarray(core.get_positions(), dtype=np.float64)
    key = (
        pos.shape,
        pos.tobytes(),
        tuple(bool(p) for p in core.get_pbc()),
        tuple(int(z) for z in core.get_atomic_numbers())
        if dedupe_symmetry_orbits
        else None,
        bool(dedupe_symmetry_orbits),
        float(symmetry_tol),
    )

    def _compute() -> dict[SiteType, list[SurfaceSiteCandidate]]:
        raw = compute_surface_site_candidates(core)
        if not dedupe_symmetry_orbits:
            return raw
        return dedupe_sites_by_point_group_orbits(raw, core, tol=symmetry_tol)

    return _cached_sites(_SITE_CANDIDATE_CACHE, key, _compute)


def _core_to_analysis_frame(
    core: Atoms, *, tol: float
) -> tuple[list[np.ndarray], Callable[[np.ndarray], np.ndarray]] | None:
    """Return ``(operations, to_frame)`` for ``core``, or ``None`` if C1/failed."""
    zs = [int(_symbol_to_z[s]) for s in core.get_chemical_symbols()]
    pos = np.asarray(core.get_positions(), dtype=np.float64)
    try:
        import molsymm  # orbit dedupe only; sites is on the GO import path

        analysis = molsymm.analyze(zs, pos, primary=float(tol))
    except (ImportError, RuntimeError) as exc:
        logger.debug("Point-group site deduplication skipped: %s", exc)
        return None
    if int(analysis.order) <= 1:
        return None
    frame = np.asarray(analysis.frame_xyz, dtype=np.float64)
    com = np.mean(pos, axis=0)
    centered = pos - com
    if frame.shape != centered.shape:
        return None
    rot = kabsch_rotation(frame, centered)
    ops = [np.asarray(R, dtype=np.float64) for R in analysis.operations]
    return ops, lambda x: (x - com) @ rot.T


def dedupe_sites_by_point_group_orbits(
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
    core: Atoms,
    *,
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Keep one site per symmetry orbit under the core point group.

    ``C1`` / failed analysis leaves the candidate lists unchanged.
    """
    if len(core) < 2:
        return sites
    mapped = _core_to_analysis_frame(core, tol=tol)
    if mapped is None:
        return sites
    ops, to_frame = mapped
    match_tol = float(tol) * 10.0

    out = _empty_sites()
    for site_type, candidates in sites.items():
        kept: list[SurfaceSiteCandidate] = []
        seen: list[np.ndarray] = []
        for cand in candidates:
            anchor_f = to_frame(np.asarray(cand.anchor, dtype=np.float64))
            orbit = [op @ anchor_f for op in ops]
            if any(
                float(np.linalg.norm(img - prev)) <= match_tol
                for prev in seen
                for img in orbit
            ):
                continue
            seen.append(anchor_f)
            kept.append(cand)
        out[site_type] = kept
    return out


def compute_surface_site_candidates(
    core: Atoms,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Build vertex/edge/facet sites deterministically for any ``N >= 1`` core.

    Periodic planar slabs stay empty here so callers use
    :func:`planar_layer_site_candidates` (2.5D periodic Voronoi hollows).
    """
    out = _empty_sites()
    n_core = len(core)
    if n_core == 0:
        return out
    has_pbc = any(bool(p) for p in core.get_pbc())
    if has_pbc and n_core < 4:
        return out

    pos = core.get_positions()
    if n_core == 1:
        anchor0 = pos[0].copy()
        for normal in _OCTAHEDRAL_AXES:
            out["vertex"].append(
                SurfaceSiteCandidate(
                    site_type="vertex",
                    anchor=anchor0.copy(),
                    normal=normal.copy(),
                    site_index=0,
                )
            )
        return out

    com = np.mean(pos, axis=0)
    extent = resolve_cluster_extent(pos)

    if extent.kind == "linear" and extent.axis is not None:
        axis_u = normalize_or(extent.axis)
        for vidx in extent.vertices:
            anchor = pos[int(vidx)]
            outward = normalize_or(anchor - com)
            normal = -axis_u if float(np.dot(outward, axis_u)) < 0.0 else axis_u
            out["vertex"].append(
                SurfaceSiteCandidate(
                    site_type="vertex",
                    anchor=anchor,
                    normal=normal,
                    site_index=int(vidx),
                )
            )
        if len(extent.vertices) >= 2:
            i0, i1 = int(extent.vertices[0]), int(extent.vertices[1])
            mid = 0.5 * (pos[i0] + pos[i1])
            out["edge"].append(
                SurfaceSiteCandidate(
                    site_type="edge",
                    anchor=mid,
                    normal=normalize_or(extent.normal),
                )
            )
        return out

    if extent.kind == "planar":
        if any(bool(p) for p in core.get_pbc()):
            return out
        verts = [int(v) for v in extent.vertices]
        plane_n = normalize_or(extent.normal)
        if float(np.dot(plane_n, np.mean(pos[verts], axis=0) - com)) < 0.0:
            plane_n = -plane_n
        for vidx in verts:
            anchor = pos[vidx]
            out["vertex"].append(
                SurfaceSiteCandidate(
                    site_type="vertex",
                    anchor=anchor,
                    normal=normalize_or(anchor - com),
                    site_index=int(vidx),
                )
            )
        if len(verts) >= 2:
            ref = np.array([1.0, 0.0, 0.0])
            if abs(float(np.dot(ref, plane_n))) > 0.9:
                ref = np.array([0.0, 1.0, 0.0])
            e1 = normalize_or(np.cross(plane_n, ref))
            e2 = normalize_or(np.cross(plane_n, e1))
            centered = pos[verts] - com
            order = [
                verts[i] for i in np.argsort(np.arctan2(centered @ e2, centered @ e1))
            ]
            edge_iter = (
                [(order[0], order[1])]
                if len(order) == 2
                else list(zip(order, order[1:] + order[:1], strict=True))
            )
            for a, b in edge_iter:
                mid = 0.5 * (pos[a] + pos[b])
                out["edge"].append(
                    SurfaceSiteCandidate(
                        site_type="edge",
                        anchor=mid,
                        normal=normalize_or(mid - com),
                    )
                )
            facet_anchor = np.mean(pos[order], axis=0)
            out["facet"].append(
                SurfaceSiteCandidate(
                    site_type="facet",
                    anchor=facet_anchor,
                    normal=plane_n,
                )
            )
            out["facet"].append(
                SurfaceSiteCandidate(
                    site_type="facet",
                    anchor=facet_anchor,
                    normal=-plane_n,
                )
            )
        return out

    hull = extent.hull
    if hull is None:
        return out

    for vidx in np.asarray(hull.vertices, dtype=np.intp):
        anchor = pos[int(vidx)]
        out["vertex"].append(
            SurfaceSiteCandidate(
                site_type="vertex",
                anchor=anchor,
                normal=normalize_or(anchor - com),
                site_index=int(vidx),
            )
        )

    edge_pairs: set[tuple[int, int]] = set()
    for simplex in hull.simplices:
        i, j, k = int(simplex[0]), int(simplex[1]), int(simplex[2])
        edge_pairs.add((min(i, j), max(i, j)))
        edge_pairs.add((min(j, k), max(j, k)))
        edge_pairs.add((min(i, k), max(i, k)))
    for i, j in sorted(edge_pairs):
        mid = 0.5 * (pos[i] + pos[j])
        out["edge"].append(
            SurfaceSiteCandidate(
                site_type="edge", anchor=mid, normal=normalize_or(mid - com)
            )
        )

    for simplex in hull.simplices:
        tri = pos[np.asarray(simplex, dtype=np.intp)]
        centroid = np.mean(tri, axis=0)
        normal = normalize_or(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        if float(np.dot(normal, centroid - com)) < 0.0:
            normal = -normal
        out["facet"].append(
            SurfaceSiteCandidate(site_type="facet", anchor=centroid, normal=normal)
        )
    return out


def _wrap_fractional_2d(frac: np.ndarray) -> np.ndarray:
    wrapped = np.mod(frac, 1.0)
    wrapped[wrapped >= 1.0] = 0.0
    return wrapped


def _periodic_frac_dedup_key(
    frac: np.ndarray, decimals: int = 6
) -> tuple[float, float]:
    r0 = round(float(frac[0]) % 1.0, decimals)
    r1 = round(float(frac[1]) % 1.0, decimals)
    if r0 >= 1.0:
        r0 = 0.0
    if r1 >= 1.0:
        r1 = 0.0
    return (r0, r1)


@dataclass(frozen=True)
class _PlanarPeriodicSetup:
    in_plane: list[int]
    proj: np.ndarray
    in_plane_cell: np.ndarray
    orig_in_plane_cell: np.ndarray
    periodic: bool
    inv: np.ndarray | None
    orig_inv: np.ndarray | None
    wrapped_proj: np.ndarray
    tiled: np.ndarray | None
    tree: cKDTree
    nn_dists: np.ndarray


def _planar_periodic_setup(
    layer: Atoms,
    pos: np.ndarray,
    axis: int,
) -> _PlanarPeriodicSetup:
    """Extract in-plane projection, optional Gauss-reduced 3x3 periodic tiling, and cKDTree."""
    in_plane = [i for i in (0, 1, 2) if i != axis]
    proj = pos[:, in_plane]
    cell = np.asarray(layer.cell.array, dtype=float)
    orig_in_plane_cell = cell[np.ix_(in_plane, in_plane)]
    det = float(np.linalg.det(orig_in_plane_cell))
    pbc = np.asarray(layer.get_pbc(), dtype=bool)
    periodic = bool(pbc[in_plane[0]] and pbc[in_plane[1]]) and abs(det) > 1e-8
    if not periodic:
        tree = cKDTree(proj)
        nn_dists, _ = tree.query(proj, k=2)
        return _PlanarPeriodicSetup(
            in_plane=in_plane,
            proj=proj,
            in_plane_cell=orig_in_plane_cell,
            orig_in_plane_cell=orig_in_plane_cell,
            periodic=False,
            inv=None,
            orig_inv=None,
            wrapped_proj=proj,
            tiled=None,
            tree=tree,
            nn_dists=np.asarray(nn_dists, dtype=float),
        )
    orig_inv = np.linalg.inv(orig_in_plane_cell)
    red_cell, _ = gauss_reduce_2d_vectors(orig_in_plane_cell)
    inv = np.linalg.inv(red_cell)
    wrapped_proj = _wrap_fractional_2d(proj @ inv) @ red_cell
    tiled = np.vstack([wrapped_proj + s @ red_cell for s in _PERIODIC_SHIFTS_2D])
    tree = cKDTree(tiled)
    nn_dists, _ = tree.query(wrapped_proj, k=2)
    return _PlanarPeriodicSetup(
        in_plane=in_plane,
        proj=proj,
        in_plane_cell=red_cell,
        orig_in_plane_cell=orig_in_plane_cell,
        periodic=True,
        inv=inv,
        orig_inv=orig_inv,
        wrapped_proj=wrapped_proj,
        tiled=tiled,
        tree=tree,
        nn_dists=np.asarray(nn_dists, dtype=float),
    )


def _planar_hollow_sites(
    layer: Atoms,
    *,
    surface_normal_axis: int,
    _pos: np.ndarray | None = None,
    _setup: _PlanarPeriodicSetup | None = None,
) -> list[SurfaceSiteCandidate]:
    """Hollow (3-fold) adsorption sites for a flat slab layer via Voronoi.

    A planar layer (graphene/graphite top) has no 3D convex hull, but its hollow
    sites are the vertices of the in-plane Voronoi diagram. For fully-periodic
    in-plane directions with a non-degenerate in-plane cell, the points are
    wrapped into fractional ``[0, 1)`` and tiled over a 3×3 image block so
    periodic Voronoi vertices and nearest-atom heights stay exact even on
    shifted or buckled slabs. Otherwise the Voronoi is built on the raw points
    and only vertices inside the in-plane convex hull are kept.

    Candidate vertices closer than half the median in-plane nearest-neighbor
    spacing to any atom are dropped (they overlap an on-top / bridge site), and
    the 3 nearest in-plane atoms set the hollow anchor's out-of-plane coordinate
    (mean of their ``surface_normal_axis`` coordinates). Degenerate / collinear
    inputs (``< 4`` points) raise ``QhullError`` and yield no hollow sites.

    Args:
        layer: Planar slab-layer Atoms (positions used for the in-plane diagram).
        surface_normal_axis: Cartesian axis index for the outward surface normal.

    Returns:
        A list of ``facet`` (hollow) ``SurfaceSiteCandidate`` entries, each with a
        ``+axis`` outward normal.
    """
    axis = validate_surface_normal_axis(int(surface_normal_axis))
    out: list[SurfaceSiteCandidate] = []
    pos = np.asarray(layer.get_positions(), dtype=float) if _pos is None else _pos
    if len(pos) < 4:
        return out
    setup = _planar_periodic_setup(layer, pos, axis) if _setup is None else _setup
    in_plane = setup.in_plane
    proj = setup.proj
    in_plane_cell = setup.in_plane_cell
    periodic = setup.periodic
    inv = setup.inv
    tiled = setup.tiled

    try:
        if periodic and inv is not None and tiled is not None:
            vor = Voronoi(tiled)
            frac = vor.vertices @ inv
            keep = np.all((frac >= -1e-7) & (frac < 1.0 + 1e-7), axis=1)
            kept_frac = _wrap_fractional_2d(frac[keep])
            vertices_red = kept_frac @ in_plane_cell
            if setup.orig_inv is not None:
                orig_frac = _wrap_fractional_2d(vertices_red @ setup.orig_inv)
                vertices = orig_frac @ setup.orig_in_plane_cell
            else:
                vertices = vertices_red
        else:
            vor = Voronoi(proj)
            hull = Delaunay(proj)
            inside = hull.find_simplex(vor.vertices) >= 0
            vertices = vor.vertices[inside]
            kept_frac = None
    except QhullError:
        # Degenerate / collinear point set: no hollow sites.
        return out

    if len(vertices) == 0:
        return out

    # Median in-plane nearest-neighbor spacing sets the on-top/bridge overlap floor.
    n_atoms = len(proj)
    tree = setup.tree
    median_nn = float(np.median(setup.nn_dists[:, 1]))
    min_dist = 0.5 * median_nn
    if min_dist <= 0.0:
        return out

    axis_coords = pos[:, axis]
    normal = np.zeros(3, dtype=float)
    normal[axis] = 1.0
    seen: set[tuple[float, float]] = set()
    k_nn = min(3, n_atoms)
    raw_d, raw_i = tree.query(vertices if not periodic else vertices_red, k=k_nn)
    nn3_dists = np.asarray(raw_d, dtype=float).reshape(len(vertices), k_nn)
    nn3_idx = np.asarray(raw_i, dtype=np.intp).reshape(len(vertices), k_nn)
    for v_i, v in enumerate(vertices):
        if float(nn3_dists[v_i, 0]) < min_dist:
            continue
        nearest3 = (nn3_idx[v_i] % n_atoms) if periodic else nn3_idx[v_i]
        mean_axis = float(np.mean(axis_coords[nearest3]))
        if periodic and kept_frac is not None:
            key = _periodic_frac_dedup_key(kept_frac[v_i])
        else:
            key = (round(float(v[0]), 6), round(float(v[1]), 6))
        if key in seen:
            continue
        seen.add(key)
        anchor = np.zeros(3, dtype=float)
        anchor[in_plane] = v
        anchor[axis] = mean_axis
        out.append(
            SurfaceSiteCandidate(site_type="facet", anchor=anchor, normal=normal.copy())
        )
    return out


def planar_layer_site_candidates(
    layer: Atoms,
    *,
    surface_normal_axis: int = 2,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Build atom-, bond-midpoint and hollow sites for a slab layer via 2.5D Voronoi.

    Uses each atom as a vertex (on-top) site, covalently bonded first-shell
    midpoints as edge (bridge) sites, and in-plane Voronoi vertices as facet
    (hollow) sites, all with the outward surface normal along ``surface_normal_axis``.
    """
    out = _empty_sites()
    if len(layer) == 0:
        return out
    axis = validate_surface_normal_axis(int(surface_normal_axis))
    normal = np.zeros(3, dtype=float)
    normal[axis] = 1.0
    pos = np.asarray(layer.get_positions(), dtype=float)
    for i, anchor in enumerate(pos):
        out["vertex"].append(
            SurfaceSiteCandidate(
                site_type="vertex",
                anchor=anchor.copy(),
                normal=normal.copy(),
                site_index=i,
            )
        )
    if len(pos) < 2:
        return out

    symbols = layer.get_chemical_symbols()
    radii = np.array([get_covalent_radius(s) for s in symbols], dtype=float)
    cf = normalize_connectivity_factor(connectivity_factor)
    unique_species_radii = {
        str(sym): float(rad) for sym, rad in zip(symbols, radii, strict=True)
    }

    setup = _planar_periodic_setup(layer, pos, axis)
    in_plane = setup.in_plane
    proj = setup.proj
    in_plane_cell = setup.in_plane_cell
    inv = setup.inv
    wrapped_proj = setup.wrapped_proj
    tree = setup.tree
    n_atoms = len(pos)
    if setup.periodic and inv is not None and setup.tiled is not None:
        periodic_edges: set[tuple[int, int, int, int]] = set()
        for i in range(n_atoms):
            d_min = float(setup.nn_dists[i, 1])
            if d_min <= 0.0:
                continue
            max_i_bond = max(
                pair_bond_threshold(float(radii[i]), r_other, symbols[i], sym_other, cf)
                for sym_other, r_other in unique_species_radii.items()
            )
            query_r = min(max(max_i_bond, d_min * 1.05), d_min * 1.28)
            for tiled_idx in tree.query_ball_point(wrapped_proj[i], r=query_r):
                shift_idx, j = divmod(int(tiled_idx), n_atoms)
                sx = int(_PERIODIC_SHIFTS_2D[shift_idx, 0])
                sy = int(_PERIODIC_SHIFTS_2D[shift_idx, 1])
                if j == i and sx == 0 and sy == 0:
                    continue
                shift_vec = np.array([sx, sy], dtype=float) @ in_plane_cell
                d_2d = float(
                    np.linalg.norm((wrapped_proj[j] + shift_vec) - wrapped_proj[i])
                )
                d_3d = float(np.hypot(d_2d, float(pos[j, axis] - pos[i, axis])))
                p_thresh = pair_bond_threshold(
                    float(radii[i]), float(radii[j]), symbols[i], symbols[j], cf
                )
                if d_3d > p_thresh or d_2d > d_min * 1.28:
                    continue
                if i < j:
                    edge_key = (i, j, sx, sy)
                elif i > j:
                    edge_key = (j, i, -sx, -sy)
                else:
                    edge_key = (i, i, sx, sy) if (sx, sy) > (0, 0) else (i, i, -sx, -sy)
                periodic_edges.add(edge_key)
        for i, j, sx, sy in sorted(periodic_edges):
            shift_vec = np.array([sx, sy], dtype=float) @ in_plane_cell
            mid_2d = 0.5 * (wrapped_proj[i] + wrapped_proj[j] + shift_vec)
            if setup.orig_inv is not None:
                mid_wrapped = (
                    _wrap_fractional_2d(mid_2d @ setup.orig_inv)
                    @ setup.orig_in_plane_cell
                )
            else:
                mid_wrapped = _wrap_fractional_2d(mid_2d @ inv) @ in_plane_cell
            midpoint = np.zeros(3, dtype=float)
            midpoint[in_plane] = mid_wrapped
            midpoint[axis] = 0.5 * (pos[i, axis] + pos[j, axis])
            out["edge"].append(
                SurfaceSiteCandidate(
                    site_type="edge", anchor=midpoint, normal=normal.copy()
                )
            )
    else:
        nn_pairs: set[tuple[int, int]] = set()
        for i in range(n_atoms):
            d_min = float(setup.nn_dists[i, 1])
            if d_min <= 0.0:
                continue
            max_i_bond = max(
                pair_bond_threshold(float(radii[i]), r_other, symbols[i], sym_other, cf)
                for sym_other, r_other in unique_species_radii.items()
            )
            query_r = min(max(max_i_bond, d_min * 1.05), d_min * 1.28)
            for j in tree.query_ball_point(proj[i], r=query_r):
                j_int = int(j)
                if j_int == i:
                    continue
                d_3d = float(np.linalg.norm(pos[j_int] - pos[i]))
                p_thresh = pair_bond_threshold(
                    float(radii[i]),
                    float(radii[j_int]),
                    symbols[i],
                    symbols[j_int],
                    cf,
                )
                if d_3d > p_thresh:
                    continue
                nn_pairs.add((min(i, j_int), max(i, j_int)))
        for i, j in sorted(nn_pairs):
            midpoint = 0.5 * (pos[i] + pos[j])
            out["edge"].append(
                SurfaceSiteCandidate(
                    site_type="edge", anchor=midpoint, normal=normal.copy()
                )
            )

    # Hollow (facet) sites from the in-plane Voronoi vertices.
    out["facet"] = _planar_hollow_sites(
        layer, surface_normal_axis=axis, _pos=pos, _setup=setup
    )
    return out


def get_or_compute_planar_layer_site_candidates(
    layer: Atoms,
    *,
    surface_normal_axis: int = 2,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Return planar-layer sites for ``layer``, caching by geometry + species + axis + PBC + cf.

    Hollow-site computation builds a (possibly tiled) Voronoi diagram, which is
    expensive when called once per placement attempt (up to ~1000/structure). The
    cache reuses the result for identical layer geometry, species, axis, in-plane
    cell, PBC, and connectivity factor, with the same ``_SITE_CACHE_MAX`` eviction
    policy as the hull cache.
    """
    key = _planar_cache_key(layer, surface_normal_axis, connectivity_factor)
    return _cached_sites(
        _PLANAR_SITE_CACHE,
        key,
        lambda: planar_layer_site_candidates(
            layer,
            surface_normal_axis=surface_normal_axis,
            connectivity_factor=connectivity_factor,
        ),
    )


def filter_sites_to_outward(
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
    *,
    axis: int,
    top_layer_z_min: float,
    tol: float = 0.35,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Keep only candidates whose normal points into the unobstructed upward cone."""
    ax = validate_surface_normal_axis(int(axis))
    out = _empty_sites()
    for site_type, entries in sites.items():
        kept = [
            candidate
            for candidate in entries
            if float(candidate.normal[ax]) > tol
            and float(candidate.anchor[ax]) >= top_layer_z_min
        ]
        out[site_type] = kept
    if count_site_candidates(out) == 0 and tol > 1e-6:
        for site_type, entries in sites.items():
            out[site_type] = [
                candidate
                for candidate in entries
                if float(candidate.normal[ax]) > 1e-6
                and float(candidate.anchor[ax]) >= top_layer_z_min
            ]
    return out


def count_site_candidates(
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
) -> int:
    """Return total number of vertex/edge/facet candidates."""
    return sum(len(entries) for entries in sites.values())
