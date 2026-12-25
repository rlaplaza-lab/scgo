"""Convex-hull adsorption site discovery for cluster and slab placement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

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
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import (
    gauss_reduce_2d_vectors,
    kabsch_rotation,
    normalize_or,
    perpendicular_unit,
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


_SITE_CACHE_MAX = 64
# Call-stack / placement-session cache: identical site-core geometries reuse Qhull.
_SITE_CANDIDATE_CACHE: BoundedLRUCache[
    object, dict[SiteType, list[SurfaceSiteCandidate]]
] = BoundedLRUCache(_SITE_CACHE_MAX)
# Planar-layer (graphene/graphite) hollow-site cache, keyed by raw positions,
# surface normal axis, cell bytes, and PBC so the periodic Voronoi branch is
# reproducible and reused across placement attempts per structure.
_PLANAR_SITE_CACHE: BoundedLRUCache[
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
] = BoundedLRUCache(_SITE_CACHE_MAX)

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


def _freeze_site_candidate(cand: SurfaceSiteCandidate) -> SurfaceSiteCandidate:
    anchor = np.array(cand.anchor, dtype=float, copy=True)
    normal = np.array(cand.normal, dtype=float, copy=True)
    anchor.setflags(write=False)
    normal.setflags(write=False)
    return SurfaceSiteCandidate(
        site_type=cand.site_type,
        anchor=anchor,
        normal=normal,
        site_index=cand.site_index,
    )


def _cached_sites(
    cache: BoundedLRUCache[Any, dict[SiteType, list[SurfaceSiteCandidate]]],
    key: Any,
    factory: Callable[[], dict[SiteType, list[SurfaceSiteCandidate]]],
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    cached = cache.get(key)
    if cached is None:
        frozen: dict[SiteType, list[SurfaceSiteCandidate]] = {
            st: [_freeze_site_candidate(c) for c in cands]
            for st, cands in factory().items()
        }
        cached = cache.put(key, frozen)
    return {st: list(cands) for st, cands in cached.items()}


def clear_surface_site_cache() -> None:
    """Drop cached hull and planar-layer site candidates (e.g. between sessions)."""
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
    ops_arr = np.asarray(ops, dtype=np.float64)  # (|G|, 3, 3)
    match_tol_sq = (float(tol) * 10.0) ** 2

    out = _empty_sites()
    for site_type, candidates in sites.items():
        if not candidates:
            continue
        kept: list[SurfaceSiteCandidate] = []
        seen_buf = np.empty((len(candidates), 3), dtype=np.float64)
        n_seen = 0
        for cand in candidates:
            anchor_f = to_frame(np.asarray(cand.anchor, dtype=np.float64))
            orbit = np.einsum("gij,j->gi", ops_arr, anchor_f)  # (|G|, 3)
            if n_seen > 0:
                diffs = orbit[:, None, :] - seen_buf[None, :n_seen, :]
                if bool(np.any(np.einsum("gki,gki->gk", diffs, diffs) <= match_tol_sq)):
                    continue
            seen_buf[n_seen] = anchor_f
            n_seen += 1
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
        order = [int(i) for i in np.argsort((pos - com) @ axis_u)]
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
        raw_perp = np.asarray(extent.normal, dtype=float)
        raw_perp = raw_perp - float(np.dot(raw_perp, axis_u)) * axis_u
        raw_perp_norm = float(np.linalg.norm(raw_perp))
        perp = (
            raw_perp / raw_perp_norm
            if raw_perp_norm > 1e-12
            else perpendicular_unit(axis_u)
        )
        if len(order) >= 2:
            for a, b in zip(order[:-1], order[1:], strict=True):
                mid = 0.5 * (pos[a] + pos[b])
                out["edge"].append(
                    SurfaceSiteCandidate(
                        site_type="edge",
                        anchor=mid,
                        normal=perp.copy(),
                    )
                )
                out["edge"].append(
                    SurfaceSiteCandidate(
                        site_type="edge",
                        anchor=mid.copy(),
                        normal=-perp,
                    )
                )
        return out

    if extent.kind == "planar":
        if any(bool(p) for p in core.get_pbc()):
            return out
        verts = [int(v) for v in extent.vertices]
        vert_set = set(verts)
        plane_n = normalize_or(extent.normal)
        if float(np.dot(plane_n, np.mean(pos[verts], axis=0) - com)) < 0.0:
            plane_n = -plane_n

        def _add_bilateral(
            st: SiteType, anchor: np.ndarray, site_index: int | None = None
        ) -> None:
            for sign in (1.0, -1.0):
                out[st].append(
                    SurfaceSiteCandidate(
                        site_type=st,
                        anchor=anchor.copy(),
                        normal=sign * plane_n,
                        site_index=site_index,
                    )
                )

        for i in range(n_core):
            if i in vert_set:
                out["vertex"].append(
                    SurfaceSiteCandidate(
                        site_type="vertex",
                        anchor=pos[i],
                        normal=normalize_or(pos[i] - com),
                        site_index=i,
                    )
                )
            else:
                _add_bilateral("vertex", pos[i], site_index=i)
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
            perimeter_edges = {(min(a, b), max(a, b)) for a, b in edge_iter}
            delaunay: Delaunay | None = None
            if n_core >= 4 and len(vert_set) < n_core:
                try:
                    delaunay = Delaunay(
                        np.column_stack([(pos - com) @ e1, (pos - com) @ e2])
                    )
                except QhullError:
                    delaunay = None
            planar_edge_pairs: set[tuple[int, int]] = set(perimeter_edges)
            if delaunay is not None:
                for i0, i1, i2 in (
                    tuple(int(x) for x in s) for s in delaunay.simplices
                ):
                    planar_edge_pairs.update(
                        (
                            (min(i0, i1), max(i0, i1)),
                            (min(i1, i2), max(i1, i2)),
                            (min(i0, i2), max(i0, i2)),
                        )
                    )
                    if (
                        float(
                            np.linalg.norm(
                                np.cross(pos[i1] - pos[i0], pos[i2] - pos[i0])
                            )
                        )
                        > 1e-8
                    ):
                        _add_bilateral("facet", np.mean(pos[[i0, i1, i2]], axis=0))
            else:
                _add_bilateral("facet", np.mean(pos[order], axis=0))
            for a, b in sorted(planar_edge_pairs):
                mid = 0.5 * (pos[a] + pos[b])
                if (a, b) in perimeter_edges:
                    out["edge"].append(
                        SurfaceSiteCandidate(
                            site_type="edge",
                            anchor=mid,
                            normal=normalize_or(mid - com),
                        )
                    )
                else:
                    _add_bilateral("edge", mid)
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
    periodic_dim: int
    inv: np.ndarray | None
    orig_inv: np.ndarray | None
    periodic_1d_vec: np.ndarray | None
    wrapped_proj: np.ndarray
    tiled: np.ndarray | None
    tree: cKDTree
    nn_dists: np.ndarray


def _planar_periodic_setup(
    layer: Atoms,
    pos: np.ndarray,
    axis: int,
) -> _PlanarPeriodicSetup:
    """Extract in-plane projection, optional 1D/2D periodic tiling, and cKDTree."""
    in_plane = [i for i in (0, 1, 2) if i != axis]
    proj = pos[:, in_plane]
    cell = np.asarray(layer.cell.array, dtype=float)
    orig_in_plane_cell = cell[np.ix_(in_plane, in_plane)]
    det = float(np.linalg.det(orig_in_plane_cell))
    pbc = np.asarray(layer.get_pbc(), dtype=bool)
    vec_norms = np.linalg.norm(orig_in_plane_cell, axis=1)
    eff_pbc_in = (
        bool(pbc[in_plane[0]]) and float(vec_norms[0]) > 1e-8,
        bool(pbc[in_plane[1]]) and float(vec_norms[1]) > 1e-8,
    )
    if eff_pbc_in[0] and eff_pbc_in[1]:
        if abs(det) > 1e-8:
            orig_inv = np.linalg.inv(orig_in_plane_cell)
            red_cell, _ = gauss_reduce_2d_vectors(orig_in_plane_cell)
            inv = np.linalg.inv(red_cell)
            wrapped_proj = _wrap_fractional_2d(proj @ inv) @ red_cell
            tiled = np.vstack(
                [wrapped_proj + s @ red_cell for s in _PERIODIC_SHIFTS_2D]
            )
            tree = cKDTree(tiled)
            nn_dists, _ = tree.query(wrapped_proj, k=2)
            return _PlanarPeriodicSetup(
                in_plane=in_plane,
                proj=proj,
                in_plane_cell=red_cell,
                orig_in_plane_cell=orig_in_plane_cell,
                periodic=True,
                periodic_dim=2,
                inv=inv,
                orig_inv=orig_inv,
                periodic_1d_vec=None,
                wrapped_proj=wrapped_proj,
                tiled=tiled,
                tree=tree,
                nn_dists=np.asarray(nn_dists, dtype=float),
            )
    elif eff_pbc_in[0] or eff_pbc_in[1]:
        p_idx = 0 if eff_pbc_in[0] else 1
        v_1d = orig_in_plane_cell[p_idx].copy()
        l_sq = float(np.dot(v_1d, v_1d))
        shifts_n = np.floor((proj @ v_1d) / l_sq)
        wrapped_proj = proj - shifts_n[:, None] * v_1d
        tiled = np.vstack([wrapped_proj + s * v_1d for s in (-1.0, 0.0, 1.0)])
        tree = cKDTree(tiled)
        nn_dists, _ = tree.query(wrapped_proj, k=2)
        return _PlanarPeriodicSetup(
            in_plane=in_plane,
            proj=proj,
            in_plane_cell=orig_in_plane_cell,
            orig_in_plane_cell=orig_in_plane_cell,
            periodic=True,
            periodic_dim=1,
            inv=None,
            orig_inv=None,
            periodic_1d_vec=v_1d,
            wrapped_proj=wrapped_proj,
            tiled=tiled,
            tree=tree,
            nn_dists=np.asarray(nn_dists, dtype=float),
        )
    tree = cKDTree(proj)
    if len(proj) >= 2:
        nn_dists_raw, _ = tree.query(proj, k=2)
        nn_dists = np.asarray(nn_dists_raw, dtype=float)
    else:
        nn_dists = np.full((len(proj), 2), np.inf, dtype=float)
        if len(proj) == 1:
            nn_dists[0, 0] = 0.0
    return _PlanarPeriodicSetup(
        in_plane=in_plane,
        proj=proj,
        in_plane_cell=orig_in_plane_cell,
        orig_in_plane_cell=orig_in_plane_cell,
        periodic=False,
        periodic_dim=0,
        inv=None,
        orig_inv=None,
        periodic_1d_vec=None,
        wrapped_proj=proj,
        tiled=None,
        tree=tree,
        nn_dists=nn_dists,
    )


def _planar_hollow_sites(
    layer: Atoms,
    *,
    surface_normal_axis: int,
    _pos: np.ndarray | None = None,
    _setup: _PlanarPeriodicSetup | None = None,
    _vor: Voronoi | None = None,
) -> list[SurfaceSiteCandidate]:
    """Hollow (3-fold/4-fold/6-fold) adsorption sites for a flat slab layer via Voronoi.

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
    if len(pos) == 0:
        return out
    setup = _planar_periodic_setup(layer, pos, axis) if _setup is None else _setup
    if not setup.periodic and len(pos) < 4:
        return out
    in_plane = setup.in_plane
    proj = setup.proj
    in_plane_cell = setup.in_plane_cell
    periodic = setup.periodic
    inv = setup.inv
    tiled = setup.tiled

    try:
        if setup.periodic_dim == 2 and inv is not None and tiled is not None:
            vor = Voronoi(tiled) if _vor is None else _vor
            frac = vor.vertices @ inv
            keep = np.all((frac >= -1e-7) & (frac < 1.0 + 1e-7), axis=1)
            kept_frac = _wrap_fractional_2d(frac[keep])
            vertices_query = kept_frac @ in_plane_cell
            if setup.orig_inv is not None:
                orig_frac = _wrap_fractional_2d(vertices_query @ setup.orig_inv)
                vertices = orig_frac @ setup.orig_in_plane_cell
            else:
                vertices = vertices_query
        elif (
            setup.periodic_dim == 1
            and setup.periodic_1d_vec is not None
            and tiled is not None
        ):
            vor = Voronoi(tiled) if _vor is None else _vor
            hull = Delaunay(tiled)
            inside = hull.find_simplex(vor.vertices) >= 0
            v_1d = setup.periodic_1d_vec
            l_sq = float(np.dot(v_1d, v_1d))
            t_vals = (vor.vertices @ v_1d) / l_sq
            in_strip = (t_vals >= -1e-7) & (t_vals < 1.0 + 1e-7)
            raw_v = vor.vertices[inside & in_strip]
            if len(raw_v) > 0:
                t_shift = np.floor((raw_v @ v_1d) / l_sq + 1e-7)
                vertices = raw_v - t_shift[:, None] * v_1d
            else:
                vertices = raw_v
            vertices_query = vertices
            kept_frac = None
        else:
            vor = Voronoi(proj) if _vor is None else _vor
            hull = Delaunay(proj)
            inside = hull.find_simplex(vor.vertices) >= 0
            vertices = vor.vertices[inside]
            vertices_query = vertices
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
    k_nn = min(3, len(tiled) if (periodic and tiled is not None) else n_atoms)
    raw_d, raw_i = tree.query(vertices_query, k=k_nn)
    nn3_dists = np.asarray(raw_d, dtype=float).reshape(len(vertices), k_nn)
    nn3_idx = np.asarray(raw_i, dtype=np.intp).reshape(len(vertices), k_nn)
    v_1d_unit_perp: np.ndarray | None = None
    v_1d_lsq = 0.0
    if setup.periodic_dim == 1 and setup.periodic_1d_vec is not None:
        v_1d = setup.periodic_1d_vec
        v_1d_lsq = float(np.dot(v_1d, v_1d))
        v_1d_unit_perp = np.array([-v_1d[1], v_1d[0]], dtype=float) / float(
            np.sqrt(v_1d_lsq)
        )

    for v_i, v in enumerate(vertices):
        if float(nn3_dists[v_i, 0]) < min_dist:
            continue
        nearest3 = (nn3_idx[v_i] % n_atoms) if periodic else nn3_idx[v_i]
        mean_axis = float(np.mean(axis_coords[nearest3]))
        if setup.periodic_dim == 2 and kept_frac is not None:
            key = _periodic_frac_dedup_key(kept_frac[v_i])
        elif (
            setup.periodic_dim == 1
            and setup.periodic_1d_vec is not None
            and v_1d_unit_perp is not None
        ):
            t_key = round(float((v @ setup.periodic_1d_vec) / v_1d_lsq) % 1.0, 6)
            if t_key >= 1.0:
                t_key = 0.0
            key = (t_key, round(float(v @ v_1d_unit_perp), 6))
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
    setup = _planar_periodic_setup(layer, pos, axis)
    if not setup.periodic and len(pos) < 2:
        return out

    symbols = layer.get_chemical_symbols()
    radii = np.array([get_covalent_radius(s) for s in symbols], dtype=float)
    cf = normalize_connectivity_factor(connectivity_factor)
    unique_species_radii = {
        str(sym): float(rad) for sym, rad in zip(symbols, radii, strict=True)
    }

    in_plane = setup.in_plane
    proj = setup.proj
    in_plane_cell = setup.in_plane_cell
    inv = setup.inv
    wrapped_proj = setup.wrapped_proj
    tree = setup.tree
    n_atoms = len(pos)
    vor_shared: Voronoi | None = None
    if (setup.periodic and setup.tiled is not None) or len(pos) >= 4:
        try:
            vor_shared = (
                Voronoi(setup.tiled)
                if (setup.periodic and setup.tiled is not None)
                else Voronoi(proj)
            )
        except QhullError:
            vor_shared = None

    max_bond_by_sym = {
        sym: max(
            pair_bond_threshold(rad, r_other, sym, sym_other, cf)
            for sym_other, r_other in unique_species_radii.items()
        )
        for sym, rad in unique_species_radii.items()
    }
    pdim = setup.periodic_dim
    is_2d = pdim == 2 and inv is not None and setup.tiled is not None
    is_1d = pdim == 1 and setup.periodic_1d_vec is not None and setup.tiled is not None
    v_1d = setup.periodic_1d_vec
    v_1d_lsq = float(np.dot(v_1d, v_1d)) if (is_1d and v_1d is not None) else 0.0
    query_pts = wrapped_proj if (is_2d or is_1d) else proj
    zero_shift = np.zeros(2, dtype=float)

    def _shift_vec(sx: int, sy: int) -> np.ndarray:
        if is_2d:
            return np.array([sx, sy], dtype=float) @ in_plane_cell
        if is_1d and v_1d is not None:
            return float(sx) * v_1d
        return zero_shift

    edges: set[tuple[int, int, int, int]] = set()

    def _maybe_add_edge(
        i: int, j: int, sx: int, sy: int, max_2d: float, allow_ridge: bool = False
    ) -> None:
        if j == i and sx == 0 and sy == 0:
            return
        d_2d = float(np.linalg.norm((query_pts[j] + _shift_vec(sx, sy)) - query_pts[i]))
        if d_2d > max_2d:
            return
        d_3d = float(np.hypot(d_2d, float(pos[j, axis] - pos[i, axis])))
        p_thresh = pair_bond_threshold(
            float(radii[i]), float(radii[j]), symbols[i], symbols[j], cf
        )
        if d_3d > (max(p_thresh, max_2d) if allow_ridge else p_thresh):
            return
        if i < j:
            key = (i, j, sx, sy)
        elif i > j:
            key = (j, i, -sx, -sy)
        else:
            key = (i, i, sx, sy) if (sx, sy) > (0, 0) else (i, i, -sx, -sy)
        edges.add(key)

    d_mins = setup.nn_dists[:, 1]
    valid_atoms = np.flatnonzero((d_mins > 0.0) & np.isfinite(d_mins))
    if len(valid_atoms) > 0:
        # Do not truncate below max_i_bond on mixed-species surfaces where a
        # short bond (e.g. O-H) would otherwise drop genuine metal-O bridges.
        query_radii = np.array(
            [
                max(max_bond_by_sym[symbols[int(i)]], float(d_mins[int(i)]) * 1.28)
                for i in valid_atoms
            ],
            dtype=float,
        )
        all_neighbors = tree.query_ball_point(query_pts[valid_atoms], r=query_radii)
        for idx_v, query_r, neighs in zip(
            valid_atoms, query_radii, all_neighbors, strict=True
        ):
            i = int(idx_v)
            qr = float(query_r)
            for raw_idx in neighs:
                if is_2d:
                    shift_idx, j = divmod(int(raw_idx), n_atoms)
                    sx = int(_PERIODIC_SHIFTS_2D[shift_idx, 0])
                    sy = int(_PERIODIC_SHIFTS_2D[shift_idx, 1])
                elif is_1d:
                    shift_idx, j = divmod(int(raw_idx), n_atoms)
                    sx, sy = shift_idx - 1, 0
                else:
                    j, sx, sy = int(raw_idx), 0, 0
                _maybe_add_edge(i, j, sx, sy, qr)

    # Voronoi-ridge dual bridges (e.g. fcc(110) long bridges at sqrt(2)*d_min)
    # while excluding zero-length diagonal ridges (fcc(100)) and 2nd-NN graphene pairs.
    if is_2d and vor_shared is not None:
        median_nn = float(np.median(setup.nn_dists[:, 1]))
        if median_nn > 0.0:
            center_tile = 4  # _PERIODIC_SHIFTS_2D[4] == [0, 0]
            for (p_a, p_b), rv in zip(
                vor_shared.ridge_points, vor_shared.ridge_vertices, strict=True
            ):
                if rv[0] < 0 or rv[1] < 0:
                    continue
                sa, ia = divmod(int(p_a), n_atoms)
                sb, ib = divmod(int(p_b), n_atoms)
                if sa != center_tile and sb != center_tile:
                    continue
                ridge_len = float(
                    np.linalg.norm(
                        vor_shared.vertices[rv[1]] - vor_shared.vertices[rv[0]]
                    )
                )
                if ridge_len < 0.15 * median_nn:
                    continue
                i, j, s_idx = (ia, ib, sb) if sa == center_tile else (ib, ia, sa)
                d_min_ij = max(
                    min(float(setup.nn_dists[i, 1]), float(setup.nn_dists[j, 1])),
                    1e-6,
                )
                _maybe_add_edge(
                    i,
                    j,
                    int(_PERIODIC_SHIFTS_2D[s_idx, 0]),
                    int(_PERIODIC_SHIFTS_2D[s_idx, 1]),
                    1.55 * d_min_ij,
                    allow_ridge=True,
                )

    orig_inv = setup.orig_inv
    for i, j, sx, sy in sorted(edges):
        mid_2d = 0.5 * (query_pts[i] + query_pts[j] + _shift_vec(sx, sy))
        if is_2d and orig_inv is not None:
            mid_2d = _wrap_fractional_2d(mid_2d @ orig_inv) @ setup.orig_in_plane_cell
        elif is_1d and v_1d is not None:
            mid_2d = mid_2d - np.floor((mid_2d @ v_1d) / v_1d_lsq + 1e-7) * v_1d
        midpoint = np.zeros(3, dtype=float)
        midpoint[in_plane] = mid_2d
        midpoint[axis] = 0.5 * (pos[i, axis] + pos[j, axis])
        out["edge"].append(
            SurfaceSiteCandidate(
                site_type="edge", anchor=midpoint, normal=normal.copy()
            )
        )

    # Hollow (facet) sites from the in-plane Voronoi vertices (reusing shared Voronoi).
    out["facet"] = _planar_hollow_sites(
        layer, surface_normal_axis=axis, _pos=pos, _setup=setup, _vor=vor_shared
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
        out[site_type] = [
            candidate
            for candidate in entries
            if float(candidate.normal[ax]) > tol
            and float(candidate.anchor[ax]) >= top_layer_z_min
        ]
    return out


def count_site_candidates(
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
) -> int:
    """Return total number of vertex/edge/facet candidates."""
    return sum(len(entries) for entries in sites.values())
