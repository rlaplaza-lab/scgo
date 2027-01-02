"""Convex-hull adsorption site discovery for cluster and slab placement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers as _symbol_to_z
from scipy.spatial import Delaunay, QhullError, Voronoi, cKDTree

from scgo.constants import DEFAULT_SYMMETRY_TOL, orbit_off_manifold_threshold
from scgo.initialization.atomic_radii import covalent_radii_array
from scgo.initialization.geometry_helpers import (
    is_cluster_connected,
    resolve_cluster_extent,
)
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.surface.layers import slab_exposed_top_layer_indices
from scgo.symmetry._frames import fit_world_frame
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_matrix,
    connectivity_factor_cache_key,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.cache import BoundedLRUCache, atoms_geometry_cache_key
from scgo.utils.geometry_math import (
    WRAP_EPS,
    atoms_has_periodic_cell,
    get_reduced_2d_cell,
    normalize_or,
    perpendicular_unit,
    unwrap_connected_pbc,
    wrap_fractional_coords,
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
_HOLLOW_MIN_NN_FRACTION = 0.5
_BRIDGE_NN_QUERY_SCALE = 1.28
_VORONOI_RIDGE_MIN_FRACTION = 0.15
_VORONOI_RIDGE_MAX_NN_SCALE = 1.55
_ZERO_SHIFT_2D = np.zeros(2, dtype=float)
# Call-stack / placement-session cache: identical site-core geometries reuse Qhull.
_SITE_CANDIDATE_CACHE: BoundedLRUCache[
    object, dict[SiteType, list[SurfaceSiteCandidate]]
] = BoundedLRUCache(_SITE_CACHE_MAX)
# Planar-layer (graphene/graphite) hollow-site cache, keyed by geometry, axis, and cf.
_PLANAR_SITE_CACHE: BoundedLRUCache[
    tuple[Any, ...],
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


def empty_site_candidates() -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Return an empty ``vertex`` / ``edge`` / ``facet`` site-candidate dict."""
    return {"vertex": [], "edge": [], "facet": []}


def _planar_cache_key(
    layer: Atoms,
    axis: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> tuple[Any, ...]:
    """Cache key for a planar layer: geometry, species, cell/PBC, axis, and connectivity factor."""
    cf_key = connectivity_factor_cache_key(
        normalize_connectivity_factor(connectivity_factor)
    )
    return (atoms_geometry_cache_key(layer), int(axis), cf_key)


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
    key = (
        atoms_geometry_cache_key(core, include_species=True),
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
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray] | None:
    """Return ``(operations, center, q_mat)`` for ``core``, or ``None`` if C1/failed."""
    zs = [int(_symbol_to_z[s]) for s in core.get_chemical_symbols()]
    pos = np.asarray(core.get_positions(), dtype=np.float64)
    try:
        import molsymm  # orbit dedupe only; sites is on the GO import path

        analysis = molsymm.analyze(zs, pos, primary=float(tol))
    except RuntimeError as exc:
        logger.warning("Point-group site deduplication failed: %s", exc)
        return None
    if int(analysis.order) <= 1:
        return None
    frame = np.asarray(analysis.frame_xyz, dtype=np.float64)
    if frame.shape != pos.shape:
        return None
    q_mat, center = fit_world_frame(frame, pos)
    ops = [np.asarray(R, dtype=np.float64) for R in analysis.operations]
    return ops, center, q_mat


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
    ops, center, q_mat = mapped
    ops_arr = np.asarray(ops, dtype=np.float64)  # (|G|, 3, 3)
    match_tol = orbit_off_manifold_threshold(float(tol))
    match_tol_sq = match_tol * match_tol
    normal_tol_sq = min(match_tol, 0.2) ** 2

    out = empty_site_candidates()
    for site_type, candidates in sites.items():
        if not candidates:
            continue
        kept: list[SurfaceSiteCandidate] = []
        seen_anchor = np.empty((len(candidates), 3), dtype=np.float64)
        seen_normal = np.empty((len(candidates), 3), dtype=np.float64)
        n_seen = 0
        for cand in candidates:
            anchor_f = (np.asarray(cand.anchor, dtype=np.float64) - center) @ q_mat
            normal_f = normalize_or(np.asarray(cand.normal, dtype=np.float64)) @ q_mat
            anchor_orbit = np.einsum("gij,j->gi", ops_arr, anchor_f)  # (|G|, 3)
            normal_orbit = np.einsum("gij,j->gi", ops_arr, normal_f)  # (|G|, 3)
            if n_seen > 0:
                diffs_a = anchor_orbit[:, None, :] - seen_anchor[None, :n_seen, :]
                diffs_n = normal_orbit[:, None, :] - seen_normal[None, :n_seen, :]
                a_match = np.einsum("gki,gki->gk", diffs_a, diffs_a) <= match_tol_sq
                n_match = np.einsum("gki,gki->gk", diffs_n, diffs_n) <= normal_tol_sq
                if bool(np.any(a_match & n_match)):
                    continue
            seen_anchor[n_seen] = anchor_f
            seen_normal[n_seen] = normal_f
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
    out = empty_site_candidates()
    n_core = len(core)
    if n_core == 0:
        return out
    has_pbc = atoms_has_periodic_cell(core)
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
        if len(order) >= 3:
            for vidx in order[1:-1]:
                anchor = pos[vidx]
                out["vertex"].append(
                    SurfaceSiteCandidate(
                        site_type="vertex",
                        anchor=anchor.copy(),
                        normal=perp.copy(),
                        site_index=vidx,
                    )
                )
                out["vertex"].append(
                    SurfaceSiteCandidate(
                        site_type="vertex",
                        anchor=anchor.copy(),
                        normal=-perp,
                        site_index=vidx,
                    )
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
        if has_pbc:
            return out
        verts = [int(v) for v in extent.vertices]
        vert_set = set(verts)
        plane_n = normalize_or(extent.normal)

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
            _add_bilateral("vertex", pos[i], site_index=i)
        if len(verts) >= 2:
            e1 = perpendicular_unit(plane_n)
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
            if n_core >= 4:
                try:
                    delaunay = Delaunay(
                        np.column_stack([(pos - com) @ e1, (pos - com) @ e2])
                    )
                except QhullError as exc:
                    logger.debug(
                        "Planar Delaunay triangulation failed (%s); using perimeter edges only",
                        exc,
                    )
                    delaunay = None
            planar_edge_pairs: set[tuple[int, int]] = set(perimeter_edges)
            added_delaunay_facets = False
            if delaunay is not None:
                syms = core.get_chemical_symbols()
                radii = covalent_radii_array(syms)
                cf_default = normalize_connectivity_factor(CONNECTIVITY_FACTOR)
                bond_thresh = bond_threshold_matrix(radii, syms, cf_default)
                has_interior = len(vert_set) < n_core
                for i0, i1, i2 in (
                    tuple(int(x) for x in s) for s in delaunay.simplices
                ):
                    if (
                        float(
                            np.linalg.norm(
                                np.cross(pos[i1] - pos[i0], pos[i2] - pos[i0])
                            )
                        )
                        <= 1e-8
                    ):
                        continue
                    tri_edges = (
                        (min(i0, i1), max(i0, i1)),
                        (min(i1, i2), max(i1, i2)),
                        (min(i0, i2), max(i0, i2)),
                    )
                    if not has_interior and any(
                        e not in perimeter_edges
                        and float(np.linalg.norm(pos[e[0]] - pos[e[1]]))
                        > float(bond_thresh[e[0], e[1]])
                        for e in tri_edges
                    ):
                        continue
                    planar_edge_pairs.update(tri_edges)
                    _add_bilateral("facet", np.mean(pos[[i0, i1, i2]], axis=0))
                    added_delaunay_facets = True
            if not added_delaunay_facets:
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
    wrapped_proj: np.ndarray
    tree: cKDTree
    nn_dists: np.ndarray
    periodic: bool = False
    periodic_dim: int = 0
    inv: np.ndarray | None = None
    orig_inv: np.ndarray | None = None
    periodic_1d_vec: np.ndarray | None = None
    v_1d_lsq: float = 0.0
    v_1d_unit_perp: np.ndarray | None = None
    tiled: np.ndarray | None = None

    def wrap_2d(self, pt: np.ndarray) -> np.ndarray:
        """Wrap 2D point(s) into the original in-plane cell/strip."""
        if self.periodic_dim == 2 and self.orig_inv is not None:
            return wrap_fractional_coords(pt @ self.orig_inv) @ self.orig_in_plane_cell
        if self.periodic_dim == 1 and self.periodic_1d_vec is not None:
            t_shift = np.floor((pt @ self.periodic_1d_vec) / self.v_1d_lsq + WRAP_EPS)
            delta = (
                t_shift[..., None] * self.periodic_1d_vec
                if pt.ndim > 1
                else t_shift * self.periodic_1d_vec
            )
            return pt - delta
        return pt

    def dedup_key(
        self,
        pt: np.ndarray,
        *,
        frac_2d: np.ndarray | None = None,
        decimals: int = 6,
    ) -> tuple[float, float]:
        """Periodic-aware rounded deduplication key for a 2D site point."""
        if self.periodic_dim == 2 and frac_2d is not None:
            return _periodic_frac_dedup_key(frac_2d, decimals)
        if (
            self.periodic_dim == 1
            and self.periodic_1d_vec is not None
            and self.v_1d_unit_perp is not None
        ):
            t_key = round(
                float((pt @ self.periodic_1d_vec) / self.v_1d_lsq) % 1.0, decimals
            )
            return (
                0.0 if t_key >= 1.0 else t_key,
                round(float(pt @ self.v_1d_unit_perp), decimals),
            )
        return (round(float(pt[0]), decimals), round(float(pt[1]), decimals))

    def shift_vec(self, sx: int, sy: int) -> np.ndarray:
        """Cartesian 2D lattice shift for image offset ``(sx, sy)``."""
        if self.periodic_dim == 2:
            return sx * self.in_plane_cell[0] + sy * self.in_plane_cell[1]
        if self.periodic_dim == 1 and self.periodic_1d_vec is not None:
            return float(sx) * self.periodic_1d_vec
        return _ZERO_SHIFT_2D

    def unpack_neighbor(self, raw_idx: int, n_atoms: int) -> tuple[int, int, int]:
        """Return ``(atom_index, sx, sy)`` for a cKDTree index into tiled/raw points."""
        if self.periodic_dim == 2:
            shift_idx, j = divmod(raw_idx, n_atoms)
            return (
                j,
                int(_PERIODIC_SHIFTS_2D[shift_idx, 0]),
                int(_PERIODIC_SHIFTS_2D[shift_idx, 1]),
            )
        if self.periodic_dim == 1:
            shift_idx, j = divmod(raw_idx, n_atoms)
            return j, shift_idx - 1, 0
        return raw_idx, 0, 0

    def filter_voronoi_vertices(
        self, vor: Voronoi
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return ``(vertices, vertices_query, kept_frac)`` inside the primary cell/hull."""
        if self.periodic_dim == 2 and self.inv is not None:
            frac = vor.vertices @ self.inv
            keep = np.all((frac >= -WRAP_EPS) & (frac < 1.0 + WRAP_EPS), axis=1)
            kept_frac = wrap_fractional_coords(frac[keep])
            vq = kept_frac @ self.in_plane_cell
            return self.wrap_2d(vq), vq, kept_frac
        if (
            self.periodic_dim == 1
            and self.periodic_1d_vec is not None
            and self.tiled is not None
        ):
            inside = Delaunay(self.tiled).find_simplex(vor.vertices) >= 0
            t_vals = (vor.vertices @ self.periodic_1d_vec) / self.v_1d_lsq
            in_strip = (t_vals >= -WRAP_EPS) & (t_vals < 1.0 + WRAP_EPS)
            raw_v = vor.vertices[inside & in_strip]
            verts = self.wrap_2d(raw_v) if len(raw_v) > 0 else raw_v
            return verts, verts, None
        verts = vor.vertices[Delaunay(self.proj).find_simplex(vor.vertices) >= 0]
        return verts, verts, None


def _planar_periodic_setup(
    layer: Atoms,
    pos: np.ndarray,
    axis: int,
) -> _PlanarPeriodicSetup:
    """Extract in-plane projection, optional 1D/2D periodic tiling, and cKDTree."""
    in_plane = [i for i in (0, 1, 2) if i != axis]
    proj = pos[:, in_plane]
    cell = np.asarray(layer.cell.array, dtype=float)
    orig_cell = cell[np.ix_(in_plane, in_plane)]
    pbc = np.asarray(layer.get_pbc(), dtype=bool)
    vec_norms = np.linalg.norm(orig_cell, axis=1)
    eff_pbc_in = (
        bool(pbc[in_plane[0]]) and float(vec_norms[0]) > 1e-8,
        bool(pbc[in_plane[1]]) and float(vec_norms[1]) > 1e-8,
    )
    if eff_pbc_in[0] and eff_pbc_in[1] and abs(float(np.linalg.det(orig_cell))) > 1e-8:
        red_cell, inv, _is_ortho, _shifts, _safe_r_sq = get_reduced_2d_cell(orig_cell)
        wrapped = wrap_fractional_coords(proj @ inv) @ red_cell
        tiled = np.vstack([wrapped + s @ red_cell for s in _PERIODIC_SHIFTS_2D])
        tree = cKDTree(tiled)
        nn_dists, _ = tree.query(wrapped, k=2)
        return _PlanarPeriodicSetup(
            in_plane,
            proj,
            red_cell,
            orig_cell,
            wrapped,
            tree,
            np.asarray(nn_dists, dtype=float),
            periodic=True,
            periodic_dim=2,
            inv=inv,
            orig_inv=np.linalg.inv(orig_cell),
            tiled=tiled,
        )
    if eff_pbc_in[0] or eff_pbc_in[1]:
        v_1d = orig_cell[0 if eff_pbc_in[0] else 1].copy()
        l_sq = float(np.dot(v_1d, v_1d))
        unit_perp = np.array([-v_1d[1], v_1d[0]], dtype=float) / float(np.sqrt(l_sq))
        wrapped = proj - np.floor((proj @ v_1d) / l_sq + WRAP_EPS)[:, None] * v_1d
        tiled = np.vstack([wrapped + s * v_1d for s in (-1.0, 0.0, 1.0)])
        tree = cKDTree(tiled)
        nn_dists, _ = tree.query(wrapped, k=2)
        return _PlanarPeriodicSetup(
            in_plane,
            proj,
            orig_cell,
            orig_cell,
            wrapped,
            tree,
            np.asarray(nn_dists, dtype=float),
            periodic=True,
            periodic_dim=1,
            periodic_1d_vec=v_1d,
            v_1d_lsq=l_sq,
            v_1d_unit_perp=unit_perp,
            tiled=tiled,
        )
    tree = cKDTree(proj)
    if len(proj) >= 2:
        nn_dists = np.asarray(tree.query(proj, k=2)[0], dtype=float)
    else:
        nn_dists = np.full((len(proj), 2), np.inf, dtype=float)
        if len(proj) == 1:
            nn_dists[0, 0] = 0.0
    return _PlanarPeriodicSetup(
        in_plane, proj, orig_cell, orig_cell, proj, tree, nn_dists
    )


def _planar_hollow_sites(
    pos: np.ndarray,
    setup: _PlanarPeriodicSetup,
    vor: Voronoi,
    axis: int,
) -> list[SurfaceSiteCandidate]:
    """Hollow (3-fold/4-fold/6-fold) adsorption sites for a flat slab layer via Voronoi."""
    out: list[SurfaceSiteCandidate] = []
    if len(pos) == 0 or (not setup.periodic and len(pos) < 4):
        return out

    try:
        vertices, vertices_query, kept_frac = setup.filter_voronoi_vertices(vor)
    except QhullError as exc:
        logger.debug("Planar hollow Voronoi failed (%s); skipping hollow sites", exc)
        return out

    if len(vertices) == 0:
        return out

    n_atoms = len(setup.proj)
    min_dist = _HOLLOW_MIN_NN_FRACTION * float(np.median(setup.nn_dists[:, 1]))
    if min_dist <= 0.0:
        return out

    axis_coords = pos[:, axis]
    normal = np.zeros(3, dtype=float)
    normal[axis] = 1.0
    seen: set[tuple[float, float]] = set()
    k_nn = min(
        3,
        len(setup.tiled) if (setup.periodic and setup.tiled is not None) else n_atoms,
    )
    raw_d, raw_i = setup.tree.query(vertices_query, k=k_nn)
    nn3_dists = np.asarray(raw_d, dtype=float).reshape(len(vertices), k_nn)
    nn3_idx = np.asarray(raw_i, dtype=np.intp).reshape(len(vertices), k_nn)

    for v_i, v in enumerate(vertices):
        if float(nn3_dists[v_i, 0]) < min_dist:
            continue
        nearest3 = (nn3_idx[v_i] % n_atoms) if setup.periodic else nn3_idx[v_i]
        key = setup.dedup_key(
            v, frac_2d=kept_frac[v_i] if kept_frac is not None else None
        )
        if key in seen:
            continue
        seen.add(key)
        anchor = np.zeros(3, dtype=float)
        anchor[setup.in_plane] = v
        anchor[axis] = float(np.mean(axis_coords[nearest3]))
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
    """Build atom-, bond-midpoint and hollow sites for a slab layer via 2.5D Voronoi."""
    out = empty_site_candidates()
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
    radii = covalent_radii_array(symbols)
    cf = normalize_connectivity_factor(connectivity_factor)
    unique_species_radii = {
        str(sym): float(rad) for sym, rad in zip(symbols, radii, strict=True)
    }

    query_pts = setup.wrapped_proj
    n_atoms = len(pos)
    vor_shared: Voronoi | None = None
    if (setup.periodic and setup.tiled is not None) or len(pos) >= 4:
        try:
            vor_shared = Voronoi(
                setup.tiled
                if (setup.periodic and setup.tiled is not None)
                else setup.proj
            )
        except QhullError as exc:
            logger.debug(
                "Planar ridge Voronoi failed (%s); using bond-midpoint bridges only",
                exc,
            )
            vor_shared = None

    pair_thresh_by_sym = {
        (sym_a, sym_b): pair_bond_threshold(rad_a, rad_b, sym_a, sym_b, cf)
        for sym_a, rad_a in unique_species_radii.items()
        for sym_b, rad_b in unique_species_radii.items()
    }
    max_bond_by_sym = {
        sym: max(
            pair_thresh_by_sym[(sym, sym_other)] for sym_other in unique_species_radii
        )
        for sym in unique_species_radii
    }
    edges: set[tuple[int, int, int, int]] = set()

    def _maybe_add_edge(
        i: int, j: int, sx: int, sy: int, max_2d: float, allow_ridge: bool = False
    ) -> None:
        if j == i and sx == 0 and sy == 0:
            return
        d_2d = float(
            np.linalg.norm((query_pts[j] + setup.shift_vec(sx, sy)) - query_pts[i])
        )
        if d_2d > max_2d:
            return
        d_3d = float(np.hypot(d_2d, float(pos[j, axis] - pos[i, axis])))
        p_thresh = pair_thresh_by_sym[(symbols[i], symbols[j])]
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
        query_radii = np.array(
            [
                max(
                    max_bond_by_sym[symbols[int(i)]],
                    float(d_mins[int(i)]) * _BRIDGE_NN_QUERY_SCALE,
                )
                for i in valid_atoms
            ],
            dtype=float,
        )
        all_neighbors = setup.tree.query_ball_point(
            query_pts[valid_atoms], r=query_radii
        )
        for idx_v, query_r, neighs in zip(
            valid_atoms, query_radii, all_neighbors, strict=True
        ):
            i, qr = int(idx_v), float(query_r)
            for raw_idx in neighs:
                j, sx, sy = setup.unpack_neighbor(int(raw_idx), n_atoms)
                _maybe_add_edge(i, j, sx, sy, qr)

    # Voronoi-ridge dual bridges (e.g. fcc(110) long bridges at sqrt(2)*d_min)
    # while excluding zero-length diagonal ridges (fcc(100)) and 2nd-NN graphene pairs.
    if setup.periodic_dim == 2 and vor_shared is not None:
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
                if ridge_len < _VORONOI_RIDGE_MIN_FRACTION * median_nn:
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
                    _VORONOI_RIDGE_MAX_NN_SCALE * d_min_ij,
                    allow_ridge=True,
                )

    for i, j, sx, sy in sorted(edges):
        mid_2d = setup.wrap_2d(
            0.5 * (query_pts[i] + query_pts[j] + setup.shift_vec(sx, sy))
        )
        midpoint = np.zeros(3, dtype=float)
        midpoint[setup.in_plane] = mid_2d
        midpoint[axis] = 0.5 * (pos[i, axis] + pos[j, axis])
        out["edge"].append(
            SurfaceSiteCandidate(
                site_type="edge", anchor=midpoint, normal=normal.copy()
            )
        )

    if vor_shared is not None:
        out["facet"] = _planar_hollow_sites(pos, setup, vor_shared, axis)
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
    out = empty_site_candidates()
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


_EXPOSED_CORE_NORMAL_MIN = -0.55
_EXPOSED_CORE_NORMAL_LIFT = 0.15


def slab_surface_layer(
    slab: Atoms,
    axis: int,
    *,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> Atoms:
    """Return atoms in the exposed top layer of ``slab`` along ``axis``."""
    if len(slab) == 0:
        return slab.copy()
    return slab[
        slab_exposed_top_layer_indices(
            slab, axis, threshold=layer_cluster_threshold_ang
        )
    ]


def outward_slab_site_candidates(
    site_core: Atoms,
    axis: int,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Outward adsorption sites of a slab top-layer slice."""
    if atoms_has_periodic_cell(site_core):
        return get_or_compute_planar_layer_site_candidates(
            site_core,
            surface_normal_axis=axis,
            connectivity_factor=connectivity_factor,
        )
    sites = get_or_compute_surface_site_candidates(site_core)
    if count_site_candidates(sites) > 0:
        top_layer_z_min = float(np.min(site_core.get_positions()[:, axis]))
        sites = filter_sites_to_outward(
            sites, axis=axis, top_layer_z_min=top_layer_z_min
        )
    if count_site_candidates(sites) == 0:
        sites = get_or_compute_planar_layer_site_candidates(
            site_core,
            surface_normal_axis=axis,
            connectivity_factor=connectivity_factor,
        )
    return sites


def unwrap_core_for_hull_sites(
    core: Atoms,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms:
    """Return a non-periodic copy of ``core`` unwrapped across PBC when actually split."""
    finite_core = core.copy()
    if (
        len(finite_core) > 1
        and atoms_has_periodic_cell(finite_core)
        and not is_cluster_connected(finite_core, connectivity_factor, use_mic=False)
    ):
        syms = finite_core.get_chemical_symbols()
        radii = covalent_radii_array(syms)
        cf = normalize_connectivity_factor(connectivity_factor)
        max_edges = bond_threshold_matrix(radii, syms, cf)
        unwrapped = unwrap_connected_pbc(
            finite_core.get_positions(),
            finite_core.cell,
            finite_core.get_pbc(),
            max_edge_matrix=max_edges,
        )
        finite_core.set_positions(unwrapped, apply_constraint=False)
    finite_core.set_pbc(False)
    return finite_core


def exposed_deposited_core_sites(
    core_in_cell: Atoms,
    axis: int,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Core adsorption sites excluding slab-occluded downward normals."""
    finite_core = (
        core_in_cell
        if not atoms_has_periodic_cell(core_in_cell)
        else unwrap_core_for_hull_sites(
            core_in_cell, connectivity_factor=connectivity_factor
        )
    )
    raw = get_or_compute_surface_site_candidates(finite_core)
    if count_site_candidates(raw) == 0:
        return raw
    filtered = empty_site_candidates()
    for st, entries in raw.items():
        kept: list[SurfaceSiteCandidate] = []
        for cand in entries:
            nz = float(cand.normal[axis])
            if nz < _EXPOSED_CORE_NORMAL_MIN:
                continue
            if nz < _EXPOSED_CORE_NORMAL_LIFT:
                n_vec = np.array(cand.normal, dtype=float, copy=True)
                n_vec[axis] = _EXPOSED_CORE_NORMAL_LIFT
                n_norm = float(np.linalg.norm(n_vec))
                if n_norm > 1e-12:
                    n_vec /= n_norm
                kept.append(
                    SurfaceSiteCandidate(
                        site_type=cand.site_type,
                        anchor=cand.anchor.copy(),
                        normal=n_vec,
                        site_index=cand.site_index,
                    )
                )
            else:
                kept.append(cand)
        filtered[st] = kept
    return filtered
