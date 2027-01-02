"""Geometric utility functions for cluster structure generation.

This module provides helper functions for placing atoms based on cluster geometry,
particularly using convex hull analysis to guide growth strategies.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ase import Atoms
from scipy.spatial import (
    ConvexHull,
    KDTree,
    QhullError,
)

from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.symmetry.metadata import TAG_REPRESENTATIVES
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_matrix,
    bond_thresholds_for_pairs,
    bond_thresholds_to_atom,
    clash_threshold_matrix,
    connectivity_factor_cache_key,
    effective_clash_factor,
    format_connectivity_factor,
    max_connectivity_scale,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.cache import get_global_cache
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.geometry_math import (
    ROTATION_AXIS_TOLERANCE,
    dense_mst_from_condensed,
    normalize_or,
    perpendicular_unit,
    random_rotation_matrix,
    rotate_positions_about_point,
)
from scgo.utils.geometry_math import (
    pairwise_distances as _pairwise_distances,
)
from scgo.utils.helpers import get_composition_counts
from scgo.utils.logging import get_logger

from .atomic_radii import covalent_radii_array, get_covalent_radius
from .initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
    CONNECTIVITY_SUGGESTION_BUFFER,
    CONVEX_HULL_PERTURBATION_SCALE,
    CONVEX_HULL_VOLUME_TOLERANCE,
    KDTREE_THRESHOLD,
    LINEAR_GEOMETRY_TOLERANCE,
)

ExtentKind = Literal["insufficient", "linear", "planar", "3d"]

# Core utilities

logger = get_logger(__name__)


def format_composition_counts_short(
    counts: Mapping[str, int] | Counter[str],
) -> str:
    """Format composition counts as a compact string (e.g. ``Pt x 11, Au x 2``)."""
    if not counts:
        return "none"
    return ", ".join(f"{symbol}x{count}" for symbol, count in sorted(counts.items()))


def format_placement_error_message(
    context: str,
    composition: list[str] | None,
    n_atoms: int | None,
    placement_radius_scaling: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    cell_side: float | None = None,
    diagnostics: StructureDiagnostics | None = None,
    additional_info: str = "",
) -> str:
    """Format a consistent error message for placement failures.

    This helper creates standardized error messages with parameter values,
    diagnostics, and suggestions for common placement failures.

    Args:
        context: Action description completing "Could not ..."
            (e.g., "place all 13 atoms after 10 attempts")
        composition: Composition list (for display)
        n_atoms: Number of atoms (for display)
        placement_radius_scaling: Current placement radius scaling
        min_distance_factor: Current minimum distance factor
        connectivity_factor: Current connectivity factor (float or dict)
        cell_side: Optional cell side length
        diagnostics: Optional structure diagnostics
        additional_info: Additional context information

    Returns:
        Formatted error message string
    """
    cf = normalize_connectivity_factor(connectivity_factor)
    cf_scale = max_connectivity_scale(cf)
    headline_parts = [f"Could not {context}"]
    if composition:
        headline_parts.append(
            f"for {format_composition_counts_short(get_composition_counts(composition))}"
        )
    if n_atoms:
        headline_parts.append(f"({n_atoms} atoms)")

    lines = [" ".join(headline_parts)]

    if additional_info:
        for line in additional_info.strip().splitlines():
            stripped = line.strip()
            if stripped:
                lines.append(f"  {stripped}")

    param_parts = [
        f"placement_radius_scaling={placement_radius_scaling:.2f}",
        f"min_distance_factor={min_distance_factor:.2f}",
        f"connectivity_factor={format_connectivity_factor(cf)}",
    ]
    if cell_side is not None:
        param_parts.append(f"cell_side={cell_side:.2f} Å")
    lines.append(f"  parameters: {', '.join(param_parts)}")

    if diagnostics:
        summary = diagnostics.summary
        if summary.startswith("Structure is "):
            summary = summary[len("Structure is ") :]
        lines.append(f"  partial cluster: {summary}")

    suggestion_parts = [
        f"placement_radius_scaling→{placement_radius_scaling * 1.5:.2f}",
        f"min_distance_factor→{max(min_distance_factor * 0.8, CLASH_HARD_CAP_FACTOR):.2f}",
        f"connectivity_factor→{cf_scale * 1.2:.2f}",
    ]
    if cell_side is not None:
        suggestion_parts.append(f"cell_side→{cell_side * 1.5:.2f} Å")
    lines.append(f"  suggestions: {', '.join(suggestion_parts)}")

    return "\n".join(lines)


# Convex hull and caching

_CONVEX_HULL_CACHE_NS = "convex_hull"


@dataclass(frozen=True)
class ClusterExtent:
    """PCA / hull extent: ``kind`` is insufficient|linear|planar|3d."""

    kind: ExtentKind
    vertices: np.ndarray
    normal: np.ndarray
    axis: np.ndarray | None
    hull: ConvexHull | None = None

    def __post_init__(self) -> None:
        for attr in ("vertices", "normal", "axis"):
            arr = getattr(self, attr)
            if arr is not None:
                arr.setflags(write=False)


def _clean_seed_atoms(
    raw_atoms: Atoms,
    *,
    preserve_provenance: bool = True,
) -> Atoms:
    """Return a clean, detached ``Atoms`` copy stripped of stale DB metadata and PBC.

    Reconstructs ``Atoms(symbols=..., positions=..., pbc=False)`` so stale
    calculators, constraints, atomic tags, ``confid``, score tags, and aliased
    ``info`` dictionaries never leak from reused database seeds.
    """
    clean = Atoms(
        symbols=raw_atoms.get_chemical_symbols(),
        positions=raw_atoms.get_positions().copy(),
        pbc=False,
    )
    if preserve_provenance:
        source_db = get_tag(raw_atoms, "scgo_source_db")
        source_run = get_tag(raw_atoms, "scgo_source_run_id")
        if source_db is not None or source_run is not None:
            set_tags(
                clean,
                scgo_source_db=source_db,
                scgo_source_run_id=source_run,
            )
    return clean


def _get_positions_hash(positions: np.ndarray) -> str:
    """SHA256 digest of position bytes."""
    return hashlib.sha256(positions.tobytes()).hexdigest()


def feasible_isotropic_scale_bounds(
    dists_condensed: np.ndarray,
    d_min_condensed: np.ndarray,
    inv_d_bond_condensed: np.ndarray,
    n_atoms: int,
) -> tuple[float, float] | None:
    """Return ``(s_min, s_max)`` isotropic scale bounds avoiding clashes while connected."""
    if n_atoms < 2 or len(dists_condensed) == 0:
        return (1.0, 1.0)
    min_d = float(np.min(dists_condensed))
    if not np.isfinite(min_d) or min_d <= 1e-12:
        return None
    s_min = float(np.max(d_min_condensed / dists_condensed))
    max_ratio, _edges = dense_mst_from_condensed(
        dists_condensed * inv_d_bond_condensed, n_atoms
    )
    if not np.isfinite(max_ratio) or not np.isfinite(s_min):
        return None
    s_max = 1.0 / max(max_ratio, 1e-12)
    if s_min > s_max:
        return None
    return (s_min, s_max)


def feasible_isotropic_scale(
    dists_condensed: np.ndarray,
    d_min_condensed: np.ndarray,
    inv_d_bond_condensed: np.ndarray,
    n_atoms: int,
) -> float | None:
    """Return an isotropic scale in ``[s_min, s_max]`` avoiding clashes while connected."""
    if n_atoms < 2 or len(dists_condensed) == 0:
        return 1.0
    bounds = feasible_isotropic_scale_bounds(
        dists_condensed, d_min_condensed, inv_d_bond_condensed, n_atoms
    )
    if bounds is None:
        return None
    s_min, s_max = bounds
    lo, hi = s_min * 1.01, s_max * 0.99
    if lo > hi:
        return 0.5 * (s_min + s_max)
    return float(np.clip(1.0, lo, hi))


def _compute_cluster_extent(positions: np.ndarray) -> ClusterExtent:
    """Classify positions; call 3D Qhull only when PCA looks full-dimensional."""
    positions = np.asarray(positions, dtype=float)
    n = len(positions)

    if n < 2:
        return ClusterExtent(
            kind="insufficient",
            vertices=np.arange(n, dtype=np.intp),
            normal=np.array([1.0, 0.0, 0.0], dtype=float),
            axis=None,
        )

    if n == 2:
        axis = normalize_or(positions[1] - positions[0], tol=ROTATION_AXIS_TOLERANCE)
        return ClusterExtent(
            kind="linear",
            vertices=np.array([0, 1], dtype=np.intp),
            normal=perpendicular_unit(axis),
            axis=axis,
        )

    centered = positions - np.mean(positions, axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
    lam0, lam1, lam2 = (float(eigenvalues[i]) for i in range(3))
    if lam2 <= 1e-30:
        return ClusterExtent(
            kind="insufficient",
            vertices=np.arange(n, dtype=np.intp),
            normal=np.array([1.0, 0.0, 0.0], dtype=float),
            axis=None,
        )
    tol = LINEAR_GEOMETRY_TOLERANCE * lam2

    if lam0 < tol and lam1 < tol:
        axis = normalize_or(eigenvectors[:, 2], tol=ROTATION_AXIS_TOLERANCE)
        proj = centered @ axis
        return ClusterExtent(
            kind="linear",
            vertices=np.array(
                [int(np.argmin(proj)), int(np.argmax(proj))], dtype=np.intp
            ),
            normal=perpendicular_unit(axis),
            axis=axis,
        )

    normal = normalize_or(eigenvectors[:, 0], tol=ROTATION_AXIS_TOLERANCE)

    def _planar_vertices() -> np.ndarray:
        e1 = normalize_or(eigenvectors[:, 1], tol=ROTATION_AXIS_TOLERANCE)
        e2 = normalize_or(eigenvectors[:, 2], tol=ROTATION_AXIS_TOLERANCE)
        coords_2d = np.column_stack([centered @ e1, centered @ e2])
        try:
            return np.asarray(ConvexHull(coords_2d).vertices, dtype=np.intp)
        except (QhullError, ValueError):
            return np.arange(n, dtype=np.intp)

    if n == 3 or lam0 < tol:
        return ClusterExtent(
            kind="planar",
            vertices=_planar_vertices(),
            normal=normal,
            axis=None,
        )

    try:
        hull = ConvexHull(positions)
        volume_scale = max(1e-12, (lam2 / (n - 1)) ** 1.5)
        if hull.volume < CONVEX_HULL_VOLUME_TOLERANCE * volume_scale:
            return ClusterExtent(
                kind="planar",
                vertices=_planar_vertices(),
                normal=normal,
                axis=None,
            )
        return ClusterExtent(
            kind="3d",
            vertices=np.asarray(hull.vertices, dtype=np.intp),
            normal=normal,
            axis=None,
            hull=hull,
        )
    except (ValueError, QhullError):
        return ClusterExtent(
            kind="planar",
            vertices=_planar_vertices(),
            normal=normal,
            axis=None,
        )


def resolve_cluster_extent(positions: np.ndarray) -> ClusterExtent:
    """Cached PCA + optional 3D hull; avoids Qhull dumps on linear/planar sets."""
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    key = ("extent", positions.tobytes())
    return get_global_cache().get_or_compute(
        _CONVEX_HULL_CACHE_NS, key, lambda: _compute_cluster_extent(positions)
    )


def try_convex_hull(positions: np.ndarray) -> ConvexHull | None:
    """Return 3D hull, or ``None`` for degenerate / undersized geometry."""
    if len(positions) < 4:
        return None
    extent = resolve_cluster_extent(positions)
    if extent.kind != "3d" or extent.hull is None:
        logger.debug(
            "3D convex hull unavailable for %d points (%s)",
            len(positions),
            extent.kind,
        )
        return None
    return extent.hull


def _trilaterate_facet_cap(
    vertex_positions: np.ndarray,
    target_dists: np.ndarray,
    outward_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form 3-sphere tetrahedral cap (or 2-sphere bridge arc on obtuse/wide facets).

    Returns ``(cap_position, tangent_u, tangent_v)`` so optional diversity jitter
    remains tangential to the facet plane rather than pushing into vertices.
    """
    p0, p1, p2 = (
        np.asarray(vertex_positions[0], dtype=float),
        np.asarray(vertex_positions[1], dtype=float),
        np.asarray(vertex_positions[2], dtype=float),
    )
    d0, d1, d2 = (
        float(target_dists[0]),
        float(target_dists[1]),
        float(target_dists[2]),
    )
    d_mean = max(1e-6, (d0 + d1 + d2) / 3.0)
    n_hat = normalize_or(outward_normal)

    e10 = p1 - p0
    x1 = float(np.linalg.norm(e10))
    u = e10 / x1 if x1 > 1e-12 else perpendicular_unit(n_hat)
    v = normalize_or(np.cross(n_hat, u))
    if x1 <= 1e-12:
        centroid = (p0 + p1 + p2) / 3.0
        return centroid + n_hat * d_mean, u, v

    e20 = p2 - p0
    x2 = float(np.dot(e20, u))
    y2 = float(np.dot(e20, v))
    if abs(y2) > 1e-12:
        x = (d0 * d0 - d1 * d1 + x1 * x1) / (2.0 * x1)
        y = (d0 * d0 - d2 * d2 + x2 * x2 + y2 * y2 - 2.0 * x2 * x) / (2.0 * y2)
        h_sq = d0 * d0 - (x * x + y * y)
        if h_sq >= (0.18 * d_mean) ** 2:
            cap = p0 + x * u + y * v + float(np.sqrt(h_sq)) * n_hat
            return cap, u, v

    # Wide or obtuse facet where 3 spheres do not intersect above the facet:
    # solve the 2-sphere bridge circle on the shortest edge tilted outward.
    verts = (p0, p1, p2)
    dists = (d0, d1, d2)
    edges = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    a, b, c = min(edges, key=lambda t: float(np.linalg.norm(verts[t[1]] - verts[t[0]])))
    pa, pb, pc = verts[a], verts[b], verts[c]
    da, db = dists[a], dists[b]
    eab = pb - pa
    ell = max(float(np.linalg.norm(eab)), 1e-12)
    u_ab = eab / ell
    # If even the shortest hull edge spans a wide pocket (ell >= 0.96 * (da + db)),
    # cap a vertex tilted inward across the facet plane (still outside the
    # supporting hyperplane n_hat) so growth fills wide facets compactly rather
    # than extending spikes.
    if ell >= 0.96 * (da + db):
        centroid = (p0 + p1 + p2) / 3.0
        inward_tan = (centroid - pa) - float(np.dot(centroid - pa, n_hat)) * n_hat
        in_norm = float(np.linalg.norm(inward_tan))
        cap_dir = (
            normalize_or(0.65 * n_hat + 0.75 * (inward_tan / in_norm), fallback=n_hat)
            if in_norm > 1e-12
            else n_hat
        )
        return pa + da * cap_dir, u, v
    t_ax = float(
        np.clip((da * da - db * db + ell * ell) / (2.0 * ell), 0.1 * ell, 0.9 * ell)
    )
    if da * da <= t_ax * t_ax:
        return pa + da * n_hat, u, v
    r_perp = float(np.sqrt(max((0.25 * d_mean) ** 2, da * da - t_ax * t_ax)))
    mid = pa + t_ax * u_ab
    away = mid - pc
    away_tan = away - np.dot(away, u_ab) * u_ab - np.dot(away, n_hat) * n_hat
    away_norm = float(np.linalg.norm(away_tan))
    tilt = n_hat + (0.30 * (away_tan / away_norm) if away_norm > 1e-12 else 0.0)
    tilt = tilt - np.dot(tilt, u_ab) * u_ab
    bridge_dir = normalize_or(tilt, fallback=n_hat)
    return mid + r_perp * bridge_dir, u_ab, normalize_or(np.cross(bridge_dir, u_ab))


def compute_bond_distance_params(
    existing_radius: float,
    avg_new_radius: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    min_distance_factor: float,
    placement_radius_scaling: float,
    *,
    effective_min_distance: float | None = None,
    effective_scaling: float | None = None,
    existing_symbol: str | None = None,
    new_symbol: str | None = None,
) -> tuple[float, float, float]:
    """Compute bond distance and connectivity bounds for facet-based placement.

    Shared logic used by both template growth (grow_template_via_facets) and
    batch placement (_add_atoms_batch_mode).

    Args:
        existing_radius: Representative covalent radius for existing atoms
            (single-atom or mean radius).
        avg_new_radius: Mean covalent radius of atoms to add.
        connectivity_factor: Connectivity threshold factor (float or dict).
        min_distance_factor: Factor for minimum separation.
        placement_radius_scaling: Scaling for placement distance.
        effective_min_distance: If set, use instead of min_distance_factor for min_dist.
        effective_scaling: If set, use instead of placement_radius_scaling for target_dist.

    Returns:
        (bond_distance, min_connectivity_dist, max_connectivity_dist)
    """
    cf = normalize_connectivity_factor(connectivity_factor)
    base = existing_radius + avg_new_radius
    if existing_symbol is not None and new_symbol is not None:
        max_conn = pair_bond_threshold(
            existing_radius,
            avg_new_radius,
            existing_symbol,
            new_symbol,
            cf,
        )
        pair_scale = max_conn / base if base > 0.0 else max_connectivity_scale(cf)
    else:
        pair_scale = max_connectivity_scale(cf)
        max_conn = float(base * pair_scale)
    clash_scale = (
        effective_min_distance
        if effective_min_distance is not None
        else min_distance_factor
    )
    min_dist = base * effective_clash_factor(clash_scale)
    scale = (
        effective_scaling if effective_scaling is not None else placement_radius_scaling
    )
    target_dist = base * min(scale, pair_scale)
    bond_distance = float(np.clip(target_dist, min_dist, max_conn))
    return (bond_distance, float(min_dist), float(max_conn))


def _compute_facet_properties(
    hull: ConvexHull, atoms: Atoms
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Compute ``(centroid, outward_normal, area)`` for each convex-hull facet."""
    positions = np.asarray(atoms.get_positions(), dtype=np.float64)
    simplices = np.asarray(hull.simplices, dtype=np.intp)
    if len(simplices) == 0:
        return []

    facet_verts = positions[simplices]
    centroids = facet_verts.mean(axis=1)
    v1 = facet_verts[:, 1, :] - facet_verts[:, 0, :]
    v2 = facet_verts[:, 2, :] - facet_verts[:, 0, :]
    areas = 0.5 * np.linalg.norm(np.cross(v1, v2), axis=1)

    # Qhull equations[:, :3] are outward-pointing unit normals.
    raw_normals = np.asarray(hull.equations[:, :3], dtype=np.float64)
    norms = np.linalg.norm(raw_normals, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normals = raw_normals / safe_norms

    zero_mask = norms[:, 0] <= 1e-12
    if np.any(zero_mask):
        geo_center = positions.mean(axis=0)
        for idx in np.flatnonzero(zero_mask):
            normals[idx] = normalize_or(centroids[idx] - geo_center)

    return [(centroids[i], normals[i], float(areas[i])) for i in range(len(simplices))]


def _facet_cap_target_distances(
    simplex_indices: np.ndarray | None,
    radii: np.ndarray | None,
    bond_distance: float,
    min_connectivity_dist: float | None,
    max_connectivity_dist: float | None,
    bond_thresholds: np.ndarray | None,
    clash_scale: float,
) -> np.ndarray:
    """Per-vertex target bond lengths for 3-sphere facet trilateration."""
    if radii is None or simplex_indices is None:
        return np.full(3, float(bond_distance), dtype=float)
    v_radii = np.asarray(radii[simplex_indices], dtype=float)
    mean_r = max(float(np.mean(radii)), 1e-6)
    scale = float(bond_distance) / mean_r
    targets = v_radii * scale
    floors = v_radii * clash_scale * 1.02
    if bond_thresholds is not None:
        ceils = np.asarray(bond_thresholds[simplex_indices], dtype=float) * 0.98
    elif max_connectivity_dist is not None:
        ceils = np.full(3, float(max_connectivity_dist) * 0.98, dtype=float)
    else:
        ceils = np.maximum(targets, floors)
    if min_connectivity_dist is not None:
        floors = np.maximum(
            floors, min(float(min_connectivity_dist), float(np.min(ceils)))
        )
    return np.clip(targets, np.minimum(floors, ceils), ceils)


def passes_existing_distance_gates(
    candidate_pos: np.ndarray,
    existing_positions: np.ndarray,
    min_allowed_dists: np.ndarray,
    max_connectivity_dists: np.ndarray | None,
    *,
    tree: KDTree | None = None,
    query_r: float | None = None,
) -> bool:
    """Return True when ``candidate_pos`` avoids clashes and (if given) bonds to existing atoms."""
    if tree is not None:
        if query_r is None:
            r_min = float(np.max(min_allowed_dists))
            r_conn = (
                float(np.max(max_connectivity_dists))
                if max_connectivity_dists is not None
                else 0.0
            )
            query_r = max(r_min, r_conn)
        nbrs = np.asarray(tree.query_ball_point(candidate_pos, query_r), dtype=int)
        if nbrs.size == 0:
            return max_connectivity_dists is None
        dists = np.linalg.norm(existing_positions[nbrs] - candidate_pos, axis=1)
        if np.any(dists < min_allowed_dists[nbrs]):
            return False
        return max_connectivity_dists is None or bool(
            np.any(dists <= max_connectivity_dists[nbrs])
        )

    dists = np.linalg.norm(existing_positions - candidate_pos, axis=1)
    if np.any(dists < min_allowed_dists):
        return False
    return max_connectivity_dists is None or bool(
        np.any(dists <= max_connectivity_dists)
    )


def ray_sphere_contact_max(
    u: np.ndarray,
    perp_sq: np.ndarray,
    radius_sq: np.ndarray,
    *,
    strict: bool = False,
) -> float | None:
    """Return ``max(u + sqrt(radius_sq - perp_sq))`` over pairs hitting the sphere cylinder."""
    mask = (perp_sq < radius_sq) if strict else (perp_sq <= radius_sq)
    if not bool(np.any(mask)):
        return None
    return float(
        np.max(u[mask] + np.sqrt(np.maximum(0.0, radius_sq[mask] - perp_sq[mask])))
    )


def _generate_batch_positions_on_convex_hull(
    atoms: Atoms,
    n_candidates: int,
    bond_distance: float,
    rng: np.random.Generator,
    min_connectivity_dist: float | None = None,
    max_connectivity_dist: float | None = None,
    use_all_facets: bool = False,
    min_distance_factor: float | None = None,
    new_atom_symbol: str | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    max_valid: int | None = None,
) -> list[np.ndarray]:
    """Generate candidate atom positions on convex-hull facets (or PCA normal).

    For clusters with <4 atoms, returns empty list (caller handles fallback).
    Linear/planar clusters with ≥4 atoms place along ±PCA normal from the COM
    and extent vertices.
    """
    if len(atoms) < 4 or (not use_all_facets and n_candidates <= 0):
        return []

    cf = normalize_connectivity_factor(connectivity_factor)
    positions = atoms.get_positions()
    extent = resolve_cluster_extent(positions)

    bond_thresholds = None
    clash_min_dists = None
    pos_tree: KDTree | None = None
    query_r: float | None = None
    if new_atom_symbol is not None:
        symbols_list = atoms.get_chemical_symbols()
        new_atom_radius = get_covalent_radius(new_atom_symbol)
        existing_radii = covalent_radii_array(symbols_list)
        radii = new_atom_radius + existing_radii
        bond_thresholds = bond_thresholds_to_atom(
            existing_radii, symbols_list, new_atom_radius, new_atom_symbol, cf
        )
        if min_distance_factor is not None:
            clash_scale = effective_clash_factor(min_distance_factor)
            clash_min_dists = radii * clash_scale
            if len(positions) >= KDTREE_THRESHOLD:
                pos_tree = KDTree(positions)
                r_min = float(np.max(clash_min_dists))
                r_conn = (
                    float(np.max(bond_thresholds))
                    if max_connectivity_dist is not None
                    else 0.0
                )
                query_r = max(r_min, r_conn)
    else:
        radii = None

    def _validate_candidate(candidate_pos: np.ndarray) -> bool:
        if clash_min_dists is None:
            return True
        limits = None if max_connectivity_dist is None else bond_thresholds
        return passes_existing_distance_gates(
            candidate_pos,
            positions,
            clash_min_dists,
            limits,
            tree=pos_tree,
            query_r=query_r,
        )

    if extent.kind != "3d" or extent.hull is None:
        normal = normalize_or(extent.normal, tol=ROTATION_AXIS_TOLERANCE)
        center = np.mean(positions, axis=0)
        default_step = (
            min(float(bond_distance), float(np.max(bond_thresholds)))
            if bond_thresholds is not None and bond_thresholds.size > 0
            else float(bond_distance)
        )
        base_steps: list[tuple[np.ndarray, float]] = [(center, default_step)]
        for v in extent.vertices:
            v_idx = int(v)
            v_step = (
                min(float(bond_distance), float(bond_thresholds[v_idx]))
                if bond_thresholds is not None and 0 <= v_idx < bond_thresholds.size
                else default_step
            )
            base_steps.append((positions[v_idx], v_step))
        limit = n_candidates if n_candidates > 0 else 4
        if max_valid is not None:
            limit = min(limit, max_valid)
        out: list[np.ndarray] = []
        for base, step_dist in base_steps:
            for sign in (1.0, -1.0):
                cand = base + sign * normal * step_dist
                if _validate_candidate(cand):
                    out.append(np.asarray(cand, dtype=float))
                    if len(out) >= limit:
                        return out
        return out

    hull = extent.hull

    # Reuse cached facet properties keyed by (positions, masses).
    facet_properties = _get_cached_facet_properties(hull, atoms)
    total_area = sum(prop[2] for prop in facet_properties)
    if total_area == 0:  # Handle degenerate cases
        return []

    # Deterministic sort by area (descending), then centroid coordinates for
    # reproducibility. ``facet_order`` keeps each facet's original hull simplex
    # index aligned with ``sorted_facet_properties`` (used for vertex lookup).
    facet_order = sorted(
        range(len(facet_properties)),
        key=lambda i: (
            -facet_properties[i][2],
            round(facet_properties[i][0][0], 8),
            round(facet_properties[i][0][1], 8),
            round(facet_properties[i][0][2], 8),
        ),
    )
    sorted_facet_properties = [facet_properties[i] for i in facet_order]
    sorted_areas = np.array([prop[2] for prop in sorted_facet_properties])
    n_facets = len(sorted_facet_properties)

    if use_all_facets:
        selected_indices = list(range(n_facets))
        n_to_select = n_facets
    else:
        n_to_select = min(n_candidates, n_facets)
        if n_to_select <= 0:
            return []
        remaining_total_area = float(sorted_areas.sum())
        probabilities = sorted_areas / remaining_total_area
        n_draw = min(n_to_select, int(np.count_nonzero(probabilities)))
        selected_indices = rng.choice(
            len(sorted_areas), size=n_draw, replace=False, p=probabilities
        ).tolist()

    # Generate candidate positions for selected facets via closed-form 3-sphere trilateration
    candidates = []
    clash_scale_eff = (
        effective_clash_factor(min_distance_factor)
        if min_distance_factor is not None
        else BLMIN_RATIO_DEFAULT
    )
    tangent_jitter_sigma = min(
        CONVEX_HULL_PERTURBATION_SCALE, 0.04 * max(bond_distance, 0.5)
    )

    for idx in selected_indices:
        _chosen_centroid, chosen_normal, area = sorted_facet_properties[idx]
        simplex = hull.simplices[facet_order[idx]]
        v_targets = _facet_cap_target_distances(
            simplex,
            radii,
            bond_distance,
            min_connectivity_dist,
            max_connectivity_dist,
            bond_thresholds,
            clash_scale_eff,
        )
        exact_cap, tan_u, tan_v = _trilaterate_facet_cap(
            positions[simplex], v_targets, chosen_normal
        )

        jitter_2d = rng.standard_normal(2) * tangent_jitter_sigma
        candidate_pos = exact_cap + jitter_2d[0] * tan_u + jitter_2d[1] * tan_v

        if not _validate_candidate(candidate_pos):
            if _validate_candidate(exact_cap):
                candidate_pos = exact_cap
            else:
                logger.debug(
                    "Candidate rejected on facet (area=%.3f, max_conn=%s)",
                    area,
                    max_connectivity_dist,
                )
                continue

        candidates.append(candidate_pos)
        if max_valid is not None and len(candidates) >= max_valid:
            break

    return candidates


def _place_hull_batch_round(
    atoms: Atoms,
    lead_symbol: str,
    lead_radius: float,
    max_to_place: int,
    *,
    rng: np.random.Generator,
    cf: NormalizedConnectivityFactor,
    min_distance_factor: float,
    placement_radius_scaling: float,
    effective_min_distance: float | None = None,
    effective_scaling: float | None = None,
    use_all_facets: bool = False,
) -> tuple[list[np.ndarray], int]:
    """Generate and greedily accept hull-facet positions for ``lead_symbol`` atoms.

    Returns ``(accepted_positions, n_raw_candidates)``.
    """
    if max_to_place <= 0 or len(atoms) < 4:
        return [], 0
    current_radii = covalent_radii_array(atoms.get_chemical_symbols())
    mean_existing_radius = float(np.mean(current_radii))
    eff_min = (
        effective_min_distance
        if effective_min_distance is not None
        else min_distance_factor
    )
    bond_distance, min_dist, max_conn = compute_bond_distance_params(
        mean_existing_radius,
        lead_radius,
        cf,
        min_distance_factor,
        placement_radius_scaling,
        effective_min_distance=eff_min,
        effective_scaling=effective_scaling,
    )
    candidates = _generate_batch_positions_on_convex_hull(
        atoms,
        n_candidates=0 if use_all_facets else max_to_place,
        bond_distance=bond_distance,
        rng=rng,
        min_connectivity_dist=min_dist,
        max_connectivity_dist=max_conn,
        use_all_facets=use_all_facets,
        min_distance_factor=eff_min,
        new_atom_symbol=lead_symbol,
        connectivity_factor=cf,
    )
    if not candidates:
        return [], 0

    clash_scale = effective_clash_factor(eff_min)
    min_self = 2.0 * lead_radius * clash_scale

    accepted: list[np.ndarray] = []
    accepted_arr = np.empty((min(max_to_place, len(candidates)), 3), dtype=float)
    for pos in candidates:
        if len(accepted) >= max_to_place:
            break
        if accepted:
            d_acc = np.linalg.norm(accepted_arr[: len(accepted)] - pos, axis=1)
            if np.any(d_acc < min_self):
                continue
        accepted_arr[len(accepted)] = pos
        accepted.append(pos)
    return accepted, len(candidates)


def _get_cached_facet_properties(
    hull: ConvexHull, atoms: Atoms
) -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
    """Return cached read-only convex-hull facet properties keyed by ``positions``."""
    positions = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
    facet_key = (
        "facets",
        positions.tobytes(),
    )

    def _compute_frozen() -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
        props = _compute_facet_properties(hull, atoms)
        frozen: list[tuple[np.ndarray, np.ndarray, float]] = []
        for centroid, normal, area in props:
            c_arr = np.asarray(centroid, dtype=np.float64).copy()
            n_arr = np.asarray(normal, dtype=np.float64).copy()
            c_arr.setflags(write=False)
            n_arr.setflags(write=False)
            frozen.append((c_arr, n_arr, area))
        return tuple(frozen)

    return get_global_cache().get_or_compute(
        _CONVEX_HULL_CACHE_NS,
        facet_key,
        _compute_frozen,
    )


def get_largest_facets(
    atoms: Atoms, n_facets: int = 3
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Get the largest facets of a cluster's convex hull.

    Args:
        atoms: The Atoms object representing the cluster
        n_facets: Number of largest facets to return

    Returns:
        List of tuples (centroid, normal, area) for the largest facets, sorted
        by area (descending). For clusters with fewer than 4 atoms or for
        degenerate geometry, returns a single synthetic facet at the center of
        mass with unit area.

    """
    if len(atoms) < 4:
        center = atoms.get_center_of_mass()
        return [(center, np.array([1.0, 0.0, 0.0]), 1.0)]

    extent = resolve_cluster_extent(atoms.get_positions())
    if extent.kind != "3d" or extent.hull is None:
        center = atoms.get_center_of_mass()
        return [(center.copy(), extent.normal.copy(), 1.0)]

    facet_properties = _get_cached_facet_properties(extent.hull, atoms)
    facets = [(prop[0].copy(), prop[1].copy(), prop[2]) for prop in facet_properties]

    # Sort by area (descending) with deterministic rounded centroid tie-breaker
    facets.sort(
        key=lambda x: (
            -x[2],
            round(float(x[0][0]), 8),
            round(float(x[0][1]), 8),
            round(float(x[0][2]), 8),
        )
    )
    return facets[:n_facets]


def _classify_seed_geometry(atoms: Atoms) -> str:
    """Return ``single``, ``linear``, ``planar``, or ``3d``."""
    if len(atoms) <= 1:
        return "single"
    kind = resolve_cluster_extent(atoms.get_positions()).kind
    return "single" if kind == "insufficient" else kind


def union_find_components_from_edges(
    edges: Iterable[tuple[int, int]],
    *,
    n_nodes: int | None = None,
) -> dict[int, list[int]]:
    """Connected components from undirected edges.

    Dense mode (``n_nodes`` set): every index in ``0..n_nodes-1`` appears in some
    component (singletons included). Sparse mode (``n_nodes is None``): only nodes
    that appear in ``edges`` are returned.
    """
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for i, j in edges:
        union(int(i), int(j))

    if n_nodes is not None:
        for i in range(n_nodes):
            find(i)

    components: dict[int, list[int]] = {}
    for node in parent:
        components.setdefault(find(node), []).append(node)
    return components


def union_find_components(
    n_atoms: int, i_idx: np.ndarray, j_idx: np.ndarray
) -> dict[int, list[int]]:
    """Build connected components from bonded pair index arrays (dense)."""
    return union_find_components_from_edges(
        zip(i_idx.tolist(), j_idx.tolist(), strict=True),
        n_nodes=n_atoms,
    )


def bonded_pairs(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    *,
    dist: np.ndarray | None = None,
    radii: np.ndarray | None = None,
    tree: KDTree | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(i, j)`` index arrays (``i < j``) of covalently bonded pairs.

    Bonded means ``d(i, j) <=`` the threshold from
    :func:`~scgo.system_types.connectivity_factor.pair_bond_threshold`
    (global float, per-element, and/or per-pair multipliers).

    ``use_mic`` builds the full minimum-image distance matrix in one vectorised
    ASE call. A KDTree pre-filter would silently drop pairs that are only close
    through a periodic image, so it is used exclusively for the (non-periodic)
    open-boundary case, where it keeps large clusters near ``O(n log n)``.

    Optional ``dist`` / ``radii`` / ``tree`` reuse caller-built structures.
    """
    n_atoms = len(atoms)
    symbols = atoms.get_chemical_symbols()
    if radii is None:
        radii = covalent_radii_array(symbols)
    cf = normalize_connectivity_factor(connectivity_factor)
    cf_max = max_connectivity_scale(cf)

    if dist is not None or use_mic or n_atoms < KDTREE_THRESHOLD:
        if dist is None:
            dist = _pairwise_distances(
                atoms.get_positions(), cell=atoms.cell, pbc=atoms.pbc, use_mic=use_mic
            )
        thresh = bond_threshold_matrix(radii, symbols, cf)
        i_idx, j_idx = np.nonzero(np.triu(dist <= thresh, k=1))
        return i_idx, j_idx

    positions = atoms.get_positions()
    kdtree = tree if tree is not None else KDTree(positions)
    query_radius = 2.0 * float(np.max(radii)) * cf_max
    pairs = kdtree.query_pairs(query_radius, output_type="ndarray")
    if pairs.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    i_idx, j_idx = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(positions[i_idx] - positions[j_idx], axis=1)
    keep = d <= bond_thresholds_for_pairs(radii, symbols, i_idx, j_idx, cf)
    return i_idx[keep], j_idx[keep]


def find_connected_components(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool = False,
    *,
    dist: np.ndarray | None = None,
    radii: np.ndarray | None = None,
    tree: KDTree | None = None,
) -> dict[int, list[int]]:
    """Find connected components using Union-Find algorithm.

    Args:
        atoms: The Atoms object to check
        connectivity_factor: Connectivity multiplier (float or dict)
        use_mic: If True, use minimum image convention for distance calculations
        dist: Optional precomputed pairwise distance matrix
        radii: Optional precomputed covalent-radii array
        tree: Optional precomputed KDTree over positions (non-MIC path)

    Returns:
        Components dict mapping root to atom indices
    """
    if len(atoms) <= 1:
        return {0: [0] if len(atoms) == 1 else []}

    n_atoms = len(atoms)
    i_idx, j_idx = bonded_pairs(
        atoms, connectivity_factor, use_mic, dist=dist, radii=radii, tree=tree
    )
    return union_find_components(n_atoms, i_idx, j_idx)


def is_cluster_connected(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    use_mic: bool = False,
) -> bool:
    """Check if all atoms in a cluster are connected within the specified distance threshold.

    Uses a Union-Find algorithm to determine if all atoms form a single
    connected component where edges exist between atoms within the bond
    threshold from :mod:`scgo.system_types.connectivity_factor`.

    Non-periodic clusters with 50 or more atoms use scipy.spatial.KDTree for
    neighbor queries, giving roughly O(n log n) behavior instead of the O(n²)
    pairwise scan used for smaller clusters. ``use_mic`` always uses the full
    minimum-image distance matrix, because a KDTree on unwrapped positions
    cannot see neighbors that are only close through a periodic image.

    Args:
        atoms: The Atoms object to check
        connectivity_factor: Connectivity multiplier (float or per-element/pair dict).
                           Defaults to CONNECTIVITY_FACTOR (1.2).
        use_mic: If True, use minimum image convention for distance calculations.

    Returns:
        True if all atoms are in one connected component, False otherwise.
    """
    components = find_connected_components(atoms, connectivity_factor, use_mic)
    return len(components) <= 1


def _closest_inter_component_gap(
    components: Mapping[int, list[int]],
    dist: np.ndarray,
    radii: np.ndarray,
) -> tuple[float, float, tuple[int, int]] | None:
    """Return ``(min_distance, suggested_factor, (idx1, idx2))`` across components."""
    if len(components) <= 1:
        return None

    min_dist = float("inf")
    closest_pair: tuple[int, int] | None = None
    component_list = list(components.values())
    for ci in range(len(component_list)):
        for cj in range(ci + 1, len(component_list)):
            c1 = np.asarray(component_list[ci], dtype=int)
            c2 = np.asarray(component_list[cj], dtype=int)
            block = dist[np.ix_(c1, c2)]
            flat_idx = int(np.argmin(block))
            local_i, local_j = np.unravel_index(flat_idx, block.shape)
            d_ij = float(block[local_i, local_j])
            if d_ij < min_dist:
                min_dist = d_ij
                closest_pair = (int(c1[local_i]), int(c2[local_j]))

    if closest_pair is None:
        return None

    i1, i2 = closest_pair
    r1 = float(radii[i1])
    r2 = float(radii[i2])
    suggested_factor = (min_dist / (r1 + r2)) * CONNECTIVITY_SUGGESTION_BUFFER
    return min_dist, suggested_factor, closest_pair


def _format_disconnection_message(
    n_components: int,
    min_dist: float,
    suggested_factor: float,
    closest_pair: tuple[int, int],
    symbols: Sequence[str],
) -> str:
    """Format human-readable inter-component disconnection diagnostics."""
    i1, i2 = closest_pair
    return (
        f"Cluster has {n_components} disconnected components. "
        f"Closest atoms are {symbols[i1]}({i1}) and {symbols[i2]}({i2}) "
        f"at distance {min_dist:.3f}Å. "
        f"Suggested connectivity_factor: {suggested_factor:.2f}"
    )


def _build_connectivity_adjacency(
    cluster: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool = False,
    *,
    dist: np.ndarray | None = None,
    radii: np.ndarray | None = None,
) -> list[list[int]]:
    """Build an undirected adjacency list using covalent-radius connectivity."""
    n = len(cluster)
    adj: list[list[int]] = [[] for _ in range(n)]
    if n <= 1:
        return adj

    i_idx, j_idx = bonded_pairs(
        cluster, connectivity_factor, use_mic, dist=dist, radii=radii
    )
    for i, j in zip(i_idx.tolist(), j_idx.tolist(), strict=True):
        adj[i].append(j)
        adj[j].append(i)
    return adj


def _connected_without_node(adj: list[list[int]], n: int, remove_idx: int) -> bool:
    """Return True if the graph stays connected after removing ``remove_idx``."""
    if n <= 2:
        return True
    start = next((i for i in range(n) if i != remove_idx), None)
    if start is None:
        return True
    visited = {remove_idx}
    stack = [start]
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        stack.extend(adj[u])
    return len(visited) == n


def _identify_safe_removal_candidates(
    cluster: Atoms,
    candidate_indices: list[int],
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool = False,
    max_to_check: int = 10,
    *,
    dist: np.ndarray | None = None,
    radii: np.ndarray | None = None,
    max_safe: int | None = None,
) -> list[int]:
    """Identify which candidates can be safely removed without disconnecting.

    Builds the connectivity graph once and tests each candidate via a
    mask/articulation-style reachability check (no per-candidate ``Atoms.copy``).

    Args:
        cluster: The cluster to analyze
        candidate_indices: List of atom indices to test for safe removal
        connectivity_factor: Connectivity multiplier (float or dict)
        use_mic: If True, use minimum image convention for distance calculations
        max_to_check: Maximum number of candidates to check (for performance)
        dist: Optional precomputed pairwise distance matrix
        radii: Optional precomputed covalent-radii array
        max_safe: Optional cap on safe candidates to return (enables early exit)

    Returns:
        List of atom indices that can be safely removed without disconnecting
        the cluster. Empty list if none are safe or if cluster is too small.
    """
    if len(cluster) <= 2 or not candidate_indices:
        return []
    if max_safe is not None and max_safe <= 0:
        return []

    candidates_to_check = candidate_indices[:max_to_check]
    n = len(cluster)
    adj = _build_connectivity_adjacency(
        cluster,
        connectivity_factor,
        use_mic=use_mic,
        dist=dist,
        radii=radii,
    )
    safe_candidates: list[int] = []

    for idx in candidates_to_check:
        if idx >= n or idx < 0:
            continue
        if _connected_without_node(adj, n, idx):
            safe_candidates.append(idx)
            if max_safe is not None and len(safe_candidates) >= max_safe:
                break

    return safe_candidates


class StructureDiagnostics:
    """Container for comprehensive structure diagnostics.

    Attributes:
        is_valid: True if structure has no clashes and is connected
        has_clashes: True if atomic clashes were detected
        is_disconnected: True if cluster has multiple disconnected components
        clash_details: List of clash description strings
        n_components: Number of disconnected components (1 if connected)
        closest_inter_component_distance: Distance between closest atoms in different components
        suggested_connectivity_factor: Connectivity factor needed to connect all components
        summary: Human-readable summary of all issues
    """

    def __init__(
        self,
        is_valid: bool,
        has_clashes: bool,
        is_disconnected: bool,
        clash_details: list[str],
        n_components: int,
        closest_inter_component_distance: float,
        suggested_connectivity_factor: float,
        summary: str,
        disconnection_message: str = "",
        n_clashes: int | None = None,
    ) -> None:
        self.is_valid = is_valid
        self.has_clashes = has_clashes
        self.is_disconnected = is_disconnected
        self.clash_details = clash_details
        self.n_clashes = len(clash_details) if n_clashes is None else int(n_clashes)
        self.n_components = n_components
        self.closest_inter_component_distance = closest_inter_component_distance
        self.suggested_connectivity_factor = suggested_connectivity_factor
        self.summary = summary
        self.disconnection_message = disconnection_message


def get_structure_diagnostics(
    atoms: Atoms,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool = False,
    *,
    check_clashes: bool = True,
    check_connectivity: bool = True,
    compute_gap: bool = True,
) -> StructureDiagnostics:
    """Get comprehensive diagnostics for a cluster structure.

    This function analyzes both clashes and connectivity issues and returns
    detailed diagnostic information useful for debugging initialization failures.

    Args:
        atoms: The Atoms object to analyze
        min_distance_factor: Factor to scale covalent radii for minimum distance checks
        connectivity_factor: Connectivity multiplier (float or dict)
        use_mic: If True, use minimum image convention for distance calculations
        check_clashes: Whether to compute atomic clash diagnostics
        check_connectivity: Whether to compute connected-component diagnostics
        compute_gap: Whether to compute closest inter-component gap when disconnected

    Returns:
        StructureDiagnostics object containing detailed analysis results. At
        most 10 clash details are collected.
    """
    cf = normalize_connectivity_factor(connectivity_factor)
    cf_scale = max_connectivity_scale(cf)
    if len(atoms) == 0:
        return StructureDiagnostics(
            is_valid=True,
            has_clashes=False,
            is_disconnected=False,
            clash_details=[],
            n_components=0,
            closest_inter_component_distance=0.0,
            suggested_connectivity_factor=cf_scale,
            summary="Empty cluster",
        )

    symbols = atoms.get_chemical_symbols()
    radii_arr = covalent_radii_array(symbols)
    positions = atoms.get_positions()
    use_kdtree = not use_mic and len(atoms) >= KDTREE_THRESHOLD
    need_dist = (check_clashes or check_connectivity) and not use_kdtree
    dist = (
        _pairwise_distances(positions, cell=atoms.cell, pbc=atoms.pbc, use_mic=use_mic)
        if need_dist
        else None
    )

    total_clashes = 0
    clash_details: list[str] = []
    tree: KDTree | None = None
    if check_clashes:
        if use_kdtree:
            clash_factor = effective_clash_factor(min_distance_factor)
            query_radius = 2.0 * float(np.max(radii_arr)) * clash_factor
            if query_radius > 0.0:
                tree = KDTree(positions)
                pairs = tree.query_pairs(query_radius, output_type="ndarray")
                if pairs.size > 0:
                    p_i, p_j = pairs[:, 0], pairs[:, 1]
                    d_pairs = np.linalg.norm(positions[p_i] - positions[p_j], axis=1)
                    min_allowed_pairs = (radii_arr[p_i] + radii_arr[p_j]) * clash_factor
                    clash_mask = d_pairs < min_allowed_pairs
                    c_i = p_i[clash_mask]
                    c_j = p_j[clash_mask]
                    c_d = d_pairs[clash_mask]
                    c_min = min_allowed_pairs[clash_mask]
                    total_clashes = int(len(c_i))
                    if total_clashes > 0:
                        order = np.lexsort((c_j, c_i))[:10]
                        for idx in order.tolist():
                            i, j = int(c_i[idx]), int(c_j[idx])
                            distance = float(c_d[idx])
                            min_allowed = float(c_min[idx])
                            clash_details.append(
                                f"{symbols[i]}({i})-{symbols[j]}({j}): "
                                f"{distance:.3f}Å < {min_allowed:.3f}Å "
                                f"(gap: {min_allowed - distance:.3f}Å)"
                            )
        elif dist is not None:
            clash_thresh = clash_threshold_matrix(radii_arr, min_distance_factor)
            clash_i, clash_j = np.nonzero(np.triu(dist < clash_thresh, k=1))
            total_clashes = int(len(clash_i))
            for i, j in zip(clash_i[:10].tolist(), clash_j[:10].tolist(), strict=True):
                distance = float(dist[i, j])
                min_allowed = float(clash_thresh[i, j])
                clash_details.append(
                    f"{symbols[i]}({i})-{symbols[j]}({j}): "
                    f"{distance:.3f}Å < {min_allowed:.3f}Å "
                    f"(gap: {min_allowed - distance:.3f}Å)"
                )
    has_clashes = total_clashes > 0

    n_components = 1
    is_disconnected = False
    closest_inter_component_distance = 0.0
    suggested_connectivity_factor = cf_scale
    disconnection_message = ""
    if check_connectivity:
        components = find_connected_components(
            atoms, cf, use_mic, dist=dist, radii=radii_arr, tree=tree
        )
        n_components = len(components)
        is_disconnected = n_components > 1
        if is_disconnected and compute_gap:
            if dist is None:
                dist = _pairwise_distances(
                    positions, cell=atoms.cell, pbc=atoms.pbc, use_mic=use_mic
                )
            gap = _closest_inter_component_gap(components, dist, radii_arr)
            if gap is not None:
                (
                    closest_inter_component_distance,
                    suggested_connectivity_factor,
                    closest_pair,
                ) = gap
                disconnection_message = _format_disconnection_message(
                    n_components,
                    closest_inter_component_distance,
                    suggested_connectivity_factor,
                    closest_pair,
                    symbols,
                )

    summary_parts = []
    if has_clashes:
        summary_parts.append(
            f"Clashes ({total_clashes}): {'; '.join(clash_details[:3])}"
            + (f" (+{total_clashes - 3} more)" if total_clashes > 3 else "")
        )
    if is_disconnected:
        uniform_note = ""
        if not cf.is_global():
            uniform_note = " (uniform factor that would connect this pair)"
        summary_parts.append(
            f"Disconnected: {n_components} components, "
            f"gap={closest_inter_component_distance:.3f}Å, "
            f"suggested factor={suggested_connectivity_factor:.2f}{uniform_note}"
        )

    if summary_parts:
        summary = "; ".join(summary_parts)
    else:
        summary = "Structure is valid (no clashes, connected)"

    return StructureDiagnostics(
        is_valid=not has_clashes and not is_disconnected,
        has_clashes=has_clashes,
        is_disconnected=is_disconnected,
        clash_details=clash_details,
        n_components=n_components,
        closest_inter_component_distance=closest_inter_component_distance,
        suggested_connectivity_factor=suggested_connectivity_factor,
        summary=summary,
        disconnection_message=disconnection_message,
        n_clashes=total_clashes,
    )


def format_clash_error(
    clash_details: Sequence[str],
    min_distance_factor: float,
    *,
    header: str | None = None,
    max_details: int = 5,
) -> str:
    """Format atomic clash diagnostic lines with an optional header."""
    body = (
        f"Atomic clashes detected with min_distance_factor={min_distance_factor}:\n"
        f"  " + "\n  ".join(clash_details[:max_details])
    )
    return f"{header}\n{body}" if header else body


def validate_cluster_structure(
    atoms: Atoms,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    check_clashes: bool = True,
    check_connectivity: bool = True,
    use_mic: bool = False,
) -> tuple[bool, str]:
    """Validate a cluster structure for clashes and connectivity.

    This function provides a centralized validation that ensures all returned
    cluster structures meet the specified constraints. It checks for atomic
    clashes and connectivity using the same logic as the placement algorithms.

    Args:
        atoms: The Atoms object to validate
        min_distance_factor: Factor to scale covalent radii for minimum distance checks
        connectivity_factor: Connectivity multiplier (float or dict)
        check_clashes: Whether to check for atomic clashes (default: True)
        check_connectivity: Whether to check connectivity (default: True)
        use_mic: If True, use minimum image convention for distance calculations

    Returns:
        Tuple of (is_valid, error_message). If is_valid is True, error_message is empty.
        If is_valid is False, error_message contains diagnostic information.

    """
    # Early exit if no checks requested
    if not check_clashes and not check_connectivity:
        return True, ""

    cf = normalize_connectivity_factor(connectivity_factor)
    diagnostics = get_structure_diagnostics(
        atoms,
        min_distance_factor,
        cf,
        use_mic,
        check_clashes=check_clashes,
        check_connectivity=check_connectivity,
        compute_gap=False,
    )

    # Filter based on what checks are requested
    has_issues = False
    error_parts = []

    if check_clashes and diagnostics.has_clashes:
        has_issues = True
        error_parts.append(
            format_clash_error(diagnostics.clash_details, min_distance_factor)
        )

    if check_connectivity and diagnostics.is_disconnected:
        has_issues = True
        error_parts.append(
            f"Cluster is not connected with connectivity_factor="
            f"{format_connectivity_factor(cf)}. "
            f"Atoms are not within bonding distance of each other.",
        )

    if has_issues:
        composition = atoms.get_chemical_formula()
        error_message = (
            f"Validation failed for {composition} cluster ({len(atoms)} atoms):\n"
            + "\n".join(error_parts)
        )
        return False, error_message

    return True, ""


def _set_cubic_cell_and_center(atoms: Atoms, cell_side: float) -> None:
    """Set a cubic cell of the given side and center the atoms within it.

    Replaces the repeated ``atoms.set_cell([cell_side, cell_side, cell_side])``
    followed by ``atoms.center()`` pattern used across the initialization
    modules.

    Args:
        atoms: Atoms object to modify in place.
        cell_side: Cubic cell side length.
    """
    atoms.set_cell([cell_side, cell_side, cell_side])
    atoms.center()


def rotate_atoms_randomly(
    atoms: Atoms,
    rng: np.random.Generator,
    *,
    center: bool = False,
) -> Atoms:
    """Return a defensive SO(3)-rotated copy of ``atoms`` about its COM."""
    rotated = copy_atoms(atoms)
    if center:
        rotated.center()
    if len(rotated) == 0:
        return rotated
    rot = random_rotation_matrix(rng)
    rotated.set_positions(
        rotate_positions_about_point(
            rotated.get_positions(), rotated.get_center_of_mass(), rot
        )
    )
    return rotated


def _remap_rep_indices(reps: Sequence[int], perm: np.ndarray) -> list[int]:
    """Remap symmetry representative indices after applying index permutation ``perm``."""
    inv = {int(old_idx): new_idx for new_idx, old_idx in enumerate(perm)}
    return [inv[r] for r in reps if r in inv]


def composition_reorder_indices[T](
    source: Sequence[T],
    target: Sequence[T],
    *,
    mismatch_msg: str = "Generated cluster symbols do not match requested composition.",
) -> np.ndarray:
    """Compute index permutation mapping ``source`` onto ``target``."""
    if len(source) != len(target):
        raise SCGOValidationError(mismatch_msg)
    buckets: dict[T, list[int]] = {}
    for j, item in enumerate(source):
        buckets.setdefault(item, []).append(j)
    offsets: dict[T, int] = {}
    perm = np.empty(len(target), dtype=np.intp)
    for i, item in enumerate(target):
        indices = buckets.get(item)
        pos_in_bucket = offsets.get(item, 0)
        if indices is None or pos_in_bucket >= len(indices):
            raise SCGOValidationError(mismatch_msg)
        perm[i] = indices[pos_in_bucket]
        offsets[item] = pos_in_bucket + 1
    return perm


def reorder_cluster_to_composition(cluster: Atoms, composition: Sequence[str]) -> Atoms:
    """Reorder cluster atoms to match the campaign composition symbol sequence.

    GA cut-and-splice pairing requires identical per-index atomic numbers across
    parents, so all structures for a given composition must share the same order.

    Raises:
        SCGOValidationError: If the cluster symbols cannot be matched one-to-one
            with ``composition``.
    """
    desired = list(composition)
    current = cluster.get_chemical_symbols()
    if len(current) != len(desired):
        raise SCGOValidationError(
            f"Generated cluster has {len(current)} atoms, expected {len(desired)} "
            "for requested composition."
        )
    if current == desired:
        return cluster if type(cluster) is Atoms else Atoms(cluster)

    selection = composition_reorder_indices(current, desired)
    sub = cluster[selection]
    out = sub if type(sub) is Atoms else Atoms(sub)
    reps = get_tag(out, TAG_REPRESENTATIVES, None)
    if isinstance(reps, list):
        kvp = out.info.get("key_value_pairs")
        if isinstance(kvp, dict):
            out.info["key_value_pairs"] = dict(kvp)
        set_tags(out, **{TAG_REPRESENTATIVES: _remap_rep_indices(reps, selection)})
    val_params_raw = out.info.get("scgo_validation_params")
    if isinstance(val_params_raw, str):
        try:
            parsed = json.loads(val_params_raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and {"floor", "cf", "comp"} <= parsed.keys():
            parsed["comp"] = list(desired)
            out.info["scgo_validation_params"] = json.dumps(
                parsed, separators=(",", ":")
            )
    return out


def mark_validation_complete(
    atoms: Atoms,
    *,
    steric_floor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    composition: Sequence[str] | None = None,
) -> None:
    """Flag ``atoms`` as validated along with the parameters it satisfied."""
    cf_key = connectivity_factor_cache_key(
        normalize_connectivity_factor(connectivity_factor)
    )
    comp_list = (
        [str(s) for s in composition]
        if composition is not None
        else list(atoms.get_chemical_symbols())
    )
    atoms.info["scgo_validation_complete"] = True
    # Store as a plain JSON string (not a nested tuple) so ASE extxyz round-trips
    # it cleanly without triggering numpy's inhomogeneous-array _JSON parser.
    atoms.info["scgo_validation_params"] = json.dumps(
        {
            "floor": round(float(steric_floor), 6),
            "cf": cf_key,
            "comp": comp_list,
        },
        separators=(",", ":"),
    )


def _tuples_to_lists(obj: object) -> object:
    if isinstance(obj, tuple):
        return [_tuples_to_lists(x) for x in obj]
    return obj


def is_validation_complete_for(
    atoms: Atoms,
    *,
    steric_floor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    composition: Sequence[str] | None = None,
) -> bool:
    """Return True when ``atoms`` was already validated at >= requested strictness."""
    if not atoms.info.get("scgo_validation_complete"):
        return False
    params = atoms.info.get("scgo_validation_params")
    if not isinstance(params, str):
        return False
    try:
        parsed = json.loads(params)
    except ValueError:
        return False
    if not isinstance(parsed, dict) or not ({"floor", "cf", "comp"} <= parsed.keys()):
        return False
    val_comp = parsed["comp"]
    if not isinstance(val_comp, list):
        return False
    if float(parsed["floor"]) + 1e-6 < float(steric_floor):
        return False
    req_cf_key = connectivity_factor_cache_key(
        normalize_connectivity_factor(connectivity_factor)
    )
    if parsed["cf"] != _tuples_to_lists(req_cf_key):
        return False
    return composition is None or tuple(val_comp) == tuple(composition)


def validate_cluster(
    atoms: Atoms,
    composition: list[str] | None = None,
    min_distance_factor: float | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    check_clashes: bool = True,
    check_connectivity: bool | None = None,
    sort_atoms: bool = True,
    raise_on_failure: bool = False,
    source: str = "",
    use_mic: bool = False,
) -> tuple[Atoms, bool, str]:
    """Unified cluster validation with comprehensive checks.

    This function consolidates all validation logic used across the initialization
    module. It can check composition, clashes, connectivity, and optionally sort
    atoms by element.

    Args:
        atoms: The Atoms object to validate
        composition: Optional expected composition to verify exact match
        min_distance_factor: Factor for minimum distance checks. If None, uses
                           BLMIN_RATIO_DEFAULT (the steric floor).
        connectivity_factor: Connectivity multiplier (float or dict)
        check_clashes: Whether to check for atomic clashes (default: True)
        check_connectivity: Whether to check connectivity. If None, auto-detects
                          based on atom count (>2 atoms)
        sort_atoms: When True and ``composition`` is set, reorder atoms to match
            the composition list (required for GA pairing). When True without
            ``composition``, fall back to alphabetical element sort.
        raise_on_failure: Whether to raise SCGOValidationError on validation failure
        source: Context string for error messages (e.g., "template", "seed+growth")
        use_mic: If True, use minimum image convention for distance calculations

    Returns:
        Tuple of (validated_atoms, is_valid, error_message). If is_valid is True,
        error_message is empty. validated_atoms may be reordered if sort_atoms=True.

    Raises:
        SCGOValidationError: If raise_on_failure=True and validation fails, or
            if reordering to ``composition`` is requested but the cluster
            symbols do not match it.

    """
    # Auto-detect if we should check connectivity
    if check_connectivity is None:
        check_connectivity = should_check_connectivity(atoms)

    # Use default min_distance_factor if not provided and checks are requested
    effective_min_distance = (
        BLMIN_RATIO_DEFAULT if min_distance_factor is None else min_distance_factor
    )

    # Verify exact composition if provided
    if composition is not None and not _verify_exact_composition(atoms, composition):
        expected_counts = get_composition_counts(composition)
        actual_counts = get_composition_counts(atoms.get_chemical_symbols())
        error_msg = (
            f"{'[' + source + '] ' if source else ''}Composition mismatch. "
            f"Expected {composition} (counts: {expected_counts}), "
            f"got {atoms.get_chemical_symbols()} (counts: {actual_counts})"
        )
        if raise_on_failure:
            raise SCGOValidationError(error_msg)
        return atoms, False, error_msg

    # Canonicalize atom order for GA-compatible pairing
    if sort_atoms:
        if composition is not None:
            atoms = reorder_cluster_to_composition(atoms, composition)
        else:
            atoms = _sort_atoms_by_element(atoms)

    # Validate structure (clashes and connectivity)
    if check_clashes or check_connectivity:
        is_valid, error_message = validate_cluster_structure(
            atoms,
            effective_min_distance,
            connectivity_factor,
            check_clashes=check_clashes,
            check_connectivity=check_connectivity,
            use_mic=use_mic,
        )

        if not is_valid:
            full_error = f"{'[' + source + '] ' if source else ''}{error_message}"
            if raise_on_failure:
                raise SCGOValidationError(full_error)
            return atoms, False, full_error

    return atoms, True, ""


def _sort_atoms_by_element(atoms: Atoms) -> Atoms:
    """Sort atoms by element symbol to ensure consistent ordering."""
    if len(atoms) <= 1:
        return atoms
    reordered = reorder_cluster_to_composition(
        atoms, sorted(atoms.get_chemical_symbols())
    )
    if reordered is atoms:
        reordered = Atoms(atoms)
    if atoms.calc is not None:
        reordered.calc = atoms.calc
    return reordered


def should_check_connectivity(atoms: Atoms, *, uses_surface: bool = False) -> bool:
    """Determine if connectivity check should be performed for a cluster.

    Connectivity checks are only meaningful for clusters with more than 2 atoms.
    For very small clusters (<= 2 atoms), the notion of connectivity is ambiguous.

    Whole-structure connectivity is never meaningful for surface systems: a
    multi-layer slab (e.g. graphite) is not internally covalently bonded through
    the stack, so checking the whole slab+adsorbate structure would wrongly reject
    every surface trial. Surface connectivity is instead enforced per mobile
    subgroup by :func:`~scgo.system_types.validate_structure_for_system_type`.

    Args:
        atoms: The Atoms object to check.
        uses_surface: When True (whole structure includes a slab), return False.

    Returns:
        True if connectivity should be checked, False otherwise.
    """
    if uses_surface:
        return False
    return len(atoms) > 2


def _verify_exact_composition(atoms: Atoms, composition: list[str]) -> bool:
    """Verify that atoms object has exactly the composition specified.

    Args:
        atoms: The Atoms object to verify
        composition: Target composition list

    Returns:
        True if composition matches exactly, False otherwise
    """
    if len(atoms) != len(composition):
        return False

    atoms_symbols = atoms.get_chemical_symbols()
    atoms_counts = get_composition_counts(atoms_symbols)
    comp_counts = get_composition_counts(composition)

    return atoms_counts == comp_counts


def _cycle_composition_to_length(
    composition: Sequence[str], target_length: int
) -> list[str]:
    """Cycle a composition sequence to match a target length, producing exact element counts.

    This function repeats the composition as many times as needed to reach
    the target length, then truncates to exactly match the target length. This
    produces exact element counts that match what cycling the pattern would create.

    Args:
        composition: Sequence of element symbols to cycle
        target_length: Target length for the resulting composition list

    Returns:
        List of element symbols with length equal to target_length

    Raises:
        SCGOValidationError: If ``composition`` is empty

    Example:
        >>> _cycle_composition_to_length(["Pt", "Au"], 5)
        ["Pt", "Au", "Pt", "Au", "Pt"]
    """
    comp = list(composition)
    if not comp:
        raise SCGOValidationError("Cannot cycle empty composition to target length")

    if target_length <= 0:
        return []

    n_cycles = (target_length // len(comp)) + (
        1 if target_length % len(comp) > 0 else 0
    )
    return (comp * n_cycles)[:target_length]


def _compute_composition_delta(
    base_counts: Mapping[str, int],
    target_counts: Mapping[str, int],
) -> tuple[list[str], dict[str, int]]:
    """Compute atoms to add and remove to match target composition.

    Args:
        base_counts: Current composition counts.
        target_counts: Target composition counts.

    Returns:
        ``(atoms_to_add, atoms_to_remove)`` where ``atoms_to_add`` is a list of
        symbols in target-count key order and ``atoms_to_remove`` maps element
        to removal count.
    """
    base = Counter(base_counts)
    target = Counter(target_counts)
    atoms_to_add = list((target - base).elements())
    atoms_to_remove = dict(base - target)
    return atoms_to_add, atoms_to_remove


def _check_composition_feasibility(
    base_composition: list[str],
    target_composition: list[str],
    operation: str = "grow",
) -> tuple[bool, str]:
    """Check if composition change is feasible.

    Validates whether it's possible to transform base_composition into
    target_composition through growth or reduction operations.

    Args:
        base_composition: Current composition as list of element symbols
        target_composition: Target composition as list of element symbols
        operation: Type of operation - "grow" or "reduce" (affects error messages)

    Returns:
        Tuple of (is_feasible, error_message):
        - is_feasible: True if operation is possible, False otherwise
        - error_message: Empty string if feasible, detailed error message if not
    """
    # Handle empty composition cases
    if not base_composition:
        if not target_composition or operation == "grow":
            return True, ""
        return False, (
            f"Cannot {operation} from empty composition to non-empty target "
            f"{target_composition}. Use growth operation instead."
        )

    if not target_composition:
        if operation == "reduce":
            return True, ""
        return False, (
            f"Cannot {operation} from non-empty composition {base_composition} "
            f"to empty target. Use reduction operation instead."
        )

    base_counts = get_composition_counts(base_composition)
    target_counts = get_composition_counts(target_composition)

    atoms_to_add, atoms_to_remove = _compute_composition_delta(
        base_counts, target_counts
    )

    if operation == "grow" and atoms_to_remove:
        removal_details = ", ".join(
            f"{elem} (excess {count})" for elem, count in atoms_to_remove.items()
        )
        return False, (
            f"Cannot grow from {base_composition} to {target_composition}: "
            f"base has excess atoms that must be removed first ({removal_details})"
        )

    base_total = sum(base_counts.values())
    target_total = sum(target_counts.values())

    if operation == "reduce" and target_total > base_total:
        return False, (
            f"Cannot reduce from {base_total} atoms to {target_total} atoms. "
            f"Target has more atoms than base. Use growth operation instead."
        )

    if operation == "reduce" and atoms_to_add:
        missing_counts = Counter(atoms_to_add)
        missing_details = ", ".join(
            f"{elem} (missing {count})"
            for elem, count in sorted(missing_counts.items())
        )
        return False, (
            f"Cannot reduce from {base_composition} to {target_composition}: "
            f"target requires atoms absent from base ({missing_details})"
        )

    return True, ""


def clear_convex_hull_cache() -> None:
    """Clear the convex hull / cluster-extent computation cache."""
    get_global_cache().clear_namespace(_CONVEX_HULL_CACHE_NS)
