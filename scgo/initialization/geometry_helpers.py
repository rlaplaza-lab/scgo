"""Geometric utility functions for cluster structure generation.

This module provides helper functions for placing atoms based on cluster geometry,
particularly using convex hull analysis to guide growth strategies.
"""

from __future__ import annotations

import hashlib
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

from scgo.database.cache import get_global_cache
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_matrix,
    bond_thresholds_for_pairs,
    bond_thresholds_to_atom,
    clash_threshold_matrix,
    effective_clash_factor,
    format_connectivity_factor,
    max_connectivity_scale,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.geometry_math import (
    ROTATION_AXIS_TOLERANCE,
    normalize_or,
    rotate_positions_about_point,
    rotation_matrix_a_to_b,
)
from scgo.utils.geometry_math import (
    pairwise_distances as _pairwise_distances,
)
from scgo.utils.helpers import get_composition_counts
from scgo.utils.logging import get_logger

from .atomic_radii import covalent_radii_array, get_covalent_radius
from .initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
    CONNECTIVITY_SUGGESTION_BUFFER,
    CONVEX_HULL_PERTURBATION_SCALE,
    CONVEX_HULL_VOLUME_TOLERANCE,
    KDTREE_THRESHOLD,
    LINEAR_GEOMETRY_TOLERANCE,
    SMART_FILTERING_PERTURBATION_SCALE,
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
        f"min_distance_factor→{max(min_distance_factor * 0.8, 0.3):.2f}",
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


def _unit_vector(v: np.ndarray) -> np.ndarray:
    return normalize_or(v, tol=ROTATION_AXIS_TOLERANCE)


def _perpendicular_unit(axis: np.ndarray) -> np.ndarray:
    axis = _unit_vector(axis)
    ref = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(axis, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=float)
    return _unit_vector(np.cross(axis, ref))


def _get_positions_hash(positions: np.ndarray) -> str:
    """SHA256 digest of position bytes (paired with raw bytes in cache keys)."""
    return hashlib.sha256(positions.tobytes()).hexdigest()


def _positions_cache_token(positions: np.ndarray) -> tuple[str, bytes]:
    """Return ``(sha256_hex, raw_bytes)`` with a single ``tobytes()`` call."""
    raw = positions.tobytes()
    return hashlib.sha256(raw).hexdigest(), raw


def _get_cached_hull(positions: np.ndarray) -> ConvexHull:
    """Get 3D convex hull from cache or compute it.

    Raises:
        SCGOValidationError: Fewer than 4 points or degenerate Qhull failure.
    """
    if len(positions) < 4:
        raise SCGOValidationError(
            f"Convex hull requires at least 4 points in 3D, got {len(positions)}"
        )

    positions_hash, positions_bytes = _positions_cache_token(positions)

    def compute_hull() -> ConvexHull:
        try:
            return ConvexHull(positions)
        except (QhullError, ValueError) as e:
            raise SCGOValidationError(
                f"Convex hull computation failed for {len(positions)} points: {e}"
            ) from e

    return get_global_cache().get_or_compute(
        _CONVEX_HULL_CACHE_NS,
        (positions_hash, positions_bytes),
        compute_hull,
    )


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
        axis = _unit_vector(positions[1] - positions[0])
        return ClusterExtent(
            kind="linear",
            vertices=np.array([0, 1], dtype=np.intp),
            normal=_perpendicular_unit(axis),
            axis=axis,
        )

    centered = positions - np.mean(positions, axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(centered.T))
    lam0, lam1, lam2 = (float(eigenvalues[i]) for i in range(3))
    scale = max(lam2, 1e-30)
    tol = LINEAR_GEOMETRY_TOLERANCE * scale

    if lam0 < tol and lam1 < tol:
        axis = _unit_vector(eigenvectors[:, 2])
        proj = centered @ axis
        return ClusterExtent(
            kind="linear",
            vertices=np.array(
                [int(np.argmin(proj)), int(np.argmax(proj))], dtype=np.intp
            ),
            normal=_perpendicular_unit(axis),
            axis=axis,
        )

    normal = _unit_vector(eigenvectors[:, 0])

    def _planar_vertices() -> np.ndarray:
        e1, e2 = _unit_vector(eigenvectors[:, 1]), _unit_vector(eigenvectors[:, 2])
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
        hull = _get_cached_hull(positions)
        if hull.volume < CONVEX_HULL_VOLUME_TOLERANCE:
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
    except (SCGOValidationError, ValueError, QhullError):
        return ClusterExtent(
            kind="planar",
            vertices=_planar_vertices(),
            normal=normal,
            axis=None,
        )


def resolve_cluster_extent(positions: np.ndarray) -> ClusterExtent:
    """Cached PCA + optional 3D hull; avoids Qhull dumps on linear/planar sets."""
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    pos_hash, pos_bytes = _positions_cache_token(positions)
    key = ("extent", pos_hash, pos_bytes)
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


def _adjust_bond_distance_for_facet_geometry(
    bond_distance: float,
    min_centroid_dist: float,
    max_centroid_dist: float,
    min_connectivity_dist: float | None,
    max_connectivity_dist: float | None,
) -> float:
    """Adjust bond distance based on facet geometry constraints.

    Caps the bond distance so that a new atom placed along the facet normal
    stays within ``max_connectivity_dist`` of the closest facet vertex, and
    raises it again when the geometry allows keeping the atom at least
    ``min_connectivity_dist`` away from the farthest facet vertex. Facets whose
    closest vertex already sits beyond ``max_connectivity_dist``, and calls
    without both connectivity bounds, leave the bond distance unchanged.

    Args:
        bond_distance: Initial bond distance for placement
        min_centroid_dist: Minimum distance from centroid to facet vertices
        max_centroid_dist: Maximum distance from centroid to facet vertices
        min_connectivity_dist: Minimum connectivity distance threshold
        max_connectivity_dist: Maximum connectivity distance threshold

    Returns:
        Adjusted bond distance that satisfies geometry constraints
    """
    adjusted_bond_distance = bond_distance
    if (
        min_connectivity_dist is not None
        and max_connectivity_dist is not None
        and min_centroid_dist < max_connectivity_dist
    ):
        # Calculate maximum bond_distance that ensures connectivity
        # Use strict constraint: no relaxation of connectivity threshold
        max_bond_from_geometry = np.sqrt(
            max_connectivity_dist**2 - min_centroid_dist**2
        )
        if max_bond_from_geometry > 0:
            adjusted_bond_distance = min(bond_distance, max_bond_from_geometry)
            # Also ensure it's at least the minimum if possible
            if min_centroid_dist < min_connectivity_dist:
                diff_sq = min_connectivity_dist**2 - max_centroid_dist**2
                if diff_sq > 0:
                    min_bond_from_geometry = np.sqrt(diff_sq)
                    adjusted_bond_distance = max(
                        adjusted_bond_distance, min_bond_from_geometry
                    )
    return adjusted_bond_distance


def compute_bond_distance_params(
    max_existing_radius: float,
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
        max_existing_radius: Max covalent radius among existing atoms.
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
    base = max_existing_radius + avg_new_radius
    if existing_symbol is not None and new_symbol is not None:
        max_conn = pair_bond_threshold(
            max_existing_radius,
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
) -> list[tuple[np.ndarray, np.ndarray, float, tuple[float, float]]]:
    """Compute properties for all facets of a convex hull.

    Args:
        hull: ConvexHull object from scipy
        atoms: Atoms object to compute facet properties for

    Returns:
        List of tuples (centroid, normal, area, (min_centroid_dist, max_centroid_dist))
        for each facet
    """
    positions = atoms.get_positions()
    center_of_mass = atoms.get_center_of_mass()
    equations = getattr(hull, "equations", None)
    facet_properties = []

    for simplex_idx, simplex_indices in enumerate(hull.simplices):
        facet_positions = positions[simplex_indices]

        v1 = facet_positions[1] - facet_positions[0]
        v2 = facet_positions[2] - facet_positions[0]
        centroid = np.mean(facet_positions, axis=0)

        centroid_to_vertices = [
            float(np.linalg.norm(vertex_pos - centroid))
            for vertex_pos in facet_positions
        ]
        min_centroid_dist = min(centroid_to_vertices)
        max_centroid_dist = max(centroid_to_vertices)

        cross = np.cross(v1, v2)
        cross_norm = float(np.linalg.norm(cross))
        if cross_norm <= 1e-12:
            area = 0.0
            if equations is not None and simplex_idx < len(equations):
                normal = normalize_or(equations[simplex_idx, :3])
            else:
                normal = normalize_or(centroid - center_of_mass)
        else:
            area = 0.5 * cross_norm
            normal = cross / cross_norm

        # Ensure normal points outwards from the center of mass
        if np.dot(normal, centroid - center_of_mass) < 0:
            normal = -normal

        facet_properties.append(
            (centroid, normal, area, (min_centroid_dist, max_centroid_dist))
        )

    return facet_properties


def _compute_facet_placement_base(
    centroid: np.ndarray,
    min_centroid_dist: float,
    max_connectivity_dist: float | None,
    positions: np.ndarray,
    hull: ConvexHull | None,
    original_facet_idx: int | None,
) -> np.ndarray:
    """Return placement anchor on a facet (centroid, or interpolated toward nearest vertex)."""
    facet_size_ratio = (
        min_centroid_dist / max_connectivity_dist
        if max_connectivity_dist is not None and max_connectivity_dist > 0
        else 0.0
    )
    if (
        facet_size_ratio > 0.6
        and hull is not None
        and original_facet_idx is not None
        and original_facet_idx < len(hull.simplices)
    ):
        facet_vertex_positions = positions[hull.simplices[original_facet_idx]]
        vertex_dists = np.linalg.norm(facet_vertex_positions - centroid, axis=1)
        nearest_vertex = facet_vertex_positions[int(np.argmin(vertex_dists))]

        if facet_size_ratio <= 1.0:
            interpolation_factor = (facet_size_ratio - 0.6) / 0.4 * 0.5
        else:
            interpolation_factor = min(1.0, 0.5 + (facet_size_ratio - 1.0) / 0.5 * 0.5)
        return (
            centroid * (1.0 - interpolation_factor)
            + nearest_vertex * interpolation_factor
        )
    return centroid


def _filter_safe_facets_for_placement(
    facet_properties: list[tuple[np.ndarray, np.ndarray, float, tuple[float, float]]],
    bond_distance: float,
    min_connectivity_dist: float | None,
    max_connectivity_dist: float | None,
    min_distance_factor: float | None,
    radii: np.ndarray | None,
    positions: np.ndarray,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    bond_thresholds: np.ndarray | None = None,
    *,
    hull: ConvexHull | None = None,
    facet_order: Sequence[int] | None = None,
) -> list[int]:
    """Filter facets that can safely accommodate atom placement.

    Analyzes facet geometry to determine which facets can safely have an atom
    placed on them without clashes or connectivity issues. This avoids
    trial-and-error approaches.

    The 1.5x connectivity pre-skip (facets whose nearest vertex sits well beyond
    the connectivity threshold) is applied once by the caller before this filter
    runs, so it is not repeated here.

    Args:
        facet_properties: List of (centroid, normal, area, (min_dist, max_dist))
            for each facet, already sorted and pre-skipped by the caller.
        bond_distance: Target bond distance for placement.
        min_connectivity_dist: Minimum connectivity distance threshold.
        max_connectivity_dist: Maximum connectivity distance threshold.
        min_distance_factor: Factor for minimum distance checks.
        radii: Per-existing-atom sum of the new atom's covalent radius and the
            existing atom's covalent radius (``new_atom_radius + r_existing``),
            reused from the caller's single precomputation. ``None`` disables the
            clash/connectivity checks (every facet is then treated as safe).
        positions: Array of existing atom positions.
        connectivity_factor: Connectivity multiplier (float or dict). Defaults to
            CONNECTIVITY_FACTOR.
        bond_thresholds: Per-existing-atom bond cutoff for the atom being placed.
            When set, a facet is connected only if some neighbor is inside its
            own pair threshold.
        hull: Optional convex hull for large-facet vertex interpolation.
        facet_order: Optional mapping from ``facet_properties`` index to
            ``hull.simplices`` index.

    Returns:
        List of facet indices that are safe for placement.
    """
    if radii is None or min_distance_factor is None:
        # No per-atom radius information: every facet is treated as safe.
        return list(range(len(facet_properties)))

    cf = normalize_connectivity_factor(connectivity_factor)
    cf_scale = max_connectivity_scale(cf)
    clash_scale = effective_clash_factor(min_distance_factor)
    safe_facet_indices = []

    for idx, prop in enumerate(facet_properties):
        centroid, normal, _area, (min_centroid_dist, max_centroid_dist) = prop

        # Adjust bond_distance based on facet geometry
        adjusted_bond_distance = _adjust_bond_distance_for_facet_geometry(
            bond_distance,
            min_centroid_dist,
            max_centroid_dist,
            min_connectivity_dist,
            max_connectivity_dist,
        )

        original_facet_idx = (
            facet_order[idx]
            if facet_order is not None and idx < len(facet_order)
            else None
        )
        placement_base = _compute_facet_placement_base(
            centroid,
            min_centroid_dist,
            max_connectivity_dist,
            positions,
            hull,
            original_facet_idx,
        )

        # Calculate expected placement position (without perturbation for analysis)
        expected_pos = placement_base + normal * adjusted_bond_distance

        # Single vectorized pass over existing atoms for both the clash and
        # connectivity checks (replaces the previous two Python atom loops).
        dists = np.linalg.norm(positions - expected_pos, axis=1)
        if np.any(dists < radii * clash_scale):
            continue
        connected = bond_thresholds if bond_thresholds is not None else radii * cf_scale
        if max_connectivity_dist is not None and not np.any(dists <= connected):
            continue

        safe_facet_indices.append(idx)

    return safe_facet_indices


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
    smart_facet_filtering: bool = False,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> list[np.ndarray]:
    """Generate candidate atom positions on convex-hull facets (or PCA normal).

    For clusters with <4 atoms, returns empty list (caller handles fallback).
    Linear/planar clusters with ≥4 atoms place along ±PCA normal from the COM
    and extent vertices.
    """
    if len(atoms) < 4 or (not use_all_facets and n_candidates <= 0):
        return []

    cf = normalize_connectivity_factor(connectivity_factor)
    cf_scale = max_connectivity_scale(cf)
    positions = atoms.get_positions()
    extent = resolve_cluster_extent(positions)

    bond_thresholds = None
    if new_atom_symbol is not None:
        symbols_list = atoms.get_chemical_symbols()
        new_atom_radius = get_covalent_radius(new_atom_symbol)
        existing_radii = np.array(
            [get_covalent_radius(s) for s in symbols_list], dtype=float
        )
        radii = new_atom_radius + existing_radii
        bond_thresholds = bond_thresholds_to_atom(
            existing_radii, symbols_list, new_atom_radius, new_atom_symbol, cf
        )
    else:
        new_atom_radius = None
        radii = None

    def _validate_candidate(candidate_pos: np.ndarray) -> bool:
        if min_distance_factor is None or new_atom_radius is None or radii is None:
            return True
        dists = np.linalg.norm(positions - candidate_pos, axis=1)
        clash_scale = effective_clash_factor(min_distance_factor)
        if np.any(dists < radii * clash_scale):
            return False
        if max_connectivity_dist is None:
            return True
        limits = bond_thresholds if bond_thresholds is not None else radii * cf_scale
        return bool(np.any(dists <= limits))

    if extent.kind != "3d" or extent.hull is None:
        normal = _unit_vector(extent.normal)
        center = np.mean(positions, axis=0)
        bases = [center, *[positions[int(v)] for v in extent.vertices]]
        limit = n_candidates if n_candidates > 0 else 4
        out: list[np.ndarray] = []
        for base in bases:
            for sign in (1.0, -1.0):
                cand = base + sign * normal * bond_distance
                if _validate_candidate(cand):
                    out.append(np.asarray(cand, dtype=float))
                    if len(out) >= limit:
                        return out
        return out

    hull = extent.hull

    # Compute facet properties once (a single list of
    # (centroid, normal, area, (min_dist, max_dist)) tuples).
    facet_properties = _compute_facet_properties(hull, atoms)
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

    # Single, shared 1.5x connectivity pre-skip: facets whose nearest vertex is
    # well beyond the connectivity threshold are extremely unlikely to yield a
    # valid placement, so drop them once here instead of re-testing per facet.
    if max_connectivity_dist is not None:
        kept = [
            i
            for i, prop in enumerate(sorted_facet_properties)
            if prop[3][0] <= max_connectivity_dist * 1.5
        ]
        sorted_facet_properties = [sorted_facet_properties[i] for i in kept]
        facet_order = [facet_order[i] for i in kept]
        sorted_areas = sorted_areas[kept]

    n_facets = len(sorted_facet_properties)

    # Pre-filter facets if smart filtering is enabled
    if smart_facet_filtering and min_distance_factor is not None and radii is not None:
        # Filter to safe facets (returns indices into sorted_facet_properties).
        safe_sorted_indices = _filter_safe_facets_for_placement(
            sorted_facet_properties,
            bond_distance,
            min_connectivity_dist,
            max_connectivity_dist,
            min_distance_factor,
            radii,
            positions,
            connectivity_factor=cf,
            bond_thresholds=bond_thresholds,
            hull=hull,
            facet_order=facet_order,
        )
        n_safe_facets = len(safe_sorted_indices)
    else:
        safe_sorted_indices = list(range(n_facets))
        n_safe_facets = n_facets

    if use_all_facets:
        # Use all safe facets (or all facets if not filtering)
        selected_indices = safe_sorted_indices
        n_to_select = len(selected_indices)
    else:
        n_to_select = min(n_candidates, n_safe_facets)
        if n_to_select <= 0:
            return []
        if smart_facet_filtering and len(safe_sorted_indices) > 0:
            # Select from safe facets based on area
            sorted_safe_areas = sorted_areas[safe_sorted_indices]
            safe_total_area = float(sorted_safe_areas.sum())
            if safe_total_area > 0.0:
                probabilities = sorted_safe_areas / safe_total_area
                n_draw = min(n_to_select, int(np.count_nonzero(probabilities)))
                selected_safe = rng.choice(
                    len(safe_sorted_indices),
                    size=n_draw,
                    replace=False,
                    p=probabilities,
                )
                selected_indices = [safe_sorted_indices[i] for i in selected_safe]
            else:
                selected_indices = safe_sorted_indices[:n_to_select]
        else:
            remaining_total_area = float(sorted_areas.sum())
            if remaining_total_area > 0.0:
                probabilities = sorted_areas / remaining_total_area
                n_draw = min(n_to_select, int(np.count_nonzero(probabilities)))
                selected_indices = rng.choice(
                    len(sorted_areas), size=n_draw, replace=False, p=probabilities
                ).tolist()
            else:
                selected_indices = list(range(n_to_select))

    # Generate candidate positions for selected facets
    candidates = []
    perturbation_scale = CONVEX_HULL_PERTURBATION_SCALE

    for idx in selected_indices:
        (
            chosen_centroid,
            chosen_normal,
            _area,
            (
                min_centroid_dist,
                max_centroid_dist,
            ),
        ) = sorted_facet_properties[idx]
        placement_base = _compute_facet_placement_base(
            chosen_centroid,
            min_centroid_dist,
            max_connectivity_dist,
            positions,
            hull,
            facet_order[idx],
        )

        # Adjust bond_distance based on facet geometry if constraints are provided
        adjusted_bond_distance = _adjust_bond_distance_for_facet_geometry(
            bond_distance,
            min_centroid_dist,
            max_centroid_dist,
            min_connectivity_dist,
            max_connectivity_dist,
        )

        # Use more conservative perturbation when close to connectivity limit
        effective_perturbation_scale = perturbation_scale
        if (
            max_connectivity_dist is not None
            and min_centroid_dist > max_connectivity_dist * 0.8
        ):
            # Reduce perturbation when close to connectivity limit
            effective_perturbation_scale = perturbation_scale * 0.5

        if smart_facet_filtering:
            perturbation = rng.standard_normal(3) * (
                effective_perturbation_scale * SMART_FILTERING_PERTURBATION_SCALE
            )
        else:
            perturbation = rng.standard_normal(3) * effective_perturbation_scale

        candidate_pos = (
            placement_base + chosen_normal * adjusted_bond_distance + perturbation
        )

        if not _validate_candidate(candidate_pos):
            if (
                max_connectivity_dist is not None
                and min_centroid_dist > max_connectivity_dist * 0.7
                and min_distance_factor is not None
                and new_atom_radius is not None
            ):
                min_dist_to_existing = float(
                    np.linalg.norm(positions - candidate_pos, axis=1).min()
                )
                logger.debug(
                    "Candidate rejected: min_dist=%.3f, "
                    "min_centroid_dist=%.3f, max_conn=%.3f",
                    min_dist_to_existing,
                    min_centroid_dist,
                    max_connectivity_dist,
                )
            continue

        candidates.append(candidate_pos)

    return candidates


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
        return [(center, np.asarray(extent.normal, dtype=float), 1.0)]

    hull = extent.hull

    # Facets share the hull cache namespace (keyed by positions + masses).
    positions = np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
    masses = np.ascontiguousarray(atoms.get_masses(), dtype=np.float64)
    pos_hash, pos_bytes = _positions_cache_token(positions)
    facet_key = (
        "facets",
        pos_hash,
        pos_bytes,
        masses.tobytes(),
    )
    facet_properties = get_global_cache().get_or_compute(
        _CONVEX_HULL_CACHE_NS,
        facet_key,
        lambda: _compute_facet_properties(hull, atoms),
    )
    facets = [(prop[0].copy(), prop[1].copy(), prop[2]) for prop in facet_properties]

    # Sort by area and return the largest ones
    facets.sort(key=lambda x: x[2], reverse=True)
    return facets[:n_facets]


def _classify_seed_geometry(atoms: Atoms) -> str:
    """Return ``single``, ``linear``, ``planar``, or ``3d``."""
    if len(atoms) <= 1:
        return "single"
    kind = resolve_cluster_extent(atoms.get_positions()).kind
    return "single" if kind == "insufficient" else kind


def place_multi_atom_seed_on_facet(
    seed_atoms: Atoms,
    target_facet_centroid: np.ndarray,
    target_facet_normal: np.ndarray,
    bond_distance: float,
) -> Atoms:
    """Place a multi-atom seed so that its largest facet contacts the target facet.

    Args:
        seed_atoms: The seed to place
        target_facet_centroid: Centroid of the target facet
        target_facet_normal: Normal vector of the target facet
        bond_distance: Desired bond distance between facets

    Returns:
        A copy of the seed with rotated and translated positions

    """
    placed_seed = seed_atoms.copy()
    if len(placed_seed) == 0:
        return placed_seed

    # Largest seed facet (never empty; synthesizes a COM facet if needed).
    seed_facet_centroid, seed_facet_normal, _ = get_largest_facets(
        seed_atoms, n_facets=1
    )[0]

    # Step 1: Rotate the seed so its facet normal faces the target facet
    target_normal = normalize_or(target_facet_normal)
    R = rotation_matrix_a_to_b(seed_facet_normal, -target_normal)

    center = placed_seed.get_center_of_mass()
    placed_seed.set_positions(
        rotate_positions_about_point(placed_seed.get_positions(), center, R)
    )

    # Step 2: Compute rotated facet centroid analytically and translate to contact
    new_facet_centroid = rotate_positions_about_point(seed_facet_centroid, center, R)
    target_position = target_facet_centroid + target_normal * bond_distance
    placed_seed.translate(target_position - new_facet_centroid)

    return placed_seed


def pairwise_distances(
    p1: np.ndarray, p2: np.ndarray, atoms: Atoms, *, use_mic: bool
) -> np.ndarray:
    """Vectorised ``(len(p1), len(p2))`` distance matrix between two position sets.

    ``use_mic`` applies the minimum image convention using ``atoms``' cell and
    periodic boundary conditions. One ASE call replaces an ``O(n*m)`` loop over
    :meth:`ase.Atoms.get_distance`.
    """
    return _pairwise_distances(
        p1,
        p2,
        cell=atoms.cell,
        pbc=atoms.pbc,
        use_mic=use_mic,
    )


def _distance_matrix(atoms: Atoms, *, use_mic: bool) -> np.ndarray:
    """Full pairwise distance matrix (MIC when requested)."""
    positions = atoms.get_positions()
    return _pairwise_distances(
        positions,
        cell=atoms.cell,
        pbc=atoms.pbc,
        use_mic=use_mic,
    )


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


def _union_find_components(
    n_atoms: int, i_idx: np.ndarray, j_idx: np.ndarray
) -> dict[int, list[int]]:
    """Build connected components from bonded pair index arrays (dense)."""
    return union_find_components_from_edges(
        zip(i_idx.tolist(), j_idx.tolist(), strict=True),
        n_nodes=n_atoms,
    )


def _bonded_pairs(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    *,
    dist: np.ndarray | None = None,
    radii: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(i, j)`` index arrays (``i < j``) of covalently bonded pairs.

    Bonded means ``d(i, j) <=`` the threshold from
    :func:`~scgo.system_types.connectivity_factor.pair_bond_threshold`
    (global float, per-element, and/or per-pair multipliers).

    ``use_mic`` builds the full minimum-image distance matrix in one vectorised
    ASE call. A KDTree pre-filter would silently drop pairs that are only close
    through a periodic image, so it is used exclusively for the (non-periodic)
    open-boundary case, where it keeps large clusters near ``O(n log n)``.

    Optional ``dist`` / ``radii`` reuse a caller-built matrix.
    """
    n_atoms = len(atoms)
    symbols = atoms.get_chemical_symbols()
    if radii is None:
        radii = covalent_radii_array(symbols)
    cf = normalize_connectivity_factor(connectivity_factor)
    cf_max = max_connectivity_scale(cf)

    if dist is not None or use_mic or n_atoms < KDTREE_THRESHOLD:
        if dist is None:
            dist = _distance_matrix(atoms, use_mic=use_mic)
        thresh = bond_threshold_matrix(radii, symbols, cf)
        return np.nonzero(np.triu(dist <= thresh, k=1))

    positions = atoms.get_positions()
    tree = KDTree(positions)
    query_radius = 2.0 * float(np.max(radii)) * cf_max
    pairs = np.array(sorted(tree.query_pairs(query_radius)), dtype=int)
    if pairs.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    i_idx, j_idx = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(positions[i_idx] - positions[j_idx], axis=1)
    keep = d <= bond_thresholds_for_pairs(radii, symbols, i_idx, j_idx, cf)
    return i_idx[keep], j_idx[keep]


def _find_connected_components(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool = False,
    *,
    dist: np.ndarray | None = None,
    radii: np.ndarray | None = None,
) -> dict[int, list[int]]:
    """Find connected components using Union-Find algorithm.

    Args:
        atoms: The Atoms object to check
        connectivity_factor: Connectivity multiplier (float or dict)
        use_mic: If True, use minimum image convention for distance calculations
        dist: Optional precomputed pairwise distance matrix
        radii: Optional precomputed covalent-radii array

    Returns:
        Components dict mapping root to atom indices
    """
    if len(atoms) <= 1:
        return {0: [0] if len(atoms) == 1 else []}

    n_atoms = len(atoms)
    i_idx, j_idx = _bonded_pairs(
        atoms, connectivity_factor, use_mic, dist=dist, radii=radii
    )
    return _union_find_components(n_atoms, i_idx, j_idx)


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
    components = _find_connected_components(atoms, connectivity_factor, use_mic)
    return len(components) <= 1


def analyze_disconnection(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    use_mic: bool = False,
) -> tuple[float, str]:
    """Analyze disconnection in a cluster and suggest an appropriate global factor.

    Args:
        atoms: The Atoms object to analyze
        connectivity_factor: Current connectivity factor used
        use_mic: If True, use minimum image convention for distance calculations.

    Returns:
        Tuple of (suggested_connectivity_factor, analysis_message). The suggestion
        is always a global float that would reconnect the closest inter-component
        pair under ``(r_i + r_j) * factor``.
    """
    cf = normalize_connectivity_factor(connectivity_factor)
    if len(atoms) <= 1:
        return max_connectivity_scale(cf), "Single atom or empty cluster"

    dist = _distance_matrix(atoms, use_mic=use_mic)
    components = _find_connected_components(atoms, cf, use_mic, dist=dist)

    if len(components) <= 1:
        return max_connectivity_scale(cf), "Cluster is connected"

    symbols = atoms.get_chemical_symbols()

    min_inter_component_distance = float("inf")
    closest_atoms = None

    component_list = list(components.values())
    for i in range(len(component_list)):
        for j in range(i + 1, len(component_list)):
            comp1 = np.asarray(component_list[i], dtype=int)
            comp2 = np.asarray(component_list[j], dtype=int)
            inter = dist[np.ix_(comp1, comp2)]
            flat_idx = int(np.argmin(inter))
            local_i, local_j = np.unravel_index(flat_idx, inter.shape)
            distance = float(inter[local_i, local_j])
            if distance < min_inter_component_distance:
                min_inter_component_distance = distance
                atom1 = int(comp1[local_i])
                atom2 = int(comp2[local_j])
                closest_atoms = (atom1, atom2, symbols[atom1], symbols[atom2])

    if closest_atoms is None:
        return max_connectivity_scale(cf), "Unable to analyze disconnection"

    atom1_idx, atom2_idx, sym1, sym2 = closest_atoms
    r1 = get_covalent_radius(sym1)
    r2 = get_covalent_radius(sym2)

    # Calculate what global connectivity factor would be needed to connect these atoms
    suggested_factor = min_inter_component_distance / (r1 + r2)

    # Add a small buffer to ensure connectivity
    suggested_factor *= CONNECTIVITY_SUGGESTION_BUFFER

    analysis_msg = (
        f"Cluster has {len(components)} disconnected components. "
        f"Closest atoms are {sym1}({atom1_idx}) and {sym2}({atom2_idx}) "
        f"at distance {min_inter_component_distance:.3f}Å. "
        f"Suggested connectivity_factor: {suggested_factor:.2f}"
    )

    return suggested_factor, analysis_msg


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

    i_idx, j_idx = _bonded_pairs(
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

    Returns:
        List of atom indices that can be safely removed without disconnecting
        the cluster. Empty list if none are safe or if cluster is too small.
    """
    if len(cluster) <= 2:
        # Removing from 1-2 atom clusters would leave disconnected or empty
        return []

    if not candidate_indices:
        return []

    # Limit checks for performance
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
        if n - 1 <= 1:
            safe_candidates.append(idx)
            continue
        if _connected_without_node(adj, n, idx):
            safe_candidates.append(idx)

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
    ):
        self.is_valid = is_valid
        self.has_clashes = has_clashes
        self.is_disconnected = is_disconnected
        self.clash_details = clash_details
        self.n_components = n_components
        self.closest_inter_component_distance = closest_inter_component_distance
        self.suggested_connectivity_factor = suggested_connectivity_factor
        self.summary = summary


def get_structure_diagnostics(
    atoms: Atoms,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool = False,
) -> StructureDiagnostics:
    """Get comprehensive diagnostics for a cluster structure.

    This function analyzes both clashes and connectivity issues and returns
    detailed diagnostic information useful for debugging initialization failures.

    Args:
        atoms: The Atoms object to analyze
        min_distance_factor: Factor to scale covalent radii for minimum distance checks
        connectivity_factor: Connectivity multiplier (float or dict)
        use_mic: If True, use minimum image convention for distance calculations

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
    dist = _distance_matrix(atoms, use_mic=use_mic)

    clash_thresh = clash_threshold_matrix(radii_arr, min_distance_factor)
    clash_i, clash_j = np.nonzero(np.triu(dist < clash_thresh, k=1))
    clash_details: list[str] = []
    for i, j in zip(clash_i.tolist(), clash_j.tolist(), strict=True):
        if len(clash_details) >= 10:
            break
        distance = float(dist[i, j])
        min_allowed = float(clash_thresh[i, j])
        clash_details.append(
            f"{symbols[i]}({i})-{symbols[j]}({j}): "
            f"{distance:.3f}Å < {min_allowed:.3f}Å "
            f"(gap: {min_allowed - distance:.3f}Å)"
        )
    has_clashes = bool(clash_details)

    components = _find_connected_components(
        atoms, cf, use_mic, dist=dist, radii=radii_arr
    )
    n_components = len(components)
    is_disconnected = n_components > 1

    closest_inter_component_distance = 0.0
    suggested_connectivity_factor = cf_scale

    if is_disconnected:
        min_dist = float("inf")
        closest_pair = None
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

        closest_inter_component_distance = min_dist

        if closest_pair is not None:
            i1, i2 = closest_pair
            r1 = float(radii_arr[i1])
            r2 = float(radii_arr[i2])
            suggested_connectivity_factor = (
                min_dist / (r1 + r2)
            ) * CONNECTIVITY_SUGGESTION_BUFFER

    summary_parts = []
    if has_clashes:
        summary_parts.append(
            f"Clashes ({len(clash_details)}): {'; '.join(clash_details[:3])}"
            + (f" (+{len(clash_details) - 3} more)" if len(clash_details) > 3 else "")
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
    )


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
    # Use get_structure_diagnostics for the actual analysis
    diagnostics = get_structure_diagnostics(atoms, min_distance_factor, cf, use_mic)

    # Filter based on what checks are requested
    has_issues = False
    error_parts = []

    if check_clashes and diagnostics.has_clashes:
        has_issues = True
        error_parts.append(
            f"Atomic clashes detected with min_distance_factor={min_distance_factor}:\n"
            f"  " + "\n  ".join(diagnostics.clash_details[:5])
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


def _validate_cluster_defaults(
    atoms: Atoms,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> tuple[bool, str]:
    """Validate clashes and composition-aware connectivity without MIC."""
    return validate_cluster_structure(
        atoms,
        min_distance_factor,
        connectivity_factor,
        check_clashes=True,
        check_connectivity=_should_check_connectivity(atoms),
        use_mic=False,
    )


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

    by_symbol: dict[str, list[int]] = {}
    for idx, sym in enumerate(current):
        by_symbol.setdefault(sym, []).append(idx)

    selection: list[int] = []
    for sym in desired:
        matching = by_symbol.get(sym)
        if not matching:
            raise SCGOValidationError(
                "Generated cluster symbols do not match requested composition."
            )
        selection.append(matching.pop(0))
    return Atoms(cluster[selection])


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
        check_connectivity = _should_check_connectivity(atoms)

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
    """Sort atoms by element symbol to ensure consistent ordering.

    This ensures that clusters with the same composition always have
    the same atom ordering, which is required for GA pairing operations.

    Args:
        atoms: The Atoms object to sort

    Returns:
        A new Atoms object with atoms sorted by element symbol
    """
    if len(atoms) <= 1:
        return atoms  # No sorting needed for single atoms or empty clusters

    # Get element symbols
    symbols = atoms.get_chemical_symbols()

    # Early exit: check if already sorted
    is_sorted = all(symbols[i] <= symbols[i + 1] for i in range(len(symbols) - 1))
    if is_sorted:
        # Already sorted, return plain Atoms copy to maintain API contract
        copied = Atoms(atoms)
        if atoms.calc is not None:
            copied.calc = atoms.calc
        return copied

    # Create tuples of (element_symbol, original_index) for stable sorting
    indexed_symbols = [(symbol, i) for i, symbol in enumerate(symbols)]

    # Sort by element symbol (alphabetically), then by original index for stability
    indexed_symbols.sort(key=lambda x: (x[0], x[1]))

    # Extract sorted indices and preserve tags, constraints, cell, pbc, and info
    sorted_indices = [idx for _, idx in indexed_symbols]
    sorted_atoms = Atoms(atoms[sorted_indices])
    if atoms.calc is not None:
        sorted_atoms.calc = atoms.calc

    return sorted_atoms


def _should_check_connectivity(atoms: Atoms, *, uses_surface: bool = False) -> bool:
    """Determine if connectivity check should be performed for a cluster.

    Connectivity checks are only meaningful for clusters with more than 2 atoms.
    For very small clusters (<= 2 atoms), the notion of connectivity is ambiguous.

    Whole-structure connectivity is never meaningful for surface systems: a
    multi-layer slab (e.g. graphite) is not internally covalently bonded through
    the stack, so checking the whole slab+adsorbate structure would wrongly reject
    every surface trial. Surface connectivity is instead enforced per mobile
    subgroup by :func:`~scgo.system_types.validate_connectivity_policy`.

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
    composition: list[str], target_length: int
) -> list[str]:
    """Cycle a composition list to match a target length, producing exact element counts.

    This function repeats the composition list as many times as needed to reach
    the target length, then truncates to exactly match the target length. This
    produces exact element counts that match what cycling the pattern would create.

    Args:
        composition: List of element symbols to cycle
        target_length: Target length for the resulting composition list

    Returns:
        List of element symbols with length equal to target_length

    Raises:
        SCGOValidationError: If ``composition`` is empty

    Example:
        >>> _cycle_composition_to_length(["Pt", "Au"], 5)
        ["Pt", "Au", "Pt", "Au", "Pt"]
    """
    if not composition:
        raise SCGOValidationError("Cannot cycle empty composition to target length")

    if target_length <= 0:
        return []

    n_cycles = (target_length // len(composition)) + (
        1 if target_length % len(composition) > 0 else 0
    )
    return (composition * n_cycles)[:target_length]


def _assign_exact_composition(
    cluster: Atoms,
    composition: list[str],
    n_atoms: int | None = None,
    rng: np.random.Generator | None = None,
) -> Atoms:
    """Assign exact composition to cluster, ensuring atom count matches.

    This function ensures the final composition matches the target composition
    exactly by cycling through the composition list to match n_atoms, producing
    exact element counts.

    Args:
        cluster: The cluster to assign composition to
        composition: Target composition list (will be cycled to match n_atoms)
        n_atoms: Expected number of atoms. If None, uses len(cluster)
        rng: Optional RNG to shuffle the assigned composition (prevents patterns)

    Returns:
        Atoms object with exact composition assigned

    Raises:
        SCGOValidationError: If cluster atom count doesn't match n_atoms (when
                   provided), if ``composition`` is empty, or if composition
                   assignment fails
    """
    if n_atoms is None:
        n_atoms = len(cluster)

    if len(cluster) != n_atoms:
        raise SCGOValidationError(
            f"Cannot assign composition: cluster has {len(cluster)} atoms "
            f"but target is {n_atoms} atoms"
        )

    # Assign exact composition
    if not composition:
        raise SCGOValidationError(
            f"Cannot assign empty composition to cluster with {n_atoms} atoms"
        )
    if len(composition) == n_atoms:
        # Exact match - use composition directly
        cluster.set_chemical_symbols(composition)
    else:
        # Create extended composition list by cycling
        extended_composition = _cycle_composition_to_length(composition, n_atoms)

        if rng is not None:
            rng.shuffle(extended_composition)

        # Verify exact counts match what cycling produced
        expected_counts = get_composition_counts(extended_composition)

        # Assign the extended composition
        cluster.set_chemical_symbols(extended_composition)

        # Verify the assignment produced exact counts
        actual_counts = get_composition_counts(cluster.get_chemical_symbols())
        if actual_counts != expected_counts:
            raise SCGOValidationError(
                f"Composition assignment failed: expected counts {expected_counts}, "
                f"got {actual_counts} after assignment"
            )

    return cluster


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

    if operation == "grow" and target_total < base_total:
        return False, (
            f"Cannot grow from {base_total} atoms to {target_total} atoms. "
            f"Target has fewer atoms than base. Use reduction operation instead."
        )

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
