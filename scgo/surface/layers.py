"""Layer clustering helpers for slab systems (leaf module; no package cycles)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from scipy.sparse.csgraph import connected_components

from scgo.constants import is_auto_sentinel
from scgo.exceptions import SCGOValidationError
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import in_plane_mic_distance_sq
from scgo.utils.validation import validate_surface_normal_axis

_LAYER_CLUSTER_THRESHOLD_ANG = 0.4
_EXPOSED_OCCLUSION_NN_FRACTION = 0.72
_EXPOSED_OCCLUSION_DZ_A = -0.30
_EXPOSED_DEFAULT_NN_A = 2.5
_COLLINEAR_IN_PLANE_TOL_A = 0.25
_EXPOSED_TOP_LAYER_CACHE: BoundedLRUCache[tuple[Any, ...], tuple[int, ...]] = (
    BoundedLRUCache(maxsize=64)
)


def effective_layer_cluster_threshold(
    override: float | str | None,
    default: float | str | None,
) -> float | str | None:
    """Return ``default`` when ``override`` is ``None``/``'auto'``, else ``override``."""
    return default if is_auto_sentinel(override, include_none=True) else override


def resolve_layer_cluster_threshold(
    threshold: float | str | None,
) -> float | None:
    """Resolve ``'auto'`` / ``None`` (adaptive bimodal clustering) or explicit positive Å threshold."""
    if isinstance(threshold, bool):
        raise SCGOValidationError(
            f"layer_cluster_threshold_ang must be a positive float, 'auto', or None, got {threshold!r}."
        )
    if threshold is None or is_auto_sentinel(threshold, include_none=True):
        return None
    if isinstance(threshold, str):
        raise SCGOValidationError(
            f"layer_cluster_threshold_ang must be a positive float, 'auto', or None, got {threshold!r}."
        )
    val = float(threshold)
    if not math.isfinite(val) or val <= 0.0:
        raise SCGOValidationError(
            f"layer_cluster_threshold_ang must be a positive finite float, got {threshold!r}."
        )
    return val


def _adaptive_interlayer_threshold(sorted_coord: np.ndarray) -> float:
    """Detect bimodal gap separating intra-layer buckling from interlayer spacing."""
    if len(sorted_coord) <= 1:
        return _LAYER_CLUSTER_THRESHOLD_ANG
    diffs = np.diff(sorted_coord)
    significant = diffs[diffs > 0.05]
    if significant.size == 0:
        return _LAYER_CLUSTER_THRESHOLD_ANG
    if significant.size == 1:
        val = float(significant[0])
        return max(0.25, 0.5 * val) if val >= 0.6 else _LAYER_CLUSTER_THRESHOLD_ANG

    ordered_gaps = np.sort(significant)
    # Use a 0.25 Å denominator floor so small intra-layer coordinate noise
    # (e.g. 0.06 Å) cannot manufacture an artificially large ratio against
    # genuine intra-layer rumpling (~0.60 Å) and outscore the true interlayer
    # jump (~2.2 Å). When multiple bimodal jumps qualify, prefer the highest
    # separator so interlayer spacing wins over intra-layer sub-buckling.
    ratios = ordered_gaps[1:] / np.maximum(ordered_gaps[:-1], 0.25)
    valid_mask = (ratios >= 2.2) & (ordered_gaps[1:] >= 0.55)
    if bool(np.any(valid_mask)):
        valid_indices = np.flatnonzero(valid_mask)
        best_split = int(valid_indices[-1])
        intra_max = float(ordered_gaps[best_split])
        inter_min = float(ordered_gaps[best_split + 1])
        return float(np.clip(np.sqrt(intra_max * inter_min), 0.25, 0.85 * inter_min))

    max_gap = float(ordered_gaps[-1])
    if max_gap >= 0.75:
        return float(np.clip(0.45 * max_gap, 0.30, 1.50))
    return _LAYER_CLUSTER_THRESHOLD_ANG


def _select_layer_indices(
    layers: list[np.ndarray],
    n_slab: int,
    *,
    n_layers: int,
    from_top: bool,
) -> set[int]:
    """Slice ``n_layers`` from top or bottom of clustered layer index arrays."""
    if n_layers < 1 or n_slab == 0:
        return set()
    if len(layers) <= n_layers:
        return set(range(n_slab))
    selected = layers[-n_layers:] if from_top else layers[:n_layers]
    return {int(idx) for layer in selected for idx in layer}


def resolve_slab_mobile_or_fixed_indices(
    positions: np.ndarray,
    axis: int,
    *,
    n_relax_top_slab_layers: int | None = None,
    n_fix_bottom_slab_layers: int | None = None,
    threshold: float | str | None = None,
    validate_bounds: bool = False,
    context: str = "",
) -> tuple[set[int], set[int]]:
    """Return ``(fixed_indices, mobile_indices)`` for a slab layer policy.

    Prefer ``n_relax_top_slab_layers`` when set; otherwise fix the bottom
    ``n_fix_bottom_slab_layers`` and treat the remainder as mobile.
    """
    validate_surface_normal_axis(axis)
    if n_relax_top_slab_layers is None and n_fix_bottom_slab_layers is None:
        raise SCGOValidationError(
            "One of n_relax_top_slab_layers or n_fix_bottom_slab_layers must be set"
        )
    n_slab = len(positions)
    layers = _cluster_slab_layers(positions, axis, threshold=threshold)
    if validate_bounds:
        validate_slab_layer_count_bounds(
            len(layers),
            n_relax_top_slab_layers=n_relax_top_slab_layers,
            n_fix_bottom_slab_layers=n_fix_bottom_slab_layers,
            context=context,
        )
    if n_relax_top_slab_layers is not None:
        mobile = _select_layer_indices(
            layers, n_slab, n_layers=int(n_relax_top_slab_layers), from_top=True
        )
        return set(range(n_slab)) - mobile, mobile
    fixed = _select_layer_indices(
        layers,
        n_slab,
        n_layers=int(n_fix_bottom_slab_layers),  # type: ignore[arg-type]
        from_top=False,
    )
    return fixed, set(range(n_slab)) - fixed


def _cluster_slab_layers(
    positions: np.ndarray,
    axis: int,
    *,
    threshold: float | str | None = "auto",
) -> list[np.ndarray]:
    """Partition slab atom indices into bottom-to-top coordinate layers along ``axis``."""
    validate_surface_normal_axis(axis)
    resolved_thresh = resolve_layer_cluster_threshold(threshold)
    n = len(positions)
    if n == 0:
        return []

    coord = np.asarray(positions, dtype=float)[:, axis]
    order = np.argsort(coord, kind="mergesort")
    sorted_coord = coord[order]
    eff_thresh = (
        _adaptive_interlayer_threshold(sorted_coord)
        if resolved_thresh is None
        else resolved_thresh
    )
    split_points = np.flatnonzero(np.diff(sorted_coord) > eff_thresh) + 1
    return [np.asarray(layer, dtype=int) for layer in np.split(order, split_points)]


def detect_slab_layer_count(
    positions: np.ndarray,
    axis: int,
    *,
    threshold: float | str | None = "auto",
) -> int:
    """Return the number of distinct slab coordinate layers along ``axis``."""
    return len(_cluster_slab_layers(positions, axis, threshold=threshold))


def validate_slab_layer_count_bounds(
    n_detected_layers: int,
    *,
    n_relax_top_slab_layers: int | None = None,
    n_fix_bottom_slab_layers: int | None = None,
    context: str = "",
) -> None:
    """Ensure requested layer-split counts leave both fixed and mobile layers."""
    if (
        n_relax_top_slab_layers is not None
        and n_relax_top_slab_layers >= n_detected_layers
    ):
        raise SCGOValidationError(
            f"{context}n_relax_top_slab_layers={n_relax_top_slab_layers} must be "
            f"< detected slab layer count ({n_detected_layers}). To leave all slab "
            "atoms mobile, set fix_all_slab_atoms=False, "
            "n_relax_top_slab_layers=None, n_fix_bottom_slab_layers=None "
            "(or set fix_all_slab_atoms=True to freeze all slab atoms)."
        )
    if (
        n_fix_bottom_slab_layers is not None
        and n_fix_bottom_slab_layers >= n_detected_layers
    ):
        raise SCGOValidationError(
            f"{context}n_fix_bottom_slab_layers={n_fix_bottom_slab_layers} must be "
            f"< detected slab layer count ({n_detected_layers}). To freeze all slab "
            "atoms, set fix_all_slab_atoms=True (or set fix_all_slab_atoms=False, "
            "n_relax_top_slab_layers=None, n_fix_bottom_slab_layers=None to leave "
            "all slab atoms mobile)."
        )


def top_slab_layer_indices(
    positions: np.ndarray,
    axis: int,
    *,
    threshold: float | str | None = "auto",
    max_layer_span: float | None = None,
    fallback_thickness: float | None = None,
) -> list[int]:
    """Return sorted atom indices of the top distinct slab layer along ``axis``.

    Backed by ``_cluster_slab_layers`` so constraints, search partitions,
    validation, and deposition share one canonical top-layer definition. When
    ``max_layer_span`` is set and single-linkage clustering collapses an
    amorphous/non-layered slab into a cluster spanning more than
    ``max_layer_span``, falls back to atoms within ``fallback_thickness``
    (defaulting to ``max_layer_span``) of the upper surface extreme.
    """
    layers = _cluster_slab_layers(positions, axis, threshold=threshold)
    indices = sorted(
        _select_layer_indices(layers, len(positions), n_layers=1, from_top=True)
    )
    if max_layer_span is not None and len(indices) > 1:
        coords = np.asarray(positions, dtype=float)[:, axis]
        if np.all(np.isfinite(coords)):
            top_coords = coords[indices]
            span = float(np.max(top_coords) - np.min(top_coords))
            if span > float(max_layer_span):
                band = float(
                    fallback_thickness
                    if fallback_thickness is not None
                    else max_layer_span
                )
                if math.isfinite(band) and band >= 0.0:
                    cutoff = float(np.max(coords)) - band
                    return [int(i) for i in np.flatnonzero(coords >= cutoff)]
    return indices


def slab_top_layer_indices(
    positions: np.ndarray,
    symbols: Sequence[str],
    axis: int,
    *,
    threshold: float | str | None = "auto",
) -> list[int]:
    """Return top-layer slab atom indices with covalent-span fallback.

    Wraps :func:`top_slab_layer_indices` with the canonical covalent-band
    fallback (``1.25 * covalent_surface_layer_thickness(symbols)``) so
    validation and deposition share one top-layer selection rule.
    """
    from scgo.initialization.atomic_radii import covalent_surface_layer_thickness

    if len(positions) == 0:
        return []
    cov_thickness = covalent_surface_layer_thickness(symbols)
    return top_slab_layer_indices(
        positions,
        axis,
        threshold=threshold,
        max_layer_span=1.25 * cov_thickness if cov_thickness > 0.0 else None,
        fallback_thickness=cov_thickness if cov_thickness > 0.0 else None,
    )


_EXPOSED_STEP_IN_PLANE_NN_FACTOR = 1.5


def _slab_in_plane_geometry(
    slab: Atoms, axis: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(d_xy_sq, dz, median_3d_nn)`` for ``slab`` along ``axis``."""
    pos = slab.get_positions()
    d_xy_sq = in_plane_mic_distance_sq(
        pos, pos, cell=slab.cell.array, pbc=slab.get_pbc(), surface_normal_axis=axis
    )
    dz = pos[:, None, axis] - pos[None, :, axis]
    d_3d_sq = d_xy_sq + dz * dz
    np.fill_diagonal(d_3d_sq, np.inf)
    nn_d = np.sqrt(np.min(d_3d_sq, axis=1))
    d_nn = (
        float(np.median(nn_d[np.isfinite(nn_d)]))
        if np.any(np.isfinite(nn_d))
        else _EXPOSED_DEFAULT_NN_A
    )
    return d_xy_sq, dz, d_nn


def _exposed_surface_atom_indices(
    slab: Atoms,
    axis: int,
    *,
    geom: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> list[int]:
    """Return slab atom indices unoccluded from above along ``axis`` (for stepped surfaces)."""
    n = len(slab)
    if n <= 1:
        return list(range(n))
    d_xy_sq, dz, d_nn = _slab_in_plane_geometry(slab, axis) if geom is None else geom
    occ_r_sq = (_EXPOSED_OCCLUSION_NN_FRACTION * d_nn) ** 2
    occluded = np.any((dz < _EXPOSED_OCCLUSION_DZ_A) & (d_xy_sq < occ_r_sq), axis=1)
    exposed = np.flatnonzero(~occluded).tolist()
    return exposed if exposed else list(range(n))


def validate_slab_layer_policy(
    *,
    fix_all_slab_atoms: bool,
    n_fix_bottom_slab_layers: int | None,
    n_relax_top_slab_layers: int | None,
    prefix: str = "",
) -> None:
    """Validate mutually exclusive slab layer fixing/relaxing counts."""
    pfx = f"{prefix}: " if prefix else ""
    if n_fix_bottom_slab_layers is not None and n_fix_bottom_slab_layers < 1:
        raise SCGOValidationError(
            f"{pfx}n_fix_bottom_slab_layers must be >= 1, got {n_fix_bottom_slab_layers}"
        )
    if n_relax_top_slab_layers is not None and n_relax_top_slab_layers < 1:
        raise SCGOValidationError(
            f"{pfx}n_relax_top_slab_layers must be >= 1, got {n_relax_top_slab_layers}"
        )
    if fix_all_slab_atoms and n_relax_top_slab_layers is not None:
        raise SCGOValidationError(
            f"{pfx}n_relax_top_slab_layers is incompatible with fix_all_slab_atoms=True"
        )
    if fix_all_slab_atoms and n_fix_bottom_slab_layers is not None:
        raise SCGOValidationError(
            f"{pfx}n_fix_bottom_slab_layers is incompatible with fix_all_slab_atoms=True"
        )
    if n_fix_bottom_slab_layers is not None and n_relax_top_slab_layers is not None:
        raise SCGOValidationError(
            f"{pfx}set at most one of n_fix_bottom_slab_layers and "
            "n_relax_top_slab_layers"
        )


def _is_collinear_in_plane(
    pos: np.ndarray, axis: int, tol: float = _COLLINEAR_IN_PLANE_TOL_A
) -> bool:
    """True when points collapse onto a 1D line in the surface plane (RMS deviation < tol)."""
    if len(pos) < 3:
        return True
    in_plane = [ax for ax in (0, 1, 2) if ax != axis]
    pts = pos[:, in_plane]
    if not np.all(np.isfinite(pts)):
        return False
    centered = pts - np.mean(pts, axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    rms_perp = float(svals[-1]) / float(np.sqrt(len(pts)))
    return rms_perp < tol


def slab_exposed_top_layer_indices(
    slab: Atoms,
    axis: int,
    *,
    threshold: float | str | None = "auto",
) -> list[int]:
    """Return top-layer slab indices, falling back to unoccluded atoms on stepped surfaces."""
    validate_surface_normal_axis(axis)
    resolved_thresh = resolve_layer_cluster_threshold(threshold)
    pos = np.ascontiguousarray(slab.get_positions(), dtype=np.float64)
    if len(pos) == 0:
        return []
    cache_key = (
        pos.shape,
        pos.tobytes(),
        slab.get_atomic_numbers().tobytes(),
        np.ascontiguousarray(slab.cell.array, dtype=np.float64).tobytes(),
        tuple(bool(p) for p in slab.get_pbc()),
        int(axis),
        resolved_thresh,
    )
    cached = _EXPOSED_TOP_LAYER_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    indices = slab_top_layer_indices(
        pos,
        slab.get_chemical_symbols(),
        axis,
        threshold=resolved_thresh,
    )
    if len(pos) >= 6 and len(indices) < len(pos):
        geom = _slab_in_plane_geometry(slab, axis)
        d_xy_sq, _dz, d_nn = geom
        top_arr = np.asarray(indices, dtype=int)
        n_comp, _ = connected_components(
            d_xy_sq[np.ix_(top_arr, top_arr)]
            <= (_EXPOSED_STEP_IN_PLANE_NN_FACTOR * d_nn) ** 2,
            directed=False,
        )
        if _is_collinear_in_plane(pos[indices], axis) or int(n_comp) > 1:
            exposed = _exposed_surface_atom_indices(slab, axis, geom=geom)
            if len(exposed) > len(indices):
                indices = exposed
    _EXPOSED_TOP_LAYER_CACHE.put(cache_key, tuple(indices))
    return list(indices)
