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
from scgo.utils.cache import BoundedLRUCache, atoms_geometry_cache_key
from scgo.utils.geometry_math import (
    in_plane_mic_distance_sq,
    in_plane_pbc_mask,
    unwrap_connected_pbc,
)
from scgo.utils.validation import validate_int_bounds, validate_surface_normal_axis

_LAYER_CLUSTER_THRESHOLD_ANG = 0.4
_ADAPTIVE_MIN_SIGNIFICANT_GAP_A = 0.05
_ADAPTIVE_SINGLE_GAP_TRIGGER_A = 0.60
_ADAPTIVE_GAP_FLOOR_A = 0.25
_ADAPTIVE_BIMODAL_RATIO_MIN = 2.2
_ADAPTIVE_INTER_MIN_GAP_A = 0.55
_ADAPTIVE_INTER_MAX_FRACTION = 0.85
_ADAPTIVE_FALLBACK_GAP_TRIGGER_A = 0.75
_ADAPTIVE_FALLBACK_GAP_SCALE = 0.45
_ADAPTIVE_FALLBACK_CLIP_A = (0.30, 1.50)
_EXPOSED_OCCLUSION_NN_FRACTION = 0.72
_EXPOSED_DEEP_OCCLUSION_NN_FACTOR = (
    1.15  # lateral shadow radius (in d_nn) under a partial upper vdW terrace
)
_EXPOSED_OCCLUSION_DZ_A = -0.30
_EXPOSED_MAX_DEPTH_NN_FACTOR = 1.25
_EXPOSED_DEFAULT_NN_A = 2.5
_EXPOSED_STEP_IN_PLANE_NN_FACTOR = 1.5
_COLLINEAR_IN_PLANE_TOL_A = 0.25
_EXPOSED_TOP_LAYER_CACHE: BoundedLRUCache[tuple[Any, ...], tuple[int, ...]] = (
    BoundedLRUCache(maxsize=64)
)


def clear_exposed_top_layer_cache() -> None:
    """Clear the cached exposed-top-layer index lookups."""
    _EXPOSED_TOP_LAYER_CACHE.clear()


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
    if threshold is None or is_auto_sentinel(threshold):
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
    significant = diffs[diffs > _ADAPTIVE_MIN_SIGNIFICANT_GAP_A]
    if significant.size == 0:
        return _LAYER_CLUSTER_THRESHOLD_ANG
    if significant.size == 1:
        val = float(significant[0])
        if val >= _ADAPTIVE_SINGLE_GAP_TRIGGER_A:
            return max(_ADAPTIVE_GAP_FLOOR_A, 0.5 * val)
        return _LAYER_CLUSTER_THRESHOLD_ANG

    ordered_gaps = np.sort(significant)
    # Denominator floor prevents small noise from outscoring true interlayer jumps;
    # prefer the highest qualifying split so interlayer spacing wins over sub-buckling.
    ratios = ordered_gaps[1:] / np.maximum(ordered_gaps[:-1], _ADAPTIVE_GAP_FLOOR_A)
    valid_mask = (ratios >= _ADAPTIVE_BIMODAL_RATIO_MIN) & (
        ordered_gaps[1:] >= _ADAPTIVE_INTER_MIN_GAP_A
    )
    if bool(np.any(valid_mask)):
        best = int(np.flatnonzero(valid_mask)[-1])
        intra, inter = float(ordered_gaps[best]), float(ordered_gaps[best + 1])
        return float(
            np.clip(
                np.sqrt(intra * inter),
                _ADAPTIVE_GAP_FLOOR_A,
                _ADAPTIVE_INTER_MAX_FRACTION * inter,
            )
        )

    max_gap = float(ordered_gaps[-1])
    if max_gap >= _ADAPTIVE_FALLBACK_GAP_TRIGGER_A:
        return float(
            np.clip(_ADAPTIVE_FALLBACK_GAP_SCALE * max_gap, *_ADAPTIVE_FALLBACK_CLIP_A)
        )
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
    allow_all_mobile: bool = False,
    context: str = "",
) -> tuple[set[int], set[int]]:
    """Return ``(fixed_indices, mobile_indices)`` for a slab layer policy.

    Prefer ``n_relax_top_slab_layers`` when set; otherwise fix the bottom
    ``n_fix_bottom_slab_layers`` and treat the remainder as mobile.
    """
    validate_surface_normal_axis(axis)
    n_slab = len(positions)
    if n_relax_top_slab_layers is None and n_fix_bottom_slab_layers is None:
        if allow_all_mobile:
            return set(), set(range(n_slab))
        raise SCGOValidationError(
            "One of n_relax_top_slab_layers or n_fix_bottom_slab_layers must be set"
        )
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


_MIN_SUPPORT_TOP_LAYERS: int = 2


def support_registry_layer_indices(
    positions: np.ndarray,
    axis: int,
    *,
    fix_all_slab_atoms: bool,
    n_relax_top_slab_layers: int | None,
    n_fix_bottom_slab_layers: int | None,
    threshold: float | str | None = "auto",
) -> tuple[int, ...]:
    """Return top 2 slab layers unioned with any deeper relaxed layers."""
    n_slab = len(positions)
    if n_slab == 0:
        return ()
    if (
        not fix_all_slab_atoms
        and n_relax_top_slab_layers is None
        and n_fix_bottom_slab_layers is None
    ):
        return tuple(range(n_slab))
    layers = _cluster_slab_layers(positions, axis, threshold=threshold)
    selected = _select_layer_indices(
        layers, n_slab, n_layers=_MIN_SUPPORT_TOP_LAYERS, from_top=True
    )
    if not fix_all_slab_atoms:
        if n_relax_top_slab_layers is not None:
            selected |= _select_layer_indices(
                layers, n_slab, n_layers=int(n_relax_top_slab_layers), from_top=True
            )
        else:
            fixed = _select_layer_indices(
                layers,
                n_slab,
                n_layers=int(n_fix_bottom_slab_layers),  # type: ignore[arg-type]
                from_top=False,
            )
            selected |= set(range(n_slab)) - fixed
    return tuple(sorted(selected))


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
    layers: list[np.ndarray] | None = None,
) -> list[int]:
    """Return sorted atom indices of the top distinct slab layer along ``axis``.

    Backed by ``_cluster_slab_layers`` so constraints, search partitions,
    validation, and deposition share one canonical top-layer definition. When
    ``max_layer_span`` is set and single-linkage clustering collapses an
    amorphous/non-layered slab into a cluster spanning more than
    ``max_layer_span``, falls back to atoms within ``fallback_thickness``
    (defaulting to ``max_layer_span``) of the upper surface extreme.
    """
    layer_list = (
        layers
        if layers is not None
        else _cluster_slab_layers(positions, axis, threshold=threshold)
    )
    indices = sorted(
        _select_layer_indices(layer_list, len(positions), n_layers=1, from_top=True)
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


def _slab_top_layer_indices(
    positions: np.ndarray,
    symbols: Sequence[str],
    axis: int,
    *,
    threshold: float | str | None = "auto",
    layers: list[np.ndarray] | None = None,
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
        max_layer_span=_EXPOSED_MAX_DEPTH_NN_FACTOR * cov_thickness
        if cov_thickness > 0.0
        else None,
        fallback_thickness=cov_thickness if cov_thickness > 0.0 else None,
        layers=layers,
    )


def _slab_in_plane_geometry(
    slab: Atoms,
    axis: int,
    *,
    row_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(d_xy_sq, dz, median_3d_nn)`` for ``slab`` (or ``row_indices`` vs ``slab``)."""
    pos = slab.get_positions()
    src_pos = pos if row_indices is None else pos[list(row_indices)]
    d_xy_sq = in_plane_mic_distance_sq(
        src_pos, pos, cell=slab.cell.array, pbc=slab.get_pbc(), surface_normal_axis=axis
    )
    dz = src_pos[:, None, axis] - pos[None, :, axis]
    d_3d_sq = d_xy_sq + dz * dz
    if row_indices is None:
        np.fill_diagonal(d_3d_sq, np.inf)
    else:
        d_3d_sq[np.arange(len(row_indices)), list(row_indices)] = np.inf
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
    threshold: float | None = None,
    layers: list[np.ndarray] | None = None,
    in_plane_geom: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> list[int]:
    """Return slab atom indices unoccluded from above along ``axis`` (for stepped surfaces)."""
    n = len(slab)
    if n <= 1:
        return list(range(n))
    d_xy_sq, dz, d_nn = (
        in_plane_geom
        if in_plane_geom is not None
        else _slab_in_plane_geometry(slab, axis)
    )
    occ_r_sq = (_EXPOSED_OCCLUSION_NN_FRACTION * d_nn) ** 2
    occluded = np.any((dz < _EXPOSED_OCCLUSION_DZ_A) & (d_xy_sq < occ_r_sq), axis=1)
    coords = slab.get_positions()[:, axis]
    max_depth = _EXPOSED_MAX_DEPTH_NN_FACTOR * d_nn
    # Stepped vdW/2D slabs (e.g. graphite 3.35 Å, MoS2 6.15 Å) have an incomplete
    # upper terrace whose interlayer gap exceeds in-plane covalent d_nn; widen the
    # depth cutoff only when the top layer is partial and use a fuller lateral
    # shadow (1.15 * d_nn) so atoms buried under upper-terrace hexagons stay hidden.
    layer_list = (
        layers
        if layers is not None
        else _cluster_slab_layers(slab.get_positions(), axis, threshold=threshold)
    )
    if len(layer_list) >= 2 and len(layer_list[-1]) < len(layer_list[-2]):
        top_mean = float(np.mean(coords[layer_list[-1]]))
        prev_mean = float(np.mean(coords[layer_list[-2]]))
        interlayer_gap = top_mean - prev_mean
        if interlayer_gap > max_depth:
            max_depth = _EXPOSED_MAX_DEPTH_NN_FACTOR * interlayer_gap
            deep_occ = np.any(
                (dz < -0.5 * interlayer_gap)
                & (d_xy_sq < (_EXPOSED_DEEP_OCCLUSION_NN_FACTOR * d_nn) ** 2),
                axis=1,
            )
            occluded = occluded | deep_occ
    within_depth = (float(np.max(coords)) - coords) <= max_depth
    return np.flatnonzero((~occluded) & within_depth).tolist()


def validate_slab_layer_policy(
    *,
    fix_all_slab_atoms: bool,
    n_fix_bottom_slab_layers: int | None,
    n_relax_top_slab_layers: int | None,
    prefix: str = "",
) -> None:
    """Validate mutually exclusive slab layer fixing/relaxing counts."""
    pfx = f"{prefix}: " if prefix else ""
    if n_fix_bottom_slab_layers is not None:
        validate_int_bounds(
            f"{pfx}n_fix_bottom_slab_layers", n_fix_bottom_slab_layers, min_val=1
        )
    if n_relax_top_slab_layers is not None:
        validate_int_bounds(
            f"{pfx}n_relax_top_slab_layers", n_relax_top_slab_layers, min_val=1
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
    pos: np.ndarray,
    axis: int,
    tol: float = _COLLINEAR_IN_PLANE_TOL_A,
    *,
    cell: Any = None,
    pbc: Any = None,
) -> bool:
    """True when points collapse onto a 1D line in the surface plane (RMS deviation < tol)."""
    if len(pos) < 3:
        return True
    in_plane = [ax for ax in (0, 1, 2) if ax != axis]
    if not np.all(np.isfinite(pos[:, in_plane])):
        return False
    work_pos = pos
    if cell is not None and pbc is not None:
        pbc_in_plane = in_plane_pbc_mask(cell, pbc, axis)
        if bool(np.any(pbc_in_plane)):
            work_pos = unwrap_connected_pbc(work_pos, cell, pbc_in_plane)
    pts = work_pos[:, in_plane]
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
    cache_key = (atoms_geometry_cache_key(slab), int(axis), resolved_thresh)
    cached = _EXPOSED_TOP_LAYER_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    layers = _cluster_slab_layers(pos, axis, threshold=resolved_thresh)
    indices = _slab_top_layer_indices(
        pos,
        slab.get_chemical_symbols(),
        axis,
        threshold=resolved_thresh,
        layers=layers,
    )
    if len(pos) >= 6 and len(indices) < len(pos):
        has_partial_upper_terrace = len(layers) >= 2 and len(layers[-1]) < len(
            layers[-2]
        )
        need_exposed = has_partial_upper_terrace
        full_geom: tuple[np.ndarray, np.ndarray, float] | None = None
        if not need_exposed:
            top_arr = np.asarray(indices, dtype=int)
            d_xy_top_sq, _dz_top, d_nn = _slab_in_plane_geometry(
                slab, axis, row_indices=indices
            )
            n_comp, _ = connected_components(
                d_xy_top_sq[:, top_arr]
                <= (_EXPOSED_STEP_IN_PLANE_NN_FACTOR * d_nn) ** 2,
                directed=False,
            )
            need_exposed = (
                _is_collinear_in_plane(
                    pos[indices], axis, cell=slab.cell, pbc=slab.get_pbc()
                )
                or int(n_comp) > 1
            )
        if need_exposed:
            exposed = _exposed_surface_atom_indices(
                slab,
                axis,
                threshold=resolved_thresh,
                layers=layers,
                in_plane_geom=full_geom,
            )
            if len(exposed) > len(indices):
                indices = exposed
    _EXPOSED_TOP_LAYER_CACHE.put(cache_key, tuple(indices))
    return list(indices)


__all__ = [
    "clear_exposed_top_layer_cache",
    "detect_slab_layer_count",
    "effective_layer_cluster_threshold",
    "resolve_layer_cluster_threshold",
    "resolve_slab_mobile_or_fixed_indices",
    "slab_exposed_top_layer_indices",
    "support_registry_layer_indices",
    "top_slab_layer_indices",
    "validate_slab_layer_count_bounds",
    "validate_slab_layer_policy",
]
