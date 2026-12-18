"""Layer clustering helpers for slab systems (leaf module; no package cycles)."""

from __future__ import annotations

import math

import numpy as np

from scgo.constants import is_auto_sentinel
from scgo.exceptions import SCGOValidationError
from scgo.utils.validation import validate_surface_normal_axis

_LAYER_CLUSTER_THRESHOLD_ANG = 0.4


def resolve_layer_cluster_threshold(
    threshold: float | str | None,
) -> float | None:
    """Resolve ``'auto'`` / ``None`` (adaptive bimodal clustering) or explicit positive Å threshold."""
    if isinstance(threshold, bool):
        raise SCGOValidationError(
            f"layer_cluster_threshold_ang must be a positive float, 'auto', or None, got {threshold!r}."
        )
    if is_auto_sentinel(threshold, include_none=True):
        return None
    if isinstance(threshold, str):
        raise SCGOValidationError(
            f"layer_cluster_threshold_ang must be a positive float, 'auto', or None, got {threshold!r}."
        )
    assert threshold is not None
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
    # Largest relative jump among genuine interlayer candidates (>= 0.55 Å)
    # separates intra-layer rumpling/buckling from interlayer spacing without
    # getting fooled by sub-0.05 Å numerical noise.
    ratios = ordered_gaps[1:] / np.maximum(ordered_gaps[:-1], 0.08)
    valid_mask = (ratios >= 2.2) & (ordered_gaps[1:] >= 0.55)
    if bool(np.any(valid_mask)):
        valid_indices = np.flatnonzero(valid_mask)
        best_split = int(valid_indices[int(np.argmax(ratios[valid_indices]))])
        intra_max = float(ordered_gaps[best_split])
        inter_min = float(ordered_gaps[best_split + 1])
        return float(np.clip(np.sqrt(intra_max * inter_min), 0.25, 0.85 * inter_min))

    max_gap = float(ordered_gaps[-1])
    if max_gap >= 0.75:
        return float(np.clip(0.45 * max_gap, 0.30, 1.50))
    return _LAYER_CLUSTER_THRESHOLD_ANG


def resolve_slab_mobile_or_fixed_indices(
    positions: np.ndarray,
    axis: int,
    *,
    n_relax_top_slab_layers: int | None = None,
    n_fix_bottom_slab_layers: int | None = None,
    threshold: float | str | None = None,
) -> tuple[set[int], set[int]]:
    """Return ``(fixed_indices, mobile_indices)`` for a slab layer policy.

    Prefer ``n_relax_top_slab_layers`` when set; otherwise fix the bottom
    ``n_fix_bottom_slab_layers`` and treat the remainder as mobile.
    """
    validate_surface_normal_axis(axis)
    n_slab = len(positions)
    if n_relax_top_slab_layers is not None:
        mobile = _layer_indices_by_clustering(
            positions,
            axis,
            n_layers=int(n_relax_top_slab_layers),
            from_top=True,
            threshold=threshold,
        )
        return set(range(n_slab)) - mobile, set(mobile)
    if n_fix_bottom_slab_layers is None:
        raise SCGOValidationError(
            "One of n_relax_top_slab_layers or n_fix_bottom_slab_layers must be set"
        )
    fixed = _layer_indices_by_clustering(
        positions,
        axis,
        n_layers=int(n_fix_bottom_slab_layers),
        from_top=False,
        threshold=threshold,
    )
    return set(fixed), set(range(n_slab)) - fixed


def _layer_indices_by_clustering(
    positions: np.ndarray,
    axis: int,
    *,
    n_layers: int,
    from_top: bool,
    threshold: float | str | None = None,
) -> set[int]:
    """Return atom indices in ``n_layers`` distinct coordinate layers along ``axis``.

    Uses O(N log N) 1D single-linkage clustering along ``axis`` with adaptive
    bimodal rumple-vs-interlayer gap detection when ``threshold`` is ``None`` or ``"auto"``.
    """
    validate_surface_normal_axis(axis)
    resolved_thresh = resolve_layer_cluster_threshold(threshold)
    n = len(positions)
    if n_layers < 1 or n == 0:
        return set()

    coord = np.asarray(positions, dtype=float)[:, axis]
    order = np.argsort(coord, kind="mergesort")
    sorted_coord = coord[order]
    eff_thresh = (
        _adaptive_interlayer_threshold(sorted_coord)
        if resolved_thresh is None
        else resolved_thresh
    )
    split_points = np.flatnonzero(np.diff(sorted_coord) > eff_thresh) + 1
    layers = np.split(order, split_points)

    if len(layers) <= n_layers:
        return set(range(n))
    selected = layers[-n_layers:] if from_top else layers[:n_layers]
    return {int(idx) for layer in selected for idx in layer}
