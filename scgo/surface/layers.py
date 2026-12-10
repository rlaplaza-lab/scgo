"""Layer clustering helpers for slab systems (leaf module; no package cycles)."""

from __future__ import annotations

import numpy as np

from scgo.exceptions import SCGOValidationError
from scgo.utils.validation import validate_surface_normal_axis

_LAYER_CLUSTER_THRESHOLD_ANG = 0.4


def resolve_slab_mobile_or_fixed_indices(
    positions: np.ndarray,
    axis: int,
    *,
    n_relax_top_slab_layers: int | None = None,
    n_fix_bottom_slab_layers: int | None = None,
    threshold: float = _LAYER_CLUSTER_THRESHOLD_ANG,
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
    threshold: float = _LAYER_CLUSTER_THRESHOLD_ANG,
) -> set[int]:
    """Return atom indices in ``n_layers`` distinct coordinate layers along ``axis``.

    Uses exact O(N log N) 1D single-linkage clustering (sorting along ``axis`` and
    splitting wherever adjacent coordinates differ by more than ``threshold``).
    """
    validate_surface_normal_axis(axis)
    n = len(positions)
    if n_layers < 1 or n == 0:
        return set()

    coord = np.asarray(positions, dtype=float)[:, axis]
    order = np.argsort(coord, kind="mergesort")
    sorted_coord = coord[order]
    split_points = np.flatnonzero(np.diff(sorted_coord) > threshold) + 1
    layers = np.split(order, split_points)

    if len(layers) <= n_layers:
        return set(range(n))
    selected = layers[-n_layers:] if from_top else layers[:n_layers]
    return {int(idx) for layer in selected for idx in layer}
