"""Search-mobile partition for slab-as-target system types.

For ``surface`` / ``surface_adsorbate``, GA/BH keep the trailing-``n_top``
contract by ordering atoms as::

    [fixed bottom layers] + [mobile top N layers] (+ [adsorbates])

Search mobility matches the same layer policy used by
:func:`scgo.surface.constraints.attach_slab_constraints`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.layers import (
    effective_layer_cluster_threshold,
    resolve_slab_mobile_or_fixed_indices,
)
from scgo.utils.combine_atoms import copy_atoms

__all__ = [
    "SlabSearchPartition",
    "resolve_slab_search_partition",
    "reorder_slab_fixed_then_mobile",
    "prepare_slab_search_surface_config",
    "validate_slab_search_config",
]


def validate_slab_search_config(config: SurfaceSystemConfig) -> None:
    """Require a layer policy suitable for slab-as-target search modes."""
    if config.fix_all_slab_atoms:
        raise SCGOValidationError(
            "slab-as-target system types require fix_all_slab_atoms=False "
            "so top layers can be searched by GA/BH."
        )
    if (
        config.n_relax_top_slab_layers is None
        and config.n_fix_bottom_slab_layers is None
    ):
        raise SCGOValidationError(
            "slab-as-target system types require n_relax_top_slab_layers or "
            "n_fix_bottom_slab_layers so the fixed/mobile slab partition is defined."
        )


@dataclass(frozen=True)
class SlabSearchPartition:
    """Fixed vs search-mobile split of the slab atoms."""

    n_slab: int
    n_fixed: int
    n_mobile_slab: int
    fixed_indices: tuple[int, ...]
    mobile_slab_indices: tuple[int, ...]
    mobile_slab_symbols: tuple[str, ...]


def resolve_slab_search_partition(
    config: SurfaceSystemConfig,
    *,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> SlabSearchPartition:
    """Resolve fixed bottom vs mobile top-layer indices for ``config.slab``."""
    validate_slab_search_config(config)
    slab = config.slab
    n_slab = len(slab)
    axis = int(config.surface_normal_axis)
    positions = np.asarray(slab.get_positions())
    symbols = list(slab.get_chemical_symbols())

    eff_threshold = effective_layer_cluster_threshold(
        layer_cluster_threshold_ang, config.layer_cluster_threshold_ang
    )
    _fixed, mobile = resolve_slab_mobile_or_fixed_indices(
        positions,
        axis,
        n_relax_top_slab_layers=config.n_relax_top_slab_layers,
        n_fix_bottom_slab_layers=config.n_fix_bottom_slab_layers,
        threshold=eff_threshold,
    )

    if not mobile:
        raise SCGOValidationError(
            "slab-as-target partition has no mobile top-layer atoms; "
            "check n_relax_top_slab_layers / n_fix_bottom_slab_layers."
        )
    if len(mobile) >= n_slab:
        raise SCGOValidationError(
            "slab-as-target partition requires at least one fixed bottom atom; "
            "increase slab layers or reduce n_relax_top_slab_layers."
        )

    # Preserve relative order within each group so reordering is stable.
    mobile_idx = tuple(i for i in range(n_slab) if i in mobile)
    fixed_idx = tuple(i for i in range(n_slab) if i not in mobile)
    return SlabSearchPartition(
        n_slab=n_slab,
        n_fixed=len(fixed_idx),
        n_mobile_slab=len(mobile_idx),
        fixed_indices=fixed_idx,
        mobile_slab_indices=mobile_idx,
        mobile_slab_symbols=tuple(symbols[i] for i in mobile_idx),
    )


def reorder_slab_fixed_then_mobile(
    slab: Atoms,
    partition: SlabSearchPartition,
) -> Atoms:
    """Return a copy of ``slab`` ordered ``[fixed...][mobile top...]``."""
    if len(slab) != partition.n_slab:
        raise SCGOValidationError(
            f"reorder_slab_fixed_then_mobile: len(slab)={len(slab)} != "
            f"partition.n_slab={partition.n_slab}"
        )
    order = list(partition.fixed_indices) + list(partition.mobile_slab_indices)
    return copy_atoms(slab[order])


def prepare_slab_search_surface_config(
    config: SurfaceSystemConfig,
    *,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> tuple[SurfaceSystemConfig, SlabSearchPartition]:
    """Return a config whose slab is ordered ``[fixed...][mobile...]`` plus partition.

    Call once at GO/TS setup for ``slab_is_search_target`` system types so GA/BH
    trailing-``n_top`` operators and FixAtoms share the same layout.
    """
    eff_threshold = effective_layer_cluster_threshold(
        layer_cluster_threshold_ang, config.layer_cluster_threshold_ang
    )
    partition = resolve_slab_search_partition(
        config, layer_cluster_threshold_ang=eff_threshold
    )
    reordered = reorder_slab_fixed_then_mobile(config.slab, partition)
    # Propagate resolved threshold so downstream SurfaceSystemConfig validation
    # and attach_slab_constraints_from_surface_config agree with the partition.
    new_config = replace(
        config, slab=reordered, layer_cluster_threshold_ang=eff_threshold
    )
    new_partition = resolve_slab_search_partition(
        new_config, layer_cluster_threshold_ang=eff_threshold
    )
    # After reorder, fixed indices must be 0..n_fixed-1.
    if list(new_partition.fixed_indices) != list(range(new_partition.n_fixed)):
        raise SCGOValidationError(
            "prepare_slab_search_surface_config failed to produce a contiguous "
            "fixed prefix after slab reorder."
        )
    if list(new_partition.mobile_slab_indices) != list(
        range(new_partition.n_fixed, new_partition.n_slab)
    ):
        raise SCGOValidationError(
            "prepare_slab_search_surface_config failed to produce a contiguous "
            "mobile suffix after slab reorder."
        )
    return new_config, new_partition
