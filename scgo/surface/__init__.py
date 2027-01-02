"""Cluster-on-surface (adsorbate + slab) support for SCGO.

Heavy modules (constraints, deposition, validation) load lazily so that
``from scgo.surface.config import SurfaceSystemConfig`` does not pull the
deposition / hierarchical import graph.
"""

from __future__ import annotations

from scgo.surface.config import (
    SurfaceSystemConfig,
    normalize_slab_pbc,
)
from scgo.surface.presets import (
    DEFAULT_GRAPHITE_SLAB_LAYERS,
    DEFAULT_GRAPHITE_SLAB_REPEAT_XY,
    build_defected_graphite_slab,
    build_graphene_slab,
    build_graphite_slab,
    build_monovacancy_graphene_slab,
    build_n_doped_graphite_slab,
    make_defected_graphite_surface_config,
    make_graphene_surface_config,
    make_graphite_surface_config,
    make_n_doped_graphite_surface_config,
)
from scgo.utils.lazy_exports import lazy_submodule_dir, lazy_submodule_getattr

__all__ = [
    "SurfaceSystemConfig",
    "attach_slab_constraints_from_surface_config",
    "create_deposited_cluster",
    "validate_supported_cluster_deposit",
    "DEFAULT_GRAPHITE_SLAB_LAYERS",
    "DEFAULT_GRAPHITE_SLAB_REPEAT_XY",
    "build_graphite_slab",
    "build_defected_graphite_slab",
    "build_n_doped_graphite_slab",
    "build_graphene_slab",
    "build_monovacancy_graphene_slab",
    "make_graphene_surface_config",
    "make_graphite_surface_config",
    "make_defected_graphite_surface_config",
    "make_n_doped_graphite_surface_config",
    "normalize_slab_pbc",
    "clear_surface_caches",
]


def clear_surface_caches() -> None:
    """Clear all surface-layer and surface-validation LRU caches."""
    from scgo.surface.layers import clear_exposed_top_layer_cache
    from scgo.surface.validation import clear_surface_validation_caches

    clear_exposed_top_layer_cache()
    clear_surface_validation_caches()


_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "attach_slab_constraints_from_surface_config": (
        "scgo.surface.constraints",
        "attach_slab_constraints_from_surface_config",
    ),
    "create_deposited_cluster": (
        "scgo.surface.deposition",
        "create_deposited_cluster",
    ),
    "validate_supported_cluster_deposit": (
        "scgo.surface.validation",
        "validate_supported_cluster_deposit",
    ),
}


__getattr__ = lazy_submodule_getattr(globals(), _LAZY_ATTRS, cache=True)
__dir__ = lazy_submodule_dir(__all__)
