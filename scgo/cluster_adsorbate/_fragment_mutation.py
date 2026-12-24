"""Shared setup for adsorbate-fragment GA mutations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _get_cached_slab_clash_checker,
)
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.surface.validation import resolve_slab_stacking_cutoff
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    resolve_adsorbate_fragments,
)
from scgo.utils.geometry_math import unwrap_fragment_positions

_FRAGMENT_MUTATION_MIN_ATTEMPTS = 32
_FRAGMENT_MUTATION_MAX_ATTEMPTS = 120


class _FragmentMutation(MutationOperator):
    """Creator setup and fragment-template lookup shared by fragment operators.

    ``allow_disconnected_mobile`` is a class flag. Detach sets it so the
    shared finalizer keeps an adsorbate-only child.
    """

    allow_disconnected_mobile = False

    def __init__(
        self,
        blmin: dict,
        n_top: int,
        system_type: SystemType,
        adsorbate_definition: AdsorbateDefinition,
        fragment_templates: AdsorbateFragmentInput | None = None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
        *,
        rng: Generator | None = None,
        verbose: bool = False,
        surface_normal_axis: int = 2,
        layer_cluster_threshold_ang: float | str | None = "auto",
        allow_cluster_fragmentation: bool = False,
        allow_adsorbate_surface_detachment: bool = False,
    ) -> None:
        self._init_operator(verbose, rng, system_type, n_top=n_top, blmin=blmin)
        self.adsorbate_definition = adsorbate_definition
        self.fragment_templates = fragment_templates
        self._resolved_fragments: list[Atoms] | None = (
            resolve_adsorbate_fragments(
                fragment_templates,
                adsorbate_definition,
                context=type(self).__name__,
            )
            if fragment_templates is not None
            else None
        )
        self.cluster_adsorbate_config = cluster_adsorbate_config
        self.surface_normal_axis = surface_normal_axis
        self.layer_cluster_threshold_ang = layer_cluster_threshold_ang
        self.allow_cluster_fragmentation = bool(allow_cluster_fragmentation)
        self.allow_adsorbate_surface_detachment = bool(
            allow_adsorbate_surface_detachment
        )

    def _fragment_template_for_tag(
        self, mobile: Atoms, tag: int, frag_index: int
    ) -> Atoms:
        if self._resolved_fragments is not None and 0 <= frag_index < len(
            self._resolved_fragments
        ):
            return self._resolved_fragments[frag_index].copy()
        mask = mobile.get_tags() == tag
        frag = mobile[mask].copy()
        if len(frag) > 1 and bool(np.any(mobile.pbc)):
            frag.set_positions(
                unwrap_fragment_positions(frag.get_positions(), mobile.cell, mobile.pbc)
            )
        return frag

    def _placement_config(
        self, *, structure_check_connectivity: bool | None = None
    ) -> ClusterAdsorbateConfig:
        base = resolve_cluster_adsorbate_config(self.cluster_adsorbate_config)
        overrides: dict[str, object] = {
            "max_placement_attempts": min(
                max(base.max_placement_attempts, _FRAGMENT_MUTATION_MIN_ATTEMPTS),
                _FRAGMENT_MUTATION_MAX_ATTEMPTS,
            ),
            "random_spin_about_normal": True,
            "blmin_ratio": max(base.blmin_ratio, BLMIN_RATIO_DEFAULT),
            "structure_min_distance_factor": max(
                base.structure_min_distance_factor, BLMIN_RATIO_DEFAULT
            ),
        }
        if structure_check_connectivity is not None:
            overrides["structure_check_connectivity"] = structure_check_connectivity
        return replace(base, **overrides)  # type: ignore[arg-type]

    def _moved_fragment_clashes_slab(
        self, slab: Atoms, new_mobile: Atoms, ads_mask: np.ndarray
    ) -> bool:
        """Check only the moved adsorbate fragment against ``slab`` via cached checker."""
        if len(slab) == 0 or not self.blmin:
            return False
        return _get_cached_slab_clash_checker(slab, self.blmin).is_too_close(
            new_mobile.get_atomic_numbers()[ads_mask],
            new_mobile.get_positions()[ads_mask],
        )

    def _resolve_core_stacking_cutoff(
        self,
        slab: Atoms,
        *,
        connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
        use_mic: bool,
        fallback_to_adsorbate: bool = False,
    ) -> float | None:
        if len(slab) == 0 or self._policy.slab_is_search_target:
            return None
        core_symbols = [str(s) for s in self.adsorbate_definition.core_symbols]
        mobile_symbols = (
            core_symbols
            if core_symbols
            else (
                [str(s) for s in self.adsorbate_definition.adsorbate_symbols]
                if fallback_to_adsorbate
                else []
            )
        )
        return resolve_slab_stacking_cutoff(
            slab,
            surface_normal_axis=self.surface_normal_axis,
            connectivity_factor=connectivity_factor,
            use_mic=use_mic,
            mobile_symbols=mobile_symbols or None,
        )
