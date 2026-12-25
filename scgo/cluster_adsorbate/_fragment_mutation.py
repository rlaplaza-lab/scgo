"""Shared setup for adsorbate-fragment GA mutations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.ase_ga_patches.mutations._geometry import _get_cached_slab_clash_checker
from scgo.ase_ga_patches.mutations._operator_base import MutationOperator
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.surface.validation import (
    effective_deposit_validation_policy,
    resolve_slab_stacking_cutoff,
    validate_supported_cluster_deposit,
)
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    resolve_adsorbate_fragments,
    resolve_physical_mic,
)
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    pairwise_distances,
    unwrap_connected_pbc,
)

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
        enforce_adsorbate_subgraph_integrity: bool = True,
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
        self.enforce_adsorbate_subgraph_integrity = bool(
            enforce_adsorbate_subgraph_integrity
        )

    def _resolve_physical_mic(self, atoms: Atoms) -> bool:
        """Resolve physical MIC from system type and actual cell periodicity."""
        return resolve_physical_mic(self.system_type, atoms=atoms)

    def _fragment_template_for_tag(
        self, mobile: Atoms, tag: int, frag_index: int
    ) -> Atoms:
        if self._resolved_fragments is not None and 0 <= frag_index < len(
            self._resolved_fragments
        ):
            return self._resolved_fragments[frag_index].copy()
        mask = mobile.get_tags() == tag
        frag = mobile[mask].copy()
        if len(frag) > 1 and atoms_has_periodic_cell(mobile):
            frag.set_positions(
                unwrap_connected_pbc(frag.get_positions(), mobile.cell, mobile.pbc)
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

    def _moved_fragment_clashes(
        self, slab: Atoms, new_mobile: Atoms, ads_mask: np.ndarray
    ) -> bool:
        """Screen the moved adsorbate fragment against ``slab`` and remaining mobile atoms via ``self.blmin``."""
        if not self.blmin or not bool(np.any(ads_mask)):
            return False
        nums = new_mobile.get_atomic_numbers()
        pos = new_mobile.get_positions()
        moved_nums = nums[ads_mask]
        moved_pos = pos[ads_mask]
        if len(slab) > 0 and _get_cached_slab_clash_checker(
            slab, self.blmin
        ).is_too_close(moved_nums, moved_pos):
            return True
        other_mask = ~ads_mask
        if not bool(np.any(other_mask)):
            return False
        req = blmin_matrix(moved_nums, self.blmin, nums[other_mask])
        dists = pairwise_distances(
            moved_pos,
            pos[other_mask],
            cell=new_mobile.get_cell(),
            pbc=new_mobile.get_pbc(),
            use_mic=atoms_has_periodic_cell(new_mobile),
            require_any_pbc=True,
        )
        return bool(np.any(dists < req))

    def _resolve_stacking_cutoff(
        self,
        slab_ref: Atoms,
        *,
        connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
        use_mic: bool,
        mobile_symbols: Sequence[str] | None = None,
        fallback_to_adsorbate: bool = False,
    ) -> float | None:
        if len(slab_ref) == 0:
            return None
        if mobile_symbols is None:
            core_syms = [str(s) for s in self.adsorbate_definition.core_symbols]
            mobile_symbols = core_syms or (
                [str(s) for s in self.adsorbate_definition.adsorbate_symbols]
                if fallback_to_adsorbate
                else []
            )
        return resolve_slab_stacking_cutoff(
            slab_ref,
            surface_normal_axis=self.surface_normal_axis,
            connectivity_factor=connectivity_factor,
            use_mic=use_mic,
            mobile_symbols=mobile_symbols or None,
            layer_cluster_threshold_ang=self.layer_cluster_threshold_ang,
        )

    def _validate_surface_deposit(
        self,
        combined: Atoms,
        *,
        n_slab: int,
        n_core_mobile: int,
        adsorbate_fragment_lengths: list[int],
        connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
        use_mic: bool,
        slab_stacking_cutoff_a: float | None,
        allow_cluster_fragmentation: bool | None = None,
        allow_adsorbate_surface_detachment: bool | None = None,
    ) -> bool:
        """Shared supported-deposit validation policy for fragment mutations."""
        base_policy = StructureValidationPolicy(
            allow_cluster_fragmentation=(
                bool(getattr(self, "allow_cluster_fragmentation", False))
                if allow_cluster_fragmentation is None
                else bool(allow_cluster_fragmentation)
            ),
            allow_adsorbate_surface_detachment=(
                bool(getattr(self, "allow_adsorbate_surface_detachment", False))
                if allow_adsorbate_surface_detachment is None
                else bool(allow_adsorbate_surface_detachment)
            ),
            enforce_adsorbate_subgraph_integrity=bool(
                getattr(self, "enforce_adsorbate_subgraph_integrity", True)
            ),
        )
        eff_policy = effective_deposit_validation_policy(
            base_policy,
            n_core_mobile=n_core_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
        )
        ok, _msg = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=self.surface_normal_axis,
            use_mic=use_mic,
            connectivity_factor=connectivity_factor,
            n_core_mobile=n_core_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            validation=eff_policy,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            layer_cluster_threshold_ang=self.layer_cluster_threshold_ang,
        )
        return ok
