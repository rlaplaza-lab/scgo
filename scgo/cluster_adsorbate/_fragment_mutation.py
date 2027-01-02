"""Shared setup for adsorbate-fragment GA mutations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.ase_ga_patches.mutations._geometry import (
    _get_cached_slab_clash_checker,
    split_slab_and_mobile,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    resolve_op_connectivity_factor,
)
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import (
    parse_positive_fragment_lengths,
    resolve_fragment_anchor_and_bond_axis,
    resolve_fragment_local_anchor_and_bond_axis,
)
from scgo.initialization.atomic_radii import blmin_matrix
from scgo.surface.validation import (
    resolve_slab_stacking_cutoff,
    validate_supported_cluster_deposit,
)
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbatesInput,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    SystemType,
    resolve_adsorbate_fragments,
    resolve_physical_mic,
)
from scgo.utils.geometry_math import (
    in_plane_pbc_mask,
    pairwise_distances,
    unwrap_connected_pbc,
)

_FRAGMENT_MUTATION_MIN_ATTEMPTS = 32
_FRAGMENT_MUTATION_MAX_ATTEMPTS = 120
_CFInput = ConnectivityFactorInput | NormalizedConnectivityFactor
_TagFilter = Callable[[Atoms, np.ndarray, list[int], _CFInput, bool], list[int]]


@dataclass(frozen=True)
class _SelectedFragment:
    slab: Atoms
    mobile: Atoms
    tags: np.ndarray
    core_mask: np.ndarray
    ads_mask: np.ndarray
    target_tag: int
    lengths: list[int]
    fragment_tmpl: Atoms
    eff_anchor: int
    frag_bond_axis: tuple[int, int] | None
    connectivity_factor: _CFInput
    use_mic: bool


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
        fragment_templates: AdsorbatesInput | None = None,
        cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
        *,
        rng: Generator | None = None,
        verbose: bool = False,
        surface_normal_axis: int = 2,
        layer_cluster_threshold_ang: float | str | None = "auto",
        adsorption_height_min: float | None = None,
        adsorption_height_max: float | None = None,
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
        self.adsorption_height_min = adsorption_height_min
        self.adsorption_height_max = adsorption_height_max
        self.allow_cluster_fragmentation = bool(allow_cluster_fragmentation)
        self.allow_adsorbate_surface_detachment = bool(
            allow_adsorbate_surface_detachment
        )
        self.enforce_adsorbate_subgraph_integrity = bool(
            enforce_adsorbate_subgraph_integrity
        )
        if (
            self._policy.uses_surface
            and self.adsorption_height_min is not None
            and (base_ca := resolve_cluster_adsorbate_config(cluster_adsorbate_config))
            is not None
        ):
            eff_min = (
                base_ca.height_min
                if base_ca.height_min is not None
                else float(self.adsorption_height_min)
            )
            eff_max = (
                base_ca.height_max
                if base_ca.height_max is not None
                else (
                    float(self.adsorption_height_max)
                    if self.adsorption_height_max is not None
                    else None
                )
            )
            if eff_max is not None and eff_max < eff_min:
                from scgo.exceptions import SCGOValidationError

                raise SCGOValidationError(
                    "Empty fragment placement height window: resolved height_min "
                    f"({eff_min}) exceeds height_max ({eff_max})."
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
        if len(frag) > 1 and self._resolve_physical_mic(mobile):
            frag.set_positions(
                unwrap_connected_pbc(
                    frag.get_positions(),
                    mobile.cell,
                    in_plane_pbc_mask(
                        mobile.cell, mobile.pbc, self.surface_normal_axis
                    ),
                )
            )
        return frag

    def _select_target_fragment(
        self,
        atoms: Atoms,
        *,
        require_slab: bool = False,
        require_core: bool = False,
        tag_filter: _TagFilter | None = None,
    ) -> _SelectedFragment | None:
        """Split ``atoms``, pick a target adsorbate fragment tag, and resolve its template/anchor."""
        n_top = int(self.n_top)
        if n_top <= 0 or n_top > len(atoms) or (require_slab and len(atoms) <= n_top):
            return None
        slab, mobile_slice, _ = split_slab_and_mobile(atoms, n_top)
        mobile = mobile_slice.copy()
        tags = mobile.get_tags()
        ads_tags = sorted({int(t) for t in tags if int(t) > 0})
        core_mask = tags == 0
        if not ads_tags or (require_core and not bool(np.any(core_mask))):
            return None
        lengths = parse_positive_fragment_lengths(
            self.adsorbate_definition.effective_fragment_lengths
        )
        cf = resolve_op_connectivity_factor(self)
        use_mic = self._resolve_physical_mic(atoms)
        eligible = (
            tag_filter(mobile, tags, ads_tags, cf, use_mic) if tag_filter else ads_tags
        )
        if not eligible:
            return None
        target_tag = int(self.rng.choice(eligible))
        frag_index = target_tag - 1
        ads_mask = tags == target_tag
        if not (0 <= frag_index < len(lengths)) or not bool(np.any(ads_mask)):
            return None
        anchor, bond_axis = resolve_fragment_anchor_and_bond_axis(
            self.adsorbate_definition
        )
        fragment_tmpl = self._fragment_template_for_tag(mobile, target_tag, frag_index)
        eff_anchor, frag_bond_axis = resolve_fragment_local_anchor_and_bond_axis(
            fragment_tmpl, anchor, bond_axis
        )
        return _SelectedFragment(
            slab,
            mobile,
            tags,
            core_mask,
            ads_mask,
            target_tag,
            lengths,
            fragment_tmpl,
            eff_anchor,
            frag_bond_axis,
            cf,
            use_mic,
        )

    def _placement_config(
        self,
        *,
        structure_check_connectivity: bool | None = None,
        connectivity_factor: _CFInput | None = None,
        apply_slab_height_min: bool = False,
    ) -> ClusterAdsorbateConfig:
        base = resolve_cluster_adsorbate_config(self.cluster_adsorbate_config)
        cf = (
            resolve_op_connectivity_factor(self)
            if connectivity_factor is None
            else connectivity_factor
        )
        overrides: dict[str, object] = {
            "max_placement_attempts": min(
                max(base.max_placement_attempts, _FRAGMENT_MUTATION_MIN_ATTEMPTS),
                _FRAGMENT_MUTATION_MAX_ATTEMPTS,
            ),
            "random_spin_about_normal": True,
            "blmin_ratio": base.effective_blmin_ratio,
            "structure_min_distance_factor": base.effective_min_distance_factor,
            "structure_connectivity_factor": cf,
        }
        if apply_slab_height_min:
            if base.height_min is None and self.adsorption_height_min is not None:
                overrides["height_min"] = float(self.adsorption_height_min)
            if base.height_max is None and self.adsorption_height_max is not None:
                overrides["height_max"] = float(self.adsorption_height_max)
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
        use_mic = self._resolve_physical_mic(new_mobile)
        mic_pbc = (
            in_plane_pbc_mask(
                new_mobile.get_cell(), new_mobile.get_pbc(), self.surface_normal_axis
            )
            if use_mic
            else new_mobile.get_pbc()
        )
        dists = pairwise_distances(
            moved_pos,
            pos[other_mask],
            cell=new_mobile.get_cell(),
            pbc=mic_pbc,
            use_mic=use_mic,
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
            adsorption_height_min=self.adsorption_height_min,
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
                self.allow_cluster_fragmentation
                if allow_cluster_fragmentation is None
                else bool(allow_cluster_fragmentation)
            ),
            allow_adsorbate_surface_detachment=(
                self.allow_adsorbate_surface_detachment
                if allow_adsorbate_surface_detachment is None
                else bool(allow_adsorbate_surface_detachment)
            ),
            enforce_adsorbate_subgraph_integrity=self.enforce_adsorbate_subgraph_integrity,
        )
        min_dist_factor = resolve_cluster_adsorbate_config(
            self.cluster_adsorbate_config
        ).effective_min_distance_factor
        ok, _msg = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=self.surface_normal_axis,
            use_mic=use_mic,
            min_distance_factor=min_dist_factor,
            connectivity_factor=connectivity_factor,
            n_core_mobile=n_core_mobile,
            adsorbate_fragment_lengths=adsorbate_fragment_lengths,
            validation=base_policy,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            layer_cluster_threshold_ang=self.layer_cluster_threshold_ang,
        )
        return ok
