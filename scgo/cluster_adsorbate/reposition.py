"""Re-place adsorbate fragments on fresh core-hull sites during GA evolution."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._geometry import (
    preserves_mobile_connectivity,
    split_slab_and_mobile,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    _CONNECTIVITY_CHECKED_KEY,
    resolve_op_connectivity_factor,
)
from scgo.cluster_adsorbate._fragment_mutation import _FragmentMutation
from scgo.cluster_adsorbate.helpers import (
    parse_positive_fragment_lengths,
    resolve_fragment_anchor_and_bond_axis,
    resolve_fragment_local_anchor_and_bond_axis,
)
from scgo.cluster_adsorbate.placement import place_fragment_on_cluster
from scgo.cluster_adsorbate.sites import count_site_candidates
from scgo.cluster_adsorbate.validation import validate_adsorbate_fragment_integrity
from scgo.surface.deposition import (
    combine_slab_adsorbate,
    exposed_deposited_core_sites,
    outward_slab_site_candidates,
    slab_surface_layer,
    unwrap_core_for_hull_sites,
)
from scgo.surface.validation import (
    resolve_slab_stacking_cutoff,
    validate_supported_cluster_deposit,
)
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc as combine_core_adsorbate,
)
from scgo.utils.combine_atoms import copy_atoms


class FragmentRepositionMutation(_FragmentMutation):
    """Rigidly re-place one adsorbate fragment on a new core surface site.

    Core atoms (tag 0) define the convex-hull site pool; other adsorbate
    fragments remain fixed as clash obstacles. Preserves fragment internal
    geometry by using the current fragment pose (or an input template) as
    the rigid body.
    """

    descriptor = "FragmentRepositionMutation"

    def mutate(self, atoms: Atoms) -> Atoms | None:
        n_top = int(self.n_top)
        if n_top <= 0 or n_top > len(atoms):
            return None
        slab, mobile_slice, _ = split_slab_and_mobile(atoms, n_top)
        mobile = mobile_slice.copy()
        tags = mobile.get_tags()
        ads_tags = sorted({int(t) for t in tags if int(t) > 0})
        if not ads_tags:
            return None

        lengths = parse_positive_fragment_lengths(
            self.adsorbate_definition.effective_fragment_lengths
        )
        target_tag = int(self.rng.choice(ads_tags))
        frag_index = target_tag - 1
        if not (0 <= frag_index < len(lengths)):
            return None

        core_mask = tags == 0
        ads_mask = tags == target_tag
        if not np.any(ads_mask):
            return None
        has_core = bool(np.any(core_mask))
        if not has_core and len(slab) == 0:
            return None
        n_core_mobile = int(np.sum(core_mask))

        clash_mobile = mobile[~ads_mask]
        other_ads_mask = (~core_mask) & (~ads_mask)
        other_ads = mobile[other_ads_mask] if bool(np.any(other_ads_mask)) else None
        clash_target = (
            combine_core_adsorbate(slab, clash_mobile)
            if len(slab) > 0
            else clash_mobile
        )

        anchor, bond_axis = resolve_fragment_anchor_and_bond_axis(
            self.adsorbate_definition
        )

        fragment_tmpl = self._fragment_template_for_tag(mobile, target_tag, frag_index)
        eff_anchor, frag_bond_axis = resolve_fragment_local_anchor_and_bond_axis(
            fragment_tmpl, anchor, bond_axis
        )
        use_mic = bool(self._policy.uses_surface)
        connectivity_factor = resolve_op_connectivity_factor(self)
        is_slab_target = bool(self._policy.slab_is_search_target)
        layer_thresh = getattr(self, "layer_cluster_threshold_ang", "auto")
        if not has_core:
            site_core_for_sites = slab_surface_layer(
                slab,
                self.surface_normal_axis,
                layer_cluster_threshold_ang=layer_thresh,
            )
            if len(site_core_for_sites) == 0:
                return None
            metal_core = site_core_for_sites
            precomputed_sites = outward_slab_site_candidates(
                site_core_for_sites,
                self.surface_normal_axis,
                connectivity_factor=connectivity_factor,
            )
            if count_site_candidates(precomputed_sites) == 0:
                return None
        elif is_slab_target:
            metal_core = mobile[core_mask]
            site_core_for_sites = slab_surface_layer(
                metal_core,
                self.surface_normal_axis,
                layer_cluster_threshold_ang=layer_thresh,
            )
            if len(site_core_for_sites) == 0:
                return None
            precomputed_sites = outward_slab_site_candidates(
                site_core_for_sites,
                self.surface_normal_axis,
                connectivity_factor=connectivity_factor,
            )
            if count_site_candidates(precomputed_sites) == 0:
                return None
        elif len(slab) > 0:
            metal_core = mobile[core_mask]
            site_core_for_sites = unwrap_core_for_hull_sites(
                metal_core, connectivity_factor=connectivity_factor
            )
            precomputed_sites = exposed_deposited_core_sites(
                site_core_for_sites,
                self.surface_normal_axis,
                connectivity_factor=connectivity_factor,
            )
            if count_site_candidates(precomputed_sites) == 0:
                return None
        else:
            metal_core = mobile[core_mask]
            site_core_for_sites = unwrap_core_for_hull_sites(
                metal_core, connectivity_factor=connectivity_factor
            )
            precomputed_sites = None
        stacking_cutoff: float | None = None
        if use_mic and is_slab_target:
            slab_ref = slab if len(slab) > 0 else metal_core
            stacking_cutoff = resolve_slab_stacking_cutoff(
                slab_ref,
                surface_normal_axis=self.surface_normal_axis,
                connectivity_factor=connectivity_factor,
                use_mic=use_mic,
                mobile_symbols=[
                    str(s) for s in self.adsorbate_definition.adsorbate_symbols
                ]
                or None,
                layer_cluster_threshold_ang=layer_thresh,
            )
        elif use_mic and len(slab) > 0:
            stacking_cutoff = self._resolve_core_stacking_cutoff(
                slab,
                connectivity_factor=connectivity_factor,
                use_mic=use_mic,
                fallback_to_adsorbate=True,
            )
        placement_max_contact = (
            stacking_cutoff if (is_slab_target or not has_core) else None
        )
        current_anchor_pos = mobile.get_positions()[ads_mask][eff_anchor].copy()
        placement_cfg = self._placement_config()
        placed = place_fragment_on_cluster(
            metal_core,
            fragment_tmpl,
            self.rng,
            placement_cfg,
            anchor_index=eff_anchor,
            bond_axis=frag_bond_axis,
            site_core=site_core_for_sites,
            clash_atoms=clash_target,
            site_candidates=precomputed_sites,
            uses_surface=use_mic,
            must_not_bond_atoms=other_ads,
            occupied_anchors=[current_anchor_pos],
            max_contact_distance_a=placement_max_contact,
        )
        if placed is None:
            return None
        new_mobile = mobile.copy()
        new_mobile.positions[ads_mask] = placed.get_positions()
        if self._moved_fragment_clashes(slab, new_mobile, ads_mask):
            return None
        if not is_slab_target and not preserves_mobile_connectivity(
            mobile,
            new_mobile,
            use_mic=use_mic,
            connectivity_factor=connectivity_factor,
        ):
            return None
        combined = (
            combine_slab_adsorbate(slab, new_mobile)
            if len(slab) > 0
            else copy_atoms(new_mobile)
        )
        if use_mic and (len(slab) > 0 or is_slab_target):
            if is_slab_target:
                deposit_n_slab = len(slab) + n_core_mobile
                deposit_n_core = 0
                deposit_validation: StructureValidationPolicy | None = (
                    StructureValidationPolicy(
                        allow_cluster_fragmentation=True,
                        allow_adsorbate_surface_detachment=True,
                    )
                )
            else:
                deposit_n_slab = len(slab)
                deposit_n_core = int(self.adsorbate_definition.n_core)
                allow_det = bool(
                    getattr(self, "allow_adsorbate_surface_detachment", False)
                ) or (deposit_n_core == 0 and len(lengths) > 1)
                deposit_validation = StructureValidationPolicy(
                    allow_cluster_fragmentation=bool(
                        getattr(self, "allow_cluster_fragmentation", False)
                    ),
                    allow_adsorbate_surface_detachment=allow_det,
                )
            ok, _msg = validate_supported_cluster_deposit(
                combined,
                deposit_n_slab,
                surface_normal_axis=self.surface_normal_axis,
                use_mic=use_mic,
                connectivity_factor=connectivity_factor,
                n_core_mobile=deposit_n_core,
                adsorbate_fragment_lengths=lengths,
                validation=deposit_validation,
                slab_stacking_cutoff_a=stacking_cutoff,
                layer_cluster_threshold_ang=layer_thresh,
            )
            if not ok:
                return None
        else:
            ok, _msg = validate_adsorbate_fragment_integrity(
                combined,
                n_slab=len(slab),
                n_core_mobile=n_core_mobile,
                adsorbate_fragment_lengths=lengths,
                connectivity_factor=connectivity_factor,
                use_mic=use_mic,
            )
            if not ok:
                return None
        if not self._policy.uses_surface:
            combined.center()
        combined.info[_CONNECTIVITY_CHECKED_KEY] = True
        return combined
