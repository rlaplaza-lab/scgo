"""Move one intact, core-bound adsorbate fragment onto a nearby slab site."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.cluster_adsorbate._fragment_mutation import _FragmentMutation
from scgo.cluster_adsorbate.feasibility import estimate_fragment_footprint_radius
from scgo.cluster_adsorbate.placement import place_fragment_on_cluster
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    count_site_candidates,
    empty_site_candidates,
)
from scgo.initialization.atomic_radii import covalent_radii_array, get_covalent_radius
from scgo.initialization.geometry_helpers import find_connected_components
from scgo.surface.deposition import (
    combine_slab_adsorbate,
    outward_slab_site_candidates,
    slab_surface_layer,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    max_pair_bond_threshold,
    normalize_connectivity_factor,
)
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc as combine_core_adsorbate,
)
from scgo.utils.geometry_math import (
    in_plane_pbc_mask,
)
from scgo.utils.geometry_math import (
    pairwise_distances as _geom_pairwise_distances,
)

# 3D spillover neighborhood around the core, in bond-threshold units.
_NEIGHBORHOOD_LENGTHS = 3.0
_SPILLOVER_HEIGHT_COVALENT_SCALE = 0.95
_SPILLOVER_MIN_LENGTH_SCALE = 0.75
_SPILLOVER_FOOTPRINT_DISCOUNT = 0.25
_SPILLOVER_MIN_WINDOW_SCALE = 1.5


def _spillover_3d_bounds(
    fragment: Atoms,
    core: Atoms,
    slab: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> tuple[float, float, float]:
    """Return ``(est_height, minimum, maximum)`` 3D spillover bounds around ``core``."""
    length = max_pair_bond_threshold(
        fragment.get_chemical_symbols(),
        core.get_chemical_symbols(),
        normalize_connectivity_factor(connectivity_factor),
    )
    if length <= 0.0:
        return 0.0, 0.0, 0.0
    anchor_sym = fragment.get_chemical_symbols()[int(anchor_index)]
    r_anchor = get_covalent_radius(anchor_sym)
    slab_syms = slab.get_chemical_symbols()
    r_slab_mean = (
        float(np.mean(covalent_radii_array(list(set(slab_syms))))) if slab_syms else 1.0
    )
    est_height = _SPILLOVER_HEIGHT_COVALENT_SCALE * (r_anchor + r_slab_mean)
    ext = (
        estimate_fragment_footprint_radius(fragment, anchor_index)
        if len(fragment) > 1
        else 0.0
    )
    minimum = max(
        _SPILLOVER_MIN_LENGTH_SCALE * length,
        length - ext * _SPILLOVER_FOOTPRINT_DISCOUNT,
    )
    maximum = max(
        _NEIGHBORHOOD_LENGTHS * length, minimum + _SPILLOVER_MIN_WINDOW_SCALE * length
    )
    return est_height, minimum, maximum


def _filter_spillover_sites(
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
    *,
    core: Atoms,
    slab: Atoms,
    fragment: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    surface_normal_axis: int = 2,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Keep slab sites beside the cluster using true 3D MIC distances to the core."""
    kept = empty_site_candidates()
    if len(core) == 0 or len(slab) == 0:
        return kept
    est_height, minimum, maximum = _spillover_3d_bounds(
        fragment, core, slab, anchor_index, connectivity_factor
    )
    if maximum <= 0.0:
        return kept

    core_positions = core.get_positions()
    mic_pbc = in_plane_pbc_mask(slab.cell, slab.pbc, surface_normal_axis)
    use_mic = bool(np.any(mic_pbc))

    for site_type, candidates in sites.items():
        if not candidates:
            continue
        est_anchors = np.array(
            [c.anchor + est_height * c.normal for c in candidates], dtype=float
        )
        d_mat = _geom_pairwise_distances(
            est_anchors, core_positions, cell=slab.cell, pbc=mic_pbc, use_mic=use_mic
        )
        nearest_3d = np.min(d_mat, axis=1)
        kept[site_type] = [
            cand
            for cand, d_val in zip(candidates, nearest_3d, strict=True)
            if minimum < float(d_val) <= maximum
        ]
    return kept


def _fragment_bonds_to_core(
    mobile: Atoms,
    core_mask: np.ndarray,
    frag_mask: np.ndarray,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
    *,
    surface_normal_axis: int = 2,
) -> bool:
    """Return True if any atom in ``frag_mask`` lies within bond threshold of ``core_mask``."""
    core_idx, frag_idx = np.flatnonzero(core_mask), np.flatnonzero(frag_mask)
    if core_idx.size == 0 or frag_idx.size == 0:
        return False
    pos, syms = mobile.get_positions(), mobile.get_chemical_symbols()
    core_syms = [syms[int(i)] for i in core_idx]
    frag_syms = [syms[int(i)] for i in frag_idx]
    thresh = bond_threshold_cross_matrix(
        covalent_radii_array(frag_syms),
        frag_syms,
        covalent_radii_array(core_syms),
        core_syms,
        normalize_connectivity_factor(connectivity_factor),
    )
    mic_pbc = (
        in_plane_pbc_mask(mobile.cell, mobile.pbc, surface_normal_axis)
        if use_mic
        else mobile.pbc
    )
    dists = _geom_pairwise_distances(
        pos[frag_idx], pos[core_idx], cell=mobile.cell, pbc=mic_pbc, use_mic=use_mic
    )
    return bool(np.any(dists <= thresh))


class FragmentDetachMutation(_FragmentMutation):
    """Move one intact, core-bound adsorbate onto a nearby slab site.

    The child is an adsorbate-only subgroup. ``allow_disconnected_mobile``
    keeps the shared finalizer from dropping that child.
    """

    descriptor = "FragmentDetachMutation"
    allow_disconnected_mobile = True

    def _bonded_tags(
        self,
        mobile: Atoms,
        tags: np.ndarray,
        ads_tags: list[int],
        connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
        use_mic: bool,
    ) -> list[int]:
        mobile_for_cc = mobile
        if use_mic:
            eff_pbc = in_plane_pbc_mask(
                mobile.cell, mobile.pbc, self.surface_normal_axis
            )
            if not np.array_equal(mobile.pbc, eff_pbc):
                mobile_for_cc = mobile.copy()
                mobile_for_cc.set_pbc(eff_pbc)
        components = find_connected_components(
            mobile_for_cc, connectivity_factor, use_mic
        )
        roots = {
            int(index): int(root)
            for root, members in components.items()
            for index in members
        }
        core_roots = {roots[int(index)] for index in np.flatnonzero(tags == 0)}
        return [
            tag
            for tag in ads_tags
            if {roots[int(i)] for i in np.flatnonzero(tags == tag)} & core_roots
        ]

    def _accepts(
        self,
        slab: Atoms,
        new_mobile: Atoms,
        target_tag: int,
        connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
        use_mic: bool,
        *,
        ads_mask: np.ndarray | None = None,
        combined: Atoms | None = None,
    ) -> bool:
        tags = new_mobile.get_tags()
        moved_mask = (tags == target_tag) if ads_mask is None else ads_mask
        if self._moved_fragment_clashes(slab, new_mobile, moved_mask):
            return False
        if _fragment_bonds_to_core(
            new_mobile,
            tags == 0,
            moved_mask,
            connectivity_factor,
            use_mic,
            surface_normal_axis=self.surface_normal_axis,
        ):
            return False
        if combined is None:
            combined = combine_slab_adsorbate(slab, new_mobile)
        stacking_cutoff = self._resolve_stacking_cutoff(
            slab, connectivity_factor=connectivity_factor, use_mic=use_mic
        )
        return self._validate_surface_deposit(
            combined,
            n_slab=len(slab),
            n_core_mobile=int(self.adsorbate_definition.n_core),
            adsorbate_fragment_lengths=list(
                self.adsorbate_definition.effective_fragment_lengths
            ),
            connectivity_factor=connectivity_factor,
            use_mic=use_mic,
            slab_stacking_cutoff_a=stacking_cutoff,
            allow_adsorbate_surface_detachment=True,
        )

    def mutate(self, atoms: Atoms) -> Atoms | None:
        self.last_attempt_count = 0
        if (
            self._policy.slab_is_search_target
            or int(self.adsorbate_definition.n_core) <= 0
        ):
            return None
        sel = self._select_target_fragment(
            atoms,
            require_slab=True,
            require_core=True,
            tag_filter=self._bonded_tags,
        )
        if sel is None:
            return None
        self.last_attempt_count = 1
        slab, mobile = sel.slab, sel.mobile
        axis = int(self.surface_normal_axis)
        site_layer = slab_surface_layer(
            slab,
            axis,
            layer_cluster_threshold_ang=self.layer_cluster_threshold_ang,
        )
        if len(site_layer) == 0:
            return None
        sites = _filter_spillover_sites(
            outward_slab_site_candidates(
                site_layer, axis, connectivity_factor=sel.connectivity_factor
            ),
            core=mobile[sel.core_mask],
            slab=slab,
            fragment=sel.fragment_tmpl,
            anchor_index=sel.eff_anchor,
            connectivity_factor=sel.connectivity_factor,
            surface_normal_axis=axis,
        )
        if count_site_candidates(sites) == 0:
            return None

        clash_mobile = mobile[~sel.ads_mask]
        clash_target = combine_core_adsorbate(slab, clash_mobile)
        cfg = self._placement_config(
            structure_check_connectivity=False,
            connectivity_factor=sel.connectivity_factor,
            apply_slab_height_min=False,
        )
        placed = place_fragment_on_cluster(
            site_layer,
            sel.fragment_tmpl,
            self.rng,
            cfg,
            anchor_index=sel.eff_anchor,
            bond_axis=sel.frag_bond_axis,
            site_core=site_layer,
            clash_atoms=clash_target,
            site_candidates=sites,
            uses_surface=True,
            must_not_bond_atoms=clash_mobile,
            surface_normal_axis=self.surface_normal_axis,
            max_contact_distance_a=None,
        )
        if placed is None:
            return None
        new_mobile = mobile.copy()
        new_mobile.positions[sel.ads_mask] = placed.get_positions()
        combined = combine_slab_adsorbate(slab, new_mobile)
        if self._accepts(
            slab,
            new_mobile,
            sel.target_tag,
            sel.connectivity_factor,
            sel.use_mic,
            ads_mask=sel.ads_mask,
            combined=combined,
        ):
            return combined
        return None
