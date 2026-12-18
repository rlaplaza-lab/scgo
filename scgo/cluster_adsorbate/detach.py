"""Move one intact, core-bound adsorbate fragment onto a nearby slab site."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from ase import Atoms
from ase_ga.utilities import atoms_too_close_two_sets

from scgo.ase_ga_patches.mutations._common import _resolve_op_connectivity_factor
from scgo.cluster_adsorbate._fragment_mutation import _FragmentMutation
from scgo.cluster_adsorbate.combine import combine_core_adsorbate
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.feasibility import estimate_fragment_footprint_radius
from scgo.cluster_adsorbate.helpers import (
    parse_positive_fragment_lengths,
    resolve_fragment_anchor_and_bond_axis,
)
from scgo.cluster_adsorbate.placement import place_fragment_on_cluster
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    _empty_sites,
    count_site_candidates,
)
from scgo.initialization.atomic_radii import get_covalent_radius
from scgo.initialization.geometry_helpers import _find_connected_components
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.surface.deposition import (
    _outward_slab_site_candidates,
    _slab_surface_layer,
)
from scgo.surface.validation import validate_supported_cluster_deposit
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.system_types.structure_validation import StructureValidationPolicy
from scgo.utils.geometry_math import (
    pairwise_distances as _geom_pairwise_distances,
)
from scgo.utils.geometry_math import (
    unwrap_fragment_positions,
)

# 3D spillover neighborhood around the core, in bond-threshold units.
_NEIGHBORHOOD_LENGTHS = 3.0


def _max_pair_threshold(
    fragment_symbols: list[str],
    core_symbols: list[str],
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> float:
    spec = normalize_connectivity_factor(connectivity_factor)
    longest = 0.0
    fragment_symbol_set = set(fragment_symbols)
    core_symbol_set = set(core_symbols)
    for frag_symbol in fragment_symbol_set:
        frag_radius = get_covalent_radius(frag_symbol)
        for core_symbol in core_symbol_set:
            longest = max(
                longest,
                pair_bond_threshold(
                    frag_radius,
                    get_covalent_radius(core_symbol),
                    frag_symbol,
                    core_symbol,
                    spec,
                ),
            )
    return longest


def _spillover_3d_bounds(
    fragment: Atoms,
    core: Atoms,
    slab: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> tuple[float, float, float]:
    """Return ``(est_height, minimum, maximum)`` 3D spillover bounds around ``core``."""
    length = _max_pair_threshold(
        fragment.get_chemical_symbols(),
        core.get_chemical_symbols(),
        connectivity_factor,
    )
    if length <= 0.0:
        return 0.0, 0.0, 0.0
    anchor_sym = fragment.get_chemical_symbols()[int(anchor_index)]
    r_anchor = get_covalent_radius(anchor_sym)
    slab_syms = slab.get_chemical_symbols()
    r_slab_mean = (
        float(np.mean([get_covalent_radius(s) for s in set(slab_syms)]))
        if slab_syms
        else 1.0
    )
    est_height = 0.95 * (r_anchor + r_slab_mean)
    ext = (
        estimate_fragment_footprint_radius(fragment, anchor_index)
        if len(fragment) > 1
        else 0.0
    )
    minimum = max(0.75 * length, length - ext * 0.25)
    maximum = max(_NEIGHBORHOOD_LENGTHS * length, minimum + 1.5 * length)
    return est_height, minimum, maximum


def _filter_spillover_sites(
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
    *,
    core: Atoms,
    slab: Atoms,
    fragment: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Keep slab sites beside the cluster using true 3D MIC distances to the core."""
    kept = _empty_sites()
    if len(core) == 0 or len(slab) == 0:
        return kept
    est_height, minimum, maximum = _spillover_3d_bounds(
        fragment, core, slab, anchor_index, connectivity_factor
    )
    if maximum <= 0.0:
        return kept

    core_positions = unwrap_fragment_positions(
        core.get_positions(), slab.cell, slab.pbc
    )
    use_mic = bool(np.any(slab.pbc))

    for site_type, candidates in sites.items():
        if not candidates:
            continue
        est_anchors = np.array(
            [c.anchor + est_height * c.normal for c in candidates], dtype=float
        )
        d_mat = _geom_pairwise_distances(
            est_anchors, core_positions, cell=slab.cell, pbc=slab.pbc, use_mic=use_mic
        )
        nearest_3d = np.min(d_mat, axis=1)
        kept[site_type] = [
            cand
            for cand, d_val in zip(candidates, nearest_3d, strict=True)
            if minimum < float(d_val) <= maximum
        ]
    return kept


def _component_roots(
    mobile: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    use_mic: bool,
) -> dict[int, int]:
    components = _find_connected_components(mobile, connectivity_factor, use_mic)
    roots: dict[int, int] = {}
    for root, members in components.items():
        for index in members:
            roots[int(index)] = int(root)
    return roots


def _placement_config(base: ClusterAdsorbateConfig) -> ClusterAdsorbateConfig:
    """Slab-contact heights with core+other_ads non-bonding enforced directly."""
    return replace(
        base,
        max_placement_attempts=min(max(base.max_placement_attempts, 32), 120),
        random_spin_about_normal=True,
        blmin_ratio=max(base.blmin_ratio, BLMIN_RATIO_DEFAULT),
        structure_min_distance_factor=max(
            base.structure_min_distance_factor, BLMIN_RATIO_DEFAULT
        ),
        structure_check_connectivity=False,
    )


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
        roots = _component_roots(mobile, connectivity_factor, use_mic)
        core_roots = {roots[int(index)] for index in np.flatnonzero(tags == 0)}
        bonded: list[int] = []
        for tag in ads_tags:
            fragment_roots = {
                roots[int(index)] for index in np.flatnonzero(tags == tag)
            }
            if fragment_roots & core_roots:
                bonded.append(tag)
        return bonded

    def _accepts(
        self,
        slab: Atoms,
        new_mobile: Atoms,
        target_tag: int,
        connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
        use_mic: bool,
    ) -> bool:
        if len(slab) > 0 and atoms_too_close_two_sets(new_mobile, slab, self.blmin):
            return False
        n_slab = len(slab)
        combined = slab + new_mobile
        n_core = int(self.adsorbate_definition.n_core)
        frag_lengths = list(self.adsorbate_definition.effective_fragment_lengths)
        tags = new_mobile.get_tags()
        roots = _component_roots(new_mobile, connectivity_factor, use_mic)
        core_roots = {roots[int(index)] for index in np.flatnonzero(tags == 0)}
        fragment_indices = [int(index) for index in np.flatnonzero(tags == target_tag)]
        fragment_roots = {roots[index] for index in fragment_indices}
        if len(core_roots) != 1 or len(fragment_roots) != 1:
            return False
        if fragment_roots & core_roots:
            return False
        ok, _msg = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=self.surface_normal_axis,
            use_mic=use_mic,
            connectivity_factor=connectivity_factor,
            n_core_mobile=n_core,
            adsorbate_fragment_lengths=frag_lengths,
            validation=StructureValidationPolicy(
                allow_adsorbate_surface_detachment=True
            ),
        )
        return ok

    def mutate(self, atoms: Atoms) -> Atoms | None:
        n_top = int(self.n_top)
        if n_top <= 0 or len(atoms) <= n_top:
            return None
        if int(self.adsorbate_definition.n_core) <= 0:
            return None
        slab = atoms[: len(atoms) - n_top]
        mobile = atoms[-n_top:].copy()
        tags = mobile.get_tags()
        ads_tags = sorted({int(tag) for tag in tags if int(tag) > 0})
        if not ads_tags or not np.any(tags == 0):
            return None

        lengths = parse_positive_fragment_lengths(
            self.adsorbate_definition.effective_fragment_lengths
        )
        connectivity_factor = _resolve_op_connectivity_factor(self)
        use_mic = bool(self._policy.uses_surface)
        bonded = self._bonded_tags(mobile, tags, ads_tags, connectivity_factor, use_mic)
        if not bonded:
            return None
        target_tag = int(self.rng.choice(bonded))
        frag_index = target_tag - 1
        if not (0 <= frag_index < len(lengths)):
            return None
        ads_mask = tags == target_tag

        fragment_tmpl = self._fragment_template_for_tag(mobile, target_tag, frag_index)
        anchor, bond_axis = resolve_fragment_anchor_and_bond_axis(
            self.adsorbate_definition
        )
        axis = int(self.surface_normal_axis)
        site_layer = _slab_surface_layer(slab, axis)
        if len(site_layer) == 0:
            return None
        sites = _filter_spillover_sites(
            _outward_slab_site_candidates(
                site_layer, axis, connectivity_factor=connectivity_factor
            ),
            core=mobile[tags == 0],
            slab=slab,
            fragment=fragment_tmpl,
            anchor_index=anchor,
            connectivity_factor=connectivity_factor,
        )
        if count_site_candidates(sites) == 0:
            return None

        ca = resolve_cluster_adsorbate_config(self.cluster_adsorbate_config)
        clash_mobile = mobile[~ads_mask]
        clash_target = combine_core_adsorbate(slab, clash_mobile)
        frag_bond_axis = None if len(fragment_tmpl) == 1 else bond_axis
        cfg = _placement_config(ca)
        placed = place_fragment_on_cluster(
            site_layer,
            fragment_tmpl,
            self.rng,
            cfg,
            anchor_index=anchor,
            bond_axis=frag_bond_axis,
            site_core=site_layer,
            clash_atoms=clash_target,
            site_candidates=sites,
            uses_surface=True,
            must_not_bond_atoms=clash_mobile,
        )
        if placed is None:
            return None
        new_mobile = mobile.copy()
        new_mobile.positions[ads_mask] = placed.get_positions()
        if self._accepts(
            slab,
            new_mobile,
            target_tag,
            connectivity_factor,
            use_mic,
        ):
            return slab + new_mobile
        return None
