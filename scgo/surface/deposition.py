"""Place gas-phase cluster seeds onto a slab for global optimization setup."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from scgo.ase_ga_patches._slab_clash import (
    build_same_moiety_mask,
    mobile_self_clash_arrays,
)
from scgo.ase_ga_patches.mutations._common import _get_cached_slab_clash_checker
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import resolve_fragment_anchor_and_bond_axis
from scgo.cluster_adsorbate.placement import place_fragments_on_core
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    count_site_candidates,
    filter_sites_to_outward,
    get_or_compute_planar_layer_site_candidates,
    get_or_compute_surface_site_candidates,
)
from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization import (
    BatchInitPlan,
    create_initial_cluster,
    emit_init_diagnostics,
    plan_batch_initialization,
    reset_init_diagnostics,
)
from scgo.initialization.atomic_radii import (
    covalent_surface_layer_thickness,
    get_covalent_radius,
)
from scgo.initialization.geometry_helpers import (
    is_cluster_connected,
    reorder_cluster_to_composition,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.surface.layers import slab_exposed_top_layer_indices
from scgo.surface.validation import (
    _detect_vdw_layered_slab,
    resolve_slab_stacking_cutoff,
    validate_supported_cluster_deposit,
)
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    NormalizedConnectivityFactor,
    StructureValidationPolicy,
    as_adsorbate_definition,
    normalize_connectivity_factor,
    resolve_adsorbate_fragments,
    resolve_connectivity_factor,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    bond_threshold_cross_matrix,
    bond_threshold_matrix,
)
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc,
    copy_atoms,
    random_rotation_matrix,
    slab_surface_extreme,
)
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    in_plane_mic_distance_sq,
    unwrap_connected_pbc,
)
from scgo.utils.logging import get_logger
from scgo.utils.parallel_workers import resolve_n_jobs, resolve_n_jobs_for_tasks
from scgo.utils.phase_logging import format_count_summary
from scgo.utils.rng_helpers import create_child_rng
from scgo.utils.site_counts import record_atoms_site_types, stamp_site_metadata

if TYPE_CHECKING:
    from numpy.random import Generator

    from scgo.surface.config import SurfaceSystemConfig

logger = get_logger(__name__)

# Bounded outer retries per structure in create_deposited_cluster_batch;
# create_deposited_cluster already loops config.max_placement_attempts internally.
_MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE = 3
_POSE_TRIALS_PER_GAS_SEED = 16
_MAX_GAS_SEED_DRAWS = 5


class _UnsetType:
    pass


_BOND_AXIS_UNSET = _UnsetType()
_STACKING_CUTOFF_UNSET = _UnsetType()
_EXPOSED_CORE_NORMAL_MIN = -0.55
_EXPOSED_CORE_NORMAL_LIFT = 0.15


def slab_surface_layer(
    slab: Atoms,
    axis: int,
    *,
    layer_cluster_threshold_ang: float | str | None = "auto",
) -> Atoms:
    """Return atoms in the exposed top layer of ``slab`` along ``axis``."""
    if len(slab) == 0:
        return slab.copy()
    return slab[
        slab_exposed_top_layer_indices(
            slab, axis, threshold=layer_cluster_threshold_ang
        )
    ]


def outward_slab_site_candidates(
    site_core: Atoms,
    axis: int,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Outward adsorption sites of a slab top-layer slice.

    Periodic slab slices use 2.5D periodic Voronoi/bridge triangulation directly
    (avoiding 3D convex-hull chord facets across buckled periodic surfaces).
    Non-periodic slices filter 3D hull sites to the upward cone and fall back to
    2.5D planar sites when coplanar.
    """
    has_pbc = any(bool(p) for p in site_core.get_pbc())
    if has_pbc:
        return get_or_compute_planar_layer_site_candidates(
            site_core,
            surface_normal_axis=axis,
            connectivity_factor=connectivity_factor,
        )
    sites = get_or_compute_surface_site_candidates(site_core)
    if count_site_candidates(sites) > 0:
        top_layer_z_min = float(np.min(site_core.get_positions()[:, axis]))
        sites = filter_sites_to_outward(
            sites, axis=axis, top_layer_z_min=top_layer_z_min
        )
    if count_site_candidates(sites) == 0:
        sites = get_or_compute_planar_layer_site_candidates(
            site_core,
            surface_normal_axis=axis,
            connectivity_factor=connectivity_factor,
        )
    return sites


def unwrap_core_for_hull_sites(
    core: Atoms,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms:
    """Return a non-periodic copy of ``core`` unwrapped across PBC when actually split."""
    finite_core = core.copy()
    if (
        len(finite_core) > 1
        and atoms_has_periodic_cell(finite_core)
        and not is_cluster_connected(finite_core, connectivity_factor, use_mic=False)
    ):
        syms = finite_core.get_chemical_symbols()
        radii = np.array([get_covalent_radius(s) for s in syms], dtype=float)
        cf = normalize_connectivity_factor(connectivity_factor)
        max_edges = bond_threshold_matrix(radii, syms, cf)
        unwrapped = unwrap_connected_pbc(
            finite_core.get_positions(),
            finite_core.cell,
            finite_core.get_pbc(),
            max_edge_matrix=max_edges,
        )
        finite_core.set_positions(unwrapped, apply_constraint=False)
    finite_core.set_pbc(False)
    return finite_core


def exposed_deposited_core_sites(
    core_in_cell: Atoms,
    axis: int,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Core adsorption sites excluding slab-occluded downward normals.

    Lateral perimeter vertices/edges whose free-space 3D hull normal tilts slightly
    toward the support (``-0.55 <= n_axis < 0.15``) are projected into the
    unobstructed upward cone (``n_axis >= 0.15``) so placed adsorbates clear the slab.
    """
    finite_core = (
        core_in_cell
        if not atoms_has_periodic_cell(core_in_cell)
        else unwrap_core_for_hull_sites(
            core_in_cell, connectivity_factor=connectivity_factor
        )
    )
    raw = get_or_compute_surface_site_candidates(finite_core)
    if count_site_candidates(raw) == 0:
        return raw
    filtered: dict[SiteType, list[SurfaceSiteCandidate]] = {
        "vertex": [],
        "edge": [],
        "facet": [],
    }
    for st, entries in raw.items():
        kept: list[SurfaceSiteCandidate] = []
        for cand in entries:
            nz = float(cand.normal[axis])
            if nz < _EXPOSED_CORE_NORMAL_MIN:
                continue
            if nz < _EXPOSED_CORE_NORMAL_LIFT:
                n_vec = np.array(cand.normal, dtype=float, copy=True)
                n_vec[axis] = _EXPOSED_CORE_NORMAL_LIFT
                n_norm = float(np.linalg.norm(n_vec))
                if n_norm > 1e-12:
                    n_vec /= n_norm
                kept.append(
                    SurfaceSiteCandidate(
                        site_type=cand.site_type,
                        anchor=cand.anchor.copy(),
                        normal=n_vec,
                        site_index=cand.site_index,
                    )
                )
            else:
                kept.append(cand)
        filtered[st] = kept
    return filtered


def _fragment_self_clash_tags_and_mask(
    fragments: Sequence[Atoms],
    effective_fragment_lengths: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(tags, skip_mask)`` exempting intra-fragment pairs for multi-fragment deposits."""
    if len(fragments) <= 1:
        return None
    lengths = (
        [int(n) for n in effective_fragment_lengths]
        if effective_fragment_lengths
        else [len(f) for f in fragments]
    )
    if len(lengths) <= 1 or any(n <= 0 for n in lengths):
        return None
    tags = np.repeat(np.arange(1, len(lengths) + 1, dtype=int), lengths)
    return tags, build_same_moiety_mask(tags, split_tag_zero=True)


def _place_adsorbates_on_deposited_core(
    core_in_cell: Atoms,
    slab: Atoms,
    fragments: Sequence[Atoms],
    anchor: int,
    bond_axis: tuple[int, int] | None,
    blmin: dict,
    rng: Generator,
    config: SurfaceSystemConfig,
    ca: ClusterAdsorbateConfig,
    connectivity_factor: NormalizedConnectivityFactor,
    effective_fragment_lengths: list[int] | None,
    batch_site_counts: dict[str, int] | None,
    *,
    max_attempts: int,
    slab_stacking_cutoff_a: float | None = None,
) -> Atoms | None:
    """Place adsorbate fragments onto exposed sites of an already-deposited metal core."""
    n_slab = len(slab)
    core_unwrapped = unwrap_core_for_hull_sites(
        core_in_cell, connectivity_factor=connectivity_factor
    )
    exposed_sites = exposed_deposited_core_sites(
        core_unwrapped,
        config.surface_normal_axis,
        connectivity_factor=connectivity_factor,
    )
    if count_site_candidates(exposed_sites) == 0:
        return None
    core_work = copy_atoms(core_unwrapped)
    core_work.set_cell(slab.get_cell())
    core_work.set_pbc(slab.get_pbc())
    slab_checker = (
        _get_cached_slab_clash_checker(slab, blmin)
        if (blmin and len(slab) > 0)
        else None
    )
    core_checker = (
        _get_cached_slab_clash_checker(core_work, blmin)
        if (blmin and len(core_work) > 0)
        else None
    )
    ads_self_mask_pair = (
        _fragment_self_clash_tags_and_mask(fragments, effective_fragment_lengths)
        if blmin
        else None
    )
    outer_trials = min(max(1, int(max_attempts)), 32)
    for _ in range(outer_trials):
        placed = place_fragments_on_core(
            core_work,
            fragments,
            rng,
            ca,
            anchor_index=anchor,
            bond_axis=bond_axis,
            site_candidates=exposed_sites,
            clash_atoms_for=lambda mob: combine_slab_adsorbate(slab, mob),
            initial_mobile=core_work.copy(),
            combine_mobile=concatenate_inherit_cell_pbc,
            uses_surface=True,
            batch_site_counts=batch_site_counts,
        )
        if placed is None:
            if len(fragments) <= 1:
                break
            continue
        mobile_full, site_types = placed
        ads_nums = mobile_full.get_atomic_numbers()[len(core_work) :]
        ads_pos = mobile_full.get_positions()[len(core_work) :]
        if (
            (core_checker is not None and core_checker.is_too_close(ads_nums, ads_pos))
            or (
                slab_checker is not None
                and slab_checker.is_too_close(ads_nums, ads_pos)
            )
            or (
                ads_self_mask_pair is not None
                and len(ads_nums) > 1
                and mobile_self_clash_arrays(
                    ads_nums,
                    ads_pos,
                    slab.get_pbc(),
                    slab.get_cell(),
                    blmin,
                    skip_mask=ads_self_mask_pair[1],
                    tags=ads_self_mask_pair[0],
                )
            )
        ):
            continue
        combined = combine_slab_adsorbate(slab, mobile_full)
        stamp_site_metadata(combined, site_types=site_types)
        ok, err = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=config.surface_normal_axis,
            use_mic=atoms_has_periodic_cell(slab),
            connectivity_factor=connectivity_factor,
            n_core_mobile=len(core_work),
            adsorbate_fragment_lengths=effective_fragment_lengths,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
        )
        if ok:
            return combined
        logger.debug(
            "Rejected core-first deposited structure by supported-cluster check: %s",
            err,
        )
    return None


def _extract_slab_vacancy_points(slab: Atoms) -> list[np.ndarray]:
    """Return explicit vacancy Cartesian coordinates recorded on ``slab.info``."""
    raw_vacancies = slab.info.get("vacancies_cartesian_angstrom")
    if (
        isinstance(raw_vacancies, Sequence)
        and not isinstance(raw_vacancies, (str, bytes))
        and len(raw_vacancies) > 0
    ):
        return [np.asarray(pt, dtype=float) for pt in raw_vacancies]
    raw_single = slab.info.get("vacancy_cartesian_angstrom")
    if raw_single is not None:
        return [np.asarray(raw_single, dtype=float)]
    return []


def _defect_biased_slab_sites(
    slab: Atoms,
    sites: dict[SiteType, list[SurfaceSiteCandidate]],
    axis: int,
    rng: Generator,
    *,
    slab_context: _SlabDepositionContext | None,
) -> dict[SiteType, list[SurfaceSiteCandidate]] | None:
    """Filter outward slab sites to the neighborhood of a vacancy or dopant/defect atom."""
    vacancy_pts = _extract_slab_vacancy_points(slab)
    focal_point: np.ndarray | None = None
    if vacancy_pts:
        focal_point = vacancy_pts[int(rng.integers(0, len(vacancy_pts)))]
    elif (
        slab_context is not None
        and len(slab_context.defect_weights) == len(slab_context.top_idx)
        and len(slab_context.top_idx) > 0
    ):
        excess = np.maximum(0.0, slab_context.defect_weights - 1.0)
        excess_sum = float(np.sum(excess))
        if excess_sum > 1e-9:
            probs = excess / excess_sum
            pick_local = int(rng.choice(len(slab_context.top_idx), p=probs))
            focal_point = np.asarray(
                slab.get_positions()[slab_context.top_idx[pick_local]], dtype=float
            )
    if focal_point is None:
        return None

    if slab_context is not None and len(slab_context.top_radii) > 0:
        max_r_cov = float(np.max(slab_context.top_radii))
    else:
        max_r_cov = covalent_surface_layer_thickness(slab.get_chemical_symbols()) / 2.0
    radius = max(1.9, 2.5 * max_r_cov)
    radius_sq = radius * radius

    cell_arr = slab.cell.array
    pbc_arr = slab.get_pbc()
    focal_arr = focal_point.reshape(1, 3)

    filtered: dict[SiteType, list[SurfaceSiteCandidate]] = {
        "vertex": [],
        "edge": [],
        "facet": [],
    }
    for st, entries in sites.items():
        if not entries:
            continue
        anchors = np.array([c.anchor for c in entries], dtype=float)
        d_sq = in_plane_mic_distance_sq(
            anchors,
            focal_arr,
            cell=cell_arr,
            pbc=pbc_arr,
            surface_normal_axis=axis,
        )[:, 0]
        filtered[st] = [
            cand
            for cand, val in zip(entries, d_sq, strict=True)
            if float(val) <= radius_sq
        ]

    return filtered if count_site_candidates(filtered) > 0 else None


def _build_adsorbate_fragments_on_slab(
    slab: Atoms,
    fragments: list[Atoms],
    adsorbate_definition: AdsorbateDefinition,
    rng: Generator,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
    batch_site_counts: dict[str, int] | None,
    axis: int,
    max_placement_attempts: int,
    *,
    site_core: Atoms | None = None,
    precomputed_sites: dict[SiteType, list[SurfaceSiteCandidate]] | None = None,
    anchor: int | None = None,
    bond_axis: tuple[int, int] | None | _UnsetType = _BOND_AXIS_UNSET,
    defect_bias_probability: float = 0.0,
    slab_context: _SlabDepositionContext | None = None,
    max_contact_distance_a: float | None = None,
) -> Atoms | None:
    """Place molecular fragments on slab top-layer hull sites (no metal core)."""
    if not fragments:
        return None

    ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    # Whole-structure connectivity is suppressed for surface systems: a multi-layer
    # slab (e.g. graphite) is not covalently connected through the stack, so the
    # per-subgroup slab-contact rule in validate_connectivity_policy owns surface
    # connectivity instead. place_fragment_on_cluster receives uses_surface=True,
    # which makes its connectivity pre-check a no-op for the slab+adsorbate combo.
    if site_core is None:
        site_core = slab_surface_layer(slab, axis)
    if precomputed_sites is None:
        precomputed_sites = outward_slab_site_candidates(
            site_core,
            axis,
            connectivity_factor=ca.structure_connectivity_factor,
        )
    resolved_bond_axis: tuple[int, int] | None
    if anchor is None or isinstance(bond_axis, _UnsetType):
        default_anchor, default_bond_axis = resolve_fragment_anchor_and_bond_axis(
            adsorbate_definition
        )
        if anchor is None:
            anchor = default_anchor
        resolved_bond_axis = (
            default_bond_axis if isinstance(bond_axis, _UnsetType) else bond_axis
        )
    else:
        resolved_bond_axis = bond_axis

    def _slab_clash(current: Atoms) -> Atoms:
        return slab if len(current) == 0 else slab + current

    def _combine_mobile(current: Atoms, placed: Atoms) -> Atoms:
        return concatenate_inherit_cell_pbc(current, placed) if len(current) else placed

    def _try_place(
        site_pool: dict[SiteType, list[SurfaceSiteCandidate]],
        *,
        first_site_pool: dict[SiteType, list[SurfaceSiteCandidate]] | None = None,
    ) -> tuple[Atoms, list[str]] | None:
        within_structure_site_counts: dict[str, int] = {}
        mobile = Atoms()
        mobile.set_cell(slab.get_cell())
        mobile.set_pbc(slab.get_pbc())
        return place_fragments_on_core(
            site_core,
            fragments,
            rng,
            ca,
            anchor_index=anchor,
            bond_axis=resolved_bond_axis,
            site_candidates=site_pool,
            first_fragment_site_candidates=first_site_pool,
            clash_atoms_for=_slab_clash,
            initial_mobile=mobile,
            combine_mobile=_combine_mobile,
            uses_surface=True,
            within_structure_site_counts=within_structure_site_counts,
            batch_site_counts=batch_site_counts,
            max_contact_distance_a=max_contact_distance_a,
        )

    for _ in range(max_placement_attempts):
        placed_mobile: tuple[Atoms, list[str]] | None = None
        if defect_bias_probability > 0.0 and rng.random() < defect_bias_probability:
            biased_sites = _defect_biased_slab_sites(
                slab,
                precomputed_sites,
                axis,
                rng,
                slab_context=slab_context,
            )
            if biased_sites is not None:
                # Apply the defect-biased disk to the first fragment and the full
                # surface site pool to subsequent fragments so multi-fragment
                # runs do not burn their placement budget inside a 1.9 Å disk.
                placed_mobile = _try_place(
                    precomputed_sites,
                    first_site_pool=biased_sites,
                )
        if placed_mobile is None:
            placed_mobile = _try_place(precomputed_sites)
        if placed_mobile is None:
            continue
        mobile, site_types = placed_mobile
        if len(mobile) > 0:
            combined = combine_slab_adsorbate(slab, mobile)
            stamp_site_metadata(combined, site_types=site_types)
            return combined
    return None


def _jittered_in_plane_shift(
    target_pos: np.ndarray,
    axis: int,
    rng: Generator,
    cluster_radius: float,
) -> np.ndarray:
    """Return an in-plane shift centered on ``target_pos`` with small radial jitter."""
    in_plane = [i for i in range(3) if i != axis]
    offset_scale = max(float(cluster_radius) * 0.1, 0.2)
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    shift = np.zeros(3, dtype=float)
    shift[in_plane[0]] = target_pos[in_plane[0]] + offset_scale * np.cos(angle)
    shift[in_plane[1]] = target_pos[in_plane[1]] + offset_scale * np.sin(angle)
    return shift


def _in_plane_translation_near_slab_atom(
    slab: Atoms,
    axis: int,
    rng: Generator,
    cluster_radius: float,
    *,
    top_indices: Sequence[int] | None = None,
    top_weights: np.ndarray | None = None,
) -> np.ndarray:
    """In-plane translation onto a top-layer slab atom (optionally defect/dopant-weighted)."""
    cell = slab.get_cell()
    slab_positions = slab.get_positions()
    in_plane = [i for i in range(3) if i != axis]

    n_slab = len(slab)
    if n_slab == 0:
        u, v = rng.random(), rng.random()
        return np.asarray(u * cell[in_plane[0]] + v * cell[in_plane[1]], dtype=float)

    if top_indices:
        if (
            top_weights is not None
            and len(top_weights) == len(top_indices)
            and float(np.sum(top_weights)) > 0.0
        ):
            probs = top_weights / float(np.sum(top_weights))
            pick = int(rng.choice(len(top_indices), p=probs))
        else:
            pick = int(rng.integers(0, len(top_indices)))
        atom_idx = int(top_indices[pick])
    else:
        atom_idx = int(rng.integers(0, n_slab))
    return _jittered_in_plane_shift(slab_positions[atom_idx], axis, rng, cluster_radius)


def _in_plane_translation(
    slab: Atoms,
    axis: int,
    rng: Generator,
    cluster_radius: float | None = None,
    *,
    top_indices: Sequence[int] | None = None,
    top_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Random fractional shift along the two cell directions not dominated by ``axis``."""
    if top_indices or (cluster_radius is not None and cluster_radius > 0):
        return _in_plane_translation_near_slab_atom(
            slab,
            axis,
            rng,
            0.0 if cluster_radius is None else float(cluster_radius),
            top_indices=top_indices,
            top_weights=top_weights,
        )

    cell = slab.get_cell()
    in_plane = [i for i in range(3) if i != axis]
    u, v = rng.random(), rng.random()
    return np.asarray(u * cell[in_plane[0]] + v * cell[in_plane[1]], dtype=float)


def combine_slab_adsorbate(slab: Atoms, adsorbate: Atoms) -> Atoms:
    """Concatenate slab and adsorbate; adsorbate cell/pbc are replaced by slab's."""
    return concatenate_inherit_cell_pbc(slab, adsorbate)


@dataclass(frozen=True)
class _SlabDepositionContext:
    """Slab top-layer data, intrinsic defect/dopant site prior, and vdW layering info."""

    connectivity_factor: NormalizedConnectivityFactor
    top_idx: tuple[int, ...]
    top_symbols: tuple[str, ...]
    top_radii: np.ndarray
    all_radii: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    defect_weights: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    is_vdw_layered: bool = False
    vdw_interlayer_min_d: float | None = None

    def stacking_cutoff(
        self,
        slab: Atoms,
        axis: int,
        config: SurfaceSystemConfig,
        mobile_symbols: Sequence[str] | None,
    ) -> float | None:
        """Resolve species-aware vdW stacking cutoff for ``mobile_symbols`` over ``slab``."""
        return resolve_slab_stacking_cutoff(
            slab,
            surface_normal_axis=axis,
            connectivity_factor=self.connectivity_factor,
            use_mic=atoms_has_periodic_cell(slab),
            mobile_symbols=mobile_symbols,
            adsorption_height_min=config.adsorption_height_min,
            adsorption_height_max=config.adsorption_height_max,
            is_vdw_layered=self.is_vdw_layered,
            vdw_interlayer_min_d=self.vdw_interlayer_min_d,
            top_symbols=self.top_symbols,
            layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
        )


def _compute_intrinsic_top_site_weights(
    slab: Atoms,
    top_idx: Sequence[int],
    axis: int,
    cf: NormalizedConnectivityFactor,
) -> np.ndarray:
    """Weight top-layer slab atoms smoothly by under-coordination and dopant identity."""
    n_top = len(top_idx)
    if n_top == 0:
        return np.empty(0, dtype=float)
    if n_top == 1:
        return np.ones(1, dtype=float)

    symbols = slab.get_chemical_symbols()
    all_radii = np.array([get_covalent_radius(s) for s in symbols], dtype=float)
    pos = slab.get_positions()

    top_pos = pos[list(top_idx)]
    top_syms = [symbols[i] for i in top_idx]
    top_r = all_radii[list(top_idx)]

    d_xy_sq = in_plane_mic_distance_sq(
        top_pos,
        pos,
        cell=slab.cell.array,
        pbc=slab.get_pbc(),
        surface_normal_axis=axis,
    )
    dz = top_pos[:, None, axis] - pos[None, :, axis]
    d_3d = np.sqrt(d_xy_sq + dz * dz)

    thresh = bond_threshold_cross_matrix(top_r, top_syms, all_radii, symbols, cf)
    bonded = (d_3d <= thresh) & (d_3d > 1e-8)
    cn = np.sum(bonded, axis=1).astype(float)
    median_cn = float(np.median(cn))

    # Majority chemical element on top layer; only mark minority species as
    # dopants when one host element holds a strict >60% majority (preventing
    # arbitrary tie-break bias on 50/50 binaries such as h-BN, MgO, ZnO, SiC).
    counts: dict[str, int] = {}
    for s in top_syms:
        counts[s] = counts.get(s, 0) + 1
    majority_sym = max(counts, key=lambda k: counts[k])
    if counts[majority_sym] / len(top_syms) > 0.6:
        is_dopant = np.array(
            [1.0 if s != majority_sym else 0.0 for s in top_syms], dtype=float
        )
    else:
        is_dopant = np.zeros(n_top, dtype=float)
    under_coord = np.maximum(0.0, median_cn - cn)
    return 1.0 + 2.0 * under_coord + 1.5 * is_dopant


def _build_slab_deposition_context(
    slab: Atoms,
    axis: int,
    config: SurfaceSystemConfig,
    *,
    connectivity_factor: NormalizedConnectivityFactor | None = None,
) -> _SlabDepositionContext:
    """Top-layer symbols/radii, vdW layering flag, and intrinsic site weights for ``slab``."""
    slab_symbols = slab.get_chemical_symbols()
    all_radii = np.array(
        [get_covalent_radius(sym) for sym in slab_symbols], dtype=float
    )
    top_idx = (
        slab_exposed_top_layer_indices(
            slab,
            axis,
            threshold=config.layer_cluster_threshold_ang,
        )
        if slab_symbols
        else []
    )
    top_symbols = tuple(slab_symbols[i] for i in top_idx)
    top_radii = all_radii[top_idx] if top_idx else np.empty(0, dtype=float)
    cf = (
        connectivity_factor
        if connectivity_factor is not None
        else normalize_connectivity_factor(config.structure_connectivity_factor)
    )
    defect_weights = _compute_intrinsic_top_site_weights(slab, top_idx, axis, cf)
    is_vdw_layered, vdw_interlayer_min_d = _detect_vdw_layered_slab(
        slab,
        surface_normal_axis=axis,
        connectivity_factor=cf,
        use_mic=atoms_has_periodic_cell(slab),
        layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
    )
    return _SlabDepositionContext(
        connectivity_factor=cf,
        top_idx=tuple(top_idx),
        top_symbols=top_symbols,
        top_radii=top_radii,
        all_radii=all_radii,
        defect_weights=defect_weights,
        is_vdw_layered=is_vdw_layered,
        vdw_interlayer_min_d=vdw_interlayer_min_d,
    )


def _ray_cast_drop_interval(
    base_positions: np.ndarray,
    cluster_symbols: list[str],
    cluster_radii: np.ndarray,
    slab: Atoms,
    slab_top: float,
    axis: int,
    slab_context: _SlabDepositionContext,
    *,
    stacking_cutoff_a: float | None = None,
    height_min: float | None = None,
    height_max: float | None = None,
) -> tuple[float, float]:
    """Exact 3D vertical ray-sphere interval ``[dz_floor, dz_ceil]`` above ``slab_top``.

    ``base_positions`` is shifted so ``min(base_positions[:, axis]) == slab_top``.
    Any vertical offset ``dz in [dz_floor, dz_ceil]`` yields ``min(placed[:, axis])
    == slab_top + dz`` with guaranteed 3D non-clashing clearance against all slab
    atoms and guaranteed covalent (or vdW stacking when ``stacking_cutoff_a`` is
    set) contact with at least one top-layer slab atom (whenever ``dz_floor <= dz_ceil``).
    Optional ``height_min`` / ``height_max`` bounds are expressed relative to the
    local support height ``z_min_floor`` so lower terraces on stepped slabs remain
    reachable.
    """
    top_idx = list(slab_context.top_idx)
    if not top_idx:
        return 0.0, -1.0

    slab_pos = slab.get_positions()
    c_min = float(np.min(base_positions[:, axis]))
    z0 = base_positions[:, axis] - c_min + float(slab_top)  # (M,)
    d_xy_sq = in_plane_mic_distance_sq(
        base_positions,
        slab_pos,
        cell=slab.cell.array,
        pbc=slab.get_pbc(),
        surface_normal_axis=axis,
    )

    all_r = (
        slab_context.all_radii
        if len(slab_context.all_radii) == len(slab_pos)
        else np.array(
            [get_covalent_radius(s) for s in slab.get_chemical_symbols()], dtype=float
        )
    )
    d_min_mat = (cluster_radii[:, None] + all_r[None, :]) * BLMIN_RATIO_DEFAULT
    d_min_sq = d_min_mat * d_min_mat
    hit_clash = d_xy_sq < d_min_sq

    stack_cut = (
        float(stacking_cutoff_a)
        if stacking_cutoff_a is not None and float(stacking_cutoff_a) > 0.0
        else None
    )

    d_xy_top_sq = d_xy_sq[:, top_idx]
    nearest_k = np.argmin(d_xy_top_sq, axis=1)
    local_z = slab_pos[top_idx, axis][nearest_k]
    z_min_floor = float(np.max(local_z - z0))

    if bool(np.any(hit_clash)):
        z_diff = slab_pos[None, :, axis] - z0[:, None]
        lift = z_diff[hit_clash] + np.sqrt(
            np.maximum(0.0, d_min_sq[hit_clash] - d_xy_sq[hit_clash])
        )
        dz_floor = max(z_min_floor, float(np.max(lift)))
    else:
        dz_floor = z_min_floor

    d_bond_top = bond_threshold_cross_matrix(
        cluster_radii,
        cluster_symbols,
        slab_context.top_radii,
        slab_context.top_symbols,
        slab_context.connectivity_factor,
    )
    if stack_cut is not None:
        d_bond_top = np.maximum(d_bond_top, stack_cut)
    d_bond_sq = d_bond_top * d_bond_top
    hit_bond = d_xy_top_sq <= d_bond_sq
    if bool(np.any(hit_bond)):
        z_top_diff = slab_pos[top_idx, axis][None, :] - z0[:, None]
        reach = z_top_diff[hit_bond] + np.sqrt(
            np.maximum(0.0, d_bond_sq[hit_bond] - d_xy_top_sq[hit_bond])
        )
        dz_ceil = float(np.max(reach))
    else:
        # No cluster atom is horizontally within bond/stacking reach of any
        # top-layer slab atom: return an empty interval to skip futile clash work.
        dz_ceil = dz_floor - 1.0

    if height_min is not None:
        dz_floor = max(dz_floor, z_min_floor + float(height_min))
    if height_max is not None:
        dz_ceil = min(dz_ceil, z_min_floor + float(height_max))
    return dz_floor, dz_ceil


def _try_place_cluster_above_slab(
    cluster_positions: np.ndarray,
    slab: Atoms,
    slab_top: float,
    axis: int,
    rng: Generator,
    config: SurfaceSystemConfig,
    cluster_atomic_numbers: np.ndarray | None = None,
    *,
    slab_context: _SlabDepositionContext | None = None,
    stacking_cutoff_a: float | None | _UnsetType = _STACKING_CUTOFF_UNSET,
) -> np.ndarray | None:
    """Rotate/translate centered cluster positions, or ``None`` if height window is empty."""
    if len(cluster_positions) == 0:
        raise SCGOValidationError(
            "Cannot estimate deposition height: cluster has no positions"
        )
    if cluster_atomic_numbers is None or len(cluster_atomic_numbers) == 0:
        raise SCGOValidationError(
            "Cannot estimate deposition height: cluster has no atomic numbers"
        )
    rotation = random_rotation_matrix(rng)
    rotated_positions = cluster_positions @ rotation.T
    cluster_radius = float(np.max(np.linalg.norm(rotated_positions, axis=1)))

    if slab_context is None:
        slab_context = _build_slab_deposition_context(slab, axis, config)
    if not slab_context.top_symbols:
        raise SCGOValidationError(
            "Cannot estimate deposition height: slab has no atoms"
        )

    vacancy_pool = _extract_slab_vacancy_points(slab)
    if (
        config.defect_bias_probability > 0.0
        and vacancy_pool
        and rng.random() < config.defect_bias_probability
    ):
        defect_pos = (
            vacancy_pool[int(rng.integers(0, len(vacancy_pool)))]
            if len(vacancy_pool) > 1
            else vacancy_pool[0]
        )
        translated_positions = rotated_positions + _jittered_in_plane_shift(
            defect_pos, axis, rng, cluster_radius
        )
    else:
        use_intrinsic_bias = (
            config.defect_bias_probability > 0.0
            and not vacancy_pool
            and rng.random() < config.defect_bias_probability
        )
        translated_positions = rotated_positions + _in_plane_translation(
            slab,
            axis,
            rng,
            cluster_radius,
            top_indices=slab_context.top_idx,
            top_weights=(slab_context.defect_weights if use_intrinsic_bias else None),
        )

    cluster_symbols: list[str] = []
    for z_val in cluster_atomic_numbers:
        zi = int(z_val)
        if zi <= 0 or zi >= len(chemical_symbols):
            raise SCGOValidationError(
                f"Cannot estimate deposition height: unknown atomic number {zi}"
            )
        cluster_symbols.append(chemical_symbols[zi])
    cluster_radii = np.array(
        [get_covalent_radius(s) for s in cluster_symbols], dtype=float
    )

    eff_stacking_cutoff = (
        slab_context.stacking_cutoff(slab, axis, config, cluster_symbols)
        if isinstance(stacking_cutoff_a, _UnsetType)
        else stacking_cutoff_a
    )
    h_min, h_max = _ray_cast_drop_interval(
        translated_positions,
        cluster_symbols,
        cluster_radii,
        slab,
        slab_top,
        axis,
        slab_context,
        stacking_cutoff_a=eff_stacking_cutoff,
        height_min=config.adsorption_height_min,
        height_max=config.adsorption_height_max,
    )
    if h_max < h_min:
        return None

    cluster_min = float(np.min(translated_positions[:, axis]))
    effective_height = float(rng.uniform(h_min, h_max)) if h_max > h_min else h_min

    translated_positions[:, axis] += slab_top + effective_height - cluster_min
    return translated_positions


def _resolve_deposition_ca_and_cf(
    config: SurfaceSystemConfig,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None,
) -> tuple[ClusterAdsorbateConfig, NormalizedConnectivityFactor]:
    """Resolve effective CA config and connectivity factor for surface deposition."""
    ca_supplied = cluster_adsorbate_config is not None
    resolved_ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    connectivity_factor = resolve_connectivity_factor(
        None if ca_supplied else config.structure_connectivity_factor,
        cluster_adsorbate_config=resolved_ca if ca_supplied else None,
        surface_config=config,
    )
    if not ca_supplied:
        resolved_ca = replace(
            resolved_ca, structure_connectivity_factor=connectivity_factor
        )
    return resolved_ca, connectivity_factor


def _apply_surface_heights_to_ca(
    ca: ClusterAdsorbateConfig, config: SurfaceSystemConfig
) -> ClusterAdsorbateConfig:
    """Forward surface config heights to ``ca`` where ``ca`` left them unset."""
    eff_min = (
        ca.height_min if ca.height_min is not None else config.adsorption_height_min
    )
    eff_max = (
        ca.height_max if ca.height_max is not None else config.adsorption_height_max
    )
    if eff_min is not None and eff_max is not None and eff_max < eff_min:
        raise SCGOValidationError(
            "Empty deposition height window: resolved height_min "
            f"({eff_min}) exceeds height_max ({eff_max})."
        )
    if eff_min == ca.height_min and eff_max == ca.height_max:
        return ca
    return replace(ca, height_min=eff_min, height_max=eff_max)


def _deposit_cluster_with_pose_trials(
    seed_symbols: Sequence[str],
    slab: Atoms,
    slab_top: float,
    blmin: dict,
    rng: Generator,
    config: SurfaceSystemConfig,
    slab_context: _SlabDepositionContext,
    connectivity_factor: NormalizedConnectivityFactor,
    *,
    previous_search_glob: str,
    plan: BatchInitPlan | None,
    allocation: tuple[str, int | None] | None,
    emit_diagnostics: bool,
    verbosity: int,
    target_point_group: str | None,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    slab_stacking_cutoff_a: float | None = None,
    on_core_accepted: Callable[[Atoms], Atoms | None] | None = None,
) -> Atoms | None:
    """Deposit a gas-phase cluster seed onto ``slab`` via analytical 3D ray-cast poses.

    Redraws a fresh gas seed every ``_POSE_TRIALS_PER_GAS_SEED`` failed attempts
    (up to ``_MAX_GAS_SEED_DRAWS``). When ``on_core_accepted`` is provided,
    invokes it on each validated deposited core (e.g. to attach adsorbates);
    otherwise returns the validated bare slab+cluster structure directly.
    """
    n_slab = len(slab)
    axis = config.surface_normal_axis
    seed_symbol_list = [str(s) for s in seed_symbols]
    base_alloc_idx = 0
    if plan is not None and allocation is not None:
        try:
            base_alloc_idx = plan.allocations.index(allocation)
        except ValueError:
            base_alloc_idx = 0

    def _draw_seed(*, emit: bool, draw_offset: int) -> tuple[np.ndarray, np.ndarray]:
        draw_alloc = (
            plan.allocation_for(base_alloc_idx + draw_offset)
            if (plan is not None and draw_offset > 0)
            else allocation
        )
        seed_atoms = create_initial_cluster(
            seed_symbol_list,
            vacuum=config.cluster_init_vacuum,
            rng=rng,
            previous_search_glob=previous_search_glob,
            mode=config.init_mode,
            plan=plan,
            allocation=draw_alloc,
            emit_diagnostics=emit,
            verbosity=verbosity,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
        )
        seed_atoms = reorder_cluster_to_composition(seed_atoms, seed_symbol_list)
        nums = seed_atoms.get_atomic_numbers()
        centered = seed_atoms.get_positions().copy()
        centered -= np.mean(centered, axis=0)
        return nums, centered

    atomic_numbers, cluster_positions = _draw_seed(emit=emit_diagnostics, draw_offset=0)
    seed_draws = 1
    slab_checker = (
        _get_cached_slab_clash_checker(slab, blmin)
        if (blmin and len(slab) > 0)
        else None
    )
    slab_cell = slab.get_cell()
    slab_pbc = slab.get_pbc()

    for attempt in range(config.max_placement_attempts):
        if (
            attempt > 0
            and attempt % _POSE_TRIALS_PER_GAS_SEED == 0
            and seed_draws < _MAX_GAS_SEED_DRAWS
        ):
            atomic_numbers, cluster_positions = _draw_seed(
                emit=False, draw_offset=seed_draws
            )
            seed_draws += 1
        deposited_positions = _try_place_cluster_above_slab(
            cluster_positions=cluster_positions.copy(),
            slab=slab,
            slab_top=slab_top,
            axis=axis,
            rng=rng,
            config=config,
            cluster_atomic_numbers=atomic_numbers,
            slab_context=slab_context,
            stacking_cutoff_a=slab_stacking_cutoff_a,
        )
        if deposited_positions is None:
            continue
        if blmin and mobile_self_clash_arrays(
            atomic_numbers, deposited_positions, slab_pbc, slab_cell, blmin
        ):
            continue
        if slab_checker is not None and slab_checker.is_too_close(
            atomic_numbers, deposited_positions
        ):
            continue
        deposited_cluster = Atoms(
            numbers=atomic_numbers,
            positions=deposited_positions,
            cell=slab_cell,
            pbc=slab_pbc,
        )

        combined = combine_slab_adsorbate(slab, deposited_cluster)
        ok, err = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=config.surface_normal_axis,
            use_mic=atoms_has_periodic_cell(slab),
            connectivity_factor=connectivity_factor,
            n_core_mobile=None,
            adsorbate_fragment_lengths=None,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
        )
        if not ok:
            logger.debug(
                "Rejected deposited structure by supported-cluster check: %s", err
            )
            continue
        if on_core_accepted is None:
            return combined
        placed_combined = on_core_accepted(deposited_cluster)
        if placed_combined is not None:
            return placed_combined

    logger.debug(
        "Exhausted max_placement_attempts=%s in create_deposited_cluster",
        config.max_placement_attempts,
    )
    return None


def create_deposited_cluster(
    composition: Sequence[str],
    slab: Atoms,
    blmin: dict,
    rng: Generator,
    config: SurfaceSystemConfig,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    adsorbate_definition: AdsorbateDefinition | None = None,
    adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    batch_site_counts: dict[str, int] | None = None,
    *,
    plan: BatchInitPlan | None = None,
    allocation: tuple[str, int | None] | None = None,
    slab_context: _SlabDepositionContext | None = None,
    emit_diagnostics: bool = True,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_deposited_core: Atoms | None = None,
    _record_site_counts: bool = True,
) -> Atoms | None:
    """One adsorbate+slab structure, or None if placement fails.

    For non-adsorbate runs: build one gas-phase cluster for ``composition``, then
    place above slab. For adsorbate runs with core symbols: build hierarchical
    core+fragment first. For adsorbate runs without core symbols: place the
    fragments directly on slab surface sites.

    Args:
        plan: Pre-computed :class:`~scgo.initialization.BatchInitPlan` (discovery + allocation) so the
            noisy DB scan runs once per batch instead of once per candidate.
        allocation: Override the ``(strategy, template_index)`` allocation for
            this single cluster (used with ``plan`` to preserve diversity).
        emit_diagnostics: When ``False``, suppress the per-call diagnostic
            summary (the batch owner emits the aggregate summary).
        verbosity: Verbosity for initialization diagnostic summaries (0-3).

    Raises:
        SCGOValidationError: If ``adsorbate_definition`` is given without
            ``adsorbate_fragment_template``.
    """
    # Before defaults fill in: surface connectivity wins unless the caller passed CA.
    cluster_adsorbate_config, connectivity_factor = _resolve_deposition_ca_and_cf(
        config, cluster_adsorbate_config
    )
    axis = config.surface_normal_axis
    slab_top = slab_surface_extreme(slab, axis, upper=True)

    adsorbate_definition = as_adsorbate_definition(adsorbate_definition)

    if slab_context is None:
        slab_context = _build_slab_deposition_context(
            slab, axis, config, connectivity_factor=connectivity_factor
        )

    # Hoist invariant adsorbate / slab-site setup outside the retry loop.
    core_symbols: list[str] = []
    effective_fragment_lengths: list[int] | None = None
    empty_core_fragments: list[Atoms] | None = None
    empty_core_site_core: Atoms | None = None
    empty_core_sites: dict[SiteType, list[SurfaceSiteCandidate]] | None = None
    empty_core_anchor: int | None = None
    empty_core_bond_axis: tuple[int, int] | None = None
    empty_core_ca = cluster_adsorbate_config
    core_ads_fragments: list[Atoms] | None = None
    core_ads_anchor: int = 0
    core_ads_bond_axis: tuple[int, int] | None = None
    if adsorbate_definition is not None:
        if adsorbate_fragment_template is None:
            raise SCGOValidationError(
                "create_deposited_cluster requires adsorbate_fragment_template "
                "for hierarchical adsorbate initialization."
            )
        core_symbols = [str(s) for s in adsorbate_definition.core_symbols]
        effective_fragment_lengths = list(
            adsorbate_definition.effective_fragment_lengths
        )
        if len(core_symbols) == 0:
            empty_core_fragments = resolve_adsorbate_fragments(
                adsorbate_fragment_template,
                adsorbate_definition,
                context="create_deposited_cluster",
            )
            empty_core_site_core = slab_surface_layer(
                slab,
                axis,
                layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
            )
            empty_core_sites = outward_slab_site_candidates(
                empty_core_site_core,
                axis,
                connectivity_factor=connectivity_factor,
            )
            empty_core_anchor, empty_core_bond_axis = (
                resolve_fragment_anchor_and_bond_axis(adsorbate_definition)
            )
            empty_core_ca = _apply_surface_heights_to_ca(
                cluster_adsorbate_config, config
            )
        else:
            core_ads_fragments = resolve_adsorbate_fragments(
                adsorbate_fragment_template,
                adsorbate_definition,
                context="create_deposited_cluster",
            )
            core_ads_anchor, core_ads_bond_axis = resolve_fragment_anchor_and_bond_axis(
                adsorbate_definition
            )

    n_slab = len(slab)
    if fixed_deposited_core is not None:
        if (
            adsorbate_definition is None
            or not core_symbols
            or core_ads_fragments is None
        ):
            raise SCGOValidationError(
                "fixed_deposited_core requires an adsorbate_definition with non-empty core_symbols."
            )
        if list(fixed_deposited_core.get_chemical_symbols()) != core_symbols:
            raise SCGOValidationError(
                f"fixed_deposited_core symbols {fixed_deposited_core.get_chemical_symbols()} "
                f"do not match core_symbols {core_symbols}."
            )
        core_stacking_cutoff = slab_context.stacking_cutoff(
            slab, axis, config, core_symbols
        )
        core_in_cell = copy_atoms(fixed_deposited_core)
        core_in_cell.set_cell(slab.get_cell())
        core_in_cell.set_pbc(slab.get_pbc())
        placed_fixed = _place_adsorbates_on_deposited_core(
            core_in_cell,
            slab,
            core_ads_fragments,
            core_ads_anchor,
            core_ads_bond_axis,
            blmin,
            rng,
            config,
            cluster_adsorbate_config,
            connectivity_factor,
            effective_fragment_lengths,
            batch_site_counts,
            max_attempts=config.max_placement_attempts,
            slab_stacking_cutoff_a=core_stacking_cutoff,
        )
        if placed_fixed is not None and _record_site_counts:
            record_atoms_site_types(batch_site_counts, placed_fixed)
        return placed_fixed

    # Deposit-core-first for surface_cluster_adsorbate: build bare metal core,
    # land it onto the slab via analytical 3D ray-cast, then place fragments onto
    # the exposed outward sites of (slab + deposited_core).
    if adsorbate_definition is not None and len(core_symbols) > 0:
        if core_ads_fragments is None:
            raise SCGOValidationError(
                "create_deposited_cluster failed to resolve adsorbate fragments."
            )
        core_stacking_cutoff = slab_context.stacking_cutoff(
            slab, axis, config, core_symbols
        )
        fragments_for_core = core_ads_fragments

        def _attach_adsorbates(core_in_cell: Atoms) -> Atoms | None:
            return _place_adsorbates_on_deposited_core(
                core_in_cell,
                slab,
                fragments_for_core,
                core_ads_anchor,
                core_ads_bond_axis,
                blmin,
                rng,
                config,
                cluster_adsorbate_config,
                connectivity_factor,
                effective_fragment_lengths,
                batch_site_counts,
                max_attempts=1,
                slab_stacking_cutoff_a=core_stacking_cutoff,
            )

        placed_core_ads = _deposit_cluster_with_pose_trials(
            core_symbols,
            slab,
            slab_top,
            blmin,
            rng,
            config,
            slab_context,
            connectivity_factor,
            previous_search_glob=previous_search_glob,
            plan=plan,
            allocation=allocation,
            emit_diagnostics=emit_diagnostics,
            verbosity=verbosity,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            slab_stacking_cutoff_a=core_stacking_cutoff,
            on_core_accepted=_attach_adsorbates,
        )
        if placed_core_ads is not None and _record_site_counts:
            record_atoms_site_types(batch_site_counts, placed_core_ads)
        return placed_core_ads

    # Adsorbate-only on invariant slab sites (no metal core).
    if adsorbate_definition is not None:
        if empty_core_fragments is None:
            raise SCGOValidationError(
                "create_deposited_cluster failed to resolve adsorbate-only fragments."
            )
        ads_stacking_cutoff = slab_context.stacking_cutoff(
            slab, axis, config, list(adsorbate_definition.adsorbate_symbols)
        )
        ads_only_trials = min(max(1, int(config.max_placement_attempts)), 64)
        slab_checker_ads = (
            _get_cached_slab_clash_checker(slab, blmin)
            if (blmin and len(slab) > 0)
            else None
        )
        ads_self_mask_pair = (
            _fragment_self_clash_tags_and_mask(
                empty_core_fragments, effective_fragment_lengths
            )
            if blmin
            else None
        )
        for _ in range(ads_only_trials):
            combined = _build_adsorbate_fragments_on_slab(
                slab,
                empty_core_fragments,
                adsorbate_definition,
                rng,
                empty_core_ca,
                batch_site_counts,
                axis,
                max_placement_attempts=1,
                site_core=empty_core_site_core,
                precomputed_sites=empty_core_sites,
                anchor=empty_core_anchor,
                bond_axis=empty_core_bond_axis,
                defect_bias_probability=config.defect_bias_probability,
                slab_context=slab_context,
                max_contact_distance_a=ads_stacking_cutoff,
            )
            if combined is None:
                if len(empty_core_fragments) <= 1:
                    break
                continue
            mob_nums = combined.get_atomic_numbers()[n_slab:]
            mob_pos = combined.get_positions()[n_slab:]
            if (
                ads_self_mask_pair is not None
                and len(mob_nums) > 1
                and mobile_self_clash_arrays(
                    mob_nums,
                    mob_pos,
                    slab.get_pbc(),
                    slab.get_cell(),
                    blmin,
                    skip_mask=ads_self_mask_pair[1],
                    tags=ads_self_mask_pair[0],
                )
            ):
                continue
            if slab_checker_ads is not None and slab_checker_ads.is_too_close(
                mob_nums, mob_pos
            ):
                continue
            ok, err = validate_supported_cluster_deposit(
                combined,
                n_slab,
                surface_normal_axis=config.surface_normal_axis,
                use_mic=atoms_has_periodic_cell(slab),
                connectivity_factor=connectivity_factor,
                n_core_mobile=0,
                adsorbate_fragment_lengths=effective_fragment_lengths,
                validation=StructureValidationPolicy(
                    allow_cluster_fragmentation=True,
                    allow_adsorbate_surface_detachment=True,
                ),
                slab_stacking_cutoff_a=ads_stacking_cutoff,
                layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
            )
            if not ok:
                logger.debug(
                    "Rejected adsorbate-only deposit by supported-cluster check: %s",
                    err,
                )
                continue
            if _record_site_counts:
                record_atoms_site_types(batch_site_counts, combined)
            return combined
        return None

    # Bare surface_cluster (no adsorbate_definition): build gas cluster and
    # sample poses via analytical 3D ray-cast drop-to-contact.
    bare_stacking_cutoff = slab_context.stacking_cutoff(
        slab, axis, config, list(composition)
    )
    return _deposit_cluster_with_pose_trials(
        composition,
        slab,
        slab_top,
        blmin,
        rng,
        config,
        slab_context,
        connectivity_factor,
        previous_search_glob=previous_search_glob,
        plan=plan,
        allocation=allocation,
        emit_diagnostics=emit_diagnostics,
        verbosity=verbosity,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        slab_stacking_cutoff_a=bare_stacking_cutoff,
    )


def _plan_deposition_batch(
    composition: Sequence[str],
    n_structures: int,
    rng: Generator,
    config: SurfaceSystemConfig,
    *,
    previous_search_glob: str,
    adsorbate_definition: AdsorbateDefinition | None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    verbosity: int = 1,
) -> BatchInitPlan | None:
    """Resolve the one-per-batch initialization plan for the deposited cores.

    Returns ``None`` when there is no metal core to build (adsorbate-only
    deposition places fragments straight onto slab sites, so no previous-search
    discovery or strategy allocation is involved).
    """
    if adsorbate_definition is not None:
        core_symbols = [str(s) for s in adsorbate_definition.core_symbols]
        if not core_symbols:
            return None
        plan_composition: list[str] = core_symbols
    elif composition:
        plan_composition = [str(s) for s in composition]
    else:
        return None

    return plan_batch_initialization(
        plan_composition,
        n_structures,
        rng,
        vacuum=config.cluster_init_vacuum,
        previous_search_glob=previous_search_glob,
        mode=config.init_mode,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        verbosity=verbosity,
    )


def _run_indexed_tasks[T, R](
    items: Sequence[T],
    worker: Callable[[int, T], R],
    *,
    n_jobs: int,
    failure_context: str,
) -> list[R]:
    """Run ``worker(idx, item)`` over ``items`` sequentially or in a thread pool."""
    if not items:
        return []
    if n_jobs == 1:
        return [worker(idx, item) for idx, item in enumerate(items)]

    workers = resolve_n_jobs_for_tasks(n_jobs, len(items))
    ordered_results: list[R | None] = [None] * len(items)
    failures: dict[int, str] = {}
    first_failure: BaseException | None = None
    first_user_error: SCGOValidationError | SCGOConfigurationError | None = None
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="scgo_deposit"
    ) as ex:
        futures = {ex.submit(worker, idx, item): idx for idx, item in enumerate(items)}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                ordered_results[idx] = future.result()
            except Exception as exc:
                failures[idx] = f"{type(exc).__name__}: {exc}"
                if first_failure is None:
                    first_failure = exc
                if first_user_error is None and isinstance(
                    exc, (SCGOValidationError, SCGOConfigurationError)
                ):
                    first_user_error = exc
    if failures:
        if first_user_error is not None:
            raise first_user_error
        raise SCGORuntimeError(
            f"Failed to {failure_context} ({len(failures)} slot(s), "
            f"indexes {sorted(failures.keys())}): {failures}"
        ) from first_failure
    return cast(list[R], ordered_results)


def create_deposited_cluster_batch(
    composition: Sequence[str],
    slab: Atoms,
    blmin: dict,
    n_structures: int,
    rng: Generator,
    config: SurfaceSystemConfig,
    *,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    n_jobs: int | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    adsorbate_fragment_template: AdsorbateFragmentInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    batch_site_counts: dict[str, int] | None = None,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_deposited_core: Atoms | None = None,
    sites_per_core: int = 1,
) -> list[Atoms]:
    """Generate multiple deposited structures (sequential or threaded).

    Discovery (the previous-search DB scan) and strategy allocation run exactly
    once for the whole batch via a shared :class:`~scgo.initialization.BatchInitPlan`; each produced
    structure uses its own planned allocation so strategy diversity is
    preserved. Per-candidate initialization diagnostics are suppressed and this
    function emits the single aggregate summary.

    Args:
        n_jobs: Parallelism for structure generation; ``None`` uses the project
            default (single worker). ``1`` keeps the deterministic
            sequential path; opt in with -1/-2 for parallelism.
        verbosity: Verbosity for the aggregate initialization summary (0-3).

    Raises:
        SCGORuntimeError: If fewer than ``n_structures`` structures can be built.
    """
    if n_structures <= 0:
        return []

    adsorbate_definition = as_adsorbate_definition(adsorbate_definition)

    n_jobs = resolve_n_jobs(n_jobs)
    reset_init_diagnostics()
    _resolved_ca, connectivity_factor = _resolve_deposition_ca_and_cf(
        config, cluster_adsorbate_config
    )
    shared_slab_context = _build_slab_deposition_context(
        slab,
        config.surface_normal_axis,
        config,
        connectivity_factor=connectivity_factor,
    )

    def _emit_batch_summary() -> None:
        site_summary = (
            format_count_summary(batch_site_counts) if batch_site_counts else ""
        )
        emit_init_diagnostics(
            n_structures,
            verbosity=verbosity,
            extra=f"site types {site_summary}" if site_summary else "",
        )

    def _generate_unseeded_batch(
        batch_comp: Sequence[str],
        batch_n: int,
        batch_plan: BatchInitPlan | None,
        *,
        batch_ads_def: AdsorbateDefinition | None,
        batch_ads_tmpl: AdsorbateFragmentInput | None,
        batch_ca_cfg: ClusterAdsorbateConfig | None,
        site_counts_target: dict[str, int] | None,
        batch_verbosity: int,
    ) -> list[Atoms]:
        per_slot_limit = _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE
        slot_rngs = [create_child_rng(rng) for _ in range(batch_n)]
        # Parallel workers read an immutable snapshot so results never race or
        # depend on thread scheduling order; sequential slots update live.
        worker_site_counts = (
            dict(site_counts_target)
            if (n_jobs > 1 and site_counts_target is not None)
            else site_counts_target
        )

        def _build_slot(idx: int, slot_rng: Generator) -> Atoms | None:
            for retry_offset in range(per_slot_limit):
                child_rng = create_child_rng(slot_rng)
                allocation = (
                    batch_plan.allocation_for(idx + retry_offset)
                    if batch_plan is not None
                    else None
                )
                struct = create_deposited_cluster(
                    batch_comp,
                    slab,
                    blmin,
                    child_rng,
                    config,
                    previous_search_glob=previous_search_glob,
                    adsorbate_definition=batch_ads_def,
                    adsorbate_fragment_template=batch_ads_tmpl,
                    cluster_adsorbate_config=batch_ca_cfg,
                    batch_site_counts=worker_site_counts,
                    plan=batch_plan,
                    allocation=allocation,
                    slab_context=shared_slab_context,
                    emit_diagnostics=False,
                    verbosity=batch_verbosity,
                    target_point_group=target_point_group,
                    symmetry_tol=symmetry_tol,
                    symmetry_rmsd_max=symmetry_rmsd_max,
                    _record_site_counts=(n_jobs == 1),
                )
                if struct is not None:
                    return struct
            return None

        ordered_results = _run_indexed_tasks(
            slot_rngs,
            _build_slot,
            n_jobs=n_jobs,
            failure_context="generate deposited structure(s)",
        )
        if n_jobs > 1 and site_counts_target is not None:
            for item in ordered_results:
                if item is not None:
                    record_atoms_site_types(site_counts_target, item)

        completed_count = sum(1 for item in ordered_results if item is not None)
        if completed_count < batch_n:
            raise SCGORuntimeError(
                f"Could only generate {completed_count} of {batch_n} deposited structures; "
                "try widening height range or increasing max_placement_attempts."
            )
        return cast(list[Atoms], ordered_results)

    sites_k = max(1, int(sites_per_core))
    use_multi_site = (
        fixed_deposited_core is None
        and sites_k > 1
        and adsorbate_definition is not None
        and len(adsorbate_definition.core_symbols) > 0
    )

    def _generate_seeded_batch() -> list[Atoms]:
        n_slab_len = len(slab)
        core_syms: list[str] = []
        core_plan: BatchInitPlan | None = None
        if fixed_deposited_core is not None:
            deposited_cores = [
                copy_atoms(fixed_deposited_core) for _ in range(n_structures)
            ]
            max_extra_cores = 0
        else:
            if adsorbate_definition is None:
                raise SCGOValidationError(
                    "multi-site deposited batch requires an adsorbate_definition."
                )
            core_syms = [str(s) for s in adsorbate_definition.core_symbols]
            n_unique_cores = max(1, (n_structures + sites_k - 1) // sites_k)
            core_plan = _plan_deposition_batch(
                core_syms,
                n_unique_cores,
                rng,
                config,
                previous_search_glob=previous_search_glob,
                adsorbate_definition=None,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                verbosity=verbosity,
            )
            bare_deposits = _generate_unseeded_batch(
                core_syms,
                n_unique_cores,
                core_plan,
                batch_ads_def=None,
                batch_ads_tmpl=None,
                batch_ca_cfg=None,
                site_counts_target=None,
                batch_verbosity=0,
            )
            deposited_cores = [
                copy_atoms(b[n_slab_len:])
                for b in bare_deposits
                for _ in range(sites_k)
            ][:n_structures]
            max_extra_cores = max(4, min(32, n_structures * 2))

        common_kw: dict[str, Any] = {
            "previous_search_glob": previous_search_glob,
            "adsorbate_definition": adsorbate_definition,
            "adsorbate_fragment_template": adsorbate_fragment_template,
            "cluster_adsorbate_config": cluster_adsorbate_config,
            "slab_context": shared_slab_context,
            "emit_diagnostics": False,
            "verbosity": verbosity,
            "target_point_group": target_point_group,
            "symmetry_tol": symmetry_tol,
            "symmetry_rmsd_max": symmetry_rmsd_max,
        }
        retry_cap = _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE * (
            1 if fixed_deposited_core is not None else 2
        )

        def _try_place(
            base_core: Atoms,
            local_rng: Generator,
            sc_arg: dict[str, int] | None,
            *,
            record_counts: bool,
        ) -> Atoms | None:
            for _ in range(retry_cap):
                placed = create_deposited_cluster(
                    composition,
                    slab,
                    blmin,
                    create_child_rng(local_rng),
                    config,
                    fixed_deposited_core=base_core,
                    batch_site_counts=sc_arg,
                    _record_site_counts=record_counts,
                    **common_kw,
                )
                if placed is not None:
                    return placed
            return None

        extra_cores_used = 0

        def _retry_fresh_core() -> Atoms | None:
            nonlocal extra_cores_used
            while extra_cores_used < max_extra_cores:
                base_extra = extra_cores_used
                extra_cores_used += 1
                fresh_bare: Atoms | None = None
                for off in range(_MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE):
                    alloc = (
                        core_plan.allocation_for(base_extra + off)
                        if core_plan is not None
                        else None
                    )
                    fresh_bare = create_deposited_cluster(
                        core_syms,
                        slab,
                        blmin,
                        create_child_rng(rng),
                        config,
                        previous_search_glob=previous_search_glob,
                        adsorbate_definition=None,
                        plan=core_plan,
                        allocation=alloc,
                        slab_context=shared_slab_context,
                        emit_diagnostics=False,
                        verbosity=0,
                        target_point_group=target_point_group,
                        symmetry_tol=symmetry_tol,
                        symmetry_rmsd_max=symmetry_rmsd_max,
                    )
                    if fresh_bare is not None:
                        break
                if fresh_bare is not None:
                    placed = _try_place(
                        copy_atoms(fresh_bare[n_slab_len:]),
                        rng,
                        batch_site_counts,
                        record_counts=True,
                    )
                    if placed is not None:
                        return placed
            return None

        worker_sc = (
            dict(batch_site_counts)
            if (n_jobs > 1 and batch_site_counts is not None)
            else batch_site_counts
        )

        def _place_slot(_idx: int, item: tuple[Atoms, Generator]) -> Atoms | None:
            return _try_place(item[0], item[1], worker_sc, record_counts=(n_jobs == 1))

        results = _run_indexed_tasks(
            [(core, create_child_rng(rng)) for core in deposited_cores],
            _place_slot,
            n_jobs=n_jobs,
            failure_context="generate deposited structure(s) on seeded core(s)",
        )
        if n_jobs > 1 and batch_site_counts is not None:
            for item in results:
                record_atoms_site_types(batch_site_counts, item)
        if fixed_deposited_core is None:
            for idx, item in enumerate(results):
                if item is None:
                    results[idx] = _retry_fresh_core()
        missing = sum(1 for item in results if item is None)
        if missing > 0:
            raise SCGORuntimeError(
                f"Could only generate {n_structures - missing} of {n_structures} "
                "deposited structures on seeded core(s)."
            )
        return cast(list[Atoms], results)

    if fixed_deposited_core is not None or use_multi_site:
        final_seeded = _generate_seeded_batch()
        _emit_batch_summary()
        return final_seeded

    plan = _plan_deposition_batch(
        composition,
        n_structures,
        rng,
        config,
        previous_search_glob=previous_search_glob,
        adsorbate_definition=adsorbate_definition,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
        verbosity=verbosity,
    )
    final_results = _generate_unseeded_batch(
        composition,
        n_structures,
        plan,
        batch_ads_def=adsorbate_definition,
        batch_ads_tmpl=adsorbate_fragment_template,
        batch_ca_cfg=cluster_adsorbate_config,
        site_counts_target=batch_site_counts,
        batch_verbosity=verbosity,
    )
    _emit_batch_summary()
    return final_results
