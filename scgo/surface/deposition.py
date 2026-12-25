"""Place gas-phase cluster seeds onto a slab for global optimization setup."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers as _symbol_to_z
from ase.data import chemical_symbols

from scgo.ase_ga_patches._slab_clash import (
    build_same_moiety_mask,
    mobile_self_clash_arrays,
)
from scgo.ase_ga_patches.mutations._geometry import _get_cached_slab_clash_checker
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import resolve_fragment_anchor_and_bond_axis
from scgo.cluster_adsorbate.hierarchical import run_core_seeded_fragment_batch
from scgo.cluster_adsorbate.placement import place_fragments_on_core
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    count_site_candidates,
    empty_site_candidates,
    filter_sites_to_outward,
    get_or_compute_planar_layer_site_candidates,
    get_or_compute_surface_site_candidates,
)
from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization import (
    BatchInitPlan,
    create_initial_cluster,
    plan_batch_initialization,
    reset_init_diagnostics,
)
from scgo.initialization._batch_runner import (
    default_max_extra_cores,
    emit_site_init_diagnostics,
    run_parallel_site_counted_tasks,
    validate_fixed_core_symbols,
)
from scgo.initialization.atomic_radii import (
    covalent_radii_array,
    covalent_surface_layer_thickness,
)
from scgo.initialization.geometry_helpers import (
    is_cluster_connected,
    ray_sphere_contact_max,
    reorder_cluster_to_composition,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.surface.layers import _slab_in_plane_geometry, slab_exposed_top_layer_indices
from scgo.surface.validation import (
    _detect_vdw_layered_slab,
    effective_deposit_validation_policy,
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
    pairwise_distances,
    unwrap_connected_pbc,
)
from scgo.utils.logging import get_logger
from scgo.utils.parallel_workers import resolve_n_jobs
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


_UNSET = _UnsetType()
_EXPOSED_CORE_NORMAL_MIN = -0.55
_EXPOSED_CORE_NORMAL_LIFT = 0.15
_SitePool = dict[SiteType, list[SurfaceSiteCandidate]]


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
    has_pbc = atoms_has_periodic_cell(site_core)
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
        radii = covalent_radii_array(syms)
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
    filtered = empty_site_candidates()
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
    """Return ``(tags, skip_mask)`` exempting intra-fragment pairs for rigid fragments."""
    if not fragments:
        return None
    lengths = (
        [int(n) for n in effective_fragment_lengths]
        if effective_fragment_lengths
        else [len(f) for f in fragments]
    )
    if not lengths or any(n <= 0 for n in lengths):
        return None
    tags = np.repeat(np.arange(1, len(lengths) + 1, dtype=int), lengths)
    return tags, build_same_moiety_mask(tags, split_tag_zero=True)


def _blmin_covers_mobile_clash_floor(
    mobile_nums: np.ndarray,
    blmin: dict,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
) -> bool:
    """True when ``blmin`` enforces at least ``min_distance_factor`` on all mobile pairs."""
    unique_zs = sorted({int(z) for z in mobile_nums})
    if not unique_zs:
        return True
    u_radii = covalent_radii_array([chemical_symbols[z] for z in unique_zs])
    req_floor = (u_radii[:, None] + u_radii[None, :]) * min_distance_factor
    return bool(np.all(blmin_matrix(unique_zs, blmin) >= req_floor - 1e-12))


def _validate_deposited_mobile(
    combined: Atoms,
    slab: Atoms,
    mobile_nums: np.ndarray,
    mobile_pos: np.ndarray,
    blmin: dict,
    slab_checker: Any,
    self_mask_pair: tuple[np.ndarray, np.ndarray] | None,
    *,
    config: SurfaceSystemConfig,
    connectivity_factor: NormalizedConnectivityFactor,
    n_core_mobile: int | None,
    adsorbate_fragment_lengths: list[int] | None,
    slab_stacking_cutoff_a: float | None,
    slab_context: _SlabDepositionContext | None = None,
    validation: StructureValidationPolicy | None = None,
    reject_label: str = "deposited structure",
) -> bool:
    """Check slab/self clashes and supported-cluster deposit validity."""
    if slab_checker is not None and slab_checker.is_too_close(mobile_nums, mobile_pos):
        return False
    screened_full_mobile = False
    if blmin and len(mobile_nums) > 1:
        skip_mask = self_mask_pair[1] if self_mask_pair is not None else None
        tags = self_mask_pair[0] if self_mask_pair is not None else None
        if mobile_self_clash_arrays(
            mobile_nums,
            mobile_pos,
            slab.get_pbc(),
            slab.get_cell(),
            blmin,
            skip_mask=skip_mask,
            tags=tags,
        ):
            return False
        if (
            self_mask_pair is None
            and len(mobile_nums) == len(combined) - len(slab)
            and _blmin_covers_mobile_clash_floor(mobile_nums, blmin)
        ):
            screened_full_mobile = True
    elif len(combined) - len(slab) <= 1:
        screened_full_mobile = True
    ok, err = validate_supported_cluster_deposit(
        combined,
        len(slab),
        surface_normal_axis=config.surface_normal_axis,
        use_mic=atoms_has_periodic_cell(slab),
        connectivity_factor=connectivity_factor,
        n_core_mobile=n_core_mobile,
        adsorbate_fragment_lengths=adsorbate_fragment_lengths,
        validation=validation,
        slab_stacking_cutoff_a=slab_stacking_cutoff_a,
        layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
        precomputed_top_slab_idx=(
            slab_context.top_idx if slab_context is not None else None
        ),
        skip_mobile_self_clash=screened_full_mobile,
    )
    if not ok:
        logger.debug("Rejected %s by supported-cluster check: %s", reject_label, err)
        return False
    return True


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
    slab_context: _SlabDepositionContext | None = None,
    slab_stacking_cutoff_a: float | None = None,
) -> Atoms | None:
    """Place adsorbate fragments onto exposed sites of an already-deposited metal core."""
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
    core_nums = core_work.get_atomic_numbers()
    core_pos = core_work.get_positions()
    use_mic = atoms_has_periodic_cell(slab)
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
        if blmin and len(core_nums) > 0 and len(ads_nums) > 0:
            d_core = pairwise_distances(
                ads_pos,
                core_pos,
                cell=slab.get_cell(),
                pbc=slab.get_pbc(),
                use_mic=use_mic,
            )
            if bool(np.any(d_core < blmin_matrix(ads_nums, blmin, core_nums))):
                continue
        combined = combine_slab_adsorbate(slab, mobile_full)
        stamp_site_metadata(combined, site_types=site_types)
        if _validate_deposited_mobile(
            combined,
            slab,
            ads_nums,
            ads_pos,
            blmin,
            slab_checker,
            ads_self_mask_pair,
            config=config,
            connectivity_factor=connectivity_factor,
            n_core_mobile=len(core_work),
            adsorbate_fragment_lengths=effective_fragment_lengths,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            slab_context=slab_context,
            reject_label="core-first deposited structure",
        ):
            return combined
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


def _defect_focal_points_and_probs(
    slab: Atoms,
    slab_context: _SlabDepositionContext | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(focal_points (K, 3), probs (K,))`` for vacancies or excess-weighted defects."""
    vacancy_pts = _extract_slab_vacancy_points(slab)
    if vacancy_pts:
        pts = np.asarray(vacancy_pts, dtype=float).reshape(-1, 3)
        return pts, np.full(len(pts), 1.0 / len(pts), dtype=float)
    if (
        slab_context is not None
        and len(slab_context.defect_weights) == len(slab_context.top_idx)
        and len(slab_context.top_idx) > 0
    ):
        excess = np.maximum(0.0, slab_context.defect_weights - 1.0)
        nz = np.flatnonzero(excess > 1e-9)
        if nz.size > 0:
            weights = excess[nz]
            top_indices = np.asarray(slab_context.top_idx, dtype=int)[nz]
            pts = np.asarray(slab.get_positions()[top_indices], dtype=float)
            return pts, weights / float(np.sum(weights))
    return None


def _pick_defect_focal_point(
    slab: Atoms,
    slab_context: _SlabDepositionContext | None,
    rng: Generator,
) -> np.ndarray | None:
    """Select one defect focal point (vacancy first, else excess-weighted top atom)."""
    focal = _defect_focal_points_and_probs(slab, slab_context)
    if focal is None:
        return None
    pts, probs = focal
    return pts[0] if len(pts) == 1 else pts[int(rng.choice(len(pts), p=probs))]


def _filter_sites_around_focal(
    slab: Atoms,
    sites: _SitePool,
    focal_points: np.ndarray,
    axis: int,
    slab_context: _SlabDepositionContext | None,
) -> list[_SitePool]:
    """Filter outward slab sites within the defect radius of each row of ``focal_points``."""
    max_r_cov = (
        float(np.max(slab_context.top_radii))
        if (slab_context is not None and len(slab_context.top_radii) > 0)
        else covalent_surface_layer_thickness(slab.get_chemical_symbols()) / 2.0
    )
    radius_sq = max(1.9, 2.5 * max_r_cov) ** 2
    pools = [empty_site_candidates() for _ in range(len(focal_points))]
    for st, entries in sites.items():
        if not entries:
            continue
        d_sq = in_plane_mic_distance_sq(
            np.array([c.anchor for c in entries], dtype=float),
            focal_points,
            cell=slab.cell.array,
            pbc=slab.get_pbc(),
            surface_normal_axis=axis,
        )
        for k, pool in enumerate(pools):
            pool[st] = [
                c
                for c, v in zip(entries, d_sq[:, k], strict=True)
                if float(v) <= radius_sq
            ]
    return pools


def _precompute_defect_biased_site_pools(
    slab: Atoms,
    sites: _SitePool,
    axis: int,
    slab_context: _SlabDepositionContext | None,
) -> tuple[list[_SitePool], np.ndarray] | None:
    """Precompute ``(non_empty_site_pools, probs)`` for all defect focal points on ``slab``."""
    focal = _defect_focal_points_and_probs(slab, slab_context)
    if focal is None:
        return None
    pts, probs = focal
    kept = [
        (p, float(w))
        for p, w in zip(
            _filter_sites_around_focal(slab, sites, pts, axis, slab_context),
            probs,
            strict=True,
        )
        if count_site_candidates(p) > 0
    ]
    if not kept:
        return None
    w_arr = np.array([w for _, w in kept], dtype=float)
    return [p for p, _ in kept], w_arr / float(np.sum(w_arr))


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
    precomputed_sites: _SitePool | None = None,
    precomputed_defect_pools: tuple[list[_SitePool], np.ndarray]
    | None
    | _UnsetType = _UNSET,
    anchor: int | None = None,
    bond_axis: tuple[int, int] | None | _UnsetType = _UNSET,
    defect_bias_probability: float = 0.0,
    slab_context: _SlabDepositionContext | None = None,
    max_contact_distance_a: float | None = None,
) -> Atoms | None:
    """Place molecular fragments on slab top-layer hull sites (no metal core)."""
    if not fragments:
        return None

    ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    if site_core is None:
        site_core = slab_surface_layer(slab, axis)
    if precomputed_sites is None:
        precomputed_sites = outward_slab_site_candidates(
            site_core,
            axis,
            connectivity_factor=ca.structure_connectivity_factor,
        )
    defect_pools = (
        (
            _precompute_defect_biased_site_pools(
                slab, precomputed_sites, axis, slab_context
            )
            if defect_bias_probability > 0.0
            else None
        )
        if isinstance(precomputed_defect_pools, _UnsetType)
        else precomputed_defect_pools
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
        if (
            defect_pools is not None
            and defect_bias_probability > 0.0
            and rng.random() < defect_bias_probability
        ):
            pools_list, pool_probs = defect_pools
            pick = (
                0
                if len(pools_list) == 1
                else int(rng.choice(len(pools_list), p=pool_probs))
            )
            placed_mobile = _try_place(
                precomputed_sites,
                first_site_pool=pools_list[pick],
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


def _in_plane_translation(
    slab: Atoms,
    axis: int,
    rng: Generator,
    cluster_radius: float,
    *,
    top_indices: Sequence[int],
) -> np.ndarray:
    """Uniform in-plane translation onto a random top-layer slab atom."""
    atom_idx = int(top_indices[int(rng.integers(0, len(top_indices)))])
    return _jittered_in_plane_shift(
        slab.get_positions()[atom_idx], axis, rng, cluster_radius
    )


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
    all_radii = covalent_radii_array(symbols)
    top_syms = [symbols[i] for i in top_idx]
    top_r = all_radii[list(top_idx)]

    d_xy_sq, dz, _ = _slab_in_plane_geometry(slab, axis, row_indices=top_idx)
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
    all_radii = covalent_radii_array(slab_symbols)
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
    cluster_symbols: Sequence[str],
    cluster_radii: np.ndarray,
    slab: Atoms,
    slab_top: float,
    axis: int,
    slab_context: _SlabDepositionContext,
    *,
    stacking_cutoff_a: float | None = None,
    height_min: float | None = None,
    height_max: float | None = None,
    blmin: dict | None = None,
    cluster_atomic_numbers: np.ndarray | None = None,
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

    if blmin:
        c_nums = (
            cluster_atomic_numbers
            if cluster_atomic_numbers is not None
            else np.array([_symbol_to_z[s] for s in cluster_symbols], dtype=int)
        )
        d_min_mat = blmin_matrix(c_nums, blmin, slab.get_atomic_numbers())
    else:
        d_min_mat = (
            cluster_radii[:, None] + slab_context.all_radii[None, :]
        ) * BLMIN_RATIO_DEFAULT
    d_min_sq = d_min_mat * d_min_mat

    stack_cut = (
        float(stacking_cutoff_a)
        if stacking_cutoff_a is not None and float(stacking_cutoff_a) > 0.0
        else None
    )

    d_xy_top_sq = d_xy_sq[:, top_idx]
    nearest_k = np.argmin(d_xy_top_sq, axis=1)
    local_z = slab_pos[top_idx, axis][nearest_k]
    z_min_floor = float(np.max(local_z - z0))

    lift_max = ray_sphere_contact_max(
        slab_pos[None, :, axis] - z0[:, None], d_xy_sq, d_min_sq, strict=True
    )
    dz_floor = max(z_min_floor, lift_max) if lift_max is not None else z_min_floor

    d_bond_top = bond_threshold_cross_matrix(
        cluster_radii,
        cluster_symbols,
        slab_context.top_radii,
        slab_context.top_symbols,
        slab_context.connectivity_factor,
    )
    if stack_cut is not None:
        d_bond_top = np.maximum(d_bond_top, stack_cut)
    reach_max = ray_sphere_contact_max(
        slab_pos[top_idx, axis][None, :] - z0[:, None],
        d_xy_top_sq,
        d_bond_top * d_bond_top,
    )
    dz_ceil = reach_max if reach_max is not None else dz_floor - 1.0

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
    stacking_cutoff_a: float | None | _UnsetType = _UNSET,
    blmin: dict | None = None,
    cluster_symbols: Sequence[str] | None = None,
    cluster_radii: np.ndarray | None = None,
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

    focal_point = (
        _pick_defect_focal_point(slab, slab_context, rng)
        if (
            config.defect_bias_probability > 0.0
            and rng.random() < config.defect_bias_probability
        )
        else None
    )
    if focal_point is not None:
        translated_positions = rotated_positions + _jittered_in_plane_shift(
            focal_point, axis, rng, cluster_radius
        )
    else:
        translated_positions = rotated_positions + _in_plane_translation(
            slab,
            axis,
            rng,
            cluster_radius,
            top_indices=slab_context.top_idx,
        )

    if cluster_symbols is None or cluster_radii is None:
        derived_symbols: list[str] = []
        for z_val in cluster_atomic_numbers:
            zi = int(z_val)
            if zi <= 0 or zi >= len(chemical_symbols):
                raise SCGOValidationError(
                    f"Cannot estimate deposition height: unknown atomic number {zi}"
                )
            derived_symbols.append(chemical_symbols[zi])
        cluster_symbols = derived_symbols
        cluster_radii = covalent_radii_array(derived_symbols)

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
        blmin=blmin,
        cluster_atomic_numbers=cluster_atomic_numbers,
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
    axis = config.surface_normal_axis
    seed_symbol_list = [str(s) for s in seed_symbols]
    base_alloc_idx = 0
    if plan is not None and allocation is not None:
        try:
            base_alloc_idx = plan.allocations.index(allocation)
        except ValueError:
            base_alloc_idx = 0

    def _draw_seed(
        *, emit: bool, draw_offset: int
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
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
        syms = seed_atoms.get_chemical_symbols()
        radii = covalent_radii_array(syms)
        centered = seed_atoms.get_positions().copy()
        centered -= np.mean(centered, axis=0)
        return nums, centered, syms, radii

    atomic_numbers, cluster_positions, cluster_symbols, cluster_radii = _draw_seed(
        emit=emit_diagnostics, draw_offset=0
    )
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
            atomic_numbers, cluster_positions, cluster_symbols, cluster_radii = (
                _draw_seed(emit=False, draw_offset=seed_draws)
            )
            seed_draws += 1
        deposited_positions = _try_place_cluster_above_slab(
            cluster_positions=cluster_positions,
            slab=slab,
            slab_top=slab_top,
            axis=axis,
            rng=rng,
            config=config,
            cluster_atomic_numbers=atomic_numbers,
            slab_context=slab_context,
            stacking_cutoff_a=slab_stacking_cutoff_a,
            blmin=blmin,
            cluster_symbols=cluster_symbols,
            cluster_radii=cluster_radii,
        )
        if deposited_positions is None:
            continue
        deposited_cluster = Atoms(
            numbers=atomic_numbers,
            positions=deposited_positions,
            cell=slab_cell,
            pbc=slab_pbc,
        )
        combined = combine_slab_adsorbate(slab, deposited_cluster)
        if not _validate_deposited_mobile(
            combined,
            slab,
            atomic_numbers,
            deposited_positions,
            blmin,
            slab_checker,
            None,
            config=config,
            connectivity_factor=connectivity_factor,
            n_core_mobile=None,
            adsorbate_fragment_lengths=None,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            slab_context=slab_context,
        ):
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

    # Hoist invariant adsorbate setup outside the retry loop.
    core_symbols: list[str] = []
    effective_fragment_lengths: list[int] | None = None
    ads_fragments: list[Atoms] | None = None
    ads_anchor: int = 0
    ads_bond_axis: tuple[int, int] | None = None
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
        ads_fragments = resolve_adsorbate_fragments(
            adsorbate_fragment_template,
            adsorbate_definition,
            context="create_deposited_cluster",
        )
        ads_anchor, ads_bond_axis = resolve_fragment_anchor_and_bond_axis(
            adsorbate_definition
        )

    n_slab = len(slab)
    if fixed_deposited_core is not None:
        if adsorbate_definition is None or not core_symbols or ads_fragments is None:
            raise SCGOValidationError(
                "fixed_deposited_core requires an adsorbate_definition with non-empty core_symbols."
            )
        validate_fixed_core_symbols(
            fixed_deposited_core, core_symbols, label="fixed_deposited_core"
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
            ads_fragments,
            ads_anchor,
            ads_bond_axis,
            blmin,
            rng,
            config,
            cluster_adsorbate_config,
            connectivity_factor,
            effective_fragment_lengths,
            batch_site_counts,
            max_attempts=config.max_placement_attempts,
            slab_context=slab_context,
            slab_stacking_cutoff_a=core_stacking_cutoff,
        )
        if placed_fixed is not None and _record_site_counts:
            record_atoms_site_types(batch_site_counts, placed_fixed)
        return placed_fixed

    pose_trial_kw: dict[str, Any] = {
        "previous_search_glob": previous_search_glob,
        "plan": plan,
        "allocation": allocation,
        "emit_diagnostics": emit_diagnostics,
        "verbosity": verbosity,
        "target_point_group": target_point_group,
        "symmetry_tol": symmetry_tol,
        "symmetry_rmsd_max": symmetry_rmsd_max,
    }

    # Deposit-core-first for surface_cluster_adsorbate: land bare metal core
    # via 3D ray-cast, then place fragments on exposed outward sites.
    if (
        adsorbate_definition is not None
        and ads_fragments is not None
        and len(core_symbols) > 0
    ):
        core_stacking_cutoff = slab_context.stacking_cutoff(
            slab, axis, config, core_symbols
        )
        fragments_for_core = ads_fragments

        def _attach_adsorbates(core_in_cell: Atoms) -> Atoms | None:
            return _place_adsorbates_on_deposited_core(
                core_in_cell,
                slab,
                fragments_for_core,
                ads_anchor,
                ads_bond_axis,
                blmin,
                rng,
                config,
                cluster_adsorbate_config,
                connectivity_factor,
                effective_fragment_lengths,
                batch_site_counts,
                max_attempts=1,
                slab_context=slab_context,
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
            slab_stacking_cutoff_a=core_stacking_cutoff,
            on_core_accepted=_attach_adsorbates,
            **pose_trial_kw,
        )
        if placed_core_ads is not None and _record_site_counts:
            record_atoms_site_types(batch_site_counts, placed_core_ads)
        return placed_core_ads

    # Adsorbate-only on invariant slab sites (no metal core).
    if adsorbate_definition is not None and ads_fragments is not None:
        empty_core_site_core = slab_surface_layer(
            slab, axis, layer_cluster_threshold_ang=config.layer_cluster_threshold_ang
        )
        empty_core_sites = outward_slab_site_candidates(
            empty_core_site_core, axis, connectivity_factor=connectivity_factor
        )
        empty_core_ca = _apply_surface_heights_to_ca(cluster_adsorbate_config, config)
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
                ads_fragments, effective_fragment_lengths
            )
            if blmin
            else None
        )
        ads_validation = effective_deposit_validation_policy(
            StructureValidationPolicy(),
            n_core_mobile=0,
            adsorbate_fragment_lengths=effective_fragment_lengths,
        )
        precomputed_defect_pools = (
            _precompute_defect_biased_site_pools(
                slab, empty_core_sites, axis, slab_context
            )
            if config.defect_bias_probability > 0.0
            else None
        )
        for _ in range(ads_only_trials):
            combined = _build_adsorbate_fragments_on_slab(
                slab,
                ads_fragments,
                adsorbate_definition,
                rng,
                empty_core_ca,
                batch_site_counts,
                axis,
                max_placement_attempts=1,
                site_core=empty_core_site_core,
                precomputed_sites=empty_core_sites,
                precomputed_defect_pools=precomputed_defect_pools,
                anchor=ads_anchor,
                bond_axis=ads_bond_axis,
                defect_bias_probability=config.defect_bias_probability,
                slab_context=slab_context,
                max_contact_distance_a=ads_stacking_cutoff,
            )
            if combined is None:
                if len(ads_fragments) <= 1:
                    break
                continue
            if not _validate_deposited_mobile(
                combined,
                slab,
                combined.get_atomic_numbers()[n_slab:],
                combined.get_positions()[n_slab:],
                blmin,
                slab_checker_ads,
                ads_self_mask_pair,
                config=config,
                connectivity_factor=connectivity_factor,
                n_core_mobile=0,
                adsorbate_fragment_lengths=effective_fragment_lengths,
                slab_stacking_cutoff_a=ads_stacking_cutoff,
                slab_context=slab_context,
                validation=ads_validation,
                reject_label="adsorbate-only deposit",
            ):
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
        slab_stacking_cutoff_a=bare_stacking_cutoff,
        **pose_trial_kw,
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
        emit_site_init_diagnostics(n_structures, batch_site_counts, verbosity=verbosity)

    plan_kw: dict[str, Any] = {
        "previous_search_glob": previous_search_glob,
        "target_point_group": target_point_group,
        "symmetry_tol": symmetry_tol,
        "symmetry_rmsd_max": symmetry_rmsd_max,
    }
    deposit_kw: dict[str, Any] = {
        **plan_kw,
        "slab_context": shared_slab_context,
        "emit_diagnostics": False,
    }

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

        def _build_slot(
            idx: int,
            slot_rng: Generator,
            sc_arg: dict[str, int] | None,
            record_counts: bool,
        ) -> Atoms | None:
            for retry_offset in range(per_slot_limit):
                allocation = (
                    batch_plan.allocation_for(idx + retry_offset)
                    if batch_plan is not None
                    else None
                )
                struct = create_deposited_cluster(
                    batch_comp,
                    slab,
                    blmin,
                    create_child_rng(slot_rng),
                    config,
                    adsorbate_definition=batch_ads_def,
                    adsorbate_fragment_template=batch_ads_tmpl,
                    cluster_adsorbate_config=batch_ca_cfg,
                    batch_site_counts=sc_arg,
                    plan=batch_plan,
                    allocation=allocation,
                    verbosity=batch_verbosity,
                    _record_site_counts=record_counts,
                    **deposit_kw,
                )
                if struct is not None:
                    return struct
            return None

        ordered_results = run_parallel_site_counted_tasks(
            slot_rngs,
            _build_slot,
            n_jobs=n_jobs,
            batch_site_counts=site_counts_target,
            thread_name_prefix="scgo_deposit",
            failure_context="generate deposited structure(s)",
        )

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
        if fixed_deposited_core is None:
            if adsorbate_definition is None:
                raise SCGOValidationError(
                    "multi-site deposited batch requires an adsorbate_definition."
                )
            core_syms = [str(s) for s in adsorbate_definition.core_symbols]

        def _build_initial_cores(n_unique: int) -> list[Atoms]:
            nonlocal core_plan
            core_plan = _plan_deposition_batch(
                core_syms,
                n_unique,
                rng,
                config,
                adsorbate_definition=None,
                verbosity=verbosity,
                **plan_kw,
            )
            bare_deposits = _generate_unseeded_batch(
                core_syms,
                n_unique,
                core_plan,
                batch_ads_def=None,
                batch_ads_tmpl=None,
                batch_ca_cfg=None,
                site_counts_target=None,
                batch_verbosity=0,
            )
            return [copy_atoms(b[n_slab_len:]) for b in bare_deposits]

        retry_cap = _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE * (
            1 if fixed_deposited_core is not None else 2
        )

        def _place_on_core(
            base_core: Atoms,
            local_rng: Generator,
            sc_arg: dict[str, int] | None,
            record_counts: bool,
        ) -> Atoms | None:
            for _ in range(retry_cap):
                placed = create_deposited_cluster(
                    composition,
                    slab,
                    blmin,
                    create_child_rng(local_rng),
                    config,
                    adsorbate_definition=adsorbate_definition,
                    adsorbate_fragment_template=adsorbate_fragment_template,
                    cluster_adsorbate_config=cluster_adsorbate_config,
                    verbosity=verbosity,
                    fixed_deposited_core=base_core,
                    batch_site_counts=sc_arg,
                    _record_site_counts=record_counts,
                    **deposit_kw,
                )
                if placed is not None:
                    return placed
            return None

        def _build_fresh_core(extra_idx: int, local_rng: Generator) -> Atoms | None:
            for off in range(_MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE):
                alloc = (
                    core_plan.allocation_for(extra_idx + off)
                    if core_plan is not None
                    else None
                )
                fresh_bare = create_deposited_cluster(
                    core_syms,
                    slab,
                    blmin,
                    create_child_rng(local_rng),
                    config,
                    adsorbate_definition=None,
                    plan=core_plan,
                    allocation=alloc,
                    verbosity=0,
                    **deposit_kw,
                )
                if fresh_bare is not None:
                    return copy_atoms(fresh_bare[n_slab_len:])
            return None

        return run_core_seeded_fragment_batch(
            n_structures=n_structures,
            rng=rng,
            fixed_core=fixed_deposited_core,
            sites_per_core=sites_k,
            build_initial_cores=_build_initial_cores,
            place_on_core=_place_on_core,
            build_fresh_core=_build_fresh_core,
            max_extra_cores=(
                0
                if fixed_deposited_core is not None
                else default_max_extra_cores(n_structures)
            ),
            n_jobs=n_jobs,
            batch_site_counts=batch_site_counts,
            thread_name_prefix="scgo_deposit",
            failure_context="generate deposited structure(s) on seeded core(s)",
            error_message_fn=lambda got, target: (
                f"Could only generate {got} of {target} deposited structures "
                "on seeded core(s)."
            ),
        )

    if fixed_deposited_core is not None or use_multi_site:
        final_seeded = _generate_seeded_batch()
        _emit_batch_summary()
        return final_seeded

    plan = _plan_deposition_batch(
        composition,
        n_structures,
        rng,
        config,
        adsorbate_definition=adsorbate_definition,
        verbosity=verbosity,
        **plan_kw,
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
