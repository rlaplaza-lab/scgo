"""Place gas-phase cluster seeds onto a slab for global optimization setup."""

from __future__ import annotations

import threading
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
from scgo.constants import (
    DEFAULT_MAX_HIERARCHICAL_ATTEMPTS,
    DEFAULT_SYMMETRY_RMSD_MAX,
    DEFAULT_SYMMETRY_TOL,
)
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization import (
    BatchInitPlan,
    batch_init_diagnostics_scope,
    create_initial_cluster,
    plan_batch_initialization,
)
from scgo.initialization._batch_runner import (
    default_max_extra_cores,
    emit_site_init_diagnostics,
    run_parallel_site_counted_tasks,
    validate_fixed_core_symbols,
)
from scgo.initialization.atomic_radii import (
    blmin_matrix,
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
from scgo.surface.layers import _slab_in_plane_geometry, slab_exposed_top_layer_indices
from scgo.surface.validation import (
    _detect_vdw_layered_slab,
    resolve_slab_stacking_cutoff,
    validate_supported_cluster_deposit,
)
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbatesInput,
    NormalizedConnectivityFactor,
    normalize_connectivity_factor,
    resolve_adsorbate_fragments,
    resolve_connectivity_factor,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    bond_threshold_cross_matrix,
    bond_threshold_matrix,
    effective_clash_factor,
)
from scgo.utils.cache import atoms_geometry_cache_key
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc,
    copy_atoms,
    slab_surface_extreme,
)
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    in_plane_mic_distance_sq,
    in_plane_pbc_mask,
    pairwise_distances,
    random_rotation_matrix,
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
_CORE_ADS_MAX_OUTER_TRIALS = 32
_CORE_ADS_PER_POSE_TRIALS = 4
_ADS_ONLY_MAX_TRIALS = 64
_EXPOSED_CORE_NORMAL_MIN = -0.55
_EXPOSED_CORE_NORMAL_LIFT = 0.15
_DEFECT_RADIUS_MIN_A = 1.9
_DEFECT_RADIUS_COV_SCALE = 2.5
_DOPANT_MAJORITY_FRACTION = 0.6
_UNDER_COORD_WEIGHT = 2.0
_DOPANT_WEIGHT = 1.5
_IN_PLANE_JITTER_MIN_A = 0.2
_IN_PLANE_JITTER_RADIUS_SCALE = 0.1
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


def _blmin_vs_clash_floor(
    mobile_nums: np.ndarray,
    blmin: dict,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
) -> tuple[bool, bool]:
    """Return ``(has_stricter_than_floor, covers_entire_floor)`` for ``blmin``."""
    unique_zs = sorted({int(z) for z in mobile_nums})
    if not unique_zs:
        return False, True
    u_radii = covalent_radii_array([chemical_symbols[z] for z in unique_zs])
    req_floor = (u_radii[:, None] + u_radii[None, :]) * effective_clash_factor(
        min_distance_factor
    )
    u_blmin = blmin_matrix(unique_zs, blmin)
    return (
        bool(np.any(u_blmin > req_floor + 1e-12)),
        bool(np.all(u_blmin >= req_floor - 1e-12)),
    )


def _prescreen_deposited_mobile_clashes(
    mobile_nums: np.ndarray,
    mobile_pos: np.ndarray,
    slab_cell: Any,
    slab_in_plane_pbc: np.ndarray,
    blmin: dict,
    slab_checker: Any,
    self_mask_pair: tuple[np.ndarray, np.ndarray] | None,
    *,
    n_mobile_total: int,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    blmin_floor_info: tuple[bool, bool] | None = None,
) -> tuple[bool, bool]:
    """Pre-screen slab and mobile self clashes before constructing combined ``Atoms``.

    Returns ``(passed, screened_full_mobile)``.
    """
    if slab_checker is not None and slab_checker.is_too_close(mobile_nums, mobile_pos):
        return False, False
    screened_full_mobile = False
    if blmin and len(mobile_nums) > 1:
        has_stricter, covers_all = (
            blmin_floor_info
            if blmin_floor_info is not None
            else _blmin_vs_clash_floor(
                mobile_nums, blmin, min_distance_factor=min_distance_factor
            )
        )
        if has_stricter:
            skip_mask = self_mask_pair[1] if self_mask_pair is not None else None
            tags = self_mask_pair[0] if self_mask_pair is not None else None
            if mobile_self_clash_arrays(
                mobile_nums,
                mobile_pos,
                slab_in_plane_pbc,
                slab_cell,
                blmin,
                skip_mask=skip_mask,
                tags=tags,
            ):
                return False, False
            if (
                self_mask_pair is None
                and len(mobile_nums) == n_mobile_total
                and covers_all
            ):
                screened_full_mobile = True
    elif n_mobile_total <= 1:
        screened_full_mobile = True
    return True, screened_full_mobile


def _validate_deposited_combined(
    combined: Atoms,
    n_slab: int,
    *,
    config: SurfaceSystemConfig,
    use_mic: bool,
    connectivity_factor: NormalizedConnectivityFactor,
    n_core_mobile: int | None,
    adsorbate_fragment_lengths: list[int] | None,
    slab_stacking_cutoff_a: float | None,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    slab_context: _SlabDepositionContext | None = None,
    skip_mobile_self_clash: bool = False,
    reject_label: str = "deposited structure",
) -> bool:
    """Run supported-cluster deposit validation on a pre-screened combined structure."""
    ok, err = validate_supported_cluster_deposit(
        combined,
        n_slab,
        surface_normal_axis=config.surface_normal_axis,
        use_mic=use_mic,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        n_core_mobile=n_core_mobile,
        adsorbate_fragment_lengths=adsorbate_fragment_lengths,
        slab_stacking_cutoff_a=slab_stacking_cutoff_a,
        layer_cluster_threshold_ang=config.layer_cluster_threshold_ang,
        precomputed_top_slab_idx=(
            slab_context.top_idx if slab_context is not None else None
        ),
        skip_mobile_self_clash=skip_mobile_self_clash,
    )
    if not ok:
        logger.debug("Rejected %s by supported-cluster check: %s", reject_label, err)
        return False
    return True


def _bounded_outer_trials(max_attempts: int, cap: int, label: str) -> int:
    requested = int(max_attempts)
    effective = min(max(1, requested), cap)
    if effective < requested:
        log_fn = (
            logger.warning
            if requested > DEFAULT_MAX_HIERARCHICAL_ATTEMPTS
            else logger.debug
        )
        log_fn(
            "Clamped %s outer max_placement_attempts from %d to %d",
            label,
            requested,
            effective,
        )
    return effective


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
    precomputed_core_unwrapped: Atoms | None = None,
    precomputed_exposed_sites: _SitePool | None = None,
    slab_checker: Any = None,
) -> Atoms | None:
    """Place adsorbate fragments onto exposed sites of an already-deposited metal core."""
    core_unwrapped = (
        precomputed_core_unwrapped
        if precomputed_core_unwrapped is not None
        else unwrap_core_for_hull_sites(
            core_in_cell, connectivity_factor=connectivity_factor
        )
    )
    exposed_sites = (
        precomputed_exposed_sites
        if precomputed_exposed_sites is not None
        else exposed_deposited_core_sites(
            core_unwrapped,
            config.surface_normal_axis,
            connectivity_factor=connectivity_factor,
        )
    )
    if count_site_candidates(exposed_sites) == 0:
        return None
    core_work = copy_atoms(core_unwrapped)
    core_work.set_cell(slab.get_cell())
    core_work.set_pbc(slab.get_pbc())
    if slab_checker is None and blmin and len(slab) > 0:
        slab_checker = _get_cached_slab_clash_checker(slab, blmin)
    core_nums = core_work.get_atomic_numbers()
    core_pos = core_work.get_positions()
    slab_cell = slab.get_cell()
    slab_in_plane_pbc = in_plane_pbc_mask(
        slab_cell, slab.get_pbc(), config.surface_normal_axis
    )
    use_mic = bool(np.any(slab_in_plane_pbc))
    slab_use_mic = atoms_has_periodic_cell(slab)
    ads_self_mask_pair = (
        _fragment_self_clash_tags_and_mask(fragments, effective_fragment_lengths)
        if blmin
        else None
    )
    min_dist_factor = ca.effective_min_distance_factor
    core_ads_blmin: np.ndarray | None = None
    ads_blmin_floor_info: tuple[bool, bool] | None = None
    if blmin and fragments:
        ads_nums_exp = np.concatenate([f.get_atomic_numbers() for f in fragments])
        if len(ads_nums_exp) > 1:
            ads_blmin_floor_info = _blmin_vs_clash_floor(
                ads_nums_exp, blmin, min_distance_factor=min_dist_factor
            )
        if len(core_nums) > 0:
            raw_blmin = blmin_matrix(ads_nums_exp, blmin, core_nums)
            r_ads = covalent_radii_array(
                [chemical_symbols[int(z)] for z in ads_nums_exp]
            )
            r_core = covalent_radii_array(core_work.get_chemical_symbols())
            if bool(
                np.any(
                    raw_blmin
                    > (r_ads[:, None] + r_core[None, :])
                    * effective_clash_factor(min_dist_factor)
                    + 1e-12
                )
            ):
                core_ads_blmin = raw_blmin
    outer_trials = _bounded_outer_trials(
        max_attempts, _CORE_ADS_MAX_OUTER_TRIALS, "core-adsorbate"
    )
    for _ in range(outer_trials):
        placed = place_fragments_on_core(
            core_work,
            fragments,
            rng,
            ca,
            anchor_index=anchor,
            bond_axis=bond_axis,
            site_candidates=exposed_sites,
            clash_atoms_for=lambda mob: concatenate_inherit_cell_pbc(slab, mob),
            initial_mobile=core_work.copy(),
            combine_mobile=concatenate_inherit_cell_pbc,
            uses_surface=True,
            batch_site_counts=batch_site_counts,
            surface_normal_axis=config.surface_normal_axis,
        )
        if placed is None:
            if len(fragments) <= 1:
                break
            continue
        mobile_full, site_types = placed
        ads_nums = mobile_full.get_atomic_numbers()[len(core_work) :]
        ads_pos = mobile_full.get_positions()[len(core_work) :]
        if core_ads_blmin is not None:
            d_core = pairwise_distances(
                ads_pos,
                core_pos,
                cell=slab_cell,
                pbc=slab_in_plane_pbc,
                use_mic=use_mic,
            )
            if bool(np.any(d_core < core_ads_blmin)):
                continue
        passed, screened_full = _prescreen_deposited_mobile_clashes(
            ads_nums,
            ads_pos,
            slab_cell,
            slab_in_plane_pbc,
            blmin,
            slab_checker,
            ads_self_mask_pair,
            n_mobile_total=len(mobile_full),
            min_distance_factor=min_dist_factor,
            blmin_floor_info=ads_blmin_floor_info,
        )
        if not passed:
            continue
        combined = concatenate_inherit_cell_pbc(slab, mobile_full)
        stamp_site_metadata(combined, site_types=site_types)
        if _validate_deposited_combined(
            combined,
            len(slab),
            config=config,
            use_mic=slab_use_mic,
            connectivity_factor=connectivity_factor,
            n_core_mobile=len(core_work),
            adsorbate_fragment_lengths=effective_fragment_lengths,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            min_distance_factor=min_dist_factor,
            slab_context=slab_context,
            skip_mobile_self_clash=screened_full,
            reject_label="core-first deposited structure",
        ):
            from scgo.utils.helpers import adsorbate_primary_cell_shift

            shift = adsorbate_primary_cell_shift(combined, n_slab=len(slab))
            if np.any(shift != 0):
                combined.positions[len(slab) :] -= shift
            return combined
    return None


def _extract_slab_vacancy_points(slab: Atoms) -> list[np.ndarray]:
    """Return explicit vacancy Cartesian coordinates recorded on ``slab.info``."""
    raw = slab.info.get("vacancies_cartesian_angstrom")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) > 0:
        return [np.asarray(pt, dtype=float) for pt in raw]
    single = slab.info.get("vacancy_cartesian_angstrom")
    return [np.asarray(single, dtype=float)] if single is not None else []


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
            return np.asarray(slab.get_positions()[top_indices], dtype=float), (
                weights / float(np.sum(weights))
            )
    return None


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
    radius_sq = max(_DEFECT_RADIUS_MIN_A, _DEFECT_RADIUS_COV_SCALE * max_r_cov) ** 2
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


def _jittered_in_plane_shift(
    target_pos: np.ndarray,
    axis: int,
    rng: Generator,
    cluster_radius: float,
) -> np.ndarray:
    """Return an in-plane shift centered on ``target_pos`` with small radial jitter."""
    in_plane = [i for i in range(3) if i != axis]
    offset_scale = max(
        float(cluster_radius) * _IN_PLANE_JITTER_RADIUS_SCALE, _IN_PLANE_JITTER_MIN_A
    )
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    shift = np.zeros(3, dtype=float)
    shift[in_plane[0]] = target_pos[in_plane[0]] + offset_scale * np.cos(angle)
    shift[in_plane[1]] = target_pos[in_plane[1]] + offset_scale * np.sin(angle)
    return shift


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
    defect_focal: tuple[np.ndarray, np.ndarray] | None = None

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
    *,
    slab_symbols: Sequence[str] | None = None,
    all_radii: np.ndarray | None = None,
) -> np.ndarray:
    """Weight top-layer slab atoms smoothly by under-coordination and dopant identity."""
    n_top = len(top_idx)
    if n_top == 0:
        return np.empty(0, dtype=float)
    if n_top == 1:
        return np.ones(1, dtype=float)

    symbols = slab.get_chemical_symbols() if slab_symbols is None else slab_symbols
    radii = covalent_radii_array(symbols) if all_radii is None else all_radii
    top_syms = [symbols[i] for i in top_idx]
    top_r = radii[list(top_idx)]

    d_xy_sq, dz, _ = _slab_in_plane_geometry(slab, axis, row_indices=top_idx)
    d_3d = np.sqrt(d_xy_sq + dz * dz)

    thresh = bond_threshold_cross_matrix(top_r, top_syms, radii, symbols, cf)
    bonded = (d_3d <= thresh) & (d_3d > 1e-8)
    cn = np.sum(bonded, axis=1).astype(float)
    median_cn = float(np.median(cn))

    # Explicit dopant indices (e.g., from N-doped graphite presets) work at any
    # coverage; otherwise fall back to strict >60% majority-host detection so
    # 50/50 binaries (h-BN, MgO, ZnO, SiC) stay unbiased.
    explicit_dopants = slab.info.get("dopant_atom_indices")
    if explicit_dopants is not None:
        dopant_set = {int(i) for i in explicit_dopants}
        is_dopant = np.array(
            [1.0 if int(i) in dopant_set else 0.0 for i in top_idx], dtype=float
        )
    else:
        counts: dict[str, int] = {}
        for s in top_syms:
            counts[s] = counts.get(s, 0) + 1
        majority_sym = max(counts, key=lambda k: counts[k])
        if counts[majority_sym] / len(top_syms) > _DOPANT_MAJORITY_FRACTION:
            is_dopant = np.array(
                [1.0 if s != majority_sym else 0.0 for s in top_syms], dtype=float
            )
        else:
            is_dopant = np.zeros(n_top, dtype=float)
    under_coord = np.maximum(0.0, median_cn - cn)
    return 1.0 + _UNDER_COORD_WEIGHT * under_coord + _DOPANT_WEIGHT * is_dopant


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
    defect_weights = _compute_intrinsic_top_site_weights(
        slab,
        top_idx,
        axis,
        cf,
        slab_symbols=slab_symbols,
        all_radii=all_radii,
    )
    is_vdw_layered, vdw_interlayer_min_d = _detect_vdw_layered_slab(
        slab,
        surface_normal_axis=axis,
        connectivity_factor=cf,
        use_mic=atoms_has_periodic_cell(slab),
    )
    ctx = _SlabDepositionContext(
        connectivity_factor=cf,
        top_idx=tuple(top_idx),
        top_symbols=top_symbols,
        top_radii=top_radii,
        all_radii=all_radii,
        defect_weights=defect_weights,
        is_vdw_layered=is_vdw_layered,
        vdw_interlayer_min_d=vdw_interlayer_min_d,
    )
    defect_focal = _defect_focal_points_and_probs(slab, ctx)
    return ctx if defect_focal is None else replace(ctx, defect_focal=defect_focal)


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
    stacking_cutoff_a: float | None = None,
    compute_stacking_cutoff: bool = True,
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

    target_pos: np.ndarray | None = None
    if (
        config.defect_bias_probability > 0.0
        and rng.random() < config.defect_bias_probability
    ):
        focal = slab_context.defect_focal
        if focal is not None:
            pts, probs = focal
            target_pos = (
                pts[0] if len(pts) == 1 else pts[int(rng.choice(len(pts), p=probs))]
            )
    if target_pos is None:
        atom_idx = int(
            slab_context.top_idx[int(rng.integers(0, len(slab_context.top_idx)))]
        )
        target_pos = slab.get_positions()[atom_idx]
    translated_positions = rotated_positions + _jittered_in_plane_shift(
        target_pos, axis, rng, cluster_radius
    )

    if cluster_symbols is None:
        nums_arr = np.asarray(cluster_atomic_numbers, dtype=int)
        if bool(np.any((nums_arr <= 0) | (nums_arr >= len(chemical_symbols)))):
            raise SCGOValidationError(
                f"Cannot estimate deposition height: unknown atomic number in {nums_arr.tolist()}"
            )
        cluster_symbols = [chemical_symbols[int(z)] for z in nums_arr]
    if cluster_radii is None:
        cluster_radii = covalent_radii_array(cluster_symbols)

    eff_stacking_cutoff = (
        slab_context.stacking_cutoff(slab, axis, config, cluster_symbols)
        if (compute_stacking_cutoff and stacking_cutoff_a is None)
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
    resolved_ca = resolve_cluster_adsorbate_config(cluster_adsorbate_config)
    connectivity_factor = resolve_connectivity_factor(
        None,
        cluster_adsorbate_config=cluster_adsorbate_config,
        surface_config=config,
    )
    if cluster_adsorbate_config is None:
        resolved_ca = replace(
            resolved_ca,
            structure_connectivity_factor=connectivity_factor,
            max_placement_attempts=min(
                config.max_placement_attempts, resolved_ca.max_placement_attempts
            ),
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
    allocation_index: int = 0,
    emit_diagnostics: bool,
    verbosity: int,
    target_point_group: str | None,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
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
    base_alloc_idx = int(allocation_index)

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
    slab_in_plane_pbc = in_plane_pbc_mask(slab_cell, slab_pbc, axis)
    slab_use_mic = atoms_has_periodic_cell(slab)
    n_slab = len(slab)
    blmin_floor_info = (
        _blmin_vs_clash_floor(
            atomic_numbers, blmin, min_distance_factor=min_distance_factor
        )
        if (blmin and len(atomic_numbers) > 1)
        else None
    )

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
            compute_stacking_cutoff=False,
            blmin=blmin,
            cluster_symbols=cluster_symbols,
            cluster_radii=cluster_radii,
        )
        if deposited_positions is None:
            continue
        passed, screened_full = _prescreen_deposited_mobile_clashes(
            atomic_numbers,
            deposited_positions,
            slab_cell,
            slab_in_plane_pbc,
            blmin,
            slab_checker,
            None,
            n_mobile_total=len(atomic_numbers),
            min_distance_factor=min_distance_factor,
            blmin_floor_info=blmin_floor_info,
        )
        if not passed:
            continue
        deposited_cluster = Atoms(
            numbers=atomic_numbers,
            positions=deposited_positions,
            cell=slab_cell,
            pbc=slab_pbc,
        )
        combined = concatenate_inherit_cell_pbc(slab, deposited_cluster)
        if not _validate_deposited_combined(
            combined,
            n_slab,
            config=config,
            use_mic=slab_use_mic,
            connectivity_factor=connectivity_factor,
            n_core_mobile=None,
            adsorbate_fragment_lengths=None,
            slab_stacking_cutoff_a=slab_stacking_cutoff_a,
            min_distance_factor=min_distance_factor,
            slab_context=slab_context,
            skip_mobile_self_clash=screened_full,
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


@dataclass(frozen=True)
class _ResolvedAdsorbateSetup:
    core_symbols: list[str]
    effective_fragment_lengths: list[int]
    fragments: list[Atoms]
    anchor: int
    bond_axis: tuple[int, int] | None


def _validate_fixed_deposited_core(
    fixed_deposited_core: Atoms,
    adsorbate_definition: AdsorbateDefinition | None,
) -> AdsorbateDefinition:
    if adsorbate_definition is None or not adsorbate_definition.core_symbols:
        raise SCGOValidationError(
            "fixed_deposited_core requires an adsorbate_definition with non-empty core_symbols."
        )
    validate_fixed_core_symbols(
        fixed_deposited_core,
        [str(s) for s in adsorbate_definition.core_symbols],
        label="fixed_deposited_core",
    )
    return adsorbate_definition


def _resolve_adsorbate_setup(
    adsorbate_definition: AdsorbateDefinition,
    adsorbate_fragment_template: AdsorbatesInput | None,
    *,
    context: str,
) -> _ResolvedAdsorbateSetup:
    if adsorbate_fragment_template is None:
        raise SCGOValidationError(
            f"{context} requires adsorbate_fragment_template "
            "for hierarchical adsorbate initialization."
        )
    fragments = resolve_adsorbate_fragments(
        adsorbate_fragment_template, adsorbate_definition, context=context
    )
    anchor, bond_axis = resolve_fragment_anchor_and_bond_axis(adsorbate_definition)
    return _ResolvedAdsorbateSetup(
        core_symbols=[str(s) for s in adsorbate_definition.core_symbols],
        effective_fragment_lengths=list(
            adsorbate_definition.effective_fragment_lengths
        ),
        fragments=fragments,
        anchor=anchor,
        bond_axis=bond_axis,
    )


def create_deposited_cluster(
    composition: Sequence[str],
    slab: Atoms,
    blmin: dict,
    rng: Generator,
    config: SurfaceSystemConfig,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    adsorbate_definition: AdsorbateDefinition | None = None,
    adsorbate_fragment_template: AdsorbatesInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    batch_site_counts: dict[str, int] | None = None,
    *,
    plan: BatchInitPlan | None = None,
    allocation: tuple[str, int | None] | None = None,
    allocation_index: int = 0,
    slab_context: _SlabDepositionContext | None = None,
    emit_diagnostics: bool = True,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_deposited_core: Atoms | None = None,
    _record_site_counts: bool = True,
) -> Atoms | None:
    """One adsorbate+slab structure, or None if placement fails."""
    # Before defaults fill in: surface connectivity wins unless the caller passed CA.
    cluster_adsorbate_config, connectivity_factor = _resolve_deposition_ca_and_cf(
        config, cluster_adsorbate_config
    )
    axis = config.surface_normal_axis
    slab_top = slab_surface_extreme(slab, axis, upper=True)
    min_dist_factor = cluster_adsorbate_config.effective_min_distance_factor
    if slab_context is None:
        slab_context = _build_slab_deposition_context(
            slab, axis, config, connectivity_factor=connectivity_factor
        )
    n_slab = len(slab)
    if fixed_deposited_core is not None:
        _validate_fixed_deposited_core(fixed_deposited_core, adsorbate_definition)
    ads_setup = (
        _resolve_adsorbate_setup(
            adsorbate_definition,
            adsorbate_fragment_template,
            context="create_deposited_cluster",
        )
        if adsorbate_definition is not None
        else None
    )
    if fixed_deposited_core is not None and ads_setup is not None:
        core_in_cell = copy_atoms(fixed_deposited_core)
        core_in_cell.set_cell(slab.get_cell())
        core_in_cell.set_pbc(slab.get_pbc())
        placed_fixed = _place_adsorbates_on_deposited_core(
            core_in_cell,
            slab,
            ads_setup.fragments,
            ads_setup.anchor,
            ads_setup.bond_axis,
            blmin,
            rng,
            config,
            cluster_adsorbate_config,
            connectivity_factor,
            ads_setup.effective_fragment_lengths,
            batch_site_counts,
            max_attempts=config.max_placement_attempts,
            slab_context=slab_context,
            slab_stacking_cutoff_a=slab_context.stacking_cutoff(
                slab, axis, config, ads_setup.core_symbols
            ),
        )
        if placed_fixed is not None and _record_site_counts:
            record_atoms_site_types(batch_site_counts, placed_fixed)
        return placed_fixed

    pose_trial_kw: dict[str, Any] = {
        "previous_search_glob": previous_search_glob,
        "plan": plan,
        "allocation": allocation,
        "allocation_index": allocation_index,
        "emit_diagnostics": emit_diagnostics,
        "verbosity": verbosity,
        "target_point_group": target_point_group,
        "symmetry_tol": symmetry_tol,
        "symmetry_rmsd_max": symmetry_rmsd_max,
        "min_distance_factor": min_dist_factor,
    }

    # Deposit-core-first for surface_cluster_adsorbate.
    if ads_setup is not None and ads_setup.core_symbols:
        core_stacking_cutoff = slab_context.stacking_cutoff(
            slab, axis, config, ads_setup.core_symbols
        )
        placed_core_ads = _deposit_cluster_with_pose_trials(
            ads_setup.core_symbols,
            slab,
            slab_top,
            blmin,
            rng,
            config,
            slab_context,
            connectivity_factor,
            slab_stacking_cutoff_a=core_stacking_cutoff,
            on_core_accepted=lambda core_in_cell: _place_adsorbates_on_deposited_core(
                core_in_cell,
                slab,
                ads_setup.fragments,
                ads_setup.anchor,
                ads_setup.bond_axis,
                blmin,
                rng,
                config,
                cluster_adsorbate_config,
                connectivity_factor,
                ads_setup.effective_fragment_lengths,
                batch_site_counts,
                max_attempts=min(
                    max(1, int(config.max_placement_attempts)),
                    _CORE_ADS_PER_POSE_TRIALS,
                ),
                slab_context=slab_context,
                slab_stacking_cutoff_a=core_stacking_cutoff,
            ),
            **pose_trial_kw,
        )
        if placed_core_ads is not None and _record_site_counts:
            record_atoms_site_types(batch_site_counts, placed_core_ads)
        return placed_core_ads

    # Adsorbate-only on invariant slab sites (no metal core).
    if adsorbate_definition is not None and ads_setup is not None:
        empty_core_site_core = slab_surface_layer(
            slab, axis, layer_cluster_threshold_ang=config.layer_cluster_threshold_ang
        )
        empty_core_sites = outward_slab_site_candidates(
            empty_core_site_core, axis, connectivity_factor=connectivity_factor
        )
        # Slab adsorption heights apply only to direct slab adsorption (here),
        # not adsorbate-on-deposited-core where bond heights are core-relative.
        empty_core_ca = _apply_surface_heights_to_ca(cluster_adsorbate_config, config)
        ads_stacking_cutoff = slab_context.stacking_cutoff(
            slab, axis, config, list(adsorbate_definition.adsorbate_symbols)
        )
        ads_only_trials = _bounded_outer_trials(
            config.max_placement_attempts, _ADS_ONLY_MAX_TRIALS, "adsorbate-only"
        )
        slab_checker_ads = (
            _get_cached_slab_clash_checker(slab, blmin)
            if (blmin and len(slab) > 0)
            else None
        )
        ads_self_mask_pair = (
            _fragment_self_clash_tags_and_mask(
                ads_setup.fragments, ads_setup.effective_fragment_lengths
            )
            if blmin
            else None
        )
        defect_pools = (
            _precompute_defect_biased_site_pools(
                slab, empty_core_sites, axis, slab_context
            )
            if config.defect_bias_probability > 0.0
            else None
        )
        slab_cell, slab_pbc = slab.get_cell(), slab.get_pbc()
        slab_in_plane_pbc = in_plane_pbc_mask(slab_cell, slab_pbc, axis)
        slab_use_mic = atoms_has_periodic_cell(slab)
        ads_nums_all = (
            np.concatenate([f.get_atomic_numbers() for f in ads_setup.fragments])
            if (blmin and ads_setup.fragments)
            else np.empty(0, dtype=int)
        )
        ads_blmin_floor_info = (
            _blmin_vs_clash_floor(
                ads_nums_all, blmin, min_distance_factor=min_dist_factor
            )
            if len(ads_nums_all) > 1
            else None
        )

        def _place_on_slab(
            first_pool: _SitePool | None = None,
        ) -> tuple[Atoms, list[str]] | None:
            return place_fragments_on_core(
                empty_core_site_core,
                ads_setup.fragments,
                rng,
                empty_core_ca,
                anchor_index=ads_setup.anchor,
                bond_axis=ads_setup.bond_axis,
                site_candidates=empty_core_sites,
                first_fragment_site_candidates=first_pool,
                clash_atoms_for=lambda cur: (
                    slab if len(cur) == 0 else concatenate_inherit_cell_pbc(slab, cur)
                ),
                initial_mobile=Atoms(cell=slab_cell, pbc=slab_pbc),
                combine_mobile=lambda cur, p: (
                    concatenate_inherit_cell_pbc(cur, p) if len(cur) else p
                ),
                uses_surface=True,
                within_structure_site_counts={},
                batch_site_counts=batch_site_counts,
                max_contact_distance_a=ads_stacking_cutoff,
                surface_normal_axis=axis,
            )

        for _ in range(ads_only_trials):
            placed_mobile: tuple[Atoms, list[str]] | None = None
            if (
                defect_pools is not None
                and config.defect_bias_probability > 0.0
                and rng.random() < config.defect_bias_probability
            ):
                pools_list, pool_probs = defect_pools
                pick = (
                    0
                    if len(pools_list) == 1
                    else int(rng.choice(len(pools_list), p=pool_probs))
                )
                placed_mobile = _place_on_slab(first_pool=pools_list[pick])
            if placed_mobile is None:
                placed_mobile = _place_on_slab()
            if placed_mobile is None:
                if len(ads_setup.fragments) <= 1:
                    break
                continue
            mobile, site_types = placed_mobile
            if len(mobile) == 0:
                continue
            passed, screened_full = _prescreen_deposited_mobile_clashes(
                mobile.get_atomic_numbers(),
                mobile.get_positions(),
                slab_cell,
                slab_in_plane_pbc,
                blmin,
                slab_checker_ads,
                ads_self_mask_pair,
                n_mobile_total=len(mobile),
                min_distance_factor=min_dist_factor,
                blmin_floor_info=ads_blmin_floor_info,
            )
            if not passed:
                continue
            combined = concatenate_inherit_cell_pbc(slab, mobile)
            stamp_site_metadata(combined, site_types=site_types)
            if not _validate_deposited_combined(
                combined,
                n_slab,
                config=config,
                use_mic=slab_use_mic,
                connectivity_factor=connectivity_factor,
                n_core_mobile=0,
                adsorbate_fragment_lengths=ads_setup.effective_fragment_lengths,
                slab_stacking_cutoff_a=ads_stacking_cutoff,
                min_distance_factor=min_dist_factor,
                slab_context=slab_context,
                skip_mobile_self_clash=screened_full,
                reject_label="adsorbate-only deposit",
            ):
                continue
            if _record_site_counts:
                record_atoms_site_types(batch_site_counts, combined)
            return combined
        return None

    # Bare surface_cluster: build gas cluster and drop to contact via 3D ray-cast.
    return _deposit_cluster_with_pose_trials(
        composition,
        slab,
        slab_top,
        blmin,
        rng,
        config,
        slab_context,
        connectivity_factor,
        slab_stacking_cutoff_a=slab_context.stacking_cutoff(
            slab, axis, config, list(composition)
        ),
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


@dataclass(frozen=True)
class _BatchDepositEnv:
    slab: Atoms
    blmin: dict
    rng: Generator
    config: SurfaceSystemConfig
    resolved_ca: ClusterAdsorbateConfig
    connectivity_factor: NormalizedConnectivityFactor
    slab_context: _SlabDepositionContext
    n_jobs: int
    verbosity: int
    plan_kw: dict[str, Any]
    deposit_kw: dict[str, Any]


def _run_unseeded_deposition_batch(
    env: _BatchDepositEnv,
    batch_comp: Sequence[str],
    batch_n: int,
    batch_plan: BatchInitPlan | None,
    *,
    batch_ads_def: AdsorbateDefinition | None = None,
    batch_ads_tmpl: AdsorbatesInput | None = None,
    batch_ca_cfg: ClusterAdsorbateConfig | None = None,
    site_counts_target: dict[str, int] | None = None,
    batch_verbosity: int | None = None,
) -> list[Atoms]:
    """Generate ``batch_n`` deposited structures via bounded per-slot retries."""
    slot_rngs = [create_child_rng(env.rng) for _ in range(batch_n)]
    verb = env.verbosity if batch_verbosity is None else batch_verbosity

    def _build_slot(
        idx: int,
        slot_rng: Generator,
        sc_arg: dict[str, int] | None,
        record_counts: bool,
    ) -> Atoms | None:
        for retry_offset in range(_MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE):
            alloc_idx = idx + retry_offset
            alloc = batch_plan.allocation_for(alloc_idx) if batch_plan else None
            struct = create_deposited_cluster(
                batch_comp,
                env.slab,
                env.blmin,
                create_child_rng(slot_rng),
                env.config,
                adsorbate_definition=batch_ads_def,
                adsorbate_fragment_template=batch_ads_tmpl,
                cluster_adsorbate_config=batch_ca_cfg,
                batch_site_counts=sc_arg,
                plan=batch_plan,
                allocation=alloc,
                allocation_index=alloc_idx,
                verbosity=verb,
                _record_site_counts=record_counts,
                **env.deposit_kw,
            )
            if struct is not None:
                return struct
        return None

    ordered = run_parallel_site_counted_tasks(
        slot_rngs,
        _build_slot,
        n_jobs=env.n_jobs,
        batch_site_counts=site_counts_target,
        thread_name_prefix="scgo_deposit",
        failure_context="generate deposited structure(s)",
    )
    completed = sum(1 for item in ordered if item is not None)
    if completed < batch_n:
        raise SCGORuntimeError(
            f"Could only generate {completed} of {batch_n} deposited structures; "
            "try widening height range or increasing max_placement_attempts."
        )
    return cast(list[Atoms], ordered)


def _run_seeded_deposition_batch(
    env: _BatchDepositEnv,
    n_structures: int,
    adsorbate_definition: AdsorbateDefinition,
    adsorbate_fragment_template: AdsorbatesInput | None,
    *,
    fixed_deposited_core: Atoms | None,
    sites_per_core: int,
    batch_site_counts: dict[str, int] | None,
) -> list[Atoms]:
    """Place adsorbates across seeded/multi-site deposited cores with cached core geometry."""
    setup = _resolve_adsorbate_setup(
        adsorbate_definition,
        adsorbate_fragment_template,
        context="create_deposited_cluster_batch",
    )
    axis = env.config.surface_normal_axis
    core_stacking_cutoff = env.slab_context.stacking_cutoff(
        env.slab, axis, env.config, setup.core_symbols
    )
    slab_checker = (
        _get_cached_slab_clash_checker(env.slab, env.blmin)
        if (env.blmin and len(env.slab) > 0)
        else None
    )
    n_slab_len = len(env.slab)
    core_plan: BatchInitPlan | None = None
    prepared_cores: dict[tuple[Any, ...], tuple[Atoms, _SitePool]] = {}
    prepared_cores_lock = threading.Lock()

    def _prepare_core(core: Atoms) -> tuple[Atoms, _SitePool]:
        key = atoms_geometry_cache_key(core, include_cell=False)
        with prepared_cores_lock:
            entry = prepared_cores.get(key)
        if entry is None:
            core_in_cell = copy_atoms(core)
            core_in_cell.set_cell(env.slab.get_cell())
            core_in_cell.set_pbc(env.slab.get_pbc())
            unwrapped = unwrap_core_for_hull_sites(
                core_in_cell, connectivity_factor=env.connectivity_factor
            )
            exposed = exposed_deposited_core_sites(
                unwrapped, axis, connectivity_factor=env.connectivity_factor
            )
            entry = (unwrapped, exposed)
            with prepared_cores_lock:
                prepared_cores[key] = entry
        return entry

    if fixed_deposited_core is not None:
        _prepare_core(fixed_deposited_core)

    n_initial_cores = 0

    def _build_initial_cores(n_unique: int) -> list[Atoms]:
        nonlocal core_plan, n_initial_cores
        n_initial_cores = max(n_initial_cores, int(n_unique))
        if core_plan is None:
            core_plan = _plan_deposition_batch(
                setup.core_symbols,
                n_unique,
                env.rng,
                env.config,
                adsorbate_definition=None,
                verbosity=env.verbosity,
                **env.plan_kw,
            )
        bare = _run_unseeded_deposition_batch(
            env,
            setup.core_symbols,
            n_unique,
            core_plan,
            batch_ca_cfg=env.resolved_ca,
            batch_verbosity=0,
        )
        cores = [copy_atoms(b[n_slab_len:]) for b in bare]
        for c in cores:
            _prepare_core(c)
        return cores

    retry_cap = _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE

    def _place_on_core(
        base_core: Atoms,
        local_rng: Generator,
        sc_arg: dict[str, int] | None,
        record_counts: bool,
    ) -> Atoms | None:
        core_unwrapped, exposed_sites = _prepare_core(base_core)
        for _ in range(retry_cap):
            placed = _place_adsorbates_on_deposited_core(
                core_unwrapped,
                env.slab,
                setup.fragments,
                setup.anchor,
                setup.bond_axis,
                env.blmin,
                create_child_rng(local_rng),
                env.config,
                env.resolved_ca,
                env.connectivity_factor,
                setup.effective_fragment_lengths,
                sc_arg,
                max_attempts=env.config.max_placement_attempts,
                slab_context=env.slab_context,
                slab_stacking_cutoff_a=core_stacking_cutoff,
                precomputed_core_unwrapped=core_unwrapped,
                precomputed_exposed_sites=exposed_sites,
                slab_checker=slab_checker,
            )
            if placed is not None:
                if record_counts:
                    record_atoms_site_types(sc_arg, placed)
                return placed
        return None

    def _build_fresh_core(extra_idx: int, local_rng: Generator) -> Atoms | None:
        for off in range(_MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE):
            alloc_idx = n_initial_cores + extra_idx + off
            fresh_bare = create_deposited_cluster(
                setup.core_symbols,
                env.slab,
                env.blmin,
                create_child_rng(local_rng),
                env.config,
                adsorbate_definition=None,
                cluster_adsorbate_config=env.resolved_ca,
                plan=core_plan,
                allocation=core_plan.allocation_for(alloc_idx) if core_plan else None,
                allocation_index=alloc_idx,
                verbosity=0,
                **env.deposit_kw,
            )
            if fresh_bare is not None:
                fresh = copy_atoms(fresh_bare[n_slab_len:])
                _prepare_core(fresh)
                return fresh
        return None

    return run_core_seeded_fragment_batch(
        n_structures=n_structures,
        rng=env.rng,
        fixed_core=fixed_deposited_core,
        sites_per_core=sites_per_core,
        build_initial_cores=_build_initial_cores,
        place_on_core=_place_on_core,
        build_fresh_core=_build_fresh_core,
        max_extra_cores=(
            0
            if fixed_deposited_core is not None
            else default_max_extra_cores(n_structures)
        ),
        n_jobs=env.n_jobs,
        batch_site_counts=batch_site_counts,
        thread_name_prefix="scgo_deposit",
        failure_context="generate deposited structure(s) on seeded core(s)",
        error_message_fn=lambda got, target: (
            f"Could only generate {got} of {target} deposited structures "
            "on seeded core(s)."
        ),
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
    adsorbate_fragment_template: AdsorbatesInput | None = None,
    cluster_adsorbate_config: ClusterAdsorbateConfig | None = None,
    batch_site_counts: dict[str, int] | None = None,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    fixed_deposited_core: Atoms | None = None,
    sites_per_core: int = 1,
) -> list[Atoms]:
    """Generate ``n_structures`` deposited structures with one shared init plan."""
    if n_structures <= 0:
        return []

    if fixed_deposited_core is not None:
        _validate_fixed_deposited_core(fixed_deposited_core, adsorbate_definition)

    with batch_init_diagnostics_scope():
        resolved_ca, connectivity_factor = _resolve_deposition_ca_and_cf(
            config, cluster_adsorbate_config
        )
        shared_slab_context = _build_slab_deposition_context(
            slab,
            config.surface_normal_axis,
            config,
            connectivity_factor=connectivity_factor,
        )
        plan_kw: dict[str, Any] = {
            "previous_search_glob": previous_search_glob,
            "target_point_group": target_point_group,
            "symmetry_tol": symmetry_tol,
            "symmetry_rmsd_max": symmetry_rmsd_max,
        }
        env = _BatchDepositEnv(
            slab=slab,
            blmin=blmin,
            rng=rng,
            config=config,
            resolved_ca=resolved_ca,
            connectivity_factor=connectivity_factor,
            slab_context=shared_slab_context,
            n_jobs=resolve_n_jobs(n_jobs),
            verbosity=verbosity,
            plan_kw=plan_kw,
            deposit_kw={
                **plan_kw,
                "slab_context": shared_slab_context,
                "emit_diagnostics": False,
            },
        )
        sites_k = max(1, int(sites_per_core))
        use_multi_site = (
            fixed_deposited_core is None
            and sites_k > 1
            and adsorbate_definition is not None
            and len(adsorbate_definition.core_symbols) > 0
        )

        if adsorbate_definition is not None and (
            fixed_deposited_core is not None or use_multi_site
        ):
            final_results = _run_seeded_deposition_batch(
                env,
                n_structures,
                adsorbate_definition,
                adsorbate_fragment_template,
                fixed_deposited_core=fixed_deposited_core,
                sites_per_core=sites_k,
                batch_site_counts=batch_site_counts,
            )
        else:
            plan = _plan_deposition_batch(
                composition,
                n_structures,
                rng,
                config,
                adsorbate_definition=adsorbate_definition,
                verbosity=verbosity,
                **plan_kw,
            )
            final_results = _run_unseeded_deposition_batch(
                env,
                composition,
                n_structures,
                plan,
                batch_ads_def=adsorbate_definition,
                batch_ads_tmpl=adsorbate_fragment_template,
                batch_ca_cfg=cluster_adsorbate_config,
                site_counts_target=batch_site_counts,
            )
        emit_site_init_diagnostics(n_structures, batch_site_counts, verbosity=verbosity)
    return final_results
