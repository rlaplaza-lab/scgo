"""Place gas-phase cluster seeds onto a slab for global optimization setup."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase_ga.utilities import atoms_too_close, atoms_too_close_two_sets

from scgo.cluster_adsorbate.combine import combine_core_adsorbate
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import resolve_fragment_anchor_and_bond_axis
from scgo.cluster_adsorbate.hierarchical import _stamp_site_metadata
from scgo.cluster_adsorbate.placement import place_fragments_on_core
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    count_site_candidates,
    filter_sites_to_outward,
    get_or_compute_planar_layer_site_candidates,
    get_or_compute_surface_site_candidates,
)
from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import (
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
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.metadata.atoms import get_tag
from scgo.surface.validation import validate_supported_cluster_deposit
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
    bond_thresholds_to_atom,
)
from scgo.utils.combine_atoms import (
    concatenate_inherit_cell_pbc,
    random_rotation_matrix,
    slab_surface_extreme,
    top_layer_indices,
)
from scgo.utils.geometry_math import in_plane_mic_distance_sq
from scgo.utils.logging import get_logger
from scgo.utils.parallel_workers import resolve_n_jobs, resolve_n_jobs_for_tasks
from scgo.utils.phase_logging import format_count_summary
from scgo.utils.site_counts import record_site_type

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


def _slab_surface_layer(
    slab: Atoms, axis: int, thickness: float | None = None
) -> Atoms:
    """Return slab atoms within ``thickness`` of the top along the surface normal.

    ``None`` uses one covalent diameter of the largest slab species.
    """
    pos = slab.get_positions()
    if len(pos) == 0:
        return slab.copy()
    if thickness is None:
        thickness = covalent_surface_layer_thickness(slab.get_chemical_symbols())
    indices = top_layer_indices(pos, axis, thickness=thickness)
    return slab[indices]


def _outward_slab_site_candidates(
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
        sites = get_or_compute_planar_layer_site_candidates(
            site_core,
            surface_normal_axis=axis,
            connectivity_factor=connectivity_factor,
        )
        if count_site_candidates(sites) > 0:
            return sites
    sites = get_or_compute_surface_site_candidates(site_core)
    if count_site_candidates(sites) > 0:
        top_layer_z_min = float(np.min(site_core.get_positions()[:, axis]))
        sites = filter_sites_to_outward(
            sites, axis=axis, top_layer_z_min=top_layer_z_min
        )
    if not has_pbc and count_site_candidates(sites) == 0:
        sites = get_or_compute_planar_layer_site_candidates(
            site_core,
            surface_normal_axis=axis,
            connectivity_factor=connectivity_factor,
        )
    return sites


def _stamp_site_types_on_combined(combined: Atoms, site_types: list[str]) -> None:
    """Stamp adsorbate site-type tags without aliasing another structure's tag bag."""
    if not site_types:
        return
    existing = combined.info.get("key_value_pairs")
    if isinstance(existing, dict):
        combined.info["key_value_pairs"] = dict(existing)
    _stamp_site_metadata(combined, site_types)


def _exposed_deposited_core_sites(
    core_in_cell: Atoms,
    axis: int,
) -> dict[SiteType, list[SurfaceSiteCandidate]]:
    """Core adsorption sites excluding slab-occluded downward normals.

    Lateral perimeter vertices/edges whose free-space 3D hull normal tilts slightly
    toward the support (``-0.55 <= n_axis < 0.15``) are projected into the
    unobstructed upward cone (``n_axis >= 0.15``) so placed adsorbates clear the slab.
    """
    finite_core = core_in_cell.copy()
    finite_core.set_pbc(False)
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
            if nz < -0.55:
                continue
            if nz < 0.15:
                n_vec = np.array(cand.normal, dtype=float, copy=True)
                n_vec[axis] = 0.15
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
) -> Atoms | None:
    """Place adsorbate fragments onto exposed sites of an already-deposited metal core."""
    n_slab = len(slab)
    exposed_sites = _exposed_deposited_core_sites(
        core_in_cell, config.surface_normal_axis
    )
    if count_site_candidates(exposed_sites) == 0:
        return None
    outer_trials = min(max(1, int(max_attempts)), 32)
    for _ in range(outer_trials):
        placed = place_fragments_on_core(
            core_in_cell,
            fragments,
            rng,
            ca,
            anchor_index=anchor,
            bond_axis=bond_axis,
            site_candidates=exposed_sites,
            clash_atoms_for=lambda mob: combine_slab_adsorbate(slab, mob),
            initial_mobile=core_in_cell.copy(),
            combine_mobile=combine_core_adsorbate,
            uses_surface=True,
            batch_site_counts=batch_site_counts,
        )
        if placed is None:
            if len(fragments) <= 1:
                break
            continue
        mobile_full, site_types = placed
        ads_only = mobile_full[len(core_in_cell) :]
        if (
            atoms_too_close_two_sets(ads_only, core_in_cell, blmin)
            or atoms_too_close_two_sets(ads_only, slab, blmin)
            or (len(ads_only) > 1 and atoms_too_close(ads_only, blmin, use_tags=False))
        ):
            continue
        combined = combine_slab_adsorbate(slab, mobile_full)
        _stamp_site_types_on_combined(combined, site_types)
        ok, err = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=config.surface_normal_axis,
            use_mic=bool(config.comparator_use_mic),
            connectivity_factor=connectivity_factor,
            n_core_mobile=len(core_in_cell),
            adsorbate_fragment_lengths=effective_fragment_lengths,
        )
        if ok:
            return combined
        logger.debug(
            "Rejected core-first deposited structure by supported-cluster check: %s",
            err,
        )
    return None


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
        site_core = _slab_surface_layer(slab, axis)
    if precomputed_sites is None:
        precomputed_sites = _outward_slab_site_candidates(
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
        return combine_core_adsorbate(current, placed) if len(current) else placed

    for _ in range(max_placement_attempts):
        within_structure_site_counts: dict[str, int] = {}
        mobile = Atoms()
        mobile.set_cell(slab.get_cell())
        mobile.set_pbc(slab.get_pbc())
        placed_mobile = place_fragments_on_core(
            site_core,
            fragments,
            rng,
            ca,
            anchor_index=anchor,
            bond_axis=resolved_bond_axis,
            site_candidates=precomputed_sites,
            clash_atoms_for=_slab_clash,
            initial_mobile=mobile,
            combine_mobile=_combine_mobile,
            uses_surface=True,
            within_structure_site_counts=within_structure_site_counts,
            batch_site_counts=batch_site_counts,
        )
        if placed_mobile is None:
            continue
        mobile, site_types = placed_mobile
        if len(mobile) > 0:
            combined = combine_slab_adsorbate(slab, mobile)
            _stamp_site_types_on_combined(combined, site_types)
            return combined
    return None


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
    atom_pos = slab_positions[atom_idx]

    offset_scale = cluster_radius * 0.1
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    dx = offset_scale * np.cos(angle)
    dy = offset_scale * np.sin(angle)

    shift = np.zeros(3, dtype=float)
    shift[in_plane[0]] = atom_pos[in_plane[0]] + dx
    shift[in_plane[1]] = atom_pos[in_plane[1]] + dy
    return shift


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
    if cluster_radius is not None and cluster_radius > 0:
        return _in_plane_translation_near_slab_atom(
            slab,
            axis,
            rng,
            cluster_radius,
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
    """Slab top-layer data, intrinsic defect/dopant site prior, and height-bound cache."""

    connectivity_factor: NormalizedConnectivityFactor
    top_idx: tuple[int, ...]
    top_symbols: tuple[str, ...]
    top_radii: np.ndarray
    all_radii: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    defect_weights: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    _height_bounds: dict[str, tuple[float, float]] = field(
        default_factory=dict, compare=False, repr=False
    )

    def height_bounds(self, bottom_symbol: str) -> tuple[float, float]:
        """Steric floor and bond-limit ceiling for ``bottom_symbol`` over the top layer."""
        cached = self._height_bounds.get(bottom_symbol)
        if cached is not None:
            return cached
        r_bottom = get_covalent_radius(bottom_symbol)
        bond_limits = bond_thresholds_to_atom(
            self.top_radii,
            self.top_symbols,
            r_bottom,
            bottom_symbol,
            self.connectivity_factor,
        )
        steric = (r_bottom + self.top_radii) * BLMIN_RATIO_DEFAULT
        h_min = float(np.min(steric))
        h_max = float(np.max(bond_limits)) if bond_limits.size else h_min
        self._height_bounds[bottom_symbol] = (h_min, h_max)
        return h_min, h_max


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

    # Majority chemical element on top layer
    counts: dict[str, int] = {}
    for s in top_syms:
        counts[s] = counts.get(s, 0) + 1
    majority_sym = max(counts, key=lambda k: counts[k])
    is_dopant = np.array(
        [1.0 if s != majority_sym else 0.0 for s in top_syms], dtype=float
    )
    under_coord = np.maximum(0.0, median_cn - cn)
    return 1.0 + 2.0 * under_coord + 1.5 * is_dopant


def _build_slab_deposition_context(
    slab: Atoms,
    axis: int,
    config: SurfaceSystemConfig,
    *,
    connectivity_factor: NormalizedConnectivityFactor | None = None,
) -> _SlabDepositionContext:
    """Top-layer symbols/radii and intrinsic site weights for ``slab``."""
    slab_symbols = slab.get_chemical_symbols()
    all_radii = np.array(
        [get_covalent_radius(sym) for sym in slab_symbols], dtype=float
    )
    top_idx: list[int] = []
    if slab_symbols:
        thickness = covalent_surface_layer_thickness(slab_symbols)
        top_idx = top_layer_indices(slab.get_positions(), axis, thickness=thickness)
    top_symbols = tuple(slab_symbols[i] for i in top_idx)
    top_radii = all_radii[top_idx] if top_idx else np.empty(0, dtype=float)
    cf = (
        connectivity_factor
        if connectivity_factor is not None
        else normalize_connectivity_factor(config.structure_connectivity_factor)
    )
    defect_weights = _compute_intrinsic_top_site_weights(slab, top_idx, axis, cf)
    return _SlabDepositionContext(
        connectivity_factor=cf,
        top_idx=tuple(top_idx),
        top_symbols=top_symbols,
        top_radii=top_radii,
        all_radii=all_radii,
        defect_weights=defect_weights,
    )


def _ray_cast_drop_interval(
    base_positions: np.ndarray,
    cluster_symbols: list[str],
    cluster_radii: np.ndarray,
    slab: Atoms,
    slab_top: float,
    axis: int,
    slab_context: _SlabDepositionContext,
) -> tuple[float, float]:
    """Exact 3D vertical ray-sphere interval ``[dz_floor, dz_ceil]`` above ``slab_top``.

    ``base_positions`` is shifted so ``min(base_positions[:, axis]) == slab_top``.
    Any vertical offset ``dz in [dz_floor, dz_ceil]`` yields ``min(placed[:, axis])
    == slab_top + dz`` with guaranteed 3D non-clashing clearance against all slab
    atoms and guaranteed covalent contact with at least one top-layer slab atom
    (whenever ``dz_floor <= dz_ceil``).
    """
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

    bottom_i = int(np.argmin(base_positions[:, axis]))
    h_min_1d, h_max_1d = slab_context.height_bounds(cluster_symbols[bottom_i])

    if bool(np.any(hit_clash)):
        z_diff = slab_pos[None, :, axis] - z0[:, None]
        lift = z_diff[hit_clash] + np.sqrt(
            np.maximum(0.0, d_min_sq[hit_clash] - d_xy_sq[hit_clash])
        )
        dz_floor = max(h_min_1d, float(np.max(lift)))
    else:
        dz_floor = h_min_1d

    top_idx = list(slab_context.top_idx)
    if top_idx:
        d_xy_top_sq = d_xy_sq[:, top_idx]
        d_bond_top = bond_threshold_cross_matrix(
            cluster_radii,
            cluster_symbols,
            slab_context.top_radii,
            slab_context.top_symbols,
            slab_context.connectivity_factor,
        )
        d_bond_sq = d_bond_top * d_bond_top
        hit_bond = d_xy_top_sq <= d_bond_sq
        if bool(np.any(hit_bond)):
            z_top_diff = slab_pos[top_idx, axis][None, :] - z0[:, None]
            reach = z_top_diff[hit_bond] + np.sqrt(
                np.maximum(0.0, d_bond_sq[hit_bond] - d_xy_top_sq[hit_bond])
            )
            dz_ceil = float(np.max(reach))
        else:
            dz_ceil = max(dz_floor, h_max_1d)
    else:
        dz_ceil = max(dz_floor, h_max_1d)

    return dz_floor, dz_ceil


def _place_cluster_above_slab(
    cluster_positions: np.ndarray,
    slab: Atoms,
    slab_top: float,
    axis: int,
    rng: Generator,
    config: SurfaceSystemConfig,
    cluster_atomic_numbers: np.ndarray | None = None,
    *,
    slab_context: _SlabDepositionContext | None = None,
) -> np.ndarray:
    """Rotate/translate centered cluster positions into a deposited position.

    Args:
        cluster_positions: Centered cluster positions (will be rotated/translated).
        slab: The slab atoms.
        slab_top: Maximum coordinate of slab atoms along ``axis``.
        axis: Surface normal axis index (0, 1, or 2).
        rng: Random number generator.
        config: Surface system configuration.
        cluster_atomic_numbers: Atomic numbers of the cluster. Required. The
            height window is the steric floor through the bond cutoff of the
            lowest atom against the top layer, intersected with the config
            heights.
        slab_context: Optional precomputed top-layer data; built when omitted.

    Returns:
        Rotated and translated cluster positions.
    """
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

    raw_vacancies = slab.info.get("vacancies_cartesian_angstrom")
    vacancy_pool = (
        list(raw_vacancies)
        if isinstance(raw_vacancies, Sequence)
        and not isinstance(raw_vacancies, (str, bytes))
        and len(raw_vacancies) > 0
        else None
    )
    defect_pos = (
        vacancy_pool[0]
        if vacancy_pool is not None
        else slab.info.get("vacancy_cartesian_angstrom")
    )
    if (
        config.defect_bias_probability > 0.0
        and defect_pos is not None
        and rng.random() < config.defect_bias_probability
    ):
        if vacancy_pool is not None and len(vacancy_pool) > 1:
            defect_pos = vacancy_pool[int(rng.integers(0, len(vacancy_pool)))]
        in_plane = [i for i in range(3) if i != axis]
        shift = np.zeros(3, dtype=float)
        shift[in_plane[0]] = defect_pos[in_plane[0]]
        shift[in_plane[1]] = defect_pos[in_plane[1]]

        offset_scale = max(cluster_radius * 0.1, 0.2)
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        shift[in_plane[0]] += offset_scale * np.cos(angle)
        shift[in_plane[1]] += offset_scale * np.sin(angle)

        translated_positions = rotated_positions + shift
    else:
        use_intrinsic_bias = (
            config.defect_bias_probability > 0.0
            and defect_pos is None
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

    h_min, h_max = _ray_cast_drop_interval(
        translated_positions,
        cluster_symbols,
        cluster_radii,
        slab,
        slab_top,
        axis,
        slab_context,
    )
    if config.adsorption_height_min is not None:
        h_min = max(h_min, float(config.adsorption_height_min))
    if config.adsorption_height_max is not None:
        h_max = min(h_max, float(config.adsorption_height_max))
    if h_max < h_min:
        h_max = h_min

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
        eff_max = eff_min
    if eff_min == ca.height_min and eff_max == ca.height_max:
        return ca
    return replace(ca, height_min=eff_min, height_max=eff_max)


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
    fixed_deposited_core: Atoms | None = None,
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
            empty_core_site_core = _slab_surface_layer(slab, axis)
            empty_core_sites = _outward_slab_site_candidates(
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
        if adsorbate_definition is None or not core_symbols:
            raise SCGOValidationError(
                "fixed_deposited_core requires an adsorbate_definition with non-empty core_symbols."
            )
        if list(fixed_deposited_core.get_chemical_symbols()) != core_symbols:
            raise SCGOValidationError(
                f"fixed_deposited_core symbols {fixed_deposited_core.get_chemical_symbols()} "
                f"do not match core_symbols {core_symbols}."
            )
        assert core_ads_fragments is not None
        core_in_cell = fixed_deposited_core.copy()
        core_in_cell.set_cell(slab.get_cell())
        core_in_cell.set_pbc(slab.get_pbc())
        return _place_adsorbates_on_deposited_core(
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
        )

    # Deposit-core-first for surface_cluster_adsorbate: build bare metal core,
    # land it onto the slab via analytical 3D ray-cast, then place fragments onto
    # the exposed outward sites of (slab + deposited_core). Redraw a fresh core
    # seed every _POSE_TRIALS_PER_GAS_SEED failed pose attempts (bounded).
    if adsorbate_definition is not None and len(core_symbols) > 0:
        assert core_ads_fragments is not None

        def _draw_core_seed(*, emit: bool) -> tuple[np.ndarray, np.ndarray]:
            seed_core = create_initial_cluster(
                core_symbols,
                vacuum=config.cluster_init_vacuum,
                rng=rng,
                previous_search_glob=previous_search_glob,
                mode=config.init_mode,
                plan=plan,
                allocation=allocation,
                emit_diagnostics=emit,
                verbosity=verbosity,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
            )
            nums = seed_core.get_atomic_numbers()
            centered = seed_core.get_positions().copy()
            centered -= np.mean(centered, axis=0)
            return nums, centered

        core_nums, core_centered = _draw_core_seed(emit=emit_diagnostics)
        seed_draws = 1

        for attempt in range(config.max_placement_attempts):
            if (
                attempt > 0
                and attempt % _POSE_TRIALS_PER_GAS_SEED == 0
                and seed_draws < _MAX_GAS_SEED_DRAWS
            ):
                core_nums, core_centered = _draw_core_seed(emit=False)
                seed_draws += 1
            dep_core_pos = _place_cluster_above_slab(
                cluster_positions=core_centered.copy(),
                slab=slab,
                slab_top=slab_top,
                axis=axis,
                rng=rng,
                config=config,
                cluster_atomic_numbers=core_nums,
                slab_context=slab_context,
            )
            core_in_cell = Atoms(
                numbers=core_nums,
                positions=dep_core_pos,
                cell=slab.get_cell(),
                pbc=slab.get_pbc(),
            )
            if atoms_too_close(core_in_cell, blmin, use_tags=False):
                continue
            if atoms_too_close_two_sets(core_in_cell, slab, blmin):
                continue
            ok_core, _ = validate_supported_cluster_deposit(
                combine_slab_adsorbate(slab, core_in_cell),
                n_slab,
                surface_normal_axis=config.surface_normal_axis,
                use_mic=bool(config.comparator_use_mic),
                connectivity_factor=connectivity_factor,
                n_core_mobile=None,
                adsorbate_fragment_lengths=None,
            )
            if not ok_core:
                continue
            placed_combined = _place_adsorbates_on_deposited_core(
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
                max_attempts=1,
            )
            if placed_combined is not None:
                return placed_combined
        return None

    # Adsorbate-only on invariant slab sites (no metal core).
    if adsorbate_definition is not None:
        assert empty_core_fragments is not None
        ads_only_trials = min(max(1, int(config.max_placement_attempts)), 64)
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
            )
            if combined is None:
                if len(empty_core_fragments) <= 1:
                    break
                continue
            mobile = combined[n_slab:]
            if atoms_too_close(mobile, blmin, use_tags=False):
                continue
            if atoms_too_close_two_sets(mobile, slab, blmin):
                continue
            ok, err = validate_supported_cluster_deposit(
                combined,
                n_slab,
                surface_normal_axis=config.surface_normal_axis,
                use_mic=bool(config.comparator_use_mic),
                connectivity_factor=connectivity_factor,
                n_core_mobile=0,
                adsorbate_fragment_lengths=effective_fragment_lengths,
                validation=StructureValidationPolicy(
                    allow_cluster_fragmentation=True,
                    allow_adsorbate_surface_detachment=True,
                ),
            )
            if not ok:
                logger.debug(
                    "Rejected adsorbate-only deposit by supported-cluster check: %s",
                    err,
                )
                continue
            return combined
        return None

    # Bare surface_cluster (no adsorbate_definition): build gas cluster and
    # sample poses via analytical 3D ray-cast drop-to-contact, redrawing a fresh
    # gas seed periodically if a seed cannot land cleanly.
    def _draw_bare_seed(*, emit: bool) -> tuple[np.ndarray, np.ndarray]:
        seed_atoms = create_initial_cluster(
            list(composition),
            vacuum=config.cluster_init_vacuum,
            rng=rng,
            previous_search_glob=previous_search_glob,
            mode=config.init_mode,
            plan=plan,
            allocation=allocation,
            emit_diagnostics=emit,
            verbosity=verbosity,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
        )
        nums = seed_atoms.get_atomic_numbers()
        centered = seed_atoms.get_positions().copy()
        centered -= np.mean(centered, axis=0)
        return nums, centered

    atomic_numbers, cluster_positions = _draw_bare_seed(emit=emit_diagnostics)
    seed_draws = 1

    for attempt in range(config.max_placement_attempts):
        if (
            attempt > 0
            and attempt % _POSE_TRIALS_PER_GAS_SEED == 0
            and seed_draws < _MAX_GAS_SEED_DRAWS
        ):
            atomic_numbers, cluster_positions = _draw_bare_seed(emit=False)
            seed_draws += 1
        deposited_positions = _place_cluster_above_slab(
            cluster_positions=cluster_positions.copy(),
            slab=slab,
            slab_top=slab_top,
            axis=axis,
            rng=rng,
            config=config,
            cluster_atomic_numbers=atomic_numbers,
            slab_context=slab_context,
        )

        adsorbate = Atoms(
            numbers=atomic_numbers,
            positions=deposited_positions,
            cell=slab.get_cell(),
            pbc=slab.get_pbc(),
        )

        if atoms_too_close(adsorbate, blmin, use_tags=False):
            continue
        if atoms_too_close_two_sets(adsorbate, slab, blmin):
            continue

        combined = combine_slab_adsorbate(slab, adsorbate)
        ok, err = validate_supported_cluster_deposit(
            combined,
            n_slab,
            surface_normal_axis=config.surface_normal_axis,
            use_mic=bool(config.comparator_use_mic),
            connectivity_factor=connectivity_factor,
            n_core_mobile=None,
            adsorbate_fragment_lengths=None,
        )
        if not ok:
            logger.debug(
                "Rejected deposited structure by supported-cluster check: %s", err
            )
            continue
        return combined

    logger.debug(
        "Exhausted max_placement_attempts=%s in create_deposited_cluster",
        config.max_placement_attempts,
    )
    return None


def _plan_deposition_batch(
    composition: Sequence[str],
    n_structures: int,
    rng: Generator,
    config: SurfaceSystemConfig,
    *,
    previous_search_glob: str,
    adsorbate_definition: AdsorbateDefinition | None,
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
    max_outer_attempts = n_structures * _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE
    reset_init_diagnostics()
    plan = _plan_deposition_batch(
        composition,
        n_structures,
        rng,
        config,
        previous_search_glob=previous_search_glob,
        adsorbate_definition=adsorbate_definition,
    )
    _resolved_ca, connectivity_factor = _resolve_deposition_ca_and_cf(
        config, cluster_adsorbate_config
    )
    shared_slab_context = _build_slab_deposition_context(
        slab,
        config.surface_normal_axis,
        config,
        connectivity_factor=connectivity_factor,
    )
    # Pre-populate height bounds before worker threads read shared_slab_context.
    if shared_slab_context.top_symbols:
        all_syms = {str(s) for s in composition}
        if adsorbate_definition is not None:
            all_syms.update(str(s) for s in adsorbate_definition.core_symbols)
            all_syms.update(str(s) for s in adsorbate_definition.adsorbate_symbols)
        for sym in all_syms:
            shared_slab_context.height_bounds(sym)

    def _emit_batch_summary() -> None:
        site_summary = (
            format_count_summary(batch_site_counts) if batch_site_counts else ""
        )
        emit_init_diagnostics(
            n_structures,
            verbosity=verbosity,
            extra=f"site types {site_summary}" if site_summary else "",
        )

    sites_k = max(1, int(sites_per_core))
    use_multi_site = (
        fixed_deposited_core is None
        and sites_k > 1
        and adsorbate_definition is not None
        and len(adsorbate_definition.core_symbols) > 0
    )
    if fixed_deposited_core is not None or use_multi_site:
        if fixed_deposited_core is not None:
            deposited_cores = [fixed_deposited_core] * n_structures
        else:
            assert adsorbate_definition is not None
            core_syms = [str(s) for s in adsorbate_definition.core_symbols]
            n_unique_cores = max(1, (n_structures + sites_k - 1) // sites_k)
            bare_deposits = create_deposited_cluster_batch(
                core_syms,
                slab,
                blmin,
                n_unique_cores,
                rng,
                config,
                previous_search_glob=previous_search_glob,
                n_jobs=n_jobs,
                adsorbate_definition=None,
                verbosity=0,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
            )
            n_slab_len = len(slab)
            deposited_cores = [
                b[n_slab_len:].copy() for b in bare_deposits for _ in range(sites_k)
            ][:n_structures]

        common_dep_kwargs: dict[str, Any] = {
            "previous_search_glob": previous_search_glob,
            "adsorbate_definition": adsorbate_definition,
            "adsorbate_fragment_template": adsorbate_fragment_template,
            "cluster_adsorbate_config": cluster_adsorbate_config,
            "batch_site_counts": batch_site_counts,
            "slab_context": shared_slab_context,
            "emit_diagnostics": False,
            "verbosity": verbosity,
            "target_point_group": target_point_group,
            "symmetry_tol": symmetry_tol,
        }
        out_seeded: list[Atoms] = []
        retry_cap = (
            _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE
            if fixed_deposited_core is not None
            else _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE * 2
        )
        for base_core in deposited_cores:
            placed_struct: Atoms | None = None
            for _ in range(retry_cap):
                child_rng = np.random.default_rng(
                    rng.integers(0, 2**63 - 1, dtype=np.int64)
                )
                placed_struct = create_deposited_cluster(
                    composition,
                    slab,
                    blmin,
                    child_rng,
                    config,
                    fixed_deposited_core=base_core,
                    **common_dep_kwargs,
                )
                if placed_struct is not None:
                    break
            if placed_struct is None:
                raise SCGORuntimeError(
                    f"Could only generate {len(out_seeded)} of {n_structures} "
                    "deposited structures on seeded core(s)."
                )
            record_site_type(
                batch_site_counts, get_tag(placed_struct, "adsorbate_site_type")
            )
            out_seeded.append(placed_struct)
        _emit_batch_summary()
        return out_seeded

    if n_jobs == 1:
        out: list[Atoms] = []
        attempts = 0
        shared_site_counts = batch_site_counts

        while len(out) < n_structures and attempts < max_outer_attempts:
            attempts += 1
            child_rng = np.random.default_rng(
                rng.integers(0, 2**63 - 1, dtype=np.int64)
            )
            allocation = plan.allocation_for(len(out)) if plan is not None else None
            struct = create_deposited_cluster(
                composition,
                slab,
                blmin,
                child_rng,
                config,
                previous_search_glob=previous_search_glob,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_template=adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                batch_site_counts=shared_site_counts,
                plan=plan,
                allocation=allocation,
                slab_context=shared_slab_context,
                emit_diagnostics=False,
                verbosity=verbosity,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
            )
            if struct is not None:
                record_site_type(
                    shared_site_counts, get_tag(struct, "adsorbate_site_type")
                )
                out.append(struct)
        if len(out) < n_structures:
            raise SCGORuntimeError(
                f"Could only generate {len(out)} of {n_structures} deposited structures; "
                "try widening height range or increasing max_placement_attempts."
            )
        _emit_batch_summary()
        return out

    # Parallel: precompute deterministic per-task seeds on the main thread and
    # pass an immutable snapshot of batch_site_counts so worker results never
    # race or depend on thread scheduling order.
    per_worker_limit = _MAX_BATCH_OUTER_RETRIES_PER_STRUCTURE
    task_seeds = [
        int(rng.integers(0, 2**63 - 1, dtype=np.int64)) for _ in range(n_structures)
    ]
    initial_site_counts = (
        dict(batch_site_counts) if batch_site_counts is not None else None
    )

    def _build_structure_with_seed(task_seed: int, task_idx: int) -> Atoms:
        task_rng = np.random.default_rng(task_seed)
        allocation = plan.allocation_for(task_idx) if plan is not None else None
        for _ in range(per_worker_limit):
            child_rng = np.random.default_rng(
                task_rng.integers(0, 2**63 - 1, dtype=np.int64)
            )
            structure = create_deposited_cluster(
                composition,
                slab,
                blmin,
                child_rng,
                config,
                previous_search_glob=previous_search_glob,
                adsorbate_definition=adsorbate_definition,
                adsorbate_fragment_template=adsorbate_fragment_template,
                cluster_adsorbate_config=cluster_adsorbate_config,
                batch_site_counts=initial_site_counts,
                plan=plan,
                allocation=allocation,
                slab_context=shared_slab_context,
                emit_diagnostics=False,
                verbosity=verbosity,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
            )
            if structure is not None:
                return structure
        raise SCGORuntimeError(
            "Could not generate deposited structure in parallel worker; "
            "try widening height range or increasing max_placement_attempts."
        )

    workers = resolve_n_jobs_for_tasks(n_jobs, n_structures)
    ordered_results: list[Atoms | None] = [None] * n_structures
    failures: dict[int, str] = {}
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="scgo_deposit"
    ) as ex:
        futures = {
            ex.submit(_build_structure_with_seed, seed, idx): idx
            for idx, seed in enumerate(task_seeds)
        }
        first_failure: BaseException | None = None
        for future in as_completed(futures):
            idx = futures[future]
            try:
                ordered_results[idx] = future.result()
            except Exception as exc:
                # Failures are aggregated and re-raised as SCGORuntimeError below.
                failures[idx] = f"{type(exc).__name__}: {exc}"
                if first_failure is None:
                    first_failure = exc
    if failures:
        raise SCGORuntimeError(
            f"Failed to generate {len(failures)} deposited structure(s) "
            f"(indexes {sorted(failures.keys())}): {failures}"
        ) from first_failure
    if any(result is None for result in ordered_results):
        raise SCGORuntimeError("Parallel batch returned too few structures")
    final_results = cast(list[Atoms], ordered_results)
    if batch_site_counts is not None:
        for structure in final_results:
            record_site_type(
                batch_site_counts, get_tag(structure, "adsorbate_site_type")
            )
    _emit_batch_summary()
    return final_results
