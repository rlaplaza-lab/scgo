"""Place molecular fragments near the surface of a gas-phase cluster."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.cluster_adsorbate.combine import combine_core_adsorbate
from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    get_or_compute_surface_site_candidates,
)
from scgo.cluster_adsorbate.validation import validate_combined_cluster_structure
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import build_blmin_from_zs, get_covalent_radius
from scgo.initialization.geometry_helpers import _should_check_connectivity
from scgo.initialization.initialization_config import BLMIN_RATIO_DEFAULT
from scgo.initialization.steric_scoring import steric_deficit_two_sets
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.geometry_math import (
    normalize_or,
    random_rotation_matrix,
    random_unit_vector,
    rotation_matrix_a_to_b,
    rotation_matrix_axis_angle,
)
from scgo.utils.geometry_math import (
    pairwise_distances as _geom_pairwise_distances,
)
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_RANKED_CANDIDATES_PER_ATTEMPT = 12
_SITE_TYPES: tuple[SiteType, ...] = ("vertex", "edge", "facet")


@dataclass(frozen=True)
class _PlacementTrial:
    site_type: str
    selected_type: SiteType | None
    n_dir: np.ndarray
    anchor_surf: np.ndarray
    height: float


def _intersect_height_window(
    floor: float,
    ceiling: float,
    cfg_min: float | None,
    cfg_max: float | None,
) -> tuple[float, float]:
    """Intersect optional user bounds with ``[floor, ceiling]``."""
    height_min = floor if cfg_min is None else min(ceiling, max(floor, float(cfg_min)))
    height_max = (
        ceiling if cfg_max is None else max(floor, min(ceiling, float(cfg_max)))
    )
    if height_max < height_min:
        height_max = height_min
    return height_min, height_max


def _pair_height_bounds(
    anchor_sym: str,
    r_anchor: float,
    site_sym: str,
    spec: NormalizedConnectivityFactor,
) -> tuple[float, float]:
    """Steric floor and bond-threshold ceiling for ``(anchor_sym, site_sym)``."""
    r_site = get_covalent_radius(site_sym)
    floor = (r_anchor + r_site) * BLMIN_RATIO_DEFAULT
    ceiling = max(
        floor,
        pair_bond_threshold(r_anchor, r_site, anchor_sym, site_sym, spec),
    )
    return float(floor), float(ceiling)


def radii_derived_height_bounds(
    fragment_template: Atoms,
    core: Atoms,
    anchor_index: int,
    *,
    site_index: int | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[float, float]:
    """Height window from the anchor atom and one core site atom.

    The floor is the steric scale times the covalent sum. The ceiling is that
    pair's bond threshold. When ``site_index`` is omitted the core atom farthest
    from the center of mass is used.
    """
    if len(fragment_template) == 0:
        raise SCGOValidationError("fragment_template must contain at least one atom")
    if not (0 <= anchor_index < len(fragment_template)):
        raise SCGOValidationError(
            f"anchor_index={anchor_index} invalid for fragment with "
            f"{len(fragment_template)} atoms"
        )
    if len(core) == 0:
        raise SCGOValidationError("core must contain at least one atom")
    anchor_sym = fragment_template.get_chemical_symbols()[anchor_index]
    r_anchor = get_covalent_radius(anchor_sym)
    if site_index is None:
        positions = core.get_positions()
        com = np.mean(positions, axis=0)
        resolved_site_index = int(np.argmax(np.linalg.norm(positions - com, axis=1)))
    else:
        resolved_site_index = int(site_index)
        if not (0 <= resolved_site_index < len(core)):
            raise SCGOValidationError(
                f"site_index={site_index} invalid for core with {len(core)} atoms"
            )
    return _pair_height_bounds(
        anchor_sym,
        r_anchor,
        core.get_chemical_symbols()[resolved_site_index],
        normalize_connectivity_factor(connectivity_factor),
    )


def _select_site_type(
    available_types: list[SiteType],
    rng: Generator,
    within_structure_site_counts: dict[str, int] | None,
    batch_site_counts: dict[str, int] | None,
) -> SiteType:
    """Select site class with anti-repetition weighting."""
    if len(available_types) == 1:
        return available_types[0]
    weights: list[float] = []
    for st in available_types:
        local = (
            0
            if within_structure_site_counts is None
            else int(within_structure_site_counts.get(st, 0))
        )
        batch = 0 if batch_site_counts is None else int(batch_site_counts.get(st, 0))
        weights.append(1.0 / (1.0 + local + batch))
    probs = np.asarray(weights, dtype=float)
    probs /= float(np.sum(probs))
    idx = int(rng.choice(len(available_types), p=probs))
    return available_types[idx]


def _build_fragment_positions(
    base_frag_pos: np.ndarray,
    n_frag: int,
    n_dir: np.ndarray,
    target: np.ndarray,
    bond_axis: tuple[int, int] | None,
    rng: Generator,
    random_spin: bool,
    *,
    outward_vec: np.ndarray | None = None,
    spin_angle: float | None = None,
) -> np.ndarray | None:
    pos = base_frag_pos.copy()
    if n_frag > 1:
        align_vec: np.ndarray | None = None
        if bond_axis is not None:
            ia, ja = bond_axis
            v = pos[ja] - pos[ia]
            vn = float(np.linalg.norm(v))
            if vn < 1e-10:
                return None
            align_vec = v / vn
        elif outward_vec is not None:
            align_vec = outward_vec

        if align_vec is not None:
            r_align = rotation_matrix_a_to_b(align_vec, n_dir)
            pos = (r_align @ pos.T).T
            if spin_angle is not None and float(np.linalg.norm(n_dir)) >= 1e-14:
                r_spin = rotation_matrix_axis_angle(n_dir, float(spin_angle))
                pos = (r_spin @ pos.T).T
            elif random_spin and float(np.linalg.norm(n_dir)) >= 1e-14:
                r_spin = rotation_matrix_axis_angle(
                    n_dir, float(rng.uniform(0.0, 2.0 * np.pi))
                )
                pos = (r_spin @ pos.T).T
        else:
            r_rand = random_rotation_matrix(rng)
            pos = (r_rand @ pos.T).T
    pos += target
    return pos


def _known_site_index(
    candidate: SurfaceSiteCandidate, site_pos: np.ndarray
) -> int | None:
    idx = candidate.site_index
    if idx is None or not (0 <= idx < len(site_pos)):
        return None
    if not np.array_equal(site_pos[idx], candidate.anchor):
        return None
    return int(idx)


def _precompute_atom_height_bounds(
    anchor_sym: str,
    r_anchor: float,
    site_symbols: Sequence[str],
    spec: NormalizedConnectivityFactor,
    cfg_min: float | None,
    cfg_max: float | None,
) -> list[tuple[float, float]]:
    """Precompute ``(height_min, height_max)`` for each site atom."""
    by_symbol: dict[str, tuple[float, float]] = {}
    out: list[tuple[float, float]] = []
    for site_sym in site_symbols:
        bounds = by_symbol.get(site_sym)
        if bounds is None:
            floor, ceiling = _pair_height_bounds(anchor_sym, r_anchor, site_sym, spec)
            bounds = _intersect_height_window(floor, ceiling, cfg_min, cfg_max)
            by_symbol[site_sym] = bounds
        out.append(bounds)
    return out


def _pythagorean_site_height_bounds(
    cand: SurfaceSiteCandidate,
    site_pos: np.ndarray,
    pair_bounds: tuple[float, float],
    cfg_min: float | None,
    cfg_max: float | None,
    *,
    site_dists: np.ndarray | None = None,
) -> tuple[float, float]:
    """Convert 3D atom-pair distance window ``[d_min, d_max]`` to perpendicular site height.

    For bridge (``edge``) and hollow (``facet``) sites at lateral offset ``R_site``
    from the coordinating vertex atoms, true 3D vertex distances satisfy
    ``h_perp = sqrt(max(0, d_3d^2 - R_site^2))``. Explicit user ``cfg_min``/``cfg_max``
    perpendicular height bounds are honored within the pair ceiling ``d_max``.
    """
    d_min, d_max = pair_bounds
    if cand.site_type == "vertex" or len(site_pos) == 0:
        return _intersect_height_window(d_min, d_max, cfg_min, cfg_max)
    dists = (
        site_dists
        if site_dists is not None
        else np.linalg.norm(site_pos - cand.anchor, axis=1)
    )
    r_site = float(np.min(dists))
    d_ceil_3d = max(d_min, 0.95 * d_max)
    if r_site <= 1e-6 or r_site >= d_ceil_3d * 0.98:
        return _intersect_height_window(d_min, d_max, cfg_min, cfg_max)
    perp_floor = float(
        np.sqrt(max((0.35 * d_min) ** 2, d_min * d_min - r_site * r_site))
    )
    perp_ceil = float(
        np.sqrt(max(perp_floor * perp_floor, d_ceil_3d * d_ceil_3d - r_site * r_site))
    )
    low = perp_floor if cfg_min is None else min(d_max, max(perp_floor, float(cfg_min)))
    high = (
        perp_ceil
        if cfg_max is None
        else max(perp_floor, min(perp_ceil, float(cfg_max)))
    )
    if high < low:
        high = low
    return low, high


def _generate_placement_trials(
    rng: Generator,
    available_types: list[SiteType],
    prepared_candidates: dict[
        SiteType, list[tuple[SurfaceSiteCandidate, tuple[float, float]]]
    ],
    site_pos: np.ndarray,
    relative_site_pos: np.ndarray,
    atom_height_bounds: Sequence[tuple[float, float]],
    within_structure_site_counts: dict[str, int] | None,
    batch_site_counts: dict[str, int] | None,
    n_trials: int,
    occupied_anchors: Sequence[np.ndarray] | None = None,
    *,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> list[_PlacementTrial]:
    trials: list[_PlacementTrial] = []
    occ_arr = (
        np.vstack(occupied_anchors)
        if occupied_anchors and len(occupied_anchors) > 0
        else None
    )
    for _ in range(n_trials):
        site_type: str
        selected_type: SiteType | None
        if available_types:
            picked = _select_site_type(
                available_types=available_types,
                rng=rng,
                within_structure_site_counts=within_structure_site_counts,
                batch_site_counts=batch_site_counts,
            )
            selected_type = picked
            entries = prepared_candidates[picked]
            if occ_arr is not None and len(entries) > 1:
                anchors = np.array([e[0].anchor for e in entries], dtype=float)
                d_occ = _geom_pairwise_distances(
                    anchors,
                    occ_arr,
                    cell=cell,
                    pbc=pbc,
                    use_mic=use_mic,
                )
                min_d = np.min(d_occ, axis=1)
                w = np.square(np.maximum(min_d, 0.05))
                w_sum = float(np.sum(w))
                chosen_idx = (
                    int(rng.choice(len(entries), p=w / w_sum))
                    if w_sum > 0.0
                    else int(rng.integers(0, len(entries)))
                )
            else:
                chosen_idx = int(rng.integers(0, len(entries)))
            chosen, (height_min, height_max) = entries[chosen_idx]
            n_dir = chosen.normal
            anchor_surf = chosen.anchor
            site_type = picked
        else:
            selected_type = None
            site_type = "directional_fallback"
            n_dir = random_unit_vector(rng)
            site_index = int(np.argmax(relative_site_pos @ n_dir))
            anchor_surf = site_pos[site_index].copy()
            height_min, height_max = atom_height_bounds[site_index]
        height = (
            float(rng.uniform(height_min, height_max))
            if height_max > height_min
            else height_min
        )
        trials.append(
            _PlacementTrial(
                site_type=site_type,
                selected_type=selected_type,
                n_dir=n_dir,
                anchor_surf=anchor_surf,
                height=height,
            )
        )
    return trials


def _bonded_substituents(
    fragment: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> list[int]:
    if not (0 <= anchor_index < len(fragment)):
        raise SCGOValidationError(
            f"anchor_index={anchor_index} invalid for fragment with "
            f"{len(fragment)} atoms"
        )
    if len(fragment) < 2:
        return []
    spec = normalize_connectivity_factor(connectivity_factor)
    symbols = fragment.get_chemical_symbols()
    positions = fragment.get_positions()
    anchor_symbol = symbols[anchor_index]
    anchor_radius = get_covalent_radius(anchor_symbol)
    anchor_pos = positions[anchor_index]
    neighbors: list[int] = []
    for index, symbol in enumerate(symbols):
        if index == anchor_index:
            continue
        distance = float(np.linalg.norm(positions[index] - anchor_pos))
        threshold = pair_bond_threshold(
            anchor_radius,
            get_covalent_radius(symbol),
            anchor_symbol,
            symbol,
            spec,
        )
        if distance <= threshold:
            neighbors.append(index)
    return neighbors


def infer_fragment_bond_axis(
    fragment: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[int, int] | None:
    """Return ``(anchor, neighbor)`` when the anchor has exactly one bonded neighbor.

    OH, CO, and the O-O bond of OOH qualify. Water and other multi-coordinate
    anchors return ``None`` (handled by :func:`infer_fragment_outward_vector`).
    """
    neighbors = _bonded_substituents(fragment, anchor_index, connectivity_factor)
    if len(neighbors) != 1:
        return None
    return anchor_index, neighbors[0]


def infer_fragment_outward_vector(
    fragment: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> np.ndarray | None:
    """Outward substituent vector from ``anchor_index`` for polyatomic anchors (H2O, NH3, CH3)."""
    neighbors = _bonded_substituents(fragment, anchor_index, connectivity_factor)
    if not neighbors:
        return None
    pos = fragment.get_positions()
    anchor_pos = pos[anchor_index]
    unit_vecs: list[np.ndarray] = []
    for idx in neighbors:
        v = pos[idx] - anchor_pos
        vn = float(np.linalg.norm(v))
        if vn > 1e-10:
            unit_vecs.append(v / vn)
    if not unit_vecs:
        return None
    mean_sub = np.sum(unit_vecs, axis=0)
    mean_norm = float(np.linalg.norm(mean_sub))
    if mean_norm > 1e-3:
        return mean_sub / mean_norm
    # Planar symmetric coordination around anchor (e.g. sp2 CH3): use plane normal
    if len(unit_vecs) >= 2:
        cross = np.cross(unit_vecs[0], unit_vecs[1])
        if float(np.linalg.norm(cross)) > 1e-6:
            return normalize_or(cross)
    return unit_vecs[0]


def place_fragment_on_cluster(
    core: Atoms,
    fragment_template: Atoms,
    rng: Generator,
    config: ClusterAdsorbateConfig | None = None,
    *,
    anchor_index: int = 0,
    bond_axis: tuple[int, int] | None = None,
    within_structure_site_counts: dict[str, int] | None = None,
    batch_site_counts: dict[str, int] | None = None,
    placement_metadata: dict[str, str] | None = None,
    site_core: Atoms | None = None,
    clash_atoms: Atoms | None = None,
    site_candidates: dict[SiteType, list[SurfaceSiteCandidate]] | None = None,
    uses_surface: bool = False,
    must_not_bond_atoms: Atoms | None = None,
    occupied_anchors: Sequence[np.ndarray] | None = None,
) -> Atoms | None:
    """Rigidly place a fragment at a ranked adsorption site near the cluster.

    Each attempt scores several site/height trials by steric deficit and takes
    the first clash-free trial among the best-ranked ones. Multi-atom fragments
    are oriented along ``bond_axis`` when given (aligned to the site normal,
    optionally spun about it). When ``bond_axis`` is omitted,
    :func:`infer_fragment_bond_axis` supplies one if the anchor has a single
    bonded neighbor; otherwise the fragment is randomly rotated.

    Returns:
        The placed fragment, or ``None`` if every attempt fails.

    Raises:
        SCGOValidationError: If ``core``, ``fragment_template``, ``site_core``
            or ``clash_atoms`` is empty, or if ``anchor_index``/``bond_axis``
            is out of range for the fragment.
    """
    config = resolve_cluster_adsorbate_config(config)
    if len(core) == 0:
        raise SCGOValidationError("core must contain at least one atom")
    n_frag = len(fragment_template)
    if n_frag == 0:
        raise SCGOValidationError("fragment_template must contain at least one atom")
    if not (0 <= anchor_index < n_frag):
        raise SCGOValidationError(
            f"anchor_index={anchor_index} invalid for fragment with {n_frag} atoms"
        )
    if bond_axis is not None:
        i, j = bond_axis
        if not (0 <= i < n_frag and 0 <= j < n_frag) or i == j:
            raise SCGOValidationError(
                f"bond_axis={bond_axis} invalid for this fragment"
            )
    else:
        bond_axis = infer_fragment_bond_axis(
            fragment_template,
            anchor_index,
            config.structure_connectivity_factor,
        )
    outward_vec = (
        infer_fragment_outward_vector(
            fragment_template,
            anchor_index,
            config.structure_connectivity_factor,
        )
        if bond_axis is None and n_frag > 1
        else None
    )

    site_atoms = site_core if site_core is not None else core
    clash_target = clash_atoms if clash_atoms is not None else core
    if len(site_atoms) == 0:
        raise SCGOValidationError("site_core must contain at least one atom")
    if len(clash_target) == 0:
        raise SCGOValidationError("clash_atoms must contain at least one atom")

    site_pos = site_atoms.get_positions()
    com = np.mean(site_pos, axis=0)
    relative_site_pos = site_pos - com
    symbols = fragment_template.get_chemical_symbols()
    if site_candidates is None:
        site_candidates = get_or_compute_surface_site_candidates(site_atoms)

    cf = normalize_connectivity_factor(config.structure_connectivity_factor)
    anchor_sym = symbols[anchor_index]
    r_anchor = get_covalent_radius(anchor_sym)
    raw_pair_bounds = _precompute_atom_height_bounds(
        anchor_sym,
        r_anchor,
        site_atoms.get_chemical_symbols(),
        cf,
        None,
        None,
    )
    atom_height_bounds = _precompute_atom_height_bounds(
        anchor_sym,
        r_anchor,
        site_atoms.get_chemical_symbols(),
        cf,
        config.height_min,
        config.height_max,
    )
    site_cell = site_atoms.get_cell()
    site_pbc = site_atoms.get_pbc()
    site_use_mic = bool(np.any(site_pbc))
    available_types: list[SiteType] = [st for st in _SITE_TYPES if site_candidates[st]]
    prepared_candidates: dict[
        SiteType, list[tuple[SurfaceSiteCandidate, tuple[float, float]]]
    ] = {}
    for st in available_types:
        entries: list[tuple[SurfaceSiteCandidate, tuple[float, float]]] = []
        cand_list = site_candidates[st]
        cand_anchors = np.array([c.anchor for c in cand_list], dtype=float)
        cand_dists_mat = (
            _geom_pairwise_distances(
                cand_anchors,
                site_pos,
                cell=site_cell,
                pbc=site_pbc,
                use_mic=site_use_mic,
            )
            if len(cand_list) > 0 and len(site_pos) > 0
            else np.empty((len(cand_list), len(site_pos)), dtype=float)
        )
        for c_i, cand in enumerate(cand_list):
            known = _known_site_index(cand, site_pos)
            c_dists = cand_dists_mat[c_i] if cand_dists_mat.size > 0 else None
            sidx = (
                known
                if known is not None
                else int(np.argmin(c_dists))
                if c_dists is not None and len(c_dists) > 0
                else 0
            )
            h_bounds = _pythagorean_site_height_bounds(
                cand,
                site_pos,
                raw_pair_bounds[sidx],
                config.height_min,
                config.height_max,
                site_dists=c_dists,
            )
            entries.append((cand, h_bounds))
        prepared_candidates[st] = entries

    base_frag_pos = fragment_template.get_positions().astype(float).copy()
    base_frag_pos -= base_frag_pos[anchor_index]
    clash_positions = clash_target.get_positions()
    clash_numbers = clash_target.get_atomic_numbers()
    frag_numbers = fragment_template.get_atomic_numbers()
    blmin_zs = list(clash_numbers) + list(frag_numbers)
    blmin_base = build_blmin_from_zs(blmin_zs, ratio=1.0)

    blmin_ratio = max(float(config.blmin_ratio), BLMIN_RATIO_DEFAULT)
    min_dist_factor = max(
        float(config.structure_min_distance_factor), BLMIN_RATIO_DEFAULT
    )
    if blmin_ratio == 1.0:
        blmin = blmin_base
    else:
        blmin = {pair: dist * blmin_ratio for pair, dist in blmin_base.items()}
    blmin_validate = (
        {pair: dist * min_dist_factor for pair, dist in blmin_base.items()}
        if min_dist_factor > blmin_ratio
        else None
    )

    cell = core.get_cell()
    pbc = core.get_pbc()
    use_mic = bool(uses_surface or np.any(pbc))

    forbid_pos: np.ndarray | None = None
    forbid_thresholds: np.ndarray | None = None
    if must_not_bond_atoms is not None and len(must_not_bond_atoms) > 0:
        forbid_pos = must_not_bond_atoms.get_positions()
        forbid_syms = must_not_bond_atoms.get_chemical_symbols()
        forbid_radii = np.array(
            [get_covalent_radius(s) for s in forbid_syms], dtype=float
        )
        frag_radii = np.array([get_covalent_radius(s) for s in symbols], dtype=float)
        # 1.03x margin keeps distinct fragments strictly outside covalent bonding
        forbid_thresholds = (
            bond_threshold_cross_matrix(
                frag_radii, symbols, forbid_radii, forbid_syms, cf
            )
            * 1.03
        )

    def _violates_nonbonding(cand_pos: np.ndarray) -> bool:
        if forbid_pos is None or forbid_thresholds is None:
            return False
        d_mat = _geom_pairwise_distances(
            cand_pos, forbid_pos, cell=cell, pbc=pbc, use_mic=use_mic
        )
        return bool(np.any(d_mat <= forbid_thresholds))

    has_axis_spin = n_frag > 1 and (bond_axis is not None or outward_vec is not None)

    for _attempt in range(config.max_placement_attempts):
        trials = _generate_placement_trials(
            rng,
            available_types,
            prepared_candidates,
            site_pos,
            relative_site_pos,
            atom_height_bounds,
            within_structure_site_counts,
            batch_site_counts,
            _RANKED_CANDIDATES_PER_ATTEMPT,
            occupied_anchors=occupied_anchors,
            cell=cell,
            pbc=pbc,
            use_mic=use_mic,
        )

        ranked: list[tuple[float, _PlacementTrial, np.ndarray]] = []
        for trial in trials:
            target = trial.anchor_surf + trial.height * trial.n_dir
            base_spin = (
                float(rng.uniform(0.0, 2.0 * np.pi))
                if config.random_spin_about_normal
                else 0.0
            )
            spin_offsets = (
                (
                    0.0,
                    0.25 * np.pi,
                    0.5 * np.pi,
                    0.75 * np.pi,
                    np.pi,
                    1.25 * np.pi,
                    1.5 * np.pi,
                    1.75 * np.pi,
                )
                if (has_axis_spin and config.random_spin_about_normal)
                else (0.0,)
            )
            best_spin_entry: tuple[float, np.ndarray] | None = None
            for d_phi in spin_offsets:
                pos = _build_fragment_positions(
                    base_frag_pos,
                    n_frag,
                    trial.n_dir,
                    target,
                    bond_axis,
                    rng,
                    config.random_spin_about_normal,
                    outward_vec=outward_vec,
                    spin_angle=(base_spin + d_phi) if has_axis_spin else None,
                )
                if pos is None:
                    break
                if _violates_nonbonding(pos):
                    continue
                _, is_hard_clash = steric_deficit_two_sets(
                    pos,
                    frag_numbers,
                    clash_positions,
                    clash_numbers,
                    blmin,
                    cell=cell,
                    pbc=pbc,
                )
                if is_hard_clash:
                    continue
                if blmin is blmin_base:
                    score = 0.0
                else:
                    score, _ = steric_deficit_two_sets(
                        pos,
                        frag_numbers,
                        clash_positions,
                        clash_numbers,
                        blmin_base,
                        cell=cell,
                        pbc=pbc,
                    )
                if best_spin_entry is None or score < best_spin_entry[0]:
                    best_spin_entry = (score, pos)
                if score <= 0.0:
                    break
            if best_spin_entry is not None:
                ranked.append((best_spin_entry[0], trial, best_spin_entry[1]))

        ranked.sort(key=lambda item: item[0])
        for _score, trial, pos in ranked:
            frag = Atoms(
                symbols=symbols,
                positions=pos,
                cell=cell,
                pbc=pbc,
            )
            if config.validate_combined_structure:
                if uses_surface:
                    if config.structure_check_clashes and blmin_validate is not None:
                        _, is_val_clash = steric_deficit_two_sets(
                            pos,
                            frag_numbers,
                            clash_positions,
                            clash_numbers,
                            blmin_validate,
                            cell=cell,
                            pbc=pbc,
                        )
                        if is_val_clash:
                            continue
                else:
                    trial_combined = combine_core_adsorbate(clash_target, frag)
                    ok, _msg = validate_combined_cluster_structure(
                        trial_combined,
                        min_distance_factor=min_dist_factor,
                        connectivity_factor=cf,
                        check_clashes=config.structure_check_clashes,
                        check_connectivity=(
                            config.structure_check_connectivity
                            and _should_check_connectivity(
                                trial_combined, uses_surface=False
                            )
                        ),
                        use_mic=use_mic,
                    )
                    if not ok:
                        continue

            if (
                trial.selected_type is not None
                and within_structure_site_counts is not None
            ):
                within_structure_site_counts[trial.selected_type] = (
                    int(within_structure_site_counts.get(trial.selected_type, 0)) + 1
                )
            if placement_metadata is not None:
                placement_metadata["site_type"] = trial.site_type
            return frag

    logger.debug(
        "Reached max_placement_attempts=%s in place_fragment_on_cluster (bond_axis=%s)",
        config.max_placement_attempts,
        bond_axis,
    )
    return None


def place_fragments_on_core(
    site_core: Atoms,
    fragments: Sequence[Atoms],
    rng: Generator,
    config: ClusterAdsorbateConfig,
    *,
    anchor_index: int,
    bond_axis: tuple[int, int] | None,
    site_candidates: dict[SiteType, list[SurfaceSiteCandidate]] | None,
    clash_atoms_for: Callable[[Atoms], Atoms],
    initial_mobile: Atoms,
    combine_mobile: Callable[[Atoms, Atoms], Atoms],
    uses_surface: bool = False,
    within_structure_site_counts: dict[str, int] | None = None,
    batch_site_counts: dict[str, int] | None = None,
    must_not_bond_atoms: Atoms | None = None,
) -> tuple[Atoms, list[str]] | None:
    """Place each fragment with farthest-point dispersion and non-recombination."""
    mobile = initial_mobile
    counts = (
        within_structure_site_counts if within_structure_site_counts is not None else {}
    )
    site_types: list[str] = []
    placed_ads = Atoms(cell=site_core.get_cell(), pbc=site_core.get_pbc())
    if must_not_bond_atoms is not None and len(must_not_bond_atoms) > 0:
        placed_ads.extend(must_not_bond_atoms)
    occupied_anchors: list[np.ndarray] = []
    for frag_tmpl in fragments:
        frag_metadata: dict[str, str] = {}
        eff_anchor = anchor_index if 0 <= anchor_index < len(frag_tmpl) else 0
        placed = place_fragment_on_cluster(
            site_core,
            frag_tmpl,
            rng,
            config,
            anchor_index=eff_anchor,
            bond_axis=None if len(frag_tmpl) == 1 else bond_axis,
            within_structure_site_counts=counts,
            batch_site_counts=batch_site_counts,
            placement_metadata=frag_metadata,
            site_core=site_core,
            clash_atoms=clash_atoms_for(mobile),
            site_candidates=site_candidates,
            uses_surface=uses_surface,
            must_not_bond_atoms=placed_ads if len(placed_ads) > 0 else None,
            occupied_anchors=occupied_anchors if occupied_anchors else None,
        )
        if placed is None:
            return None
        site_types.append(frag_metadata.get("site_type", "directional_fallback"))
        occupied_anchors.append(placed.get_positions()[eff_anchor].copy())
        placed_ads.extend(placed)
        mobile = combine_mobile(mobile, placed)
    return mobile, site_types
