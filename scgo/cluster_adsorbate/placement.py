"""Place molecular fragments near the surface of a gas-phase cluster."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from numpy.random import Generator

from scgo.cluster_adsorbate.config import (
    ClusterAdsorbateConfig,
    resolve_cluster_adsorbate_config,
)
from scgo.cluster_adsorbate.helpers import (
    resolve_fragment_local_anchor_and_bond_axis,
    validate_anchor_index,
    validate_bond_axis,
)
from scgo.cluster_adsorbate.sites import (
    SiteType,
    SurfaceSiteCandidate,
    get_or_compute_planar_layer_site_candidates,
    get_or_compute_surface_site_candidates,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import (
    covalent_radii_array,
    get_covalent_radius,
)
from scgo.initialization.geometry_helpers import (
    should_check_connectivity,
    validate_cluster_structure,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    BOND_REPAIR_INSET,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    bond_thresholds_to_atom,
    normalize_connectivity_factor,
    pair_bond_threshold,
)
from scgo.utils.combine_atoms import concatenate_inherit_cell_pbc
from scgo.utils.geometry_math import (
    atoms_has_periodic_cell,
    find_mic_fast,
    in_plane_pbc_mask,
    normalize_or,
    perpendicular_unit,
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
_COORD_ATOM_REL_TOL = 1.10
_COORD_ATOM_ABS_TOL_A = 0.15
_PYTHAGOREAN_FLOOR_SCALE = 0.35
_OCCUPIED_ANCHOR_MIN_DIST_A = 0.05
_FORBID_BOND_MARGIN = 1.03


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
) -> tuple[float, float] | None:
    """Intersect optional user bounds with ``[floor, ceiling]``; return ``None`` if empty."""
    height_min = floor if cfg_min is None else max(floor, float(cfg_min))
    height_max = ceiling if cfg_max is None else min(ceiling, float(cfg_max))
    if height_max < height_min:
        return None
    return height_min, height_max


def _pair_height_bounds(
    anchor_sym: str,
    r_anchor: float,
    site_sym: str,
    spec: NormalizedConnectivityFactor,
    *,
    max_contact_distance_a: float | None = None,
) -> tuple[float, float]:
    """Steric floor and bond-threshold (or vdW stacking) ceiling for ``(anchor_sym, site_sym)``."""
    r_site = get_covalent_radius(site_sym)
    floor = (r_anchor + r_site) * BLMIN_RATIO_DEFAULT
    covalent_ceiling = pair_bond_threshold(r_anchor, r_site, anchor_sym, site_sym, spec)
    if max_contact_distance_a is not None and float(max_contact_distance_a) > 0.0:
        covalent_ceiling = max(covalent_ceiling, float(max_contact_distance_a))
    ceiling = max(floor, covalent_ceiling)
    return float(floor), float(ceiling)


def _select_site_type(
    available_types: list[SiteType],
    rng: Generator,
    within_structure_site_counts: dict[str, int] | None,
    batch_site_counts: dict[str, int] | None,
) -> SiteType:
    """Select site class with anti-repetition weighting."""
    if len(available_types) == 1:
        return available_types[0]
    weights = np.array(
        [
            1.0
            / (
                1.0
                + (
                    0
                    if within_structure_site_counts is None
                    else int(within_structure_site_counts.get(st, 0))
                )
                + (
                    0
                    if batch_site_counts is None
                    else int(batch_site_counts.get(st, 0))
                )
            )
            for st in available_types
        ],
        dtype=float,
    )
    weights /= float(np.sum(weights))
    return available_types[int(rng.choice(len(available_types), p=weights))]


def _known_site_index(
    candidate: SurfaceSiteCandidate, site_pos: np.ndarray
) -> int | None:
    idx = candidate.site_index
    if idx is None or not (0 <= idx < len(site_pos)):
        return None
    if not np.array_equal(site_pos[idx], candidate.anchor):
        return None
    return int(idx)


def _coordinating_atom_indices(dists: np.ndarray) -> np.ndarray:
    """Indices of site atoms within coordination tolerance of ``min(dists)``."""
    min_d = float(np.min(dists))
    if min_d <= 1e-6:
        return np.flatnonzero(dists <= 1e-6)
    return np.flatnonzero(
        dists <= max(min_d * _COORD_ATOM_REL_TOL, min_d + _COORD_ATOM_ABS_TOL_A)
    )


def _pythagorean_site_height_bounds(
    cand: SurfaceSiteCandidate,
    site_pos: np.ndarray,
    raw_pair_bounds: Sequence[tuple[float, float]],
    sidx: int,
    cfg_min: float | None,
    cfg_max: float | None,
    *,
    site_dists: np.ndarray | None = None,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
) -> tuple[float, float] | None:
    """Convert 3D atom-pair distance window ``[d_min, d_max]`` to perpendicular site height.

    For bridge (``edge``) and hollow (``facet``) sites at lateral offset ``R_j``
    from each coordinating vertex atom ``j``, true 3D vertex distances satisfy
    ``h_perp = sqrt(max(0, d_3d^2 - R_j^2))``. All coordinating atoms within
    tolerance of ``min(dists)`` contribute so heteronuclear sites enforce the
    strictest steric floor and consistent covalent reach independent of atom
    index order. Returns ``None`` when no coordinating atom can bond or when
    explicit user ``cfg_min``/``cfg_max`` bounds do not intersect the window.
    """
    if cand.site_type == "vertex" or len(site_pos) == 0:
        if not raw_pair_bounds or not (0 <= sidx < len(raw_pair_bounds)):
            return None
        d_min, d_max = raw_pair_bounds[sidx]
        return _intersect_height_window(d_min, d_max, cfg_min, cfg_max)
    if site_dists is not None:
        dists = site_dists
    elif use_mic:
        _, dists = find_mic_fast(cand.anchor - site_pos, cell, pbc)
    else:
        dists = np.linalg.norm(site_pos - cand.anchor, axis=1)
    min_d = float(np.min(dists))
    coord = _coordinating_atom_indices(dists)
    if min_d <= 1e-6:
        floor = max(raw_pair_bounds[int(j)][0] for j in coord)
        ceiling = max(raw_pair_bounds[int(j)][1] for j in coord)
        return _intersect_height_window(floor, ceiling, cfg_min, cfg_max)

    n_unit = normalize_or(cand.normal)
    raw_deltas = cand.anchor - site_pos[coord]
    deltas = find_mic_fast(raw_deltas, cell, pbc)[0] if use_mic else raw_deltas
    z_vals = deltas @ n_unit
    r_perp_sq = np.maximum(0.0, np.einsum("ij,ij->i", deltas, deltas) - z_vals * z_vals)
    d_mins = np.array([raw_pair_bounds[int(j)][0] for j in coord], dtype=float)
    d_maxs = np.array([raw_pair_bounds[int(j)][1] for j in coord], dtype=float)
    d_ceils = np.maximum(d_mins, BOND_REPAIR_INSET * d_maxs)

    h_min_exact = np.where(
        r_perp_sq < d_mins * d_mins,
        -z_vals + np.sqrt(np.maximum(0.0, d_mins * d_mins - r_perp_sq)),
        0.0,
    )
    floors = np.maximum(_PYTHAGOREAN_FLOOR_SCALE * d_mins, h_min_exact)
    reachable = r_perp_sq < d_maxs * d_maxs
    if not bool(np.any(reachable)):
        return None
    ceil_hard = -z_vals[reachable] + np.sqrt(
        np.maximum(0.0, d_maxs[reachable] ** 2 - r_perp_sq[reachable])
    )
    ceil_raw = -z_vals[reachable] + np.sqrt(
        np.maximum(0.0, d_ceils[reachable] ** 2 - r_perp_sq[reachable])
    )
    valid = ceil_hard >= floors[reachable]
    if not bool(np.any(valid)):
        return None
    # Keep exact steric h_min_exact across all coordinators, while restricting
    # the artificial _PYTHAGOREAN_FLOOR_SCALE floor to reachable[valid] so
    # distant/unreachable coordinators cannot discard valid bridge/hollow sites.
    perp_floor = max(
        float(np.max(h_min_exact)),
        float(np.max(floors[reachable][valid])),
    )
    perp_ceil = float(np.max(np.maximum(floors[reachable][valid], ceil_raw[valid])))
    if perp_ceil < perp_floor:
        return None
    return _intersect_height_window(perp_floor, perp_ceil, cfg_min, cfg_max)


_SPIN_OFFSETS: tuple[float, ...] = (
    0.0,
    0.25 * np.pi,
    0.5 * np.pi,
    0.75 * np.pi,
    np.pi,
    1.25 * np.pi,
    1.5 * np.pi,
    1.75 * np.pi,
)


def _fragment_align_vector(
    base_frag_pos: np.ndarray,
    bond_axis: tuple[int, int] | None,
    outward_vec: np.ndarray | None,
) -> tuple[np.ndarray | None, bool, bool]:
    """Return ``(align_vec, degenerate_axis, is_axially_symmetric)`` for fragment placement."""
    if len(base_frag_pos) <= 1:
        return None, False, True
    align_vec: np.ndarray | None = None
    if bond_axis is not None:
        ia, ja = bond_axis
        v = base_frag_pos[ja] - base_frag_pos[ia]
        vn = float(np.linalg.norm(v))
        if vn < 1e-10:
            return None, True, False
        align_vec = v / vn
    elif outward_vec is not None:
        align_vec = outward_vec
    if align_vec is None:
        return None, False, False
    # Linear fragments collinear with align_vec (e.g. OH, CO) are invariant under spin.
    perp = np.cross(base_frag_pos, align_vec)
    is_axial = float(np.max(np.linalg.norm(perp, axis=1))) < 1e-8
    return align_vec, False, is_axial


def _precompute_site_sampling_probs(
    prepared_candidates: dict[
        SiteType, list[tuple[SurfaceSiteCandidate, tuple[float, float]]]
    ],
    occupied_anchors: Sequence[np.ndarray] | None,
    *,
    site_atoms: Atoms | None = None,
    cell: Any = None,
    pbc: Any = None,
    use_mic: bool = False,
    precomputed_d_site: dict[SiteType, np.ndarray] | None = None,
) -> dict[SiteType, np.ndarray | None]:
    """Precompute site weights combining alloy stratification and occupied-anchor spacing."""
    occ_arr = np.vstack(occupied_anchors) if occupied_anchors else None
    site_syms = site_atoms.get_chemical_symbols() if site_atoms is not None else []
    is_alloy = len(set(site_syms)) > 1
    if occ_arr is None and not is_alloy:
        return {}
    site_pos = (
        site_atoms.get_positions()
        if (is_alloy and site_atoms is not None and len(site_atoms) > 0)
        else None
    )

    probs_by_type: dict[SiteType, np.ndarray | None] = {}
    for st, entries in prepared_candidates.items():
        if len(entries) <= 1:
            probs_by_type[st] = None
            continue
        anchors = np.array([e[0].anchor for e in entries], dtype=float)
        w = np.ones(len(entries), dtype=float)

        if site_pos is not None:
            d_site = (
                precomputed_d_site[st]
                if precomputed_d_site is not None and st in precomputed_d_site
                else _geom_pairwise_distances(
                    anchors, site_pos, cell=cell, pbc=pbc, use_mic=use_mic
                )
            )
            sigs: list[tuple[str, ...]] = []
            sig_counts: dict[tuple[str, ...], int] = {}
            for idx_e, (cand, _hb) in enumerate(entries):
                row_d = d_site[idx_e]
                sig: tuple[str, ...]
                if st == "vertex":
                    known = _known_site_index(cand, site_pos)
                    sig = (
                        site_syms[
                            known if known is not None else int(np.argmin(row_d))
                        ],
                    )
                elif st == "edge":
                    coord = _coordinating_atom_indices(row_d)
                    if len(coord) == 1:
                        sym0 = site_syms[int(coord[0])]
                        sig = (sym0, sym0)
                    elif len(coord) >= 2:
                        nearest_two = coord[np.argsort(row_d[coord])[:2]]
                        sig = tuple(sorted(site_syms[int(j)] for j in nearest_two))
                    else:
                        k_n = min(2, len(site_syms))
                        sig = tuple(
                            sorted(
                                site_syms[int(j)]
                                for j in np.argpartition(row_d, k_n - 1)[:k_n]
                            )
                        )
                else:
                    coord = _coordinating_atom_indices(row_d)
                    if len(coord) < 3 and len(site_syms) >= 3:
                        coord = np.argpartition(row_d, 2)[:3]
                    sig = tuple(sorted(site_syms[int(j)] for j in coord))
                sigs.append(sig)
                sig_counts[sig] = sig_counts.get(sig, 0) + 1
            if len(sig_counts) > 1:
                w /= np.array([sig_counts[s] for s in sigs], dtype=float)

        if occ_arr is not None:
            d_occ = _geom_pairwise_distances(
                anchors, occ_arr, cell=cell, pbc=pbc, use_mic=use_mic
            )
            w *= np.square(
                np.maximum(np.min(d_occ, axis=1), _OCCUPIED_ANCHOR_MIN_DIST_A)
            )

        w_sum = float(np.sum(w))
        probs_by_type[st] = (w / w_sum) if w_sum > 0.0 else None
    return probs_by_type


def _generate_placement_trials(
    rng: Generator,
    selected_type: SiteType | None,
    prepared_candidates: dict[
        SiteType, list[tuple[SurfaceSiteCandidate, tuple[float, float]]]
    ],
    site_pos: np.ndarray,
    relative_site_pos: np.ndarray,
    atom_height_bounds: Sequence[tuple[float, float] | None],
    n_trials: int,
    *,
    site_probs: np.ndarray | None = None,
) -> list[_PlacementTrial]:
    trials: list[_PlacementTrial] = []
    entries = prepared_candidates[selected_type] if selected_type is not None else None
    for _ in range(n_trials):
        if selected_type is not None and entries:
            if site_probs is not None:
                chosen_idx = int(rng.choice(len(entries), p=site_probs))
            else:
                chosen_idx = int(rng.integers(0, len(entries)))
            chosen, (height_min, height_max) = entries[chosen_idx]
            n_dir = chosen.normal
            anchor_surf = chosen.anchor
            site_type: str = selected_type
        else:
            site_type = "directional_fallback"
            n_dir = random_unit_vector(rng)
            site_index = int(np.argmax(relative_site_pos @ n_dir))
            atom_bounds = atom_height_bounds[site_index]
            if atom_bounds is None:
                continue
            anchor_surf = site_pos[site_index].copy()
            height_min, height_max = atom_bounds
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
    anchor_int = validate_anchor_index(anchor_index, label="anchor_index")
    if anchor_int >= len(fragment):
        raise SCGOValidationError(
            f"anchor_index={anchor_int} invalid for fragment with {len(fragment)} atoms"
        )
    if len(fragment) < 2:
        return []
    spec = normalize_connectivity_factor(connectivity_factor)
    symbols = fragment.get_chemical_symbols()
    positions = fragment.get_positions()
    radii = covalent_radii_array(symbols)
    dists = np.linalg.norm(positions - positions[anchor_int], axis=1)
    thresholds = bond_thresholds_to_atom(
        radii, symbols, float(radii[anchor_int]), symbols[anchor_int], spec
    )
    return [
        int(i)
        for i in range(len(symbols))
        if i != anchor_int and float(dists[i]) <= float(thresholds[i])
    ]


def _outward_vector_from_neighbors(
    fragment: Atoms, anchor_index: int, neighbors: list[int]
) -> np.ndarray | None:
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
    # Planar symmetric coordination (e.g. sp2 CH3): use plane normal;
    # collinear opposing substituents (e.g. CO2, CS2, N2O): place side-on.
    for vec in unit_vecs[1:]:
        cross = np.cross(unit_vecs[0], vec)
        if float(np.linalg.norm(cross)) > 1e-6:
            return normalize_or(cross)
    return perpendicular_unit(unit_vecs[0])


def _infer_fragment_orientation(
    fragment: Atoms,
    anchor_index: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[tuple[int, int] | None, np.ndarray | None]:
    """Infer ``(bond_axis, outward_vec)`` from ``anchor_index``'s bonded substituents."""
    neighbors = _bonded_substituents(fragment, anchor_index, connectivity_factor)
    if len(neighbors) == 1:
        return (anchor_index, neighbors[0]), None
    if neighbors:
        return None, _outward_vector_from_neighbors(fragment, anchor_index, neighbors)
    return None, None


def _prepare_site_candidates_for_fragment(
    site_atoms: Atoms,
    site_candidates: dict[SiteType, list[SurfaceSiteCandidate]],
    anchor_sym: str,
    r_anchor: float,
    cf: NormalizedConnectivityFactor,
    cfg_min: float | None,
    cfg_max: float | None,
    *,
    max_contact_distance_a: float | None = None,
    uses_surface: bool = False,
    surface_normal_axis: int = 2,
) -> tuple[
    dict[SiteType, list[tuple[SurfaceSiteCandidate, tuple[float, float]]]],
    list[tuple[float, float] | None],
    dict[SiteType, np.ndarray],
]:
    """Filter and precompute perpendicular height windows for all candidate sites."""
    site_pos = site_atoms.get_positions()
    site_symbols = site_atoms.get_chemical_symbols()
    raw_by_sym: dict[str, tuple[float, float]] = {}
    win_by_sym: dict[str, tuple[float, float] | None] = {}
    for sym in set(site_symbols):
        d_min, d_max = _pair_height_bounds(
            anchor_sym,
            r_anchor,
            sym,
            cf,
            max_contact_distance_a=max_contact_distance_a,
        )
        raw_by_sym[sym] = (d_min, d_max)
        win_by_sym[sym] = _intersect_height_window(d_min, d_max, cfg_min, cfg_max)
    raw_pair_bounds: list[tuple[float, float]] = [raw_by_sym[s] for s in site_symbols]
    atom_height_bounds: list[tuple[float, float] | None] = [
        win_by_sym[s] for s in site_symbols
    ]
    site_cell = site_atoms.get_cell()
    site_pbc = (
        in_plane_pbc_mask(site_cell, site_atoms.get_pbc(), surface_normal_axis)
        if uses_surface
        else np.zeros(3, dtype=bool)
    )
    site_use_mic = bool(uses_surface) and bool(np.any(site_pbc))
    prepared_candidates: dict[
        SiteType, list[tuple[SurfaceSiteCandidate, tuple[float, float]]]
    ] = {}
    prepared_d_site: dict[SiteType, np.ndarray] = {}
    for st in _SITE_TYPES:
        cand_list = site_candidates[st]
        if not cand_list:
            continue
        entries: list[tuple[SurfaceSiteCandidate, tuple[float, float]]] = []
        kept_rows: list[int] = []
        known_indices = [_known_site_index(c, site_pos) for c in cand_list]
        skip_dists = st == "vertex" and all(k is not None for k in known_indices)
        cand_dists_mat = (
            np.empty((len(cand_list), 0), dtype=float)
            if (len(site_pos) == 0 or skip_dists)
            else _geom_pairwise_distances(
                np.array([c.anchor for c in cand_list], dtype=float),
                site_pos,
                cell=site_cell,
                pbc=site_pbc,
                use_mic=site_use_mic,
            )
        )
        for c_i, cand in enumerate(cand_list):
            known = known_indices[c_i]
            c_dists = cand_dists_mat[c_i] if cand_dists_mat.shape[1] > 0 else None
            sidx = (
                known
                if known is not None
                else int(np.argmin(c_dists))
                if c_dists is not None
                else 0
            )
            h_bounds = _pythagorean_site_height_bounds(
                cand,
                site_pos,
                raw_pair_bounds,
                sidx,
                cfg_min,
                cfg_max,
                site_dists=c_dists,
                cell=site_cell,
                pbc=site_pbc,
                use_mic=site_use_mic,
            )
            if h_bounds is not None:
                entries.append((cand, h_bounds))
                kept_rows.append(c_i)
        if entries:
            prepared_candidates[st] = entries
            prepared_d_site[st] = cand_dists_mat[kept_rows]
    return prepared_candidates, atom_height_bounds, prepared_d_site


def _score_trial_spins(
    trial: _PlacementTrial,
    base_frag_pos: np.ndarray,
    align_vec: np.ndarray | None,
    is_axial: bool,
    rng: Generator,
    random_spin: bool,
    *,
    clash_positions: np.ndarray,
    req_base: np.ndarray,
    req_hard: np.ndarray,
    eff_hard_ratio: float,
    forbid_pos: np.ndarray | None,
    forbid_thresholds: np.ndarray | None,
    forbid_clash_idx: slice | np.ndarray | None,
    cell: Any,
    pbc: Any,
    use_mic: bool,
) -> tuple[float, np.ndarray] | None:
    """Evaluate one placement trial across spin angles with hoisted base alignment."""
    target = trial.anchor_surf + trial.height * trial.n_dir
    n_frag = len(base_frag_pos)

    poses: Iterable[np.ndarray]
    if n_frag == 1:
        poses = (base_frag_pos + target,)
    elif align_vec is not None:
        r_align = rotation_matrix_a_to_b(align_vec, trial.n_dir)
        aligned = (r_align @ base_frag_pos.T).T
        if is_axial or not random_spin or float(np.linalg.norm(trial.n_dir)) < 1e-14:
            poses = (aligned + target,)
        else:
            base_spin = float(rng.uniform(0.0, 2.0 * np.pi))
            poses = (
                (
                    rotation_matrix_axis_angle(trial.n_dir, base_spin + d_phi)
                    @ aligned.T
                ).T
                + target
                for d_phi in _SPIN_OFFSETS
            )
    else:
        r_rand = random_rotation_matrix(rng)
        poses = ((r_rand @ base_frag_pos.T).T + target,)

    best_entry: tuple[float, np.ndarray] | None = None
    for pos in poses:
        if (
            forbid_pos is not None
            and forbid_thresholds is not None
            and forbid_clash_idx is None
        ):
            d_forbid = _geom_pairwise_distances(
                pos, forbid_pos, cell=cell, pbc=pbc, use_mic=use_mic
            )
            if bool(np.any(d_forbid <= forbid_thresholds)):
                continue
        distances = _geom_pairwise_distances(
            pos,
            clash_positions,
            cell=cell,
            pbc=pbc,
            use_mic=use_mic,
        )
        if (
            forbid_clash_idx is not None
            and forbid_thresholds is not None
            and bool(np.any(distances[:, forbid_clash_idx] <= forbid_thresholds))
        ):
            continue
        if bool(np.any(distances < req_hard)):
            continue
        score = (
            0.0
            if eff_hard_ratio >= 1.0
            else float(np.maximum(req_base - distances, 0.0).sum())
        )
        if best_entry is None or score < best_entry[0]:
            best_entry = (score, pos)
        if score <= 0.0:
            break
    return best_entry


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
    max_contact_distance_a: float | None = None,
    surface_normal_axis: int = 2,
) -> Atoms | None:
    """Rigidly place a fragment at a ranked adsorption site near the cluster.

    Each attempt scores several site/height trials by steric deficit and takes
    the first clash-free trial among the best-ranked ones. Multi-atom fragments
    are oriented along ``bond_axis`` when given (aligned to the site normal,
    optionally spun about it). When ``bond_axis`` is omitted, placement infers
    an outward orientation vector from the anchor's bonded substituents (the
    anchor→neighbor bond for 1 neighbor, or the mean outward substituent vector
    for multiple neighbors such as water); if no outward vector can be inferred,
    the fragment is randomly rotated.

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
    anchor_index = validate_anchor_index(anchor_index, label="anchor_index")
    if anchor_index >= n_frag:
        raise SCGOValidationError(
            f"anchor_index={anchor_index} invalid for fragment with {n_frag} atoms"
        )
    outward_vec: np.ndarray | None = None
    if bond_axis is not None:
        i, j = validate_bond_axis(bond_axis, label="bond_axis")
        if i >= n_frag or j >= n_frag:
            raise SCGOValidationError(
                f"bond_axis={bond_axis} invalid for fragment with {n_frag} atoms"
            )
        bond_axis = (i, j)
    elif n_frag > 1:
        bond_axis, outward_vec = _infer_fragment_orientation(
            fragment_template, anchor_index, config.structure_connectivity_factor
        )

    site_atoms = site_core if site_core is not None else core
    clash_target = clash_atoms if clash_atoms is not None else core
    if len(site_atoms) == 0:
        raise SCGOValidationError("site_core must contain at least one atom")
    if len(clash_target) == 0:
        raise SCGOValidationError("clash_atoms must contain at least one atom")

    site_pos = site_atoms.get_positions()
    relative_site_pos = site_pos - np.mean(site_pos, axis=0)
    symbols = fragment_template.get_chemical_symbols()
    cf = normalize_connectivity_factor(config.structure_connectivity_factor)
    if site_candidates is None:
        site_in_plane = in_plane_pbc_mask(
            site_atoms.get_cell(), site_atoms.get_pbc(), surface_normal_axis
        )
        site_candidates = (
            get_or_compute_planar_layer_site_candidates(
                site_atoms,
                surface_normal_axis=surface_normal_axis,
                connectivity_factor=cf,
            )
            if uses_surface and bool(np.any(site_in_plane))
            else get_or_compute_surface_site_candidates(site_atoms)
        )

    anchor_sym = symbols[anchor_index]
    prepared_candidates, atom_height_bounds, prepared_d_site = (
        _prepare_site_candidates_for_fragment(
            site_atoms,
            site_candidates,
            anchor_sym,
            get_covalent_radius(anchor_sym),
            cf,
            config.height_min,
            config.height_max,
            max_contact_distance_a=max_contact_distance_a,
            uses_surface=uses_surface,
            surface_normal_axis=surface_normal_axis,
        )
    )
    available_types: list[SiteType] = [
        st for st in _SITE_TYPES if st in prepared_candidates
    ]
    if not available_types and (
        uses_surface or all(b is None for b in atom_height_bounds)
    ):
        return None

    base_frag_pos = fragment_template.get_positions().astype(float).copy()
    base_frag_pos -= base_frag_pos[anchor_index]
    align_vec, degenerate_axis, is_axial = _fragment_align_vector(
        base_frag_pos, bond_axis, outward_vec
    )
    if degenerate_axis:
        return None

    clash_positions = clash_target.get_positions()
    frag_radii = covalent_radii_array(symbols)
    clash_radii = covalent_radii_array(clash_target.get_chemical_symbols())
    req_base = frag_radii[:, None] + clash_radii[None, :]

    blmin_ratio = config.effective_blmin_ratio
    min_dist_factor = config.effective_min_distance_factor
    eff_hard_ratio = (
        max(blmin_ratio, min_dist_factor)
        if (config.validate_combined_structure and config.structure_check_clashes)
        else blmin_ratio
    )
    req_hard = req_base if eff_hard_ratio == 1.0 else req_base * eff_hard_ratio

    cell_source = (
        clash_target
        if not atoms_has_periodic_cell(core) and atoms_has_periodic_cell(clash_target)
        else core
    )
    cell = cell_source.get_cell()
    raw_pbc = cell_source.get_pbc()
    mic_pbc = (
        in_plane_pbc_mask(cell, raw_pbc, surface_normal_axis)
        if uses_surface
        else raw_pbc
    )
    use_mic = bool(uses_surface) and bool(np.any(mic_pbc))

    forbid_pos: np.ndarray | None = None
    forbid_thresholds: np.ndarray | None = None
    forbid_clash_idx: slice | np.ndarray | None = None
    if must_not_bond_atoms is not None and len(must_not_bond_atoms) > 0:
        forbid_pos = must_not_bond_atoms.get_positions()
        forbid_syms = must_not_bond_atoms.get_chemical_symbols()
        forbid_radii = covalent_radii_array(forbid_syms)
        forbid_thresholds = (
            bond_threshold_cross_matrix(
                frag_radii, symbols, forbid_radii, forbid_syms, cf
            )
            * _FORBID_BOND_MARGIN
        )
        n_forbid, n_clash = len(forbid_pos), len(clash_positions)
        if n_clash >= n_forbid:
            if np.array_equal(clash_positions[-n_forbid:], forbid_pos):
                forbid_clash_idx = slice(n_clash - n_forbid, n_clash)
            else:
                row_map = {clash_positions[i].tobytes(): i for i in range(n_clash)}
                matched = [row_map.get(p.tobytes()) for p in forbid_pos]
                if all(idx is not None for idx in matched):
                    forbid_clash_idx = np.asarray(matched, dtype=int)

    site_probs_by_type = _precompute_site_sampling_probs(
        prepared_candidates,
        occupied_anchors,
        site_atoms=site_atoms,
        cell=cell,
        pbc=mic_pbc,
        use_mic=use_mic,
        precomputed_d_site=prepared_d_site,
    )

    def _finalize_trial(trial: _PlacementTrial, pos: np.ndarray) -> Atoms | None:
        frag = Atoms(
            symbols=symbols,
            positions=pos,
            cell=cell,
            pbc=raw_pbc,
        )
        if (
            config.validate_combined_structure
            and not uses_surface
            and config.structure_check_connectivity
        ):
            trial_combined = concatenate_inherit_cell_pbc(clash_target, frag)
            if should_check_connectivity(trial_combined, uses_surface=False):
                # _score_trial_spins already screened all frag-vs-clash_target pairs
                # against max(blmin_ratio, min_dist_factor), so skip redundant clash scan.
                ok, _msg = validate_cluster_structure(
                    trial_combined,
                    min_dist_factor,
                    cf,
                    check_clashes=False,
                    check_connectivity=True,
                    use_mic=use_mic,
                )
                if not ok:
                    return None

        if trial.selected_type is not None and within_structure_site_counts is not None:
            within_structure_site_counts[trial.selected_type] = (
                int(within_structure_site_counts.get(trial.selected_type, 0)) + 1
            )
        if placement_metadata is not None:
            placement_metadata["site_type"] = trial.site_type
        return frag

    for _attempt in range(config.max_placement_attempts):
        # Site-type-first selection: pick the target SiteType via anti-repetition
        # weights before steric ranking so multi-coordinated hollows are never
        # systematically drowned out by lower-CN on-top sites in the same batch.
        if available_types:
            primary_type = _select_site_type(
                available_types,
                rng,
                within_structure_site_counts,
                batch_site_counts,
            )
            fallback_types = [st for st in available_types if st != primary_type]
            if len(fallback_types) > 1:
                order = rng.permutation(len(fallback_types))
                fallback_types = [fallback_types[int(k)] for k in order]
            type_passes: list[SiteType | None] = [primary_type, *fallback_types]
        else:
            type_passes = [None]

        for selected_type in type_passes:
            trials = _generate_placement_trials(
                rng,
                selected_type,
                prepared_candidates,
                site_pos,
                relative_site_pos,
                atom_height_bounds,
                _RANKED_CANDIDATES_PER_ATTEMPT,
                site_probs=(
                    site_probs_by_type.get(selected_type)
                    if selected_type is not None
                    else None
                ),
            )
            if not trials:
                continue

            ranked: list[tuple[float, _PlacementTrial, np.ndarray]] = []
            for trial in trials:
                best_spin_entry = _score_trial_spins(
                    trial,
                    base_frag_pos,
                    align_vec,
                    is_axial,
                    rng,
                    config.random_spin_about_normal,
                    clash_positions=clash_positions,
                    req_base=req_base,
                    req_hard=req_hard,
                    eff_hard_ratio=eff_hard_ratio,
                    forbid_pos=forbid_pos,
                    forbid_thresholds=forbid_thresholds,
                    forbid_clash_idx=forbid_clash_idx,
                    cell=cell,
                    pbc=mic_pbc,
                    use_mic=use_mic,
                )
                if best_spin_entry is None:
                    continue
                score, pos = best_spin_entry
                # Short-circuit on global-minimum zero steric deficit within the chosen SiteType.
                if score <= 0.0:
                    accepted = _finalize_trial(trial, pos)
                    if accepted is not None:
                        return accepted
                    continue
                ranked.append((score, trial, pos))

            ranked.sort(key=lambda item: item[0])
            for _score, trial, pos in ranked:
                accepted = _finalize_trial(trial, pos)
                if accepted is not None:
                    return accepted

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
    first_fragment_site_candidates: dict[SiteType, list[SurfaceSiteCandidate]]
    | None = None,
    max_contact_distance_a: float | None = None,
    update_site_core: bool = False,
    forbid_fragment_recombination: bool = True,
    surface_normal_axis: int = 2,
) -> tuple[Atoms, list[str]] | None:
    """Place each fragment with farthest-point dispersion and non-recombination."""
    mobile = initial_mobile
    current_site_core = site_core
    counts = (
        within_structure_site_counts if within_structure_site_counts is not None else {}
    )
    site_types: list[str] = []
    placed_ads = Atoms(cell=site_core.get_cell(), pbc=site_core.get_pbc())
    if must_not_bond_atoms is not None and len(must_not_bond_atoms) > 0:
        placed_ads.extend(must_not_bond_atoms)
    occupied_anchors: list[np.ndarray] = []
    for frag_idx, frag_tmpl in enumerate(fragments):
        frag_metadata: dict[str, str] = {}
        eff_anchor, eff_bond_axis = resolve_fragment_local_anchor_and_bond_axis(
            frag_tmpl, anchor_index, bond_axis
        )
        frag_site_candidates = (
            first_fragment_site_candidates
            if frag_idx == 0 and first_fragment_site_candidates is not None
            else site_candidates
        )
        placed = place_fragment_on_cluster(
            current_site_core,
            frag_tmpl,
            rng,
            config,
            anchor_index=eff_anchor,
            bond_axis=eff_bond_axis,
            within_structure_site_counts=counts,
            batch_site_counts=batch_site_counts,
            placement_metadata=frag_metadata,
            site_core=current_site_core,
            clash_atoms=clash_atoms_for(mobile),
            site_candidates=frag_site_candidates,
            uses_surface=uses_surface,
            must_not_bond_atoms=(
                placed_ads
                if (forbid_fragment_recombination and len(placed_ads) > 0)
                else None
            ),
            occupied_anchors=(
                occupied_anchors
                if (forbid_fragment_recombination and occupied_anchors)
                else None
            ),
            max_contact_distance_a=max_contact_distance_a,
            surface_normal_axis=surface_normal_axis,
        )
        if placed is None:
            return None
        site_types.append(frag_metadata.get("site_type", "directional_fallback"))
        occupied_anchors.append(placed.get_positions()[eff_anchor].copy())
        placed_ads.extend(placed)
        mobile = combine_mobile(mobile, placed)
        if update_site_core:
            current_site_core = mobile
    return mobile, site_types
