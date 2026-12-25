"""Slab clearance/seating and soft-sphere steric/connectivity projection."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from scgo.ase_ga_patches.mutations._geometry import (
    _expand_atomic_tag_zero,
    _get_slab_top_layer,
    _pair_separation_vectors,
    _reconnect_mobile_components,
    is_blmin_projectable,
)
from scgo.initialization.atomic_radii import (
    get_covalent_radius_by_z,
    mean_covalent_bond_length_from_zs,
)
from scgo.initialization.initialization_config import (
    BOND_REPAIR_INSET,
    CONNECTIVITY_FACTOR,
)
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import (
    in_plane_mic_distance_sq,
    random_unit_vector as _random_unit_vector,
    triu_indices_cached,
)
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng

DEFAULT_PROJECTION_MAX_STEPS: int = 12
DEFAULT_RESCUE_MAX_STEPS: int = 10
DEFAULT_SOFT_RELIEF_MAX_STEPS: int = 8
DEFAULT_LOCAL_RELIEF_MAX_STEPS: int = 6
DEFAULT_PROJECTION_MARGIN: float = 0.02
DEFAULT_LOCAL_RELIEF_MARGIN: float = 0.015


def lift_positions_clear_of_slab(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict | None,
    *,
    surface_normal_axis: int = 2,
    movable_mask: np.ndarray | None = None,
    margin: float = 1e-3,
    req_matrix: np.ndarray | None = None,
    is_projectable: bool | None = None,
) -> np.ndarray:
    """Analytically lift ``positions`` along ``surface_normal_axis`` to clear ``slab`` ``blmin``."""
    out = np.array(positions, dtype=float, copy=True)
    if not blmin or len(slab) == 0 or len(out) == 0:
        return out

    axis = int(surface_normal_axis)
    mask = (
        np.ones(len(out), dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mask)):
        return out

    mob_pos = out[mask]
    mob_num = np.asarray(numbers, dtype=int)[mask]
    slab_pos = slab.get_positions()
    slab_num = slab.get_atomic_numbers()
    if is_projectable is None:
        is_projectable = is_blmin_projectable(mob_num, blmin, slab_numbers=slab_num)
    if not is_projectable:
        return out

    req_full = (
        req_matrix[mask]
        if req_matrix is not None
        else blmin_matrix(mob_num, blmin, slab_num)
    )
    req = req_full + float(margin)

    max_req = float(np.max(req)) if req.size else 0.0
    min_mob_z = float(np.min(mob_pos[:, axis]))
    near_slab = slab_pos[:, axis] > min_mob_z - max_req
    if not bool(np.any(near_slab)):
        return out
    slab_sub = slab_pos[near_slab]
    req_sub = req[:, near_slab]

    cell_arr = np.asarray(slab.get_cell(), dtype=float)
    pbc_arr = np.asarray(slab.get_pbc(), dtype=bool)
    d_xy_sq = in_plane_mic_distance_sq(
        mob_pos, slab_sub, cell_arr, pbc_arr, surface_normal_axis=axis
    )

    req_sq = req_sub * req_sub
    hit = d_xy_sq < req_sq
    if not bool(np.any(hit)):
        return out
    dz = mob_pos[:, None, axis] - slab_sub[None, :, axis]
    needed = np.sqrt(np.maximum(0.0, req_sq[hit] - d_xy_sq[hit])) - dz[hit]
    lift = float(np.max(needed))
    if lift > 0.0:
        if not pbc_arr[axis]:
            cell_len_axis = float(np.linalg.norm(cell_arr[axis]))
            if (
                cell_len_axis > 1e-6
                and float(np.max(out[mask, axis])) + lift > cell_len_axis
            ):
                return out
        out[mask, axis] += lift
    return out


def seat_positions_onto_slab(
    positions: np.ndarray,
    numbers: np.ndarray,
    slab: Atoms,
    blmin: dict | None,
    *,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    surface_normal_axis: int = 2,
    movable_mask: np.ndarray | None = None,
    margin: float = 1e-3,
    top_bond_thresh: np.ndarray | None = None,
    slab_req_matrix: np.ndarray | None = None,
    is_projectable: bool | None = None,
) -> np.ndarray:
    """Seat mobile ``positions`` into contact with top slab layer while clearing ``blmin``."""
    out = np.array(positions, dtype=float, copy=True)
    if len(slab) == 0 or len(out) == 0:
        return out

    axis = int(surface_normal_axis)
    mask = (
        np.ones(len(out), dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mask)):
        return out

    top_layer_info = _get_slab_top_layer(slab, axis)
    if top_layer_info is not None:
        top_pos, top_syms, r_top = top_layer_info
        if top_bond_thresh is not None:
            b_all = top_bond_thresh
        else:
            z_all = [int(z) for z in np.asarray(numbers, dtype=int)]
            r_all = np.array([get_covalent_radius_by_z(z) for z in z_all], dtype=float)
            all_syms = [chemical_symbols[z] for z in z_all]
            cf = normalize_connectivity_factor(connectivity_factor)
            b_all = bond_threshold_cross_matrix(r_all, all_syms, r_top, top_syms, cf)

        d_xy_sq = in_plane_mic_distance_sq(
            out,
            top_pos,
            slab.get_cell(),
            slab.get_pbc(),
            surface_normal_axis=axis,
        )

        dz_all = out[:, None, axis] - top_pos[None, :, axis]
        d_3d_sq_all = d_xy_sq + dz_all * dz_all
        if not bool(np.any(d_3d_sq_all <= b_all * b_all)):
            b_sub = b_all[mask]
            d_xy_sub = d_xy_sq[mask]
            dz_sub = dz_all[mask]
            target_sq = (BOND_REPAIR_INSET * b_sub) ** 2
            reach = (d_xy_sub < target_sq) & (dz_sub > 0.0)
            if bool(np.any(reach)):
                drops = dz_sub[reach] - np.sqrt(
                    np.maximum(0.0, target_sq[reach] - d_xy_sub[reach])
                )
                pos_drops = drops[drops > 0.0]
                if pos_drops.size > 0:
                    out[mask, axis] -= float(np.min(pos_drops))

    return lift_positions_clear_of_slab(
        out,
        numbers,
        slab,
        blmin,
        surface_normal_axis=axis,
        movable_mask=mask,
        margin=margin,
        req_matrix=slab_req_matrix,
        is_projectable=is_projectable,
    )


def project_steric_and_connectivity(
    positions: np.ndarray,
    numbers: np.ndarray,
    blmin: dict | None,
    *,
    cell: Any = None,
    pbc: Any = None,
    tags: np.ndarray | None = None,
    use_tags: bool = False,
    split_tag_zero: bool = True,
    movable_mask: np.ndarray | None = None,
    slab: Atoms | None = None,
    test_dist_to_slab: bool = True,
    use_mic: bool = False,
    check_connectivity: bool = False,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    surface_normal_axis: int = 2,
    max_steps: int = DEFAULT_PROJECTION_MAX_STEPS,
    margin: float = DEFAULT_PROJECTION_MARGIN,
    max_displacement: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Fast vectorized soft-sphere + connectivity projector honoring rigid tags and slab."""
    pos = np.array(positions, dtype=float, copy=True)
    n_mobile = len(pos)
    if n_mobile == 0:
        return pos

    num_arr = np.asarray(numbers, dtype=int)
    raw_tag_arr = (
        np.arange(n_mobile, dtype=int) if tags is None else np.asarray(tags, dtype=int)
    )
    tag_arr = (
        _expand_atomic_tag_zero(raw_tag_arr)
        if (use_tags and split_tag_zero)
        else raw_tag_arr
    )
    mov_mask = (
        np.ones(n_mobile, dtype=bool)
        if movable_mask is None
        else np.asarray(movable_mask, dtype=bool)
    )
    if not bool(np.any(mov_mask)):
        return pos

    disp_cap = (
        float(max_displacement)
        if max_displacement is not None
        else 2.5 * mean_covalent_bond_length_from_zs(num_arr)
    )
    eff_mic = bool(use_mic) and pbc is not None and bool(np.any(pbc))
    has_blmin = bool(blmin)
    req_matrix = (
        blmin_matrix(num_arr, blmin)
        if has_blmin and blmin is not None
        else np.zeros((n_mobile, n_mobile), dtype=float)
    )
    mov_idx = np.flatnonzero(mov_mask)
    axis = int(surface_normal_axis)
    pos_origin = pos.copy()
    check_slab = bool(
        has_blmin
        and blmin is not None
        and test_dist_to_slab
        and slab is not None
        and len(slab) > 0
    )
    if check_slab and slab is not None and blmin is not None:
        slab_pos = slab.get_positions()
        req_cross_mov = blmin_matrix(num_arr[mov_idx], blmin, slab.get_atomic_numbers())
        slab_pbc_axis = bool(pbc[axis]) if pbc is not None else False
        if not slab_pbc_axis and disp_cap > 0.0 and req_cross_mov.size > 0:
            max_req_cross = float(np.max(req_cross_mov))
            mob_z = pos_origin[mov_idx, axis]
            z_lo = float(np.min(mob_z)) - disp_cap - max_req_cross - 1e-6
            z_hi = float(np.max(mob_z)) + disp_cap + max_req_cross + 1e-6
            near_slab = (slab_pos[:, axis] >= z_lo) & (slab_pos[:, axis] <= z_hi)
            if bool(np.any(near_slab)):
                slab_pos = slab_pos[near_slab]
                req_cross_mov = req_cross_mov[:, near_slab]
            else:
                check_slab = False
                slab_pos = np.zeros((0, 3), dtype=float)
                req_cross_mov = np.zeros((len(mov_idx), 0), dtype=float)
    else:
        slab_pos = np.zeros((0, 3), dtype=float)
        req_cross_mov = np.zeros((len(mov_idx), 0), dtype=float)

    outward_normal = np.zeros(3, dtype=float)
    outward_normal[axis] = 1.0
    local_rng = _ensure_rng(rng)

    iu_all, ju_all = triu_indices_cached(n_mobile)
    keep_pairs = mov_mask[iu_all] | mov_mask[ju_all]
    if use_tags:
        keep_pairs = keep_pairs & (tag_arr[iu_all] != tag_arr[ju_all])
    iu_all = iu_all[keep_pairs]
    ju_all = ju_all[keep_pairs]

    steps = max(1, int(max_steps))

    def _unit_dirs(
        vecs: np.ndarray, dists: np.ndarray, *, use_outward: bool
    ) -> np.ndarray:
        dirs = np.zeros_like(vecs)
        nz = dists > 1e-12
        if np.any(nz):
            dirs[nz] = vecs[nz] / dists[nz, None]
        for idx_m in np.flatnonzero(~nz):
            dirs[idx_m] = (
                outward_normal if use_outward else _random_unit_vector(local_rng)
            )
        return dirs

    def _add_shifts(
        displacements: np.ndarray, indices: np.ndarray, shifts: np.ndarray
    ) -> None:
        if use_tags:
            for ai, s_vec in zip(indices, shifts, strict=True):
                displacements[(tag_arr == tag_arr[ai]) & mov_mask] += s_vec
        else:
            np.add.at(displacements, indices, shifts)

    def _clamp_to_origin(pos_arr: np.ndarray) -> None:
        if disp_cap <= 0.0:
            return
        total_delta = pos_arr - pos_origin
        norms = np.linalg.norm(total_delta, axis=1)
        over = norms > disp_cap
        if np.any(over):
            pos_arr[over] = (
                pos_origin[over] + total_delta[over] * (disp_cap / norms[over])[:, None]
            )

    for step_idx in range(steps):
        displacements = np.zeros_like(pos)
        moved = False

        if has_blmin and iu_all.size > 0:
            vecs, dists = _pair_separation_vectors(
                pos[ju_all] - pos[iu_all], cell, pbc, eff_mic
            )
            req = req_matrix[iu_all, ju_all]
            clash = dists + 1e-12 < req
            if np.any(clash):
                moved = True
                ci, cj, cd = iu_all[clash], ju_all[clash], dists[clash]
                dirs = _unit_dirs(vecs[clash], cd, use_outward=False)
                mag = req[clash] - cd + float(margin)
                mi, mj = mov_mask[ci], mov_mask[cj]
                wi = np.where(mi & mj, 0.5, np.where(mi, 1.0, 0.0))
                wj = np.where(mi & mj, 0.5, np.where(mj, 1.0, 0.0))
                nz_i = wi > 0.0
                if np.any(nz_i):
                    _add_shifts(
                        displacements,
                        ci[nz_i],
                        -(wi[nz_i] * mag[nz_i])[:, None] * dirs[nz_i],
                    )
                nz_j = wj > 0.0
                if np.any(nz_j):
                    _add_shifts(
                        displacements,
                        cj[nz_j],
                        (wj[nz_j] * mag[nz_j])[:, None] * dirs[nz_j],
                    )

        if check_slab:
            vecs_s, dists_s = _pair_separation_vectors(
                pos[mov_idx, None, :] - slab_pos[None, :, :], cell, pbc, eff_mic
            )
            clash_s = dists_s + 1e-12 < req_cross_mov
            if np.any(clash_s):
                moved = True
                ii, jj = np.nonzero(clash_s)
                cd_s = dists_s[ii, jj]
                dirs_s = _unit_dirs(vecs_s[ii, jj], cd_s, use_outward=True)
                _add_shifts(
                    displacements,
                    mov_idx[ii],
                    (req_cross_mov[ii, jj] - cd_s + float(margin))[:, None] * dirs_s,
                )

        if moved:
            pos += displacements
            _clamp_to_origin(pos)
        elif not check_connectivity:
            break

        if (
            check_connectivity
            and n_mobile >= 2
            and (not moved or step_idx == steps - 2)
        ):
            work = Atoms(
                num_arr,
                positions=pos,
                cell=cell if cell is not None else np.zeros((3, 3)),
                pbc=pbc if pbc is not None else False,
                tags=tag_arr,
            )
            rec_pos = _reconnect_mobile_components(
                work,
                use_mic=eff_mic,
                connectivity_factor=connectivity_factor,
                movable_mask=mov_mask,
            ).get_positions()
            if not np.allclose(rec_pos, pos, rtol=0.0, atol=1e-10):
                pos = rec_pos
                _clamp_to_origin(pos)
                continue
            if not moved:
                break

    return pos
