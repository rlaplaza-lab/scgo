"""Deaven-Ho cut-and-splice pairing for fixed-cell clusters and supported systems."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase_ga.offspring_creator import OffspringCreator
from scipy.spatial.distance import cdist

from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    build_mobile_units,
    build_same_moiety_mask,
    mobile_self_clash_arrays,
    resolve_split_tag_zero,
    unwrap_ga_mobile_pbc,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _CLEARANCE_MARGIN_A,
    _NORM_EPS,
    _analytical_axis_clearance_shift,
    _expand_atomic_tag_zero,
    _get_cached_slab_clash_checker,
    _get_slab_top_layer,
    _pca_sorted_eigenvectors,
    _reconnect_positions,
    bond_threshold_for_zs,
    center_positions_in_cell,
    is_blmin_projectable,
    moved_past_identity,
    positions_are_connected,
)
from scgo.ase_ga_patches.mutations._operator_base import assert_offspring_integrity
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MAX_STEPS,
    DEFAULT_PROJECTION_MARGIN,
    project_steric_and_connectivity,
    seat_positions_onto_slab,
)
from scgo.constants import MIN_ATOMIC_DISTANCE_WARNING
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import blmin_matrix
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.system_types import SystemType, slab_is_search_target, uses_surface
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    connectivity_factor_cache_key,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    pairwise_distances as _geom_pairwise_distances,
    random_unit_vector as _random_unit_vector,
    rotate_positions_about_point,
    rotation_matrix_axis_angle,
)
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng

_PROPER_SIGNS_2D = (np.ones(2), np.array([-1.0, -1.0]))
_PROPER_SIGNS_3D = (
    np.ones(3),
    np.array([-1.0, -1.0, 1.0]),
    np.array([-1.0, 1.0, -1.0]),
    np.array([1.0, -1.0, -1.0]),
)


def _principal_axes(positions: np.ndarray) -> np.ndarray:
    """Orthonormal axes, largest variance first, with a positive determinant."""
    centered = np.asarray(positions, dtype=float)
    axes = np.column_stack(
        _pca_sorted_eigenvectors(centered - centered.mean(axis=0), descending=True)
    )
    if float(np.linalg.det(axes)) < 0.0:
        axes = axes.copy()
        axes[:, -1] *= -1.0
    return axes


def _max_feasible_both_parent_atoms(group_sizes: list[int]) -> int:
    """Best min(parent0, parent1) atom count over bipartitions of ``group_sizes``."""
    if not group_sizes:
        return 0
    total = sum(group_sizes)
    achievable = {0}
    for size in group_sizes:
        achievable |= {prev + size for prev in achievable}
    return max(min(s, total - s) for s in achievable)


@dataclass
class _PreparedCutParents:
    """Per-pass precomputed group centroids, stoichiometry, and cached tables."""

    pos1: np.ndarray
    pos2: np.ndarray
    orig_tags: np.ndarray
    numbers: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    fixed_groups: list[np.ndarray]
    target_groups: list[tuple[tuple[str, bool], np.ndarray, int]]
    centers1: np.ndarray
    centers2: np.ndarray
    weights: np.ndarray
    sym_to_group_indices: dict[tuple[str, bool], list[int]]
    nmin: int
    rel_vecs1: dict[int, np.ndarray]
    rel_vecs2: dict[int, np.ndarray]
    req_matrix: np.ndarray | None = None
    same_moiety_mask: np.ndarray | None = None
    bond_thresh: np.ndarray | None = None
    last_p1_mask: np.ndarray | None = None
    cross_clash_12: np.ndarray | None = None


class CutAndSplicePairing(OffspringCreator):
    """Motif-preserving Deaven-Ho cut-and-splice pairing with optional exploratory mode.

    Combines index-invariant Chamfer alignment, stoichiometry- and surface-aware
    cut ranking, exact rigid-half seam separation, rigid-moiety connectivity
    repair, surface slab seating, and parent-clone avoidance.
    """

    def __init__(
        self,
        slab: Atoms,
        n_top: int,
        blmin: Any,
        minfrac: float | None = None,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        system_type: SystemType = "gas_cluster",
        max_pairing_attempts: int | None = None,
        prefer_unbalanced: bool = False,
        surface_normal_axis: int = 2,
        split_core_tag: bool = False,
        connectivity_factor: ConnectivityFactorInput
        | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
        allow_disconnected_mobile: bool = False,
        exploratory_probability: float = 0.0,
        exploratory_minfrac: float | None = None,
    ) -> None:
        OffspringCreator.__init__(self, verbose, rng=_ensure_rng(rng))
        if len(slab) > 0 and not uses_surface(system_type):
            raise SCGOValidationError(
                "CutAndSplicePairing received slab atoms with non-surface "
                f"system_type={system_type!r}. Set system_type to a surface_* type."
            )
        self.slab, self.n_top, self.blmin = slab, n_top, blmin
        self.minfrac, self.test_dist_to_slab = minfrac, test_dist_to_slab
        self.use_tags, self.target_tags = use_tags, target_tags
        self.split_core_tag = bool(split_core_tag)
        self.connectivity_factor = connectivity_factor
        self.allow_disconnected_mobile = bool(allow_disconnected_mobile)
        self.exploratory_probability = float(exploratory_probability)
        self.exploratory_minfrac = (
            None if exploratory_minfrac is None else float(exploratory_minfrac)
        )
        self.system_type = system_type
        self.max_pairing_attempts = max(
            1, int(3 if max_pairing_attempts is None else max_pairing_attempts)
        )
        self.prefer_unbalanced = bool(prefer_unbalanced)
        self.surface_normal_axis = int(surface_normal_axis)
        self.last_attempt_count = 0
        self.descriptor = "CutAndSplicePairing"
        self.min_inputs = 2
        self._slab_clash_checker: SlabClashChecker | None = (
            _get_cached_slab_clash_checker(slab, blmin)
            if (self.test_dist_to_slab and len(self.slab) > 0)
            else None
        )
        self._pair_tables_cache: (
            tuple[
                tuple[Any, ...],
                tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None],
            ]
            | None
        ) = None
        self._slab_top_layer: tuple[np.ndarray, list[str], np.ndarray] | None = (
            _get_slab_top_layer(slab, self.surface_normal_axis)
            if (uses_surface(system_type) and self.test_dist_to_slab and len(slab) > 0)
            else None
        )
        self._slab_tables_cache: (
            tuple[tuple[Any, ...], tuple[np.ndarray | None, np.ndarray | None]] | None
        ) = None

    def _split_tag_zero(self) -> bool:
        return resolve_split_tag_zero(
            self.split_core_tag, self.system_type, self.target_tags
        )

    def _candidate_cut_normals(
        self, a1: Atoms, a2: Atoms, prepared: _PreparedCutParents
    ) -> list[np.ndarray]:
        pts1, pts2 = (
            (prepared.centers1, prepared.centers2)
            if self.target_tags is not None
            else (a1.get_positions(), a2.get_positions())
        )
        combined = np.vstack([pts1, pts2])
        centered = combined - np.mean(combined, axis=0)
        axis = self.surface_normal_axis
        in_plane = [i for i in range(3) if i != axis]
        is_sheet = slab_is_search_target(self.system_type)
        candidates: list[np.ndarray] = []

        def _collect(sub: list[int] | None) -> None:
            def _emit(vec: np.ndarray) -> None:
                if sub is None:
                    _append_unique_unit_vector(candidates, vec)
                else:
                    v3 = np.zeros(3, dtype=float)
                    v3[sub] = vec
                    _append_unique_unit_vector(candidates, v3)

            p1 = pts1 if sub is None else pts1[:, sub]
            p2 = pts2 if sub is None else pts2[:, sub]
            cent = centered if sub is None else centered[:, sub]
            _emit(np.mean(p2, axis=0) - np.mean(p1, axis=0))
            if len(cent) > 1:
                axes = _pca_sorted_eigenvectors(cent, descending=True)
                for ax in axes:
                    _emit(ax)
                if len(axes) >= 2:
                    _emit(axes[0] + axes[-1])
            if len(p2) > 0:
                delta = p2 - p1
                _emit(delta[int(np.argmax(np.linalg.norm(delta, axis=1)))])

        if uses_surface(self.system_type):
            _collect(in_plane)
        if not is_sheet:
            _collect(None)

        # Slot 6 always brings a fresh random direction; flip signs 50/50 for parent symmetry.
        candidates = candidates[:5]
        for basis in (
            _random_unit_vector(self.rng),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ):
            if len(candidates) >= 6:
                break
            vec = basis.copy()
            if is_sheet:
                vec[axis] = 0.0
            if candidates and len(candidates) < 5:
                orth = vec - float(np.dot(vec, candidates[0])) * candidates[0]
                if float(np.linalg.norm(orth)) > 1e-6:
                    _append_unique_unit_vector(candidates, orth)
            if len(candidates) < 6:
                _append_unique_unit_vector(candidates, vec)
        return [(-n if self.rng.random() < 0.5 else n) for n in candidates[:6]]

    def _rank_cuts(
        self,
        raw: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        prepared: _PreparedCutParents,
        *,
        prefer_unbalanced: bool,
        limit: int | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Score cut planes by ``(deficit, stoich_err, jittered_balance)`` and return ``(point, normal)``."""
        weights = prepared.weights
        total_w = int(np.sum(weights))
        nmin = prepared.nmin
        target = 0.5 * total_w
        jitter = 0.25 * total_w
        multi_species = len(prepared.sym_to_group_indices) > 1
        ranked: list[tuple[tuple[int, int, float], float, np.ndarray, np.ndarray]] = []

        for proj1, proj2, cut_projs, cut_pts, cut_n in raw:
            cnt1 = (proj1[None, :] > cut_projs[:, None]) @ weights
            cnt2 = (proj2[None, :] < cut_projs[:, None]) @ weights
            s_err = np.zeros(len(cut_projs), dtype=int)
            if multi_species:
                for g_idxs in prepared.sym_to_group_indices.values():
                    idx = np.asarray(g_idxs, dtype=int)
                    n_used = np.sum(
                        proj1[None, idx] > cut_projs[:, None], axis=1
                    ) + np.sum(proj2[None, idx] < cut_projs[:, None], axis=1)
                    s_err += np.abs(n_used - len(idx))
            for i in range(len(cut_projs)):
                c1, c2 = int(cnt1[i]), int(cnt2[i])
                deficit = max(0, nmin - c1) + max(0, nmin - c2)
                bal = abs(c1 - target) + abs(c2 - target)
                bal_key = -bal if prefer_unbalanced else bal
                ranked.append(
                    (
                        (
                            deficit,
                            int(s_err[i]),
                            bal_key + float(self.rng.uniform(0.0, jitter)),
                        ),
                        float(self.rng.random()),
                        cut_pts[i],
                        cut_n,
                    )
                )

        ranked.sort(key=lambda t: (t[0], t[1]))
        if limit is not None:
            ranked = ranked[:limit]
        return [(cp, cn) for _k, _t, cp, cn in ranked]

    def _candidate_cut_configurations(
        self,
        a1: Atoms,
        a2: Atoms,
        prepared: _PreparedCutParents,
        *,
        prefer_unbalanced: bool,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        c1, c2 = prepared.centers1, prepared.centers2
        base_pt = (
            0.5 * (np.mean(c1, axis=0) + np.mean(c2, axis=0))
            if self.target_tags is not None
            else 0.5
            * (
                np.mean(a1.get_positions(), axis=0)
                + np.mean(a2.get_positions(), axis=0)
            )
        )
        rel1, rel2 = c1 - base_pt, c2 - base_pt
        raw = []
        for cn in self._candidate_cut_normals(a1, a2, prepared):
            p1, p2 = rel1 @ cn, rel2 @ cn
            proj = np.concatenate([p1, p2])
            shifts = [0.0]
            if len(proj) > 1:
                ps = np.sort(proj)
                gaps = ps[1:] - ps[:-1]
                mids = ps[:-1] + 0.5 * gaps
                shifts.extend(float(mids[i]) for i in np.argsort(gaps)[-3:])
                shifts.append(float(np.median(proj)))
            elif len(proj) == 1:
                shifts.append(float(proj[0]))
            s_arr = np.asarray(shifts, dtype=float)
            raw.append(
                (p1, p2, s_arr, base_pt[None, :] + s_arr[:, None] * cn[None, :], cn)
            )
        return self._rank_cuts(
            raw,
            prepared,
            prefer_unbalanced=prefer_unbalanced,
            limit=12,
        )

    def _jittered_cut_configurations(
        self,
        configs: list[tuple[np.ndarray, np.ndarray]],
        prepared: _PreparedCutParents,
        *,
        prefer_unbalanced: bool,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        c1, c2 = prepared.centers1, prepared.centers2
        raw = []
        for cut_pt, cn in configs:
            norm = float(np.linalg.norm(cn))
            if not np.isfinite(norm) or norm <= _NORM_EPS:
                continue
            unit = cn / norm
            p1, p2 = c1 @ unit, c2 @ unit
            span = max(float(np.max(p1)), float(np.max(p2))) - min(
                float(np.min(p1)), float(np.min(p2))
            )
            new_pt = cut_pt + float(self.rng.uniform(-0.25 * span, 0.25 * span)) * unit
            raw.append(
                (p1, p2, np.array([float(np.dot(new_pt, unit))]), new_pt[None, :], cn)
            )
        return self._rank_cuts(raw, prepared, prefer_unbalanced=prefer_unbalanced)

    def _align_moving_to_reference(self, reference: Atoms, moving: Atoms) -> None:
        """Align the moving parent's principal-axis frame via index-invariant Chamfer fit."""
        ref_pos = np.asarray(reference.get_positions(), dtype=float)
        mov_pos = np.asarray(moving.get_positions(), dtype=float)
        if len(ref_pos) < 2 or len(ref_pos) != len(mov_pos):
            return
        ref_c, mov_c = ref_pos.mean(axis=0), mov_pos.mean(axis=0)
        c_ref, c_mov = ref_pos - ref_c, mov_pos - mov_c
        plane = (
            [i for i in range(3) if i != self.surface_normal_axis]
            if uses_surface(self.system_type)
            else None
        )
        ref_f = c_ref if plane is None else c_ref[:, plane]
        mov_f = c_mov if plane is None else c_mov[:, plane]
        ref_ax, mov_ax = _principal_axes(ref_f), _principal_axes(mov_f)
        best_err, best_aligned = None, None
        for signs in _PROPER_SIGNS_2D if plane is not None else _PROPER_SIGNS_3D:
            minor = ref_ax @ np.diag(signs) @ mov_ax.T
            rot = minor if plane is None else np.eye(3)
            if plane is not None:
                rot[np.ix_(plane, plane)] = minor
            aligned = c_mov @ rot.T
            dmat = cdist(aligned if plane is None else aligned[:, plane], ref_f)
            err = float(np.sum(np.min(dmat, axis=1)) + np.sum(np.min(dmat, axis=0)))
            if best_err is None or err < best_err:
                best_err, best_aligned = err, aligned
        if best_aligned is None:
            return
        if plane is None:
            moving.set_positions(best_aligned + ref_c)
            return
        placed = best_aligned + mov_c
        shift = ref_c - placed.mean(axis=0)
        shift[self.surface_normal_axis] = 0.0
        moving.set_positions(placed + shift)

    def _random_relative_rotation(self, moving: Atoms) -> None:
        positions = np.asarray(moving.get_positions(), dtype=float)
        if len(positions) < 2:
            return
        center = positions.mean(axis=0)
        if uses_surface(self.system_type):
            axis = np.zeros(3)
            axis[self.surface_normal_axis] = 1.0
        else:
            axis = _random_unit_vector(self.rng)
        rot = rotation_matrix_axis_angle(axis, float(self.rng.uniform(0.5, np.pi)))
        moving.set_positions(rotate_positions_about_point(positions, center, rot))

    def get_new_individual(self, parents: Any) -> tuple[Atoms | None, str]:
        f, m = parents
        indi = self.cross(f, m)
        desc = f"pairing: {f.info.get('confid')} {m.info.get('confid')}"
        if indi is None:
            return indi, desc
        indi = self.initialize_individual(f, indi)
        indi.info["data"]["parents"] = [f.info.get("confid"), m.info.get("confid")]
        return self.finalize_individual(indi), desc

    def _positions_clash(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
        pbc: np.ndarray,
        cell_arr: np.ndarray,
        *,
        req_matrix: np.ndarray | None = None,
        skip_mask: np.ndarray | None = None,
        tags: np.ndarray | None = None,
        check_slab: bool = True,
    ) -> bool:
        if not self.blmin:
            return False
        if mobile_self_clash_arrays(
            numbers,
            positions,
            pbc,
            cell_arr,
            self.blmin,
            req_matrix=req_matrix,
            skip_mask=skip_mask if self.use_tags else None,
            tags=tags if self.use_tags else None,
            split_tag_zero=self._split_tag_zero() if self.use_tags else True,
        ):
            return True
        return bool(
            check_slab
            and self._slab_clash_checker is not None
            and self._slab_clash_checker.is_too_close(numbers, positions)
        )

    def _is_connected(
        self,
        positions: np.ndarray,
        prepared: _PreparedCutParents,
        cell_arr: np.ndarray,
        use_mic: bool,
    ) -> bool:
        if len(positions) < 2 or prepared.bond_thresh is None:
            return True
        return positions_are_connected(
            positions,
            prepared.bond_thresh,
            cell=cell_arr,
            pbc=prepared.pbc,
            use_mic=use_mic,
            same_moiety_mask=prepared.same_moiety_mask if self.use_tags else None,
        )

    def _slab_seat_tables(
        self, numbers: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return cached ``(slab_req_matrix, top_bond_thresh)`` for mobile ``numbers``."""
        cf_key = connectivity_factor_cache_key(
            normalize_connectivity_factor(self.connectivity_factor)
        )
        key = (numbers.tobytes(), cf_key)
        if self._slab_tables_cache is not None and self._slab_tables_cache[0] == key:
            return self._slab_tables_cache[1]
        slab_req = (
            blmin_matrix(numbers, self.blmin, self.slab.get_atomic_numbers())
            if self.blmin
            else None
        )
        top_bond = (
            bond_threshold_for_zs(
                numbers,
                self.connectivity_factor,
                other_radii=self._slab_top_layer[2],
                other_symbols=self._slab_top_layer[1],
            )
            if self._slab_top_layer is not None
            else None
        )
        self._slab_tables_cache = (key, (slab_req, top_bond))
        return slab_req, top_bond

    def _seat_if_surface(
        self, pos: np.ndarray, numbers: np.ndarray, movable_mask: np.ndarray | None
    ) -> np.ndarray:
        if (
            uses_surface(self.system_type)
            and self.test_dist_to_slab
            and len(self.slab) > 0
        ):
            slab_req, top_bond = self._slab_seat_tables(numbers)
            return seat_positions_onto_slab(
                pos,
                numbers,
                self.slab,
                self.blmin,
                connectivity_factor=self.connectivity_factor,
                surface_normal_axis=self.surface_normal_axis,
                movable_mask=movable_mask,
                is_projectable=True,
                top_layer_info=self._slab_top_layer,
                top_bond_thresh=top_bond,
                slab_req_matrix=slab_req,
            )
        return pos

    def _dock_seam_and_repair(
        self,
        pos: np.ndarray,
        prepared: _PreparedCutParents,
        cut_normal: np.ndarray,
        cell_arr: np.ndarray,
        *,
        preserve_sheet: bool,
        can_project: bool,
        use_mic_seam: bool,
        check_conn: bool,
        movable_mask: np.ndarray | None,
    ) -> np.ndarray:
        """Apply rigid-half seam separation, rigid reconnection, and slab seating."""
        out = pos
        if (
            not preserve_sheet
            and self.target_tags is None
            and can_project
            and prepared.last_p1_mask is not None
            and self._positions_clash(
                prepared.numbers,
                out,
                prepared.pbc,
                cell_arr,
                req_matrix=prepared.req_matrix,
                skip_mask=prepared.same_moiety_mask,
                tags=prepared.orig_tags,
                check_slab=False,
            )
        ):
            p1_m, p2_m = prepared.last_p1_mask, ~prepared.last_p1_mask
            norm = float(np.linalg.norm(cut_normal))
            if bool(np.any(p1_m)) and bool(np.any(p2_m)) and norm > _NORM_EPS:
                unit_n = np.asarray(cut_normal, dtype=float) / norm
                max_shift = (
                    2.0 * float(np.max(prepared.req_matrix))
                    if (prepared.req_matrix is not None and prepared.req_matrix.size)
                    else 4.0
                )
                t_sep = _analytical_axis_clearance_shift(
                    out[p1_m],
                    prepared.numbers[p1_m],
                    out[p2_m],
                    prepared.numbers[p2_m],
                    unit_n,
                    self.blmin,
                    is_projectable=True,
                    cell=cell_arr,
                    pbc=prepared.pbc,
                    use_mic=use_mic_seam,
                )
                if 0.0 < t_sep <= max_shift:
                    out = out.copy()
                    out[p1_m] += 0.5 * t_sep * unit_n
                    out[p2_m] -= 0.5 * t_sep * unit_n

        if (
            check_conn
            and prepared.bond_thresh is not None
            and not self._is_connected(out, prepared, cell_arr, use_mic_seam)
        ):
            rec_tags = (
                _expand_atomic_tag_zero(prepared.orig_tags)
                if (self.use_tags and self._split_tag_zero())
                else prepared.orig_tags
            )
            out = _reconnect_positions(
                out,
                prepared.bond_thresh,
                cell=cell_arr,
                pbc=prepared.pbc,
                use_mic=use_mic_seam,
                movable_mask=movable_mask,
                tags=rec_tags,
                use_tags=self.use_tags,
            )
        if not preserve_sheet and can_project:
            out = self._seat_if_surface(out, prepared.numbers, movable_mask)
        return out

    def _build_child(
        self,
        pos: np.ndarray,
        prepared: _PreparedCutParents,
        parent_full: Atoms,
        newcell: np.ndarray,
        cell_arr: np.ndarray,
    ) -> Atoms:
        n_slab = len(self.slab)
        cand = parent_full[n_slab:].copy()
        cand.calc = None
        cand.set_constraint()
        cand.arrays.pop("forces", None)
        cand.set_positions(pos, apply_constraint=False)
        cand.set_cell(cell_arr, scale_atoms=False)
        cand.set_pbc(prepared.pbc)
        cand.set_tags(prepared.orig_tags)
        if n_slab > 0:
            slab_part = parent_full[:n_slab].copy()
            slab_part.calc = None
            slab_part.arrays.pop("forces", None)
            slab_part.set_positions(self.slab.get_positions(), apply_constraint=False)
            slab_part.set_constraint(self.slab.constraints)
            for key, arr in self.slab.arrays.items():
                slab_part.arrays.setdefault(key, arr.copy())
            out_child = slab_part + cand
        else:
            out_child = cand
        assert_offspring_integrity(out_child, parent_full)
        out_child.set_cell(newcell, scale_atoms=False)
        out_child.set_pbc(parent_full.get_pbc())
        if not uses_surface(self.system_type):
            out_child.center()
        return out_child

    def _cross_mode(
        self,
        a1: Atoms,
        a2: Atoms,
        parent_full: Atoms,
        newcell: np.ndarray,
        *,
        minfrac: float | None,
        prefer_unbalanced: bool,
    ) -> Atoms | None:
        a1_copy, a2_copy = a1.copy(), a2.copy()
        a1_copy.set_constraint()
        a2_copy.set_constraint()
        preserve_sheet = slab_is_search_target(self.system_type)
        keep_frame = preserve_sheet or (self.target_tags is not None)
        can_project = (not preserve_sheet) and is_blmin_projectable(
            a1_copy.get_atomic_numbers(),
            self.blmin,
            slab_numbers=self.slab.get_atomic_numbers()
            if self.test_dist_to_slab and len(self.slab) > 0
            else None,
        )
        use_mic_seam = uses_surface(self.system_type) and bool(
            np.any(parent_full.get_pbc())
        )
        check_conn = (
            not preserve_sheet
            and not self.allow_disconnected_mobile
            and self.n_top >= 2
        )
        cell_arr = np.asarray(newcell, dtype=float)
        pass1_pos: tuple[np.ndarray, np.ndarray] | None = None
        pass1_prep: _PreparedCutParents | None = None
        cached_configs: list[tuple[np.ndarray, np.ndarray]] = []
        clone_fallback: Atoms | None = None

        def _unwrap(dst: Atoms, src: Atoms) -> None:
            p = src.get_positions().copy()
            if not self.use_tags and not uses_surface(self.system_type):
                dst.set_positions(
                    center_positions_in_cell(p, dst.cell.array), apply_constraint=False
                )
                return
            dst.set_positions(p, apply_constraint=False)
            unwrap_ga_mobile_pbc(
                dst,
                self.system_type,
                gather_tags=self.use_tags,
                unwrap_cluster=(not self.use_tags) or uses_surface(self.system_type),
            )

        def _is_parent_clone(
            pos: np.ndarray, prep: _PreparedCutParents, differs: bool
        ) -> bool:
            return (
                differs
                and len(prep.target_groups) > 1
                and (
                    not moved_past_identity(pos, prep.pos1, cell=cell_arr, pbc=prep.pbc)
                    or not moved_past_identity(
                        pos, prep.pos2, cell=cell_arr, pbc=prep.pbc
                    )
                )
            )

        for counter in range(1, self.max_pairing_attempts + 1):
            if counter == 1:
                _unwrap(a1_copy, a1)
                _unwrap(a2_copy, a2)
                if not keep_frame:
                    self._align_moving_to_reference(a1_copy, a2_copy)
                pass1_pos = (
                    a1_copy.get_positions().copy(),
                    a2_copy.get_positions().copy(),
                )
                pass1_prep = self._build_cut_parent_cache(
                    a1_copy, a2_copy, minfrac=minfrac
                )
                prepared = pass1_prep
                cached_configs = (
                    self._candidate_cut_configurations(
                        a1_copy,
                        a2_copy,
                        prepared,
                        prefer_unbalanced=prefer_unbalanced,
                    )
                    if prepared
                    else []
                )
                cut_configs = cached_configs
            elif (
                (counter == 2 or keep_frame)
                and cached_configs
                and pass1_prep
                and pass1_pos
            ):
                a1_copy.set_positions(pass1_pos[0], apply_constraint=False)
                a2_copy.set_positions(pass1_pos[1], apply_constraint=False)
                prepared = pass1_prep
                cut_configs = self._jittered_cut_configurations(
                    cached_configs,
                    prepared,
                    prefer_unbalanced=prefer_unbalanced,
                )
            else:
                if pass1_pos is not None:
                    a1_copy.set_positions(pass1_pos[0], apply_constraint=False)
                    a2_copy.set_positions(pass1_pos[1], apply_constraint=False)
                if not keep_frame:
                    self._random_relative_rotation(a2_copy)
                prepared = self._build_cut_parent_cache(
                    a1_copy, a2_copy, minfrac=minfrac
                )
                cut_configs = (
                    self._candidate_cut_configurations(
                        a1_copy,
                        a2_copy,
                        prepared,
                        prefer_unbalanced=prefer_unbalanced,
                    )
                    if prepared
                    else []
                )
            if prepared is None:
                continue

            movable_mask = (
                None
                if self.target_tags is None
                else np.isin(prepared.orig_tags, list(self.target_tags))
            )
            parents_differ = moved_past_identity(
                prepared.pos1, prepared.pos2, cell=cell_arr, pbc=prepared.pbc
            )
            eff_conn = check_conn and (
                self._is_connected(prepared.pos1, prepared, cell_arr, use_mic_seam)
                and self._is_connected(prepared.pos2, prepared, cell_arr, use_mic_seam)
            )

            fallback_pos: np.ndarray | None = None
            for cut_p, cut_n in cut_configs:
                self.last_attempt_count += 1
                newpos = self._evaluate_cut_positions(prepared, cut_p, cut_n)
                if newpos is None:
                    continue
                newpos = self._dock_seam_and_repair(
                    newpos,
                    prepared,
                    cut_n,
                    cell_arr,
                    preserve_sheet=preserve_sheet,
                    can_project=can_project,
                    use_mic_seam=use_mic_seam,
                    check_conn=eff_conn,
                    movable_mask=movable_mask,
                )
                clashes = self._positions_clash(
                    prepared.numbers,
                    newpos,
                    prepared.pbc,
                    cell_arr,
                    req_matrix=prepared.req_matrix,
                    skip_mask=prepared.same_moiety_mask,
                    tags=prepared.orig_tags,
                )
                if not clashes and (
                    (not eff_conn)
                    or self._is_connected(newpos, prepared, cell_arr, use_mic_seam)
                ):
                    child = self._build_child(
                        newpos, prepared, parent_full, newcell, cell_arr
                    )
                    if _is_parent_clone(newpos, prepared, parents_differ):
                        if clone_fallback is None:
                            clone_fallback = child
                        continue
                    return child
                if can_project and fallback_pos is None:
                    fallback_pos = newpos

            if fallback_pos is not None:
                repaired_pos = self._seat_if_surface(
                    project_steric_and_connectivity(
                        fallback_pos,
                        prepared.numbers,
                        self.blmin,
                        cell=cell_arr,
                        pbc=prepared.pbc,
                        tags=prepared.orig_tags,
                        use_tags=self.use_tags,
                        split_tag_zero=self._split_tag_zero(),
                        movable_mask=movable_mask,
                        slab=self.slab
                        if self.test_dist_to_slab and len(self.slab) > 0
                        else None,
                        test_dist_to_slab=self.test_dist_to_slab,
                        use_mic=use_mic_seam,
                        check_connectivity=eff_conn,
                        connectivity_factor=self.connectivity_factor,
                        surface_normal_axis=self.surface_normal_axis,
                        max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
                        margin=DEFAULT_PROJECTION_MARGIN,
                        rng=self.rng,
                        req_matrix=prepared.req_matrix,
                        req_cross_mov=(
                            self._slab_seat_tables(prepared.numbers)[0]
                            if (self.test_dist_to_slab and len(self.slab) > 0)
                            else None
                        ),
                    ),
                    prepared.numbers,
                    movable_mask,
                )
                if not self._positions_clash(
                    prepared.numbers,
                    repaired_pos,
                    prepared.pbc,
                    cell_arr,
                    req_matrix=prepared.req_matrix,
                    skip_mask=prepared.same_moiety_mask,
                    tags=prepared.orig_tags,
                ) and (
                    (not eff_conn)
                    or self._is_connected(
                        repaired_pos, prepared, cell_arr, use_mic_seam
                    )
                ):
                    child = self._build_child(
                        repaired_pos, prepared, parent_full, newcell, cell_arr
                    )
                    if _is_parent_clone(repaired_pos, prepared, parents_differ):
                        if clone_fallback is None:
                            clone_fallback = child
                        continue
                    return child

        return clone_fallback

    def cross(self, a1: Atoms, a2: Atoms) -> Atoms | None:
        """Cross two parent structures into a valid, motif-preserving offspring."""
        parent_full = a1
        if len(a1) != len(self.slab) + self.n_top:
            raise SCGOValidationError("Wrong size of structure to optimize")
        if len(a1) != len(a2):
            raise SCGOValidationError("The two structures do not have the same length")
        a1_mob, a2_mob = a1[len(a1) - self.n_top :], a2[len(a2) - self.n_top :]
        if not np.array_equal(a1_mob.numbers, a2_mob.numbers):
            raise SCGOValidationError(
                "Trying to pair two structures with different stoichiometry"
            )
        if (self.use_tags or self.target_tags is not None) and not np.array_equal(
            a1_mob.get_tags(), a2_mob.get_tags()
        ):
            raise SCGOValidationError(
                "Trying to pair two structures with different tags"
            )
        cell1, cell2 = a1_mob.get_cell(), a2_mob.get_cell()
        if not np.allclose(cell1, cell2):
            raise SCGOValidationError("Parent cells are not the same")
        newcell = np.copy(cell1)
        self.last_attempt_count = 0

        has_exploratory = (
            self.exploratory_probability > 0.0
            and self.exploratory_minfrac is not None
            and not math.isclose(
                self.exploratory_minfrac,
                0.0 if self.minfrac is None else float(self.minfrac),
            )
        )
        if not has_exploratory:
            return self._cross_mode(
                a1_mob,
                a2_mob,
                parent_full,
                newcell,
                minfrac=self.minfrac,
                prefer_unbalanced=self.prefer_unbalanced,
            )

        primary = (self.minfrac, self.prefer_unbalanced)
        exploratory = (self.exploratory_minfrac, True)
        order = (
            (exploratory, primary)
            if self.rng.random() < self.exploratory_probability
            else (primary, exploratory)
        )
        for mf, unbal in order:
            child = self._cross_mode(
                a1_mob,
                a2_mob,
                parent_full,
                newcell,
                minfrac=mf,
                prefer_unbalanced=unbal,
            )
            if child is not None:
                return child
        return None

    def _build_cut_parent_cache(
        self, a1: Atoms, a2: Atoms, *, minfrac: float | None = None
    ) -> _PreparedCutParents | None:
        symbols = a1.get_chemical_symbols()
        orig_tags = np.asarray(a1.get_tags(), dtype=int)
        numbers, pbc = a1.get_atomic_numbers(), a1.get_pbc()
        pos1 = np.ascontiguousarray(a1.positions, dtype=float)
        pos2 = np.ascontiguousarray(a2.positions, dtype=float)
        target_set = None if self.target_tags is None else set(self.target_tags)
        skip_tag = 0 if slab_is_search_target(self.system_type) else None

        unit_groups = build_mobile_units(
            orig_tags,
            use_tags=self.use_tags,
            split_core_tag=self.split_core_tag,
            sort_tags=True,
        )

        target_groups: list[tuple[tuple[str, bool], np.ndarray, int]] = []
        fixed_groups: list[np.ndarray] = []
        rel_vecs1: dict[int, np.ndarray] = {}
        rel_vecs2: dict[int, np.ndarray] = {}
        sym_to_groups: dict[tuple[str, bool], list[int]] = {}
        c1_list, c2_list, w_list = [], [], []

        for indices in unit_groups:
            orig_tag = int(orig_tags[indices[0]])
            if target_set is not None and orig_tag not in target_set:
                fixed_groups.append(indices)
                continue
            g_idx = len(target_groups)
            s_key = (
                "".join(symbols[j] for j in indices),
                bool(self.use_tags and orig_tag == 0),
            )
            target_groups.append((s_key, indices, orig_tag))
            sym_to_groups.setdefault(s_key, []).append(g_idx)
            w_list.append(len(indices))
            if len(indices) == 1:
                i0 = int(indices[0])
                c1_list.append(pos1[i0])
                c2_list.append(pos2[i0])
            else:
                p1_g, p2_g = pos1[indices], pos2[indices]
                c1, c2 = np.mean(p1_g, axis=0), np.mean(p2_g, axis=0)
                c1_list.append(c1)
                c2_list.append(c2)
                if not (skip_tag is not None and orig_tag == int(skip_tag)):
                    rel_vecs1[g_idx], rel_vecs2[g_idx] = p1_g - c1, p2_g - c2

        if not target_groups:
            return None
        weights = np.asarray(w_list, dtype=int)
        eff_mf = self.minfrac if minfrac is None else minfrac
        raw_nmin = (
            1 if eff_mf is None else max(1, int(np.ceil(eff_mf * int(np.sum(weights)))))
        )
        nmin = min(raw_nmin, _max_feasible_both_parent_atoms(weights.tolist()))

        eff_split = self._split_tag_zero()
        table_key = (
            np.ascontiguousarray(numbers, dtype=int).tobytes(),
            np.ascontiguousarray(orig_tags, dtype=int).tobytes(),
            bool(self.use_tags),
            bool(eff_split),
            connectivity_factor_cache_key(
                normalize_connectivity_factor(self.connectivity_factor)
            ),
        )
        if (
            self._pair_tables_cache is not None
            and self._pair_tables_cache[0] == table_key
        ):
            req_mat, same_mask, bond_thresh = self._pair_tables_cache[1]
        else:
            req_mat = blmin_matrix(numbers, self.blmin) if self.blmin else None
            same_mask = (
                build_same_moiety_mask(orig_tags, split_tag_zero=eff_split)
                if self.use_tags
                else None
            )
            bond_thresh = (
                bond_threshold_for_zs(numbers, self.connectivity_factor)
                if len(numbers) >= 2
                else None
            )
            if self.use_tags and req_mat is not None and bond_thresh is not None:
                pos_tags = orig_tags > 0
                cross_ads = (
                    pos_tags[:, None]
                    & pos_tags[None, :]
                    & (orig_tags[:, None] != orig_tags[None, :])
                )
                if bool(np.any(cross_ads)):
                    req_mat = req_mat.copy()
                    req_mat[cross_ads] = np.maximum(
                        req_mat[cross_ads],
                        bond_thresh[cross_ads] + _CLEARANCE_MARGIN_A,
                    )
            self._pair_tables_cache = (table_key, (req_mat, same_mask, bond_thresh))

        return _PreparedCutParents(
            pos1,
            pos2,
            orig_tags,
            numbers,
            np.asarray(a1.cell, dtype=float),
            pbc,
            fixed_groups,
            target_groups,
            np.asarray(c1_list, dtype=float),
            np.asarray(c2_list, dtype=float),
            weights,
            sym_to_groups,
            nmin,
            rel_vecs1,
            rel_vecs2,
            req_mat,
            same_mask,
            bond_thresh,
        )

    def _groups_spatially_overlap(
        self,
        prep: _PreparedCutParents,
        origin_a: int,
        g_a: int,
        g_b: int,
    ) -> bool:
        """Return True if opposite-parent moieties ``(origin_a, g_a)`` and ``(1 - origin_a, g_b)`` clash."""
        if prep.cross_clash_12 is None:
            use_mic = prep.pbc is not None and bool(np.any(prep.pbc))
            dists_12 = _geom_pairwise_distances(
                prep.pos1,
                prep.pos2,
                cell=prep.cell if use_mic else None,
                pbc=prep.pbc if use_mic else None,
                use_mic=use_mic,
            )
            req = (
                prep.req_matrix
                if prep.req_matrix is not None
                else MIN_ATOMIC_DISTANCE_WARNING
            )
            prep.cross_clash_12 = dists_12 < req
        atoms_a = prep.target_groups[g_a][1]
        atoms_b = prep.target_groups[g_b][1]
        if origin_a == 0:
            return bool(np.any(prep.cross_clash_12[np.ix_(atoms_a, atoms_b)]))
        return bool(np.any(prep.cross_clash_12[np.ix_(atoms_b, atoms_a)]))

    def _evaluate_cut_positions(
        self, prep: _PreparedCutParents, cutting_point: Any, cutting_normal: Any
    ) -> np.ndarray | None:
        cut_p = np.asarray(cutting_point, dtype=float).reshape(3)
        cut_n = np.asarray(cutting_normal, dtype=float).reshape(3)
        d1, d2 = (prep.centers1 - cut_p) @ cut_n, (prep.centers2 - cut_p) @ cut_n

        use_total: dict[tuple[str, bool], list[tuple[int, int]]] = {}
        count1 = count2 = 0
        for s, g_indices in prep.sym_to_group_indices.items():
            need = len(g_indices)
            used_raw: list[tuple[int, int, float]] = []
            not_used: list[tuple[int, int, float]] = []
            for g in g_indices:
                v2 = float(d2[g])
                v1 = float(d1[g])
                (used_raw if v2 < 0.0 else not_used).append((1, g, abs(v2)))
                (used_raw if v1 > 0.0 else not_used).append((0, g, abs(v1)))

            # Deduplicate spatially overlapping opposite-parent placements across
            # all group indices (not only matching g), keeping the deeper side and
            # discarding the overlapping copy so backfill cannot re-select it.
            used_raw.sort(key=lambda item: (-item[2], -item[0], item[1]))
            used: list[tuple[int, int, float]] = []
            for cand in used_raw:
                o_c, g_c, _ = cand
                if any(
                    o_u != o_c and self._groups_spatially_overlap(prep, o_u, g_u, g_c)
                    for o_u, g_u, _ in used
                ):
                    continue
                used.append(cand)

            if len(used) < need:
                not_used.sort(key=lambda item: (item[2], -item[0], item[1]))
                skipped: list[tuple[int, int, float]] = []
                for cand in not_used:
                    if len(used) >= need:
                        break
                    o_c, g_c, _ = cand
                    if any(
                        o_u != o_c
                        and self._groups_spatially_overlap(prep, o_u, g_u, g_c)
                        for o_u, g_u, _ in used
                    ):
                        skipped.append(cand)
                        continue
                    used.append(cand)
                if len(used) < need and skipped:
                    used.extend(skipped[: need - len(used)])
            elif len(used) > need:
                used = used[:need]
            chosen = [(origin, g) for origin, g, _ in used]
            for origin, g in chosen:
                if origin == 0:
                    count1 += int(prep.weights[g])
                else:
                    count2 += int(prep.weights[g])
            use_total[s] = chosen

        if count1 < prep.nmin or count2 < prep.nmin:
            return None
        if len(prep.target_groups) == 1 and (not prep.fixed_groups or count2 < 1):
            return None

        newpos = np.empty((len(prep.numbers), 3), dtype=float)
        p1_mask = np.zeros(len(prep.numbers), dtype=bool)
        skip_tag = 0 if slab_is_search_target(self.system_type) else None
        for indices in prep.fixed_groups:
            newpos[indices] = prep.pos1[indices]
            p1_mask[indices] = True
        for s, indices, orig_tag in prep.target_groups:
            origin, g_src = use_total[s].pop()
            if origin == 0:
                p1_mask[indices] = True
            if skip_tag is not None and orig_tag == int(skip_tag):
                newpos[indices] = (prep.pos1 if origin == 0 else prep.pos2)[
                    prep.target_groups[g_src][1]
                ]
                continue
            newcop = prep.centers1[g_src] if origin == 0 else prep.centers2[g_src]
            if len(indices) == 1:
                newpos[indices[0]] = newcop
            else:
                newpos[indices] = newcop + (
                    prep.rel_vecs1[g_src] if origin == 0 else prep.rel_vecs2[g_src]
                )
        prep.last_p1_mask = p1_mask
        return newpos
