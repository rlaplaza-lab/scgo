"""Implementation of the cut-and-splice pairing operator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scgo.exceptions import (
    SCGOValidationError,
)

import numpy as np
from ase import Atoms
from ase_ga.offspring_creator import OffspringCreator
from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    build_same_moiety_mask,
    mobile_self_clash_arrays,
    unwrap_ga_mobile_pbc,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _get_cached_slab_clash_checker,
    _pca_sorted_eigenvectors,
    center_positions_in_cell,
    is_blmin_projectable,
)
from scgo.ase_ga_patches.mutations._operator_base import assert_offspring_integrity
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MAX_STEPS,
    DEFAULT_PROJECTION_MARGIN,
    project_steric_and_connectivity,
)
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types import SystemType, slab_is_search_target, uses_surface
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
    random_unit_vector as _random_unit_vector,
    rotation_matrix_axis_angle,
)
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng


def _principal_axes(positions):
    """Orthonormal axes, largest variance first, with a positive determinant."""
    centered = np.asarray(positions, dtype=float)
    centered = centered - centered.mean(axis=0)
    axes = np.column_stack(_pca_sorted_eigenvectors(centered, descending=True))
    if float(np.linalg.det(axes)) < 0.0:
        axes = axes.copy()
        axes[:, -1] *= -1.0
    return axes


def _proper_axis_signs(dimension):
    """Sign patterns that keep a right-handed axis frame."""
    if dimension == 2:
        return (np.ones(2), np.array([-1.0, -1.0]))
    return (
        np.ones(3),
        np.array([-1.0, -1.0, 1.0]),
        np.array([-1.0, 1.0, -1.0]),
        np.array([1.0, -1.0, -1.0]),
    )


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
    """Per-pass precomputed Cartesian group centroids and stoichiometry for fast cuts."""

    pos1: np.ndarray
    pos2: np.ndarray
    orig_tags: np.ndarray
    numbers: np.ndarray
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


class CutAndSplicePairing(OffspringCreator):
    """Deaven-Ho cut-and-splice pairing for fixed-cell clusters and supported systems.

    Supports rigid-moiety preservation via ``use_tags`` (with optional per-atom
    core cutting via ``split_core_tag``) and subset targeting via ``target_tags``.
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
    ) -> None:
        rng = _ensure_rng(rng)
        OffspringCreator.__init__(self, verbose, rng=rng)
        self.slab = slab
        self.n_top = n_top
        self.blmin = blmin
        self.minfrac = minfrac
        self.test_dist_to_slab = test_dist_to_slab
        self.use_tags = use_tags
        self.target_tags = target_tags
        self.split_core_tag = split_core_tag
        self.last_attempt_count = 0
        if len(self.slab) > 0 and not uses_surface(system_type):
            raise SCGOValidationError(
                "CutAndSplicePairing received slab atoms with non-surface "
                f"system_type={system_type!r}. Set system_type to a surface_* type."
            )
        self.system_type = system_type
        # Fixed-cell retries walk a short chain: shape-aligned cuts, then
        # jitter, then a new relative orientation (default 3 passes).
        self.max_pairing_attempts = max(
            1, int(3 if max_pairing_attempts is None else max_pairing_attempts)
        )
        self.prefer_unbalanced = bool(prefer_unbalanced)
        self.surface_normal_axis = int(surface_normal_axis)

        self.descriptor = "CutAndSplicePairing"
        self.min_inputs = 2

        # Pre-build the cached slab clash checker so slab positions and PBC
        # images are expanded only once per pairing operator instance.
        # The checker is rebuilt if test_dist_to_slab is False or slab is empty.
        if self.test_dist_to_slab and len(self.slab) > 0:
            self._slab_clash_checker: SlabClashChecker | None = (
                _get_cached_slab_clash_checker(slab, blmin)
            )
        else:
            self._slab_clash_checker = None
        self._pair_tables_cache: (
            tuple[
                tuple[bytes, bytes, bool, bool],
                tuple[np.ndarray | None, np.ndarray | None],
            ]
            | None
        ) = None

    def _cut_unit_index_groups(
        self, tags: np.ndarray, tag_value: int
    ) -> list[np.ndarray]:
        """Per-atom units for split core tag 0; otherwise one rigid group."""
        indices = np.where(tags == tag_value)[0]
        if self.split_core_tag and int(tag_value) == 0:
            return [indices[i : i + 1] for i in range(len(indices))]
        return [indices]

    def _group_centers_and_weights(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        orig_tags = atoms.get_tags()
        group_tags = orig_tags if self.use_tags else np.arange(len(atoms))
        target_tags_set = None if self.target_tags is None else set(self.target_tags)
        centers = []
        weights = []
        for tag in np.unique(group_tags):
            for indices in self._cut_unit_index_groups(group_tags, int(tag)):
                if (
                    target_tags_set is not None
                    and int(orig_tags[indices[0]]) not in target_tags_set
                ):
                    continue
                centers.append(np.mean(atoms.positions[indices], axis=0))
                weights.append(len(indices))
        return np.asarray(centers, dtype=float), np.asarray(weights, dtype=int)

    def _candidate_cut_normals(
        self,
        a1: Atoms,
        a2: Atoms,
        *,
        centers_a1: np.ndarray | None = None,
        centers_a2: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        if self.target_tags is not None:
            if centers_a1 is None or centers_a2 is None:
                centers_a1, _ = self._group_centers_and_weights(a1)
                centers_a2, _ = self._group_centers_and_weights(a2)
            if (
                centers_a1.ndim == 2
                and len(centers_a1) > 0
                and centers_a2.shape == centers_a1.shape
            ):
                pts1, pts2 = centers_a1, centers_a2
            else:
                pts1, pts2 = a1.get_positions(), a2.get_positions()
        else:
            pts1, pts2 = a1.get_positions(), a2.get_positions()

        combined = np.vstack([pts1, pts2])
        centered = combined - np.mean(combined, axis=0)
        candidates: list[np.ndarray] = []

        _append_unique_unit_vector(
            candidates,
            np.mean(pts2, axis=0) - np.mean(pts1, axis=0),
        )

        if len(centered) > 1:
            axes = _pca_sorted_eigenvectors(centered, descending=True)
            for axis in axes:
                _append_unique_unit_vector(candidates, axis)
            if len(axes) >= 2:
                _append_unique_unit_vector(candidates, axes[0] + axes[-1])

        parent_delta = pts2 - pts1
        if len(parent_delta) > 0:
            _append_unique_unit_vector(
                candidates,
                parent_delta[int(np.argmax(np.linalg.norm(parent_delta, axis=1)))],
            )

        if len(candidates) < 6:
            for basis_axis in (
                _random_unit_vector(self.rng),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            ):
                if len(candidates) >= 6:
                    break
                vec = basis_axis.copy()
                if candidates:
                    orth = vec - float(np.dot(vec, candidates[0])) * candidates[0]
                    if float(np.linalg.norm(orth)) > 1e-6:
                        _append_unique_unit_vector(candidates, orth)
                if len(candidates) < 6:
                    _append_unique_unit_vector(candidates, vec)

        return candidates[:6]

    def _effective_nmin(self, total_weight: int) -> int:
        return (
            1
            if self.minfrac is None
            else max(1, int(np.ceil(self.minfrac * total_weight)))
        )

    def _score_cut_counts(
        self, count1: int, count2: int, nmin: int, target: float
    ) -> tuple[int, float]:
        balance = abs(count1 - target) + abs(count2 - target)
        deficit = max(0, nmin - count1) + max(0, nmin - count2)
        return (deficit, -balance) if self.prefer_unbalanced else (deficit, balance)

    def _break_score_ties(self, configs: list[Any]) -> list[Any]:
        """Shuffle equal scores. A legal cut still stays ahead of an illegal one."""
        if len(configs) < 2:
            return configs
        grouped = []
        current = [configs[0]]
        for item in configs[1:]:
            if item[0] == current[0][0]:
                current.append(item)
            else:
                grouped.append(current)
                current = [item]
        grouped.append(current)
        ordered = []
        for group in grouped:
            if len(group) == 1:
                ordered.extend(group)
                continue
            order = np.arange(len(group))
            self.rng.shuffle(order)
            ordered.extend(group[int(index)] for index in order)
        return ordered

    def _resolve_cut_centers(
        self,
        a1: Atoms,
        a2: Atoms,
        prepared: _PreparedCutParents | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if prepared is not None:
            centers_a1, centers_a2, weights = (
                prepared.centers1,
                prepared.centers2,
                prepared.weights,
            )
        else:
            centers_a1, weights = self._group_centers_and_weights(a1)
            centers_a2, _ = self._group_centers_and_weights(a2)
        if (
            centers_a1.ndim != 2
            or len(centers_a1) == 0
            or centers_a2.shape != centers_a1.shape
        ):
            return None
        return centers_a1, centers_a2, weights

    def _candidate_cut_configurations(
        self,
        a1: Atoms,
        a2: Atoms,
        cell: Any = None,
        *,
        prepared: _PreparedCutParents | None = None,
    ) -> list[Any]:
        del cell
        resolved = self._resolve_cut_centers(a1, a2, prepared)
        if resolved is None:
            return []
        centers_a1, centers_a2, weights = resolved
        if self.target_tags is not None:
            base_cut_point = 0.5 * (
                np.mean(centers_a1, axis=0) + np.mean(centers_a2, axis=0)
            )
        else:
            base_cut_point = 0.5 * (
                np.mean(a1.get_positions(), axis=0)
                + np.mean(a2.get_positions(), axis=0)
            )

        total_weight = int(np.sum(weights))
        nmin = self._effective_nmin(total_weight)
        target = 0.5 * total_weight
        rel_a1 = centers_a1 - base_cut_point
        rel_a2 = centers_a2 - base_cut_point
        cut_candidates = []

        for cut_normal in self._candidate_cut_normals(
            a1, a2, centers_a1=centers_a1, centers_a2=centers_a2
        ):
            proj1 = rel_a1 @ cut_normal
            proj2 = rel_a2 @ cut_normal
            projections = np.concatenate([proj1, proj2])
            shifts = [0.0]
            if len(projections) > 1:
                proj_sorted = np.sort(projections)
                gaps = proj_sorted[1:] - proj_sorted[:-1]
                midpoints = proj_sorted[:-1] + gaps / 2.0
                shifts.extend(float(midpoints[idx]) for idx in np.argsort(gaps)[-3:])
                shifts.append(float(np.median(projections)))
            elif len(projections) == 1:
                shifts.append(float(projections[0]))

            shifts_arr = np.asarray(shifts, dtype=float)
            cut_points = (
                base_cut_point[None, :] + shifts_arr[:, None] * cut_normal[None, :]
            )
            counts1 = (proj1[None, :] > shifts_arr[:, None]) @ weights
            counts2 = (proj2[None, :] < shifts_arr[:, None]) @ weights
            for s_idx in range(len(shifts_arr)):
                score = self._score_cut_counts(
                    int(counts1[s_idx]), int(counts2[s_idx]), nmin, target
                )
                cut_candidates.append((score, cut_points[s_idx], cut_normal))

        cut_candidates.sort(key=lambda item: item[0])
        return self._break_score_ties(cut_candidates[:12])

    def _jittered_cut_configurations(
        self,
        configs: list[Any],
        a1: Atoms,
        a2: Atoms,
        cell: Any = None,
        *,
        prepared: _PreparedCutParents | None = None,
    ) -> list[Any]:
        """Randomly offset cached Cartesian cut points along their normals and re-rank."""
        del cell
        resolved = self._resolve_cut_centers(a1, a2, prepared)
        if resolved is None:
            return []
        centers_a1, centers_a2, weights = resolved
        total_weight = int(np.sum(weights))
        nmin = self._effective_nmin(total_weight)
        target = 0.5 * total_weight
        jittered = []
        for score, cut_point, cut_normal in configs:
            normal_arr = np.asarray(cut_normal, dtype=float)
            norm = float(np.linalg.norm(normal_arr))
            if not np.isfinite(norm) or norm <= 1e-12:
                jittered.append((score, cut_point, cut_normal))
                continue
            unit = normal_arr / norm
            proj1 = centers_a1 @ unit
            proj2 = centers_a2 @ unit
            span = max(float(np.max(proj1)), float(np.max(proj2))) - min(
                float(np.min(proj1)), float(np.min(proj2))
            )
            offset = self.rng.uniform(-0.25 * span, 0.25 * span)
            new_cut_point = np.asarray(cut_point, dtype=float) + offset * unit
            cut_proj = float(np.dot(new_cut_point, unit))
            count1 = int(np.sum(weights[proj1 > cut_proj]))
            count2 = int(np.sum(weights[proj2 < cut_proj]))
            new_score = self._score_cut_counts(count1, count2, nmin, target)
            jittered.append((new_score, new_cut_point, cut_normal))

        jittered.sort(key=lambda item: item[0])
        return self._break_score_ties(jittered)

    def _align_moving_to_reference(self, reference: Atoms, moving: Atoms) -> None:
        """Align the moving parent's principal-axis frame to the reference.

        Principal axes define the candidate rotations; among the right-handed
        sign patterns, the orientation with the smallest coordinate residual
        wins. On a surface the turn stays in the slab plane and the height is
        left alone.
        """
        reference_positions = np.asarray(reference.get_positions(), dtype=float)
        moving_positions = np.asarray(moving.get_positions(), dtype=float)
        if len(reference_positions) < 2 or len(reference_positions) != len(
            moving_positions
        ):
            return
        reference_center = reference_positions.mean(axis=0)
        moving_center = moving_positions.mean(axis=0)
        centered_reference = reference_positions - reference_center
        centered_moving = moving_positions - moving_center
        plane = None
        if uses_surface(self.system_type):
            plane = [i for i in range(3) if i != self.surface_normal_axis]
        reference_frame = (
            centered_reference if plane is None else centered_reference[:, plane]
        )
        moving_frame = centered_moving if plane is None else centered_moving[:, plane]
        reference_axes = _principal_axes(reference_frame)
        moving_axes = _principal_axes(moving_frame)
        best_error = None
        best_aligned = None
        for signs in _proper_axis_signs(reference_axes.shape[1]):
            minor = reference_axes @ np.diag(signs) @ moving_axes.T
            if plane is None:
                rotation = minor
            else:
                rotation = np.eye(3)
                rotation[np.ix_(plane, plane)] = minor
            aligned = centered_moving @ rotation.T
            residual = aligned if plane is None else aligned[:, plane]
            target = (
                centered_reference if plane is None else centered_reference[:, plane]
            )
            error = float(np.linalg.norm(residual - target))
            if best_error is None or error < best_error:
                best_error = error
                best_aligned = aligned
        if best_aligned is None:
            return
        if plane is None:
            moving.set_positions(best_aligned + reference_center)
            return
        placed = best_aligned + moving_center
        shift = reference_center - placed.mean(axis=0)
        shift[self.surface_normal_axis] = 0.0
        moving.set_positions(placed + shift)

    def _random_relative_rotation(self, moving: Atoms) -> None:
        """One large relative orientation. Surfaces rotate about the slab normal."""
        positions = np.asarray(moving.get_positions(), dtype=float)
        if len(positions) < 2:
            return
        center = positions.mean(axis=0)
        if uses_surface(self.system_type):
            axis = np.zeros(3)
            axis[int(self.surface_normal_axis)] = 1.0
        else:
            axis = _random_unit_vector(self.rng)
        angle = float(self.rng.uniform(0.5, np.pi))
        rotation = rotation_matrix_axis_angle(axis, angle)
        moving.set_positions((positions - center) @ rotation.T + center)

    def get_new_individual(self, parents: Any) -> tuple[Atoms | None, str]:
        """The method called by the user that
        returns the paired structure.
        """
        f, m = parents

        indi = self.cross(f, m)
        desc = f"pairing: {f.info.get('confid')} {m.info.get('confid')}"
        # It is ok for an operator to return None
        # It means that it could not make a legal offspring
        # within a reasonable amount of time
        if indi is None:
            return indi, desc
        indi = self.initialize_individual(f, indi)
        indi.info["data"]["parents"] = [f.info.get("confid"), m.info.get("confid")]

        return self.finalize_individual(indi), desc

    def _reset_and_unwrap_parent(self, target: Atoms, source: Atoms) -> None:
        pos = source.get_positions().copy()
        if not self.use_tags and not uses_surface(self.system_type):
            target.set_positions(
                center_positions_in_cell(pos, target.cell.array),
                apply_constraint=False,
            )
            return
        target.set_positions(pos, apply_constraint=False)
        unwrap_ga_mobile_pbc(
            target,
            self.system_type,
            gather_tags=self.use_tags,
            unwrap_cluster=(not self.use_tags) or uses_surface(self.system_type),
        )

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
    ) -> bool:
        if mobile_self_clash_arrays(
            numbers,
            positions,
            pbc,
            cell_arr,
            self.blmin,
            req_matrix=req_matrix,
            skip_mask=skip_mask if self.use_tags else None,
            tags=tags if self.use_tags else None,
            split_tag_zero=self.split_core_tag if self.use_tags else True,
        ):
            return True
        return bool(
            self._slab_clash_checker is not None
            and self._slab_clash_checker.is_too_close(numbers, positions)
        )

    def _finalize_child(
        self, cand_atoms: Atoms, parent_full: Atoms, newcell: np.ndarray
    ) -> Atoms:
        out_child = self.slab + cand_atoms
        assert_offspring_integrity(out_child, parent_full)
        out_child.set_cell(newcell, scale_atoms=False)
        out_child.set_pbc(parent_full.get_pbc())
        if not uses_surface(self.system_type):
            out_child.center()
        return out_child

    def _try_seam_projection(
        self,
        fallback_pos: np.ndarray,
        prepared: _PreparedCutParents,
        parent_full: Atoms,
        newcell: np.ndarray,
        newcell_arr: np.ndarray,
        *,
        use_mic_seam: bool,
    ) -> Atoms | None:
        movable_mask = (
            None
            if self.target_tags is None
            else np.isin(prepared.orig_tags, list(self.target_tags))
        )
        repaired_pos = project_steric_and_connectivity(
            fallback_pos,
            prepared.numbers,
            self.blmin,
            cell=newcell_arr,
            pbc=prepared.pbc,
            tags=prepared.orig_tags,
            use_tags=self.use_tags,
            split_tag_zero=self.split_core_tag,
            movable_mask=movable_mask,
            slab=self.slab if self.test_dist_to_slab and len(self.slab) > 0 else None,
            test_dist_to_slab=self.test_dist_to_slab,
            use_mic=use_mic_seam,
            check_connectivity=False,
            surface_normal_axis=self.surface_normal_axis,
            max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
            margin=DEFAULT_PROJECTION_MARGIN,
            rng=self.rng,
        )
        if not self._positions_clash(
            prepared.numbers,
            repaired_pos,
            prepared.pbc,
            newcell_arr,
            req_matrix=prepared.req_matrix,
            skip_mask=prepared.same_moiety_mask,
            tags=prepared.orig_tags,
        ):
            repaired_child = Atoms(
                numbers=prepared.numbers,
                positions=repaired_pos,
                pbc=prepared.pbc,
                cell=newcell_arr,
                tags=prepared.orig_tags,
            )
            return self._finalize_child(repaired_child, parent_full, newcell)
        return None

    def cross(self, a1: Atoms, a2: Atoms) -> Atoms | None:
        """Crosses the two atoms objects and returns one"""
        parent_full = a1
        if len(a1) != len(self.slab) + self.n_top:
            raise SCGOValidationError("Wrong size of structure to optimize")
        if len(a1) != len(a2):
            raise SCGOValidationError("The two structures do not have the same length")

        N = self.n_top
        a1 = a1[len(a1) - N : len(a1)]
        a2 = a2[len(a2) - N : len(a2)]

        if not np.array_equal(a1.numbers, a2.numbers):
            raise SCGOValidationError(
                "Trying to pair two structures with different stoichiometry"
            )
        if self.use_tags and not np.array_equal(a1.get_tags(), a2.get_tags()):
            raise SCGOValidationError(
                "Trying to pair two structures with different tags"
            )

        newcell = self.generate_unit_cell(a1.get_cell(), a2.get_cell())

        a1_copy, a2_copy = a1.copy(), a2.copy()
        a1_copy.set_constraint()
        a2_copy.set_constraint()
        self.last_attempt_count = 0

        preserve_periodic_sheet = slab_is_search_target(self.system_type)
        keep_parent_frame = preserve_periodic_sheet or (self.target_tags is not None)
        can_project_seam = (not preserve_periodic_sheet) and is_blmin_projectable(
            a1_copy.get_atomic_numbers(),
            self.blmin,
            slab_numbers=self.slab.get_atomic_numbers()
            if self.test_dist_to_slab and len(self.slab) > 0
            else None,
        )
        use_mic_seam = uses_surface(self.system_type) and bool(
            np.any(parent_full.get_pbc())
        )
        newcell_arr = np.asarray(newcell, dtype=float)
        pass1_pos: tuple[np.ndarray, np.ndarray] | None = None
        pass1_prep: _PreparedCutParents | None = None
        cached_configs: list[Any] = []

        for counter in range(1, self.max_pairing_attempts + 1):
            if counter == 1:
                self._reset_and_unwrap_parent(a1_copy, a1)
                self._reset_and_unwrap_parent(a2_copy, a2)
                if not keep_parent_frame:
                    self._align_moving_to_reference(a1_copy, a2_copy)
                pass1_pos = (
                    a1_copy.get_positions().copy(),
                    a2_copy.get_positions().copy(),
                )
                pass1_prep = self._build_cut_parent_cache(a1_copy, a2_copy)
                prepared = pass1_prep
                cached_configs = (
                    self._candidate_cut_configurations(
                        a1_copy, a2_copy, newcell, prepared=prepared
                    )
                    if prepared is not None
                    else []
                )
                cut_configurations = cached_configs
            elif (
                (counter == 2 or keep_parent_frame)
                and cached_configs
                and pass1_prep is not None
                and pass1_pos is not None
            ):
                a1_copy.set_positions(pass1_pos[0], apply_constraint=False)
                a2_copy.set_positions(pass1_pos[1], apply_constraint=False)
                prepared = pass1_prep
                cut_configurations = self._jittered_cut_configurations(
                    cached_configs, a1_copy, a2_copy, newcell, prepared=prepared
                )
            else:
                if pass1_pos is not None:
                    a1_copy.set_positions(pass1_pos[0], apply_constraint=False)
                    a2_copy.set_positions(pass1_pos[1], apply_constraint=False)
                if not keep_parent_frame:
                    self._random_relative_rotation(a2_copy)
                prepared = self._build_cut_parent_cache(a1_copy, a2_copy)
                cut_configurations = (
                    self._candidate_cut_configurations(
                        a1_copy, a2_copy, newcell, prepared=prepared
                    )
                    if prepared is not None
                    else []
                )
            if prepared is None:
                continue

            fallback_pos: np.ndarray | None = None
            for _score, cut_p, cut_normal in cut_configurations:
                self.last_attempt_count += 1
                newpos = self._evaluate_cut_positions(prepared, cut_p, cut_normal)
                if newpos is None:
                    continue
                clashes = self._positions_clash(
                    prepared.numbers,
                    newpos,
                    prepared.pbc,
                    newcell_arr,
                    req_matrix=prepared.req_matrix,
                    skip_mask=prepared.same_moiety_mask,
                    tags=prepared.orig_tags,
                )
                if not clashes:
                    cand = Atoms(
                        numbers=prepared.numbers,
                        positions=newpos,
                        pbc=prepared.pbc,
                        cell=newcell_arr,
                        tags=prepared.orig_tags,
                    )
                    return self._finalize_child(cand, parent_full, newcell)
                if can_project_seam and fallback_pos is None:
                    fallback_pos = newpos

            if fallback_pos is not None:
                repaired = self._try_seam_projection(
                    fallback_pos,
                    prepared,
                    parent_full,
                    newcell,
                    newcell_arr,
                    use_mic_seam=use_mic_seam,
                )
                if repaired is not None:
                    return repaired

        return None

    def generate_unit_cell(self, cell1: Any, cell2: Any) -> np.ndarray:
        """Validate and return the shared fixed child unit cell."""
        if not np.allclose(cell1, cell2):
            raise SCGOValidationError("Parent cells are not the same")
        return np.copy(cell1)

    def _build_cut_parent_cache(
        self, a1: Atoms, a2: Atoms
    ) -> _PreparedCutParents | None:
        """Precompute Cartesian group centroids and internal MIC vectors once per pass."""
        symbols = a1.get_chemical_symbols()
        orig_tags = np.asarray(a1.get_tags(), dtype=int)
        numbers = a1.get_atomic_numbers()
        pbc = a1.get_pbc()
        cell = np.asarray(a1.get_cell(), dtype=float)
        pos1 = np.ascontiguousarray(a1.positions, dtype=float)
        pos2 = np.ascontiguousarray(a2.positions, dtype=float)
        target_tags_set = None if self.target_tags is None else set(self.target_tags)
        skip_tag = 0 if slab_is_search_target(self.system_type) else None

        target_groups: list[tuple[tuple[str, bool], np.ndarray, int]] = []
        fixed_groups: list[np.ndarray] = []
        rel_vecs1: dict[int, np.ndarray] = {}
        rel_vecs2: dict[int, np.ndarray] = {}
        sym_to_group_indices: dict[tuple[str, bool], list[int]] = {}

        if not self.use_tags:
            target_idx_list: list[int] = []
            for idx in range(len(a1)):
                ot = int(orig_tags[idx])
                if target_tags_set is not None and ot not in target_tags_set:
                    fixed_groups.append(np.array([idx], dtype=int))
                    continue
                g_idx = len(target_groups)
                s_key = (symbols[idx], False)
                target_groups.append((s_key, np.array([idx], dtype=int), ot))
                sym_to_group_indices.setdefault(s_key, []).append(g_idx)
                target_idx_list.append(idx)
            if not target_groups:
                return None
            t_arr = np.asarray(target_idx_list, dtype=int)
            centers1 = np.ascontiguousarray(pos1[t_arr], dtype=float)
            centers2 = np.ascontiguousarray(pos2[t_arr], dtype=float)
            weights = np.ones(len(target_groups), dtype=int)
        else:
            centers1_list: list[np.ndarray] = []
            centers2_list: list[np.ndarray] = []
            weights_list: list[int] = []
            has_pbc = bool(np.any(pbc))
            for tag_value in np.unique(orig_tags):
                for indices in self._cut_unit_index_groups(orig_tags, int(tag_value)):
                    orig_tag = int(orig_tags[indices[0]])
                    if target_tags_set is not None and orig_tag not in target_tags_set:
                        fixed_groups.append(indices)
                        continue
                    g_idx = len(target_groups)
                    # Keep tag-0 (core/periodic-sheet) groups separate from adsorbate
                    # tags >= 1 even when both share the same chemical formula string.
                    s_key = ("".join(symbols[j] for j in indices), orig_tag == 0)
                    target_groups.append((s_key, indices, orig_tag))
                    sym_to_group_indices.setdefault(s_key, []).append(g_idx)
                    n_g = len(indices)
                    weights_list.append(n_g)
                    if n_g == 1:
                        i0 = int(indices[0])
                        centers1_list.append(pos1[i0])
                        centers2_list.append(pos2[i0])
                    else:
                        p1_g, p2_g = pos1[indices], pos2[indices]
                        c1, c2 = np.mean(p1_g, axis=0), np.mean(p2_g, axis=0)
                        centers1_list.append(c1)
                        centers2_list.append(c2)
                        if not (skip_tag is not None and orig_tag == int(skip_tag)):
                            if has_pbc:
                                rel_vecs1[g_idx], _ = find_mic_fast(
                                    p1_g - c1, cell, pbc
                                )
                                rel_vecs2[g_idx], _ = find_mic_fast(
                                    p2_g - c2, cell, pbc
                                )
                            else:
                                rel_vecs1[g_idx] = p1_g - c1
                                rel_vecs2[g_idx] = p2_g - c2
            if not target_groups:
                return None
            centers1 = np.asarray(centers1_list, dtype=float)
            centers2 = np.asarray(centers2_list, dtype=float)
            weights = np.asarray(weights_list, dtype=int)

        n_mix = int(np.sum(weights))
        raw_nmin = self._effective_nmin(n_mix)
        nmin = min(raw_nmin, _max_feasible_both_parent_atoms(weights.tolist()))

        table_key = (
            np.ascontiguousarray(numbers, dtype=int).tobytes(),
            np.ascontiguousarray(orig_tags, dtype=int).tobytes(),
            bool(self.use_tags),
            bool(self.split_core_tag),
        )
        if (
            self._pair_tables_cache is not None
            and self._pair_tables_cache[0] == table_key
        ):
            req_matrix, same_moiety_mask = self._pair_tables_cache[1]
        else:
            req_matrix = blmin_matrix(numbers, self.blmin) if self.blmin else None
            same_moiety_mask = (
                build_same_moiety_mask(orig_tags, split_tag_zero=self.split_core_tag)
                if self.use_tags
                else None
            )
            self._pair_tables_cache = (table_key, (req_matrix, same_moiety_mask))

        return _PreparedCutParents(
            pos1=pos1,
            pos2=pos2,
            orig_tags=orig_tags,
            numbers=numbers,
            pbc=pbc,
            fixed_groups=fixed_groups,
            target_groups=target_groups,
            centers1=centers1,
            centers2=centers2,
            weights=weights,
            sym_to_group_indices=sym_to_group_indices,
            nmin=nmin,
            rel_vecs1=rel_vecs1,
            rel_vecs2=rel_vecs2,
            req_matrix=req_matrix,
            same_moiety_mask=same_moiety_mask,
        )

    def _evaluate_cut_positions(
        self,
        prep: _PreparedCutParents,
        cutting_point: Any,
        cutting_normal: Any,
    ) -> np.ndarray | None:
        """Vectorized Cartesian cut evaluation returning raw child positions."""
        cut_p = np.asarray(cutting_point, dtype=float).reshape(3)
        cut_n = np.asarray(cutting_normal, dtype=float).reshape(3)

        d1 = (prep.centers1 - cut_p) @ cut_n
        d2 = (prep.centers2 - cut_p) @ cut_n

        # Select target groups per (species, is_tag0) key, preserving closest-to-plane adjustments.
        use_total: dict[tuple[str, bool], list[tuple[int, int]]] = {}
        count1 = 0
        count2 = 0
        weights = prep.weights

        for s, g_indices in prep.sym_to_group_indices.items():
            need = len(g_indices)
            used: list[tuple[int, int, float]] = []
            not_used: list[tuple[int, int, float]] = []
            for g in g_indices:
                dist_val = float(d2[g])
                (used if dist_val < 0.0 else not_used).append((1, g, abs(dist_val)))
            for g in g_indices:
                dist_val = float(d1[g])
                (used if dist_val > 0.0 else not_used).append((0, g, abs(dist_val)))

            if len(used) < need:
                not_used.sort(key=lambda item: item[2])
                used.extend(not_used[: need - len(used)])
            elif len(used) > need:
                drop_set = set(
                    sorted(range(len(used)), key=lambda i: (used[i][2], i))[
                        : len(used) - need
                    ]
                )
                used = [item for i, item in enumerate(used) if i not in drop_set]

            chosen_pairs = [(origin, g) for origin, g, _ in used]
            for origin, g in chosen_pairs:
                if origin == 0:
                    count1 += int(weights[g])
                else:
                    count2 += int(weights[g])
            use_total[s] = chosen_pairs

        if count1 < prep.nmin or count2 < prep.nmin:
            return None
        # With a single rigid target moiety, fixed_groups come from parent 0 so
        # taking the sole moiety from parent 0 yields a 100% clone; without
        # fixed_groups a single moiety cannot mix two parents at all.
        if len(prep.target_groups) == 1 and (not prep.fixed_groups or count2 < 1):
            return None

        newpos = np.empty((len(prep.numbers), 3), dtype=float)
        skip_tag = 0 if slab_is_search_target(self.system_type) else None

        for indices in prep.fixed_groups:
            newpos[indices] = prep.pos1[indices]

        for s, indices, orig_tag in prep.target_groups:
            origin, g_src = use_total[s].pop()
            if skip_tag is not None and orig_tag == int(skip_tag):
                src_pos = prep.pos1 if origin == 0 else prep.pos2
                newpos[indices] = src_pos[prep.target_groups[g_src][1]]
                continue
            newcop = prep.centers1[g_src] if origin == 0 else prep.centers2[g_src]
            if len(indices) == 1:
                newpos[indices[0]] = newcop
            else:
                rel = prep.rel_vecs1[g_src] if origin == 0 else prep.rel_vecs2[g_src]
                newpos[indices] = newcop + rel

        return newpos


class DualCutAndSplicePairing:
    """Delegates probabilistically between primary and exploratory pairing, falling back on failure."""

    def __init__(
        self,
        primary: CutAndSplicePairing,
        exploratory: CutAndSplicePairing,
        exploratory_probability: float = 0.2,
        *,
        rng: Any = None,
    ) -> None:
        self.primary = primary
        self.exploratory = exploratory
        self.exploratory_probability = exploratory_probability
        self.rng = _ensure_rng(rng)
        self.last_attempt_count = 0

    def get_new_individual(self, parents: Any) -> tuple[Atoms | None, str]:
        use_exploratory = self.rng.random() < self.exploratory_probability
        first, second = (
            (self.exploratory, self.primary)
            if use_exploratory
            else (self.primary, self.exploratory)
        )
        indi, desc = first.get_new_individual(parents)
        self.last_attempt_count = int(first.last_attempt_count)
        # A failed exploratory (or primary) cut still gets one try of the other
        # operator. A child from the first choice is kept.
        if indi is None:
            indi, desc = second.get_new_individual(parents)
            self.last_attempt_count += int(second.last_attempt_count)
        return indi, desc
