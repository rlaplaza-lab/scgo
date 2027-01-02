"""Mutation that applies random rotations to multi-atom moieties."""

from __future__ import annotations

import math
from typing import Any, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._slab_clash import build_mobile_units, unwrap_ga_mobile_pbc
from scgo.ase_ga_patches.mutations._context import _MutationContext
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    _analytical_axis_clearance_shift,
    _closest_atom_pair,
    _filter_unique_tags,
    _geometry_candidate_directions,
    _pca_sorted_eigenvectors,
    _reanchor_positions_to_slab,
    center_positions_in_cell,
    drag_attached_adsorbate_fragments,
    moved_past_identity,
    split_slab_and_mobile,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
    _prepare_unwrapped_mobile,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    random_unit_vector as _random_unit_vector,
    rotate_positions_about_point,
    rotation_matrix_axis_angle,
)

__all__ = ["RotationalMutation"]


class RotationalMutation(MutationOperator):
    """Whole-moiety rotational mutation with untagged cap-twist fallback (Zhu et al., 2012)."""

    descriptor = "RotationalMutation"

    def __init__(
        self,
        blmin: Any,
        system_type: SystemType,
        n_top: int | None = None,
        fraction: float = 0.33,
        min_angle: float = math.pi / 2.0,
        *,
        max_inner_attempts: int = 24,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.fraction = fraction
        self.min_angle = min_angle
        self.max_inner_attempts = max_inner_attempts

    def _candidate_rotation_axes(self, positions: np.ndarray) -> list[np.ndarray]:
        candidates: list[np.ndarray] = []
        if len(positions) == 2:
            bond = positions[1] - positions[0]
            bn = float(np.linalg.norm(bond))
            if bn > _NORM_EPS:
                bond = bond / bn
                for alt in np.eye(3):
                    axis = np.cross(bond, alt)
                    an = float(np.linalg.norm(axis))
                    if an > _NORM_EPS:
                        _append_unique_unit_vector(candidates, axis / an)
        elif len(positions) > 2:
            for axis in _pca_sorted_eigenvectors(
                positions - np.mean(positions, axis=0)
            ):
                _append_unique_unit_vector(candidates, axis)
        max_axes = max(3, (max(1, int(self.max_inner_attempts)) + 4) // 5)
        for _ in range(max_axes * 2):
            if len(candidates) >= max_axes:
                break
            _append_unique_unit_vector(candidates, _random_unit_vector(self.rng))
        return candidates[:max_axes]

    def _candidate_angles(self) -> list[float]:
        ma = self.min_angle
        angles = [max(0.25, 0.25 * ma), 0.5 * ma, ma, 0.5 * (ma + np.pi), np.pi]
        return angles[: max(1, min(int(self.max_inner_attempts), 5))]

    def _rotation_configs(
        self, chosen_tags: Any, indices: dict[Any, np.ndarray], positions: np.ndarray
    ) -> list[dict[Any, tuple[np.ndarray, float]]]:
        axis_sets = {
            tag: self._candidate_rotation_axes(positions[indices[tag]])
            for tag in chosen_tags
        }
        angles = self._candidate_angles()
        n_axes = max((len(v) for v in axis_sets.values()), default=0)
        configs = [
            {
                tag: (axis_sets[tag][ai], ang)
                for tag in chosen_tags
                if len(axis_sets[tag]) > ai
            }
            for ai in range(n_axes)
            for ang in angles
        ]
        configs = [c for c in configs if len(c) == len(chosen_tags)]
        return configs[: max(1, int(self.max_inner_attempts))]

    def _apply_rotation_config(
        self,
        positions: np.ndarray,
        indices: dict[Any, np.ndarray],
        config: dict[Any, tuple[np.ndarray, float]],
        *,
        slab_positions: np.ndarray | None = None,
        cell: Any = None,
        pbc: Any = None,
        use_mic: bool = False,
    ) -> np.ndarray:
        new_positions = np.copy(positions)
        rotating_indices = np.concatenate([indices[tag] for tag in config])
        stationary_mask = np.ones(len(positions), dtype=bool)
        stationary_mask[rotating_indices] = False
        ref_points = positions[stationary_mask]
        if slab_positions is not None and len(slab_positions) > 0:
            ref_points = (
                np.vstack([ref_points, slab_positions])
                if len(ref_points) > 0
                else slab_positions
            )

        for tag, (axis, angle) in config.items():
            moiety_idx = indices[tag]
            moiety = new_positions[moiety_idx]
            if len(ref_points) > 0 and int(tag) > 0:
                # Pivot bound adsorbate moieties around their binding anchor atom.
                pivot_local, _ = _closest_atom_pair(
                    moiety, ref_points, cell=cell, pbc=pbc, use_mic=use_mic
                )
                pivot = moiety[pivot_local]
            else:
                pivot = np.mean(moiety, axis=0)
            rotation = rotation_matrix_axis_angle(axis, angle)
            new_positions[moiety_idx] = rotate_positions_about_point(
                moiety, pivot, rotation
            )
        return new_positions

    def _place_trial(
        self,
        ref_positions: np.ndarray,
        positions: np.ndarray,
        slab: Atoms,
        cell: Any,
        *,
        movable_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._policy.uses_surface:
            return _reanchor_positions_to_slab(
                ref_positions,
                positions,
                slab,
                self.surface_normal_axis,
                movable_mask=movable_mask,
            )
        return center_positions_in_cell(positions, cell)

    def _twist_angles(self) -> list[float]:
        """Descending twist magnitudes; smaller angles recover when large ones clash."""
        angles = [float(np.pi), 2.0, 1.0, 0.5, 0.2]
        limit = max(1, min(len(angles), int(self.max_inner_attempts)))
        return angles[:limit]

    def _twist_cap(
        self,
        positions: np.ndarray,
        numbers: np.ndarray,
        normal: np.ndarray,
        cap: np.ndarray,
        pivot: np.ndarray,
        angle: float,
        *,
        stationary_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Rotate the cap by ``angle`` and lift it clear of blmin along ``normal``."""
        angle = float(angle)
        axis = np.asarray(normal, dtype=float)
        axis /= np.linalg.norm(axis)
        cap = np.asarray(cap, dtype=int)
        rotated = rotate_positions_about_point(
            positions[cap], pivot, rotation_matrix_axis_angle(axis, angle)
        )
        newpos = positions.copy()
        newpos[cap] = rotated
        stationary = (
            np.setdiff1d(np.arange(len(positions)), cap, assume_unique=False)
            if stationary_indices is None
            else np.asarray(stationary_indices, dtype=int)
        )
        if stationary.size == 0 or not self.blmin:
            return newpos
        shift = _analytical_axis_clearance_shift(
            rotated,
            numbers[cap],
            positions[stationary],
            numbers[stationary],
            axis,
            self.blmin,
        )
        if shift > 0.0:
            newpos[cap] = rotated + shift * axis
        return newpos

    def _update_best_slab_clash(
        self,
        ctx: _MutationContext,
        best_slab: tuple[float, np.ndarray] | None,
        trial_pos: np.ndarray,
    ) -> tuple[float, np.ndarray] | None:
        if (
            not self._policy.uses_surface
            or ctx.slab_req_matrix() is None
            or len(trial_pos) == 0
        ):
            return best_slab
        score = ctx.slab_steric_deficit(trial_pos)
        return (
            (score, trial_pos.copy())
            if (best_slab is None or score < best_slab[0])
            else best_slab
        )

    def _finish_or_lift_slab(
        self,
        ctx: _MutationContext,
        best_slab: tuple[float, np.ndarray] | None,
        movable_mask: np.ndarray,
    ) -> Atoms | None:
        return (
            None
            if best_slab is None
            else ctx.try_with_slab_lift(
                best_slab[1],
                movable_mask=movable_mask,
                already_gathered=True,
                count_attempt=True,
            )
        )

    def _eval_trial(
        self,
        ctx: _MutationContext,
        work: Atoms,
        trial_pos: np.ndarray,
        best_slab: tuple[float, np.ndarray] | None,
        *,
        center_gas: bool = False,
    ) -> tuple[Atoms | None, tuple[float, np.ndarray] | None]:
        status = ctx.classify_pos(trial_pos, already_gathered=True)
        if status == "accepted":
            out = work.copy()
            out.set_positions(trial_pos, apply_constraint=False)
            return ctx.assemble_offspring(out, center_gas=center_gas), best_slab
        if status == "slab_clash":
            best_slab = self._update_best_slab_clash(ctx, best_slab, trial_pos)
        return None, best_slab

    def _twist_mobile(
        self, slab: Atoms, mobile: Atoms, *, already_unwrapped: bool = False
    ) -> Atoms | None:
        """Rotate a few outer atoms or tag groups about the nearest core atom."""
        self.last_attempt_count = 0
        if len(mobile) < 3:
            return None
        work = mobile.copy()
        work.set_constraint()
        if not already_unwrapped:
            unwrap_ga_mobile_pbc(
                work, self.system_type, gather_tags=self.use_tags, unwrap_cluster=True
            )
        positions = work.get_positions()
        numbers = work.get_atomic_numbers()
        orig_tags = work.get_tags()

        unique_tags = _filter_unique_tags(np.unique(orig_tags), self.target_tags)
        if unique_tags is None:
            return None
        if self._policy.slab_is_search_target:
            unique_tags = unique_tags[unique_tags != 0]
            if len(unique_tags) == 0:
                return None
        eligible_mask = np.isin(orig_tags, unique_tags)
        eligible_indices = np.flatnonzero(eligible_mask)
        if len(eligible_indices) < 3:
            return None

        units = build_mobile_units(
            orig_tags,
            eligible_indices,
            use_tags=self.use_tags,
            split_core_tag=self.split_core_tag,
        )
        if self.use_tags:
            if len(units) < 2:
                return None
            n_cap_units = min(max(1, len(units) // 2), 4, len(units) - 1)
        else:
            n_cap_units = max(1, min(4, len(units) - 2))

        unit_centers = np.asarray(
            [np.mean(positions[unit], axis=0) for unit in units], dtype=float
        )
        center = np.mean(positions[eligible_indices], axis=0)
        angles = self._twist_angles()
        n_normals = max(
            1, (max(1, int(self.max_inner_attempts)) + len(angles) - 1) // len(angles)
        )
        normals = _geometry_candidate_directions(
            unit_centers, center, slab, self.rng, n_normals
        )
        ctx = _MutationContext.from_operator(self, slab, work)
        best_slab: tuple[float, np.ndarray] | None = None
        drag_adsorbates = not bool(np.all(eligible_mask)) and bool(
            np.all(orig_tags[eligible_mask] == 0)
        )
        use_mic_twist = bool(ctx.use_mic) and bool(np.any(work.pbc))
        lift_mask = (
            eligible_mask | (orig_tags > 0) if drag_adsorbates else eligible_mask
        )
        for normal in normals:
            signed = np.dot(unit_centers - center, normal)
            if float(np.ptp(signed)) <= 1e-6:
                continue
            order = np.argsort(signed)
            cap = np.concatenate([units[int(u)] for u in order[-n_cap_units:]])
            core = np.setdiff1d(eligible_indices, cap, assume_unique=False)
            if core.size == 0 or (len(slab) == 0 and core.size <= 1):
                continue
            core_index, _ = _closest_atom_pair(
                positions[core],
                positions[cap],
                cell=work.cell,
                pbc=work.pbc,
                use_mic=ctx.use_mic,
            )
            pivot = positions[int(core[core_index])]
            # Skip normals collinear with every cap-to-pivot vector (all angles are no-ops).
            if (
                float(
                    np.max(
                        np.linalg.norm(np.cross(positions[cap] - pivot, normal), axis=1)
                    )
                )
                <= 1e-6
            ):
                continue
            for angle in angles:
                newpos = self._twist_cap(
                    positions,
                    numbers,
                    normal,
                    cap,
                    pivot,
                    angle=angle,
                    stationary_indices=core if drag_adsorbates else None,
                )
                dragged_mask = (
                    drag_attached_adsorbate_fragments(
                        positions,
                        newpos,
                        orig_tags,
                        eligible_mask,
                        cell=work.cell,
                        pbc=work.pbc,
                        use_mic=use_mic_twist,
                        require_all_positive=True,
                    )
                    if drag_adsorbates
                    else np.zeros(len(newpos), dtype=bool)
                )
                self.last_attempt_count += 1
                if not moved_past_identity(
                    positions, newpos, cell=work.cell, pbc=work.pbc
                ):
                    continue
                trial_pos = self._place_trial(
                    positions,
                    newpos,
                    slab,
                    work.cell,
                    movable_mask=eligible_mask | dragged_mask,
                )
                if self._policy.uses_surface and not moved_past_identity(
                    positions, trial_pos, cell=work.cell, pbc=work.pbc
                ):
                    continue
                offspring, best_slab = self._eval_trial(ctx, work, trial_pos, best_slab)
                if offspring is not None:
                    return offspring

        return self._finish_or_lift_slab(ctx, best_slab, lift_mask)

    def mutate_twist(self, atoms: Atoms) -> Atoms | None:
        """Twist the mobile cluster even when multi-atom tags are present."""
        self.last_attempt_count = 0
        slab, mobile, count = split_slab_and_mobile(atoms, self.n_top)
        if count == 0:
            return None
        return self._twist_mobile(slab, mobile)

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Does the actual mutation."""
        self.last_attempt_count = 0
        slab, mutant, n_mobile = _prepare_unwrapped_mobile(
            self, atoms, only_when_pbc=False
        )
        if n_mobile == 0:
            return None
        pos = mutant.get_positions()
        tags = mutant.get_tags()

        unique_tags = _filter_unique_tags(np.unique(tags), self.target_tags)
        if unique_tags is None:
            return None

        indices = {}
        for tag in unique_tags:
            if int(tag) == 0 and (
                self._policy.slab_is_search_target or self.split_core_tag
            ):
                continue
            hits = np.where(tags == tag)[0]
            if len(hits) > 1:
                indices[tag] = hits

        if len(slab) == 0:
            # Without a slab, rotating a group that spans the whole mobile region
            # is a rigid-body move of the entire (re-centred) cluster. Untagged
            # clusters have one such group, so twist a subset instead.
            indices = {
                tag: hits for tag, hits in indices.items() if len(hits) < n_mobile
            }

        if not indices:
            if self.target_tags is not None and not (
                self.split_core_tag and 0 in {int(t) for t in self.target_tags}
            ):
                return None
            return self._twist_mobile(slab, mutant, already_unwrapped=True)

        n_rot = int(np.ceil(len(indices) * self.fraction))
        if n_rot <= 0:
            return None
        chosen_tags = self.rng.choice(
            list(indices.keys()),
            size=min(n_rot, len(indices)),
            replace=False,
        )

        configs = self._rotation_configs(chosen_tags, indices, pos)
        if not configs:
            return None

        slab_pos = slab.get_positions() if len(slab) > 0 else None
        use_mic_rot = bool(self._policy.uses_surface) and bool(np.any(mutant.pbc))
        cell = mutant.get_cell()
        pbc = mutant.get_pbc()
        ctx = _MutationContext.from_operator(self, slab, mutant)
        movable_mask = np.zeros(len(pos), dtype=bool)
        for tag in chosen_tags:
            movable_mask[indices[tag]] = True
        best_slab: tuple[float, np.ndarray] | None = None

        for config in configs:
            newpos = self._apply_rotation_config(
                pos,
                indices,
                config,
                slab_positions=slab_pos,
                cell=cell,
                pbc=pbc,
                use_mic=use_mic_rot,
            )
            self.last_attempt_count += 1
            if self._policy.uses_surface and bool(np.all(movable_mask)):
                newpos = _reanchor_positions_to_slab(
                    pos,
                    newpos,
                    slab,
                    self.surface_normal_axis,
                    movable_mask=movable_mask,
                )
            if not moved_past_identity(pos, newpos, cell=cell, pbc=pbc):
                continue

            offspring, best_slab = self._eval_trial(
                ctx, mutant, newpos, best_slab, center_gas=True
            )
            if offspring is not None:
                return offspring

        return self._finish_or_lift_slab(ctx, best_slab, movable_mask)
