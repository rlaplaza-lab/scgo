"""Mutation that translates adsorbate atoms along surface lattice vectors."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._context import _MutationContext
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    _get_slab_top_layer,
    _pca_sorted_eigenvectors,
    iter_budgeted_candidates,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _prepare_mobile_target,
)
from scgo.exceptions import SCGOValidationError
from scgo.system_types import SystemType
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
)

__all__ = ["InPlaneSlideMutation"]


class InPlaneSlideMutation(MutationOperator):
    descriptor = "InPlaneSlideMutation"
    """Translate target mobile atoms along surface lattice vectors with local z-clearance."""

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        surface_normal_axis: int = 2,
        max_displacement: float = 2.0,
        min_displacement: float | None = None,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        max_inner_attempts: int = 12,
    ) -> None:
        max_disp = float(max_displacement)
        min_disp = (
            min(1.0, max_disp) if min_displacement is None else float(min_displacement)
        )
        if max_disp < min_disp:
            raise SCGOValidationError(
                f"max_displacement ({max_disp}) must be >= min_displacement ({min_disp})"
            )
        self._init_operator(
            verbose,
            rng,
            system_type,
            n_top=n_top,
            blmin=blmin,
            test_dist_to_slab=test_dist_to_slab,
            use_tags=use_tags,
            split_core_tag=split_core_tag,
            target_tags=target_tags,
            surface_normal_axis=surface_normal_axis,
        )
        self.max_displacement = max_disp
        self.min_displacement = min_disp
        self.max_inner_attempts = max_inner_attempts

    def _candidate_shift_vectors(
        self,
        slab: Atoms,
        positions: np.ndarray,
        in_plane: list[int],
        *,
        cell: Any = None,
    ) -> list[np.ndarray]:
        if self.max_displacement <= _NORM_EPS:
            return []
        if cell is None:
            cell = slab.get_cell()

        max_candidates = max(1, int(self.max_inner_attempts))
        positions_2d = positions[:, in_plane]
        center_2d = np.mean(positions_2d, axis=0)
        directions: list[np.ndarray] = []
        primary_direction = None

        if len(slab) > 0:
            center_3d = np.mean(positions, axis=0)
            top_layer = _get_slab_top_layer(slab, self.surface_normal_axis)
            slab_ref_pos = (
                top_layer[0] if top_layer is not None else slab.get_positions()
            )
            raw_delta = center_3d - slab_ref_pos
            if bool(np.any(slab.get_pbc())):
                mic_delta, _ = find_mic_fast(raw_delta, slab.get_cell(), slab.get_pbc())
                delta = mic_delta[:, in_plane]
            else:
                delta = raw_delta[:, in_plane]
            distance_sq = np.sum(delta * delta, axis=1)
            nearest = np.argsort(distance_sq)[: min(8, len(distance_sq))]
            if len(nearest) > 0:
                weights = 1.0 / np.maximum(distance_sq[nearest], 1e-3)
                repulsion = np.sum(delta[nearest] * weights[:, np.newaxis], axis=0)
                _append_unique_unit_vector(directions, repulsion)
                if len(directions) > 0:
                    primary_direction = directions[0]

        # Primitive in-plane lattice vectors and their lattice diagonals (skew-cell invariant)
        cell_arr = np.asarray(cell, dtype=float)
        lat_a = cell_arr[in_plane[0], in_plane]
        lat_b = cell_arr[in_plane[1], in_plane]
        norm_a = float(np.linalg.norm(lat_a))
        norm_b = float(np.linalg.norm(lat_b))
        if norm_a > 1e-8 and norm_b > 1e-8:
            ua = lat_a / norm_a
            ub = lat_b / norm_b
            for lvec in (ua, ub, ua + ub, ua - ub):
                _append_unique_unit_vector(directions, lvec)
        else:
            _append_unique_unit_vector(directions, np.array([1.0, 0.0]))
            _append_unique_unit_vector(directions, np.array([0.0, 1.0]))
            _append_unique_unit_vector(directions, np.array([1.0, 1.0]))
            _append_unique_unit_vector(directions, np.array([1.0, -1.0]))

        centered = positions_2d - center_2d
        if len(centered) > 1:
            for axis in _pca_sorted_eigenvectors(centered, descending=True):
                _append_unique_unit_vector(directions, axis)

        if primary_direction is None and len(directions) > 0:
            primary_direction = directions[0]

        ordered_directions: list[np.ndarray] = []
        if primary_direction is not None:
            ordered_directions.append(primary_direction)
            perpendicular = np.array([-primary_direction[1], primary_direction[0]])
            _append_unique_unit_vector(ordered_directions, perpendicular)
            _append_unique_unit_vector(ordered_directions, -perpendicular)
            _append_unique_unit_vector(ordered_directions, -primary_direction)

        for direction in directions:
            _append_unique_unit_vector(ordered_directions, direction)
            _append_unique_unit_vector(ordered_directions, -direction)

        # Keep the 4 orthogonal compass directions up front (shuffling within
        # the orthogonal trio and within the remaining lattice/PCA directions)
        # so small-step trials always probe all four quadrants.
        if len(ordered_directions) > 2:
            cardinal_end = min(4, len(ordered_directions))
            cardinal_tail = list(range(1, cardinal_end))
            self.rng.shuffle(cardinal_tail)
            extra_tail = list(range(cardinal_end, len(ordered_directions)))
            self.rng.shuffle(extra_tail)
            ordered_directions = [
                ordered_directions[0],
                *(ordered_directions[k] for k in cardinal_tail),
                *(ordered_directions[k] for k in extra_tail),
            ]

        mid_disp = float(
            self.rng.uniform(
                self.min_displacement,
                max(self.min_displacement, self.max_displacement),
            )
        )
        raw_magnitudes = (
            mid_disp,
            self.min_displacement,
            0.5 * (self.min_displacement + self.max_displacement),
            self.max_displacement,
        )
        magnitudes: list[float] = []
        for value in raw_magnitudes:
            if value <= _NORM_EPS or value < self.min_displacement - 1e-9:
                continue
            if any(abs(value - existing) <= 1e-8 for existing in magnitudes):
                continue
            magnitudes.append(float(value))

        candidate_shifts: list[np.ndarray] = []
        # Probe at least all 4 orthogonal compass directions per magnitude.
        batch_size = max(4, max_candidates // max(1, len(magnitudes)))
        for start in range(0, max(1, len(ordered_directions)), batch_size):
            dir_batch = ordered_directions[start : start + batch_size]
            for magnitude in magnitudes:
                for direction in dir_batch:
                    shift_2d = magnitude * direction
                    shift = np.zeros(3, dtype=float)
                    shift[in_plane[0]] = shift_2d[0]
                    shift[in_plane[1]] = shift_2d[1]
                    if not any(
                        np.linalg.norm(existing - shift) <= 1e-8
                        for existing in candidate_shifts
                    ):
                        candidate_shifts.append(shift)
                    if len(candidate_shifts) >= max_candidates:
                        return candidate_shifts

        return candidate_shifts

    def _random_shift_vector(self, in_plane: list[int]) -> np.ndarray:
        lo = max(_NORM_EPS, self.min_displacement)
        hi = max(lo, self.max_displacement)
        theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
        mag = lo if hi <= lo + 1e-9 else float(self.rng.uniform(lo, hi))
        shift = np.zeros(3, dtype=float)
        shift[in_plane[0]] = mag * float(np.cos(theta))
        shift[in_plane[1]] = mag * float(np.sin(theta))
        return shift

    def mutate(self, atoms: Atoms) -> Atoms | None:
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, top, pos, _num, cell, pbc, _tags, mask = prepared

        in_plane = [i for i in range(3) if i != self.surface_normal_axis]
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))
        can_lift = bool(self.test_dist_to_slab and len(slab) > 0)

        def _try_shift(shift: np.ndarray) -> Atoms | None:
            self.last_attempt_count += 1
            new_pos = pos.copy()
            new_pos[mask] += shift
            if can_lift:
                new_pos = ctx.lift_clear_of_slab(new_pos, movable_mask=mask)
            if not moved_past_identity(pos, new_pos, cell=cell, pbc=pbc):
                return None
            accepted = ctx.accept_pos(new_pos, already_gathered=already_gathered)
            if accepted is None:
                return None
            return ctx.assemble_offspring(accepted)

        self.last_attempt_count = 0
        rand_shift_fn = (
            (lambda: self._random_shift_vector(in_plane))
            if self.max_displacement > _NORM_EPS
            else None
        )
        for shift in iter_budgeted_candidates(
            self._candidate_shift_vectors(slab, pos[mask], in_plane, cell=cell),
            rand_shift_fn,
            max(1, int(self.max_inner_attempts)),
        ):
            offspring = _try_shift(shift)
            if offspring is not None:
                return offspring
        return None
