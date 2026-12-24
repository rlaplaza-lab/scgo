"""Mutation that rotates the whole mobile region about the surface normal."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _MutationContext,
    _filter_unique_tags,
    _prepare_unwrapped_mobile,
    iter_budgeted_candidates,
    lift_positions_clear_of_slab,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import rotation_matrix_axis_angle

__all__ = ["InPlaneRotateMutation"]


class InPlaneRotateMutation(MutationOperator):
    descriptor = "InPlaneRotateMutation"
    """Rigidly rotate all mobile atoms about the surface normal through the CoM."""

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        surface_normal_axis: int = 2,
        min_angle: float = 0.25,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        max_inner_attempts: int = 24,
    ) -> None:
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
        self.min_angle = min_angle
        self.max_inner_attempts = max_inner_attempts

    def _candidate_angles(self) -> list[float]:
        min_angle = float(self.min_angle)
        upper_non_pi = max(min_angle, float(np.pi) - 0.1)
        rand_angle = min_angle + (upper_non_pi - min_angle) * float(self.rng.random())
        angles = [
            rand_angle,
            min_angle,
            0.5 * (min_angle + float(np.pi)),
            float(np.pi),
        ]
        return angles[: max(1, int(self.max_inner_attempts))]

    def mutate(self, atoms: Atoms) -> Atoms | None:
        if self.system_type == "surface":
            self.last_attempt_count = 0
            return None
        slab, mutant, n_mobile = _prepare_unwrapped_mobile(
            self, atoms, only_when_pbc=False
        )
        if n_mobile == 0 or not self.blmin:
            return None
        if (
            self._policy.slab_is_search_target
            and self.target_tags is None
            and bool(np.any(np.asarray(mutant.get_tags(), dtype=int) == 0))
        ):
            self.last_attempt_count = 0
            return None
        pos = mutant.get_positions()
        numbers = mutant.get_atomic_numbers()
        tags = mutant.get_tags()
        unique_tags = _filter_unique_tags(np.unique(tags), self.target_tags)
        if unique_tags is None:
            return None
        mask = np.isin(tags, unique_tags)
        if int(np.sum(mask)) <= 1:
            return None
        center = np.mean(pos[mask], axis=0)

        axis = np.zeros(3, dtype=float)
        axis[self.surface_normal_axis] = 1.0
        ctx = _MutationContext.from_operator(self, slab, mutant)
        can_lift = bool(
            self._policy.uses_surface and self.test_dist_to_slab and len(slab) > 0
        )
        lift_proj = ctx.is_projectable(check_connectivity=False) if can_lift else False
        slab_req = ctx.slab_req_matrix() if can_lift else None

        def _try_angle(angle: float) -> Atoms | None:
            self.last_attempt_count += 1
            rotation = rotation_matrix_axis_angle(axis, angle)
            newpos = pos.copy()
            newpos[mask] = (pos[mask] - center) @ rotation.T + center

            accepted = ctx.accept_pos(newpos, already_gathered=True)
            if accepted is not None:
                return ctx.assemble_offspring(accepted)

            if can_lift:
                lifted = lift_positions_clear_of_slab(
                    newpos,
                    numbers,
                    slab,
                    self.blmin,
                    surface_normal_axis=self.surface_normal_axis,
                    movable_mask=mask,
                    req_matrix=slab_req,
                    is_projectable=lift_proj,
                )
                if not np.array_equal(lifted, newpos):
                    accepted = ctx.accept_pos(lifted, already_gathered=True)
                    if accepted is not None:
                        return ctx.assemble_offspring(accepted)
            return None

        self.last_attempt_count = 0
        min_angle = float(self.min_angle)
        hi = max(min_angle, 2.0 * float(np.pi) - min_angle)
        rand_angle_fn = (
            (lambda: float(self.rng.uniform(min_angle, hi)))
            if hi > min_angle + 1e-6
            else None
        )
        for angle in iter_budgeted_candidates(
            self._candidate_angles(),
            rand_angle_fn,
            max(1, int(self.max_inner_attempts)),
        ):
            offspring = _try_angle(angle)
            if offspring is not None:
                return offspring

        return None
