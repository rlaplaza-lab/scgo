"""Mutation that rotates the whole mobile region about the surface normal."""

from __future__ import annotations

from typing import Any, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._context import _MutationContext
from scgo.ase_ga_patches.mutations._geometry import (
    iter_budgeted_candidates,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
    _prepare_mobile_target,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import (
    rotate_positions_about_point,
    rotation_matrix_axis_angle,
)

__all__ = ["InPlaneRotateMutation"]


class InPlaneRotateMutation(MutationOperator):
    """Rigidly rotate all mobile atoms about the surface normal through the CoM."""

    descriptor = "InPlaneRotateMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        *,
        min_angle: float = 0.25,
        max_inner_attempts: int = 24,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.min_angle = min_angle
        self.max_inner_attempts = max_inner_attempts

    def _candidate_angles(self) -> list[float]:
        ma = float(self.min_angle)
        hi = max(ma, 2.0 * float(np.pi) - ma)
        rand_ang = float(self.rng.uniform(ma, hi)) if hi > ma + 1e-6 else ma
        angles: list[float] = []
        for ang in (rand_ang, ma, 0.5 * (ma + float(np.pi)), float(np.pi)):
            if all(abs(ang - prev) > 1e-6 for prev in angles):
                angles.append(ang)
        return angles[: max(1, int(self.max_inner_attempts))]

    def mutate(self, atoms: Atoms) -> Atoms | None:
        self.last_attempt_count = 0
        if self.system_type == "surface" or not self.blmin:
            return None
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, mutant, pos, _num, cell, pbc, tags, mask = prepared
        if (
            self._policy.slab_is_search_target and bool(np.any(tags[mask] == 0))
        ) or int(np.sum(mask)) <= 1:
            return None
        center = np.mean(pos[mask], axis=0)
        in_plane = [ax for ax in (0, 1, 2) if ax != self.surface_normal_axis]
        if (
            float(
                np.max(
                    np.linalg.norm(pos[mask][:, in_plane] - center[in_plane], axis=1)
                )
            )
            <= 1e-6
        ):
            return None

        axis = np.zeros(3, dtype=float)
        axis[self.surface_normal_axis] = 1.0
        ctx = _MutationContext.from_operator(self, slab, mutant)
        can_lift = bool(
            self._policy.uses_surface and self.test_dist_to_slab and len(slab) > 0
        )
        ma = float(self.min_angle)
        hi = max(ma, 2.0 * float(np.pi) - ma)
        rand_fn = (lambda: float(self.rng.uniform(ma, hi))) if hi > ma + 1e-6 else None

        for angle in iter_budgeted_candidates(
            self._candidate_angles(), rand_fn, max(1, int(self.max_inner_attempts))
        ):
            self.last_attempt_count += 1
            rot = rotation_matrix_axis_angle(axis, angle)
            newpos = pos.copy()
            newpos[mask] = rotate_positions_about_point(pos[mask], center, rot)
            if not moved_past_identity(pos, newpos, cell=cell, pbc=pbc):
                continue
            accepted = ctx.try_accept_or_lift(
                newpos,
                movable_mask=mask,
                can_lift=can_lift,
                already_gathered=True,
            )
            if accepted is not None:
                return accepted

        return None
