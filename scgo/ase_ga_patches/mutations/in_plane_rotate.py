"""Mutation that rotates the whole mobile region about the surface normal."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
    unwrap_mobile_cluster_pbc as _unwrap_mobile_cluster_pbc,
)
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _filter_unique_tags,
    _mutation_steric_score,
    lift_positions_clear_of_slab,
    split_slab_and_mobile,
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
            target_tags=target_tags,
            surface_normal_axis=surface_normal_axis,
        )
        self.min_angle = min_angle
        self.max_inner_attempts = max_inner_attempts
        self.last_attempt_count = 0

    def _candidate_angles(self) -> list[float]:
        min_angle = self.min_angle
        small = max(0.10, 0.25 * min_angle)
        angles = [
            small,
            min_angle,
            0.5 * (min_angle + np.pi),
            np.pi,
            min_angle + (np.pi - min_angle) * self.rng.random(),
        ]
        max_angles = max(1, min(int(self.max_inner_attempts), len(angles)))
        return angles[:max_angles]

    def mutate(self, atoms: Atoms) -> Atoms | None:
        if self.system_type == "surface":
            self.last_attempt_count = 0
            return None
        slab, top, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        if n_mobile == 0 or not self.blmin:
            return None
        if (
            self._policy.slab_is_search_target
            and self.target_tags is None
            and bool(np.any(np.asarray(top.get_tags(), dtype=int) == 0))
        ):
            self.last_attempt_count = 0
            return None
        mutant = top.copy()
        mutant.set_constraint()
        if bool(np.any(mutant.pbc)):
            gather_atoms_by_tag(
                mutant,
                skip_tag=periodic_sheet_tag_to_skip(self.system_type),
            )
            if not self._policy.slab_is_search_target:
                _unwrap_mobile_cluster_pbc(mutant)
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
        accept_kwargs = _accept_connected_kwargs(self, slab)

        ranked: list[tuple[float, np.ndarray]] = []
        for angle in self._candidate_angles():
            rotation = rotation_matrix_axis_angle(axis, angle)
            newpos = pos.copy()
            newpos[mask] = (pos[mask] - center) @ rotation.T + center
            score = _mutation_steric_score(newpos, numbers, slab, self.blmin)
            ranked.append((score, newpos))
        ranked.sort(key=lambda item: item[0])

        self.last_attempt_count = 0
        for _score, newpos in ranked:
            self.last_attempt_count += 1
            mutant.set_positions(newpos, apply_constraint=False)

            accepted = _accept_connected_candidate(top, mutant, **accept_kwargs)
            if accepted is not None:
                return slab + accepted

            if self._policy.uses_surface and self.test_dist_to_slab and len(slab) > 0:
                lifted = lift_positions_clear_of_slab(
                    newpos,
                    numbers,
                    slab,
                    self.blmin,
                    surface_normal_axis=self.surface_normal_axis,
                    movable_mask=mask,
                )
                if not np.array_equal(lifted, newpos):
                    mutant.set_positions(lifted, apply_constraint=False)
                    accepted = _accept_connected_candidate(top, mutant, **accept_kwargs)
                    if accepted is not None:
                        return slab + accepted

        return None
