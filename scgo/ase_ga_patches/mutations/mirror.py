"""Mirror mutation with closed-form normal clearance against slab and stationary atoms."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _rescue_best_candidate,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _analytical_axis_clearance_shift,
    _geometry_candidate_directions,
    is_blmin_projectable,
    iter_budgeted_candidates,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _prepare_unwrapped_mobile,
)
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_LOCAL_RELIEF_MAX_STEPS,
    project_steric_and_connectivity,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import random_unit_vector as _random_unit_vector

__all__ = ["MirrorMutation"]


class MirrorMutation(MutationOperator):
    descriptor = "MirrorMutation"
    """Reflect target mobile atoms across CoM planes with analytical normal clearance."""

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        reflect: bool = True,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        max_tries: int = 12,
        surface_normal_axis: int = 2,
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
        self.max_tries = max_tries
        self.reflect = reflect

    def _candidate_planes(
        self,
        positions: np.ndarray,
        center_of_mass: np.ndarray,
        slab: Atoms,
    ) -> list[np.ndarray]:
        return _geometry_candidate_directions(
            positions,
            center_of_mass,
            slab,
            self.rng,
            max(1, int(self.max_tries)),
            fill_random=False,
        )

    def _build_mirror_positions(
        self,
        pos: np.ndarray,
        center_of_mass: np.ndarray,
        plane: np.ndarray,
        reflect: bool,
        plane_origin: np.ndarray | None = None,
    ) -> np.ndarray:
        if reflect and (
            plane_origin is None or np.allclose(plane_origin, center_of_mass)
        ):
            return 2.0 * center_of_mass - pos
        origin = center_of_mass if plane_origin is None else plane_origin
        distances = (pos - origin) @ plane
        mirrored = pos - 2.0 * distances[:, None] * plane
        if reflect:
            proj = (mirrored - center_of_mass) @ plane
            mirrored = -mirrored + 2.0 * center_of_mass + 2.0 * proj[:, None] * plane
        return mirrored

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Reflect target atoms across CoM cutting planes and clear steric overlap analytically."""
        slab, top, n_mobile = _prepare_unwrapped_mobile(self, atoms)
        if n_mobile == 0:
            return None
        num = top.numbers
        pos = top.get_positions().copy()
        tags = top.get_tags()
        cell = top.get_cell()
        pbc = top.get_pbc()

        if self.target_tags is not None:
            target_mask = np.isin(tags, list(self.target_tags))
            if not np.any(target_mask):
                return None
            target_pos = pos[target_mask]
            center_of_mass = np.average(target_pos, axis=0)
        else:
            target_mask = np.ones(len(top), dtype=bool)
            target_pos = pos
            center_of_mass = np.average(pos, axis=0)

        if len(slab) == 0 and bool(np.all(target_mask)):
            return None

        stationary_mask = ~target_mask
        stat_pos = pos[stationary_mask]
        stat_num = num[stationary_mask]
        target_num = num[target_mask]
        stat_projectable = (
            is_blmin_projectable(target_num, self.blmin, slab_numbers=stat_num)
            if (len(stat_pos) > 0 and self.blmin)
            else False
        )

        reflect_options = [self.reflect, not self.reflect]
        planes = self._candidate_planes(target_pos, center_of_mass, slab)
        max_main = max(1, int(self.max_tries))
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))

        self.last_attempt_count = 0
        failed_trials: list[tuple[bool, np.ndarray]] = []
        deferred_shifted: list[tuple[float, np.ndarray]] = []
        emitted_center_inversion = False
        signs = (1.0, -1.0) if len(stat_pos) > 0 else (1.0,)

        def _try_pose(trial_pos: np.ndarray) -> Atoms | None:
            self.last_attempt_count += 1
            if not moved_past_identity(pos, trial_pos, cell=cell, pbc=pbc):
                return None
            has_clash = ctx.mobile_clashes_pos(
                trial_pos, already_gathered=already_gathered
            )
            if not has_clash and ctx.preserves_connectivity_pos(trial_pos):
                mutant = Atoms(num, positions=trial_pos, cell=cell, pbc=pbc, tags=tags)
                return ctx.assemble_offspring(mutant)
            failed_trials.append((has_clash, trial_pos))
            return None

        for plane in iter_budgeted_candidates(
            planes, lambda: _random_unit_vector(self.rng), max_main
        ):
            if self.last_attempt_count >= max_main:
                break
            unit_plane = plane / max(float(np.linalg.norm(plane)), 1e-12)
            for reflect_flag in reflect_options:
                if self.last_attempt_count >= max_main:
                    break
                if reflect_flag:
                    if emitted_center_inversion:
                        continue
                    emitted_center_inversion = True
                mirrored = self._build_mirror_positions(
                    target_pos,
                    center_of_mass,
                    unit_plane,
                    reflect_flag,
                    plane_origin=center_of_mass,
                )
                for sign in signs:
                    if self.last_attempt_count >= max_main:
                        break
                    dir_vec = sign * unit_plane
                    t_shift = _analytical_axis_clearance_shift(
                        mirrored,
                        target_num,
                        stat_pos,
                        stat_num,
                        dir_vec,
                        self.blmin,
                        is_projectable=stat_projectable,
                    )
                    new_pos = pos.copy()
                    new_pos[target_mask] = mirrored + t_shift * dir_vec
                    new_pos = ctx.apply_surface_placement(
                        new_pos,
                        parent_pos=pos,
                        movable_mask=target_mask,
                        mode="lift",
                    )
                    if abs(t_shift) > 1e-6:
                        deferred_shifted.append((abs(t_shift), new_pos))
                        continue
                    accepted_offspring = _try_pose(new_pos)
                    if accepted_offspring is not None:
                        return accepted_offspring

        if deferred_shifted and self.last_attempt_count < max_main:
            deferred_shifted.sort(key=lambda item: item[0])
            for _shift_mag, trial_pos in deferred_shifted:
                if self.last_attempt_count >= max_main:
                    break
                accepted_offspring = _try_pose(trial_pos)
                if accepted_offspring is not None:
                    return accepted_offspring

        if failed_trials:
            self.last_attempt_count += 1
            rescued = _rescue_best_candidate(
                ctx,
                failed_trials,
                movable_mask=target_mask,
                max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
                margin=DEFAULT_LOCAL_RELIEF_MARGIN,
                surface_mode="lift",
                try_fast_reconnect=False,
                already_gathered=already_gathered,
                project_fn=project_steric_and_connectivity,
            )
            if rescued is not None:
                return ctx.assemble_offspring(rescued)

        return None
