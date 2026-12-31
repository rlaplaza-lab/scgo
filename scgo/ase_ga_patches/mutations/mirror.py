"""Mirror mutation with closed-form normal clearance against slab and stationary atoms."""

from __future__ import annotations

from typing import Any, Unpack

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._context import (
    _MutationContext,
    _rescue_best_candidate,
)
from scgo.ase_ga_patches.mutations._geometry import (
    _NORM_EPS,
    _analytical_axis_clearance_shift,
    _geometry_candidate_directions,
    is_blmin_projectable,
    iter_budgeted_candidates,
    moved_past_identity,
)
from scgo.ase_ga_patches.mutations._operator_base import (
    MutationOperator,
    _MutationOperatorKwargs,
    _prepare_mobile_target,
)
from scgo.ase_ga_patches.mutations._projection import (
    DEFAULT_LOCAL_RELIEF_MARGIN,
    DEFAULT_LOCAL_RELIEF_MAX_STEPS,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import random_unit_vector as _random_unit_vector

__all__ = ["MirrorMutation"]


class MirrorMutation(MutationOperator):
    """Reflect target mobile atoms across CoM planes with analytical normal clearance."""

    descriptor = "MirrorMutation"

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        reflect: bool = True,
        *,
        max_tries: int = 12,
        **kwargs: Unpack[_MutationOperatorKwargs],
    ) -> None:
        self._init_common(system_type, n_top=n_top, blmin=blmin, **kwargs)
        self.max_tries = max_tries
        self.reflect = reflect

    def _build_mirror_positions(
        self,
        pos: np.ndarray,
        center_of_mass: np.ndarray,
        plane: np.ndarray,
        reflect: bool,
    ) -> np.ndarray:
        if reflect:
            return 2.0 * center_of_mass - pos
        distances = (pos - center_of_mass) @ plane
        return pos - 2.0 * distances[:, None] * plane

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Reflect target atoms across CoM cutting planes and clear steric overlap analytically."""
        self.last_attempt_count = 0
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, top, pos, num, cell, pbc, tags, target_mask = prepared
        pos = pos.copy()
        target_pos = pos[target_mask]
        center_of_mass = np.average(target_pos, axis=0)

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
        max_main = max(1, int(self.max_tries))
        planes = _geometry_candidate_directions(
            target_pos, center_of_mass, slab, self.rng, max_main, fill_random=False
        )
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))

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
                mutant = ctx.build_mobile(trial_pos, tags=tags)
                return ctx.assemble_offspring(mutant, center_gas=True)
            failed_trials.append((has_clash, trial_pos))
            return None

        for plane in iter_budgeted_candidates(
            planes, lambda: _random_unit_vector(self.rng), max_main
        ):
            if self.last_attempt_count >= max_main:
                break
            unit_plane = plane / max(float(np.linalg.norm(plane)), _NORM_EPS)
            for reflect_flag in reflect_options:
                if self.last_attempt_count >= max_main or (
                    reflect_flag and emitted_center_inversion
                ):
                    continue
                emitted_center_inversion = emitted_center_inversion or reflect_flag
                mirrored = self._build_mirror_positions(
                    target_pos, center_of_mass, unit_plane, reflect_flag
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
                        cell=cell,
                        pbc=pbc,
                        use_mic=ctx.use_mic,
                    )
                    new_pos = pos.copy()
                    new_pos[target_mask] = mirrored + t_shift * dir_vec
                    new_pos = ctx.apply_surface_placement(
                        new_pos, parent_pos=pos, movable_mask=target_mask, mode="lift"
                    )
                    if abs(t_shift) > 1e-6:
                        shift_mag = abs(t_shift)
                        if len(deferred_shifted) < max_main:
                            deferred_shifted.append((shift_mag, new_pos))
                        else:
                            worst_idx = max(
                                range(len(deferred_shifted)),
                                key=lambda k: deferred_shifted[k][0],
                            )
                            if shift_mag < deferred_shifted[worst_idx][0]:
                                deferred_shifted[worst_idx] = (shift_mag, new_pos)
                        continue
                    if (accepted_offspring := _try_pose(new_pos)) is not None:
                        return accepted_offspring
                    break

        for _shift_mag, trial_pos in sorted(deferred_shifted, key=lambda item: item[0]):
            if self.last_attempt_count >= max_main:
                break
            if (accepted_offspring := _try_pose(trial_pos)) is not None:
                return accepted_offspring

        if failed_trials:
            rescued = _rescue_best_candidate(
                ctx,
                failed_trials,
                movable_mask=target_mask,
                max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
                margin=DEFAULT_LOCAL_RELIEF_MARGIN,
                surface_mode="lift",
                try_fast_reconnect=False,
                already_gathered=already_gathered,
            )
            if rescued is not None:
                return ctx.assemble_offspring(rescued, center_gas=True)

        return None
