"""Mirror mutation with closed-form normal clearance against slab and stationary atoms."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
    unwrap_mobile_cluster_pbc,
)
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _IDENTITY_ATOL,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _geometry_candidate_directions,
    _mutation_steric_score,
    _reanchor_positions_to_slab,
    is_blmin_projectable,
    lift_positions_clear_of_slab,
    project_steric_and_connectivity,
    split_slab_and_mobile,
)
from scgo.initialization.steric_scoring import _blmin_matrix
from scgo.system_types import SystemType

__all__ = ["MirrorMutation"]


def _analytical_axis_clearance_shift(
    moving_pos: np.ndarray,
    moving_num: np.ndarray,
    stationary_pos: np.ndarray,
    stationary_num: np.ndarray,
    axis_unit: np.ndarray,
    blmin: dict | None,
    *,
    margin: float = 1e-3,
) -> float:
    """Closed-form minimum positive shift along ``axis_unit`` so moving clears stationary."""
    if (
        len(moving_pos) == 0
        or len(stationary_pos) == 0
        or not is_blmin_projectable(moving_num, blmin, slab_numbers=stationary_num)
    ):
        return 0.0
    assert blmin is not None
    req = _blmin_matrix(moving_num, blmin, stationary_num) + float(margin)
    diff = moving_pos[:, None, :] - stationary_pos[None, :, :]
    axial = diff @ axis_unit
    perp_sq = np.sum((diff - axial[..., None] * axis_unit) ** 2, axis=2)
    req_sq = req * req
    hit = perp_sq < req_sq
    if not bool(np.any(hit)):
        return 0.0
    needed = np.sqrt(np.maximum(0.0, req_sq[hit] - perp_sq[hit])) - axial[hit]
    return max(0.0, float(np.max(needed)))


class MirrorMutation(MutationOperator):
    descriptor = "MirrorMutation"
    """Reflect target mobile atoms across CoM planes with analytical normal clearance."""

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        reflect: bool = True,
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
            target_tags=target_tags,
            surface_normal_axis=surface_normal_axis,
        )
        self.max_tries = max_tries
        self.reflect = reflect
        self.last_attempt_count = 0

    def _candidate_planes(
        self,
        positions: np.ndarray,
        center_of_mass: np.ndarray,
        slab: Atoms,
    ) -> list[np.ndarray]:
        max_candidates = max(1, min(int(self.max_tries), 12))
        return _geometry_candidate_directions(
            positions,
            center_of_mass,
            slab,
            self.rng,
            max_candidates,
        )

    def _build_mirror_positions(
        self,
        pos: np.ndarray,
        center_of_mass: np.ndarray,
        plane: np.ndarray,
        reflect: bool,
        plane_origin: np.ndarray | None = None,
    ) -> np.ndarray:
        if plane_origin is None:
            plane_origin = center_of_mass
        distances = (pos - plane_origin) @ plane
        mirrored = pos - 2.0 * distances[:, None] * plane
        if reflect:
            proj = (mirrored - center_of_mass) @ plane
            mirrored = -mirrored + 2.0 * center_of_mass + 2.0 * proj[:, None] * plane
        return mirrored

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Reflect target atoms across CoM cutting planes and clear steric overlap analytically."""
        slab, top, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        if n_mobile == 0:
            return None
        if bool(np.any(top.pbc)):
            unwrapped = top.copy()
            unwrapped.set_constraint()
            gather_atoms_by_tag(
                unwrapped, skip_tag=periodic_sheet_tag_to_skip(self.system_type)
            )
            if not self._policy.slab_is_search_target:
                unwrap_mobile_cluster_pbc(unwrapped)
            top = unwrapped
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

        reflect_options = [self.reflect, not self.reflect]
        planes = self._candidate_planes(target_pos, center_of_mass, slab)

        ranked_candidates: list[tuple[tuple[float, float], np.ndarray]] = []
        emitted_center_inversion = False
        for plane in planes:
            unit_plane = plane / max(float(np.linalg.norm(plane)), 1e-12)
            for reflect_flag in reflect_options:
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
                # Closed-form clearance shift against stationary non-target mobile atoms
                for sign in (1.0, -1.0) if len(stat_pos) > 0 else (1.0,):
                    dir_vec = sign * unit_plane
                    t_shift = _analytical_axis_clearance_shift(
                        mirrored, target_num, stat_pos, stat_num, dir_vec, self.blmin
                    )
                    shifted_target = mirrored + t_shift * dir_vec
                    new_pos = pos.copy()
                    new_pos[target_mask] = shifted_target
                    if self._policy.uses_surface:
                        new_pos = _reanchor_positions_to_slab(
                            pos, new_pos, slab, self.surface_normal_axis
                        )
                        if self.test_dist_to_slab and len(slab) > 0:
                            new_pos = lift_positions_clear_of_slab(
                                new_pos,
                                num,
                                slab,
                                self.blmin,
                                surface_normal_axis=self.surface_normal_axis,
                                movable_mask=target_mask,
                            )
                    score = _mutation_steric_score(new_pos, num, slab, self.blmin)
                    ranked_candidates.append(((score, abs(t_shift)), new_pos))

        ranked_candidates.sort(key=lambda item: item[0])
        max_main = max(1, min(int(self.max_tries), 12))
        main_candidates = ranked_candidates[:max_main]

        self.last_attempt_count = 0
        accept_kwargs = _accept_connected_kwargs(self, slab)
        for _rank, trial_pos in main_candidates:
            self.last_attempt_count += 1
            if np.allclose(trial_pos, pos, rtol=0.0, atol=_IDENTITY_ATOL):
                continue
            mutant = Atoms(num, positions=trial_pos, cell=cell, pbc=pbc, tags=tags)
            accepted = _accept_connected_candidate(top, mutant, **accept_kwargs)
            if accepted is not None:
                return slab + accepted

        # Bounded connectivity/steric projection rescue (capped to max_tries).
        if main_candidates and (
            not self.blmin
            or is_blmin_projectable(
                num,
                self.blmin,
                slab_numbers=slab.get_atomic_numbers()
                if self.test_dist_to_slab and len(slab) > 0
                else None,
                check_connectivity=True,
                connectivity_factor=accept_kwargs["connectivity_factor"],
            )
        ):
            rescue_limit = max(1, min(int(self.max_tries), len(main_candidates)))
            for _rank, base_pos in main_candidates[:rescue_limit]:
                self.last_attempt_count += 1
                rescue_pos = project_steric_and_connectivity(
                    base_pos,
                    num,
                    self.blmin,
                    cell=cell,
                    pbc=pbc,
                    tags=tags,
                    use_tags=self.use_tags,
                    split_tag_zero=accept_kwargs["split_tag_zero"],
                    movable_mask=target_mask,
                    slab=slab if self.test_dist_to_slab and len(slab) > 0 else None,
                    test_dist_to_slab=self.test_dist_to_slab,
                    use_mic=accept_kwargs["use_mic"],
                    check_connectivity=True,
                    connectivity_factor=accept_kwargs["connectivity_factor"],
                    surface_normal_axis=self.surface_normal_axis,
                    max_steps=6,
                    margin=0.015,
                    rng=self.rng,
                )
                if self._policy.uses_surface:
                    rescue_pos = _reanchor_positions_to_slab(
                        pos, rescue_pos, slab, self.surface_normal_axis
                    )
                    if self.test_dist_to_slab and len(slab) > 0:
                        rescue_pos = lift_positions_clear_of_slab(
                            rescue_pos,
                            num,
                            slab,
                            self.blmin,
                            surface_normal_axis=self.surface_normal_axis,
                            movable_mask=target_mask,
                        )
                if np.allclose(rescue_pos, pos, rtol=0.0, atol=_IDENTITY_ATOL):
                    continue
                rescue = Atoms(num, positions=rescue_pos, cell=cell, pbc=pbc, tags=tags)
                accepted = _accept_connected_candidate(top, rescue, **accept_kwargs)
                if accepted is not None:
                    return slab + accepted

        return None
