"""Mirror mutation that reflects the mobile region across a cutting plane."""

from __future__ import annotations


import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _IDENTITY_ATOL,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _append_unique_unit_vector,
    _geometry_candidate_directions,
    _mutation_steric_score,
    _random_unit_vector,
    _reanchor_positions_to_slab,
    split_slab_and_mobile,
)
from scgo.system_types import SystemType

__all__ = ["MirrorMutation"]


class MirrorMutation(MutationOperator):
    descriptor = "MirrorMutation"
    """Reflect the target mobile atoms across a ranked cutting plane.

    Candidate planes come from the structure geometry (outward slab
    direction, principal axes) and random fill, then ranked by steric
    deficit. The reflection is an isometry of the target set, so it is
    only a useful GA move when a reference remains: a slab, or leftover
    mobile atoms (for example a tagged adsorbate). In gas phase, if the
    target covers every mobile atom the operator returns ``None`` instead
    of emitting an energy-identical duplicate.

    Parameters
    ----------
    blmin: Dictionary defining the minimum allowed
        distance between atoms.

    n_top: Number of atoms the GA optimizes.

    reflect: Defines if the mirrored half is also reflected
        perpendicular to the mirroring plane. Both settings are always
        evaluated; this one wins among equally ranked candidates.

    rng: Random number generator
        Must be an instance of ``np.random.Generator`` or ``None``.

    """

    def __init__(
        self,
        blmin,
        n_top,
        system_type: SystemType,
        reflect=True,
        target_tags=None,
        rng=None,
        verbose=False,
        max_tries=12,
        surface_normal_axis=2,
    ):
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

    def _candidate_planes(self, positions, center_of_mass, slab):
        max_candidates = max(1, min(int(self.max_tries), 12))
        candidates = _geometry_candidate_directions(
            positions,
            center_of_mass,
            slab,
            self.rng,
            min(6, max_candidates),
        )
        outward = None
        if len(slab) > 0:
            outward = center_of_mass - np.mean(slab.get_positions(), axis=0)

        attempts = 0
        while len(candidates) < max_candidates and attempts < 100:
            axis = _random_unit_vector(self.rng)
            if outward is not None and np.dot(axis, outward) < 0.0:
                axis = -axis
            _append_unique_unit_vector(candidates, axis)
            attempts += 1

        return candidates[:max_candidates]

    def _build_mirror_positions(
        self, pos, center_of_mass, plane, reflect, plane_origin=None
    ) -> np.ndarray:
        if plane_origin is None:
            plane_origin = center_of_mass

        # Reflect the entire target region across the cutting plane through
        # ``plane_origin``. Reflection is an isometry of the target set, so
        # internal target distances are preserved. ``reflect`` additionally
        # applies the improper inversion used by the original operator.
        distances = (pos - plane_origin) @ plane
        mirrored = pos - 2.0 * distances[:, None] * plane
        if reflect:
            proj = (mirrored - center_of_mass) @ plane
            mirrored = -mirrored + 2.0 * center_of_mass + 2.0 * proj[:, None] * plane
        return mirrored

    def mutate(self, atoms):
        """Do the mutation of the atoms input."""
        slab, top, n_mobile = split_slab_and_mobile(atoms, self.n_top)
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

        # Full-cluster reflection in gas is an isometry of the mobile region
        # (same internals as the parent). Decline unless some mobile atoms
        # stay put as a reference (e.g. a tagged adsorbate) or a slab is present.
        if len(slab) == 0 and bool(np.all(target_mask)):
            return None

        reflect_options = [self.reflect, not self.reflect]
        radii = float(np.max(np.linalg.norm(pos - center_of_mass, axis=1))) or 1.0
        # Off-center plane origins displace the reflected target along the plane
        # normal to clear clashes with the slab or stationary non-target atoms.
        offsets = [0.0, 0.35 * radii, -0.35 * radii, 0.7 * radii, -0.7 * radii]
        planes = self._candidate_planes(target_pos, center_of_mass, slab)

        ranked_candidates: list[tuple[tuple[float, float], np.ndarray]] = []
        emitted_center_inversion = False
        for plane in planes:
            for reflect in reflect_options:
                for offset in offsets:
                    # For reflect=True and offset=0, the combined operation
                    # reduces to point inversion (2 * center_of_mass - pos),
                    # independent of ``plane``; evaluate it only once.
                    if reflect and offset == 0.0:
                        if emitted_center_inversion:
                            continue
                        emitted_center_inversion = True
                    plane_origin = center_of_mass + offset * plane
                    mirrored = self._build_mirror_positions(
                        target_pos,
                        center_of_mass,
                        plane,
                        reflect,
                        plane_origin=plane_origin,
                    )
                    new_pos = pos.copy()
                    new_pos[target_mask] = mirrored
                    score = _mutation_steric_score(new_pos, num, slab, self.blmin)
                    ranked_candidates.append(((score, abs(offset)), new_pos))

        ranked_candidates.sort(key=lambda item: item[0])
        max_main = max(1, int(self.max_tries))
        main_candidates = ranked_candidates[:max_main]

        self.last_attempt_count = 0
        accept_kwargs = _accept_connected_kwargs(self, slab)
        for _rank, cand_pos in main_candidates:
            self.last_attempt_count += 1
            trial_pos = cand_pos
            if self._policy.uses_surface:
                trial_pos = _reanchor_positions_to_slab(
                    pos, trial_pos, slab, self.surface_normal_axis
                )
            if np.allclose(trial_pos, pos, rtol=0.0, atol=_IDENTITY_ATOL):
                continue
            mutant = Atoms(num, positions=trial_pos, cell=cell, pbc=pbc, tags=tags)
            accepted = _accept_connected_candidate(top, mutant, **accept_kwargs)
            if accepted is None:
                continue
            return slab + accepted

        # Rescue: if every mirrored candidate clashed with the slab or
        # non-target atoms, shift only the targeted atoms along candidate plane
        # normals until the clash clears, capped by ``max_tries``.
        if ranked_candidates and self.blmin:
            step_size = 0.5 * min(self.blmin.values())
            if step_size > 0.0:
                best_pos = ranked_candidates[0][1]
                rescue_budget = max(1, int(self.max_tries))
                rescue_tries = 0
                for plane in planes:
                    for step in range(1, 12):
                        if rescue_tries >= rescue_budget:
                            return None
                        rescue_tries += 1
                        self.last_attempt_count += 1
                        shift = step * step_size * plane
                        rescue_pos = best_pos.copy()
                        rescue_pos[target_mask] = best_pos[target_mask] + shift
                        if self._policy.uses_surface:
                            rescue_pos = _reanchor_positions_to_slab(
                                pos, rescue_pos, slab, self.surface_normal_axis
                            )
                        if np.allclose(rescue_pos, pos, rtol=0.0, atol=_IDENTITY_ATOL):
                            continue
                        rescue = Atoms(
                            num, positions=rescue_pos, cell=cell, pbc=pbc, tags=tags
                        )
                        accepted = _accept_connected_candidate(
                            top, rescue, **accept_kwargs
                        )
                        if accepted is not None:
                            return slab + accepted

        return None
