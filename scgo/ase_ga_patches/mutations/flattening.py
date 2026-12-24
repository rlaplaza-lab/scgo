"""Mutation that flattens a nanoparticle by projecting onto a random plane."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms

from scgo.ase_ga_patches.mutations._common import (
    IDENTITY_ATOL,
    MutationOperator,
    _MutationContext,
    _closest_atom_pair,
    _geometry_candidate_directions,
    _pin_subset_contact_atom,
    _prepare_mobile_target,
    _random_unit_vector,
    _rigid_moiety_unit_groups,
    iter_budgeted_candidates,
    lift_positions_clear_of_slab,
)
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types import SystemType

__all__ = ["FlatteningMutation"]


class FlatteningMutation(MutationOperator):
    descriptor = "FlatteningMutation"
    """A mutation that flattens the nanoparticle by projecting the coordinates
    onto a plane derived from the structure geometry (outward slab
    direction, principal axes, and random fill).
    Offsets along the plane normal are compressed to a target thickness and then
    pushed back out only as far as needed to satisfy the blmin.

    Parameters
    ----------
    blmin: Dictionary defining the minimum allowed
        distance between atoms.

    n_top: Number of atoms the GA optimizes.

    thickness_factor: Factor to multiply with the average blmin to determine
        the target thickness of the flattened structure.

    test_dist_to_slab: Whether also the distances to the slab
        should be checked to satisfy the blmin.

    rng: Random number generator
        Must be an instance of ``np.random.Generator`` or ``None``.

    """

    def __init__(
        self,
        blmin: Any,
        n_top: int | None,
        system_type: SystemType,
        thickness_factor: float = 0.5,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        split_core_tag: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        max_inner_attempts: int = 6,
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
        self.thickness_factor = thickness_factor
        self.max_inner_attempts = max_inner_attempts
        self.last_attempt_count = 0

    def _candidate_normals(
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
            max(1, int(self.max_inner_attempts)),
            fill_random=False,
        )

    def _resolve_normal_offsets(
        self,
        projected_positions: np.ndarray,
        target_offsets: np.ndarray,
        atomic_numbers: np.ndarray,
        clearance_margin: float,
    ) -> np.ndarray:
        from scipy.spatial.distance import pdist, squareform

        n_atoms = len(projected_positions)
        if n_atoms <= 1:
            return np.zeros(n_atoms)

        order = np.argsort(target_offsets)
        ordered_targets = np.asarray(target_offsets, dtype=float)[order].copy()
        ordered_positions = projected_positions[order]
        ordered_numbers = atomic_numbers[order]

        # Vectorize lateral distance calculations
        lateral_distances = squareform(pdist(ordered_positions))

        # Vectorize blmin lookup (only upper triangle [:i, i] is read below).
        required_distances = (
            blmin_matrix(ordered_numbers, self.blmin) + clearance_margin
        )

        # Only laterally overlapping pairs constrain vertical separation;
        # non-overlapping pairs use -inf so they never induce an artificial staircase.
        required_offsets = np.full((n_atoms, n_atoms), -np.inf, dtype=float)
        mask = np.triu(lateral_distances + 1e-12 < required_distances, k=1)
        sq_diff = required_distances**2 - lateral_distances**2
        required_offsets[mask] = np.sqrt(np.maximum(sq_diff[mask], 0.0))

        # Sequential solve optimized with vectorized lookback
        solved_offsets = ordered_targets
        for i in range(1, n_atoms):
            solved_offsets[i] = max(
                solved_offsets[i], np.max(solved_offsets[:i] + required_offsets[:i, i])
            )

        solved_offsets -= np.mean(solved_offsets)
        offsets = np.empty(n_atoms, dtype=float)
        offsets[order] = solved_offsets
        return offsets

    def _build_flatten_candidate(
        self,
        positions: np.ndarray,
        center_of_mass: np.ndarray,
        normal: np.ndarray,
        atomic_numbers: np.ndarray,
        desired_thickness: float,
        avg_blmin: float,
    ) -> tuple[float, np.ndarray]:
        centered = positions - center_of_mass
        original_offsets = np.dot(centered, normal)
        projected_positions = positions - original_offsets[:, np.newaxis] * normal
        current_span = float(np.ptp(original_offsets))

        if current_span <= 1e-12:
            target_offsets = np.zeros(len(positions), dtype=float)
        else:
            eff_thickness = min(desired_thickness, 0.70 * current_span)
            compression = min(1.0, eff_thickness / current_span)
            target_offsets = (
                original_offsets - np.mean(original_offsets)
            ) * compression

        clearance_margin = max(1e-3, 1e-3 * avg_blmin)
        resolved_offsets = self._resolve_normal_offsets(
            projected_positions,
            target_offsets,
            atomic_numbers,
            clearance_margin,
        )
        candidate_positions = (
            projected_positions + resolved_offsets[:, np.newaxis] * normal
        )

        original_span = max(current_span, 1e-12)
        flattened_span = float(np.ptp(resolved_offsets))
        flatten_ratio = flattened_span / original_span
        rms_displacement = (
            np.linalg.norm(candidate_positions - positions)
            / max(1, len(positions)) ** 0.5
        )
        score = flatten_ratio + 0.15 * (rms_displacement / max(avg_blmin, 1e-12))
        return score, candidate_positions

    def mutate(self, atoms: Atoms) -> Atoms | None:
        if not self.blmin:
            return None
        prepared = _prepare_mobile_target(self, atoms, unwrap=True)
        if prepared is None:
            return None
        slab, top, pos, atomic_numbers, cell, pbc, tags, mask = prepared

        rigid_moiety_groups = _rigid_moiety_unit_groups(
            tags, mask, use_tags=self.use_tags, split_core_tag=self.split_core_tag
        )
        if rigid_moiety_groups is not None:
            if len(rigid_moiety_groups) < 2:
                self.last_attempt_count = 0
                return None
            target_pos = np.array(
                [np.mean(pos[g], axis=0) for g in rigid_moiety_groups], dtype=float
            )
            target_numbers = np.array(
                [int(atomic_numbers[g[0]]) for g in rigid_moiety_groups], dtype=int
            )
        else:
            target_pos = pos[mask]
            target_numbers = atomic_numbers[mask]
        cm = np.average(target_pos, axis=0)

        avg_blmin = np.mean(list(self.blmin.values()))
        desired_thickness = max(0.05 * avg_blmin, avg_blmin * self.thickness_factor)

        def _apply_normal(normal: np.ndarray) -> tuple[float, np.ndarray]:
            score, flattened = self._build_flatten_candidate(
                target_pos,
                cm,
                normal,
                target_numbers,
                desired_thickness,
                avg_blmin,
            )
            new_positions = pos.copy()
            if rigid_moiety_groups is not None:
                for grp, orig_com, flat_com in zip(
                    rigid_moiety_groups, target_pos, flattened, strict=True
                ):
                    new_positions[grp] += flat_com - orig_com
            else:
                new_positions[mask] = flattened
            return score, new_positions

        candidate_positions = [
            _apply_normal(normal)
            for normal in self._candidate_normals(target_pos, cm, slab)
        ]

        candidate_positions.sort(key=lambda item: item[0])
        self.last_attempt_count = 0
        ctx = _MutationContext.from_operator(self, slab, top)
        already_gathered = bool(np.any(pbc))
        use_mic_pin = bool(ctx.use_mic) and already_gathered
        pin_subset = not bool(np.all(mask))

        def _try_positions(new_positions: np.ndarray) -> Atoms | None:
            self.last_attempt_count += 1
            if pin_subset:
                new_positions = _pin_subset_contact_atom(
                    pos,
                    new_positions,
                    mask,
                    cell=cell,
                    pbc=pbc,
                    use_mic=use_mic_pin,
                )
            new_positions = ctx.apply_surface_placement(
                new_positions,
                parent_pos=pos,
                movable_mask=mask,
                mode="seat",
            )
            dragged_mask = np.zeros(len(new_positions), dtype=bool)
            if pin_subset and tags is not None:
                leftover_mask = ~mask
                leftover_tags = np.asarray(tags, dtype=int)[leftover_mask]
                if leftover_tags.size > 0 and bool(np.all(leftover_tags > 0)):
                    sub_idx = np.flatnonzero(mask)
                    for frag_tag in np.unique(leftover_tags):
                        frag_idx = np.flatnonzero(
                            leftover_mask
                            & (np.asarray(tags, dtype=int) == int(frag_tag))
                        )
                        anchor_local, _ = _closest_atom_pair(
                            pos[sub_idx],
                            pos[frag_idx],
                            cell=cell,
                            pbc=pbc,
                            use_mic=use_mic_pin,
                        )
                        anchor = int(sub_idx[anchor_local])
                        new_positions[frag_idx] += new_positions[anchor] - pos[anchor]
                        dragged_mask[frag_idx] = True
            if (
                bool(np.any(dragged_mask))
                and self._policy.uses_surface
                and self.test_dist_to_slab
                and len(slab) > 0
            ):
                new_positions = lift_positions_clear_of_slab(
                    new_positions,
                    atomic_numbers,
                    slab,
                    self.blmin,
                    surface_normal_axis=self.surface_normal_axis,
                    movable_mask=mask | dragged_mask,
                    req_matrix=ctx.slab_req_matrix(),
                    is_projectable=ctx.is_projectable(check_connectivity=False)
                    if self.blmin
                    else False,
                )
            rms = (
                np.linalg.norm(new_positions - pos) / max(1, len(new_positions)) ** 0.5
            )
            if rms <= IDENTITY_ATOL:
                return None
            accepted = ctx.accept_pos(new_positions, already_gathered=already_gathered)
            if accepted is None:
                return None
            return ctx.assemble_offspring(accepted, center_gas=True)

        max_attempts = max(1, int(self.max_inner_attempts))
        for cand_pos in iter_budgeted_candidates(
            (cand_pos for _score, cand_pos in candidate_positions),
            lambda: _apply_normal(_random_unit_vector(self.rng))[1],
            max_attempts,
        ):
            offspring = _try_positions(cand_pos)
            if offspring is not None:
                return offspring

        return None
