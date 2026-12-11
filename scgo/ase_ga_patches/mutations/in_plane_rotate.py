"""Mutation that rotates the whole mobile region about the surface normal."""

from __future__ import annotations


import numpy as np
from ase.geometry import find_mic

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
)
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _filter_unique_tags,
    _mutation_steric_score,
    split_slab_and_mobile,
)
from scgo.system_types import SystemType
from scgo.utils.geometry_math import rotation_matrix_axis_angle

__all__ = ["InPlaneRotateMutation"]


def _unwrap_mobile_cluster_pbc(atoms) -> None:
    """MIC-unwrap a finite mobile cluster across PBC without splitting moieties."""
    n = len(atoms)
    if n <= 1:
        return
    pos = atoms.get_positions()
    tags = np.asarray(atoms.get_tags())
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()

    units: list[np.ndarray] = []
    seen_multi_tags: set[int] = set()
    for idx in range(n):
        tag = int(tags[idx])
        if tag != 0:
            if tag in seen_multi_tags:
                continue
            group = np.flatnonzero(tags == tag)
            if len(group) > 1:
                seen_multi_tags.add(tag)
                units.append(group)
                continue
        units.append(np.array([idx], dtype=int))

    if len(units) <= 1:
        return

    visited = [0]
    unvisited = list(range(1, len(units)))
    changed = False
    while unvisited:
        visited_atoms = np.concatenate([units[u] for u in visited])
        unvisited_atoms = np.concatenate([units[v] for v in unvisited])
        raw_deltas = pos[unvisited_atoms][None, :, :] - pos[visited_atoms][:, None, :]
        mic_flat, dist_flat = find_mic(raw_deltas.reshape(-1, 3), cell, pbc)
        best_flat = int(np.argmin(dist_flat))
        i_vis, j_unvis = np.unravel_index(
            best_flat, (len(visited_atoms), len(unvisited_atoms))
        )
        target_atom = int(unvisited_atoms[int(j_unvis)])
        raw_vec = raw_deltas[int(i_vis), int(j_unvis)]
        mic_vec = np.asarray(mic_flat[best_flat], dtype=float)
        shift = mic_vec - raw_vec

        chosen_pos = next(
            k for k, u_idx in enumerate(unvisited) if target_atom in units[u_idx]
        )
        chosen_unit = unvisited.pop(chosen_pos)
        if float(np.linalg.norm(shift)) > 1e-8:
            pos[units[chosen_unit]] += shift
            changed = True
        visited.append(chosen_unit)

    if changed:
        atoms.set_positions(pos, apply_constraint=False)


class InPlaneRotateMutation(MutationOperator):
    descriptor = "InPlaneRotateMutation"
    """Rigidly rotate all mobile atoms about the surface normal through the CoM."""

    def __init__(
        self,
        blmin,
        n_top,
        system_type: SystemType,
        surface_normal_axis: int = 2,
        min_angle: float = 0.25,
        target_tags=None,
        rng=None,
        verbose: bool = False,
        max_inner_attempts: int = 24,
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

    def mutate(self, atoms):
        slab, top, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        if n_mobile == 0 or not self.blmin:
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
        in_plane = [i for i in range(3) if i != self.surface_normal_axis]
        rescue_offset = 0.5 * min(self.blmin.values())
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

            if self._policy.uses_surface and rescue_offset > 0.0:
                for dx in (0.0, rescue_offset, -rescue_offset):
                    for dy in (0.0, rescue_offset, -rescue_offset):
                        if dx == 0.0 and dy == 0.0:
                            continue
                        rescue = newpos.copy()
                        rescue[mask, in_plane[0]] += dx
                        rescue[mask, in_plane[1]] += dy
                        mutant.set_positions(rescue, apply_constraint=False)
                        accepted = _accept_connected_candidate(
                            top, mutant, **accept_kwargs
                        )
                        if accepted is not None:
                            return slab + accepted

        return None
