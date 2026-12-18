"""Mutation that applies random rotations to multi-atom moieties."""

from __future__ import annotations


from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
    unwrap_mobile_cluster_pbc,
)
from scgo.ase_ga_patches.mutations._common import (
    MutationOperator,
    _accept_connected_candidate,
    _accept_connected_kwargs,
    _append_unique_unit_vector,
    _classify_connected_candidate,
    _filter_unique_tags,
    _geometry_candidate_directions,
    _mutation_steric_score,
    _pca_sorted_eigenvectors,
    _random_unit_vector,
    _reanchor_positions_to_slab,
    lift_positions_clear_of_slab,
    split_slab_and_mobile,
)
from scgo.initialization.steric_scoring import _blmin_matrix
from scgo.system_types import SystemType
from scgo.utils.geometry_math import rotation_matrix_axis_angle

__all__ = ["RotationalMutation"]


class RotationalMutation(MutationOperator):
    descriptor = "RotationalMutation"
    """Mutates a candidate by rotating a random subset of the
    multi-atom moieties in the structure (atoms with
    the same tag are considered part of one such moiety).

    The moieties to rotate are drawn at random, while the rotation axes
    are derived from each moiety's geometry (topped up with random
    directions). Tagged-moiety rotations span [min_angle, pi] via
    ``_candidate_angles`` and are ranked by steric deficit. When no
    eligible multi-atom tags remain (untagged gas clusters, or a whole-
    mobile group), ``_twist_mobile`` uses a fixed descending angle ladder
    ``[pi, 2.0, 1.0, 0.5, 0.2]`` independent of ``min_angle``, then lifts
    the cap along the twist axis by the blmin gap.

    Only performs whole-molecule rotations, no internal
    rotations.

    For more information, see also:

      * `Zhu Q., Oganov A.R., Glass C.W., Stokes H.T,
        Acta Cryst. (2012), B68, 215-226.`__

        __ https://dx.doi.org/10.1107/S0108768112017466

    Parameters
    ----------
    blmin: dict
        The closest allowed interatomic distances on the form:
        {(Z, Z*): dist, ...}, where Z and Z* are atomic numbers.

    n_top: int or None
        The number of atoms to optimize (None = include all).

    fraction: float
        Fraction of the eligible multi-atom moieties to be rotated,
        rounded up.

    tags: None or list of integers
        Specifies, respectively, whether all moieties or only those
        with matching tags are eligible for rotation.

    min_angle: float
        Minimal angle (in radians) for tagged-moiety rotations;
        should lie in the interval [0, pi]. Ignored by the untagged
        whole-mobile twist ladder.

    test_dist_to_slab: boolean
        Whether also the distances to the slab
        should be checked to satisfy the blmin.

    rng: Random number generator
        Must be an instance of ``np.random.Generator`` or ``None``.

    """

    def __init__(
        self,
        blmin: Any,
        system_type: SystemType,
        n_top: int | None = None,
        fraction: float = 0.33,
        tags: Any = None,
        min_angle: float = 1.57,
        test_dist_to_slab: bool = True,
        target_tags: Any = None,
        use_tags: bool = False,
        split_core_tag: bool = False,
        rng: Any = None,
        verbose: bool = False,
        max_inner_attempts: int = 24,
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
        self.fraction = fraction
        self.tags = tags
        self.min_angle = min_angle
        self.max_inner_attempts = max_inner_attempts
        self.last_attempt_count = 0

    def _candidate_rotation_axes(self, positions: np.ndarray) -> list[np.ndarray]:
        candidates: list[np.ndarray] = []
        if len(positions) == 2:
            bond = positions[1] - positions[0]
            bond_norm = float(np.linalg.norm(bond))
            if bond_norm > 1e-12:
                bond = bond / bond_norm
                for alt in (
                    np.array([1.0, 0.0, 0.0]),
                    np.array([0.0, 1.0, 0.0]),
                    np.array([0.0, 0.0, 1.0]),
                ):
                    axis = np.cross(bond, alt)
                    norm = float(np.linalg.norm(axis))
                    if norm > 1e-12:
                        _append_unique_unit_vector(candidates, axis / norm)
        else:
            centered = positions - np.mean(positions, axis=0)
            if len(centered) > 1:
                for axis in _pca_sorted_eigenvectors(centered):
                    _append_unique_unit_vector(candidates, axis)

        attempts = 0
        max_axis_attempts = max(1, int(self.max_inner_attempts))
        while len(candidates) < 3 and attempts < max_axis_attempts:
            _append_unique_unit_vector(candidates, _random_unit_vector(self.rng))
            attempts += 1

        return candidates[:3]

    def _candidate_angles(self) -> list[float]:
        min_angle = self.min_angle
        # Prefer modest angles first so tagged adsorbate fragments stay bonded
        # to the core; large angles remain available when they still connect.
        small = max(0.25, 0.25 * min_angle)
        mid_small = 0.5 * min_angle
        mid_angle = 0.5 * (min_angle + np.pi)
        angles = [small, mid_small, min_angle, mid_angle, np.pi]
        max_angles = max(1, min(int(self.max_inner_attempts), 5))
        return angles[:max_angles]

    def _rotation_configs(
        self,
        chosen_tags: Any,
        indices: dict[Any, np.ndarray],
        positions: np.ndarray,
    ) -> list[dict[Any, tuple[np.ndarray, float]]]:
        axis_sets = {
            tag: self._candidate_rotation_axes(positions[indices[tag]])
            for tag in chosen_tags
        }
        angles = self._candidate_angles()
        configs = []

        for angle in angles:
            config = {}
            for tag in chosen_tags:
                axes = axis_sets[tag]
                if not axes:
                    continue
                config[tag] = (axes[0], angle)
            if len(config) == len(chosen_tags):
                configs.append(config)

        for axis_index in range(1, 3):
            for angle in angles:
                config = {}
                for tag in chosen_tags:
                    axes = axis_sets[tag]
                    if len(axes) <= axis_index:
                        continue
                    config[tag] = (axes[axis_index], angle)
                if len(config) == len(chosen_tags):
                    configs.append(config)

        max_configs = max(1, min(int(self.max_inner_attempts), 24))
        return configs[:max_configs]

    def _apply_rotation_config(
        self,
        positions: np.ndarray,
        indices: dict[Any, np.ndarray],
        config: dict[Any, tuple[np.ndarray, float]],
        *,
        slab_positions: np.ndarray | None = None,
        cell: Any = None,
        pbc: Any = None,
        use_mic: bool = False,
    ) -> np.ndarray:
        new_positions = np.copy(positions)
        rotating_indices = np.concatenate([indices[tag] for tag in config])
        stationary_mask = np.ones(len(positions), dtype=bool)
        stationary_mask[rotating_indices] = False
        ref_points = positions[stationary_mask]
        if slab_positions is not None and len(slab_positions) > 0:
            ref_points = (
                np.vstack([ref_points, slab_positions])
                if len(ref_points) > 0
                else slab_positions
            )

        for tag, (axis, angle) in config.items():
            moiety_idx = indices[tag]
            moiety = new_positions[moiety_idx]
            if len(ref_points) > 0 and int(tag) > 0:
                # Pivot bound adsorbate moieties around their binding anchor atom.
                raw_d = moiety[:, None, :] - ref_points[None, :, :]
                if (
                    use_mic
                    and cell is not None
                    and pbc is not None
                    and bool(np.any(pbc))
                ):
                    _, dist_flat = find_mic(raw_d.reshape(-1, 3), cell, pbc)
                    d2 = np.square(
                        np.asarray(dist_flat, dtype=float).reshape(
                            len(moiety), len(ref_points)
                        )
                    )
                else:
                    d2 = np.sum(raw_d * raw_d, axis=2)
                pivot_local = int(np.argmin(np.min(d2, axis=1)))
                pivot = moiety[pivot_local]
            else:
                pivot = np.mean(moiety, axis=0)
            rotation = rotation_matrix_axis_angle(axis, angle)
            new_positions[moiety_idx] = np.dot(rotation, (moiety - pivot).T).T + pivot
        return new_positions

    def _place_trial(self, mobile: Atoms, positions: np.ndarray, slab: Atoms) -> Atoms:
        trial = mobile.copy()
        trial.set_constraint()
        if self._policy.uses_surface:
            positions = _reanchor_positions_to_slab(
                mobile.get_positions(),
                positions,
                slab,
                self.surface_normal_axis,
            )
            trial.set_positions(positions, apply_constraint=False)
            return trial
        trial.set_positions(positions, apply_constraint=False)
        trial.center()
        return trial

    def _lift_clear_of_slab(
        self, positions: np.ndarray, numbers: np.ndarray, slab: Atoms
    ) -> np.ndarray | None:
        """Analytical outward normal lift clearing slab blmin without +x bias."""
        if not self.blmin or len(slab) == 0:
            return None
        lifted = lift_positions_clear_of_slab(
            positions,
            numbers,
            slab,
            self.blmin,
            surface_normal_axis=self.surface_normal_axis,
        )
        if np.allclose(lifted, positions, rtol=0.0, atol=1e-12):
            return None
        return lifted

    def _twist_angles(self) -> list[float]:
        """Descending twist magnitudes; smaller angles recover when large ones clash."""
        angles = [float(np.pi), 2.0, 1.0, 0.5, 0.2]
        limit = max(1, min(len(angles), int(self.max_inner_attempts)))
        return angles[:limit]

    def _twist_cap(
        self,
        positions: np.ndarray,
        numbers: np.ndarray,
        normal: np.ndarray,
        cap: np.ndarray,
        pivot: np.ndarray,
        angle: float,
    ) -> np.ndarray:
        """Rotate the cap by ``angle`` and lift it clear of blmin along ``normal``."""
        angle = float(angle)
        axis = np.asarray(normal, dtype=float)
        axis /= np.linalg.norm(axis)
        cap = np.asarray(cap, dtype=int)
        rotated = (positions[cap] - pivot) @ rotation_matrix_axis_angle(
            axis, angle
        ).T + pivot
        newpos = positions.copy()
        newpos[cap] = rotated
        stationary = np.setdiff1d(np.arange(len(positions)), cap, assume_unique=False)
        if stationary.size == 0:
            return newpos
        diff = rotated[:, None, :] - positions[stationary][None, :, :]
        axial = diff @ axis
        plane = np.linalg.norm(diff - axial[..., None] * axis, axis=2)
        required = _blmin_matrix(numbers[cap], self.blmin, numbers[stationary])
        missing = np.sqrt(np.maximum(required * required - plane * plane, 0.0))
        need = np.where(plane < required, np.maximum(0.0, missing - axial), 0.0)
        newpos[cap] = rotated + float(need.max()) * axis
        return newpos

    def _twist_mobile(self, slab: Atoms, mobile: Atoms) -> Atoms | None:
        """Rotate a few outer atoms or tag groups about the nearest core atom."""
        if len(mobile) < 3:
            return None
        work = mobile.copy()
        work.set_constraint()
        if self.use_tags:
            gather_atoms_by_tag(
                work,
                skip_tag=periodic_sheet_tag_to_skip(self.system_type),
            )
        if bool(np.any(work.pbc)) and not self._policy.slab_is_search_target:
            unwrap_mobile_cluster_pbc(work)
        positions = work.get_positions()
        numbers = work.get_atomic_numbers()
        orig_tags = work.get_tags()

        unique_tags = _filter_unique_tags(np.unique(orig_tags), self.target_tags)
        if unique_tags is None:
            return None
        eligible_mask = np.isin(orig_tags, unique_tags)
        eligible_indices = np.flatnonzero(eligible_mask)
        if len(eligible_indices) < 3:
            return None

        if self.use_tags:
            if self.split_core_tag:
                units = []
                seen_moieties: set[int] = set()
                for idx in eligible_indices:
                    t_val = int(orig_tags[int(idx)])
                    if t_val == 0:
                        units.append(np.array([int(idx)], dtype=int))
                    elif t_val not in seen_moieties:
                        seen_moieties.add(t_val)
                        units.append(np.flatnonzero(orig_tags == t_val))
            else:
                units = [np.flatnonzero(orig_tags == tag) for tag in unique_tags]
            if len(units) < 2:
                return None
            n_cap_units = min(max(1, len(units) // 2), 4, len(units) - 1)
        else:
            units = [np.array([int(idx)], dtype=int) for idx in eligible_indices]
            n_cap_units = min(4, len(units) - 2)
            if n_cap_units < 2:
                n_cap_units = min(2, len(units) - 1)

        unit_centers = np.asarray(
            [np.mean(positions[unit], axis=0) for unit in units], dtype=float
        )
        center = np.mean(positions[eligible_indices], axis=0)
        angles = self._twist_angles()
        n_normals = max(1, min(4, int(self.max_inner_attempts) // len(angles)))
        normals = _geometry_candidate_directions(
            unit_centers, center, slab, self.rng, n_normals
        )
        accept_kwargs = _accept_connected_kwargs(self, slab)
        self.last_attempt_count = 0
        best_slab: tuple[float, np.ndarray] | None = None
        all_indices = np.arange(len(positions), dtype=int)
        for normal in normals:
            signed = np.dot(unit_centers - center, normal)
            if float(np.ptp(signed)) <= 1e-6:
                continue
            order = np.argsort(signed)
            cap = np.concatenate([units[int(u)] for u in order[-n_cap_units:]])
            core = np.setdiff1d(all_indices, cap, assume_unique=False)
            if core.size == 0:
                continue
            delta = positions[core][:, None, :] - positions[cap][None, :, :]
            distances = np.linalg.norm(delta, axis=2)
            core_index, _cap_index = np.unravel_index(
                int(np.argmin(distances)), distances.shape
            )
            pivot = positions[int(core[int(core_index)])]
            for angle in angles:
                newpos = self._twist_cap(
                    positions, numbers, normal, cap, pivot, angle=angle
                )
                self.last_attempt_count += 1
                trial = self._place_trial(work, newpos, slab)
                status = _classify_connected_candidate(work, trial, **accept_kwargs)
                if status == "accepted":
                    return slab + trial
                if status != "slab_clash" or not self._policy.uses_surface:
                    continue
                score = _mutation_steric_score(
                    trial.get_positions(), numbers, slab, self.blmin
                )
                if best_slab is None or score < best_slab[0]:
                    best_slab = (score, trial.get_positions().copy())

        if best_slab is None:
            return None
        shifted = self._lift_clear_of_slab(best_slab[1], numbers, slab)
        if shifted is None:
            return None
        self.last_attempt_count += 1
        trial = work.copy()
        trial.set_constraint()
        trial.set_positions(shifted, apply_constraint=False)
        accepted = _accept_connected_candidate(work, trial, **accept_kwargs)
        if accepted is not None:
            return slab + accepted
        return None

    def mutate_twist(self, atoms: Atoms) -> Atoms | None:
        """Twist the mobile cluster even when multi-atom tags are present."""
        slab, mobile, count = split_slab_and_mobile(atoms, self.n_top)
        if count == 0:
            return None
        return self._twist_mobile(slab, mobile)

    def mutate(self, atoms: Atoms) -> Atoms | None:
        """Does the actual mutation."""
        slab, top, n_mobile = split_slab_and_mobile(atoms, self.n_top)
        if n_mobile == 0:
            return None

        mutant = top.copy()
        mutant.set_constraint()
        gather_atoms_by_tag(
            mutant,
            skip_tag=periodic_sheet_tag_to_skip(self.system_type),
        )
        if bool(np.any(mutant.pbc)) and not self._policy.slab_is_search_target:
            unwrap_mobile_cluster_pbc(mutant)
        pos = mutant.get_positions()
        tags = mutant.get_tags()
        numbers = mutant.get_atomic_numbers()

        unique_tags = _filter_unique_tags(np.unique(tags), self.target_tags)
        if unique_tags is None:
            return None

        eligible_tags = self.tags if self.tags is not None else unique_tags
        # Filter eligible_tags to only include tags we're targeting
        eligible_tags = [t for t in eligible_tags if t in unique_tags]

        indices = {}
        for tag in eligible_tags:
            hits = np.where(tags == tag)[0]
            if len(hits) > 1:
                indices[tag] = hits

        if len(slab) == 0:
            # Without a slab, rotating a group that spans the whole mobile region
            # is a rigid-body move of the entire (re-centred) cluster. Untagged
            # clusters have one such group, so twist a subset instead.
            indices = {
                tag: hits for tag, hits in indices.items() if len(hits) < n_mobile
            }

        if not indices:
            if self.tags is not None:
                return None
            if self.target_tags is not None and not (
                self.split_core_tag and 0 in {int(t) for t in self.target_tags}
            ):
                return None
            return self._twist_mobile(slab, top)

        n_rot = int(np.ceil(len(indices) * self.fraction))
        if n_rot <= 0:
            return None
        chosen_tags = self.rng.choice(
            list(indices.keys()),
            size=min(n_rot, len(indices)),
            replace=False,
        )

        configs = self._rotation_configs(chosen_tags, indices, pos)
        if not configs:
            return None

        slab_pos = slab.get_positions() if len(slab) > 0 else None
        use_mic_rot = bool(self._policy.uses_surface) and bool(np.any(mutant.pbc))
        ranked = []
        for config in configs:
            newpos = self._apply_rotation_config(
                pos,
                indices,
                config,
                slab_positions=slab_pos,
                cell=mutant.get_cell(),
                pbc=mutant.get_pbc(),
                use_mic=use_mic_rot,
            )
            score = _mutation_steric_score(newpos, numbers, slab, self.blmin)
            ranked.append((score, newpos))

        ranked.sort(key=lambda item: item[0])
        self.last_attempt_count = 0
        accept_kwargs = _accept_connected_kwargs(self, slab)
        best_slab: tuple[float, np.ndarray] | None = None
        for score, newpos in ranked:
            self.last_attempt_count += 1
            if self._policy.uses_surface:
                newpos = _reanchor_positions_to_slab(
                    pos, newpos, slab, self.surface_normal_axis
                )
            mutant.set_positions(newpos, apply_constraint=False)
            if not self._policy.uses_surface:
                mutant.center()

            status = _classify_connected_candidate(top, mutant, **accept_kwargs)
            if status == "accepted":
                return slab + mutant
            if (
                status == "slab_clash"
                and self._policy.uses_surface
                and (best_slab is None or score < best_slab[0])
            ):
                best_slab = (score, mutant.get_positions().copy())

        if best_slab is None:
            return None
        shifted = self._lift_clear_of_slab(best_slab[1], numbers, slab)
        if shifted is None:
            return None
        self.last_attempt_count += 1
        mutant.set_positions(shifted, apply_constraint=False)
        accepted = _accept_connected_candidate(top, mutant, **accept_kwargs)
        if accepted is not None:
            return slab + accepted
        return None
