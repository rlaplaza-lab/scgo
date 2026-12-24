"""Implementation of the cut-and-splice pairing operator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scgo.exceptions import (
    SCGOValidationError,
)

import numpy as np
from ase import Atoms
from ase_ga.offspring_creator import OffspringCreator
from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    build_same_moiety_mask,
    mobile_self_clash_arrays,
    mobile_too_close_tagged,
)
from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
    unwrap_mobile_cluster_pbc,
)
from scgo.ase_ga_patches.mutations._common import (
    DEFAULT_LOCAL_RELIEF_MAX_STEPS,
    DEFAULT_PROJECTION_MARGIN,
    _get_cached_slab_clash_checker,
    _pca_sorted_eigenvectors,
    is_blmin_projectable,
    project_steric_and_connectivity,
)
from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types import SystemType, uses_surface
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    find_mic_fast,
    random_unit_vector as _random_unit_vector,
    rotation_matrix_axis_angle,
)
from scgo.utils.helpers import get_composition_counts
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng


def assert_offspring_integrity(child: Atoms, parent: Atoms) -> None:
    """Post-crossover guard: offspring must keep parent atom count and stoichiometry.

    Catches bugs where cut-and-splice drops or duplicates atoms (e.g. the slab
    prepend, the mobile-slice selection, or the symbol-ordering reconstruction).
    """
    if len(child) != len(parent):
        raise SCGOValidationError(
            f"{parent.info.get('key', 'CutAndSplicePairing')} produced "
            f"{len(child)} atoms; expected {len(parent)} "
            f"(slab + n_top)."
        )
    child_counts = get_composition_counts(child.get_chemical_symbols())
    parent_counts = get_composition_counts(parent.get_chemical_symbols())
    if child_counts != parent_counts:
        raise SCGOValidationError(
            f"CutAndSplicePairing changed stoichiometry: "
            f"{dict(child_counts)} vs {dict(parent_counts)}."
        )


def _principal_axes(positions):
    """Orthonormal axes, largest variance first, with a positive determinant."""
    centered = np.asarray(positions, dtype=float)
    centered = centered - centered.mean(axis=0)
    try:
        _values, vectors = np.linalg.eigh(centered.T @ centered)
    except np.linalg.LinAlgError:
        return np.eye(centered.shape[1], dtype=float)
    axes = vectors[:, np.argsort(_values)[::-1]]
    if float(np.linalg.det(axes)) < 0.0:
        axes = axes.copy()
        axes[:, -1] *= -1.0
    return axes


def _proper_axis_signs(dimension):
    """Sign patterns that keep a right-handed axis frame."""
    if dimension == 2:
        return (np.ones(2), np.array([-1.0, -1.0]))
    return (
        np.ones(3),
        np.array([-1.0, -1.0, 1.0]),
        np.array([-1.0, 1.0, -1.0]),
        np.array([1.0, -1.0, -1.0]),
    )


def _max_feasible_both_parent_atoms(group_sizes: list[int]) -> int:
    """Best min(parent0, parent1) atom count over bipartitions of ``group_sizes``."""
    if not group_sizes:
        return 0
    total = sum(group_sizes)
    achievable = {0}
    for size in group_sizes:
        achievable |= {prev + size for prev in achievable}
    return max(min(s, total - s) for s in achievable)


@dataclass
class _PreparedCutParents:
    """Per-pass precomputed group centroids, scaled coords, and stoichiometry for fast cuts."""

    a1: Atoms
    a2: Atoms
    cell: np.ndarray
    spos1: np.ndarray
    spos2: np.ndarray
    orig_tags: np.ndarray
    numbers: np.ndarray
    pbc: np.ndarray
    fixed_groups: list[np.ndarray]
    target_groups: list[tuple[tuple[str, bool], np.ndarray, int]]
    centers1: np.ndarray
    centers2: np.ndarray
    scops1: np.ndarray
    scops2: np.ndarray
    weights: np.ndarray
    sym_to_group_indices: dict[tuple[str, bool], list[int]]
    nmin: int
    rel_vecs1: dict[int, np.ndarray]
    rel_vecs2: dict[int, np.ndarray]
    req_matrix: np.ndarray | None = None
    same_moiety_mask: np.ndarray | None = None


class CutAndSplicePairing(OffspringCreator):
    """The Cut and Splice operator by Deaven and Ho.

    Creates offspring from two parent structures using
    a randomly generated cutting plane.

    The parents may have different unit cells, in which
    case the offspring unit cell will be a random combination
    of the parent cells.

    The basic implementation (for fixed unit cells) is
    described in:

    :doi:`L.B. Vilhelmsen and B. Hammer, PRL, 108, 126101 (2012)
    <10.1103/PhysRevLett.108.126101>`

    The extension to variable unit cells is similar to:

    * :doi:`Glass, Oganov, Hansen, Comp. Phys. Comm. 175 (2006) 713-720
      <10.1016/j.cpc.2006.07.020>`

    * :doi:`Lonie, Zurek, Comp. Phys. Comm. 182 (2011) 372-387
      <10.1016/j.cpc.2010.07.048>`

    The operator can furthermore preserve molecular identity
    if desired (see the *use_tags* kwarg). Atoms with the same
    tag are then one cut unit (internal geometry unchanged), unless
    *split_core_tag* is set: core tag 0 is cut per atom while tags
    ``>= 1`` stay rigid moieties.

    If use_tags is enabled, the operator will also conserve the
    number of molecules of each kind (in addition to conserving
    the overall stoichiometry). Currently, molecules are considered
    to be of the same kind if their chemical symbol strings are
    identical. In rare cases where this may not be sufficient
    (i.e. when desiring to keep the same ratio of isomers), the
    different isomers can be differentiated by giving them different
    elemental orderings (e.g. 'XY2' and 'Y2X').

    Parameters
    ----------
    slab: Atoms object
        Specifies the cell vectors and periodic boundary conditions
        to be applied to the randomly generated structures.
        Any included atoms (e.g. representing an underlying slab)
        are copied to these new structures.

    n_top: int
        The number of atoms to optimize

    blmin: dict
        Dictionary with minimal interatomic distances.
        Note: when preserving molecular identity (see use_tags),
        the blmin dict will (naturally) only be applied
        to intermolecular distances (not the intramolecular
        ones).

    minfrac: float between 0 and 1, or None (default)
        Minimal fraction of atoms a parent must contribute
        to the child. If None, each parent must contribute
        at least one atom.

    use_tags: bool
        Whether to use the atomic tags to preserve
        molecular identity.

    split_core_tag: bool (default False)
        Cut core tag 0 per atom; keep adsorbate tags (>=1) as rigid moieties.

    test_dist_to_slab: bool (default True)
        Whether to make sure that the distances between
        the atoms and the slab satisfy the blmin.

    rng: Random number generator
        Must be an instance of ``np.random.Generator`` or ``None``.

    """

    def __init__(
        self,
        slab: Atoms,
        n_top: int,
        blmin: Any,
        minfrac: float | None = None,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        system_type: SystemType = "gas_cluster",
        max_pairing_attempts: int | None = None,
        prefer_unbalanced: bool = False,
        surface_normal_axis: int = 2,
        split_core_tag: bool = False,
    ) -> None:
        rng = _ensure_rng(rng)
        OffspringCreator.__init__(self, verbose, rng=rng)
        self.slab = slab
        self.n_top = n_top
        self.blmin = blmin
        self.minfrac = minfrac
        self.test_dist_to_slab = test_dist_to_slab
        self.use_tags = use_tags
        self.target_tags = target_tags
        self.split_core_tag = split_core_tag
        self.last_attempt_count = 0
        if len(self.slab) > 0 and not uses_surface(system_type):
            raise SCGOValidationError(
                "CutAndSplicePairing received slab atoms with non-surface "
                f"system_type={system_type!r}. Set system_type to a surface_* type."
            )
        self.system_type = system_type
        # Fixed-cell retries walk a short chain: shape-aligned cuts, then
        # jitter, then a new relative orientation (default 3 passes).
        self.max_pairing_attempts = max(
            1, int(3 if max_pairing_attempts is None else max_pairing_attempts)
        )
        self.prefer_unbalanced = bool(prefer_unbalanced)
        self.surface_normal_axis = int(surface_normal_axis)

        self.descriptor = "CutAndSplicePairing"
        self.min_inputs = 2

        # Pre-build the cached slab clash checker so slab positions and PBC
        # images are expanded only once per pairing operator instance.
        # The checker is rebuilt if test_dist_to_slab is False or slab is empty.
        if self.test_dist_to_slab and len(self.slab) > 0:
            self._slab_clash_checker: SlabClashChecker | None = (
                _get_cached_slab_clash_checker(slab, blmin)
            )
        else:
            self._slab_clash_checker = None

    def _cut_unit_index_groups(
        self, tags: np.ndarray, tag_value: int
    ) -> list[np.ndarray]:
        """Per-atom units for split core tag 0; otherwise one rigid group."""
        indices = np.where(tags == tag_value)[0]
        if self.split_core_tag and int(tag_value) == 0:
            return [indices[i : i + 1] for i in range(len(indices))]
        return [indices]

    def _group_centers_and_weights(self, atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
        orig_tags = atoms.get_tags()
        group_tags = orig_tags if self.use_tags else np.arange(len(atoms))
        target_tags_set = None if self.target_tags is None else set(self.target_tags)
        centers = []
        weights = []
        for tag in np.unique(group_tags):
            for indices in self._cut_unit_index_groups(group_tags, int(tag)):
                if (
                    target_tags_set is not None
                    and int(orig_tags[indices[0]]) not in target_tags_set
                ):
                    continue
                centers.append(np.mean(atoms.positions[indices], axis=0))
                weights.append(len(indices))
        return np.asarray(centers, dtype=float), np.asarray(weights, dtype=int)

    def _candidate_cut_normals(
        self,
        a1: Atoms,
        a2: Atoms,
        *,
        centers_a1: np.ndarray | None = None,
        centers_a2: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        if self.target_tags is not None:
            if centers_a1 is None or centers_a2 is None:
                centers_a1, _ = self._group_centers_and_weights(a1)
                centers_a2, _ = self._group_centers_and_weights(a2)
            if (
                centers_a1.ndim == 2
                and len(centers_a1) > 0
                and centers_a2.shape == centers_a1.shape
            ):
                pts1, pts2 = centers_a1, centers_a2
            else:
                pts1, pts2 = a1.get_positions(), a2.get_positions()
        else:
            pts1, pts2 = a1.get_positions(), a2.get_positions()

        combined = np.vstack([pts1, pts2])
        centered = combined - np.mean(combined, axis=0)
        candidates: list[np.ndarray] = []

        _append_unique_unit_vector(
            candidates,
            np.mean(pts2, axis=0) - np.mean(pts1, axis=0),
        )

        if len(centered) > 1:
            axes = _pca_sorted_eigenvectors(centered, descending=True)
            for axis in axes:
                _append_unique_unit_vector(candidates, axis)
            if len(axes) >= 2:
                _append_unique_unit_vector(candidates, axes[0] + axes[-1])

        parent_delta = pts2 - pts1
        if len(parent_delta) > 0:
            _append_unique_unit_vector(
                candidates,
                parent_delta[int(np.argmax(np.linalg.norm(parent_delta, axis=1)))],
            )

        if len(candidates) < 6:
            for basis_axis in (
                _random_unit_vector(self.rng),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            ):
                if len(candidates) >= 6:
                    break
                vec = basis_axis.copy()
                if candidates:
                    orth = vec - float(np.dot(vec, candidates[0])) * candidates[0]
                    if float(np.linalg.norm(orth)) > 1e-6:
                        _append_unique_unit_vector(candidates, orth)
                if len(candidates) < 6:
                    _append_unique_unit_vector(candidates, vec)

        return candidates[:6]

    def _estimate_cut_balance(
        self,
        centers_a1: np.ndarray,
        centers_a2: np.ndarray,
        weights: np.ndarray,
        cut_point_cart: np.ndarray,
        cut_normal_cart: np.ndarray,
    ) -> tuple[int, float]:
        distances_a1 = np.dot(centers_a1 - cut_point_cart, cut_normal_cart)
        distances_a2 = np.dot(centers_a2 - cut_point_cart, cut_normal_cart)

        count1 = int(np.sum(weights[distances_a1 > 0.0]))
        count2 = int(np.sum(weights[distances_a2 < 0.0]))
        total_weight = int(np.sum(weights))
        nmin = (
            1
            if self.minfrac is None
            else max(1, int(np.ceil(self.minfrac * total_weight)))
        )
        target = 0.5 * total_weight
        balance = abs(count1 - target) + abs(count2 - target)
        deficit = max(0, nmin - count1) + max(0, nmin - count2)
        if self.prefer_unbalanced:
            return (deficit, -balance)
        return (deficit, balance)

    def _break_score_ties(self, configs: list[Any]) -> list[Any]:
        """Shuffle equal scores. A legal cut still stays ahead of an illegal one."""
        if len(configs) < 2:
            return configs
        grouped = []
        current = [configs[0]]
        for item in configs[1:]:
            if item[0] == current[0][0]:
                current.append(item)
            else:
                grouped.append(current)
                current = [item]
        grouped.append(current)
        ordered = []
        for group in grouped:
            if len(group) == 1:
                ordered.extend(group)
                continue
            order = np.arange(len(group))
            self.rng.shuffle(order)
            ordered.extend(group[int(index)] for index in order)
        return ordered

    def _candidate_cut_configurations(
        self,
        a1: Atoms,
        a2: Atoms,
        cell: Any,
        *,
        prepared: _PreparedCutParents | None = None,
    ) -> list[Any]:
        if prepared is not None:
            centers_a1 = prepared.centers1
            centers_a2 = prepared.centers2
            weights = prepared.weights
        else:
            centers_a1, weights = self._group_centers_and_weights(a1)
            centers_a2, _ = self._group_centers_and_weights(a2)
        if (
            centers_a1.ndim != 2
            or len(centers_a1) == 0
            or centers_a2.shape != centers_a1.shape
        ):
            return []
        if self.target_tags is not None:
            base_cut_point = 0.5 * (
                np.mean(centers_a1, axis=0) + np.mean(centers_a2, axis=0)
            )
        else:
            base_cut_point = 0.5 * (
                np.mean(a1.get_positions(), axis=0)
                + np.mean(a2.get_positions(), axis=0)
            )
        cell_array = np.asarray(cell, dtype=float)
        try:
            cell_inv_T = np.linalg.inv(cell_array.T)
        except np.linalg.LinAlgError:
            return []

        total_weight = int(np.sum(weights))
        nmin = (
            1
            if self.minfrac is None
            else max(1, int(np.ceil(self.minfrac * total_weight)))
        )
        target = 0.5 * total_weight
        rel_a1 = centers_a1 - base_cut_point
        rel_a2 = centers_a2 - base_cut_point
        cut_candidates = []

        for cut_normal_cart in self._candidate_cut_normals(
            a1, a2, centers_a1=centers_a1, centers_a2=centers_a2
        ):
            proj1 = rel_a1 @ cut_normal_cart
            proj2 = rel_a2 @ cut_normal_cart
            projections = np.concatenate([proj1, proj2])
            shifts = [0.0]
            if len(projections) > 1:
                proj_sorted = np.sort(projections)
                gaps = proj_sorted[1:] - proj_sorted[:-1]
                midpoints = proj_sorted[:-1] + gaps / 2.0

                # Use the midpoints of the 3 largest gaps
                largest_gap_indices = np.argsort(gaps)[-3:]
                shifts.extend([float(midpoints[idx]) for idx in largest_gap_indices])

                # Still include the median as a robust central fallback
                shifts.append(float(np.median(projections)))
            elif len(projections) == 1:
                shifts.append(float(projections[0]))

            cut_normal = cell_inv_T @ cut_normal_cart
            shifts_arr = np.asarray(shifts, dtype=float)
            cut_points_cart = (
                base_cut_point[None, :] + shifts_arr[:, None] * cut_normal_cart[None, :]
            )
            cut_points_scaled = cut_points_cart @ cell_inv_T.T
            # Vectorized cut-balance evaluation reusing proj1/proj2 (distances = proj - shift).
            counts1 = (proj1[None, :] > shifts_arr[:, None]) @ weights
            counts2 = (proj2[None, :] < shifts_arr[:, None]) @ weights
            for s_idx in range(len(shifts_arr)):
                c1 = int(counts1[s_idx])
                c2 = int(counts2[s_idx])
                balance = abs(c1 - target) + abs(c2 - target)
                deficit = max(0, nmin - c1) + max(0, nmin - c2)
                score = (
                    (deficit, -balance)
                    if self.prefer_unbalanced
                    else (deficit, balance)
                )
                cut_candidates.append(
                    (score, cut_points_scaled[s_idx : s_idx + 1], cut_normal)
                )

        cut_candidates.sort(key=lambda item: item[0])
        return self._break_score_ties(cut_candidates[:12])

    def _jittered_cut_configurations(
        self,
        configs: list[Any],
        a1: Atoms,
        a2: Atoms,
        cell: Any,
        *,
        prepared: _PreparedCutParents | None = None,
    ) -> list[Any]:
        """Randomly offset cached cut points along their normals and re-rank.

        Each cut point is displaced along its own normal by an offset drawn
        uniformly from ±25 % of the parent group-center span projected onto
        that normal. The displaced candidates are re-scored with
        :meth:`_estimate_cut_balance` so the ranked-first-walk order is
        preserved. Configs with degenerate normals pass through unchanged.
        """
        if prepared is not None:
            centers_a1 = prepared.centers1
            centers_a2 = prepared.centers2
            weights = prepared.weights
        else:
            centers_a1, weights = self._group_centers_and_weights(a1)
            centers_a2, _ = self._group_centers_and_weights(a2)
        if (
            centers_a1.ndim != 2
            or len(centers_a1) == 0
            or centers_a2.shape != centers_a1.shape
        ):
            return []
        cell_array = np.asarray(cell, dtype=float)
        try:
            cell_inv_T = np.linalg.inv(cell_array.T)
        except np.linalg.LinAlgError:
            return []
        jittered = []
        for score, cut_point, cut_normal in configs:
            cut_normal_cart = np.asarray(cut_normal, dtype=float) @ cell_array
            norm = float(np.linalg.norm(cut_normal_cart))
            if not np.isfinite(norm) or norm <= 1e-12:
                jittered.append((score, cut_point, cut_normal))
                continue
            unit = cut_normal_cart / norm
            projections = np.concatenate(
                [
                    np.dot(centers_a1, unit),
                    np.dot(centers_a2, unit),
                ]
            )
            span = float(np.max(projections) - np.min(projections))
            offset = self.rng.uniform(-0.25 * span, 0.25 * span)
            cut_point_cart = (
                np.dot(np.asarray(cut_point, dtype=float), cell_array)[0]
                + offset * unit
            )
            new_cut_point = (cell_inv_T @ cut_point_cart)[np.newaxis, :]
            new_score = self._estimate_cut_balance(
                centers_a1,
                centers_a2,
                weights,
                cut_point_cart,
                unit,
            )
            jittered.append((new_score, new_cut_point, cut_normal))

        jittered.sort(key=lambda item: item[0])
        return self._break_score_ties(jittered)

    def _align_moving_to_reference(self, reference: Atoms, moving: Atoms) -> None:
        """Align the moving parent's principal-axis frame to the reference.

        Principal axes define the candidate rotations; among the right-handed
        sign patterns, the orientation with the smallest coordinate residual
        wins. On a surface the turn stays in the slab plane and the height is
        left alone.
        """
        reference_positions = np.asarray(reference.get_positions(), dtype=float)
        moving_positions = np.asarray(moving.get_positions(), dtype=float)
        if len(reference_positions) < 2 or len(reference_positions) != len(
            moving_positions
        ):
            return
        reference_center = reference_positions.mean(axis=0)
        moving_center = moving_positions.mean(axis=0)
        centered_reference = reference_positions - reference_center
        centered_moving = moving_positions - moving_center
        plane = None
        if uses_surface(self.system_type):
            plane = [i for i in range(3) if i != self.surface_normal_axis]
        reference_frame = (
            centered_reference if plane is None else centered_reference[:, plane]
        )
        moving_frame = centered_moving if plane is None else centered_moving[:, plane]
        reference_axes = _principal_axes(reference_frame)
        moving_axes = _principal_axes(moving_frame)
        best_error = None
        best_aligned = None
        for signs in _proper_axis_signs(reference_axes.shape[1]):
            minor = reference_axes @ np.diag(signs) @ moving_axes.T
            if plane is None:
                rotation = minor
            else:
                rotation = np.eye(3)
                rotation[np.ix_(plane, plane)] = minor
            aligned = centered_moving @ rotation.T
            residual = aligned if plane is None else aligned[:, plane]
            target = (
                centered_reference if plane is None else centered_reference[:, plane]
            )
            error = float(np.linalg.norm(residual - target))
            if best_error is None or error < best_error:
                best_error = error
                best_aligned = aligned
        if best_aligned is None:
            return
        if plane is None:
            moving.set_positions(best_aligned + reference_center)
            return
        placed = best_aligned + moving_center
        shift = reference_center - placed.mean(axis=0)
        shift[self.surface_normal_axis] = 0.0
        moving.set_positions(placed + shift)

    def _random_relative_rotation(self, moving: Atoms) -> None:
        """One large relative orientation. Surfaces rotate about the slab normal."""
        positions = np.asarray(moving.get_positions(), dtype=float)
        if len(positions) < 2:
            return
        center = positions.mean(axis=0)
        if uses_surface(self.system_type):
            axis = np.zeros(3)
            axis[int(self.surface_normal_axis)] = 1.0
        else:
            axis = _random_unit_vector(self.rng)
        angle = float(self.rng.uniform(0.5, np.pi))
        rotation = rotation_matrix_axis_angle(axis, angle)
        moving.set_positions((positions - center) @ rotation.T + center)

    def get_new_individual(self, parents: Any) -> tuple[Atoms | None, str]:
        """The method called by the user that
        returns the paired structure.
        """
        f, m = parents

        indi = self.cross(f, m)
        desc = f"pairing: {f.info.get('confid')} {m.info.get('confid')}"
        # It is ok for an operator to return None
        # It means that it could not make a legal offspring
        # within a reasonable amount of time
        if indi is None:
            return indi, desc
        indi = self.initialize_individual(f, indi)
        indi.info["data"]["parents"] = [f.info.get("confid"), m.info.get("confid")]

        return self.finalize_individual(indi), desc

    def _reset_and_unwrap_parent(self, target: Atoms, source: Atoms) -> None:
        pos = source.get_positions().copy()
        if not self.use_tags and not uses_surface(self.system_type):
            if len(pos) > 0:
                cell_mid = 0.5 * np.sum(target.cell.array, axis=0)
                pos += cell_mid - 0.5 * (pos.min(axis=0) + pos.max(axis=0))
            target.set_positions(pos, apply_constraint=False)
            return
        target.set_positions(pos, apply_constraint=False)
        skip_tag = periodic_sheet_tag_to_skip(self.system_type)
        if self.use_tags:
            gather_atoms_by_tag(target, skip_tag=skip_tag)
            if (
                uses_surface(self.system_type)
                and skip_tag is None
                and bool(np.any(target.get_pbc()))
            ):
                unwrap_mobile_cluster_pbc(target)
        elif skip_tag is None and bool(np.any(target.get_pbc())):
            unwrap_mobile_cluster_pbc(target)

    def _positions_clash(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
        pbc: np.ndarray,
        cell_arr: np.ndarray,
        *,
        req_matrix: np.ndarray | None = None,
        skip_mask: np.ndarray | None = None,
        tags: np.ndarray | None = None,
    ) -> bool:
        if mobile_self_clash_arrays(
            numbers,
            positions,
            pbc,
            cell_arr,
            self.blmin,
            req_matrix=req_matrix,
            skip_mask=skip_mask if self.use_tags else None,
            tags=tags if self.use_tags else None,
            split_tag_zero=self.split_core_tag if self.use_tags else True,
        ):
            return True
        return bool(
            self._slab_clash_checker is not None
            and self._slab_clash_checker.is_too_close(numbers, positions)
        )

    def _child_clashes(
        self, cand_atoms: Atoms, *, already_gathered: bool = True
    ) -> bool:
        if (
            self.use_tags
            and not already_gathered
            and bool(np.any(cand_atoms.get_pbc()))
        ):
            if mobile_too_close_tagged(
                cand_atoms,
                self.blmin,
                system_type=self.system_type,
                split_tag_zero=self.split_core_tag,
                already_gathered=False,
            ):
                return True
            return bool(
                self._slab_clash_checker is not None
                and self._slab_clash_checker.is_too_close(
                    cand_atoms.get_atomic_numbers(), cand_atoms.get_positions()
                )
            )
        tags = np.asarray(cand_atoms.get_tags(), dtype=int) if self.use_tags else None
        skip_mask = (
            build_same_moiety_mask(tags, split_tag_zero=self.split_core_tag)
            if tags is not None
            else None
        )
        return self._positions_clash(
            cand_atoms.get_atomic_numbers(),
            cand_atoms.get_positions(),
            cand_atoms.get_pbc(),
            np.asarray(cand_atoms.get_cell(), dtype=float),
            skip_mask=skip_mask,
            tags=tags,
        )

    def _finalize_child(
        self, cand_atoms: Atoms, parent_full: Atoms, newcell: np.ndarray
    ) -> Atoms:
        out_child = self.slab + cand_atoms
        assert_offspring_integrity(out_child, parent_full)
        out_child.set_cell(newcell, scale_atoms=False)
        out_child.set_pbc(parent_full.get_pbc())
        if not uses_surface(self.system_type):
            out_child.center()
        return out_child

    def _try_seam_projection(
        self,
        fallback_child: Atoms,
        parent_full: Atoms,
        newcell: np.ndarray,
        *,
        use_mic_seam: bool,
    ) -> Atoms | None:
        child_tags = fallback_child.get_tags()
        movable_mask = (
            None
            if self.target_tags is None
            else np.isin(child_tags, list(self.target_tags))
        )
        repaired_pos = project_steric_and_connectivity(
            fallback_child.get_positions(),
            fallback_child.get_atomic_numbers(),
            self.blmin,
            cell=fallback_child.get_cell(),
            pbc=fallback_child.get_pbc(),
            tags=child_tags,
            use_tags=self.use_tags,
            split_tag_zero=self.split_core_tag,
            movable_mask=movable_mask,
            slab=self.slab if self.test_dist_to_slab and len(self.slab) > 0 else None,
            test_dist_to_slab=self.test_dist_to_slab,
            use_mic=use_mic_seam,
            check_connectivity=False,
            surface_normal_axis=self.surface_normal_axis,
            max_steps=DEFAULT_LOCAL_RELIEF_MAX_STEPS,
            margin=DEFAULT_PROJECTION_MARGIN,
            rng=self.rng,
        )
        fallback_child.set_positions(repaired_pos, apply_constraint=False)
        if not self._child_clashes(fallback_child, already_gathered=True):
            return self._finalize_child(fallback_child, parent_full, newcell)
        return None

    def cross(self, a1: Atoms, a2: Atoms) -> Atoms | None:
        """Crosses the two atoms objects and returns one"""
        parent_full = a1
        if len(a1) != len(self.slab) + self.n_top:
            raise SCGOValidationError("Wrong size of structure to optimize")
        if len(a1) != len(a2):
            raise SCGOValidationError("The two structures do not have the same length")

        N = self.n_top
        a1 = a1[len(a1) - N : len(a1)]
        a2 = a2[len(a2) - N : len(a2)]

        if not np.array_equal(a1.numbers, a2.numbers):
            raise SCGOValidationError(
                "Trying to pair two structures with different stoichiometry"
            )
        if self.use_tags and not np.array_equal(a1.get_tags(), a2.get_tags()):
            raise SCGOValidationError(
                "Trying to pair two structures with different tags"
            )

        newcell = self.generate_unit_cell(a1.get_cell(), a2.get_cell())

        a1_copy, a2_copy = a1.copy(), a2.copy()
        a1_copy.set_constraint()
        a2_copy.set_constraint()
        self.last_attempt_count = 0

        preserve_periodic_sheet = (
            periodic_sheet_tag_to_skip(self.system_type) is not None
        )
        can_project_seam = (not preserve_periodic_sheet) and is_blmin_projectable(
            a1_copy.get_atomic_numbers(),
            self.blmin,
            slab_numbers=self.slab.get_atomic_numbers()
            if self.test_dist_to_slab and len(self.slab) > 0
            else None,
        )
        use_mic_seam = uses_surface(self.system_type) and bool(
            np.any(parent_full.get_pbc())
        )
        newcell_arr = np.asarray(newcell, dtype=float)
        use_fast_eval = (
            type(self)._get_pairing is CutAndSplicePairing._get_pairing
            and "_get_pairing" not in self.__dict__
        )
        pass1_pos: tuple[np.ndarray, np.ndarray] | None = None
        pass1_prep: _PreparedCutParents | None = None
        cached_configs: list[Any] = []

        for counter in range(1, self.max_pairing_attempts + 1):
            if counter == 1:
                self._reset_and_unwrap_parent(a1_copy, a1)
                self._reset_and_unwrap_parent(a2_copy, a2)
                if not preserve_periodic_sheet:
                    self._align_moving_to_reference(a1_copy, a2_copy)
                pass1_pos = (
                    a1_copy.get_positions().copy(),
                    a2_copy.get_positions().copy(),
                )
                pass1_prep = self._build_cut_parent_cache(a1_copy, a2_copy)
                prepared = pass1_prep
                cached_configs = (
                    self._candidate_cut_configurations(
                        a1_copy, a2_copy, newcell, prepared=prepared
                    )
                    if prepared is not None
                    else []
                )
                cut_configurations = cached_configs
            elif (
                (counter == 2 or preserve_periodic_sheet)
                and cached_configs
                and pass1_prep is not None
                and pass1_pos is not None
            ):
                a1_copy.set_positions(pass1_pos[0], apply_constraint=False)
                a2_copy.set_positions(pass1_pos[1], apply_constraint=False)
                prepared = pass1_prep
                cut_configurations = self._jittered_cut_configurations(
                    cached_configs, a1_copy, a2_copy, newcell, prepared=prepared
                )
            else:
                if pass1_pos is not None:
                    a1_copy.set_positions(pass1_pos[0], apply_constraint=False)
                    a2_copy.set_positions(pass1_pos[1], apply_constraint=False)
                if not preserve_periodic_sheet:
                    self._random_relative_rotation(a2_copy)
                prepared = self._build_cut_parent_cache(a1_copy, a2_copy)
                cut_configurations = (
                    self._candidate_cut_configurations(
                        a1_copy, a2_copy, newcell, prepared=prepared
                    )
                    if prepared is not None
                    else []
                )
            if prepared is None:
                continue

            fallback_child: Atoms | None = None
            fallback_pos: np.ndarray | None = None
            for _score, cut_p, cut_normal in cut_configurations:
                self.last_attempt_count += 1
                if use_fast_eval:
                    newpos = self._evaluate_cut_positions(
                        prepared, cut_p, cut_normal, newcell_arr
                    )
                    if newpos is None:
                        continue
                    clashes = self._positions_clash(
                        prepared.numbers,
                        newpos,
                        prepared.pbc,
                        newcell_arr,
                        req_matrix=prepared.req_matrix,
                        skip_mask=prepared.same_moiety_mask,
                        tags=prepared.orig_tags,
                    )
                    if not clashes:
                        cand = Atoms(
                            numbers=prepared.numbers,
                            positions=newpos,
                            pbc=prepared.pbc,
                            cell=newcell_arr,
                            tags=prepared.orig_tags,
                        )
                        return self._finalize_child(cand, parent_full, newcell)
                    if can_project_seam and fallback_pos is None:
                        fallback_pos = newpos
                else:
                    pair_child = self._get_pairing(
                        a1_copy, a2_copy, cut_p, cut_normal, newcell
                    )
                    if pair_child is None:
                        continue
                    if not self._child_clashes(pair_child, already_gathered=True):
                        return self._finalize_child(pair_child, parent_full, newcell)
                    if can_project_seam and fallback_child is None:
                        fallback_child = pair_child

            if fallback_pos is not None:
                fallback_child = Atoms(
                    numbers=prepared.numbers,
                    positions=fallback_pos,
                    pbc=prepared.pbc,
                    cell=newcell_arr,
                    tags=prepared.orig_tags,
                )
            if fallback_child is not None:
                repaired = self._try_seam_projection(
                    fallback_child, parent_full, newcell, use_mic_seam=use_mic_seam
                )
                if repaired is not None:
                    return repaired

        return None

    def generate_unit_cell(self, cell1: Any, cell2: Any) -> np.ndarray:
        """Validate and return the shared fixed child unit cell."""
        if not np.allclose(cell1, cell2):
            raise SCGOValidationError("Parent cells are not the same")
        return np.copy(cell1)

    def _build_cut_parent_cache(
        self, a1: Atoms, a2: Atoms
    ) -> _PreparedCutParents | None:
        """Precompute group centroids, scaled positions, and internal MIC vectors once per pass."""
        symbols = a1.get_chemical_symbols()
        orig_tags = np.asarray(a1.get_tags(), dtype=int)
        numbers = a1.get_atomic_numbers()
        pbc = a1.get_pbc()
        cell = np.asarray(a1.get_cell(), dtype=float)
        spos1 = np.asarray(a1.get_scaled_positions(wrap=False), dtype=float)
        spos2 = np.asarray(a2.get_scaled_positions(wrap=False), dtype=float)
        pos1 = a1.positions
        pos2 = a2.positions
        target_tags_set = None if self.target_tags is None else set(self.target_tags)
        skip_tag = periodic_sheet_tag_to_skip(self.system_type)

        target_groups: list[tuple[tuple[str, bool], np.ndarray, int]] = []
        fixed_groups: list[np.ndarray] = []
        rel_vecs1: dict[int, np.ndarray] = {}
        rel_vecs2: dict[int, np.ndarray] = {}
        sym_to_group_indices: dict[tuple[str, bool], list[int]] = {}

        if not self.use_tags:
            # Fast per-atom path: zero np.mean / np.unique calls.
            n_atoms = len(a1)
            target_idx_list: list[int] = []
            for idx in range(n_atoms):
                ot = int(orig_tags[idx])
                if target_tags_set is not None and ot not in target_tags_set:
                    fixed_groups.append(np.array([idx], dtype=int))
                    continue
                g_idx = len(target_groups)
                s_key = (symbols[idx], False)
                target_groups.append((s_key, np.array([idx], dtype=int), ot))
                sym_to_group_indices.setdefault(s_key, []).append(g_idx)
                target_idx_list.append(idx)
            if not target_groups:
                return None
            t_arr = np.asarray(target_idx_list, dtype=int)
            centers1 = np.ascontiguousarray(pos1[t_arr], dtype=float)
            centers2 = np.ascontiguousarray(pos2[t_arr], dtype=float)
            scops1 = np.ascontiguousarray(spos1[t_arr], dtype=float)
            scops2 = np.ascontiguousarray(spos2[t_arr], dtype=float)
            weights = np.ones(len(target_groups), dtype=int)
        else:
            centers1_list: list[np.ndarray] = []
            centers2_list: list[np.ndarray] = []
            scops1_list: list[np.ndarray] = []
            scops2_list: list[np.ndarray] = []
            weights_list: list[int] = []
            has_pbc = bool(np.any(pbc))
            for tag_value in np.unique(orig_tags):
                for indices in self._cut_unit_index_groups(orig_tags, int(tag_value)):
                    orig_tag = int(orig_tags[indices[0]])
                    if target_tags_set is not None and orig_tag not in target_tags_set:
                        fixed_groups.append(indices)
                        continue
                    g_idx = len(target_groups)
                    # Keep tag-0 (core/periodic-sheet) groups separate from adsorbate
                    # tags >= 1 even when both share the same chemical formula string.
                    s_key = ("".join(symbols[j] for j in indices), orig_tag == 0)
                    target_groups.append((s_key, indices, orig_tag))
                    sym_to_group_indices.setdefault(s_key, []).append(g_idx)
                    n_g = len(indices)
                    weights_list.append(n_g)
                    if n_g == 1:
                        i0 = int(indices[0])
                        centers1_list.append(pos1[i0])
                        centers2_list.append(pos2[i0])
                        scops1_list.append(spos1[i0])
                        scops2_list.append(spos2[i0])
                    else:
                        p1_g = pos1[indices]
                        p2_g = pos2[indices]
                        c1 = np.mean(p1_g, axis=0)
                        c2 = np.mean(p2_g, axis=0)
                        sc1 = np.mean(spos1[indices], axis=0)
                        sc2 = np.mean(spos2[indices], axis=0)
                        centers1_list.append(c1)
                        centers2_list.append(c2)
                        scops1_list.append(sc1)
                        scops2_list.append(sc2)
                        is_sheet = skip_tag is not None and orig_tag == int(skip_tag)
                        if not is_sheet:
                            if has_pbc:
                                v1, _ = find_mic_fast(p1_g - c1, cell, pbc)
                                v2, _ = find_mic_fast(p2_g - c2, cell, pbc)
                                rel_vecs1[g_idx] = v1
                                rel_vecs2[g_idx] = v2
                            else:
                                rel_vecs1[g_idx] = p1_g - c1
                                rel_vecs2[g_idx] = p2_g - c2
            if not target_groups:
                return None
            centers1 = np.asarray(centers1_list, dtype=float)
            centers2 = np.asarray(centers2_list, dtype=float)
            scops1 = np.asarray(scops1_list, dtype=float)
            scops2 = np.asarray(scops2_list, dtype=float)
            weights = np.asarray(weights_list, dtype=int)

        n_mix = int(np.sum(weights))
        raw_nmin = (
            1 if self.minfrac is None else max(1, int(np.ceil(self.minfrac * n_mix)))
        )
        nmin = min(raw_nmin, _max_feasible_both_parent_atoms(weights.tolist()))

        req_matrix = blmin_matrix(numbers, self.blmin) if self.blmin else None
        same_moiety_mask: np.ndarray | None = (
            build_same_moiety_mask(orig_tags, split_tag_zero=self.split_core_tag)
            if self.use_tags
            else None
        )

        return _PreparedCutParents(
            a1=a1,
            a2=a2,
            cell=cell,
            spos1=spos1,
            spos2=spos2,
            orig_tags=orig_tags,
            numbers=numbers,
            pbc=pbc,
            fixed_groups=fixed_groups,
            target_groups=target_groups,
            centers1=centers1,
            centers2=centers2,
            scops1=scops1,
            scops2=scops2,
            weights=weights,
            sym_to_group_indices=sym_to_group_indices,
            nmin=nmin,
            rel_vecs1=rel_vecs1,
            rel_vecs2=rel_vecs2,
            req_matrix=req_matrix,
            same_moiety_mask=same_moiety_mask,
        )

    def _evaluate_cut_positions(
        self,
        prep: _PreparedCutParents,
        cutting_point: Any,
        cutting_normal: Any,
        cell: np.ndarray,
    ) -> np.ndarray | None:
        """Vectorized cut evaluation returning raw child positions without Atoms allocation."""
        cut_p = np.dot(cutting_point, prep.cell).reshape(3)
        cut_n = np.dot(cutting_normal, prep.cell).reshape(3)

        d1 = (prep.centers1 - cut_p) @ cut_n
        d2 = (prep.centers2 - cut_p) @ cut_n

        # Select target groups per (species, is_tag0) key, preserving closest-to-plane adjustments.
        use_total: dict[tuple[str, bool], list[tuple[int, int]]] = {}
        count1 = 0
        count2 = 0
        weights = prep.weights

        for s, g_indices in prep.sym_to_group_indices.items():
            need = len(g_indices)
            used: list[tuple[int, int, float]] = []
            not_used: list[tuple[int, int, float]] = []
            for g in g_indices:
                dist_val = float(d2[g])
                if dist_val < 0.0:
                    used.append((1, g, abs(dist_val)))
                else:
                    not_used.append((1, g, abs(dist_val)))
            for g in g_indices:
                dist_val = float(d1[g])
                if dist_val > 0.0:
                    used.append((0, g, abs(dist_val)))
                else:
                    not_used.append((0, g, abs(dist_val)))

            if len(used) < need:
                deficit = need - len(used)
                not_used.sort(key=lambda item: item[2])
                used.extend(not_used[:deficit])
            elif len(used) > need:
                excess = len(used) - need
                drop_order = sorted(range(len(used)), key=lambda i: (used[i][2], i))
                drop_set = set(drop_order[:excess])
                used = [item for i, item in enumerate(used) if i not in drop_set]

            chosen_pairs = [(origin, g) for origin, g, _ in used]
            for origin, g in chosen_pairs:
                if origin == 0:
                    count1 += int(weights[g])
                else:
                    count2 += int(weights[g])
            use_total[s] = chosen_pairs

        if count1 < prep.nmin or count2 < prep.nmin:
            return None

        n_total = len(prep.numbers)
        newpos = np.empty((n_total, 3), dtype=float)
        skip_tag = periodic_sheet_tag_to_skip(self.system_type)
        same_parent0_cell = np.array_equal(cell, prep.cell)

        for indices in prep.fixed_groups:
            if same_parent0_cell:
                newpos[indices] = prep.a1.positions[indices]
            else:
                newpos[indices] = np.dot(prep.spos1[indices], cell)

        for s, indices, orig_tag in prep.target_groups:
            origin, g_src = use_total[s].pop()
            is_sheet = skip_tag is not None and orig_tag == int(skip_tag)
            src_indices = prep.target_groups[g_src][1]
            if is_sheet:
                spos_src = prep.spos1 if origin == 0 else prep.spos2
                newpos[indices] = np.dot(spos_src[src_indices], cell)
                continue
            scop = prep.scops1[g_src] if origin == 0 else prep.scops2[g_src]
            newcop = np.dot(scop, cell)
            if len(indices) == 1:
                newpos[indices[0]] = newcop
            else:
                rel = prep.rel_vecs1[g_src] if origin == 0 else prep.rel_vecs2[g_src]
                newpos[indices] = newcop + rel

        return newpos

    def _evaluate_cut(
        self,
        prep: _PreparedCutParents,
        cutting_point: Any,
        cutting_normal: Any,
        cell: np.ndarray,
    ) -> Atoms | None:
        """Vectorized cut evaluation reusing precomputed parent group geometry."""
        newpos = self._evaluate_cut_positions(prep, cutting_point, cutting_normal, cell)
        if newpos is None:
            return None
        return Atoms(
            numbers=prep.numbers,
            positions=newpos,
            pbc=prep.pbc,
            cell=cell,
            tags=prep.orig_tags,
        )

    def _get_pairing(
        self,
        a1: Atoms,
        a2: Atoms,
        cutting_point: Any,
        cutting_normal: Any,
        cell: Any,
    ) -> Atoms | None:
        """Creates a child from two parents using the given cut.

        Returns None if the generated structure does not contain
        a large enough fraction of each parent (see self.minfrac).

        Does not check whether atoms are too close.

        Assumes the 'slab' parts have been removed from the parent
        structures and that these have been checked for equal
        lengths, stoichiometries, and tags (if self.use_tags).
        """
        prep = self._build_cut_parent_cache(a1, a2)
        if prep is None:
            return None
        return self._evaluate_cut(
            prep, cutting_point, cutting_normal, np.asarray(cell, dtype=float)
        )


class DualCutAndSplicePairing:
    """Wrapper that probabilistically delegates to one of two pairing operators.

    With probability ``exploratory_probability`` the exploratory (more
    asymmetric) cut-and-splice variant is used; otherwise the primary one.

    Parameters
    ----------
    primary : CutAndSplicePairing
        The default pairing operator.
    exploratory : CutAndSplicePairing
        A more exploratory variant (e.g. lower ``minfrac``).
    exploratory_probability : float
        Probability of choosing *exploratory* per call.
    rng : numpy.random.Generator or None
        Random number generator for the selection coin flip.
    """

    def __init__(
        self,
        primary: CutAndSplicePairing,
        exploratory: CutAndSplicePairing,
        exploratory_probability: float = 0.2,
        *,
        rng: Any = None,
    ) -> None:
        self.primary = primary
        self.exploratory = exploratory
        self.exploratory_probability = exploratory_probability
        self.rng = _ensure_rng(rng)
        self.last_attempt_count = 0

    def get_new_individual(self, parents: Any) -> tuple[Atoms | None, str]:
        use_exploratory = self.rng.random() < self.exploratory_probability
        first, second = (
            (self.exploratory, self.primary)
            if use_exploratory
            else (self.primary, self.exploratory)
        )
        indi, desc = first.get_new_individual(parents)
        self.last_attempt_count = int(first.last_attempt_count)
        # A failed exploratory (or primary) cut still gets one try of the other
        # operator. A child from the first choice is kept.
        if indi is None:
            indi, desc = second.get_new_individual(parents)
            self.last_attempt_count += int(second.last_attempt_count)
        return indi, desc
