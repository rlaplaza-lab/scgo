"""Implementation of the cut-and-splice pairing operator."""

from __future__ import annotations

from typing import Any

from scgo.exceptions import (
    SCGOValidationError,
)

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase_ga.offspring_creator import OffspringCreator
from scgo.ase_ga_patches._slab_clash import (
    SlabClashChecker,
    mobile_too_close_no_copy,
    mobile_too_close_tagged,
)
from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
    unwrap_mobile_cluster_pbc,
)
from scgo.ase_ga_patches.mutations._common import (
    is_blmin_projectable,
    project_steric_and_connectivity,
)
from scgo.system_types import SystemType, uses_surface
from scgo.utils.geometry_math import (
    append_unique_unit_vector as _append_unique_unit_vector,
    random_unit_vector as _random_unit_vector,
    rotation_matrix_axis_angle,
)
from scgo.utils.helpers import get_composition_counts
from scgo.utils.rng_helpers import ensure_rng_or_create as _ensure_rng


def _assert_offspring_integrity(child: Atoms, parent: Atoms) -> None:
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


def _plane_distance_magnitude(distance) -> float:
    """Smallest absolute distance of a group to the cutting plane."""
    values = np.atleast_1d(np.asarray(distance, dtype=float)).reshape(-1)
    return float(np.min(np.abs(values)))


def _principal_axes(positions):
    """Orthonormal axes, largest variance first, with a positive determinant."""
    centered = np.asarray(positions, dtype=float)
    centered = centered - centered.mean(axis=0)
    _values, vectors = np.linalg.eigh(centered.T @ centered)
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


def _pop_closest_to_plane(items):
    """Remove and return the group whose center lies closest to the cut."""
    index = min(
        range(len(items)),
        key=lambda i: (_plane_distance_magnitude(items[i].distance), i),
    )
    return items.pop(index)


def _max_feasible_both_parent_atoms(group_sizes: list[int]) -> int:
    """Best min(parent0, parent1) atom count over bipartitions of ``group_sizes``."""
    if not group_sizes:
        return 0
    total = sum(group_sizes)
    achievable = {0}
    for size in group_sizes:
        achievable |= {prev + size for prev in achievable}
    return max(min(s, total - s) for s in achievable)


class Positions:
    """Helper object to simplify the pairing process.

    Parameters
    ----------
    scaled_positions: (Nx3) array
        Positions in scaled coordinates
    cop: (1x3) array
        Center-of-positions (also in scaled coordinates)
    symbols: str
        String with the atomic symbols
    distance: float
        Signed distance to the cutting plane
    origin: int (0 or 1)
        Determines at which side of the plane the position should be.

    """

    def __init__(
        self,
        scaled_positions: np.ndarray,
        cop: np.ndarray,
        symbols: str,
        distance: float,
        origin: int,
        *,
        n_atoms: int | None = None,
    ) -> None:
        self.scaled_positions = scaled_positions
        self.cop = cop
        self.symbols = symbols
        self.distance = distance
        self.origin = origin
        self.n_atoms = len(scaled_positions) if n_atoms is None else int(n_atoms)

    def to_use(self) -> bool:
        """Tells whether this position is at the right side."""
        return bool(
            (self.distance > 0.0 and self.origin == 0)
            or (self.distance < 0.0 and self.origin == 1)
        )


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

    number_of_variable_cell_vectors: int (default 0)
        The number of variable cell vectors (0, 1, 2 or 3).
        To keep things simple, it is the 'first' vectors which
        will be treated as variable, i.e. the 'a' vector in the
        univariate case, the 'a' and 'b' vectors in the bivariate
        case, etc.

    p1: float or int between 0 and 1
        Probability that a parent is shifted over a random
        distance along the normal of the cutting plane
        (only operative if number_of_variable_cell_vectors > 0).

    p2: float or int between 0 and 1
        Same as p1, but for shifting along the directions
        in the cutting plane (only operative if
        number_of_variable_cell_vectors > 0).

    minfrac: float between 0 and 1, or None (default)
        Minimal fraction of atoms a parent must contribute
        to the child. If None, each parent must contribute
        at least one atom.

    cellbounds: ase.ga.utilities.CellBounds instance
        Describing limits on the cell shape, see
        :class:`~ase.ga.utilities.CellBounds`.
        Note that it only make sense to impose conditions
        regarding cell vectors which have been marked as
        variable (see number_of_variable_cell_vectors).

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
        number_of_variable_cell_vectors: int = 0,
        p1: float = 1,
        p2: float = 0.05,
        minfrac: float | None = None,
        cellbounds: Any = None,
        test_dist_to_slab: bool = True,
        use_tags: bool = False,
        target_tags: Any = None,
        rng: Any = None,
        verbose: bool = False,
        system_type: SystemType = "gas_cluster",
        max_pairing_attempts: int | None = None,
        fixed_cell_max_passes: int = 3,
        variable_cell_max_passes: int = 3,
        prefer_unbalanced: bool = False,
        surface_normal_axis: int = 2,
        split_core_tag: bool = False,
    ) -> None:
        rng = _ensure_rng(rng)
        OffspringCreator.__init__(self, verbose, rng=rng)
        self.slab = slab
        self.n_top = n_top
        self.blmin = blmin
        if number_of_variable_cell_vectors not in range(4):
            raise SCGOValidationError(
                "number_of_variable_cell_vectors must be 0, 1, 2, or 3"
            )
        self.number_of_variable_cell_vectors = number_of_variable_cell_vectors
        self.p1 = p1
        self.p2 = p2
        self.minfrac = minfrac
        self.cellbounds = cellbounds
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
        if max_pairing_attempts is None:
            max_pairing_attempts = 36
        self.max_pairing_attempts = int(max_pairing_attempts)
        # Both cell modes walk a short chain of ranked cuts. Fixed-cell passes
        # jitter then reorient; variable-cell passes translate and re-rank.
        # ``max_pairing_attempts`` still caps the pass count.
        self.fixed_cell_max_passes = max(1, int(fixed_cell_max_passes))
        self.variable_cell_max_passes = max(1, int(variable_cell_max_passes))
        self.prefer_unbalanced = bool(prefer_unbalanced)
        self.surface_normal_axis = int(surface_normal_axis)

        self.descriptor = "CutAndSplicePairing"
        self.min_inputs = 2

        # Pre-build the cached slab clash checker so slab positions and PBC
        # images are expanded only once per pairing operator instance.
        # The checker is rebuilt if test_dist_to_slab is False or slab is empty.
        if self.test_dist_to_slab and len(self.slab) > 0:
            self._slab_clash_checker: SlabClashChecker | None = SlabClashChecker(
                slab_numbers=slab.get_atomic_numbers(),
                slab_positions=slab.get_positions(),
                cell=slab.get_cell(),
                pbc=slab.get_pbc(),
                blmin=blmin,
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

    def _candidate_cut_normals(self, a1: Atoms, a2: Atoms) -> list[np.ndarray]:
        combined = np.vstack([a1.get_positions(), a2.get_positions()])
        centered = combined - np.mean(combined, axis=0)
        candidates: list[np.ndarray] = []

        _append_unique_unit_vector(
            candidates,
            np.mean(a2.get_positions(), axis=0) - np.mean(a1.get_positions(), axis=0),
        )

        if len(centered) > 1:
            covariance = np.dot(centered.T, centered)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            axes = [eigenvectors[:, index] for index in order]
            for axis in axes:
                _append_unique_unit_vector(candidates, axis)
            if len(axes) >= 2:
                _append_unique_unit_vector(candidates, axes[0] + axes[-1])

        parent_delta = a2.get_positions() - a1.get_positions()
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

    def _axis_cut_normal(self, cell_array: np.ndarray, axis: int) -> np.ndarray | None:
        """Unit normal of the constant-fraction plane along ``axis``, or None."""
        other = [index for index in range(3) if index != axis]
        normal = np.cross(cell_array[other[0]], cell_array[other[1]])
        norm = float(np.linalg.norm(normal))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None
        return normal / norm

    def _variable_cell_cut_configurations(
        self, a1: Atoms, a2: Atoms, cell: Any
    ) -> list[Any]:
        """Up to 12 axis-aligned cuts, best balance first.

        Only the fractional coordinate along the cut axis matters: the plane
        normal is perpendicular to the other two cell vectors. Callers rebuild
        the list every pass because translations move the groups.
        """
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
            scaled_a1 = np.linalg.solve(cell_array.T, centers_a1.T).T
            scaled_a2 = np.linalg.solve(cell_array.T, centers_a2.T).T
        except np.linalg.LinAlgError:
            return []

        candidates = []
        for axis in range(self.number_of_variable_cell_vectors):
            normal = self._axis_cut_normal(cell_array, axis)
            if normal is None:
                continue
            projections = np.concatenate((scaled_a1[:, axis], scaled_a2[:, axis]))
            fractions = [0.25, 0.5, 0.75]
            if len(projections) > 1:
                proj_sorted = np.sort(projections)
                gaps = np.diff(proj_sorted)
                midpoints = proj_sorted[:-1] + gaps / 2.0
                largest = np.argsort(gaps)[-min(3, len(gaps)) :]
                fractions.extend(float(midpoints[int(idx)]) for idx in largest)
                fractions.append(float(np.median(projections)))

            unique_fractions: list[float] = []
            for value in fractions:
                if any(abs(value - existing) <= 1e-6 for existing in unique_fractions):
                    continue
                unique_fractions.append(float(value))

            for frac in unique_fractions:
                cut_p = np.zeros((1, 3))
                cut_p[0, axis] = frac
                cut_point_cart = np.dot(cut_p, cell_array)[0]
                score = self._estimate_cut_balance(
                    centers_a1,
                    centers_a2,
                    weights,
                    cut_point_cart,
                    normal,
                )
                candidates.append((score, cut_p, axis))

        candidates.sort(key=lambda item: item[0])
        return self._break_score_ties(candidates[:12])

    def _candidate_cut_configurations(
        self, a1: Atoms, a2: Atoms, cell: Any
    ) -> list[Any]:
        if self.number_of_variable_cell_vectors != 0:
            return self._variable_cell_cut_configurations(a1, a2, cell)

        centers_a1, weights = self._group_centers_and_weights(a1)
        centers_a2, _ = self._group_centers_and_weights(a2)
        if (
            centers_a1.ndim != 2
            or len(centers_a1) == 0
            or centers_a2.shape != centers_a1.shape
        ):
            return []
        base_cut_point = 0.5 * (
            np.mean(a1.get_positions(), axis=0) + np.mean(a2.get_positions(), axis=0)
        )
        cell_array = np.asarray(cell, dtype=float)
        cut_candidates = []

        for cut_normal_cart in self._candidate_cut_normals(a1, a2):
            projections = np.concatenate(
                [
                    np.dot(centers_a1 - base_cut_point, cut_normal_cart),
                    np.dot(centers_a2 - base_cut_point, cut_normal_cart),
                ]
            )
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

            try:
                cut_normal = np.linalg.solve(cell_array.T, cut_normal_cart)
            except np.linalg.LinAlgError:
                return []
            for shift in shifts:
                cut_point_cart = base_cut_point + shift * cut_normal_cart
                try:
                    cut_point = np.linalg.solve(cell_array.T, cut_point_cart)[
                        np.newaxis, :
                    ]
                except np.linalg.LinAlgError:
                    return []
                score = self._estimate_cut_balance(
                    centers_a1,
                    centers_a2,
                    weights,
                    cut_point_cart,
                    cut_normal_cart,
                )
                cut_candidates.append((score, cut_point, cut_normal))

        cut_candidates.sort(key=lambda item: item[0])
        return self._break_score_ties(cut_candidates[:12])

    def _jittered_cut_configurations(
        self, configs: list[Any], a1: Atoms, a2: Atoms, cell: Any
    ) -> list[Any]:
        """Randomly offset cached cut points along their normals and re-rank.

        Each cut point is displaced along its own normal by an offset drawn
        uniformly from ±25 % of the parent group-center span projected onto
        that normal. The displaced candidates are re-scored with
        :meth:`_estimate_cut_balance` so the ranked-first-walk order is
        preserved. Configs with degenerate normals pass through unchanged.
        """
        centers_a1, weights = self._group_centers_and_weights(a1)
        centers_a2, _ = self._group_centers_and_weights(a2)
        if (
            centers_a1.ndim != 2
            or len(centers_a1) == 0
            or centers_a2.shape != centers_a1.shape
        ):
            return []
        cell_array = np.asarray(cell, dtype=float)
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
            try:
                new_cut_point = np.linalg.solve(cell_array.T, cut_point_cart)[
                    np.newaxis, :
                ]
            except np.linalg.LinAlgError:
                return []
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
        assert best_aligned is not None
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
        desc = f"pairing: {f.info['confid']} {m.info['confid']}"
        # It is ok for an operator to return None
        # It means that it could not make a legal offspring
        # within a reasonable amount of time
        if indi is None:
            return indi, desc
        indi = self.initialize_individual(f, indi)
        indi.info["data"]["parents"] = [f.info.get("confid"), m.info.get("confid")]

        return self.finalize_individual(indi), desc

    def cross(self, a1: Atoms, a2: Atoms) -> Atoms | None:
        """Crosses the two atoms objects and returns one"""
        parent_full = a1
        if len(a1) != len(self.slab) + self.n_top:
            raise SCGOValidationError("Wrong size of structure to optimize")
        if len(a1) != len(a2):
            raise SCGOValidationError("The two structures do not have the same length")

        N = self.n_top

        # Only consider the atoms to optimize
        a1 = a1[len(a1) - N : len(a1)]
        a2 = a2[len(a2) - N : len(a2)]

        if not np.array_equal(a1.numbers, a2.numbers):
            err = "Trying to pair two structures with different stoichiometry"
            raise SCGOValidationError(err)

        if self.use_tags and not np.array_equal(a1.get_tags(), a2.get_tags()):
            err = "Trying to pair two structures with different tags"
            raise SCGOValidationError(err)

        cell1 = a1.get_cell()
        cell2 = a2.get_cell()
        for i in range(self.number_of_variable_cell_vectors, 3):
            err = "Unit cells are supposed to be identical in direction %d"
            if not np.allclose(cell1[i], cell2[i]):
                raise SCGOValidationError(err % i)

        counter = 0
        maxcount = self.max_pairing_attempts
        if self.number_of_variable_cell_vectors == 0:
            # Fixed-cell retries are a short chain: shape-aligned cuts, then
            # jitter, then one new orientation. ``fixed_cell_max_passes`` caps it.
            maxcount = min(maxcount, self.fixed_cell_max_passes)
        else:
            # Variable-cell retries re-rank axis-aligned cuts after each
            # translation. ``variable_cell_max_passes`` caps that chain.
            maxcount = min(maxcount, self.variable_cell_max_passes)
        a1_copy = a1.copy()
        a2_copy = a2.copy()
        # Crossover builds cartesian coordinates. SHAKE/FixBondLengths belongs
        # to local relaxation, not to pairing geometry.
        a1_copy.set_constraint()
        a2_copy.set_constraint()
        self.last_attempt_count = 0

        # The cell is drawn once. Fixed-cell passes then vary the cut and, on
        # the last pass, the relative orientation.
        newcell = self.generate_unit_cell(cell1, cell2)
        if newcell is None:
            return None

        cached_cut_configs = None

        # Run until a valid pairing is made or maxcount pairings are tested.
        while counter < maxcount:
            counter += 1

            cut_n = None
            if self.number_of_variable_cell_vectors != 0:
                # Pick one of the 'variable' cell vectors.
                cut_n = self.rng.choice(self.number_of_variable_cell_vectors)

            # Randomly translate parent structures
            for a_copy, a in zip([a1_copy, a2_copy], [a1, a2], strict=False):
                a_copy.set_positions(a.get_positions())

                cell = a_copy.get_cell()
                for i in range(self.number_of_variable_cell_vectors):
                    r = self.rng.random()
                    cond1 = i == cut_n and r < self.p1
                    cond2 = i != cut_n and r < self.p2
                    if cond1 or cond2:
                        a_copy.positions += self.rng.random() * cell[i]

                if self.use_tags:
                    # For correct determination of the center-
                    # of-position of the multi-atom blocks,
                    # we need to group their constituent atoms
                    # together
                    gather_atoms_by_tag(
                        a_copy,
                        skip_tag=periodic_sheet_tag_to_skip(self.system_type),
                    )
                    if (
                        uses_surface(self.system_type)
                        and periodic_sheet_tag_to_skip(self.system_type) is None
                        and bool(np.any(a_copy.get_pbc()))
                    ):
                        unwrap_mobile_cluster_pbc(a_copy, min_fractional_span=0.65)
                else:
                    # For clusters, just center without wrapping. For slab+adsorbate
                    # unwrap finite clusters straddling PBC while keeping the parent frame.
                    if not uses_surface(self.system_type):
                        a_copy.center()
                    elif periodic_sheet_tag_to_skip(self.system_type) is None and bool(
                        np.any(a_copy.get_pbc())
                    ):
                        unwrap_mobile_cluster_pbc(a_copy, min_fractional_span=0.65)

            preserve_periodic_sheet = (
                periodic_sheet_tag_to_skip(self.system_type) is not None
            )
            if self.number_of_variable_cell_vectors == 0:
                # Positions are reset above, so passes 1 and 2 align again unless
                # the mobile slice carries a periodic 2D sheet that must stay
                # aligned with the fixed cell.
                if counter == 1:
                    if not preserve_periodic_sheet:
                        self._align_moving_to_reference(a1_copy, a2_copy)
                    cut_configurations = self._candidate_cut_configurations(
                        a1_copy, a2_copy, newcell
                    )
                    cached_cut_configs = cut_configurations
                elif (counter == 2 or preserve_periodic_sheet) and cached_cut_configs:
                    if not preserve_periodic_sheet:
                        self._align_moving_to_reference(a1_copy, a2_copy)
                    cut_configurations = self._jittered_cut_configurations(
                        cached_cut_configs, a1_copy, a2_copy, newcell
                    )
                else:
                    if not preserve_periodic_sheet:
                        self._random_relative_rotation(a2_copy)
                    cut_configurations = self._candidate_cut_configurations(
                        a1_copy, a2_copy, newcell
                    )
            else:
                # Translations above move the groups, so the ranked cuts are
                # rebuilt instead of replaying the first pass. Keep the
                # periodic lattice orientation intact in variable-cell mode.
                cut_configurations = self._candidate_cut_configurations(
                    a1_copy, a2_copy, newcell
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

            def _child_clashes(cand_atoms: Atoms) -> bool:
                if self.use_tags:
                    if mobile_too_close_tagged(
                        cand_atoms,
                        self.blmin,
                        system_type=self.system_type,
                        split_tag_zero=self.split_core_tag,
                    ):
                        return True
                elif mobile_too_close_no_copy(
                    cand_atoms.get_atomic_numbers(),
                    cand_atoms.get_positions(),
                    cand_atoms.get_pbc(),
                    cand_atoms.get_cell(),
                    self.blmin,
                ):
                    return True
                return bool(
                    self._slab_clash_checker is not None
                    and self._slab_clash_checker.is_too_close(
                        cand_atoms.get_atomic_numbers(), cand_atoms.get_positions()
                    )
                )

            def _finalize_child(cand_atoms: Atoms) -> Atoms:
                out_child = self.slab + cand_atoms
                _assert_offspring_integrity(out_child, parent_full)
                out_child.set_cell(newcell, scale_atoms=False)
                out_child.set_pbc(parent_full.get_pbc())
                if not uses_surface(self.system_type):
                    out_child.center()
                return out_child

            fallback_clashing_child: Atoms | None = None
            for _score, cut_p, cut_normal in cut_configurations:
                self.last_attempt_count += 1

                child = self._get_pairing(a1_copy, a2_copy, cut_p, cut_normal, newcell)
                if child is None:
                    continue

                if not _child_clashes(child):
                    return _finalize_child(child)
                if can_project_seam and fallback_clashing_child is None:
                    fallback_clashing_child = child

            if fallback_clashing_child is not None:
                repaired_pos = project_steric_and_connectivity(
                    fallback_clashing_child.get_positions(),
                    fallback_clashing_child.get_atomic_numbers(),
                    self.blmin,
                    cell=fallback_clashing_child.get_cell(),
                    pbc=fallback_clashing_child.get_pbc(),
                    tags=fallback_clashing_child.get_tags(),
                    use_tags=self.use_tags,
                    split_tag_zero=self.split_core_tag,
                    slab=self.slab
                    if self.test_dist_to_slab and len(self.slab) > 0
                    else None,
                    test_dist_to_slab=self.test_dist_to_slab,
                    use_mic=use_mic_seam,
                    check_connectivity=False,
                    surface_normal_axis=self.surface_normal_axis,
                    max_steps=6,
                    margin=0.02,
                    rng=self.rng,
                )
                fallback_clashing_child.set_positions(
                    repaired_pos, apply_constraint=False
                )
                if not _child_clashes(fallback_clashing_child):
                    return _finalize_child(fallback_clashing_child)

        return None

    def generate_unit_cell(
        self, cell1: Any, cell2: Any, maxcount: int = 32
    ) -> np.ndarray | None:
        """Generate a child unit cell by clamped cellpar/vector interpolation.

        Interpolates crystallographic parameters directly for 3D variable cells
        (clamping to ``self.cellbounds`` when configured) and otherwise evaluates
        a small shuffled grid of interpolation fractions over ``(0.1, 0.9)``.
        """
        if self.number_of_variable_cell_vectors == 0:
            if not np.allclose(cell1, cell2):
                raise SCGOValidationError("Parent cells are not the same")
            return np.copy(cell1)

        c1_arr = np.asarray(cell1, dtype=float)
        c2_arr = np.asarray(cell2, dtype=float)
        v1 = abs(float(np.linalg.det(c1_arr)))
        v2 = abs(float(np.linalg.det(c2_arr)))
        r_vol = float(self.rng.random())
        v_ref = r_vol * v1 + (1.0 - r_vol) * v2
        if not np.isfinite(v_ref) or v_ref <= 1e-12:
            return None

        nv = int(self.number_of_variable_cell_vectors)
        if nv == 3:
            from ase.geometry import cell_to_cellpar, cellpar_to_cell

            par1 = np.asarray(cell_to_cellpar(c1_arr), dtype=float)
            par2 = np.asarray(cell_to_cellpar(c2_arr), dtype=float)
            if np.all(np.isfinite(par1)) and np.all(np.isfinite(par2)):
                r_par = float(self.rng.random())
                par = r_par * par1 + (1.0 - r_par) * par2
                bounds_dict = getattr(self.cellbounds, "bounds", None)
                if isinstance(bounds_dict, dict):
                    key_map = (
                        ("a", 0),
                        ("b", 1),
                        ("c", 2),
                        ("alpha", 3),
                        ("beta", 4),
                        ("gamma", 5),
                    )
                    angle_alias = (("phi", 3), ("chi", 4), ("psi", 5))
                    for key, idx in key_map + angle_alias:
                        lim = bounds_dict.get(key)
                        if lim is not None and len(lim) == 2:
                            par[idx] = float(
                                np.clip(par[idx], float(lim[0]), float(lim[1]))
                            )
                cand_cell = np.asarray(cellpar_to_cell(par), dtype=float)
                vol = abs(float(np.linalg.det(cand_cell)))
                if np.isfinite(vol) and vol > 1e-12:
                    cand_cell *= (v_ref / vol) ** (1.0 / 3.0)
                    if self.cellbounds is None or self.cellbounds.is_within_bounds(
                        cand_cell
                    ):
                        return cand_cell

        cap = max(1, min(int(maxcount), 9))
        base_grid = (
            np.array([0.5], dtype=float) if cap == 1 else np.linspace(0.15, 0.85, cap)
        )
        jitter = self.rng.uniform(-0.03, 0.03, size=cap)
        fractions = np.clip(base_grid + jitter, 0.1, 0.9)
        self.rng.shuffle(fractions)
        for r_val in fractions:
            r = float(r_val)
            newcell = r * c1_arr + (1.0 - r) * c2_arr
            vol = abs(float(np.linalg.det(newcell)))
            if not np.isfinite(vol) or vol <= 1e-12:
                continue
            scaling = (v_ref / vol) ** (1.0 / nv)
            newcell[:nv] *= scaling
            if self.cellbounds is None or self.cellbounds.is_within_bounds(newcell):
                return newcell
        return None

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

        Parameters
        ----------
        cutting_normal: int or (1x3) array

        cutting_point: (1x3) array
            In fractional coordinates

        cell: (3x3) array
            The unit cell for the child structure

        """
        symbols = a1.get_chemical_symbols()
        orig_tags = a1.get_tags()
        group_tags = orig_tags if self.use_tags else np.arange(len(a1))
        target_tags_set = None if self.target_tags is None else set(self.target_tags)

        # Precompute parent cells, unwrapped scaled coordinates, and cut
        # geometry once per parent so gathered multi-atom moieties are never
        # re-wrapped across PBC and we avoid 2 * N_groups linear solves.
        parent_cells = (a1.get_cell(), a2.get_cell())
        parent_spos = (
            a1.get_scaled_positions(wrap=False),
            a2.get_scaled_positions(wrap=False),
        )
        parent_cut: list[tuple[np.ndarray, np.ndarray]] = []
        for c in parent_cells:
            cut_p = np.dot(cutting_point, c)
            if isinstance(cutting_normal, int):
                vecs = [c[j] for j in range(3) if j != cutting_normal]
                cut_n = np.cross(vecs[0], vecs[1])
            else:
                cut_n = np.dot(cutting_normal, c)
            parent_cut.append((cut_p, cut_n))

        # Partition groups into target (cut-and-spliced) and fixed (parent 0).
        p1: list[Positions] = []
        p2: list[Positions] = []
        target_groups: list[tuple[str, np.ndarray, int]] = []
        fixed_groups: list[np.ndarray] = []
        mix_group_sizes: list[int] = []
        for tag_value in np.unique(group_tags):
            for indices in self._cut_unit_index_groups(group_tags, int(tag_value)):
                orig_tag = int(orig_tags[indices[0]])
                is_target_tag = target_tags_set is None or orig_tag in target_tags_set
                if not is_target_tag:
                    # Keep non-target tag groups fixed to parent 0 outside the
                    # symbol-matched pool so they can never swap slots with
                    # target groups of identical chemical signature.
                    fixed_groups.append(indices)
                    continue

                s = "".join(symbols[j] for j in indices)
                target_groups.append((s, indices, orig_tag))
                mix_group_sizes.append(len(indices))
                for parent_idx, (a, p) in enumerate(
                    zip([a1, a2], [p1, p2], strict=True)
                ):
                    cut_p, cut_n = parent_cut[parent_idx]
                    cop = np.mean(a.positions[indices], axis=0)
                    d = np.dot(cop - cut_p, cut_n)
                    spos = parent_spos[parent_idx][indices]
                    scop = np.mean(spos, axis=0)
                    p.append(
                        Positions(
                            spos,
                            scop,
                            s,
                            d,
                            parent_idx,
                            n_atoms=len(indices),
                        )
                    )

        if not target_groups:
            return None

        target_syms = [s for s, _, _ in target_groups]
        all_points = p1 + p2
        unique_sym = sorted(set(target_syms))
        types = {s: target_syms.count(s) for s in unique_sym}

        # Sort these by chemical symbols:
        all_points.sort(key=lambda x: x.symbols, reverse=True)

        # For each atom type make the pairing
        use_total: dict[str, list[Positions]] = {}
        for s in unique_sym:
            used: list[Positions] = []
            not_used: list[Positions] = []
            # The list is looked through in reverse order so atoms can be
            # removed from the list along the way.
            for i in reversed(range(len(all_points))):
                if all_points[i].symbols != s:
                    break
                if all_points[i].to_use():
                    used.append(all_points.pop(i))
                else:
                    not_used.append(all_points.pop(i))

            if len(used) + len(not_used) != types[s] * 2:
                raise SCGOValidationError(
                    f"Internal pairing bookkeeping mismatch for type {s}"
                )

            # Too few or too many groups of this symbol: move the groups
            # closest to the cutting plane so the geometric cut stays intact.
            while len(used) < types[s]:
                used.append(_pop_closest_to_plane(not_used))

            while len(used) > types[s]:
                not_used.append(_pop_closest_to_plane(used))

            use_total[s] = used

        n_tot = sum(len(ll) for ll in use_total.values())
        if n_tot != len(target_groups):
            raise SCGOValidationError("Internal pairing bookkeeping mismatch")

        # Enough atoms from both parents (within the target subset).
        count1 = sum(y.n_atoms for x in use_total.values() for y in x if y.origin == 0)
        count2 = sum(y.n_atoms for x in use_total.values() for y in x if y.origin == 1)
        N_mix = sum(mix_group_sizes)

        nmin = 1 if self.minfrac is None else max(1, int(np.ceil(self.minfrac * N_mix)))
        # Cap by what the cut-unit sizes can actually bipartition (covers odd N,
        # single-group targets, and rigid tagged blocks like {4, 1}).
        nmin = min(nmin, _max_feasible_both_parent_atoms(mix_group_sizes))
        if count1 < nmin or count2 < nmin:
            return None

        # Construct the cartesian positions at each group's original atom indices
        # so unsorted or interleaved tags never scramble coordinates across species.
        N_total = len(a1)
        newpos = np.empty((N_total, 3), dtype=float)
        pbc = a1.get_pbc()
        skip_tag = periodic_sheet_tag_to_skip(self.system_type)

        def _place_group(
            p_obj: Positions, *, is_periodic_sheet: bool = False
        ) -> np.ndarray:
            if is_periodic_sheet:
                return np.dot(p_obj.scaled_positions, cell)
            newcop = np.dot(p_obj.cop, cell)
            if p_obj.n_atoms == 1:
                return newcop.reshape(1, 3)
            c = parent_cells[p_obj.origin]
            pos = np.dot(p_obj.scaled_positions, c)
            cop = np.dot(p_obj.cop, c)
            vectors, _lengths = find_mic(pos - cop, c, pbc)
            return newcop + vectors

        same_parent0_cell = np.array_equal(cell, parent_cells[0])
        for indices in fixed_groups:
            if same_parent0_cell:
                newpos[indices] = a1.positions[indices]
            else:
                newpos[indices] = np.dot(parent_spos[0][indices], cell)

        for s, indices, orig_tag in target_groups:
            p_obj = use_total[s].pop()
            is_sheet = skip_tag is not None and orig_tag == int(skip_tag)
            newpos[indices] = _place_group(p_obj, is_periodic_sheet=is_sheet)

        num = a1.get_atomic_numbers()
        return Atoms(numbers=num, positions=newpos, pbc=pbc, cell=cell, tags=orig_tags)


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
        f, _ = parents
        use_exploratory = self.rng.random() < self.exploratory_probability
        first, second = (
            (self.exploratory, self.primary)
            if use_exploratory
            else (self.primary, self.exploratory)
        )
        indi, desc = first.get_new_individual(parents)
        self.last_attempt_count = int(getattr(first, "last_attempt_count", 0))
        # A failed exploratory (or primary) cut still gets one try of the other
        # operator. A child from the first choice is kept.
        if indi is None:
            indi, desc = second.get_new_individual(parents)
            self.last_attempt_count += int(getattr(second, "last_attempt_count", 0))
        if indi is not None and len(indi) != len(f):
            raise SCGOValidationError(
                "DualCutAndSplicePairing produced "
                f"{len(indi)} atoms; expected {len(f)}."
            )
        return indi, desc
