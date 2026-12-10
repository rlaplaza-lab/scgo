"""Efficient diversity scoring using vectorized operations.

This module provides efficient calculation of structural diversity scores
using vectorized NumPy operations, avoiding O(N²) pairwise comparisons.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.utils.comparators import (
    PureInteratomicDistanceComparator,
    _block_unit_weight,
    get_block_distance_units,
    get_sorted_dist_list,
    iter_ordered_units,
)
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

DescriptorLayout = tuple[tuple[Any, int], ...]


class DiversityScorer:
    """Efficient scorer for diversity-based fitness calculation.

    Pre-computes and caches reference descriptors for fast diversity
    calculations using vectorized NumPy operations. Supports periodic
    updates by adding new reference structures during optimization.

    Attributes:
        comparator: Comparator used for descriptor extraction.
        reference_structures: List of reference Atoms objects.
        _ref_descriptors: Lazily materialized descriptor matrix
            ``(N_refs, descriptor_length)``, or ``None`` when empty/ragged.
    """

    def __init__(
        self,
        reference_structures: list[Atoms],
        comparator: PureInteratomicDistanceComparator,
    ):
        """Initialize scorer with reference structures.

        Args:
            reference_structures: Reference structures to compare against.
            comparator: Comparator for descriptor extraction (uses mic setting).
        """
        self.comparator = comparator
        self.reference_structures = list(reference_structures)
        self._ragged: bool = False
        self._ref_layout: DescriptorLayout | None = None
        self._ref_matrix: np.ndarray | None = None
        self._pending_rows: list[np.ndarray] = []
        self._weight_vector_cache: dict[DescriptorLayout, np.ndarray] = {}
        self._init_descriptors(self.reference_structures)

    def _init_descriptors(self, structures: list[Atoms]) -> None:
        """Populate initial descriptor cache and layout state."""
        matrix, layout, ragged = self._compute_descriptors_with_layout(structures)
        self._ref_matrix = matrix
        self._ref_layout = layout
        self._ragged = ragged
        self._pending_rows.clear()

    @property
    def _ref_descriptors(self) -> np.ndarray | None:
        """Lazily materialized 2D descriptor matrix, or ``None`` if empty/ragged."""
        if self._ragged:
            return None
        if self._pending_rows:
            if self._ref_matrix is None:
                self._ref_matrix = np.asarray(self._pending_rows, dtype=float)
            else:
                self._ref_matrix = np.vstack([self._ref_matrix, *self._pending_rows])
            self._pending_rows.clear()
        return self._ref_matrix

    def _compute_descriptors_with_layout(
        self,
        structures: list[Atoms],
    ) -> tuple[np.ndarray | None, DescriptorLayout | None, bool]:
        """Convert structures to ``(matrix, layout, ragged)``."""
        if not structures:
            return None, None, False

        extracted = [self._atoms_to_descriptor_with_layout(s) for s in structures]
        first_desc, first_layout = extracted[0]
        first_len = len(first_desc)

        if any(
            layout != first_layout or len(desc) != first_len
            for desc, layout in extracted[1:]
        ):
            logger.warning(
                "Inconsistent descriptor layouts/lengths across references. "
                "May indicate different compositions; skipping vectorized "
                "descriptor matrix and falling back to pairwise scoring"
            )
            return None, None, True

        return (
            np.asarray([desc for desc, _ in extracted], dtype=float),
            first_layout,
            False,
        )

    def _compute_descriptors(
        self,
        structures: list[Atoms],
    ) -> np.ndarray | None:
        """Convert structures to descriptor matrix.

        Args:
            structures: List of Atoms objects to convert.

        Returns:
            (N_refs, descriptor_length) array, or None if the input is empty or
            the descriptors have mismatched layouts/lengths.
        """
        matrix, _, _ = self._compute_descriptors_with_layout(structures)
        return matrix

    def _atoms_to_descriptor_with_layout(
        self, atoms: Atoms
    ) -> tuple[np.ndarray, DescriptorLayout]:
        """Convert Atoms to ``(flat_descriptor, canonical_layout)``."""
        if self.comparator.blocks is not None:
            units = get_block_distance_units(
                atoms,
                mic=self.comparator.mic,
                blocks=self.comparator.blocks,
            )
            ordered = iter_ordered_units(units)
            parts = [np.asarray(u, dtype=float) for _, u in ordered]
            layout: DescriptorLayout = tuple((key, len(u)) for key, u in ordered)
        else:
            dist_dict = get_sorted_dist_list(
                atoms,
                mic=self.comparator.mic,
                n_top=self.comparator.n_top,
                index_start=self.comparator.index_start,
                index_stop=self.comparator.index_stop,
            )
            keys = sorted(dist_dict.keys())
            parts = [np.asarray(dist_dict[k], dtype=float) for k in keys]
            layout = tuple((int(k), len(dist_dict[k])) for k in keys)

        descriptor = np.concatenate(parts) if parts else np.array([], dtype=float)
        return descriptor, layout

    def _atoms_to_descriptor(self, atoms: Atoms) -> np.ndarray:
        """Convert Atoms to flat descriptor vector.

        Legacy mode flattens sorted interatomic distances ordered by atomic
        number. Block-aware mode concatenates the comparator's distance units
        in canonical order (intra-block before cross-block).

        Args:
            atoms: Atoms object to convert.

        Returns:
            1D numpy array of sorted interatomic distances.
        """
        descriptor, _ = self._atoms_to_descriptor_with_layout(atoms)
        return descriptor

    def _slice_weight_vector(
        self, layout: DescriptorLayout, descriptor_length: int
    ) -> np.ndarray:
        """Per-element weights aligned with one descriptor row.

        Intra-block slices carry their role weight; cross-block slices carry
        ``cross_weight * sqrt(w_i * w_j)`` of their endpoint role weights
        (mirroring :meth:`PureInteratomicDistanceComparator.
        __compare_block_structure__`). Legacy descriptors get all ones.
        """
        comparator = self.comparator
        if comparator.blocks is None:
            return np.ones(descriptor_length, dtype=float)

        cached = self._weight_vector_cache.get(layout)
        if cached is not None:
            return cached

        weights = np.empty(descriptor_length, dtype=float)
        offset = 0
        for key, length in layout:
            weights[offset : offset + length] = _block_unit_weight(
                key,
                comparator.blocks,
                role_weight=comparator._role_weight,
                cross_weight=comparator.cross_weight,
            )
            offset += length
        if offset != descriptor_length:
            logger.warning(
                "Diversity weight/layout mismatch (%d vs %d); using uniform weights",
                offset,
                descriptor_length,
            )
            weights = np.ones(descriptor_length, dtype=float)
        self._weight_vector_cache[layout] = weights
        return weights

    def score(self, atoms: Atoms) -> float:
        """Compute average dissimilarity to all references.

        Calculates average dissimilarity using vectorized operations:
        avg(cum_diff + 0.5*max_diff) over all references.

        Args:
            atoms: Structure to score.

        Returns:
            Average dissimilarity (higher = more diverse). Returns 0.0 if no references.
        """
        ref_descriptors = self._ref_descriptors
        if ref_descriptors is None or len(ref_descriptors) == 0:
            if self.reference_structures:
                # No usable descriptor matrix (e.g. ragged references): score
                # pairwise instead of failing.
                return self._score_pairwise(atoms)
            return 0.0

        candidate_desc, candidate_layout = self._atoms_to_descriptor_with_layout(atoms)

        if (
            candidate_layout != self._ref_layout
            or len(candidate_desc) != ref_descriptors.shape[1]
        ):
            logger.warning(
                "Descriptor layout/length mismatch: candidate %d vs references %d. "
                "May indicate different compositions",
                len(candidate_desc),
                ref_descriptors.shape[1],
            )
            return self._score_pairwise(atoms)

        if len(candidate_desc) == 0:
            return 0.0

        differences = np.abs(candidate_desc - ref_descriptors)
        slice_weights = self._slice_weight_vector(candidate_layout, len(candidate_desc))
        cum_diffs = (slice_weights * differences).sum(axis=1)
        active = slice_weights > 0.0
        if np.any(active):
            max_diffs = np.max(differences[:, active], axis=1)
        else:
            max_diffs = np.zeros(len(differences), dtype=float)
        combined_dissimilarities = cum_diffs + 0.5 * max_diffs
        avg_dissimilarity = np.mean(combined_dissimilarities)

        return float(avg_dissimilarity)

    def _score_pairwise(self, atoms: Atoms) -> float:
        """Fallback pairwise scoring for mismatched descriptors.

        Args:
            atoms: Structure to score.

        Returns:
            Average dissimilarity computed pairwise.
        """
        if not self.reference_structures:
            return 0.0

        dissimilarities = []
        for ref in self.reference_structures:
            try:
                cum_diff, max_diff = self.comparator.get_differences(atoms, ref)
            except (ValueError, RuntimeError, SCGOValidationError) as exc:
                logger.debug("Skipping comparator pair in diversity fallback: %s", exc)
                continue
            dissimilarity = cum_diff + 0.5 * max_diff
            if not np.isfinite(dissimilarity):
                # Different composition (comparator reports an infinite
                # difference); it carries no usable diversity information.
                continue
            dissimilarities.append(dissimilarity)

        if not dissimilarities:
            return 0.0

        return float(np.mean(dissimilarities))

    def add_reference(self, atoms: Atoms) -> None:
        """Add an Atoms object to the reference set and update descriptors."""
        self.reference_structures.append(atoms)
        if self._ragged:
            return

        new_desc, new_layout = self._atoms_to_descriptor_with_layout(atoms)

        if self._ref_layout is None:
            self._ref_layout = new_layout
            self._pending_rows.append(new_desc)
            return

        expected_len = (
            self._ref_matrix.shape[1]
            if self._ref_matrix is not None
            else len(self._pending_rows[0])
        )
        if new_layout != self._ref_layout or len(new_desc) != expected_len:
            logger.warning(
                "New reference descriptor layout/length (%d) doesn't match "
                "existing (%d). Switching to pairwise scoring",
                len(new_desc),
                expected_len,
            )
            self._ragged = True
            self._ref_matrix = None
            self._ref_layout = None
            self._pending_rows.clear()
            return

        self._pending_rows.append(new_desc)

    def __len__(self) -> int:
        """Return number of reference structures.

        Returns:
            Number of reference structures.
        """
        return len(self.reference_structures)
