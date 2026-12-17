"""Efficient diversity scoring using vectorized operations.

This module provides efficient calculation of structural diversity scores
using vectorized NumPy operations, avoiding O(N²) pairwise comparisons.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import mean_covalent_bond_length_from_zs
from scgo.utils.comparators import (
    _DISTANCE_SUM_EPS,
    PureInteratomicDistanceComparator,
    _block_unit_weight,
    _resolve_fingerprint_window,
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
        self._unit_meta_cache: dict[
            tuple[DescriptorLayout, tuple[int, ...]],
            list[tuple[int, int, float, float]],
        ] = {}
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

    def _active_atomic_numbers(self, atoms: Atoms) -> np.ndarray:
        """Atomic numbers participating in the active comparator fingerprint."""
        blocks = self.comparator.blocks
        all_nums = np.asarray(atoms.arrays["numbers"], dtype=int)
        if blocks is not None:
            selected: list[np.ndarray] = []
            for block in blocks.blocks:
                if self.comparator.role_weight(block.role) > 0.0:
                    selected.append(all_nums[np.asarray(block.indices, dtype=int)])
            if selected:
                return np.concatenate(selected)
        start, stop = _resolve_fingerprint_window(
            len(atoms),
            n_top=self.comparator.n_top,
            index_start=self.comparator.index_start,
            index_stop=self.comparator.index_stop,
        )
        return all_nums[start:stop]

    def _mean_bond_diameter(self, atoms: Atoms) -> float:
        """Mean covalent bond diameter (Å) of the compared atoms."""
        return max(
            mean_covalent_bond_length_from_zs(self._active_atomic_numbers(atoms)),
            _DISTANCE_SUM_EPS,
        )

    def _unit_slices_metadata(
        self,
        atoms: Atoms,
        layout: DescriptorLayout,
    ) -> list[tuple[int, int, float, float]]:
        """Return ``(start, stop, unit_weight, composition_frac)`` per descriptor unit."""
        all_nums = tuple(int(z) for z in atoms.arrays["numbers"])
        cache_key = (layout, all_nums)
        cached = self._unit_meta_cache.get(cache_key)
        if cached is not None:
            return cached

        comparator = self.comparator
        blocks = comparator.blocks
        meta: list[tuple[int, int, float, float]] = []
        offset = 0
        if blocks is not None:
            idx_arrays = [np.asarray(b.indices, dtype=int) for b in blocks.blocks]
            nums_arr = atoms.arrays["numbers"]
            for key, length in layout:
                stop = offset + length
                weight = _block_unit_weight(
                    key,
                    blocks,
                    role_weight=comparator.role_weight,
                    cross_weight=comparator.cross_weight,
                )
                if key[0] == "intra":
                    _, bi, elem = key
                    block_nums = nums_arr[idx_arrays[bi]]
                    frac = float(np.sum(block_nums == elem)) / max(len(block_nums), 1)
                else:
                    _, bi, bj, _zi, _zj = key
                    n_pairs_block = max(len(idx_arrays[bi]) * len(idx_arrays[bj]), 1)
                    frac = length / float(n_pairs_block)
                meta.append((offset, stop, weight, frac))
                offset = stop
        else:
            start_w, stop_w = _resolve_fingerprint_window(
                len(atoms),
                n_top=comparator.n_top,
                index_start=comparator.index_start,
                index_stop=comparator.index_stop,
            )
            sub_nums = atoms.arrays["numbers"][start_w:stop_w]
            n_sub = max(len(sub_nums), 1)
            for key, length in layout:
                stop = offset + length
                frac = float(np.sum(sub_nums == int(key))) / float(n_sub)
                meta.append((offset, stop, 1.0, frac))
                offset = stop

        self._unit_meta_cache[cache_key] = meta
        return meta

    def score(self, atoms: Atoms) -> float:
        """Compute average dimensionless dissimilarity to all references.

        Evaluates ``avg(cum_diff + 0.5 * (max_diff / d_cov))`` across references,
        normalizing per-unit distance differences by the reference distance sums
        ``ref_sums`` (rather than ``min(cand_sum, ref_sum)``) so candidate
        scores stay scale-consistent across the reference pool.
        """
        ref_descriptors = self._ref_descriptors
        if ref_descriptors is None or len(ref_descriptors) == 0:
            if self.reference_structures:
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

        n_refs = ref_descriptors.shape[0]
        differences = np.abs(candidate_desc - ref_descriptors)
        cum_diffs = np.zeros(n_refs, dtype=float)
        max_diffs = np.zeros(n_refs, dtype=float)

        for u_start, u_stop, weight, frac in self._unit_slices_metadata(
            atoms, candidate_layout
        ):
            if weight <= 0.0 or u_stop <= u_start:
                continue
            cand_slice = candidate_desc[u_start:u_stop]
            ref_slice = ref_descriptors[:, u_start:u_stop]
            diff_slice = differences[:, u_start:u_stop]

            cand_sum = float(np.sum(cand_slice))
            ref_sums = np.sum(ref_slice, axis=1)
            both_zero = (cand_sum <= _DISTANCE_SUM_EPS) & (
                ref_sums <= _DISTANCE_SUM_EPS
            )
            if np.all(both_zero):
                continue

            one_zero = (~both_zero) & (
                (cand_sum <= _DISTANCE_SUM_EPS) | (ref_sums <= _DISTANCE_SUM_EPS)
            )
            valid = ~(both_zero | one_zero)
            unit_norm = np.zeros(n_refs, dtype=float)
            unit_norm[one_zero] = 1.0
            if np.any(valid):
                denom = ref_sums[valid]
                unit_norm[valid] = np.sum(diff_slice[valid], axis=1) / denom

            cum_diffs += (weight * frac) * unit_norm
            unit_max = np.max(diff_slice, axis=1)
            unit_max = np.where(both_zero, 0.0, unit_max)
            max_diffs = np.maximum(max_diffs, unit_max)

        bond_scale = self._mean_bond_diameter(atoms)
        combined_dissimilarities = cum_diffs + 0.5 * (max_diffs / bond_scale)
        return float(np.mean(combined_dissimilarities))

    def _pair_reference_dissimilarity(
        self,
        cand_atoms: Atoms,
        cand_desc: np.ndarray,
        cand_layout: DescriptorLayout,
        cand_meta: list[tuple[int, int, float, float]],
        bond_scale: float,
        ref: Atoms,
    ) -> float:
        """Single-reference dissimilarity matching the vectorized ``score()`` formula."""
        ref_desc, ref_layout = self._atoms_to_descriptor_with_layout(ref)
        if ref_layout != cand_layout or len(ref_desc) != len(cand_desc):
            cum_diff, max_diff = self.comparator.get_differences(cand_atoms, ref)
            return float(cum_diff + 0.5 * (max_diff / bond_scale))
        if len(cand_desc) == 0:
            return 0.0
        diff = np.abs(cand_desc - ref_desc)
        cum_diff = 0.0
        max_diff = 0.0
        for u_start, u_stop, weight, frac in cand_meta:
            if weight <= 0.0 or u_stop <= u_start:
                continue
            c_sum = float(np.sum(cand_desc[u_start:u_stop]))
            r_sum = float(np.sum(ref_desc[u_start:u_stop]))
            if c_sum <= _DISTANCE_SUM_EPS and r_sum <= _DISTANCE_SUM_EPS:
                continue
            d_slice = diff[u_start:u_stop]
            if c_sum <= _DISTANCE_SUM_EPS or r_sum <= _DISTANCE_SUM_EPS:
                u_norm = 1.0
            else:
                u_norm = float(np.sum(d_slice)) / r_sum
            cum_diff += (weight * frac) * u_norm
            max_diff = max(max_diff, float(np.max(d_slice)))
        return float(cum_diff + 0.5 * (max_diff / bond_scale))

    def _score_pairwise(self, atoms: Atoms) -> float:
        """Fallback pairwise scoring for empty or ragged reference sets."""
        if not self.reference_structures:
            return 0.0

        bond_scale = self._mean_bond_diameter(atoms)
        cand_desc, cand_layout = self._atoms_to_descriptor_with_layout(atoms)
        cand_meta = self._unit_slices_metadata(atoms, cand_layout)
        dissimilarities = []
        for ref in self.reference_structures:
            try:
                dissimilarity = self._pair_reference_dissimilarity(
                    atoms, cand_desc, cand_layout, cand_meta, bond_scale, ref
                )
            except (ValueError, RuntimeError, SCGOValidationError) as exc:
                logger.debug("Skipping comparator pair in diversity fallback: %s", exc)
                continue
            if not np.isfinite(dissimilarity):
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
