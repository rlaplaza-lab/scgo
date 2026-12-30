"""Efficient diversity scoring using vectorized operations.

This module provides efficient calculation of structural diversity scores
using vectorized NumPy operations, avoiding O(N²) pairwise comparisons.
"""

from __future__ import annotations

from typing import Any, Literal, overload

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.atomic_radii import mean_covalent_bond_length_from_zs
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.comparators import (
    _DISTANCE_SUM_EPS,
    PureInteratomicDistanceComparator,
    _block_unit_pair_fraction,
    _block_unit_weight,
    _resolve_fingerprint_window,
    get_block_distance_units,
    get_sorted_dist_list,
    iter_ordered_units,
)
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

DescriptorLayout = tuple[tuple[Any, int], ...]
_MAX_UNIT_META_CACHE_SIZE = 256
_DIVERSITY_MAX_DIFF_WEIGHT = 0.5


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
        self.reference_structures = [copy_atoms(a) for a in reference_structures]
        self._ragged: bool = False
        self._ref_layout: DescriptorLayout | None = None
        self._ref_matrix: np.ndarray | None = None
        self._ref_count: int = 0
        self._pending_rows: list[np.ndarray] = []
        self._ref_unit_stats_key: tuple[int, int, int] | None = None
        self._ref_unit_stats: (
            list[tuple[int, int, float, float, np.ndarray, np.ndarray]] | None
        ) = None
        self._bond_scale_cache: tuple[bytes, float] | None = None
        self._unit_meta_cache: BoundedLRUCache[
            tuple[DescriptorLayout, int],
            list[tuple[int, int, float, float]],
        ] = BoundedLRUCache(_MAX_UNIT_META_CACHE_SIZE)
        self._ref_version: int = 0
        self._ragged_ref_cache: dict[int, tuple[np.ndarray, DescriptorLayout]] = {}
        self._init_descriptors(self.reference_structures)

    def _invalidate_ref_stats(self) -> None:
        self._ref_version += 1
        self._ref_unit_stats_key = None
        self._ref_unit_stats = None
        self._ragged_ref_cache.clear()

    def _init_descriptors(self, structures: list[Atoms]) -> None:
        """Populate initial descriptor cache and layout state."""
        matrix, layout, ragged = self._compute_descriptors_with_layout(structures)
        self._ref_matrix = matrix
        self._ref_count = int(matrix.shape[0]) if matrix is not None else 0
        self._ref_layout = layout
        self._ragged = ragged
        self._pending_rows.clear()
        self._invalidate_ref_stats()

    @property
    def _ref_descriptors(self) -> np.ndarray | None:
        """Lazily materialized 2D descriptor matrix, or ``None`` if empty/ragged."""
        if self._ragged:
            return None
        if self._pending_rows:
            pending = np.asarray(self._pending_rows, dtype=float)
            n_new = pending.shape[0]
            if self._ref_matrix is None:
                cap = max(n_new, 8)
                buf = np.empty((cap, pending.shape[1]), dtype=float)
                buf[:n_new] = pending
                self._ref_matrix = buf
                self._ref_count = n_new
            else:
                needed = self._ref_count + n_new
                if needed > self._ref_matrix.shape[0]:
                    new_cap = max(needed, self._ref_matrix.shape[0] * 2)
                    buf = np.empty((new_cap, self._ref_matrix.shape[1]), dtype=float)
                    buf[: self._ref_count] = self._ref_matrix[: self._ref_count]
                    self._ref_matrix = buf
                self._ref_matrix[self._ref_count : needed] = pending
                self._ref_count = needed
            self._pending_rows.clear()
            self._invalidate_ref_stats()
        if self._ref_matrix is None or self._ref_count == 0:
            return None
        return self._ref_matrix[: self._ref_count]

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
        active_blocks = (
            self.comparator._active_blocks
            if self.comparator._active_blocks is not None
            else self.comparator.blocks
        )
        if active_blocks is not None:
            units = get_block_distance_units(
                atoms,
                mic=self.comparator.mic,
                blocks=active_blocks,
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
            layout = tuple((k, len(dist_dict[k])) for k in keys)

        descriptor = np.concatenate(parts) if parts else np.array([], dtype=float)
        return descriptor, layout

    def _active_atomic_numbers(self, atoms: Atoms) -> np.ndarray:
        """Atomic numbers participating in the active comparator fingerprint."""
        blocks = self.comparator.blocks
        all_nums = np.asarray(atoms.arrays["numbers"], dtype=int)
        if blocks is not None:
            selected = [
                all_nums[idx_arr]
                for block, idx_arr in zip(
                    blocks.blocks, blocks._idx_arrays, strict=True
                )
                if self.comparator.role_weight(block.role) > 0.0
            ]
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
        """Mean covalent bond diameter (Å) of the compared atoms (cached)."""
        active_zs = self._active_atomic_numbers(atoms)
        z_key = np.sort(active_zs).tobytes()
        cached = self._bond_scale_cache
        if cached is not None and cached[0] == z_key:
            return cached[1]
        scale = max(
            mean_covalent_bond_length_from_zs(active_zs),
            _DISTANCE_SUM_EPS,
        )
        self._bond_scale_cache = (z_key, scale)
        return scale

    def _unit_slices_metadata(
        self,
        atoms: Atoms,
        layout: DescriptorLayout,
    ) -> list[tuple[int, int, float, float]]:
        """Return ``(start, stop, unit_weight, pair_frac)`` per descriptor unit."""
        comparator = self.comparator
        blocks = (
            comparator._active_blocks
            if comparator._active_blocks is not None
            else comparator.blocks
        )
        cache_key = (layout, 0 if blocks is not None else len(atoms))
        cached = self._unit_meta_cache.get(cache_key)
        if cached is not None:
            return cached

        meta: list[tuple[int, int, float, float]] = []
        offset = 0
        if blocks is not None:
            block_sizes = [len(b.indices) for b in blocks.blocks]
            for key, length in layout:
                stop = offset + length
                weight = _block_unit_weight(
                    key,
                    blocks,
                    role_weight=comparator.role_weight,
                    cross_weight=comparator.cross_weight,
                )
                frac = _block_unit_pair_fraction(key, length, block_sizes)
                meta.append((offset, stop, weight, frac))
                offset = stop
        else:
            start_w, stop_w = _resolve_fingerprint_window(
                len(atoms),
                n_top=comparator.n_top,
                index_start=comparator.index_start,
                index_stop=comparator.index_stop,
            )
            n_sub = stop_w - start_w
            total_pairs = max(n_sub * (n_sub - 1) // 2, 1)
            for _key, length in layout:
                stop = offset + length
                frac = float(length) / float(total_pairs)
                meta.append((offset, stop, 1.0, frac))
                offset = stop

        return self._unit_meta_cache.put(cache_key, meta)

    def _cached_ref_unit_stats(
        self,
        ref_descriptors: np.ndarray,
        unit_meta: list[tuple[int, int, float, float]],
        n_atoms_key: int,
    ) -> list[tuple[int, int, float, float, np.ndarray, np.ndarray]]:
        """Precompute per-unit ``(ref_sums, ref_zero_mask)`` while refs are unchanged."""
        stats_key = (self._ref_version, ref_descriptors.shape[0], n_atoms_key)
        if self._ref_unit_stats is not None and self._ref_unit_stats_key == stats_key:
            return self._ref_unit_stats
        stats: list[tuple[int, int, float, float, np.ndarray, np.ndarray]] = []
        for u_start, u_stop, weight, frac in unit_meta:
            if weight <= 0.0 or u_stop <= u_start:
                continue
            ref_sums = np.sum(ref_descriptors[:, u_start:u_stop], axis=1)
            ref_zero = ref_sums <= _DISTANCE_SUM_EPS
            stats.append((u_start, u_stop, weight, frac, ref_sums, ref_zero))
        self._ref_unit_stats_key = stats_key
        self._ref_unit_stats = stats
        return stats

    def score_or_none(self, atoms: Atoms) -> float | None:
        """Compute average dimensionless dissimilarity, or ``None`` if descriptor extraction fails.

        Returns ``0.0`` when the reference pool is empty (distinct from ``None``
        when ``atoms`` is malformed or incompatible with the comparator).
        """
        ref_descriptors = self._ref_descriptors
        if ref_descriptors is None or len(ref_descriptors) == 0:
            if self.reference_structures:
                return self._score_pairwise(atoms, return_none_on_error=True)
            return 0.0

        try:
            candidate_desc, candidate_layout = self._atoms_to_descriptor_with_layout(
                atoms
            )
        except SCGORuntimeError:
            raise
        except (SCGOValidationError, IndexError, ValueError, RuntimeError) as exc:
            logger.warning(
                "Failed to extract diversity descriptor for candidate: %s", exc
            )
            return None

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
            return self._score_pairwise(atoms, return_none_on_error=True)

        if len(candidate_desc) == 0:
            return 0.0

        unit_meta = self._unit_slices_metadata(atoms, candidate_layout)
        n_atoms_key = 0 if self.comparator.blocks is not None else len(atoms)
        unit_stats = self._cached_ref_unit_stats(
            ref_descriptors, unit_meta, n_atoms_key
        )
        bond_scale = self._mean_bond_diameter(atoms)
        combined_dissimilarities = self._score_against_ref_matrix(
            candidate_desc,
            ref_descriptors,
            unit_meta,
            bond_scale,
            unit_stats=unit_stats,
        )
        finite_vals = combined_dissimilarities[np.isfinite(combined_dissimilarities)]
        if finite_vals.size == 0:
            return 0.0
        return float(np.mean(finite_vals))

    def score(self, atoms: Atoms) -> float:
        """Compute average dimensionless dissimilarity to all references.

        Evaluates ``avg(cum_diff + 0.5 * (max_diff / d_cov))`` across references,
        normalizing per-unit distance differences by the reference distance sums
        ``ref_sums`` (rather than ``min(cand_sum, ref_sum)``) so candidate
        scores stay scale-consistent across the reference pool.
        """
        val = self.score_or_none(atoms)
        return 0.0 if val is None else val

    @staticmethod
    def _score_against_ref_matrix(
        candidate_desc: np.ndarray,
        ref_descriptors: np.ndarray,
        unit_meta: list[tuple[int, int, float, float]],
        bond_scale: float,
        *,
        unit_stats: list[tuple[int, int, float, float, np.ndarray, np.ndarray]]
        | None = None,
    ) -> np.ndarray:
        """Compute per-reference combined dissimilarity for one candidate descriptor."""
        n_refs = ref_descriptors.shape[0]
        differences = np.abs(candidate_desc - ref_descriptors)
        cum_diffs = np.zeros(n_refs, dtype=float)
        max_diffs = np.zeros(n_refs, dtype=float)

        if unit_stats is None:
            iter_units = [
                (
                    u_start,
                    u_stop,
                    weight,
                    frac,
                    (rs := np.sum(ref_descriptors[:, u_start:u_stop], axis=1)),
                    rs <= _DISTANCE_SUM_EPS,
                )
                for u_start, u_stop, weight, frac in unit_meta
                if weight > 0.0 and u_stop > u_start
            ]
        else:
            iter_units = unit_stats

        for u_start, u_stop, weight, frac, ref_sums, ref_zero in iter_units:
            cand_slice = candidate_desc[u_start:u_stop]
            diff_slice = differences[:, u_start:u_stop]

            cand_zero = float(np.sum(cand_slice)) <= _DISTANCE_SUM_EPS
            both_zero = ref_zero if cand_zero else np.zeros(n_refs, dtype=bool)
            if cand_zero and bool(np.all(ref_zero)):
                continue

            one_zero = (~ref_zero) if cand_zero else ref_zero
            valid = ~(both_zero | one_zero)
            unit_norm = np.zeros(n_refs, dtype=float)
            unit_norm[one_zero] = 1.0
            if np.any(valid):
                unit_norm[valid] = np.sum(diff_slice[valid], axis=1) / ref_sums[valid]

            cum_diffs += (weight * frac) * unit_norm
            unit_max = np.where(both_zero, 0.0, np.max(diff_slice, axis=1))
            max_diffs = np.maximum(max_diffs, unit_max)

        return cum_diffs + _DIVERSITY_MAX_DIFF_WEIGHT * (max_diffs / bond_scale)

    def _pair_reference_dissimilarity(
        self,
        cand_atoms: Atoms,
        cand_desc: np.ndarray,
        cand_layout: DescriptorLayout,
        cand_meta: list[tuple[int, int, float, float]],
        bond_scale: float,
        ref: Atoms,
        *,
        ref_idx: int | None = None,
    ) -> float:
        """Single-reference dissimilarity matching the vectorized ``score()`` formula."""
        cached = self._ragged_ref_cache.get(ref_idx) if ref_idx is not None else None
        if cached is not None:
            ref_desc, ref_layout = cached
        else:
            ref_desc, ref_layout = self._atoms_to_descriptor_with_layout(ref)
            if ref_idx is not None:
                self._ragged_ref_cache[ref_idx] = (ref_desc, ref_layout)
        if ref_layout != cand_layout or len(ref_desc) != len(cand_desc):
            cum_diff, max_diff = self.comparator.get_differences(cand_atoms, ref)
            return float(
                cum_diff + _DIVERSITY_MAX_DIFF_WEIGHT * (max_diff / bond_scale)
            )
        if len(cand_desc) == 0:
            return 0.0
        return float(
            self._score_against_ref_matrix(
                cand_desc, ref_desc[None, :], cand_meta, bond_scale
            )[0]
        )

    @overload
    def _score_pairwise(
        self, atoms: Atoms, *, return_none_on_error: Literal[False] = False
    ) -> float: ...

    @overload
    def _score_pairwise(
        self, atoms: Atoms, *, return_none_on_error: Literal[True]
    ) -> float | None: ...

    def _score_pairwise(
        self, atoms: Atoms, *, return_none_on_error: bool = False
    ) -> float | None:
        """Fallback pairwise scoring for empty or ragged reference sets."""
        if not self.reference_structures:
            return 0.0

        try:
            bond_scale = self._mean_bond_diameter(atoms)
            cand_desc, cand_layout = self._atoms_to_descriptor_with_layout(atoms)
            cand_meta = self._unit_slices_metadata(atoms, cand_layout)
        except SCGORuntimeError:
            raise
        except (SCGOValidationError, IndexError, ValueError, RuntimeError) as exc:
            logger.warning(
                "Failed to extract diversity descriptor in fallback: %s", exc
            )
            return None if return_none_on_error else 0.0
        dissimilarities = []
        for ref_idx, ref in enumerate(self.reference_structures):
            if len(atoms) != len(ref):
                logger.debug(
                    "Skipping reference with mismatched atom count (%d vs %d) in diversity fallback",
                    len(atoms),
                    len(ref),
                )
                continue
            try:
                dissimilarity = self._pair_reference_dissimilarity(
                    atoms,
                    cand_desc,
                    cand_layout,
                    cand_meta,
                    bond_scale,
                    ref,
                    ref_idx=ref_idx,
                )
            except SCGORuntimeError:
                raise
            except (SCGOValidationError, IndexError, ValueError, RuntimeError) as exc:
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
        atoms_copy = copy_atoms(atoms)
        if self._ragged:
            self.reference_structures.append(atoms_copy)
            return

        new_desc, new_layout = self._atoms_to_descriptor_with_layout(atoms_copy)
        self.reference_structures.append(atoms_copy)

        if self._ref_layout is None:
            self._ref_layout = new_layout
            self._pending_rows.append(new_desc)
            self._invalidate_ref_stats()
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
            self._ref_count = 0
            self._ref_layout = None
            self._pending_rows.clear()
            self._invalidate_ref_stats()
            return

        self._pending_rows.append(new_desc)
        self._invalidate_ref_stats()

    def __len__(self) -> int:
        """Return number of reference structures.

        Returns:
            Number of reference structures.
        """
        return len(self.reference_structures)
