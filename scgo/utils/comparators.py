"""Structural comparison tools for atomic clusters.

This module provides comparators for determining if two cluster structures are
geometrically equivalent, based on sorted interatomic distance analysis as
described in Vilhelmsen and Hammer, PRL 108, 126101 (2012).

Structures may optionally be compared in a **block-aware** mode: the atoms are
partitioned into role blocks (``mobile_slab`` / ``deposit`` / ``adsorbate``)
whose intra-block fingerprints are combined with configurable weights, and
cross-block element-pair distance lists capture binding geometry (e.g. an
adsorbate registry on top of relaxed slab layers) that pure intra-element
fingerprints cannot see.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atoms
from scipy.spatial.distance import cdist as _cdist
from scipy.spatial.distance import pdist as _pdist

from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_PAIR_COR_BOND_FRACTION,
    DEFAULT_PAIR_COR_MAX,
    DEFAULT_TS_PAIR_COR_BOND_FRACTION,
    SUPPORTED_CLUSTER_PAIR_COR_BOND_FRACTION,
    is_auto_sentinel,
)
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.metadata.atoms import get_tag
from scgo.utils.geometry_math import pairwise_distances, triu_indices_cached
from scgo.utils.validation import (
    extract_fixatoms_indices,
    validate_int_bounds,
    validate_positive,
)

_SORTED_DIST_FP_ATTR_KEY = "_scgo_sorted_dist_fp_cache"
_BLOCK_FP_SLOT_PREFIX = "blocks"

BLOCK_ROLES: tuple[str, ...] = ("mobile_slab", "deposit", "adsorbate")
"""Canonical role names for block-aware structure comparison."""


def _validate_block_role(role: str) -> str:
    role_s = str(role)
    if role_s not in BLOCK_ROLES:
        raise SCGOValidationError(
            f"Unknown comparator block role {role!r}; expected one of "
            f"{list(BLOCK_ROLES)}."
        )
    return role_s


def _validate_non_negative_weight(name: str, weight: Any) -> float:
    try:
        validate_positive(name, weight, strict=False)
    except SCGOValidationError as exc:
        raise SCGOValidationError(
            f"{name} must be a non-negative finite float, got {weight!r}."
        ) from exc
    return float(weight)


def _same_atomic_composition(nums1: np.ndarray, nums2: np.ndarray) -> bool:
    """Fast composition equality check without Python ``Counter`` overhead."""
    if len(nums1) != len(nums2):
        return False
    if np.array_equal(nums1, nums2):
        return True
    return bool(np.array_equal(np.sort(nums1), np.sort(nums2)))


@dataclass(frozen=True)
class ComparatorBlock:
    """A named group of atom indices for block-aware comparison."""

    role: str
    """One of :data:`BLOCK_ROLES`."""

    indices: tuple[int, ...]
    """Strictly increasing atom indices into the full Atoms object."""

    def __post_init__(self) -> None:
        _validate_block_role(self.role)
        idx = tuple(int(i) for i in self.indices)
        if not idx or any(b <= a for a, b in itertools.pairwise(idx)) or idx[0] < 0:
            raise SCGOValidationError(
                f"ComparatorBlock indices must be non-empty and strictly "
                f"increasing non-negative integers, got {self.indices!r}."
            )
        object.__setattr__(self, "indices", idx)

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True)
class ComparatorBlocks:
    """Ordered, disjoint role blocks used by block-aware comparison."""

    blocks: tuple[ComparatorBlock, ...]
    _signature: str = field(init=False, repr=False, compare=False)
    _idx_arrays: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)
    _union_idx: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.blocks:
            raise SCGOValidationError("ComparatorBlocks requires at least one block.")
        roles = [b.role for b in self.blocks]
        if len(set(roles)) != len(roles):
            raise SCGOValidationError(
                f"ComparatorBlocks roles must be unique, got {roles!r}."
            )
        seen: set[int] = set()
        parts: list[str] = []
        idx_arrays: list[np.ndarray] = []
        for block in self.blocks:
            overlap = seen.intersection(block.indices)
            if overlap:
                raise SCGOValidationError(
                    f"ComparatorBlocks overlap at indices {sorted(overlap)[:5]}..."
                )
            seen.update(block.indices)
            idx = block.indices
            if idx[-1] - idx[0] + 1 == len(idx):
                span = f"{idx[0]}-{idx[-1]}"
            else:
                span = ",".join(str(i) for i in idx)
            parts.append(f"{block.role}:{span}")
            arr = np.asarray(idx, dtype=int)
            arr.setflags(write=False)
            idx_arrays.append(arr)
        union_idx = np.concatenate(idx_arrays)
        union_idx.setflags(write=False)
        object.__setattr__(self, "_signature", ";".join(parts))
        object.__setattr__(self, "_idx_arrays", tuple(idx_arrays))
        object.__setattr__(self, "_union_idx", union_idx)

    @classmethod
    def from_ranges(cls, ranges: Sequence[tuple[str, int, int]]) -> ComparatorBlocks:
        """Build contiguous blocks from ``(role, start, stop)`` triples."""
        return cls(
            blocks=tuple(
                ComparatorBlock(role=str(role), indices=tuple(range(start, stop)))
                for role, start, stop in ranges
            )
        )

    def signature(self) -> str:
        """Stable string identity for fingerprint cache slotting."""
        return self._signature


def _block_unit_sort_key(key: tuple) -> tuple:
    """Canonical ordering for fingerprint unit keys (stable descriptors)."""
    kind_rank = 0 if key[0] == "intra" else 1
    return (kind_rank, *key[1:])


def iter_ordered_units(
    units: dict[tuple, np.ndarray],
) -> list[tuple[tuple, np.ndarray]]:
    """Return fingerprint units in canonical order (intra before cross)."""
    return sorted(units.items(), key=lambda item: _block_unit_sort_key(item[0]))


def _sorted_dist_cache_slot(
    *,
    index_start: int,
    index_stop: int,
    mic: bool,
) -> str:
    """Stable, serializable cache slot key for ``atoms.info`` storage."""
    return f"{int(index_start)}:{int(index_stop)}|{int(bool(mic))}"


def _validate_n_top(n_top: int | None) -> int:
    """Validate ``n_top`` (``None`` or ``0`` = all atoms; rejects bool/negative/non-int)."""
    if n_top is None:
        return 0
    return validate_int_bounds("n_top", n_top, min_val=0)


def _resolve_fingerprint_window(
    n_atoms: int,
    *,
    n_top: int | None = 0,
    index_start: int | None = None,
    index_stop: int | None = None,
) -> tuple[int, int]:
    """Return ``[start, stop)`` atom indices for a fingerprint window."""
    if index_start is not None or index_stop is not None:
        start = 0 if index_start is None else int(index_start)
        stop = n_atoms if index_stop is None else int(index_stop)
        if start < 0 or stop > n_atoms or start > stop:
            raise SCGOValidationError(
                f"Invalid fingerprint window [{start}, {stop}) for {n_atoms} atoms."
            )
        return start, stop
    n_top_i = _validate_n_top(n_top)
    if 0 < n_top_i < n_atoms:
        return n_atoms - n_top_i, n_atoms
    return 0, n_atoms


def _get_sorted_dist_cache_store(atoms: Atoms) -> dict[str, dict]:
    """Return mutable in-memory cache store attached to the Atoms object.

    The heavy fingerprint data lives exclusively on a private attribute instead
    of ``atoms.info`` so exports (e.g. extxyz) and DB copies are never polluted
    by transient memoization state.
    """
    existing = getattr(atoms, _SORTED_DIST_FP_ATTR_KEY, None)
    if not isinstance(existing, dict):
        existing = {}
        setattr(atoms, _SORTED_DIST_FP_ATTR_KEY, existing)
    return existing


def _hash_contiguous_bytes(arr: np.ndarray) -> int:
    """Hash raw array bytes without extra dtype conversion copies."""
    c_arr = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
    return hash(c_arr.tobytes())


def _sorted_dist_content_key(
    atoms: Atoms,
    *,
    mic: bool,
    index_start: int | None = None,
    index_stop: int | None = None,
    indices: np.ndarray | None = None,
) -> tuple:
    """Build a content key over only the compared atoms so frozen slabs are not hashed."""
    raw_pos = atoms.arrays["positions"]
    raw_num = atoms.arrays["numbers"]
    if indices is not None:
        pos_view = raw_pos[indices]
        num_view = raw_num[indices]
    elif index_start is not None or index_stop is not None:
        pos_view = raw_pos[index_start:index_stop]
        num_view = raw_num[index_start:index_stop]
    else:
        pos_view = raw_pos
        num_view = raw_num
    positions = (
        pos_view
        if pos_view.dtype == np.float64 and pos_view.flags.c_contiguous
        else np.ascontiguousarray(pos_view, dtype=np.float64)
    )
    key: tuple = (
        _hash_contiguous_bytes(positions),
        _hash_contiguous_bytes(num_view),
        num_view.dtype.str,
        bool(mic),
    )
    if mic:
        cell_raw = atoms.cell.array
        cell = (
            cell_raw
            if cell_raw.dtype == np.float64 and cell_raw.flags.c_contiguous
            else np.ascontiguousarray(cell_raw, dtype=np.float64)
        )
        pbc = tuple(bool(x) for x in atoms.pbc)
        key = (*key, _hash_contiguous_bytes(cell), pbc)
    return key


def _cached_fingerprint(
    cached: Any,
    *,
    content_key: tuple,
    payload_key: str,
) -> dict | None:
    """Return a cached fingerprint only when its byte content key matches."""
    if not isinstance(cached, dict):
        return None
    payload = cached.get(payload_key)
    if not isinstance(payload, dict) or cached.get("content_key") != content_key:
        return None
    return payload


_MAX_ATOMS_FP_SLOTS: int = 16


def _memoized_fingerprint(
    atoms: Atoms,
    *,
    slot: str,
    mic: bool,
    payload_key: str,
    compute: Callable[[], dict],
    index_start: int | None = None,
    index_stop: int | None = None,
    indices: np.ndarray | None = None,
) -> dict:
    """Return a cached fingerprint payload, computing and storing on miss."""
    fp_store = _get_sorted_dist_cache_store(atoms)
    content_key = _sorted_dist_content_key(
        atoms,
        mic=mic,
        index_start=index_start,
        index_stop=index_stop,
        indices=indices,
    )
    cached = _cached_fingerprint(
        fp_store.get(slot),
        content_key=content_key,
        payload_key=payload_key,
    )
    if cached is not None:
        return cached
    payload = compute()
    if slot not in fp_store and len(fp_store) >= _MAX_ATOMS_FP_SLOTS:
        fp_store.pop(next(iter(fp_store)))
    fp_store[slot] = {
        "content_key": content_key,
        payload_key: payload,
    }
    return payload


def _block_unit_pair_fraction(
    key: tuple,
    unit_len: int,
    block_sizes: Sequence[int],
) -> float:
    """Return the fraction of pairs in a block (or block pair) represented by one unit."""
    if key[0] == "intra":
        bi = int(key[1])
        n_block = int(block_sizes[bi])
        total_pairs = max(n_block * (n_block - 1) // 2, 1)
        return float(unit_len) / float(total_pairs)
    bi, bj = int(key[1]), int(key[2])
    total_pairs = max(int(block_sizes[bi]) * int(block_sizes[bj]), 1)
    return float(unit_len) / float(total_pairs)


def _block_unit_weight(
    key: tuple,
    blocks: ComparatorBlocks,
    *,
    role_weight: Callable[[str], float],
    cross_weight: float,
) -> float:
    """Intra/cross unit weight used by block comparator and diversity scorer."""
    if key[0] == "intra":
        _, bi, _z1, _z2 = key
        return float(role_weight(blocks.blocks[bi].role))
    _, bi, bj, _zi, _zj = key
    return float(cross_weight) * math.sqrt(
        float(role_weight(blocks.blocks[bi].role))
        * float(role_weight(blocks.blocks[bj].role))
    )


_DISTANCE_SUM_EPS = 1e-10


def _distance_list_mismatch(
    c1: np.ndarray,
    c2: np.ndarray,
) -> tuple[float, float] | None:
    """``(sum|Δ| / min(sums), max|Δ|)`` for one distance list.

    ``None`` when the list is empty or both sums are ~0. A one-sided collapse
    is ``(1.0, max|Δ|)``.
    """
    if len(c1) == 0:
        return None
    sum1 = float(np.sum(c1))
    sum2 = float(np.sum(c2))
    if sum1 <= _DISTANCE_SUM_EPS and sum2 <= _DISTANCE_SUM_EPS:
        return None
    abs_d = np.abs(c1 - c2)
    max_abs = float(np.max(abs_d))
    if sum1 <= _DISTANCE_SUM_EPS or sum2 <= _DISTANCE_SUM_EPS:
        return 1.0, max_abs
    return float(np.sum(abs_d)) / min(sum1, sum2), max_abs


def _intra_species_distances(
    positions: np.ndarray,
    numbers: np.ndarray,
    *,
    full_mic_d: np.ndarray | None = None,
    offset: int = 0,
) -> tuple[list[int], dict[int, np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Compute per-species-pair sorted intra-block distances (Euclidean or sliced MIC)."""
    unique_zs = [int(z) for z in np.unique(numbers)]
    idx_by_z = {z: np.flatnonzero(numbers == z) for z in unique_zs}
    pairs: dict[tuple[int, int], np.ndarray] = {}
    for pos_i, z1 in enumerate(unique_zs):
        idx_i = idx_by_z[z1]
        if idx_i.size == 0:
            continue
        if idx_i.size >= 2:
            if full_mic_d is not None:
                u_i = idx_i + offset
                sub = full_mic_d[np.ix_(u_i, u_i)]
                pairs[(z1, z1)] = np.sort(sub[triu_indices_cached(u_i.size)])
            else:
                pairs[(z1, z1)] = np.sort(
                    np.asarray(_pdist(positions[idx_i]), dtype=np.float64)
                )
        for z2 in unique_zs[pos_i + 1 :]:
            idx_j = idx_by_z[z2]
            if idx_j.size == 0:
                continue
            if full_mic_d is not None:
                pairs[(z1, z2)] = np.sort(
                    full_mic_d[np.ix_(idx_i + offset, idx_j + offset)].ravel()
                )
            else:
                pairs[(z1, z2)] = np.sort(
                    np.asarray(
                        _cdist(positions[idx_i], positions[idx_j]).ravel(),
                        dtype=np.float64,
                    )
                )
    return unique_zs, idx_by_z, pairs


def _compute_sorted_dist_list(
    atoms: Atoms,
    mic: bool,
    *,
    index_start: int | None = None,
    index_stop: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Compute per-element-pair sorted distance fingerprints without using the cache.

    Keys are ``(z_i, z_j)`` with ``z_i <= z_j`` so both homonuclear and
    heteronuclear distances are captured. When ``index_start``/``index_stop``
    are set they define the atom slice (NumPy views, not an Atoms slice).
    """
    all_pos = atoms.arrays["positions"]
    all_numbers = atoms.arrays["numbers"]
    start, stop = _resolve_fingerprint_window(
        len(atoms),
        index_start=index_start,
        index_stop=index_stop,
    )
    if start == 0 and stop == len(atoms):
        positions_arr = all_pos
        numbers = all_numbers
    else:
        positions_arr = all_pos[start:stop]
        numbers = all_numbers[start:stop]

    # Honor ``mic`` literally when PBC is present; skip MIC matrix when non-periodic.
    effective_mic = bool(mic) and bool(np.any(atoms.pbc))
    all_d = (
        pairwise_distances(
            positions_arr, cell=atoms.cell.array, pbc=atoms.pbc, use_mic=True
        )
        if effective_mic
        else None
    )
    _, _, pair_cor = _intra_species_distances(positions_arr, numbers, full_mic_d=all_d)
    return pair_cor


def get_sorted_dist_list(
    atoms: Atoms,
    mic: bool = False,
    *,
    n_top: int = 0,
    index_start: int | None = None,
    index_stop: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Calculates a dictionary of sorted interatomic distances for an Atoms object.

    This utility method is used to generate a structural fingerprint of a cluster
    by calculating all interatomic distances for each element pair ``(z_i, z_j)``
    with ``z_i <= z_j`` and sorting them.

    Results are cached on the Atoms object and invalidated when positions,
    numbers, or (for MIC) cell/PBC change. A hit requires the geometry byte hash.

    The cache is keyed by ``(start:stop, mic)`` so different subsets of the same
    structure can coexist in the cache without evicting each other.

    Args:
        atoms: The Atoms object for which to calculate the distances.
        mic: Whether to use the minimum image convention for periodic systems.
            Defaults to False.
        n_top: Number of trailing atoms to fingerprint.  When ``0`` (default)
            or ``>= len(atoms)`` all atoms are used.  Ignored when
            ``index_start``/``index_stop`` are given.
        index_start: Optional inclusive start of an absolute index window.
        index_stop: Optional exclusive stop of an absolute index window.

    Returns:
        A dictionary where keys are atomic-number pair tuples ``(z_i, z_j)``
        with ``z_i <= z_j`` and values are sorted 1D numpy arrays of interatomic
        distances for that element pair.
    """
    mic_b = bool(mic)
    start, stop = _resolve_fingerprint_window(
        len(atoms),
        n_top=n_top,
        index_start=index_start,
        index_stop=index_stop,
    )
    cache_key = _sorted_dist_cache_slot(index_start=start, index_stop=stop, mic=mic_b)

    # Cache entries are keyed by slot so different windows don't collide.
    return _memoized_fingerprint(
        atoms,
        slot=cache_key,
        mic=mic_b,
        payload_key="pair_cor",
        index_start=start,
        index_stop=stop,
        compute=lambda: _compute_sorted_dist_list(
            atoms,
            mic=mic_b,
            index_start=start,
            index_stop=stop,
        ),
    )


def _compute_block_distance_units(
    atoms: Atoms,
    mic: bool,
    blocks: ComparatorBlocks,
) -> dict[tuple, np.ndarray]:
    """Compute per-unit sorted distance fingerprints for block-aware comparison.

    Under ``mic=True``, computes a single MIC distance matrix over the union of
    block indices rather than issuing separate MIC calls per species pair.
    """
    positions = atoms.arrays["positions"]
    numbers = atoms.arrays["numbers"]
    pbc = tuple(bool(x) for x in atoms.pbc)
    effective_mic = bool(mic) and any(pbc)
    cell = atoms.cell.array if effective_mic else None

    block_indices = blocks._idx_arrays
    sub_positions = [positions[idx] for idx in block_indices]
    sub_numbers = [numbers[idx] for idx in block_indices]

    # When MIC is active, build one distance matrix over the concatenated block
    # atoms (blocks are pairwise disjoint) and slice per-species subsets from it.
    full_mic_d: np.ndarray | None = None
    block_offsets: list[int] = []
    if effective_mic:
        off = 0
        for idx in block_indices:
            block_offsets.append(off)
            off += len(idx)
        union_pos = (
            np.concatenate(sub_positions, axis=0)
            if sub_positions
            else np.zeros((0, 3), dtype=float)
        )
        if len(union_pos) > 0:
            full_mic_d = pairwise_distances(union_pos, cell=cell, pbc=pbc, use_mic=True)

    units: dict[tuple, np.ndarray] = {}
    unique_zs_per_block: list[list[int]] = []
    idx_by_z_per_block: list[dict[int, np.ndarray]] = []
    for bi in range(len(blocks.blocks)):
        off_i = block_offsets[bi] if full_mic_d is not None else 0
        unique_zs, idx_by_z, intra_pairs = _intra_species_distances(
            sub_positions[bi], sub_numbers[bi], full_mic_d=full_mic_d, offset=off_i
        )
        unique_zs_per_block.append(unique_zs)
        idx_by_z_per_block.append(idx_by_z)
        for (z1, z2), arr in intra_pairs.items():
            units[("intra", bi, z1, z2)] = arr
    for bi in range(len(blocks.blocks)):
        idx_by_zi = idx_by_z_per_block[bi]
        off_i = block_offsets[bi] if full_mic_d is not None else 0
        for bj in range(bi + 1, len(blocks.blocks)):
            idx_by_zj = idx_by_z_per_block[bj]
            off_j = block_offsets[bj] if full_mic_d is not None else 0
            for zi in unique_zs_per_block[bi]:
                idx_i = idx_by_zi[zi]
                for zj in unique_zs_per_block[bj]:
                    idx_j = idx_by_zj[zj]
                    if full_mic_d is not None:
                        units[("cross", bi, bj, zi, zj)] = np.sort(
                            full_mic_d[np.ix_(idx_i + off_i, idx_j + off_j)].ravel()
                        )
                    else:
                        units[("cross", bi, bj, zi, zj)] = np.sort(
                            np.asarray(
                                _cdist(
                                    sub_positions[bi][idx_i], sub_positions[bj][idx_j]
                                ).ravel(),
                                dtype=np.float64,
                            )
                        )
    return units


def _block_units_cache_slot(blocks: ComparatorBlocks, mic: bool) -> str:
    return f"{_BLOCK_FP_SLOT_PREFIX}:{blocks.signature()}|{int(bool(mic))}"


def get_block_distance_units(
    atoms: Atoms,
    mic: bool,
    blocks: ComparatorBlocks,
) -> dict[tuple, np.ndarray]:
    """Compute (and cache) block-aware distance fingerprint units for ``atoms``.

    Results are cached alongside the legacy fingerprints on ``atoms``, keyed by
    the block signature and ``mic`` so different partitions can coexist. A hit
    requires the geometry byte hash.
    """
    mic_b = bool(mic)
    slot = _block_units_cache_slot(blocks, mic_b)
    return _memoized_fingerprint(
        atoms,
        slot=slot,
        mic=mic_b,
        payload_key="units",
        indices=blocks._union_idx,
        compute=lambda: _compute_block_distance_units(atoms, mic_b, blocks),
    )


def _get_mobile_atom_indices(atoms: Atoms) -> np.ndarray:
    """Return indices for atoms not constrained by ``FixAtoms`` (fallback: all)."""
    n_atoms = len(atoms)
    fixed = extract_fixatoms_indices(atoms)
    if not fixed or len(fixed) >= n_atoms:
        return np.arange(n_atoms, dtype=int)
    fixed_mask = np.zeros(n_atoms, dtype=bool)
    fixed_mask[list(fixed)] = True
    return np.flatnonzero(~fixed_mask).astype(int, copy=False)


def _nan_max(a: float, b: float) -> float:
    """NaN-propagating maximum of two floats."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _resolve_n_slab_metadata(a1: Atoms, a2: Atoms) -> int | None:
    """Read a shared ``n_slab_atoms`` partition from structure tags, if present.

    Returns the integer slab count when both structures agree on a positive
    ``n_slab_atoms < len(a1)`` tag. For bare-surface structures where
    ``n_slab_atoms == len(a1)``, returns ``None`` so ``FixAtoms`` governs the
    mobile slab layers (or falls back to shared ``n_fixed_slab_atoms`` if no
    ``FixAtoms`` constraints are attached).
    """
    n1 = get_tag(a1, "n_slab_atoms", None)
    n2 = get_tag(a2, "n_slab_atoms", None)
    if n1 is None and n2 is None:
        return None
    try:
        n1_i = int(n1) if n1 is not None else None
        n2_i = int(n2) if n2 is not None else None
    except (TypeError, ValueError):
        return None
    if n1_i is not None and n2_i is not None and n1_i != n2_i:
        return None
    resolved = n1_i if n1_i is not None else n2_i
    if resolved is None or resolved <= 0:
        return None
    if resolved >= len(a1):
        if resolved == len(a1) and not (
            extract_fixatoms_indices(a1) or extract_fixatoms_indices(a2)
        ):
            f1 = get_tag(a1, "n_fixed_slab_atoms", None)
            f2 = get_tag(a2, "n_fixed_slab_atoms", None)
            try:
                f1_i = int(f1) if f1 is not None else None
                f2_i = int(f2) if f2 is not None else None
            except (TypeError, ValueError):
                return None
            if f1_i is not None and f2_i is not None and f1_i != f2_i:
                return None
            n_fixed = f1_i if f1_i is not None else f2_i
            if n_fixed is not None and 0 < n_fixed < len(a1):
                return n_fixed
        return None
    return resolved


def get_shared_mobile_atom_indices(
    a1: Atoms,
    a2: Atoms,
    *,
    n_slab: int | None = None,
) -> np.ndarray:
    """Return index set suitable for comparing two structures.

    When ``n_slab`` is set (e.g. from :class:`~scgo.surface.config.SurfaceSystemConfig`
    at TS time), indices ``n_slab:`` are used on both structures. This is the
    authoritative partition for surface workflows and does not require
    ``FixAtoms`` or stored ``n_slab_atoms`` metadata on loaded minima.

    When ``n_slab`` is ``None``, a stored ``n_slab_atoms`` tag (from
    ``key_value_pairs`` metadata on either structure) provides the same
    surface/adsorbate partition when ``FixAtoms`` constraints are absent.
    Otherwise the intersection of mobile (non-``FixAtoms``) indices is used.
    Raises if the chosen set is empty.
    """
    if len(a1) != len(a2):
        raise SCGOValidationError(
            f"The two configurations must have the same number of atoms: {len(a1)} vs {len(a2)}",
        )

    if n_slab is None:
        n_slab = _resolve_n_slab_metadata(a1, a2)

    if n_slab is not None:
        n_slab_i = int(n_slab)
        if n_slab_i < 0 or n_slab_i >= len(a1):
            raise SCGOValidationError(
                f"n_slab={n_slab_i} invalid for structure comparison (len={len(a1)})."
            )
        return np.arange(n_slab_i, len(a1), dtype=int)

    idx1 = _get_mobile_atom_indices(a1)
    idx2 = _get_mobile_atom_indices(a2)
    shared = np.intersect1d(idx1, idx2, assume_unique=False)
    if shared.size == 0:
        raise SCGOValidationError("No shared mobile atoms across endpoints.")
    return shared.astype(int, copy=False)


def validate_block_weights_have_active_pairs(
    blocks: ComparatorBlocks,
    role_weight: Callable[[str], float],
    cross_weight: float,
) -> None:
    """Reject block weights that zero all blocks or yield zero realized distance pairs."""
    positive_blocks = [b for b in blocks.blocks if role_weight(b.role) > 0.0]
    if not positive_blocks:
        raise SCGOValidationError(
            "Comparator block weights yield zero weighted distance pairs: "
            "at least one block must have weight > 0."
        )
    total_atoms = sum(len(b.indices) for b in blocks.blocks)
    if total_atoms < 2:
        return
    has_intra = any(len(b.indices) >= 2 for b in positive_blocks)
    has_cross = float(cross_weight) > 0.0 and len(positive_blocks) >= 2
    if not (has_intra or has_cross):
        raise SCGOValidationError(
            "Comparator block weights yield zero weighted distance pairs; "
            "at least one block with >=2 atoms must have weight > 0 or "
            "cross_weight > 0 with at least two positively weighted blocks."
        )


class PureInteratomicDistanceComparator:
    """A structural comparator based on sorted interatomic distances.

    This class implements the comparison criteria described in
    L.B. Vilhelmsen and B. Hammer, PRL, 108, 126101 (2012),
    but without considering energy differences. It is used to determine if two
    cluster geometries are structurally equivalent.

    Args:
        n_top: The number of atoms from the top of the Atoms object to include
            in the comparison. If None or 0, all atoms are used. Defaults to None.
        tol: The tolerance for the cumulative structural difference (eq. 2 in
            the reference paper). Defaults to `DEFAULT_COMPARATOR_TOL`.
        pair_cor_max: The tolerance for the maximum single interatomic distance
            difference (eq. 3 in the reference paper). Defaults to `DEFAULT_PAIR_COR_MAX`.
        mic: Whether to use the minimum image convention when calculating
            distances. Defaults to False. Honored literally even when the cell
            has PBC (does not auto-enable MIC from ``atoms.pbc``). Set True for
            adsorbates on periodic slabs via
            :func:`scgo.system_types.resolve_structure_mic`.
        blocks: Optional :class:`ComparatorBlocks` partition enabling weighted,
            block-aware comparison (see :meth:`get_differences`). When ``None``
            the legacy trailing-``n_top`` window comparison is used.
        component_weights: Optional per-role weights applied to intra-block
            cumulative differences; missing roles default to 1.0. A weight of
            ``0`` fully excludes a block (including its cross terms).
        cross_weight: Base weight for cross-block cumulative differences; each
            cross unit is scaled by ``sqrt(w_i * w_j)`` of its endpoint role
            weights (ignored without ``blocks``).
        index_start: Optional inclusive start of an absolute comparison window
            (overrides trailing ``n_top`` when set with ``index_stop``).
        index_stop: Optional exclusive stop of an absolute comparison window.
    """

    def __init__(
        self,
        n_top: int | None = None,
        tol: float = DEFAULT_COMPARATOR_TOL,
        pair_cor_max: float = DEFAULT_PAIR_COR_MAX,
        mic: bool = False,
        blocks: ComparatorBlocks | None = None,
        component_weights: Mapping[str, float] | None = None,
        cross_weight: float = DEFAULT_CROSS_WEIGHT,
        index_start: int | None = None,
        index_stop: int | None = None,
    ):
        validate_positive("comparator_tol", tol, strict=True)
        self.tol = float(tol)
        validate_positive("comparator_pair_cor_max", pair_cor_max, strict=True)
        self.pair_cor_max = float(pair_cor_max)
        self.n_top = _validate_n_top(n_top)
        self.mic = mic
        self.index_start = (
            validate_int_bounds("index_start", index_start, min_val=0)
            if index_start is not None
            else None
        )
        self.index_stop = (
            validate_int_bounds("index_stop", index_stop, min_val=0)
            if index_stop is not None
            else None
        )
        if (
            self.index_start is not None
            and self.index_stop is not None
            and self.index_start > self.index_stop
        ):
            raise SCGOValidationError(
                f"index_start ({self.index_start}) must be <= index_stop ({self.index_stop})."
            )
        self.blocks = blocks
        self.cross_weight = _validate_non_negative_weight("cross_weight", cross_weight)
        self.component_weights: dict[str, float] = {}
        if self.blocks is not None:
            present_roles = {block.role for block in self.blocks.blocks}
            for role, weight in (component_weights or {}).items():
                _validate_block_role(role)
                weight_f = _validate_non_negative_weight(
                    f"Comparator weight for role {role!r}", weight
                )
                if role not in present_roles:
                    raise SCGOValidationError(
                        f"Comparator weight given for role {role!r} which is "
                        f"not among the provided blocks {sorted(present_roles)}."
                    )
                self.component_weights[role] = weight_f
            validate_block_weights_have_active_pairs(
                self.blocks, self.role_weight, self.cross_weight
            )
            active = tuple(
                b for b in self.blocks.blocks if self.role_weight(b.role) > 0.0
            )
            self._active_blocks: ComparatorBlocks | None = (
                self.blocks
                if not active or len(active) == len(self.blocks.blocks)
                else ComparatorBlocks(active)
            )
        elif component_weights:
            raise SCGOValidationError(
                "component_weights requires blocks to be set on the comparator."
            )
        else:
            self._active_blocks = None

    def role_weight(self, role: str) -> float:
        """Return the configured non-negative weight for comparator block ``role``."""
        if not self.component_weights:
            return 1.0
        return float(self.component_weights.get(role, 1.0))

    def active_atom_count(self, n_atoms: int) -> int:
        """Return the number of atoms actively participating in comparison."""
        if self.blocks is not None:
            return sum(
                len(b.indices)
                for b in self.blocks.blocks
                if self.role_weight(b.role) > 0.0
            )
        if (
            self.n_top > 0
            or self.index_start is not None
            or self.index_stop is not None
        ):
            start, stop = _resolve_fingerprint_window(
                n_atoms,
                n_top=self.n_top,
                index_start=self.index_start,
                index_stop=self.index_stop,
            )
            return stop - start
        return n_atoms

    def looks_like(self, a1: Atoms, a2: Atoms) -> bool:
        """Determines if two structures are structurally similar.

        This method calculates the structural differences using `get_differences`
        and returns True if both the cumulative and maximum differences are
        below their respective tolerances.

        Args:
            a1: The first Atoms object.
            a2: The second Atoms object.

        Returns:
            True if the structures are considered similar, False otherwise.
            Structures with different compositions are never similar (False).
        """
        cum_diff, max_diff = self.get_differences(a1, a2)

        return cum_diff < self.tol and max_diff < self.pair_cor_max

    def get_differences(self, a1: Atoms, a2: Atoms) -> tuple[float, float]:
        """Compute cumulative and maximum structural differences between two Atoms.

        Differences are based on their sorted interatomic distances and do not
        depend on argument order.

        Args:
            a1: The first Atoms object.
            a2: The second Atoms object.

        Returns:
            A tuple containing (cumulative_difference, max_difference).

        Raises:
            SCGOValidationError: If the two Atoms objects do not have the same
                number of atoms.
        """
        if len(a1) != len(a2):
            raise SCGOValidationError(
                "The two configurations must have the same number of atoms",
            )

        if self.blocks is not None:
            return self.__compare_block_structure__(a1, a2)
        return self.__compare_structure__(a1, a2)

    def __compare_block_structure__(self, a1: Atoms, a2: Atoms) -> tuple[float, float]:
        """Block-aware structural comparison.

        Each intra-block unit ``("intra", bi, z1, z2)`` contributes its
        normalized cumulative difference scaled by its pair share
        ``len(c1) / total_pairs_in_block`` (matching :meth:`__compare_structure__`
        restricted to the block) times the role weight. Each cross-block unit
        carries an effective weight ``cross_weight * sqrt(w_i * w_j)`` of its
        endpoint role weights, so a block with weight ``0`` is fully excluded —
        both directly and through cross terms — while uniform weights reduce to
        ``cross_weight``. Both contributions are further scaled by the unit's
        pair share within its block or block pair. ``max_diff`` is the maximum
        single-distance difference across all non-excluded units.

        Structures whose per-block element counts differ are reported as a
        maximal non-match ``(inf, inf)``.
        """
        blocks = self.blocks
        if blocks is None:
            raise SCGOValidationError(
                "Block comparison requires comparator blocks to be configured."
            )
        n = len(a1)
        for block in blocks.blocks:
            if block.indices[-1] >= n:
                raise SCGOValidationError(
                    f"ComparatorBlock {block.role!r} index {block.indices[-1]} "
                    f"out of range for structures of length {n}."
                )
        idx_arrays = blocks._idx_arrays
        nums1 = a1.arrays["numbers"]
        nums2 = a2.arrays["numbers"]
        for i_arr in idx_arrays:
            if not _same_atomic_composition(nums1[i_arr], nums2[i_arr]):
                return (float("inf"), float("inf"))

        active_blocks = self._active_blocks or blocks
        units1 = get_block_distance_units(a1, mic=self.mic, blocks=active_blocks)
        units2 = get_block_distance_units(a2, mic=self.mic, blocks=active_blocks)

        block_sizes = [len(arr) for arr in active_blocks._idx_arrays]
        total_cum_diff = 0.0
        max_diff = 0.0
        for key, c1 in units1.items():
            c2 = units2.get(key)
            if c2 is None or len(c1) != len(c2):
                raise SCGOValidationError(
                    "Mismatch in number of distances being compared."
                )
            weight = _block_unit_weight(
                key,
                active_blocks,
                role_weight=self.role_weight,
                cross_weight=self.cross_weight,
            )
            if weight <= 0.0:
                continue
            frac = _block_unit_pair_fraction(key, len(c1), block_sizes)

            mismatch = _distance_list_mismatch(c1, c2)
            if mismatch is None:
                continue
            normalized, max_abs = mismatch
            total_cum_diff += weight * normalized * frac
            max_diff = _nan_max(max_diff, max_abs)

        return (total_cum_diff, max_diff)

    def __compare_structure__(self, a1: Atoms, a2: Atoms) -> tuple[float, float]:
        """Private method to perform the core structural comparison.

        Uses an absolute ``[index_start, index_stop)`` window when set, otherwise
        the trailing ``n_top`` atoms. Fingerprints use NumPy views so they are
        cached on the original ``Atoms`` object.

        Args:
            a1: The first Atoms object.
            a2: The second Atoms object.

        Returns:
            A tuple containing the cumulative difference and the maximum difference.
            Structures with different compositions (element *counts* included)
            are reported as a maximal non-match ``(inf, inf)`` rather than
            raising, so callers such as :meth:`looks_like` simply return False.
        """
        n = len(a1)
        start, stop = _resolve_fingerprint_window(
            n,
            n_top=self.n_top,
            index_start=self.index_start,
            index_stop=self.index_stop,
        )

        # Determine the compared subset's atom numbers (NumPy view, no copy).
        all_nums1 = a1.arrays["numbers"]
        all_nums2 = a2.arrays["numbers"]
        if start == 0 and stop == n:
            sub_nums1 = all_nums1
            sub_nums2 = all_nums2
        else:
            sub_nums1 = all_nums1[start:stop]
            sub_nums2 = all_nums2[start:stop]

        if not _same_atomic_composition(sub_nums1, sub_nums2):
            # Different compositions can never "look like" each other; report a
            # maximal difference instead of raising so population dedup and
            # diversity scoring keep working on mixed-composition pools.
            return (float("inf"), float("inf"))

        # Fingerprints are cached on the originals keyed by (start:stop, mic).
        p1 = get_sorted_dist_list(a1, mic=self.mic, index_start=start, index_stop=stop)
        p2 = get_sorted_dist_list(a2, mic=self.mic, index_start=start, index_stop=stop)
        numbers = sub_nums1
        total_pairs = max(len(numbers) * (len(numbers) - 1) // 2, 1)
        total_cum_diff = 0.0
        max_diff = 0.0

        for elem_pair, c1 in p1.items():
            c2 = p2[elem_pair]

            if len(c1) != len(c2):
                # This should not happen if compositions are the same
                raise SCGOValidationError(
                    "Mismatch in number of distances being compared."
                )

            mismatch = _distance_list_mismatch(c1, c2)
            if mismatch is None:
                continue
            normalized, max_abs = mismatch
            max_diff = _nan_max(max_diff, max_abs)

            total_cum_diff += normalized * float(len(c1)) / float(total_pairs)

        return (total_cum_diff, max_diff)


def resolve_pair_cor_max(
    value: float | str | None,
    *,
    symbols: Iterable[str] | None = None,
    supported_deposit: bool = False,
    ts_mode: bool = False,
) -> float:
    """Resolve ``pair_cor_max`` (Å) from an explicit float or radii-scaled ``'auto'``."""
    if is_auto_sentinel(value, include_none=True):
        bond_len = mean_covalent_bond_length(symbols or ())
        if ts_mode:
            fraction = DEFAULT_TS_PAIR_COR_BOND_FRACTION
        elif supported_deposit:
            fraction = SUPPORTED_CLUSTER_PAIR_COR_BOND_FRACTION
        else:
            fraction = DEFAULT_PAIR_COR_BOND_FRACTION
        return float(fraction * bond_len)
    validate_positive("comparator_pair_cor_max", value, strict=True)  # type: ignore[arg-type]
    return float(value)  # type: ignore[arg-type]


@dataclass(frozen=True)
class UniquenessSettings:
    """Geometry tolerances plus optional block-aware weighting knobs."""

    comparator_tol: float = DEFAULT_COMPARATOR_TOL
    comparator_pair_cor_max: float | str | None = "auto"
    component_weights: Mapping[str, float] | None = None
    cross_weight: float = DEFAULT_CROSS_WEIGHT


def uniqueness_settings_from_mapping(
    params: Mapping[str, Any] | None,
) -> UniquenessSettings:
    params = params or {}
    tol = params.get("comparator_tol")
    pair_cor = params.get("comparator_pair_cor_max")
    weights_raw = params.get("comparator_component_weights")
    weights: dict[str, float] | None = None
    if weights_raw is not None:
        if not isinstance(weights_raw, Mapping):
            raise SCGOValidationError(
                "comparator_component_weights must be a mapping or None, "
                f"got {type(weights_raw).__name__}."
            )
        weights = {}
        for role_raw, weight in weights_raw.items():
            role = _validate_block_role(str(role_raw))
            weights[role] = _validate_non_negative_weight(
                f"comparator_component_weights[{role!r}]", weight
            )
    cross_raw = params.get("comparator_cross_weight")
    cross_weight = (
        DEFAULT_CROSS_WEIGHT
        if cross_raw is None
        else _validate_non_negative_weight("comparator_cross_weight", cross_raw)
    )
    resolved_pair_cor: float | str | None
    if is_auto_sentinel(pair_cor, include_none=True):
        resolved_pair_cor = "auto"
    else:
        resolved_pair_cor = resolve_pair_cor_max(pair_cor)
    resolved_tol = DEFAULT_COMPARATOR_TOL if tol is None else tol
    validate_positive("comparator_tol", resolved_tol, strict=True)
    return UniquenessSettings(
        comparator_tol=float(resolved_tol),
        comparator_pair_cor_max=resolved_pair_cor,
        component_weights=weights,
        cross_weight=cross_weight,
    )


def create_geometry_comparator(
    *,
    n_top: int | None = None,
    mic: bool = False,
    settings: UniquenessSettings | None = None,
    blocks: ComparatorBlocks | None = None,
    symbols: Iterable[str] | None = None,
    supported_deposit: bool = False,
) -> PureInteratomicDistanceComparator:
    resolved = settings if settings is not None else UniquenessSettings()
    pair_cor = resolve_pair_cor_max(
        resolved.comparator_pair_cor_max,
        symbols=symbols,
        supported_deposit=supported_deposit,
    )
    return PureInteratomicDistanceComparator(
        n_top=n_top,
        tol=resolved.comparator_tol,
        pair_cor_max=pair_cor,
        mic=mic,
        blocks=blocks,
        component_weights=resolved.component_weights,
        cross_weight=resolved.cross_weight,
    )


class EnergyAndStructureComparator:
    """Energy AND geometry ``looks_like`` for GA population dedup."""

    def __init__(
        self,
        energy_tolerance: float,
        structure_comparator: PureInteratomicDistanceComparator,
    ) -> None:
        validate_positive("energy_tolerance", energy_tolerance, strict=False)
        self.energy_tolerance = float(energy_tolerance)
        self.structure_comparator = structure_comparator

    def active_atom_count(self, n_atoms: int) -> int:
        return self.structure_comparator.active_atom_count(n_atoms)

    def looks_like(self, a1: Atoms, a2: Atoms) -> bool:
        e1 = get_tag(a1, "raw_score", default=None)
        e2 = get_tag(a2, "raw_score", default=None)
        if e1 is None or e2 is None:
            raise SCGOValidationError(
                "EnergyAndStructureComparator requires raw_score on both candidates."
            )
        e1_f = float(e1)
        e2_f = float(e2)
        if not (math.isfinite(e1_f) and math.isfinite(e2_f)):
            return False
        if abs(e1_f - e2_f) > self.energy_tolerance:
            return False
        return self.structure_comparator.looks_like(a1, a2)
