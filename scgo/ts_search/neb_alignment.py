"""Endpoint similarity, atom matching, PBC/Kabsch alignment, and core overlay."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import (
    Calculator,
)
from ase.constraints import FixBondLengths
from ase.optimize import FIRE
from scipy.optimize import linear_sum_assignment

from scgo.cluster_adsorbate.constraints import attach_core_fixatoms
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    is_auto_sentinel,
)
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.system_types import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.ts_search.neb_checkpoint import (
    _clear_cached_energy_tags,
    attach_singlepoint_from_relax_output,
)
from scgo.ts_search.neb_surface import (
    _SYMMETRY_ROT_ATOL,
    _SYMMETRY_SHIFT_DUP_TOL_A,
    _best_lattice_shift,
    _bond_edge_set,
    _cell_array,
    _compact_bonded_positions,
    _displacement_score_improves,
    _effective_mic_pbc,
    _has_periodic_bonded_component,
    _inplane_lattice_shifts,
    _inplane_periodic_axes,
    _mobile_intact_components,
    _pbc_for_mic_alignment,
    _requires_surface_pbc_alignment,
    apply_inplane_symmetry,
    consistent_product_positions,
    inplane_symmetry_operations,
    symmetry_anchor_center,
)
from scgo.utils.comparators import (
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    get_shared_mobile_atom_indices,
    resolve_pair_cor_max,
)
from scgo.utils.geometry_math import (
    find_mic_fast,
    pairwise_distances,
    unwrap_fragment_positions,
)
from scgo.utils.geometry_math import (
    kabsch_rotation as _kabsch_rotation,
)
from scgo.utils.helpers import (
    extract_fixatoms_indices,
    perform_local_relaxation,
)
from scgo.utils.logging import (
    get_logger,
)
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
)

logger = get_logger(__name__)

_FROZEN_CORE_POLISH_STEPS: int = 80
FROZEN_CORE_SNAP_TOL_A: float = 1e-4


def _build_distance_comparator(
    *,
    n_atoms: int,
    tol: float,
    pair_cor_max: float,
    mic: bool,
    index_window: tuple[int, int] | None = None,
    n_top: int | None = None,
    blocks: ComparatorBlocks | None = None,
    component_weights: dict[str, float] | None = None,
    cross_weight: float = 1.0,
) -> PureInteratomicDistanceComparator:
    """Build a ``PureInteratomicDistanceComparator`` for block, window, or tail mode."""
    if blocks is not None:
        return PureInteratomicDistanceComparator(
            n_top=n_atoms,
            tol=tol,
            pair_cor_max=pair_cor_max,
            mic=mic,
            blocks=blocks,
            component_weights=component_weights,
            cross_weight=cross_weight,
        )
    if index_window is not None:
        return PureInteratomicDistanceComparator(
            n_top=0,
            tol=tol,
            pair_cor_max=pair_cor_max,
            mic=mic,
            index_start=int(index_window[0]),
            index_stop=int(index_window[1]),
        )
    return PureInteratomicDistanceComparator(
        n_top=n_atoms if n_top is None else int(n_top),
        tol=tol,
        pair_cor_max=pair_cor_max,
        mic=mic,
    )


def calculate_structure_similarity(
    atoms1: Atoms,
    atoms2: Atoms,
    tolerance: float = DEFAULT_COMPARATOR_TOL,
    pair_cor_max: float | str | None = "auto",
    *,
    ignore_fixed_atoms: bool = True,
    use_mic: bool = False,
    n_slab: int | None = None,
    comparator: PureInteratomicDistanceComparator | None = None,
    blocks: ComparatorBlocks | None = None,
    component_weights: dict[str, float] | None = None,
    cross_weight: float = 1.0,
    index_window: tuple[int, int] | None = None,
) -> tuple[float, float, bool]:
    """Return ``(cum_diff, max_diff, are_similar)`` for two Atoms objects.

    When ``blocks`` is given it supersedes the mobile-index slicing: the full
    structures are compared with a block-aware weighted comparator.

    When ``index_window`` is ``(start, stop)``, fingerprints are computed on that
    absolute window of the parent structures (cache-friendly; no Atoms slice).

    Raises:
        SCGOValidationError: If the two structures have different atom counts.
    """
    if len(atoms1) != len(atoms2):
        raise SCGOValidationError(
            f"Atoms objects have different lengths: {len(atoms1)} vs {len(atoms2)}"
        )

    def _scored(
        comp: PureInteratomicDistanceComparator, left: Atoms, right: Atoms
    ) -> tuple[float, float, bool]:
        cum_diff, max_diff = comp.get_differences(left, right)
        return cum_diff, max_diff, cum_diff < comp.tol and max_diff < comp.pair_cor_max

    def _base_settings_match(
        comp: PureInteratomicDistanceComparator, resolved_pair_cor: float
    ) -> bool:
        return (
            comp.tol == tolerance
            and comp.pair_cor_max == resolved_pair_cor
            and bool(comp.mic) == bool(use_mic)
        )

    is_auto_pcor = is_auto_sentinel(pair_cor_max, include_none=True)

    if blocks is not None:
        active_syms_b: list[str] | None = None
        if is_auto_pcor:
            all_syms1 = atoms1.get_chemical_symbols()
            active_syms_b = [
                all_syms1[i]
                for block in blocks.blocks
                if float((component_weights or {}).get(block.role, 1.0)) > 0.0
                for i in block.indices
                if 0 <= i < len(all_syms1)
            ] or all_syms1
        resolved_pair_cor = resolve_pair_cor_max(
            pair_cor_max, symbols=active_syms_b, ts_mode=True
        )
        block_comparator = comparator
        expected_weights = dict(component_weights or {})
        if (
            block_comparator is None
            or not _base_settings_match(block_comparator, resolved_pair_cor)
            or block_comparator.blocks != blocks
            or block_comparator.component_weights != expected_weights
            or block_comparator.cross_weight != cross_weight
        ):
            block_comparator = _build_distance_comparator(
                n_atoms=len(atoms1),
                tol=tolerance,
                pair_cor_max=resolved_pair_cor,
                mic=use_mic,
                blocks=blocks,
                component_weights=component_weights,
                cross_weight=cross_weight,
            )
        return _scored(block_comparator, atoms1, atoms2)

    def _window_comparator(
        start: int, stop: int, n_total: int, resolved_pair_cor: float
    ) -> PureInteratomicDistanceComparator:
        if (
            comparator is not None
            and comparator.blocks is None
            and _base_settings_match(comparator, resolved_pair_cor)
        ):
            if comparator.index_start == start and comparator.index_stop == stop:
                return comparator
            if (
                comparator.index_start is None
                and comparator.index_stop is None
                and stop == n_total
                and (
                    comparator.n_top == stop - start
                    or (start == 0 and comparator.n_top == 0)
                )
            ):
                return comparator
        return _build_distance_comparator(
            n_atoms=n_total,
            tol=tolerance,
            pair_cor_max=resolved_pair_cor,
            mic=use_mic,
            index_window=(start, stop),
        )

    if index_window is not None:
        start, stop = int(index_window[0]), int(index_window[1])
        win_syms = atoms1.get_chemical_symbols()[start:stop] if is_auto_pcor else None
        resolved_pair_cor = resolve_pair_cor_max(
            pair_cor_max, symbols=win_syms, ts_mode=True
        )
        return _scored(
            _window_comparator(start, stop, len(atoms1), resolved_pair_cor),
            atoms1,
            atoms2,
        )

    if ignore_fixed_atoms:
        comparison_indices = get_shared_mobile_atom_indices(
            atoms1,
            atoms2,
            n_slab=n_slab,
        )
    else:
        comparison_indices = np.arange(len(atoms1), dtype=int)

    cmp_syms: list[str] | None = None
    if is_auto_pcor:
        all_syms1 = atoms1.get_chemical_symbols()
        cmp_syms = [all_syms1[int(i)] for i in comparison_indices]
    resolved_pair_cor = resolve_pair_cor_max(
        pair_cor_max, symbols=cmp_syms, ts_mode=True
    )

    is_contiguous = (
        comparison_indices.size > 0
        and int(comparison_indices[-1]) - int(comparison_indices[0]) + 1
        == int(comparison_indices.size)
        and bool(np.all(np.diff(comparison_indices) == 1))
    )
    if is_contiguous:
        start = int(comparison_indices[0])
        stop = int(comparison_indices[-1]) + 1
        return _scored(
            _window_comparator(start, stop, len(atoms1), resolved_pair_cor),
            atoms1,
            atoms2,
        )

    atoms1_cmp = atoms1[comparison_indices]
    atoms2_cmp = atoms2[comparison_indices]

    if (
        comparator is None
        or comparator.blocks is not None
        or comparator.index_start is not None
        or comparator.index_stop is not None
        or not _base_settings_match(comparator, resolved_pair_cor)
        or comparator.n_top != len(atoms1_cmp)
    ):
        comparator = PureInteratomicDistanceComparator(
            n_top=len(atoms1_cmp),
            tol=tolerance,
            pair_cor_max=resolved_pair_cor,
            mic=use_mic,
        )

    return _scored(comparator, atoms1_cmp, atoms2_cmp)


def _local_distance_fingerprints(
    atoms: Atoms,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | list[bool] | None = None,
) -> np.ndarray:
    """Return per-atom sorted distance fingerprint (shape: n_atoms x (n_atoms-1)).

    When ``cell`` and ``pbc`` are provided, uses minimum-image distances.
    """
    pos = atoms.get_positions()
    n = len(atoms)
    if n < 2:
        return np.zeros((n, 0), dtype=float)
    use_mic = cell is not None and pbc is not None
    d = pairwise_distances(pos, cell=cell, pbc=pbc, use_mic=use_mic)
    d.sort(axis=1)
    return d[:, 1:]


def _mic_matching_context(
    reactant: Atoms,
    *,
    n_slab: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (cell, pbc) for MIC-aware fingerprint matching, or (None, None)."""
    if not _requires_surface_pbc_alignment(reactant, n_slab=n_slab):
        return None, None
    return _cell_array(reactant.cell), _pbc_for_mic_alignment(reactant.pbc)


def _hungarian_per_species(
    nums1: np.ndarray,
    nums2: np.ndarray,
    cost_fn: Callable[[list[int], list[int]], np.ndarray],
    *,
    indices: Sequence[int] | None = None,
    error_prefix: str = "endpoint match",
) -> tuple[list[int], float]:
    """Solve per-species ``linear_sum_assignment`` on ``indices`` (default all)."""
    n = len(nums1)
    if len(nums2) != n:
        raise SCGOValidationError(f"{error_prefix}: length mismatch")
    active = list(range(n)) if indices is None else [int(i) for i in indices]
    mapping = list(range(n))
    total = 0.0
    for z in sorted({int(nums1[i]) for i in active}):
        idx1 = [i for i in active if int(nums1[i]) == z]
        idx2 = [i for i in active if int(nums2[i]) == z]
        if len(idx1) != len(idx2):
            raise SCGOValidationError(f"{error_prefix}: composition mismatch")
        cost = cost_fn(idx1, idx2)
        rows, cols = linear_sum_assignment(cost)
        for ri, ci in zip(rows, cols, strict=True):
            mapping[idx1[ri]] = idx2[ci]
            total += float(cost[ri, ci])
    return mapping, total


def _match_atoms_by_fingerprint(
    a1: Atoms,
    a2: Atoms,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    fp1: np.ndarray | None = None,
    fp2: np.ndarray | None = None,
) -> list[int]:
    """Return mapping such that mapped_idx[i] is index in ``a2`` matching atom i in ``a1``."""
    if len(a1) != len(a2):
        raise SCGOValidationError("Atoms objects have different lengths")
    fp1_all = (
        fp1
        if fp1 is not None
        else _local_distance_fingerprints(a1, cell=mic_cell, pbc=mic_pbc)
    )
    fp2_all = (
        fp2
        if fp2 is not None
        else _local_distance_fingerprints(a2, cell=mic_cell, pbc=mic_pbc)
    )
    mapping, _total = _hungarian_per_species(
        a1.numbers,
        a2.numbers,
        lambda idx1, idx2: np.linalg.norm(
            fp1_all[idx1][:, None, :] - fp2_all[idx2][None, :, :], axis=2
        ),
        error_prefix="Composition mismatch during endpoint matching",
    )
    return mapping


def _hungarian_species_order(
    pos1: np.ndarray,
    pos2: np.ndarray,
    nums1: np.ndarray,
    nums2: np.ndarray,
    *,
    squared: bool,
) -> tuple[np.ndarray, float]:
    """Map each atom of ``pos1`` onto ``pos2`` within each element."""
    if len(pos1) != len(pos2):
        raise SCGOValidationError("spatial block match: length mismatch")

    def _cost(idx1: list[int], idx2: list[int]) -> np.ndarray:
        delta = pos1[idx1][:, None, :] - pos2[idx2][None, :, :]
        return (
            np.sum(delta * delta, axis=-1)
            if squared
            else np.linalg.norm(delta, axis=-1)
        )

    mapping, total = _hungarian_per_species(
        nums1, nums2, _cost, error_prefix="spatial block match"
    )
    return np.asarray(mapping, dtype=int), total


def _permute_atoms_block_to_match(
    a1_block: Atoms,
    a2_block: Atoms,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    method: str = "fingerprint",
    max_lattice_shift: int = 1,
    fp1: np.ndarray | None = None,
    fp2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, atomic_numbers) for a2_block permuted to match a1_block.

    ``method``:
    - ``"fingerprint"``: local-distance fingerprints (rotation-robust).
    - ``"spatial"``: Hungarian on Cartesian distances. On a periodic cell the
      whole block shares one lattice image, chosen jointly with the permutation.
    """
    if method == "spatial":
        positions, numbers, _shift = _permute_atoms_block_spatially(
            a1_block,
            a2_block,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            max_lattice_shift=max_lattice_shift,
        )
        return positions, numbers
    if method != "fingerprint":
        raise SCGOValidationError(f"Unknown block permute method: {method!r}")
    mapping = _match_atoms_by_fingerprint(
        a1_block, a2_block, mic_cell=mic_cell, mic_pbc=mic_pbc, fp1=fp1, fp2=fp2
    )
    pos2 = a2_block.get_positions()
    nums2 = a2_block.numbers
    return pos2[mapping], nums2[mapping]


def _permute_atoms_block_spatially(
    a1_block: Atoms,
    a2_block: Atoms,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    max_lattice_shift: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute a2 onto a1 by one shared lattice image and a Cartesian assignment.

    Independent minimum-image distances let a wrapped atom of a dimer look
    closer to the wrong partner. The block is first made internally contiguous,
    then each candidate lattice vector is applied to every atom and the
    permutation is chosen from Cartesian distances. The third value is that
    shared translation, or zeros when there is no periodic cell. Gas matching
    (no MIC cell) keeps the historical sum-of-distances assignment and does
    not translate.
    """
    if len(a1_block) != len(a2_block):
        raise SCGOValidationError("spatial block match: length mismatch")
    pos1 = np.asarray(a1_block.get_positions(), dtype=float)
    pos2 = np.asarray(a2_block.get_positions(), dtype=float)
    nums1 = np.asarray(a1_block.numbers)
    nums2 = np.asarray(a2_block.numbers)
    no_shift = np.zeros(3, dtype=float)
    if mic_cell is None or mic_pbc is None or not bool(np.any(mic_pbc)):
        order, _cost = _hungarian_species_order(pos1, pos2, nums1, nums2, squared=False)
        return pos2[order], nums2[order], no_shift

    if _has_periodic_bonded_component(
        a1_block, pbc=mic_pbc
    ) or _has_periodic_bonded_component(a2_block, pbc=mic_pbc):
        # Percolating 2D periodic slab layers cannot be unwrapped into one finite
        # molecule; match each species by squared minimum-image distance and place
        # each matched atom on the nearest periodic image to its reactant site.
        def _mic_sq_cost(idx1: list[int], idx2: list[int]) -> np.ndarray:
            d = pairwise_distances(
                pos1[idx1], pos2[idx2], cell=mic_cell, pbc=mic_pbc, use_mic=True
            )
            return d * d

        mapping, _total = _hungarian_per_species(
            nums1, nums2, _mic_sq_cost, error_prefix="spatial block match"
        )
        order_arr = np.asarray(mapping, dtype=int)
        mic_win, _ = find_mic_fast(pos2[order_arr] - pos1, mic_cell, mic_pbc)
        return pos1 + np.asarray(mic_win, dtype=float), nums2[order_arr], no_shift

    pos2 = _compact_bonded_positions(a2_block, pbc=mic_pbc)
    axis_a, axis_b = _inplane_periodic_axes(mic_pbc)
    shifts = _shared_image_candidates(
        pos1,
        pos2,
        list(range(len(pos2))),
        mic_cell,
        mic_pbc,
        axis_a=axis_a,
        axis_b=axis_b,
        max_shift=max(0, int(max_lattice_shift)),
    )
    best_cost = float("inf")
    best_pos = pos2
    best_order = np.arange(len(pos2))
    best_shift = no_shift
    for shift in shifts:
        shifted = pos2 + shift
        order, cost = _hungarian_species_order(
            pos1, shifted, nums1, nums2, squared=True
        )
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_pos = shifted
            best_order = order
            best_shift = np.asarray(shift, dtype=float)
    return best_pos[best_order], nums2[best_order], best_shift


def _match_adsorbate_fragments_by_com(
    a1_ads: Atoms,
    a2_ads: Atoms,
    fragment_lengths: list[int],
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute product adsorbate atoms so fragments match reactant by COM, then fingerprint."""
    n_ads = len(a1_ads)
    if len(a2_ads) != n_ads:
        raise SCGOValidationError("adsorbate fragment match: length mismatch")
    if sum(int(x) for x in fragment_lengths) != n_ads:
        raise SCGOValidationError(
            "adsorbate_fragment_lengths must sum to adsorbate atom count "
            f"(sum={sum(int(x) for x in fragment_lengths)}, n_ads={n_ads})"
        )
    if any(int(x) <= 0 for x in fragment_lengths):
        raise SCGOValidationError("adsorbate_fragment_lengths must be positive")

    # Single fragment: fall back to ordinary block matching.
    if len(fragment_lengths) <= 1:
        return _permute_atoms_block_to_match(
            a1_ads, a2_ads, mic_cell=mic_cell, mic_pbc=mic_pbc
        )

    # Match fragments globally via Hungarian assignment over COM distances,
    # allowing assignments only between fragments with identical length and composition.
    r_pos = a1_ads.get_positions()
    p_pos = a2_ads.get_positions()
    r_num = a1_ads.numbers
    p_num = a2_ads.numbers

    frag_slices: list[slice] = []
    off = 0
    for fl in fragment_lengths:
        frag_slices.append(slice(off, off + int(fl)))
        off += int(fl)

    mic_ctx = (
        (mic_cell, mic_pbc)
        if mic_cell is not None and mic_pbc is not None and bool(np.any(mic_pbc))
        else None
    )

    def _frag_com(pos: np.ndarray, sl: slice) -> np.ndarray:
        pts = pos[sl]
        if mic_ctx is not None and len(pts) > 1:
            pts = unwrap_fragment_positions(pts, mic_ctx[0], mic_ctx[1], use_mic=True)
        return pts.mean(axis=0)

    r_coms = [_frag_com(r_pos, s) for s in frag_slices]
    p_coms = [_frag_com(p_pos, s) for s in frag_slices]

    n_frag = len(fragment_lengths)
    cost = np.full((n_frag, n_frag), np.inf, dtype=float)
    for i, rs in enumerate(frag_slices):
        for j, ps in enumerate(frag_slices):
            if int(fragment_lengths[i]) != int(fragment_lengths[j]):
                continue
            if sorted(r_num[rs].tolist()) != sorted(p_num[ps].tolist()):
                continue
            dlt = p_coms[j] - r_coms[i]
            if mic_ctx is not None:
                dlt, _ = find_mic_fast(dlt.reshape(1, 3), mic_ctx[0], mic_ctx[1])
                dlt = np.asarray(dlt, dtype=float).reshape(3)
            cost[i, j] = float(np.linalg.norm(dlt))

    rows: np.ndarray | None = None
    cols: np.ndarray | None = None
    if np.isfinite(cost).any():
        try:
            rows, cols = linear_sum_assignment(cost)
        except ValueError:
            rows = cols = None
    if rows is None or cols is None or not np.isfinite(cost[rows, cols]).all():
        logger.warning(
            "Adsorbate fragment COM matching infeasible (lengths=%s); "
            "falling back to whole-block permutation",
            fragment_lengths,
        )
        return _permute_atoms_block_to_match(
            a1_ads, a2_ads, mic_cell=mic_cell, mic_pbc=mic_pbc
        )

    out_pos = np.empty_like(p_pos)
    out_num = np.empty_like(p_num)
    for row_i, col_j in zip(rows.tolist(), cols.tolist(), strict=True):
        rs, ps = frag_slices[int(row_i)], frag_slices[int(col_j)]
        p_blk, n_blk = _permute_atoms_block_to_match(
            a1_ads[rs], a2_ads[ps], mic_cell=mic_cell, mic_pbc=mic_pbc
        )
        out_pos[rs] = p_blk
        out_num[rs] = n_blk
    return out_pos, out_num


def _assign_atom_block(
    atoms: Atoms,
    start: int,
    stop: int,
    positions: np.ndarray,
    numbers: np.ndarray,
) -> None:
    """Write a contiguous position/number slice onto ``atoms`` in-place."""
    pos = atoms.get_positions().copy()
    nums = atoms.numbers.copy()
    pos[start:stop] = positions
    nums[start:stop] = numbers
    atoms.set_positions(pos, apply_constraint=False)
    atoms.numbers = nums


def _match_adsorbate_block(
    a1: Atoms,
    a2: Atoms,
    n_slab: int,
    n_core: int,
    n_ads: int,
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
) -> None:
    """Permute product adsorbate atoms onto the reactant adsorbate (in-place)."""
    if n_ads <= 0:
        return
    t1 = int(n_slab) + int(n_core)
    t2 = t1 + int(n_ads)
    if adsorbate_fragment_lengths:
        p_blk, n_blk = _match_adsorbate_fragments_by_com(
            a1[t1:t2],
            a2[t1:t2],
            list(adsorbate_fragment_lengths),
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
        )
    else:
        p_blk, n_blk = _permute_atoms_block_to_match(
            a1[t1:t2], a2[t1:t2], mic_cell=mic_cell, mic_pbc=mic_pbc
        )
    _assign_atom_block(a2, t1, t2, p_blk, n_blk)


def _fixed_atom_mask(atoms: Atoms) -> np.ndarray:
    """Return a boolean mask for atoms fixed by ``FixAtoms`` constraints."""
    mask = np.zeros(len(atoms), dtype=bool)
    fixed = extract_fixatoms_indices(atoms)
    if fixed:
        mask[list(fixed)] = True
    return mask


def _anchor_mask(
    atoms: Atoms,
    *,
    n_slab: int,
    fixed_mask: np.ndarray,
) -> np.ndarray:
    """Mask of atoms used to anchor periodic endpoint alignment (slab frame)."""
    n = len(atoms)
    if np.any(fixed_mask):
        return fixed_mask
    if n_slab > 0:
        anchor = np.zeros(n, dtype=bool)
        anchor[: min(n_slab, n)] = True
        return anchor
    return np.zeros(n, dtype=bool)


def _mobile_alignment_mask(
    anchor_mask: np.ndarray,
    *,
    n_slab: int,
    n_atoms: int,
) -> np.ndarray:
    """Atoms that may receive rigid alignment (not slab prefix, not anchored)."""
    mobile = np.ones(n_atoms, dtype=bool)
    if n_slab > 0:
        mobile[: min(n_slab, n_atoms)] = False
    mobile &= ~anchor_mask
    return mobile


def _unique_translation_vectors(
    shifts: list[np.ndarray], *, tol: float = 1e-6
) -> list[np.ndarray]:
    """Drop duplicate Cartesian shifts (grid vectors and MIC wraps coincide)."""
    kept: list[np.ndarray] = []
    for shift in shifts:
        vec = np.asarray(shift, dtype=float).reshape(3)
        if any(float(np.linalg.norm(vec - prev)) <= tol for prev in kept):
            continue
        kept.append(vec)
    return kept


def _cartesian_displacement_score(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    """Return ``(max, rms)`` Cartesian displacement norms on ``mask``.

    Minimum-image distances are invariant to a lattice translation, so they
    cannot rank candidate cell images. The Cartesian norms can.
    """
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return 0.0, 0.0
    norms = np.linalg.norm(prod_pos[idx] - ref_pos[idx], axis=1)
    return float(np.max(norms)), float(np.sqrt(np.mean(norms**2)))


def _remove_anchor_origin_shift(
    ref_pos: np.ndarray,
    pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    anchor_mask: np.ndarray,
) -> np.ndarray:
    """Subtract the mean anchor MIC displacement, then pin anchors.

    The correction is one Cartesian shift of every atom, so a bonded deposit
    is not torn. Anchors are then overwritten with the reactant coordinates.
    """
    out = np.asarray(pos, dtype=float).copy()
    if not np.any(anchor_mask):
        return out
    disp_mic, _ = find_mic_fast(out[anchor_mask] - ref_pos[anchor_mask], cell, pbc)
    origin = np.mean(np.asarray(disp_mic, dtype=float), axis=0)
    out = out - origin
    out[anchor_mask] = ref_pos[anchor_mask]
    return out


def _shared_image_candidates(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    idx: list[int],
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    *,
    axis_a: int,
    axis_b: int,
    max_shift: int,
) -> list[np.ndarray]:
    """In-plane lattice images, plus per-atom MIC wraps when ``max_shift >= 1``.

    ``max_shift == 0`` is only the zero vector, so a one-cell island stays on
    its stored image. With a wider grid, each atom's MIC wrap is also a shared
    shift, so a uniform translation of many cells is still found.
    """
    shifts = _inplane_lattice_shifts(cell, axis_a, axis_b, max_shift=max_shift)
    if max_shift >= 1 and idx:
        index = np.asarray(idx, dtype=int)
        disp = prod_pos[index] - ref_pos[index]
        mic, _ = find_mic_fast(disp, cell, pbc)
        wrap = disp - np.asarray(mic, dtype=float)
        for vector in wrap:
            shifts.append(-np.asarray(vector, dtype=float))
    return _unique_translation_vectors(shifts)


def _collective_mobile_lattice_snap(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | list[bool],
    components: list[list[int]],
    *,
    axis_a: int,
    axis_b: int,
    max_shift: int,
    enable_cell_remap: bool,
    score_mask: np.ndarray,
    anchor_mask: np.ndarray,
) -> np.ndarray:
    """Place each mobile component on one Cartesian lattice image.

    A bonded moiety shares one in-plane shift, ranked by Cartesian
    ``(max, rms)`` displacement. Lone adatoms keep per-atom MIC.
    """
    out = np.asarray(prod_pos, dtype=float).copy()
    if not components:
        if np.any(anchor_mask):
            out[anchor_mask] = ref_pos[anchor_mask]
        return out

    for comp in components:
        if len(comp) < 2:
            index = np.asarray(comp, dtype=int)
            disp_mic, _ = find_mic_fast(out[index] - ref_pos[index], cell, pbc)
            out[index] = ref_pos[index] + np.asarray(disp_mic, dtype=float)
            continue
        if not enable_cell_remap:
            continue
        rank_idx = [i for i in comp if bool(score_mask[i])]
        if not rank_idx:
            rank_idx = list(comp)
        comp_index = np.asarray(comp, dtype=int)
        base = out[comp_index].copy()
        local = {int(atom): k for k, atom in enumerate(comp_index)}
        rank_local = [local[i] for i in rank_idx]
        ref_rank = ref_pos[np.asarray(rank_idx, dtype=int)]
        shifts = _shared_image_candidates(
            ref_pos,
            out,
            comp,
            cell,
            pbc,
            axis_a=axis_a,
            axis_b=axis_b,
            max_shift=max_shift,
        )
        best_shift = _best_lattice_shift(base[rank_local], ref_rank, shifts)
        out[comp_index] = base + best_shift

    if np.any(anchor_mask):
        out[anchor_mask] = ref_pos[anchor_mask]
    return out


def _core_alignment_mask(
    *,
    n_slab: int,
    n_core_mobile: int | None,
    n_atoms: int,
    mobile_mask: np.ndarray,
) -> np.ndarray:
    """Mask of core atoms used to drive rigid/PBC alignment when adsorbate blocks exist."""
    if n_core_mobile is None or int(n_core_mobile) <= 0:
        return mobile_mask
    core = np.zeros(n_atoms, dtype=bool)
    i0 = max(0, int(n_slab))
    i1 = min(n_atoms, i0 + int(n_core_mobile))
    core[i0:i1] = True
    core &= mobile_mask
    if not np.any(core):
        return mobile_mask
    return core


def _rematch_surface_same_species(
    reactant: Atoms,
    positions: np.ndarray,
    perm_mask: np.ndarray,
    *,
    cell: np.ndarray,
    pbc_mic: np.ndarray,
    use_mic_cost: bool,
    wrap_periodic_sheet: bool,
) -> np.ndarray:
    """Re-permute unconstrained same-species atoms in ``perm_mask`` to match ``reactant``."""
    out = np.asarray(positions, dtype=float).copy()
    locked: set[int] = set()
    for constraint in reactant.constraints:
        if isinstance(constraint, FixBondLengths):
            for pair in np.asarray(constraint.pairs, dtype=int):
                locked.update(int(x) for x in pair)
    idxs = [int(i) for i in np.flatnonzero(perm_mask) if int(i) not in locked]
    if len(idxs) < 2:
        return out
    nums = np.asarray(reactant.numbers, dtype=int)
    ref_pos = reactant.get_positions()

    def _cost(idx1: list[int], idx2: list[int]) -> np.ndarray:
        if len(idx1) < 2:
            return np.zeros((len(idx1), len(idx2)), dtype=float)
        d = pairwise_distances(
            ref_pos[idx1], out[idx2], cell=cell, pbc=pbc_mic, use_mic=use_mic_cost
        )
        return d * d

    mapping, _total = _hungarian_per_species(
        nums, nums, _cost, indices=idxs, error_prefix="surface rematch"
    )
    reordered = out[[mapping[i] for i in idxs]]
    if wrap_periodic_sheet:
        dv_win, _ = find_mic_fast(reordered - ref_pos[idxs], cell, pbc_mic)
        reordered = ref_pos[idxs] + np.asarray(dv_win, dtype=float)
    out[idxs] = reordered
    return out


def _align_product_surface_pbc(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    enable_cell_remap: bool = True,
    max_lattice_shift: int = 1,
    n_core_mobile: int | None = None,
    allow_symmetry_copies: bool = True,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    core_only_components: bool = False,
) -> tuple[np.ndarray, bool]:
    """Align product to reactant using lattice images and in-plane transforms.

    **Single surface NEB alignment entry point.** Serial (:func:`find_transition_state`),
    parallel (:func:`run_parallel_neb_search`), and :func:`interpolate_path` all route
    slab/periodic endpoint prep through this helper (not mobile-only Kabsch).

    Only energy-equivalent transforms are considered:
    - one shared in-plane lattice image per bonded mobile component, ranked by
      Cartesian displacement (minimum-image scores are blind to lattice shifts),
    - per-atom minimum-image wrapping of lone adatoms,
    - discrete slab-validated proper rotations and sub-supercell translations.

    When ``n_core_mobile`` is set, lattice-image / rotation scoring uses the core
    block while transforms still apply to all mobile atoms. When
    ``core_only_components`` is True (deferred adsorbate matching), intact
    components are computed only over the matched core atoms and unmatched
    adsorbate atoms ride along with the core's net lattice shift.
    Optional ``react_edges`` / ``prod_edges`` are precomputed MIC bonds (computed
    when ``None``); pass ``prod_edges`` only if the product bond set is unchanged.

    Returns:
        ``(positions, used_symmetry_copy)`` where the flag is true only when the
        winning candidate applied a non-identity discrete symmetry operation.
    """
    ref_pos = reactant.get_positions()
    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)

    fixed_mask = _fixed_atom_mask(reactant)
    anchor_mask = _anchor_mask(reactant, n_slab=n_slab, fixed_mask=fixed_mask)
    mobile_mask = _mobile_alignment_mask(
        anchor_mask, n_slab=n_slab, n_atoms=len(reactant)
    )
    unfixed_slab_mask = np.zeros(len(reactant), dtype=bool)
    if n_slab > 0:
        unfixed_slab_mask[: min(int(n_slab), len(reactant))] = True
        unfixed_slab_mask &= ~anchor_mask
    sym_transform_mask = mobile_mask | unfixed_slab_mask
    score_mask = _core_alignment_mask(
        n_slab=n_slab,
        n_core_mobile=n_core_mobile,
        n_atoms=len(reactant),
        mobile_mask=mobile_mask,
    )
    defer_adsorbate = (
        bool(core_only_components)
        and n_core_mobile is not None
        and int(n_core_mobile) > 0
        and np.any(mobile_mask & ~score_mask)
    )
    comp_mask = score_mask if defer_adsorbate else mobile_mask
    ads_rider_mask = (mobile_mask & ~score_mask) if defer_adsorbate else None

    prod = np.asarray(product_positions, dtype=float).copy()
    prod = _remove_anchor_origin_shift(ref_pos, prod, cell, pbc_mic, anchor_mask)
    if react_edges is None:
        react_edges = _bond_edge_set(reactant, connectivity_factor, use_mic=True)
    base_components = _mobile_intact_components(
        reactant,
        prod,
        mobile_mask=comp_mask,
        connectivity_factor=connectivity_factor,
        react_edges=react_edges,
        prod_edges=prod_edges,
    )

    def _place(pos: np.ndarray, *, recompute_prod_edges: bool = False) -> np.ndarray:
        comps = (
            _mobile_intact_components(
                reactant,
                pos,
                mobile_mask=comp_mask,
                connectivity_factor=connectivity_factor,
                react_edges=react_edges,
                prod_edges=None,
            )
            if recompute_prod_edges
            else base_components
        )
        out = _collective_mobile_lattice_snap(
            ref_pos,
            pos,
            cell,
            pbc_mic,
            comps,
            axis_a=axis_a,
            axis_b=axis_b,
            max_shift=max_lattice_shift,
            enable_cell_remap=enable_cell_remap,
            score_mask=score_mask,
            anchor_mask=anchor_mask,
        )
        if ads_rider_mask is not None and np.any(score_mask):
            core_shift = out[score_mask].mean(axis=0) - pos[score_mask].mean(axis=0)
            out[ads_rider_mask] = pos[ads_rider_mask] + core_shift
        return out

    prod = _place(prod)
    best_pos = prod.copy()
    best_used_symmetry = False

    sym_ops = (
        inplane_symmetry_operations(reactant, n_slab=n_slab)
        if allow_symmetry_copies
        else [(np.eye(3, dtype=float), np.zeros(3, dtype=float))]
    )
    use_discrete = allow_symmetry_copies and len(sym_ops) > 1
    sym_center = (
        symmetry_anchor_center(reactant, n_slab=n_slab) if use_discrete else None
    )

    if use_discrete and sym_center is not None:
        use_mic_cost = bool(enable_cell_remap and int(max_lattice_shift) >= 1)
        mob_indices = np.flatnonzero(mobile_mask)
        wrap_periodic = bool(
            use_mic_cost
            and mob_indices.size >= 3
            and _has_periodic_bonded_component(
                reactant[mob_indices],
                pbc=pbc_mic,
                connectivity_factor=connectivity_factor,
            )
        )
        has_unfixed_slab = bool(np.any(unfixed_slab_mask))

        def _sym_score(pos_cand: np.ndarray) -> tuple[float, float]:
            eval_pos = (
                consistent_product_positions(
                    reactant,
                    pos_cand,
                    n_slab=int(n_slab),
                    connectivity_factor=connectivity_factor,
                    max_lattice_shift=int(max_lattice_shift),
                    react_edges=react_edges,
                )
                if (use_mic_cost and not wrap_periodic)
                else pos_cand
            )
            return _cartesian_displacement_score(ref_pos, eval_pos, score_mask)

        best_sym_score = _sym_score(best_pos)
        for rot, tau in sym_ops:
            if (
                np.allclose(rot, np.eye(3), atol=_SYMMETRY_ROT_ATOL)
                and float(np.linalg.norm(tau)) <= _SYMMETRY_SHIFT_DUP_TOL_A
            ):
                continue
            prod_sym = apply_inplane_symmetry(
                prod,
                rot,
                center=sym_center,
                mobile_mask=sym_transform_mask,
                anchor_mask=anchor_mask,
                ref_pos=ref_pos,
                shift=tau,
            )
            if has_unfixed_slab:
                prod_sym = _rematch_surface_same_species(
                    reactant,
                    prod_sym,
                    unfixed_slab_mask,
                    cell=cell,
                    pbc_mic=pbc_mic,
                    use_mic_cost=use_mic_cost,
                    wrap_periodic_sheet=True,
                )
            prod_sym = _rematch_surface_same_species(
                reactant,
                prod_sym,
                score_mask,
                cell=cell,
                pbc_mic=pbc_mic,
                use_mic_cost=use_mic_cost,
                wrap_periodic_sheet=wrap_periodic,
            )
            if not (wrap_periodic and ads_rider_mask is None):
                prod_sym = _place(prod_sym, recompute_prod_edges=True)
            score_sym = _sym_score(prod_sym)
            if _displacement_score_improves(score_sym, best_sym_score):
                best_sym_score = score_sym
                best_pos = prod_sym
                best_used_symmetry = True

    return best_pos, best_used_symmetry


def align_product_for_neb(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    surface_cell_remap: bool = True,
    surface_max_lattice_shift: int = 1,
    n_core_mobile: int | None = None,
    allow_symmetry_copies: bool = True,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    core_only_components: bool = False,
) -> tuple[np.ndarray, bool]:
    """Single NEB endpoint rigid-alignment entry point (gas Kabsch or surface PBC).

    Returns:
        ``(positions, used_symmetry_copy)``. The flag is always false for gas.
    """
    if _requires_surface_pbc_alignment(reactant, n_slab=n_slab):
        return _align_product_surface_pbc(
            reactant,
            product_positions,
            n_slab=n_slab,
            enable_cell_remap=surface_cell_remap,
            max_lattice_shift=surface_max_lattice_shift,
            n_core_mobile=n_core_mobile,
            allow_symmetry_copies=allow_symmetry_copies,
            connectivity_factor=connectivity_factor,
            react_edges=react_edges,
            prod_edges=prod_edges,
            core_only_components=core_only_components,
        )
    return (
        _align_product_kabsch_to_reactant(
            reactant,
            product_positions,
            n_slab=n_slab,
            n_core_mobile=n_core_mobile,
        ),
        False,
    )


def _align_product_kabsch_to_reactant(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
) -> np.ndarray:
    """Rigidly align product to reactant (gas-phase clusters without periodic endpoints).

    When ``n_core_mobile`` is positive and ``<= len(reactant)``, Kabsch is fit
    on ``[0:n_core_mobile]`` and applied rigidly to ALL atoms so adsorbate hops
    do not drag the frame and frozen-core ``FixAtoms`` never exclude the core
    from the rigid fit (core pinning happens downstream after Kabsch).
    """
    if n_slab > 0:
        raise SCGORuntimeError(
            "Slab NEB endpoints must use _align_product_surface_pbc, not Kabsch-only alignment."
        )
    prod = np.asarray(product_positions, dtype=float)
    n_atoms = len(reactant)
    if n_atoms == 0:
        return prod.copy()
    ref_pos = np.asarray(reactant.get_positions(), dtype=float)
    fit_stop = (
        int(n_core_mobile)
        if (n_core_mobile is not None and 0 < int(n_core_mobile) <= n_atoms)
        else n_atoms
    )
    p_ref = ref_pos[:fit_stop]
    p_prod_fit = prod[:fit_stop]
    if p_ref.shape[0] < 1:
        return prod.copy()
    center_ref = p_ref.mean(axis=0)
    center_prod = p_prod_fit.mean(axis=0)
    p_ref_c = p_ref - center_ref
    p_prod_c = p_prod_fit - center_prod
    rot = _kabsch_rotation(p_ref_c, p_prod_c) if p_ref.shape[0] >= 2 else np.eye(3)
    return (prod - center_prod) @ rot.T + center_ref


def _improper_o3_rotation(
    ref_centered: np.ndarray, mov_centered: np.ndarray
) -> np.ndarray:
    """Best improper orthogonal matrix ``Q in O(3)`` (``det Q = -1``) mapping ``mov_centered @ Q.T ≈ ref_centered``."""
    if len(ref_centered) == 0:
        return np.diag([1.0, 1.0, -1.0])
    corr = mov_centered.T @ ref_centered
    u, _s, vt = np.linalg.svd(corr)
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) > 0.0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    return rot


def _rematch_gas_core_and_kabsch(
    reactant: Atoms,
    pos_j: np.ndarray,
    nums_j: np.ndarray,
    *,
    n_core: int,
    include_fingerprint_seed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Chirality-aware (``det R in {+1, -1}``) squared-L2 Hungarian + SO(3) Kabsch fixed-point alignment."""
    n_core = max(0, int(n_core))
    pos_j = np.asarray(pos_j, dtype=float).copy()
    nums_j = np.asarray(nums_j, dtype=int).copy()
    if n_core <= 0 or n_core > len(pos_j) or n_core > len(reactant):
        return pos_j, nums_j

    ref_core = np.asarray(reactant.get_positions()[:n_core], dtype=float)
    nums_i = np.asarray(reactant.numbers[:n_core], dtype=int)
    c_ref = ref_core.mean(axis=0)
    ref_c = ref_core - c_ref

    seed_orders: list[tuple[np.ndarray, np.ndarray]] = [(pos_j.copy(), nums_j.copy())]
    if include_fingerprint_seed and n_core >= 2:
        fp_core, fp_nums = _permute_atoms_block_to_match(
            Atoms(numbers=nums_i, positions=ref_core),
            Atoms(numbers=nums_j[:n_core], positions=pos_j[:n_core]),
            mic_cell=None,
            mic_pbc=None,
        )
        if not np.allclose(fp_core, pos_j[:n_core], atol=1e-12):
            fp_pos = pos_j.copy()
            fp_all_nums = nums_j.copy()
            fp_pos[:n_core] = fp_core
            fp_all_nums[:n_core] = fp_nums
            seed_orders.append((fp_pos, fp_all_nums))

    best_pos = pos_j
    best_nums = nums_j
    best_ssd = float("inf")
    for base_p, base_n in seed_orders:
        c_prod0 = base_p[:n_core].mean(axis=0)
        prod_c0 = base_p[:n_core] - c_prod0
        rot_prop = _kabsch_rotation(ref_c, prod_c0) if n_core >= 2 else np.eye(3)
        rot_refl = (
            _improper_o3_rotation(ref_c, prod_c0)
            if n_core >= 2
            else np.diag([1.0, 1.0, -1.0])
        )
        for seed_rot in (rot_prop, rot_refl):
            # Seed permutation from either proper or reflected frame, then apply ONLY
            # proper SO(3) Kabsch rotations to original unreflected coordinates!
            seeded_core = (base_p[:n_core] - c_prod0) @ seed_rot.T + c_ref
            order, _ = _hungarian_species_order(
                ref_core, seeded_core, nums_i, base_n[:n_core], squared=True
            )
            cand_pos = base_p.copy()
            cand_nums = base_n.copy()
            cand_pos[:n_core] = base_p[:n_core][order]
            cand_nums[:n_core] = base_n[:n_core][order]
            cand_pos = _align_product_kabsch_to_reactant(
                reactant, cand_pos, n_slab=0, n_core_mobile=n_core
            )
            for _ in range(3):
                next_order, _ = _hungarian_species_order(
                    ref_core,
                    cand_pos[:n_core],
                    nums_i,
                    cand_nums[:n_core],
                    squared=True,
                )
                if np.array_equal(next_order, np.arange(n_core)):
                    break
                cand_pos[:n_core] = cand_pos[:n_core][next_order]
                cand_nums[:n_core] = cand_nums[:n_core][next_order]
                cand_pos = _align_product_kabsch_to_reactant(
                    reactant, cand_pos, n_slab=0, n_core_mobile=n_core
                )
            diff = cand_pos[:n_core] - ref_core
            ssd = float(np.sum(diff * diff))
            if ssd < best_ssd - 1e-12:
                best_ssd = ssd
                best_pos = cand_pos
                best_nums = cand_nums
    return best_pos, best_nums


def _overlay_product_core(
    atoms_i: Atoms,
    pos_j: np.ndarray,
    nums_j: np.ndarray,
    *,
    n_slab: int,
    n_core: int,
    mic_cell: np.ndarray | None,
    mic_pbc: np.ndarray | None,
    max_lattice_shift: int = 1,
    core_fp_i: np.ndarray | None = None,
    core_fp_j: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute product core onto reactant; Kabsch-overlay gas mobile atoms.

    Shared by TS pairing and NEB endpoint prep. Layout is
    ``[slab | core | adsorbate]``. Adsorbate atoms are not permuted. On a slab
    they take the same lattice translation as the core. Gas adsorbates ride
    the core Kabsch.

    Gas (``n_slab == 0``): fingerprint correspondence, core-derived rigid
    motion (translation if ``n_core == 1``), spatial rematch, re-Kabsch.
    Slab: spatial match in the lab frame; no 3D Kabsch.
    """
    pos_j = np.asarray(pos_j, dtype=float).copy()
    nums_j = np.asarray(nums_j, dtype=int).copy()
    n_slab = max(0, int(n_slab))
    n_core = max(0, int(n_core))
    if n_core <= 0 or n_slab + n_core > len(pos_j):
        return pos_j, nums_j
    i0, i1 = n_slab, n_slab + n_core
    core_i = Atoms(
        numbers=np.asarray(atoms_i.numbers[i0:i1], dtype=int),
        positions=np.asarray(atoms_i.get_positions()[i0:i1], dtype=float),
        cell=atoms_i.cell,
        pbc=atoms_i.pbc,
    )
    core_j = Atoms(
        numbers=nums_j[i0:i1],
        positions=pos_j[i0:i1],
        cell=atoms_i.cell,
        pbc=atoms_i.pbc,
    )
    if n_slab != 0:
        matched_core, matched_nums, shift = _permute_atoms_block_spatially(
            core_i,
            core_j,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            max_lattice_shift=max_lattice_shift,
        )
        pos_j[i0:i1] = matched_core
        nums_j[i0:i1] = matched_nums
        pos_j[i1:] += shift
        return pos_j, nums_j
    matched_core, matched_nums = _permute_atoms_block_to_match(
        core_i,
        core_j,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        fp1=core_fp_i,
        fp2=core_fp_j,
    )
    pos_j[i0:i1] = matched_core
    nums_j[i0:i1] = matched_nums
    pos_j = _align_product_kabsch_to_reactant(
        atoms_i, pos_j, n_slab=0, n_core_mobile=n_core
    )
    return _rematch_gas_core_and_kabsch(
        atoms_i,
        pos_j,
        nums_j,
        n_core=n_core,
        include_fingerprint_seed=(mic_cell is not None and mic_pbc is not None),
    )


def _pair_mic_context(
    atoms: Atoms, use_mic: bool, *, n_slab: int = 0
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return ``(cell, pbc)`` for MIC pair gates, or ``(None, None)``."""
    if use_mic and bool(np.any(atoms.pbc)):
        return _cell_array(atoms.cell), _effective_mic_pbc(atoms, n_slab=n_slab)
    return None, None


def _pair_overlay_metrics(
    atoms_i: Atoms,
    atoms_j: Atoms,
    *,
    n_slab: int,
    n_core: int,
    use_mic: bool,
    n_adsorbate: int | None = None,
    max_lattice_shift: int = 1,
    compute_ads_hop: bool = True,
    fp_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
) -> tuple[float, float]:
    """``(core_rms, ads_hop)`` from ONE shared product-core overlay."""
    n_slab = max(0, int(n_slab))
    n_core = max(0, int(n_core))
    n_atoms = len(atoms_i)
    if len(atoms_j) != n_atoms:
        return 0.0, 0.0

    if n_adsorbate is not None:
        n_ads = max(0, int(n_adsorbate))
        n_middle = n_atoms - n_slab - n_ads
        if n_middle < 0 or n_ads <= 0:
            n_ads = 0
        elif n_core == 0 and n_middle > 0:
            n_core = n_middle
    else:
        n_ads = max(0, n_atoms - n_slab - n_core)

    mic_cell, mic_pbc = _pair_mic_context(atoms_i, use_mic, n_slab=n_slab)
    pos_i = np.asarray(atoms_i.get_positions(), dtype=float)
    overlay_extra: dict[str, Any] = {}
    if fp_cache is not None and n_slab == 0 and n_core > 0 and n_core <= n_atoms:
        for tag_key, src_atoms in (("core_fp_i", atoms_i), ("core_fp_j", atoms_j)):
            ck = (id(src_atoms), 0, n_core)
            cached_fp = fp_cache.get(ck)
            if cached_fp is None:
                cached_fp = _local_distance_fingerprints(
                    src_atoms[:n_core], cell=mic_cell, pbc=mic_pbc
                )
                fp_cache[ck] = cached_fp
            overlay_extra[tag_key] = cached_fp

    pos_j, nums_j = _overlay_product_core(
        atoms_i,
        np.asarray(atoms_j.get_positions(), dtype=float),
        np.asarray(atoms_j.numbers, dtype=int),
        n_slab=n_slab,
        n_core=n_core,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        max_lattice_shift=max_lattice_shift,
        **overlay_extra,
    )

    def _mic_norms(dlt: np.ndarray) -> np.ndarray:
        if mic_cell is not None and mic_pbc is not None:
            dlt, _ = find_mic_fast(dlt, mic_cell, mic_pbc)
        return np.linalg.norm(dlt, axis=1)

    core_rms = 0.0
    if n_core > 0:
        i0, i1 = n_slab, n_slab + n_core
        dlt = pos_j[i0:i1] - pos_i[i0:i1]
        norms = _mic_norms(dlt)
        core_rms = float(np.sqrt(np.mean(norms * norms)))

    ads_hop = 0.0
    if compute_ads_hop and n_ads > 0:
        a0, a1 = n_slab + n_core, n_slab + n_core + n_ads
        ads_i = Atoms(
            numbers=np.asarray(atoms_i.numbers[a0:a1], dtype=int),
            positions=pos_i[a0:a1],
            cell=atoms_i.cell,
            pbc=atoms_i.pbc,
        )
        ads_j = Atoms(
            numbers=nums_j[a0:a1],
            positions=pos_j[a0:a1],
            cell=atoms_i.cell,
            pbc=atoms_i.pbc,
        )
        ads_fp_i: np.ndarray | None = None
        ads_fp_j: np.ndarray | None = None
        if fp_cache is not None:
            for src_atoms, block_atoms, is_i in (
                (atoms_i, ads_i, True),
                (atoms_j, ads_j, False),
            ):
                ak = (id(src_atoms), a0, a1)
                fp = fp_cache.get(ak)
                if fp is None:
                    fp = _local_distance_fingerprints(
                        block_atoms, cell=mic_cell, pbc=mic_pbc
                    )
                    fp_cache[ak] = fp
                if is_i:
                    ads_fp_i = fp
                else:
                    ads_fp_j = fp
        matched_ads, _matched_ads_nums = _permute_atoms_block_to_match(
            ads_i,
            ads_j,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            fp1=ads_fp_i,
            fp2=ads_fp_j,
        )
        hop = _mic_norms(matched_ads - pos_i[a0:a1])
        ads_hop = float(np.max(hop))

    return core_rms, ads_hop


def align_and_polish_frozen_core_pair(
    react_ep: Atoms,
    prod_ep: Atoms,
    neb_cfg: NebRunConfig,
    *,
    relaxer: Any | None = None,
    calculator: Calculator | None = None,
) -> tuple[Atoms, Atoms]:
    """Pin ``prod_ep``'s core onto ``react_ep``'s core under ``freeze_core_geometry``.

    When ``prod_ep`` came from a frozen-core GO database (``core_rms <= 1e-4 Å``),
    this snaps ``[n_slab : n_slab + n_core]`` to exact bit-identity with zero
    force evaluations. When ``prod_ep`` came from a flexible-core database
    (``core_rms > 1e-4 Å``), it snaps the core and runs a short constrained
    adsorbate polish (up to 80 FIRE steps with ``[fixed_slab | core]`` frozen) so
    the product endpoint is stationary on the frozen-core PES and carries an
    updated ``scgo_frozen_core_product_energy`` reference energy.
    """
    if not (
        neb_cfg.freeze_core_geometry
        and neb_cfg.n_core_mobile is not None
        and int(neb_cfg.n_core_mobile) > 0
    ):
        return react_ep, prod_ep
    n_slab_i = max(0, int(neb_cfg.n_slab))
    n_core_i = int(neb_cfg.n_core_mobile)
    if len(prod_ep) != len(react_ep) or n_slab_i + n_core_i > len(react_ep):
        return react_ep, prod_ep

    i0, i1 = n_slab_i, n_slab_i + n_core_i
    mic_cell, mic_pbc = _mic_matching_context(react_ep, n_slab=n_slab_i)
    pos_j, nums_j = _overlay_product_core(
        react_ep,
        np.asarray(prod_ep.get_positions(), dtype=float),
        np.asarray(prod_ep.numbers, dtype=int),
        n_slab=n_slab_i,
        n_core=n_core_i,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        max_lattice_shift=int(neb_cfg.neb_surface_max_lattice_shift),
    )
    ref_pos = np.asarray(react_ep.get_positions(), dtype=float)
    dlt = pos_j[i0:i1] - ref_pos[i0:i1]
    if mic_cell is not None and mic_pbc is not None:
        dlt, _ = find_mic_fast(dlt, mic_cell, mic_pbc)
    core_rms = float(np.sqrt(np.mean(np.sum(dlt * dlt, axis=1))))

    fixed_slab = (
        _fixed_atom_mask(react_ep)[:n_slab_i]
        if n_slab_i > 0
        else np.zeros(0, dtype=bool)
    )

    def _pin_frozen(target: Atoms, src_pos: np.ndarray) -> None:
        pinned = np.asarray(src_pos, dtype=float).copy()
        pinned[i0:i1] = ref_pos[i0:i1]
        if n_slab_i > 0 and np.any(fixed_slab):
            pinned[:n_slab_i][fixed_slab] = ref_pos[:n_slab_i][fixed_slab]
        target.set_positions(pinned, apply_constraint=False)

    _pin_frozen(prod_ep, pos_j)
    prod_ep.numbers = nums_j
    prod_ep.calc = None
    prod_ep.arrays.pop("forces", None)
    attach_core_fixatoms(react_ep, n_slab=n_slab_i, n_core=n_core_i)
    attach_core_fixatoms(prod_ep, n_slab=n_slab_i, n_core=n_core_i)

    if core_rms <= FROZEN_CORE_SNAP_TOL_A:
        return react_ep, prod_ep

    _clear_cached_energy_tags(prod_ep)
    if relaxer is not None:
        [(ep_energy, ep_relaxed)] = relaxer.relax_batch(
            [prod_ep], steps=_FROZEN_CORE_POLISH_STEPS
        )
        if not math.isfinite(float(ep_energy)):
            raise SCGOValidationError(
                f"Frozen-core product relaxation produced non-finite energy ({ep_energy})"
            )
        _pin_frozen(prod_ep, ep_relaxed.get_positions())
        attach_singlepoint_from_relax_output(
            prod_ep, ep_energy, ep_relaxed, require_forces=False
        )
        prod_ep.info["scgo_frozen_core_product_energy"] = float(ep_energy)
    elif calculator is not None:
        ep_energy = float(
            perform_local_relaxation(
                prod_ep,
                calculator,
                FIRE,
                fmax=float(neb_cfg.neb_fmax),
                steps=_FROZEN_CORE_POLISH_STEPS,
                center_after_relax=False,
                preserve_frame=True,
            )
        )
        if not math.isfinite(ep_energy):
            raise SCGOValidationError(
                f"Frozen-core product relaxation produced non-finite energy ({ep_energy})"
            )
        _pin_frozen(prod_ep, prod_ep.get_positions())
        prod_ep.info["scgo_frozen_core_product_energy"] = ep_energy
        prod_ep.calc = calculator
    else:
        logger.warning(
            "Frozen-core product core_rms=%.4f Å exceeds snap tolerance %.4f Å "
            "with neither relaxer nor calculator supplied; cleared stale energy "
            "tags without polishing product.",
            core_rms,
            FROZEN_CORE_SNAP_TOL_A,
        )

    return react_ep, prod_ep


def _reorder_product_to_match_reactant(
    reactant: Atoms,
    product: Atoms,
    *,
    n_slab: int,
    max_lattice_shift: int = 1,
) -> np.ndarray:
    """Reorder non-blockwise product atoms (positions and species) to match reactant."""
    n_atom = len(reactant)
    mic_cell, mic_pbc = _mic_matching_context(reactant, n_slab=n_slab)
    if 0 < n_slab < n_atom:
        # Lab-frame spatial matching: rotation-invariant fingerprints scramble
        # atom identities across equivalent slab sites and rigid/PBC alignment
        # cannot undo it.
        p_m, n_m = _permute_atoms_block_to_match(
            reactant[n_slab:],
            product[n_slab:],
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
        )
        pos = product.get_positions().copy()
        nums = product.numbers.copy()
        pos[n_slab:] = p_m
        nums[n_slab:] = n_m
        product.set_positions(pos, apply_constraint=False)
        product.numbers = nums
        return pos
    mapping = _match_atoms_by_fingerprint(
        reactant, product, mic_cell=mic_cell, mic_pbc=mic_pbc
    )
    product.set_positions(product.get_positions()[mapping], apply_constraint=False)
    product.numbers = product.numbers[mapping]
    return product.get_positions()
