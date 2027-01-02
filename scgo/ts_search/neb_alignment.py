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
from ase.optimize import FIRE
from scipy.optimize import linear_sum_assignment

from scgo.cluster_adsorbate.constraints import attach_core_fixatoms
from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    is_auto_sentinel,
    is_penalty_energy,
)
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.system_types import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.ts_search.neb_checkpoint import (
    _clear_cached_energy_tags,
    attach_singlepoint_from_relax_output,
)
from scgo.ts_search.neb_endpoints import _align_fixbondlengths_to_reactant
from scgo.ts_search.neb_surface import (
    _SYMMETRY_ROT_ATOL,
    _SYMMETRY_SHIFT_DUP_TOL_A,
    _best_lattice_shift,
    _compact_bonded_positions,
    _displacement_score_improves,
    _inplane_periodic_axes,
    _mobile_bond_edge_set,
    _mobile_intact_components,
    _requires_surface_pbc_alignment,
    _shared_image_candidates,
    apply_inplane_symmetry,
    consistent_product_positions,
    inplane_symmetry_operations,
    symmetry_anchor_center,
    unwrap_breaks_mic,
)
from scgo.utils.comparators import (
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    get_shared_mobile_atom_indices,
    resolve_pair_cor_max,
)
from scgo.utils.geometry_math import (
    effective_mic_pbc,
    find_mic_fast,
    kabsch_proper_and_improper,
    pairwise_distances,
    rotation_matrix_axis_angle,
    unwrap_fragment_positions,
)
from scgo.utils.geometry_math import (
    kabsch_rotation as _kabsch_rotation,
)
from scgo.utils.helpers import (
    extract_energy_from_atoms,
    perform_local_relaxation,
    temporary_relaxer_preserve_frame,
)
from scgo.utils.logging import (
    get_logger,
)
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
)
from scgo.utils.validation import (
    extract_fixatoms_indices,
    extract_fixbondlengths_pairs,
)

logger = get_logger(__name__)

_FROZEN_CORE_POLISH_STEPS: int = 80
FROZEN_CORE_SNAP_TOL_A: float = 1e-4
_GAS_CORE_REMATCH_MAX_ITERS: int = 4


def _active_block_symbols(
    atoms: Atoms,
    blocks: ComparatorBlocks,
    component_weights: dict[str, float] | None,
) -> list[str]:
    """Return chemical symbols of atoms belonging to positive-weight comparator blocks."""
    all_syms = atoms.get_chemical_symbols()
    weights = component_weights or {}
    return [
        all_syms[i]
        for block in blocks.blocks
        if float(weights.get(block.role, 1.0)) > 0.0
        for i in block.indices
        if 0 <= i < len(all_syms)
    ] or all_syms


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
        active_syms_b = (
            _active_block_symbols(atoms1, blocks, component_weights)
            if is_auto_pcor
            else None
        )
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
    return np.asarray(reactant.cell.array, dtype=float), effective_mic_pbc(
        reactant, n_slab=n_slab
    )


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
    apply_shift: bool = True,
    fp1: np.ndarray | None = None,
    fp2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, atomic_numbers) for a2_block permuted to match a1_block.

    ``method``:
    - ``"fingerprint"``: local-distance fingerprints (rotation-robust).
    - ``"spatial"``: Hungarian on Cartesian distances. On a periodic cell the
      whole block shares one lattice image, chosen jointly with the permutation.
      Pass ``apply_shift=False`` to return only the reordered original coordinates
      without applying PBC compaction or lattice shifts.
    """
    if method == "spatial":
        positions, numbers, _shift = _permute_atoms_block_spatially(
            a1_block,
            a2_block,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            max_lattice_shift=max_lattice_shift,
            apply_shift=apply_shift,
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
    apply_shift: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute a2 onto a1 by one shared lattice image and a Cartesian assignment.

    Independent minimum-image distances let a wrapped atom of a dimer look
    closer to the wrong partner. The block is first made internally contiguous,
    then each candidate lattice vector is applied to every atom and the
    permutation is chosen from Cartesian distances. The third value is that
    shared translation, or zeros when there is no periodic cell or when
    ``apply_shift=False``. Gas matching (no MIC cell) keeps the historical
    sum-of-distances assignment and does not translate.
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

    comp1 = _compact_bonded_positions(a1_block, pbc=mic_pbc, fail_on_periodic=True)
    comp2 = (
        _compact_bonded_positions(a2_block, pbc=mic_pbc, fail_on_periodic=True)
        if comp1 is not None
        else None
    )
    if comp1 is None or comp2 is None:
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
        if not apply_shift:
            return pos2[order_arr], nums2[order_arr], no_shift
        mic_win, _ = find_mic_fast(pos2[order_arr] - pos1, mic_cell, mic_pbc)
        return pos1 + np.asarray(mic_win, dtype=float), nums2[order_arr], no_shift

    orig_pos2 = pos2
    pos1 = comp1
    pos2 = comp2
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
    if not apply_shift:
        return orig_pos2[best_order], nums2[best_order], no_shift
    return best_pos[best_order], nums2[best_order], best_shift


def _match_adsorbate_fragments_by_com(
    a1_ads: Atoms,
    a2_ads: Atoms,
    fragment_lengths: list[int],
    *,
    mic_cell: np.ndarray | None = None,
    mic_pbc: np.ndarray | list[bool] | None = None,
    max_lattice_shift: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute product adsorbate atoms so fragments match reactant by COM, then spatially."""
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

    # Single fragment: fall back to ordinary spatial block matching in the aligned frame.
    if len(fragment_lengths) <= 1:
        return _permute_atoms_block_to_match(
            a1_ads,
            a2_ads,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
            apply_shift=False,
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
            a1_ads,
            a2_ads,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
            apply_shift=False,
        )

    out_pos = np.empty_like(p_pos)
    out_num = np.empty_like(p_num)
    for row_i, col_j in zip(rows.tolist(), cols.tolist(), strict=True):
        rs, ps = frag_slices[int(row_i)], frag_slices[int(col_j)]
        p_blk, n_blk = _permute_atoms_block_to_match(
            a1_ads[rs],
            a2_ads[ps],
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
            apply_shift=False,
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
    max_lattice_shift: int = 1,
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
            max_lattice_shift=max_lattice_shift,
        )
    else:
        p_blk, n_blk = _permute_atoms_block_to_match(
            a1[t1:t2],
            a2[t1:t2],
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
            apply_shift=False,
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
    locked = {idx for pair in extract_fixbondlengths_pairs(reactant) for idx in pair}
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
    """Align product to reactant via energy-equivalent lattice images and slab symmetries.

    Single surface NEB alignment entry point: snaps each bonded mobile moiety
    collectively onto one in-plane lattice image (lone adatoms keep per-atom
    MIC) and evaluates discrete slab-validated proper rotations/sublattice
    shifts. Returns ``(positions, used_symmetry_copy)``.
    """
    ref_pos = reactant.get_positions()
    cell = np.asarray(reactant.cell.array, dtype=float)
    pbc_mic = effective_mic_pbc(reactant, n_slab=n_slab)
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
    mobile_idx = [int(i) for i in np.flatnonzero(mobile_mask)]
    if react_edges is None:
        react_edges = _mobile_bond_edge_set(
            reactant, mobile_idx, connectivity_factor, use_mic=True
        )
    base_prod_edges = (
        prod_edges
        if prod_edges is not None
        else _mobile_bond_edge_set(
            reactant, mobile_idx, connectivity_factor, use_mic=True, positions=prod
        )
    )
    base_components = _mobile_intact_components(
        reactant,
        prod,
        mobile_mask=comp_mask,
        connectivity_factor=connectivity_factor,
        react_edges=react_edges,
        prod_edges=base_prod_edges,
    )

    def _place(
        pos: np.ndarray,
        *,
        recompute_prod_edges: bool = False,
        cand_prod_edges: set[tuple[int, int]]
        | frozenset[tuple[int, int]]
        | None = None,
    ) -> np.ndarray:
        comps = (
            _mobile_intact_components(
                reactant,
                pos,
                mobile_mask=comp_mask,
                connectivity_factor=connectivity_factor,
                react_edges=react_edges,
                prod_edges=cand_prod_edges,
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
            deltas = out[score_mask] - pos[score_mask]
            if np.allclose(deltas, deltas[0], atol=1e-6):
                out[ads_rider_mask] = pos[ads_rider_mask] + deltas[0]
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
            and _compact_bonded_positions(
                reactant[mob_indices],
                pbc=pbc_mic,
                connectivity_factor=connectivity_factor,
                fail_on_periodic=True,
            )
            is None
        )
        has_unfixed_slab = bool(np.any(unfixed_slab_mask))
        eval_via_consistent = use_mic_cost and not wrap_periodic

        def _eval_cand(
            pos_cand: np.ndarray,
            cand_prod_edges: set[tuple[int, int]]
            | frozenset[tuple[int, int]]
            | None = None,
            *,
            already_placed: bool = False,
        ) -> tuple[np.ndarray, tuple[float, float]]:
            if eval_via_consistent:
                eval_pos = consistent_product_positions(
                    reactant,
                    pos_cand,
                    n_slab=int(n_slab),
                    connectivity_factor=connectivity_factor,
                    max_lattice_shift=int(max_lattice_shift),
                    react_edges=react_edges,
                    prod_edges=cand_prod_edges,
                )
                return (
                    eval_pos if ads_rider_mask is None else pos_cand,
                    _cartesian_displacement_score(ref_pos, eval_pos, score_mask),
                )
            placed_pos = (
                pos_cand
                if (already_placed or wrap_periodic)
                else _place(
                    pos_cand,
                    recompute_prod_edges=True,
                    cand_prod_edges=cand_prod_edges,
                )
            )
            return placed_pos, _cartesian_displacement_score(
                ref_pos, placed_pos, score_mask
            )

        _, best_sym_score = _eval_cand(
            best_pos,
            cand_prod_edges=base_prod_edges if ads_rider_mask is None else None,
            already_placed=True,
        )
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
                    wrap_periodic_sheet=use_mic_cost,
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
            cand_prod_edges = _mobile_bond_edge_set(
                reactant,
                mobile_idx,
                connectivity_factor,
                use_mic=True,
                positions=prod_sym,
            )
            cand_pos, score_sym = _eval_cand(
                prod_sym,
                cand_prod_edges=cand_prod_edges,
            )
            if _displacement_score_improves(score_sym, best_sym_score):
                best_sym_score = score_sym
                best_pos = cand_pos
                best_used_symmetry = True
        if best_used_symmetry and eval_via_consistent and ads_rider_mask is not None:
            best_pos = _place(best_pos, recompute_prod_edges=True)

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
    if 2 <= fit_stop < n_atoms:
        # Collinear cores (e.g., 2-atom dimers) leave axial roll around the
        # core axis degenerate in Kabsch SVD; resolve it analytically against
        # the remaining (adsorbate) atoms without changing the core alignment.
        _, s_ref, vt_ref = np.linalg.svd(p_ref_c, full_matrices=False)
        if s_ref[0] > 1e-8 and (len(s_ref) < 2 or s_ref[1] <= 1e-6 * s_ref[0]):
            axis = vt_ref[0]
            q_rem = (prod[fit_stop:] - center_prod) @ rot.T
            r_rem = ref_pos[fit_stop:] - center_ref
            q_perp = q_rem - (q_rem @ axis)[:, None] * axis
            r_perp = r_rem - (r_rem @ axis)[:, None] * axis
            c_val = float(np.sum(r_perp * q_perp))
            s_val = float(np.sum(r_perp * np.cross(axis, q_perp)))
            if c_val * c_val + s_val * s_val > 1e-16:
                rot = rotation_matrix_axis_angle(axis, math.atan2(s_val, c_val)) @ rot
    return (prod - center_prod) @ rot.T + center_ref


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
        )
        if not np.allclose(fp_core, pos_j[:n_core], atol=1e-12):
            fp_pos, fp_all_nums = pos_j.copy(), nums_j.copy()
            fp_pos[:n_core], fp_all_nums[:n_core] = fp_core, fp_nums
            seed_orders.append((fp_pos, fp_all_nums))

    identity_order = np.arange(n_core)
    best_pos, best_nums, best_ssd = pos_j, nums_j, float("inf")
    for base_p, base_n in seed_orders:
        c_prod0 = base_p[:n_core].mean(axis=0)
        prod_c0 = base_p[:n_core] - c_prod0
        if n_core >= 2:
            rot_prop, rot_refl = kabsch_proper_and_improper(ref_c, prod_c0)
        else:
            rot_prop, rot_refl = np.eye(3), np.diag([1.0, 1.0, -1.0])
        for is_refl, seed_rot in ((False, rot_prop), (True, rot_refl)):
            # Seed permutation from proper or reflected frame, then apply ONLY
            # proper SO(3) Kabsch rotations to original unreflected coordinates.
            cand_pos, cand_nums = base_p.copy(), base_n.copy()
            query_core = (base_p[:n_core] - c_prod0) @ seed_rot.T + c_ref
            skip_cand = False
            for step in range(_GAS_CORE_REMATCH_MAX_ITERS):
                order, _ = _hungarian_species_order(
                    ref_core, query_core, nums_i, cand_nums[:n_core], squared=True
                )
                if np.array_equal(order, identity_order):
                    if step == 0:
                        if is_refl:
                            skip_cand = True
                            break
                        cand_pos = (base_p - c_prod0) @ rot_prop.T + c_ref
                    break
                cand_pos[:n_core] = cand_pos[:n_core][order]
                cand_nums[:n_core] = cand_nums[:n_core][order]
                cand_pos = _align_product_kabsch_to_reactant(
                    reactant, cand_pos, n_slab=0, n_core_mobile=n_core
                )
                query_core = cand_pos[:n_core]
            if skip_cand:
                continue
            diff = cand_pos[:n_core] - ref_core
            ssd = float(np.sum(diff * diff))
            if ssd < best_ssd - 1e-12:
                best_ssd, best_pos, best_nums = ssd, cand_pos, cand_nums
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
    """Permute product core onto reactant and overlay mobile atoms (Kabsch gas / spatial slab)."""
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
        return np.asarray(atoms.cell.array, dtype=float), effective_mic_pbc(
            atoms, n_slab=n_slab
        )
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

    def _cached_fp(src_atoms: Atoms, start: int, stop: int) -> np.ndarray | None:
        if fp_cache is None:
            return None
        ck = (id(src_atoms), start, stop)
        fp = fp_cache.get(ck)
        if fp is None:
            fp = _local_distance_fingerprints(
                src_atoms[start:stop], cell=mic_cell, pbc=mic_pbc
            )
            fp_cache[ck] = fp
        return fp

    core_fp_i = (
        _cached_fp(atoms_i, 0, n_core)
        if (n_slab == 0 and 0 < n_core <= n_atoms)
        else None
    )
    core_fp_j = (
        _cached_fp(atoms_j, 0, n_core)
        if (n_slab == 0 and 0 < n_core <= n_atoms)
        else None
    )

    pos_j, nums_j = _overlay_product_core(
        atoms_i,
        np.asarray(atoms_j.get_positions(), dtype=float),
        np.asarray(atoms_j.numbers, dtype=int),
        n_slab=n_slab,
        n_core=n_core,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        max_lattice_shift=max_lattice_shift,
        core_fp_i=core_fp_i,
        core_fp_j=core_fp_j,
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
        matched_ads, _matched_ads_nums = _permute_atoms_block_to_match(
            ads_i,
            ads_j,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            method="spatial",
            max_lattice_shift=max_lattice_shift,
        )
        hop = _mic_norms(matched_ads - pos_i[a0:a1])
        ads_hop = float(np.max(hop))

    return core_rms, ads_hop


def _core_rms_against_reactant(
    ref_pos: np.ndarray,
    prod_pos: np.ndarray,
    *,
    n_slab: int,
    n_core: int,
    mic_cell: np.ndarray | None,
    mic_pbc: np.ndarray | None,
) -> float:
    """Return core RMS displacement (MIC when periodic) between product and reactant."""
    dlt = prod_pos[n_slab : n_slab + n_core] - ref_pos[n_slab : n_slab + n_core]
    if mic_cell is not None and mic_pbc is not None:
        dlt, _ = find_mic_fast(dlt, mic_cell, mic_pbc)
    return float(np.sqrt(np.mean(np.sum(dlt * dlt, axis=1))))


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
    force evaluations while preserving cached energy. When ``prod_ep`` came from
    a flexible-core database (``core_rms > 1e-4 Å``), it snaps the core and runs
    a short constrained adsorbate polish (up to 80 FIRE steps with
    ``[fixed_slab | core]`` frozen) so the product endpoint is stationary on the
    frozen-core PES and carries an updated ``scgo_frozen_core_product_energy``.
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
    orig_prod_pos = np.asarray(prod_ep.get_positions(), dtype=float)
    orig_prod_nums = np.asarray(prod_ep.numbers, dtype=int)
    cached_prod_energy = extract_energy_from_atoms(prod_ep)
    mic_cell, mic_pbc = _mic_matching_context(react_ep, n_slab=n_slab_i)
    pos_j, nums_j = _overlay_product_core(
        react_ep,
        orig_prod_pos,
        orig_prod_nums,
        n_slab=n_slab_i,
        n_core=n_core_i,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
        max_lattice_shift=int(neb_cfg.neb_surface_max_lattice_shift),
    )
    ref_pos = np.asarray(react_ep.get_positions(), dtype=float)
    core_rms = _core_rms_against_reactant(
        ref_pos,
        pos_j,
        n_slab=n_slab_i,
        n_core=n_core_i,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
    )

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
    n_ads_i = int(neb_cfg.n_adsorbate_mobile or 0)
    if n_ads_i > 0 and i1 + n_ads_i <= len(react_ep):
        _match_adsorbate_block(
            react_ep,
            prod_ep,
            n_slab_i,
            n_core_i,
            n_ads_i,
            mic_cell=mic_cell,
            mic_pbc=mic_pbc,
            adsorbate_fragment_lengths=neb_cfg.adsorbate_fragment_lengths,
            max_lattice_shift=int(neb_cfg.neb_surface_max_lattice_shift),
        )
    _align_fixbondlengths_to_reactant(prod_ep, react_ep.constraints)
    prod_ep.calc = None
    prod_ep.arrays.pop("forces", None)
    attach_core_fixatoms(react_ep, n_slab=n_slab_i, n_core=n_core_i)
    attach_core_fixatoms(prod_ep, n_slab=n_slab_i, n_core=n_core_i)

    if core_rms <= FROZEN_CORE_SNAP_TOL_A:
        if cached_prod_energy is not None and math.isfinite(float(cached_prod_energy)):
            e_f = float(cached_prod_energy)
            set_tags(prod_ep, potential_energy=e_f, raw_score=-e_f)
        return react_ep, prod_ep

    _clear_cached_energy_tags(prod_ep)
    polish_fmax = float(neb_cfg.neb_fmax)

    def _assert_polish_converged(
        polished: Atoms, *, converged_hint: bool | None = None
    ) -> None:
        if converged_hint is False:
            raise SCGOValidationError(
                f"Frozen-core product polish did not converge within "
                f"{_FROZEN_CORE_POLISH_STEPS} steps (fmax target={polish_fmax:.4g})"
            )
        tag_conv = get_tag(polished, "relax_converged", None)
        if tag_conv is False:
            raise SCGOValidationError(
                f"Frozen-core product polish did not converge within "
                f"{_FROZEN_CORE_POLISH_STEPS} steps (fmax target={polish_fmax:.4g})"
            )
        tag_fmax = get_tag(polished, "final_fmax", None)
        if tag_fmax is not None:
            fmax_val = float(tag_fmax)
            if not math.isfinite(fmax_val) or fmax_val > polish_fmax:
                raise SCGOValidationError(
                    f"Frozen-core product polish unconverged "
                    f"(final_fmax={fmax_val:.4g} > {polish_fmax:.4g})"
                )
        else:
            calc_res = getattr(getattr(polished, "calc", None), "results", None)
            if isinstance(calc_res, dict) and "forces" in calc_res:
                forces = np.asarray(calc_res["forces"], dtype=float)
                if forces.ndim == 2 and forces.shape == (len(polished), 3):
                    fixed = extract_fixatoms_indices(prod_ep)
                    mob_mask = np.ones(len(polished), dtype=bool)
                    for idx in fixed:
                        if 0 <= idx < len(polished):
                            mob_mask[idx] = False
                    if np.any(mob_mask):
                        mob_norms = np.linalg.norm(forces[mob_mask], axis=1)
                        max_f = float(np.max(mob_norms))
                        if not math.isfinite(max_f) or max_f > polish_fmax:
                            raise SCGOValidationError(
                                f"Frozen-core product polish unconverged "
                                f"(max_force={max_f:.4g} > {polish_fmax:.4g})"
                            )

    if relaxer is not None:
        had_ftol = hasattr(relaxer, "force_tol")
        old_ftol = getattr(relaxer, "force_tol", None)
        if had_ftol:
            relaxer.force_tol = polish_fmax
        try:
            with temporary_relaxer_preserve_frame(relaxer, True):
                [(ep_energy, ep_relaxed)] = relaxer.relax_batch(
                    [prod_ep], steps=_FROZEN_CORE_POLISH_STEPS
                )
        finally:
            if had_ftol:
                relaxer.force_tol = old_ftol
        if is_penalty_energy(float(ep_energy)):
            raise SCGOValidationError(
                f"Frozen-core product relaxation failed (energy={ep_energy})"
            )
        last_conv = getattr(relaxer, "last_batch_converged", None)
        conv_hint = (
            bool(last_conv[0])
            if isinstance(last_conv, (list, tuple)) and len(last_conv) > 0
            else None
        )
        _assert_polish_converged(ep_relaxed, converged_hint=conv_hint)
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
                fmax=polish_fmax,
                steps=_FROZEN_CORE_POLISH_STEPS,
                center_after_relax=False,
                preserve_frame=True,
                assign_penalty_on_non_finite=False,
            )
        )
        if is_penalty_energy(ep_energy):
            raise SCGOValidationError(
                f"Frozen-core product relaxation failed (energy={ep_energy})"
            )
        _assert_polish_converged(prod_ep)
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
        _assign_atom_block(product, n_slab, n_atom, p_m, n_m)
        return product.get_positions()
    mapping = _match_atoms_by_fingerprint(
        reactant, product, mic_cell=mic_cell, mic_pbc=mic_pbc
    )
    product.set_positions(product.get_positions()[mapping], apply_constraint=False)
    product.numbers = product.numbers[mapping]
    return product.get_positions()


def align_endpoints_for_interpolation(
    a1_copy: Atoms,
    a2_copy: Atoms,
    *,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    adsorbate_fragment_lengths: list[int] | None = None,
    surface_cell_remap: bool = True,
    neb_surface_max_lattice_shift: int = 1,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    allow_symmetry_copies: bool = True,
    freeze_core_geometry: bool = False,
) -> bool:
    """Align ``a2_copy`` onto ``a1_copy`` in-place and return ``moiety_breaks_mic``."""
    orig_a2_pos = a2_copy.get_positions().copy()
    orig_a2_nums = a2_copy.numbers.copy()
    orig_a2_cell = np.asarray(a2_copy.cell.array, dtype=float).copy()

    n_slab_i = int(n_slab)
    eff_lattice_shift = int(neb_surface_max_lattice_shift) if surface_cell_remap else 0
    n_atom = len(a1_copy)
    surface_pbc = _requires_surface_pbc_alignment(a1_copy, n_slab=n_slab_i)
    mic_cell, mic_pbc = _mic_matching_context(a1_copy, n_slab=n_slab_i)
    mobile_a1: list[int] = []
    if surface_pbc:
        anchor_a1 = set(range(n_slab_i)) | extract_fixatoms_indices(a1_copy)
        mobile_a1 = [idx for idx in range(n_atom) if idx not in anchor_a1]
        if len(mobile_a1) >= 2:
            compacted_r = _compact_bonded_positions(
                a1_copy[mobile_a1],
                pbc=effective_mic_pbc(a1_copy, n_slab=n_slab_i),
                connectivity_factor=connectivity_factor,
            )
            r_pos = a1_copy.get_positions().copy()
            if bool(np.any(np.abs(compacted_r - r_pos[mobile_a1]) > 1e-8)):
                r_pos[mobile_a1] = compacted_r
                a1_copy.set_positions(r_pos, apply_constraint=False)
                _clear_cached_energy_tags(a1_copy)
        react_edges: set[tuple[int, int]] | None = _mobile_bond_edge_set(
            a1_copy, mobile_a1, connectivity_factor, use_mic=True
        )
    else:
        react_edges = None

    align_kw: dict[str, Any] = {
        "n_slab": n_slab_i,
        "surface_cell_remap": surface_cell_remap,
        "surface_max_lattice_shift": neb_surface_max_lattice_shift,
        "allow_symmetry_copies": allow_symmetry_copies,
        "connectivity_factor": connectivity_factor,
        "react_edges": react_edges,
    }
    used_symmetry_copy = False
    if (
        n_core_mobile is not None
        and n_adsorbate_mobile is not None
        and n_slab_i + int(n_core_mobile) + int(n_adsorbate_mobile) == n_atom
    ):
        n_core_b, n_ads_b = int(n_core_mobile), int(n_adsorbate_mobile)
        if n_core_b == 0:
            ads_match_kw: dict[str, Any] = {
                "mic_cell": mic_cell,
                "mic_pbc": mic_pbc,
                "adsorbate_fragment_lengths": adsorbate_fragment_lengths,
                "max_lattice_shift": eff_lattice_shift,
            }
            _match_adsorbate_block(
                a1_copy, a2_copy, n_slab_i, 0, n_ads_b, **ads_match_kw
            )
            if surface_pbc:
                pos_j, used_symmetry_copy = align_product_for_neb(
                    a1_copy, a2_copy.get_positions(), n_core_mobile=0, **align_kw
                )
                a2_copy.set_positions(pos_j, apply_constraint=False)
                if used_symmetry_copy and adsorbate_fragment_lengths:
                    _match_adsorbate_block(
                        a1_copy, a2_copy, n_slab_i, 0, n_ads_b, **ads_match_kw
                    )
        else:
            core_sl = slice(n_slab_i, n_slab_i + n_core_b)
            core_already_aligned = (
                freeze_core_geometry
                and np.array_equal(a2_copy.numbers[core_sl], a1_copy.numbers[core_sl])
                and _core_rms_against_reactant(
                    a1_copy.get_positions(),
                    a2_copy.get_positions(),
                    n_slab=n_slab_i,
                    n_core=n_core_b,
                    mic_cell=mic_cell,
                    mic_pbc=mic_pbc,
                )
                <= FROZEN_CORE_SNAP_TOL_A
            )
            if core_already_aligned:
                pos_j = a2_copy.get_positions().copy()
                nums_j = np.asarray(a2_copy.numbers, dtype=int).copy()
            else:
                pos_j, nums_j = _overlay_product_core(
                    a1_copy,
                    a2_copy.get_positions(),
                    np.asarray(a2_copy.numbers, dtype=int),
                    n_slab=n_slab_i,
                    n_core=n_core_b,
                    mic_cell=mic_cell,
                    mic_pbc=mic_pbc,
                    max_lattice_shift=eff_lattice_shift,
                )
            if surface_pbc and not freeze_core_geometry:
                pos_j, used_symmetry_copy = align_product_for_neb(
                    a1_copy,
                    pos_j,
                    n_core_mobile=n_core_b,
                    core_only_components=True,
                    **align_kw,
                )
            if freeze_core_geometry:
                pos_j = pos_j.copy()
                pos_j[core_sl] = a1_copy.get_positions()[core_sl]
            a2_copy.set_positions(pos_j, apply_constraint=False)
            a2_copy.numbers = nums_j
            _match_adsorbate_block(
                a1_copy,
                a2_copy,
                n_slab_i,
                n_core_b,
                n_ads_b,
                mic_cell=mic_cell,
                mic_pbc=mic_pbc,
                adsorbate_fragment_lengths=adsorbate_fragment_lengths,
                max_lattice_shift=eff_lattice_shift,
            )
            if surface_pbc and n_ads_b > 0:
                ads_mask = np.zeros(n_atom, dtype=bool)
                ads_mask[n_slab_i + n_core_b : n_slab_i + n_core_b + n_ads_b] = True
                anchor_mask = _anchor_mask(
                    a1_copy, n_slab=n_slab_i, fixed_mask=_fixed_atom_mask(a1_copy)
                )
                pbc_mic_arr = effective_mic_pbc(a1_copy, n_slab=n_slab_i)
                axis_a, axis_b = _inplane_periodic_axes(pbc_mic_arr)
                ads_components = _mobile_intact_components(
                    a1_copy,
                    a2_copy.get_positions(),
                    mobile_mask=ads_mask,
                    connectivity_factor=connectivity_factor,
                    react_edges=react_edges,
                )
                a2_copy.set_positions(
                    _collective_mobile_lattice_snap(
                        a1_copy.get_positions(),
                        a2_copy.get_positions(),
                        np.asarray(a1_copy.cell.array, dtype=float),
                        pbc_mic_arr,
                        ads_components,
                        axis_a=axis_a,
                        axis_b=axis_b,
                        max_shift=neb_surface_max_lattice_shift,
                        enable_cell_remap=surface_cell_remap,
                        score_mask=ads_mask,
                        anchor_mask=anchor_mask,
                    ),
                    apply_constraint=False,
                )
    else:
        pos_j = _reorder_product_to_match_reactant(
            a1_copy,
            a2_copy,
            n_slab=n_slab_i,
            max_lattice_shift=eff_lattice_shift,
        )
        pos_j, used_symmetry_copy = align_product_for_neb(
            a1_copy, pos_j, n_core_mobile=n_core_mobile, **align_kw
        )
        if not surface_pbc:
            n_fit = (
                int(n_core_mobile)
                if n_core_mobile is not None and int(n_core_mobile) > 0
                else n_atom
            )
            pos_j, nums_j = _rematch_gas_core_and_kabsch(
                a1_copy,
                pos_j,
                np.asarray(a2_copy.numbers, dtype=int),
                n_core=n_fit,
                include_fingerprint_seed=False,
            )
            a2_copy.numbers = nums_j
        a2_copy.set_positions(pos_j, apply_constraint=False)

    if surface_pbc:
        a2_copy.set_cell(a1_copy.cell)
        a2_copy.pbc = a1_copy.pbc

    # Unwrap mobile atoms into reactant's continuous R^3 frame so linear seeding
    # never splits intact moieties across PBC, while intra-image IDPP stays periodic.
    pre_unwrap = a2_copy.get_positions().copy()
    unwrapped = consistent_product_positions(
        a1_copy,
        pre_unwrap,
        n_slab=n_slab_i,
        connectivity_factor=connectivity_factor,
        max_lattice_shift=eff_lattice_shift,
        react_edges=react_edges,
    )
    moiety_unwrapped = bool(np.any(np.abs(unwrapped - pre_unwrap) > 1e-8))
    if moiety_unwrapped:
        a2_copy.set_positions(unwrapped, apply_constraint=False)
        a2_copy.info["scgo_moiety_unwrapped"] = True

    # Check ALL aligned mobile atoms on surface_pbc directly (including moieties
    # already placed outside the MIC Voronoi cell by _align_product_surface_pbc).
    moiety_breaks_mic = False
    if surface_pbc and mobile_a1:
        moiety_breaks_mic = unwrap_breaks_mic(
            a1_copy.get_positions()[mobile_a1],
            a2_copy.get_positions()[mobile_a1],
            cell=a1_copy.cell,
            pbc=a1_copy.pbc,
        )
        if moiety_breaks_mic:
            a2_copy.info["scgo_moiety_breaks_mic"] = True
    if used_symmetry_copy:
        a2_copy.info["scgo_symmetry_copy"] = True

    a2_transformed = (
        used_symmetry_copy
        or moiety_unwrapped
        or not np.array_equal(a2_copy.numbers, orig_a2_nums)
        or not np.allclose(a2_copy.get_positions(), orig_a2_pos, atol=1e-12)
        or not np.allclose(
            np.asarray(a2_copy.cell.array, dtype=float), orig_a2_cell, atol=1e-12
        )
    )
    if a2_transformed:
        _clear_cached_energy_tags(a2_copy)
    if a1_copy.constraints or a2_copy.constraints:
        _align_fixbondlengths_to_reactant(a2_copy, a1_copy.constraints)
    return moiety_breaks_mic
