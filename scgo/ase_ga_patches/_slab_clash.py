"""Cached slab–mobile and mobile–mobile clash helpers for CutAndSplicePairing.

These replace ASE-GA's ``atoms_too_close`` and ``atoms_too_close_two_sets`` in
the pairing inner loop.  The two key savings are:

1. **Slab-side caching** – slab positions are constant for the lifetime of the
   pairing operator.  The full PBC-expanded slab position array and a vectorised
   type-pair threshold table are built once (``SlabClashChecker.__init__``) and
   reused on every ``is_too_close`` call.

2. **No per-call** ``Atoms.copy`` – ``atoms_too_close`` copies the child on
   every call for tag-gathering; the mobile-mobile helper below operates
   directly on the position / number arrays that ``_evaluate_cut_positions`` already
   produces.

Semantic equivalence with ASE-GA:

- ``SlabClashChecker.is_too_close`` reproduces
  ``atoms_too_close_two_sets(slab, child, blmin)`` on standard supercells
  (``[-1, 0, 1]`` per periodic axis) and widens the periodic stencil up to
  ``[-4..4]`` via ``_pbc_neighbour_ranges`` when perpendicular cell altitudes
  are smaller than ``max(blmin)``.
- ``mobile_self_clash_arrays`` reproduces both the untagged (``skip_mask=None``)
  and tagged (``skip_mask=build_same_moiety_mask(...)``) branches of
  ``atoms_too_close`` directly on arrays without copying ``Atoms`` on every
  candidate.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from ase import Atoms
from scipy.spatial.distance import cdist, pdist

from scgo.initialization.steric_scoring import blmin_matrix
from scgo.system_types import SystemType, slab_is_search_target
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import (
    _get_reduced_mic_cell,
    _mic_lengths_fast,
    _normalize_cell_pbc,
    expand_periodic_images,
    find_mic_fast,
    pbc_neighbour_ranges as _pbc_neighbour_ranges,
    prepare_reduced_pbc_cell as _prepare_reduced_pbc_cell,
    triu_indices_cached,
    unwrap_connected_pbc,
    wrap_periodic_positions as _wrap_periodic_positions,
)


def gather_positions_by_tag(
    positions: np.ndarray,
    tags: np.ndarray,
    cell: Any,
    pbc: Any,
    *,
    skip_tag: int | None = None,
) -> tuple[np.ndarray, bool]:
    """Translate same-tag positions onto the MIC without allocating ``Atoms``."""
    pos = np.asarray(positions, dtype=float)
    if not bool(np.any(pbc)):
        return pos, False
    tag_arr = np.asarray(tags)
    out: np.ndarray | None = None
    for tag in np.unique(tag_arr):
        if skip_tag is not None and int(tag) == int(skip_tag):
            continue
        indices = np.flatnonzero(tag_arr == tag)
        if len(indices) <= 1:
            continue
        src = pos if out is None else out
        vectors, _ = find_mic_fast(src[indices[1:]] - src[indices[0]], cell, pbc)
        new_pos = src[indices[0]] + vectors
        if not np.allclose(new_pos, src[indices[1:]], rtol=0.0, atol=1e-12):
            if out is None:
                out = pos.copy()
            out[indices[1:]] = new_pos
    return (pos, False) if out is None else (out, True)


def build_mobile_units(
    tags: np.ndarray,
    eligible_indices: np.ndarray | None = None,
    *,
    use_tags: bool = True,
    split_core_tag: bool = False,
    sort_tags: bool = False,
) -> list[np.ndarray]:
    """Partition ``eligible_indices`` (or all atoms) into atomic or rigid-moiety index arrays."""
    tag_arr = np.asarray(tags, dtype=int)
    idxs = (
        np.arange(len(tag_arr), dtype=int)
        if eligible_indices is None
        else np.asarray(eligible_indices, dtype=int)
    )
    if idxs.size == 0:
        return []
    if not use_tags:
        return [np.array([int(i)], dtype=int) for i in idxs]
    units: list[np.ndarray] = []
    if sort_tags:
        for tv in np.unique(tag_arr[idxs]):
            grp = idxs[tag_arr[idxs] == int(tv)]
            if split_core_tag and int(tv) == 0:
                units.extend(grp[i : i + 1] for i in range(len(grp)))
            else:
                units.append(grp)
        return units
    seen: set[int] = set()
    for idx in idxs:
        i_int = int(idx)
        t_val = int(tag_arr[i_int])
        if t_val == 0 and split_core_tag:
            units.append(np.array([i_int], dtype=int))
        elif t_val not in seen:
            seen.add(t_val)
            units.append(idxs[tag_arr[idxs] == t_val])
    return units


def unwrap_ga_mobile_pbc(
    atoms: Atoms,
    system_type: SystemType,
    *,
    gather_tags: bool = True,
    unwrap_cluster: bool = True,
) -> None:
    """MIC-unwrap tagged moieties and/or finite mobile cluster across PBC."""
    pbc = atoms.get_pbc()
    if not bool(np.any(pbc)):
        return
    is_sheet = slab_is_search_target(system_type)
    if gather_tags:
        # Only star-gather finite molecular moieties (tag != 0); finite tag == 0
        # cores can exceed L/2 and must be unwrapped via MST connectivity instead.
        gathered, changed = gather_positions_by_tag(
            atoms.get_positions(), atoms.get_tags(), atoms.get_cell(), pbc, skip_tag=0
        )
        if changed:
            atoms.set_positions(gathered, apply_constraint=False)
    n = len(atoms)
    if not unwrap_cluster or is_sheet or n <= 1:
        return
    pos, tags = atoms.get_positions(), np.asarray(atoms.get_tags())
    units = build_mobile_units(tags, use_tags=True, split_core_tag=True)
    if len(units) <= 1:
        return
    unwrapped = unwrap_connected_pbc(
        pos, atoms.get_cell(), pbc, units=None if len(units) == n else units
    )
    if not np.allclose(unwrapped, pos, rtol=0.0, atol=1e-8):
        atoms.set_positions(unwrapped, apply_constraint=False)


class SlabClashChecker:
    """Pre-computes and caches slab positions (with PBC images) for fast clash screening.

    Parameters
    ----------
    slab_numbers:
        Integer atomic numbers of the slab atoms (1-D int array, length N_slab).
    slab_positions:
        Cartesian positions of the slab atoms (N_slab × 3).
    cell:
        3×3 unit-cell matrix (same convention as ``Atoms.get_cell()``).
    pbc:
        Boolean PBC flags along each axis (length 3).
    blmin:
        Minimum-distance dict ``{(Z1, Z2): distance_Angstrom}``.
    """

    def __init__(
        self,
        slab_numbers: np.ndarray,
        slab_positions: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        blmin: dict,
    ) -> None:
        self._num_slab = np.asarray(slab_numbers, dtype=int)

        # Build all PBC image displacements once via geometry_math.expand_periodic_images.
        slab_pos_raw = np.asarray(slab_positions, dtype=float)
        expanded, n_images, work_cell, eff_pbc, has_pbc = expand_periodic_images(
            slab_pos_raw,
            cell,
            pbc,
            max_cutoff=float(max(blmin.values())) if blmin else 0.0,
        )
        self._eff_cell = work_cell
        self._eff_pbc = eff_pbc
        self._has_pbc = has_pbc
        self._slab_expanded = np.array(expanded, dtype=float, copy=True)
        self._slab_expanded.setflags(write=False)
        self._n_images = n_images
        self._blmin = dict(blmin)
        self._req_sq_cache: BoundedLRUCache[bytes, np.ndarray] = BoundedLRUCache(16)

    def is_too_close(
        self, mobile_numbers: np.ndarray, mobile_positions: np.ndarray
    ) -> bool:
        """Return True when any mobile atom is within blmin distance of a slab atom."""
        mob_num = np.ascontiguousarray(mobile_numbers, dtype=int)
        mob_pos_raw = np.asarray(mobile_positions, dtype=float)

        if len(mob_pos_raw) == 0 or len(self._slab_expanded) == 0:
            return False

        mob_pos = _wrap_periodic_positions(
            mob_pos_raw, self._eff_cell, self._eff_pbc, self._has_pbc
        )

        # Squared Euclidean distance avoids N_mob * n_images * N_slab sqrts.
        dists_sq = cdist(mob_pos, self._slab_expanded, metric="sqeuclidean").reshape(
            len(mob_pos), self._n_images, len(self._num_slab)
        )
        key = mob_num.tobytes()
        req_sq = self._req_sq_cache.get(key)
        if req_sq is None:
            req_sq = blmin_matrix(mob_num, self._blmin, self._num_slab) ** 2
            req_sq.setflags(write=False)
            self._req_sq_cache.put(key, req_sq)
        return bool(np.any(dists_sq < req_sq[:, None, :]))


def resolve_split_tag_zero(
    split_core_tag: bool,
    system_type: SystemType,
    target_tags: Any = None,
) -> bool:
    """True when tag-0 core atoms should be split individually rather than grouped."""
    return bool(split_core_tag) and (
        slab_is_search_target(system_type)
        or target_tags is None
        or 0 in {int(t) for t in target_tags}
    )


def build_same_moiety_mask(
    tags: np.ndarray, *, split_tag_zero: bool = True
) -> np.ndarray:
    """Return boolean ``(N, N)`` mask of pairs exempted from self-clash checks."""
    tag_arr = np.asarray(tags, dtype=int)
    if split_tag_zero:
        same_moiety = (tag_arr[:, None] == tag_arr[None, :]) & (tag_arr[:, None] != 0)
        np.fill_diagonal(same_moiety, True)
        return same_moiety
    return tag_arr[:, None] == tag_arr[None, :]


def mobile_self_clash_arrays(
    numbers: np.ndarray,
    positions: np.ndarray,
    pbc: np.ndarray,
    cell: np.ndarray,
    blmin: dict,
    *,
    req_matrix: np.ndarray | None = None,
    skip_mask: np.ndarray | None = None,
    tags: np.ndarray | None = None,
    split_tag_zero: bool | None = None,
) -> bool:
    """Array-first mobile self-clash check using single-pass exact MIC when valid."""
    pos_raw = np.asarray(positions, dtype=np.float64)
    n = len(pos_raw)
    if n < 2 or (not blmin and req_matrix is None):
        return False

    req = (
        blmin_matrix(np.asarray(numbers, dtype=int), blmin)
        if req_matrix is None
        else req_matrix
    )
    cell_arr, pbc_arr = _normalize_cell_pbc(cell, pbc)
    mic_cell = _get_reduced_mic_cell(cell_arr, pbc_arr)
    iu, ju = triu_indices_cached(n)
    same_u = skip_mask[iu, ju] if skip_mask is not None else None

    if not mic_cell.has_pbc:
        dists_sq_u = pdist(pos_raw, metric="sqeuclidean")
        req_sq_u = req[iu, ju] ** 2
        if same_u is not None:
            active = ~same_u
            return bool(np.any(dists_sq_u[active] < req_sq_u[active]))
        return bool(np.any(dists_sq_u < req_sq_u))

    max_req = float(np.max(req)) if req.size else 0.0
    max_span = 0.0
    if same_u is not None and bool(np.any(same_u)):
        same_vecs = pos_raw[ju[same_u]] - pos_raw[iu[same_u]]
        max_span = float(np.sqrt(np.max(np.einsum("ij,ij->i", same_vecs, same_vecs))))
    if (
        not mic_cell.use_ase_fallback
        and max_span + max_req + 1e-9 <= mic_cell.min_shift_len
    ):
        act_i, act_j = (iu[~same_u], ju[~same_u]) if same_u is not None else (iu, ju)
        if act_i.size == 0:
            return False
        dists_a = _mic_lengths_fast(pos_raw[act_j] - pos_raw[act_i], cell_arr, pbc_arr)
        return bool(np.any(dists_a < req[act_i, act_j]))

    work_cell, eff_pbc, has_pbc = _prepare_reduced_pbc_cell(cell_arr, pbc_arr)
    if split_tag_zero is None:
        if tags is not None and skip_mask is not None:
            z_idx = np.flatnonzero(np.asarray(tags, dtype=int) == 0)
            eff_split_zero = not (
                len(z_idx) >= 2 and bool(skip_mask[z_idx[0], z_idx[1]])
            )
        else:
            eff_split_zero = True
    else:
        eff_split_zero = bool(split_tag_zero)
    pos_for_wrap = pos_raw
    if tags is not None:
        pos_for_wrap, gathered = gather_positions_by_tag(
            pos_raw, tags, work_cell, eff_pbc, skip_tag=0
        )
        if gathered and same_u is not None and bool(np.any(same_u)):
            same_vecs = pos_for_wrap[ju[same_u]] - pos_for_wrap[iu[same_u]]
            max_span = float(
                np.sqrt(np.max(np.einsum("ij,ij->i", same_vecs, same_vecs)))
            )
    pos = _wrap_periodic_positions(
        pos_for_wrap,
        work_cell,
        eff_pbc,
        has_pbc,
        tags=tags,
        split_tag_zero=eff_split_zero,
    )
    # Exempt periodic-sheet / rigid tag==0 pairs across all image shifts when
    # split_tag_zero is False, while still checking finite moieties at T != 0.
    nonzero_skip_mask: np.ndarray | None = None
    if not eff_split_zero and tags is not None and skip_mask is not None:
        tag_arr = np.asarray(tags, dtype=int)
        tag0_pairs = (tag_arr[:, None] == 0) & (tag_arr[None, :] == 0) & skip_mask
        if bool(np.any(tag0_pairs)):
            nonzero_skip_mask = tag0_pairs
    # Include 2 * max_span because rigid moieties wrapped by anchor can extend
    # outside [0, 1) by up to max_span on either side of the cell boundary.
    neighbours = _pbc_neighbour_ranges(eff_pbc, work_cell, max_req + 2.0 * max_span)
    diag_idx = np.diag_indices(n)

    req_sq = req * req
    for nx, ny, nz in itertools.product(*neighbours):
        if (nx, ny, nz) < (0, 0, 0):
            continue
        dists_sq = cdist(
            pos,
            pos + work_cell.T @ np.array([nx, ny, nz], dtype=float),
            metric="sqeuclidean",
        )
        if nx == 0 and ny == 0 and nz == 0:
            dists_sq[skip_mask if skip_mask is not None else diag_idx] = np.inf
        elif nonzero_skip_mask is not None:
            dists_sq[nonzero_skip_mask] = np.inf
        if bool(np.any(dists_sq < req_sq)):
            return True
    return False
