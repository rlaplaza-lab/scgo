"""Cached slab–mobile and mobile–mobile clash helpers for CutAndSplicePairing.

These replace ASE-GA's ``atoms_too_close`` and ``atoms_too_close_two_sets`` in
the pairing inner loop.  The two key savings are:

1. **Slab-side caching** – slab positions are constant for the lifetime of the
   pairing operator.  The full PBC-expanded slab position array and a vectorised
   type-pair threshold table are built once (``SlabClashChecker.__init__``) and
   reused on every ``is_too_close`` call.

2. **No per-call** ``Atoms.copy`` – ``atoms_too_close`` copies the child on
   every call for tag-gathering; the mobile-mobile helper below operates
   directly on the position / number arrays that ``_get_pairing`` already
   produces.

Semantic equivalence with ASE-GA:

- ``SlabClashChecker.is_too_close`` reproduces
  ``atoms_too_close_two_sets(slab, child, blmin)`` on standard supercells
  (``[-1, 0, 1]`` per periodic axis) and widens the periodic stencil up to
  ``[-4..4]`` via ``_pbc_neighbour_ranges`` when perpendicular cell altitudes
  are smaller than ``max(blmin)``.
- ``mobile_too_close_no_copy`` reproduces the ``use_tags=False`` branch of
  ``atoms_too_close(child, blmin, use_tags=False)`` without calling
  ``atoms.copy()`` on every pairing candidate.
- ``mobile_too_close_tagged`` reproduces the ``use_tags=True`` branch of
  ``atoms_too_close``.  It still copies the child before ``gather_atoms_by_tag``
  (required — the original child must remain unmodified for ``slab + child``),
  but is otherwise self-contained and does not call ASE-GA's helper.
"""

from __future__ import annotations

import itertools

from typing import Any

import numpy as np
from ase import Atoms
from ase.geometry import wrap_positions
from scipy.spatial.distance import cdist

from scgo.ase_ga_patches._tag_gather import (
    gather_atoms_by_tag,
    periodic_sheet_tag_to_skip,
)
from scgo.initialization.steric_scoring import _blmin_matrix
from scgo.system_types import SystemType
from scgo.utils.geometry_math import gauss_reduce_2d_vectors


def _pbc_neighbour_ranges(
    pbc: Any,
    cell: np.ndarray | None = None,
    max_cutoff: float | None = None,
) -> list[list[int]]:
    """Periodic image stencil per axis derived from perpendicular cell altitudes.

    Defaults to ``[-1, 0, 1]`` on standard supercells where each periodic
    altitude exceeds ``max_cutoff``, and widens automatically on narrow or
    skewed unit cells so sub-altitude periodic clashes are never missed.
    """
    altitudes: np.ndarray | None = None
    if cell is not None and max_cutoff is not None and float(max_cutoff) > 0.0:
        cell_arr = np.asarray(cell, dtype=float)
        if cell_arr.shape == (3, 3):
            det = abs(float(np.linalg.det(cell_arr)))
            if det > 1e-8:
                recip = np.linalg.inv(cell_arr).T
                recip_norms = np.linalg.norm(recip, axis=1)
                altitudes = np.where(
                    recip_norms > 1e-12,
                    1.0 / np.maximum(recip_norms, 1e-12),
                    np.inf,
                )
            else:
                vec_norms = np.linalg.norm(cell_arr, axis=1)
                altitudes = np.where(vec_norms > 1e-12, vec_norms, np.inf)

    ranges: list[list[int]] = []
    for i in range(3):
        if not bool(pbc[i]):
            ranges.append([0])
            continue
        n_img = 1
        if (
            altitudes is not None
            and max_cutoff is not None
            and np.isfinite(altitudes[i])
            and altitudes[i] > 1e-8
        ):
            n_img = max(
                1, min(4, int(np.ceil(float(max_cutoff) / float(altitudes[i]))))
            )
        ranges.append(list(range(-n_img, n_img + 1)))
    return ranges


def _max_blmin_cutoff(blmin: dict) -> float:
    if not blmin:
        return 0.0
    return float(max(blmin.values()))


def _prepare_reduced_pbc_cell(
    cell: Any, pbc: Any
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(reduced_cell, effective_pbc, has_pbc)`` with 2D Gauss-reduced periodic axes."""
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool)
    if cell_arr.shape != (3, 3) or pbc_arr.size != 3:
        return cell_arr, pbc_arr, False
    eff_pbc = pbc_arr & (np.linalg.norm(cell_arr, axis=1) > 1e-12)
    has_pbc = bool(np.any(eff_pbc))
    if not has_pbc:
        return cell_arr, eff_pbc, False
    work_cell = cell_arr.copy()
    pbc_axes = [k for k in range(3) if eff_pbc[k]]
    if len(pbc_axes) == 2:
        red_vecs, _ = gauss_reduce_2d_vectors(work_cell[pbc_axes])
        work_cell[pbc_axes[0]] = red_vecs[0]
        work_cell[pbc_axes[1]] = red_vecs[1]
    return work_cell, eff_pbc, True


def _wrap_periodic_positions(
    positions: np.ndarray,
    cell_arr: np.ndarray,
    eff_pbc: np.ndarray,
    has_pbc: bool,
    *,
    tags: np.ndarray | None = None,
) -> np.ndarray:
    """Fold periodic coordinates into ``[0, 1)`` while keeping ``tag != 0`` moieties rigid."""
    pos = np.asarray(positions, dtype=float)
    if not has_pbc or len(pos) == 0:
        return pos
    if tags is None:
        return np.asarray(wrap_positions(pos, cell_arr, pbc=eff_pbc), dtype=float)
    out = pos.copy()
    tag_arr = np.asarray(tags, dtype=int)
    zero_mask = tag_arr == 0
    if bool(np.any(zero_mask)):
        out[zero_mask] = wrap_positions(out[zero_mask], cell_arr, pbc=eff_pbc)
    for t_val in np.unique(tag_arr[~zero_mask]):
        grp = np.flatnonzero(tag_arr == int(t_val))
        if len(grp) == 0:
            continue
        anchor = out[grp[0] : grp[0] + 1]
        wrapped_anchor = wrap_positions(anchor, cell_arr, pbc=eff_pbc)
        out[grp] += wrapped_anchor[0] - anchor[0]
    return out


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

        # Build all PBC image displacements once using Gauss-reduced cell + altitude bounds.
        slab_pos_raw = np.asarray(slab_positions, dtype=float)
        work_cell, eff_pbc, has_pbc = _prepare_reduced_pbc_cell(cell, pbc)
        self._eff_cell = work_cell
        self._eff_pbc = eff_pbc
        self._has_pbc = has_pbc
        slab_pos = _wrap_periodic_positions(slab_pos_raw, work_cell, eff_pbc, has_pbc)
        neighbours = _pbc_neighbour_ranges(eff_pbc, work_cell, _max_blmin_cutoff(blmin))
        images: list[np.ndarray] = []
        for nx, ny, nz in itertools.product(*neighbours):
            displacement = work_cell.T @ np.array([nx, ny, nz], dtype=float)
            images.append(slab_pos + displacement)
        # Shape: (n_images * N_slab, 3) – pre-expanded for a single cdist call.
        self._slab_expanded = np.vstack(images)  # (n_images * N_slab, 3)
        self._n_images = len(images)
        self._blmin = blmin

    def is_too_close(
        self, mobile_numbers: np.ndarray, mobile_positions: np.ndarray
    ) -> bool:
        """Return True when any mobile atom is within blmin distance of a slab atom.

        Semantically equivalent to
        ``atoms_too_close_two_sets(slab, child, blmin)`` where ``child``
        contains the mobile atoms and shares cell/pbc with the slab.

        Parameters
        ----------
        mobile_numbers:
            Atomic numbers of the mobile (child) atoms.
        mobile_positions:
            Cartesian positions of the mobile atoms.
        """
        mob_num = np.asarray(mobile_numbers, dtype=int)
        mob_pos_raw = np.asarray(mobile_positions, dtype=float)

        if len(mob_pos_raw) == 0 or len(self._slab_expanded) == 0:
            return False

        mob_pos = _wrap_periodic_positions(
            mob_pos_raw, self._eff_cell, self._eff_pbc, self._has_pbc
        )

        # One cdist over all PBC images of the slab – vectorised, no Python loop
        # over images. Shape: (N_mobile, n_images, N_slab).
        dists = cdist(mob_pos, self._slab_expanded).reshape(
            len(mob_pos), self._n_images, len(self._num_slab)
        )
        req_matrix = _blmin_matrix(mob_num, self._blmin, self._num_slab)
        return bool(np.any(dists < req_matrix[:, None, :]))


def mobile_too_close_no_copy(
    numbers: np.ndarray,
    positions: np.ndarray,
    pbc: np.ndarray,
    cell: np.ndarray,
    blmin: dict,
) -> bool:
    """Mobile-only self-clash check without copying the Atoms object.

    Reproduces the ``use_tags=False`` branch of
    ``atoms_too_close(child, blmin, use_tags=False)`` but operates on raw
    arrays and avoids the ``atoms.copy()`` inside that function.
    """
    num = np.asarray(numbers, dtype=int)
    pos_raw = np.asarray(positions, dtype=float)
    n = len(pos_raw)
    if n < 2:
        return False

    work_cell, eff_pbc, has_pbc = _prepare_reduced_pbc_cell(cell, pbc)
    pos = _wrap_periodic_positions(pos_raw, work_cell, eff_pbc, has_pbc)
    req_matrix = _blmin_matrix(num, blmin)
    diag_idx = np.diag_indices(n)
    max_req = float(np.max(req_matrix)) if req_matrix.size else 0.0
    neighbours = _pbc_neighbour_ranges(eff_pbc, work_cell, max_req)

    for nx, ny, nz in itertools.product(*neighbours):
        displacement = work_cell.T @ np.array([nx, ny, nz], dtype=float)
        pos_new = pos + displacement
        dists = cdist(pos, pos_new)
        if nx == 0 and ny == 0 and nz == 0:
            # Exclude self-pairs.
            dists[diag_idx] = np.inf
        if bool(np.any(dists < req_matrix)):
            return True
    return False


def mobile_too_close_tagged(
    child_atoms: Atoms,
    blmin: dict,
    *,
    system_type: SystemType,
    split_tag_zero: bool = True,
) -> bool:
    """Mobile self-clash when use_tags=True.

    When ``split_tag_zero=True`` (the default for mutable core / mobile-slab
    ``tag == 0`` atoms), only intra-moiety ``tag != 0`` pairs and self-pairs are
    exempted from ``blmin``, so all ``(tag=0, tag=0)`` inter-atom distances are
    checked. Pass ``split_tag_zero=False`` only when ``tag == 0`` represents a
    frozen rigid core block.
    """
    gathered = child_atoms.copy()
    gathered.set_constraint()
    gather_atoms_by_tag(
        gathered,
        skip_tag=periodic_sheet_tag_to_skip(system_type),
    )
    pbc = gathered.get_pbc()
    cell = gathered.get_cell()
    numbers = np.asarray(gathered.get_atomic_numbers(), dtype=int)
    raw_positions = np.asarray(gathered.get_positions(), dtype=float)
    tags = np.asarray(gathered.get_tags(), dtype=int)
    n = len(raw_positions)
    if n < 2:
        return False

    work_cell, eff_pbc, has_pbc = _prepare_reduced_pbc_cell(cell, pbc)
    positions = _wrap_periodic_positions(
        raw_positions, work_cell, eff_pbc, has_pbc, tags=tags
    )
    req_matrix = _blmin_matrix(numbers, blmin)
    if split_tag_zero:
        same_moiety = (tags[:, None] == tags[None, :]) & (tags[:, None] != 0)
        np.fill_diagonal(same_moiety, True)
    else:
        same_moiety = tags[:, None] == tags[None, :]
    max_req = float(np.max(req_matrix)) if req_matrix.size else 0.0
    neighbours = _pbc_neighbour_ranges(eff_pbc, work_cell, max_req)

    for nx, ny, nz in itertools.product(*neighbours):
        displacement = work_cell.T @ np.array([nx, ny, nz], dtype=float)
        pos_new = positions + displacement
        dists = cdist(positions, pos_new)
        if nx == 0 and ny == 0 and nz == 0:
            dists[same_moiety] = np.inf
        if bool(np.any(dists < req_matrix)):
            return True
    return False
