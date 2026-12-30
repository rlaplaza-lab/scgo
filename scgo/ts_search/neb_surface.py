"""Surface-NEB helpers: moiety unwrap, slab symmetries, fidelity.

Gated by surface PBC (slab prefix or exactly two periodic axes). Gas bands are
untouched. Does not change NEB ``status``; fidelity fields are diagnostic only.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.data import chemical_symbols

from scgo.constants import (
    DEFAULT_FD_HESSIAN_DELTA_A,
    is_auto_sentinel,
)
from scgo.constants import HESSIAN_MAX_MOBILE as HESSIAN_MAX_MOBILE
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.atomic_radii import mean_covalent_bond_length
from scgo.initialization.geometry_helpers import (
    bonded_pairs,
    union_find_components,
)
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.cache import BoundedLRUCache
from scgo.utils.geometry_math import (
    effective_mic_pbc,
    effective_pbc_mask,
    find_mic_fast,
    gauss_reduce_2d_vectors,
    pairwise_distances,
    unwrap_connected_pbc,
)
from scgo.utils.helpers import hessian_eigval_to_ev, mass_frequency_scale
from scgo.utils.logging import get_logger
from scgo.utils.validation import (
    extract_fixatoms_indices,
)
from scgo.utils.validation import (
    extract_fixbondlengths_pairs as extract_fixbondlengths_pairs,
)

# Symmetry-aligned product single-point may not match the GO minimum.
SYMMETRY_DRIFT_EV: float = 0.1
# Finite-difference / analytical Hessian cutoff for imaginary-mode count.
# Once rigid-body Eckart and constraint nullspaces are projected out, -15 cm^-1
# separates heavy-metal (Pt/Au ~ -28..-47 cm^-1) reaction modes from numerical drift.
# ``HESSIAN_MAX_MOBILE`` is defined in ``scgo.constants`` and re-exported here.
FD_DELTA_A: float = DEFAULT_FD_HESSIAN_DELTA_A
IMAGINARY_CUTOFF_CM: float = -15.0
# Same-layer vertical band (Å) used to seed slab sublattice symmetry translations.
_SYMMETRY_SAME_LAYER_TOL_A: float = 0.45
# Lattice-image ranking tie tolerance (Å) for (max, rms) displacement scores.
_LATTICE_SCORE_TIE_A: float = 1e-8
_SLAB_MAP_DEFAULT_TOL_A: float = 0.1
_SLAB_MAP_D_COV_FRAC: float = 0.04
_SYMMETRY_ROT_ATOL: float = 1e-4
_SYMMETRY_SHIFT_DUP_TOL_A: float = 1e-3
_BRAVAIS_ORTHO_TOL: float = 1e-2
_ECKART_INERTIA_REL_TOL: float = 1e-4
# Mass-scaled Eckart rigid-body cutoff (cm^-1 at light-atom scale=1.0).
_ECKART_RIGID_GATE_CM: float = 250.0
_INPLANE_SYM_CACHE_MAX: int = 64
_INPLANE_SYM_CACHE: BoundedLRUCache[
    tuple[Any, ...],
    list[tuple[np.ndarray, np.ndarray]],
] = BoundedLRUCache(_INPLANE_SYM_CACHE_MAX)
# ASE Vibrations conversion (see ase.vibrations.data / vibrations.py).
_HBAR_TO_ENERGY = hessian_eigval_to_ev()

logger = get_logger(__name__)


def _requires_surface_pbc_alignment(reactant: Atoms, *, n_slab: int) -> bool:
    """True when surface MIC / in-plane lattice logic applies."""
    if int(n_slab) > 0:
        return True
    pbc = np.asarray(reactant.pbc, dtype=bool)
    return int(np.count_nonzero(pbc)) == 2


def _cell_array(cell: Any) -> np.ndarray:
    return np.asarray(getattr(cell, "array", cell), dtype=float)


def _infer_surface_normal_axis(pbc: np.ndarray | list[bool]) -> int:
    pbc_arr = np.asarray(pbc, dtype=bool)
    open_axes = [i for i in range(3) if not pbc_arr[i]]
    if len(open_axes) == 1:
        return int(open_axes[0])
    return 2


def _inplane_periodic_axes(pbc: np.ndarray | list[bool]) -> tuple[int, int]:
    pbc_arr = np.asarray(pbc, dtype=bool)
    periodic = [i for i in range(3) if pbc_arr[i]]
    if len(periodic) == 2:
        return int(periodic[0]), int(periodic[1])
    return 0, 1


def _pbc_for_mic_alignment(pbc: np.ndarray | list[bool]) -> np.ndarray:
    pbc_arr = np.asarray(pbc, dtype=bool).copy()
    pbc_arr[_infer_surface_normal_axis(pbc_arr)] = False
    return pbc_arr


def unwrap_breaks_mic(
    reactant_pos: np.ndarray,
    aligned_pos: np.ndarray,
    *,
    cell: Any,
    pbc: np.ndarray | list[bool],
) -> bool:
    """True when any aligned atom sits outside reactant's MIC Voronoi cell (so ``mic=True`` would undo it)."""
    r_arr = np.asarray(reactant_pos, dtype=float)
    a_arr = np.asarray(aligned_pos, dtype=float)
    if a_arr.size == 0 or a_arr.shape != r_arr.shape:
        return False
    pbc_mic = _pbc_for_mic_alignment(pbc)
    if not bool(np.any(pbc_mic)):
        return False
    raw_disp = a_arr - r_arr
    mic_disp, _ = find_mic_fast(raw_disp, _cell_array(cell), pbc_mic)
    return bool(
        np.max(np.linalg.norm(raw_disp - np.asarray(mic_disp, dtype=float), axis=1))
        > 1e-5
    )


def _bond_edge_set(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor | None,
    *,
    use_mic: bool,
) -> set[tuple[int, int]]:
    cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    i_idx, j_idx = bonded_pairs(atoms, cf, use_mic=use_mic)
    return {
        (int(i), int(j)) for i, j in zip(i_idx.tolist(), j_idx.tolist(), strict=True)
    }


def _mobile_bond_edge_set(
    atoms: Atoms,
    mobile_idx: Sequence[int],
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor | None,
    *,
    use_mic: bool = True,
    positions: np.ndarray | None = None,
) -> set[tuple[int, int]]:
    """Compute covalent bond edges on ``mobile_idx`` only and map indices back."""
    if len(mobile_idx) < 2:
        return set()
    idx_arr = np.asarray(mobile_idx, dtype=int)
    pos = (
        np.asarray(positions, dtype=float)[idx_arr]
        if positions is not None
        else atoms.get_positions()[idx_arr]
    )
    sub = Atoms(
        numbers=atoms.numbers[idx_arr],
        positions=pos,
        cell=atoms.cell,
        pbc=atoms.pbc,
    )
    sub_edges = _bond_edge_set(sub, connectivity_factor, use_mic=use_mic)
    out: set[tuple[int, int]] = set()
    for u, v in sub_edges:
        gu, gv = int(idx_arr[u]), int(idx_arr[v])
        out.add((gu, gv) if gu < gv else (gv, gu))
    return out


def _unwrap_mic_component(
    pos: np.ndarray,
    members: list[int],
    adjacency: dict[int, list[int]],
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    root: int,
) -> dict[int, np.ndarray] | None:
    """Place ``members`` at ``parent + MIC(bond)`` from ``root``.

    Returns ``None`` iff any cycle in the bonded subgraph has non-zero integer
    periodic lattice winding ``sum n_uv != (0, 0, 0) in Z^3`` (a percolating
    periodic slab layer / network rather than a finite molecule).
    """
    member_set = set(members)
    eff_pbc = effective_pbc_mask(cell, pbc)
    active = [ax for ax in range(3) if eff_pbc[ax]]
    pinv_active: np.ndarray | None = np.linalg.pinv(cell[active].T) if active else None
    placed = {root: np.asarray(pos[root], dtype=float).copy()}
    winding: dict[int, tuple[int, int, int]] = {root: (0, 0, 0)}
    queue: deque[int] = deque([root])
    while queue:
        parent = queue.popleft()
        nbrs = [nb for nb in adjacency.get(parent, ()) if nb in member_set]
        if not nbrs:
            continue
        w_parent = winding[parent]
        p_parent = placed[parent]
        raw_d = np.asarray(pos[nbrs] - pos[parent], dtype=float)
        targets, _ = find_mic_fast(raw_d, cell, pbc)
        targets_arr = np.asarray(targets, dtype=float)
        wrap_norms: np.ndarray | None = None
        coeffs: np.ndarray | None = None
        if pinv_active is not None:
            wrap_cart = raw_d - targets_arr
            wrap_norms = np.linalg.norm(wrap_cart, axis=1)
            coeffs = wrap_cart @ pinv_active.T
        for k_i, nb in enumerate(nbrs):
            if (
                wrap_norms is not None
                and coeffs is not None
                and float(wrap_norms[k_i]) > 1e-8
            ):
                dn = [0, 0, 0]
                for ax_k, ax in enumerate(active):
                    dn[ax] = int(np.rint(float(coeffs[k_i, ax_k])))
                w_prop = (
                    w_parent[0] + dn[0],
                    w_parent[1] + dn[1],
                    w_parent[2] + dn[2],
                )
            else:
                w_prop = w_parent
            if nb in placed:
                if w_prop != winding[nb]:
                    return None
                continue
            placed[nb] = p_parent + targets_arr[k_i]
            winding[nb] = w_prop
            queue.append(nb)
    return placed


def _component_is_periodic(
    pos: np.ndarray,
    members: list[int],
    adjacency: dict[int, list[int]],
    cell: np.ndarray,
    pbc: np.ndarray,
) -> bool:
    """True when MIC bonds on ``members`` do not close (a periodic network)."""
    if len(members) < 3:
        return False
    return (
        _unwrap_mic_component(pos, members, adjacency, cell, pbc, root=min(members))
        is None
    )


def _displacement_score_improves(
    challenger: tuple[float, float],
    incumbent: tuple[float, float],
) -> bool:
    """True when ``challenger`` has a smaller max, or a tied max and smaller RMS."""
    if challenger[0] < incumbent[0] - _LATTICE_SCORE_TIE_A:
        return True
    maxima_tie = abs(challenger[0] - incumbent[0]) <= _LATTICE_SCORE_TIE_A
    return maxima_tie and challenger[1] < incumbent[1] - _LATTICE_SCORE_TIE_A


def _best_lattice_shift(
    base_pos: np.ndarray,
    ref_pos: np.ndarray,
    shifts: Sequence[np.ndarray],
) -> np.ndarray:
    """Return the translation in ``shifts`` minimizing ``(max, rms)`` displacement to ``ref_pos``."""
    best_shift = np.zeros(3, dtype=float)
    best_score = (float("inf"), float("inf"))
    for shift in shifts:
        norms = np.linalg.norm(base_pos + shift - ref_pos, axis=1)
        score = (float(np.max(norms)), float(np.sqrt(np.mean(norms * norms))))
        if _displacement_score_improves(score, best_score):
            best_score = score
            best_shift = shift
    return best_shift


def _inplane_lattice_shifts(
    cell: np.ndarray,
    axis_a: int,
    axis_b: int,
    *,
    max_shift: int = 1,
) -> list[np.ndarray]:
    """Return integer in-plane lattice translation vectors up to ``±max_shift``."""
    if max_shift < 0:
        raise SCGOValidationError("max_shift must be non-negative")
    a_vec = cell[axis_a]
    b_vec = cell[axis_b]
    return [
        np.asarray(n1 * a_vec + n2 * b_vec, dtype=float)
        for n1 in range(-max_shift, max_shift + 1)
        for n2 in range(-max_shift, max_shift + 1)
    ]


def _unique_translation_vectors(shifts: list[np.ndarray]) -> list[np.ndarray]:
    """Drop duplicate Cartesian shifts (grid vectors and MIC wraps coincide)."""
    kept: list[np.ndarray] = []
    for shift in shifts:
        vec = np.asarray(shift, dtype=float).reshape(3)
        if any(float(np.linalg.norm(vec - prev)) <= 1e-6 for prev in kept):
            continue
        kept.append(vec)
    return kept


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
    """In-plane lattice images, plus per-atom MIC wraps when ``max_shift >= 1``."""
    shifts = _inplane_lattice_shifts(cell, axis_a, axis_b, max_shift=max_shift)
    if max_shift >= 1 and idx:
        index = np.asarray(idx, dtype=int)
        disp = prod_pos[index] - ref_pos[index]
        mic, _ = find_mic_fast(disp, cell, pbc)
        wrap = disp - np.asarray(mic, dtype=float)
        shifts.extend(-np.asarray(v, dtype=float) for v in wrap)
    return _unique_translation_vectors(shifts)


def _intact_nonperiodic_components_and_adjacency(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    mobile_mask: np.ndarray,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
) -> tuple[list[list[int]], dict[int, list[int]]]:
    """Return multi-atom non-periodic intact mobile components and their adjacency."""
    mobile_idx = [int(i) for i in np.flatnonzero(np.asarray(mobile_mask, dtype=bool))]
    if len(mobile_idx) < 2:
        return [], {}
    prod = np.asarray(product_positions, dtype=float)
    mobile_set = set(mobile_idx)
    if react_edges is None:
        react_edges = _mobile_bond_edge_set(
            reactant, mobile_idx, connectivity_factor, use_mic=True
        )
    if prod_edges is None:
        prod_edges = _mobile_bond_edge_set(
            reactant, mobile_idx, connectivity_factor, use_mic=True, positions=prod
        )
    intact = {
        edge
        for edge in (react_edges & prod_edges)
        if edge[0] in mobile_set and edge[1] in mobile_set
    }
    if not intact:
        return [], {}
    components, adjacency = _components_and_adjacency_from_edges(len(reactant), intact)
    has_pbc = any(bool(x) for x in reactant.pbc)
    if has_pbc:
        ref_pos = reactant.get_positions()
        cell = _cell_array(reactant.cell)
        pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    grouped: list[list[int]] = []
    for members in components.values():
        mob = [m for m in members if m in mobile_set]
        if len(mob) < 2:
            continue
        if has_pbc and _component_is_periodic(ref_pos, mob, adjacency, cell, pbc_mic):
            # Percolating 2D slab sheets are not finite moieties sharing one
            # Cartesian translation; let each periodic-sheet atom wrap via MIC.
            continue
        grouped.append(mob)
    return grouped, adjacency


def consistent_product_positions(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    n_slab: int = 0,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    max_lattice_shift: int = 1,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Unwrap intact mobile fragments so IDPP does not split them across PBC.

    Intact edges are covalent bonds present under MIC in both endpoints. Lone
    adatoms (size-1 components) keep per-atom MIC. The slab prefix and
    ``FixAtoms`` stay out of the fragment walk. Reactant coordinates are copied
    only onto atoms that are actually fixed; with no ``FixAtoms``, the whole
    slab prefix is pinned. The in-plane image search span matches
    ``neb_surface_max_lattice_shift`` (default ±1 cell).
    """
    prod = np.asarray(product_positions, dtype=float).copy()
    if not _requires_surface_pbc_alignment(reactant, n_slab=n_slab):
        return prod

    n_atoms = len(reactant)
    n_slab_i = max(0, int(n_slab))
    if n_slab_i >= n_atoms:
        return prod

    fixed = extract_fixatoms_indices(reactant)
    anchor = set(range(n_slab_i)) | fixed
    pin = fixed if fixed else set(range(n_slab_i))
    ref_pos = reactant.get_positions()
    out = prod.copy()
    for idx in pin:
        out[idx] = ref_pos[idx]
    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    shift_span = max(0, int(max_lattice_shift))
    unpinned_anchor = sorted(anchor - pin)
    if shift_span >= 1 and unpinned_anchor:
        d_anc, _ = find_mic_fast(
            out[unpinned_anchor] - ref_pos[unpinned_anchor], cell, pbc_mic
        )
        out[unpinned_anchor] = ref_pos[unpinned_anchor] + np.asarray(d_anc, dtype=float)

    mobile_mask = np.array([idx not in anchor for idx in range(n_atoms)], dtype=bool)
    mobile_indices = [idx for idx in range(n_atoms) if idx not in anchor]
    if shift_span < 1:
        return out

    multi_components, adjacency = _intact_nonperiodic_components_and_adjacency(
        reactant,
        prod,
        mobile_mask=mobile_mask,
        connectivity_factor=connectivity_factor,
        react_edges=react_edges,
        prod_edges=prod_edges,
    )
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)

    handled_mobile: set[int] = set()
    for mobile_members in multi_components:
        # Anchor root on the atom with minimum MIC displacement from reactant,
        # then unwrap intact product bonds around it (product MIC vectors keep
        # bond lengths exact even under 180-deg rotations across PBC).
        d_m, _ = find_mic_fast(
            out[mobile_members] - ref_pos[mobile_members], cell, pbc_mic
        )
        dists = np.linalg.norm(np.asarray(d_m, dtype=float), axis=1)
        root_idx = min(
            range(len(mobile_members)),
            key=lambda idx_m: (round(float(dists[idx_m]), 12), mobile_members[idx_m]),
        )
        root_atom = mobile_members[root_idx]
        unwrapped_comp = _unwrap_mic_component(
            prod, mobile_members, adjacency, cell, pbc_mic, root=root_atom
        )
        if unwrapped_comp is None:
            continue
        handled_mobile.update(mobile_members)
        comp_pos = np.array([unwrapped_comp[m] for m in mobile_members], dtype=float)
        ref_comp = ref_pos[mobile_members]
        shifts = _shared_image_candidates(
            ref_comp,
            comp_pos,
            list(range(len(mobile_members))),
            cell,
            pbc_mic,
            axis_a=axis_a,
            axis_b=axis_b,
            max_shift=shift_span,
        )
        best_shift = _best_lattice_shift(comp_pos, ref_comp, shifts)
        for m in mobile_members:
            out[m] = unwrapped_comp[m] + best_shift

    remaining_mobile = [idx for idx in mobile_indices if idx not in handled_mobile]
    if remaining_mobile:
        d_rem, _ = find_mic_fast(
            out[remaining_mobile] - ref_pos[remaining_mobile], cell, pbc_mic
        )
        out[remaining_mobile] = ref_pos[remaining_mobile] + np.asarray(
            d_rem, dtype=float
        )
    return out


def _mobile_intact_components(
    reactant: Atoms,
    product_positions: np.ndarray,
    *,
    mobile_mask: np.ndarray,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    react_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
    prod_edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """Group mobile atoms by intact MIC covalent bonds (multi-atom moieties + singletons)."""
    mobile_idx = [int(i) for i in np.flatnonzero(np.asarray(mobile_mask, dtype=bool))]
    if not mobile_idx:
        return []
    grouped, _ = _intact_nonperiodic_components_and_adjacency(
        reactant,
        product_positions,
        mobile_mask=mobile_mask,
        connectivity_factor=connectivity_factor,
        react_edges=react_edges,
        prod_edges=prod_edges,
    )
    seen = {idx for comp in grouped for idx in comp}
    grouped.extend([idx] for idx in mobile_idx if idx not in seen)
    return grouped


def _components_and_adjacency_from_edges(
    n_atoms: int,
    edges: set[tuple[int, int]] | frozenset[tuple[int, int]],
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Return ``(components, adjacency)`` from a non-empty covalent edge set."""
    if not edges:
        return {}, {}
    i_list = np.array([edge[0] for edge in edges], dtype=int)
    j_list = np.array([edge[1] for edge in edges], dtype=int)
    components = union_find_components(n_atoms, i_list, j_list)
    adjacency: dict[int, list[int]] = defaultdict(list)
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)
    return components, adjacency


def _bonded_components_and_adjacency(
    probe: Atoms,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Return ``(components, adjacency)`` from MIC covalent edges on ``probe``."""
    edges = _bond_edge_set(probe, connectivity_factor, use_mic=True)
    return _components_and_adjacency_from_edges(len(probe), edges)


@overload
def _compact_bonded_positions(
    atoms: Atoms,
    *,
    pbc: np.ndarray | list[bool],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    fail_on_periodic: Literal[False] = False,
) -> np.ndarray: ...


@overload
def _compact_bonded_positions(
    atoms: Atoms,
    *,
    pbc: np.ndarray | list[bool],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    fail_on_periodic: Literal[True],
) -> np.ndarray | None: ...


def _compact_bonded_positions(
    atoms: Atoms,
    *,
    pbc: np.ndarray | list[bool],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
    fail_on_periodic: bool = False,
) -> np.ndarray | None:
    """Return Cartesian-contiguous positions per bonded component (or ``None`` if periodic and ``fail_on_periodic``)."""
    pbc_arr = np.asarray(pbc, dtype=bool)
    pos = atoms.get_positions().copy()
    if len(atoms) < 2 or not bool(np.any(pbc_arr)):
        return pos
    probe = atoms.copy()
    probe.pbc = pbc_arr
    components, adjacency = _bonded_components_and_adjacency(probe, connectivity_factor)
    if not components:
        return pos
    cell = _cell_array(probe.cell)
    out = pos.copy()
    for members in components.values():
        if len(members) < 2:
            continue
        placed = _unwrap_mic_component(
            pos, members, adjacency, cell, pbc_arr, root=min(members)
        )
        if placed is None:
            if fail_on_periodic:
                return None
            continue
        for idx, xyz in placed.items():
            out[idx] = xyz
    return out


def _slab_species_groups_and_tol(
    slab_pos: np.ndarray,
    slab_numbers: np.ndarray | None,
) -> tuple[list[tuple[np.ndarray | None, np.ndarray]], float]:
    """Precompute per-species reference slices and covalent tolerance for slab matching."""
    if slab_numbers is None:
        return [(None, slab_pos)], _SLAB_MAP_DEFAULT_TOL_A
    nums = np.asarray(slab_numbers, dtype=int)
    if len(nums) != len(slab_pos):
        raise SCGOValidationError(
            f"slab_numbers length ({len(nums)}) must match slab_pos ({len(slab_pos)})"
        )
    uniq = np.unique(nums)
    syms = [
        chemical_symbols[int(z)] for z in uniq if 0 < int(z) < len(chemical_symbols)
    ]
    tol_eff = (
        _SLAB_MAP_D_COV_FRAC * mean_covalent_bond_length(syms)
        if syms
        else _SLAB_MAP_DEFAULT_TOL_A
    )
    groups: list[tuple[np.ndarray | None, np.ndarray]] = [
        (mask, slab_pos[mask]) for z in uniq for mask in (nums == z,)
    ]
    return groups, tol_eff


def _slab_maps_to_itself(
    slab_pos: np.ndarray,
    rot: np.ndarray,
    center: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    slab_numbers: np.ndarray | None = None,
    shift: np.ndarray | None = None,
    species_groups: list[tuple[np.ndarray | None, np.ndarray]] | None = None,
    tol_eff: float | None = None,
    rotated_base: np.ndarray | None = None,
) -> bool:
    """True when rotating slab about ``center`` (+ optional ``shift``) maps onto itself."""
    if len(slab_pos) == 0:
        return False
    if species_groups is None or tol_eff is None:
        species_groups, tol_eff = _slab_species_groups_and_tol(slab_pos, slab_numbers)
    rotated = (
        (slab_pos - center) @ rot.T + center if rotated_base is None else rotated_base
    )
    if shift is not None:
        rotated = rotated + np.asarray(shift, dtype=float).reshape(1, 3)

    return all(
        float(
            pairwise_distances(
                rotated if mask is None else rotated[mask],
                ref_pts,
                cell=cell,
                pbc=pbc,
                use_mic=True,
            )
            .min(axis=1)
            .max()
        )
        <= tol_eff
        for mask, ref_pts in species_groups
    )


def _bravais_2d_proper_rotations(
    cell: np.ndarray, axis_a: int, axis_b: int, normal_axis: int
) -> list[np.ndarray]:
    """Enumerate exact 2D Bravais proper rotations from unimodular ``M in SL_2(Z)``."""
    identity = np.eye(3, dtype=float)
    in_plane = [axis_a, axis_b]
    c_2d = cell[np.ix_(in_plane, in_plane)]
    if abs(float(np.linalg.det(c_2d))) < 1e-8:
        return [identity]
    c_2d, _ = gauss_reduce_2d_vectors(c_2d)
    inv_c = np.linalg.inv(c_2d)
    candidates: list[np.ndarray] = [identity]
    for m00, m01, m10, m11 in itertools.product((-1, 0, 1), repeat=4):
        if m00 * m11 - m01 * m10 != 1 or (m00, m01, m10, m11) == (1, 0, 0, 1):
            continue
        r_t = inv_c @ np.array([[m00, m01], [m10, m11]], dtype=float) @ c_2d
        if float(np.linalg.norm(r_t.T @ r_t - np.eye(2))) > _BRAVAIS_ORTHO_TOL:
            continue
        u_svd, _, vt_svd = np.linalg.svd(r_t.T)
        r_2d = u_svd @ vt_svd
        if float(np.linalg.det(r_2d)) < 0.0:
            continue
        r_3d = np.zeros((3, 3), dtype=float)
        r_3d[normal_axis, normal_axis] = 1.0
        r_3d[np.ix_(in_plane, in_plane)] = r_2d
        if not any(
            np.allclose(r_3d, prev, atol=_SYMMETRY_ROT_ATOL) for prev in candidates
        ):
            candidates.append(r_3d)
    return candidates


def _translate_origin_ops_to_center(
    origin_ops: list[tuple[np.ndarray, np.ndarray]],
    center: np.ndarray,
    cell: np.ndarray,
    pbc_mic: np.ndarray,
    normal_axis: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Translate origin-centered ``(R, t0)`` slab ops to rotation anchor ``center``."""
    if len(origin_ops) <= 1:
        return [(r.copy(), t.copy()) for r, t in origin_ops]
    raw_taus = np.array(
        [t0 + center @ r.T - center for r, t0 in origin_ops[1:]], dtype=float
    )
    mic_taus, _ = find_mic_fast(raw_taus, cell=cell, pbc=pbc_mic)
    mic_taus_arr = np.asarray(mic_taus, dtype=float).reshape(-1, 3)
    mic_taus_arr[:, normal_axis] = 0.0
    out: list[tuple[np.ndarray, np.ndarray]] = [
        (origin_ops[0][0].copy(), origin_ops[0][1].copy())
    ]
    out.extend(
        (r.copy(), tau.copy())
        for (r, _t0), tau in zip(origin_ops[1:], mic_taus_arr, strict=True)
    )
    return out


def inplane_symmetry_operations(
    reactant: Atoms,
    *,
    n_slab: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validated ``(rot, sublattice_shift)`` proper in-plane slab space-group operations."""
    identity = np.eye(3, dtype=float)
    zero_shift = np.zeros(3, dtype=float)
    n_slab_i = max(0, int(n_slab))
    if n_slab_i <= 0 or not _requires_surface_pbc_alignment(reactant, n_slab=n_slab_i):
        return [(identity, zero_shift)]

    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)
    normal_axis = _infer_surface_normal_axis(reactant.pbc)
    ref_pos = reactant.get_positions()
    slab_pos = ref_pos[:n_slab_i]
    slab_numbers = np.asarray(reactant.numbers[:n_slab_i], dtype=int)
    center = symmetry_anchor_center(
        reactant, n_slab=n_slab_i, fallback_to_slab_com=True
    )
    if center is None:
        return [(identity, zero_shift)]

    fixed = extract_fixatoms_indices(reactant)
    allow_sublattice_shifts = (not fixed) or all(i in fixed for i in range(n_slab_i))
    slab_key = (
        slab_numbers.tobytes(),
        (np.round(slab_pos, 6) + 0.0).tobytes(),
        (np.round(cell, 6) + 0.0).tobytes(),
        pbc_mic.tobytes(),
    )
    cache_key: tuple[Any, ...] = (
        ("origin", *slab_key)
        if allow_sublattice_shifts
        else ("fixed", *slab_key, (np.round(center, 6) + 0.0).tobytes())
    )
    cached_ops = _INPLANE_SYM_CACHE.get(cache_key)
    if cached_ops is not None:
        return (
            _translate_origin_ops_to_center(
                cached_ops, center, cell, pbc_mic, normal_axis
            )
            if allow_sublattice_shifts
            else [(r.copy(), t.copy()) for r, t in cached_ops]
        )

    candidates = _bravais_2d_proper_rotations(cell, axis_a, axis_b, normal_axis)
    species_groups, tol_eff = _slab_species_groups_and_tol(slab_pos, slab_numbers)
    kept: list[tuple[np.ndarray, np.ndarray]] = [(identity, zero_shift)]
    if not allow_sublattice_shifts:
        for rot in candidates:
            if not np.allclose(
                rot, identity, atol=_SYMMETRY_ROT_ATOL
            ) and _slab_maps_to_itself(
                slab_pos,
                rot,
                center,
                cell,
                pbc_mic,
                species_groups=species_groups,
                tol_eff=tol_eff,
            ):
                kept.append((rot, zero_shift.copy()))
        _INPLANE_SYM_CACHE.put(cache_key, [(r.copy(), t.copy()) for r, t in kept])
        return kept

    ref_z = int(slab_numbers[0])
    same_layer_mask = (slab_numbers == ref_z) & (
        np.abs(slab_pos[:, normal_axis] - float(slab_pos[0, normal_axis]))
        <= _SYMMETRY_SAME_LAYER_TOL_A
    )
    same_z_targets = slab_pos[same_layer_mask]
    for rot in candidates:
        is_id = bool(np.allclose(rot, identity, atol=_SYMMETRY_ROT_ATOL))
        rotated_base = slab_pos if is_id else slab_pos @ rot.T
        raw_taus = same_z_targets - rotated_base[0:1]
        mic_taus, _ = find_mic_fast(raw_taus, cell=cell, pbc=pbc_mic)
        mic_taus_arr = np.asarray(mic_taus, dtype=float).reshape(-1, 3)
        mic_taus_arr[:, normal_axis] = 0.0
        all_taus = (
            np.vstack([zero_shift[None, :], mic_taus_arr]) if is_id else mic_taus_arr
        )
        if len(all_taus) == 0:
            continue
        d_tau = pairwise_distances(all_taus, cell=cell, pbc=pbc_mic, use_mic=True)
        unique_idx: list[int] = [0] if is_id else []
        for k in range(1 if is_id else 0, len(all_taus)):
            if (
                not unique_idx
                or float(d_tau[k, unique_idx].min()) > _SYMMETRY_SHIFT_DUP_TOL_A
            ):
                unique_idx.append(k)
        for k in unique_idx[1:] if is_id else unique_idx:
            t0 = all_taus[k]
            if _slab_maps_to_itself(
                slab_pos,
                rot,
                zero_shift,
                cell,
                pbc_mic,
                shift=t0,
                species_groups=species_groups,
                tol_eff=tol_eff,
                rotated_base=rotated_base,
            ):
                kept.append((rot, t0.copy()))
    _INPLANE_SYM_CACHE.put(cache_key, [(r.copy(), t.copy()) for r, t in kept])
    return _translate_origin_ops_to_center(kept, center, cell, pbc_mic, normal_axis)


def apply_inplane_symmetry(
    positions: np.ndarray,
    rot: np.ndarray,
    *,
    center: np.ndarray,
    mobile_mask: np.ndarray,
    anchor_mask: np.ndarray,
    ref_pos: np.ndarray,
    shift: np.ndarray | None = None,
) -> np.ndarray:
    """Rotate mobile atoms about ``center`` (+ optional sublattice ``shift``); reset anchors."""
    out = np.asarray(positions, dtype=float).copy()
    transformed = (positions[mobile_mask] - center) @ rot.T + center
    if shift is not None:
        transformed = transformed + np.asarray(shift, dtype=float).reshape(1, 3)
    out[mobile_mask] = transformed
    out[anchor_mask] = ref_pos[anchor_mask]
    return out


def _circular_inplane_reference(
    coords: np.ndarray,
    cell: np.ndarray,
    pbc_mic: np.ndarray,
) -> np.ndarray:
    """PBC-invariant circular mean along periodic axes, arithmetic mean along open axis."""
    if len(coords) == 0:
        return np.zeros(3, dtype=float)
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)
    normal_axis = _infer_surface_normal_axis(pbc_mic)
    in_plane = [axis_a, axis_b]
    c_2d = cell[np.ix_(in_plane, in_plane)]
    out = coords.mean(axis=0).copy()
    if abs(float(np.linalg.det(c_2d))) < 1e-8:
        return out
    frac_2d = coords[:, in_plane] @ np.linalg.inv(c_2d)
    angles = 2.0 * np.pi * frac_2d
    mean_ang = np.arctan2(
        np.mean(np.sin(angles), axis=0), np.mean(np.cos(angles), axis=0)
    )
    mean_frac = np.mod(mean_ang / (2.0 * np.pi), 1.0)
    xy_cart = mean_frac @ c_2d
    out[axis_a] = float(xy_cart[0])
    out[axis_b] = float(xy_cart[1])
    out[normal_axis] = float(np.mean(coords[:, normal_axis]))
    return out


def symmetry_anchor_center(
    reactant: Atoms,
    *,
    n_slab: int,
    fallback_to_slab_com: bool = False,
) -> np.ndarray | None:
    """Slab atom nearest (MIC) to the reactant mobile circular COM, or None."""
    n_slab_i = max(0, int(n_slab))
    if n_slab_i <= 0:
        return None
    ref_pos = reactant.get_positions()
    slab_pos = ref_pos[:n_slab_i]
    if len(slab_pos) == 0:
        return None
    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    mobile = ref_pos[n_slab_i:]
    if len(mobile) == 0:
        if not fallback_to_slab_com:
            return None
        com = _circular_inplane_reference(slab_pos, cell, pbc_mic)
    else:
        com = _circular_inplane_reference(mobile, cell, pbc_mic)
    disp, _ = find_mic_fast(slab_pos - com, cell=cell, pbc=pbc_mic)
    anchor_idx = int(np.argmin(np.linalg.norm(disp, axis=1)))
    return slab_pos[anchor_idx].copy()


def ensure_symmetry_copy_energy(
    product_energy: float | None,
    reference_product_energy: float | None,
    *,
    used_symmetry_copy: bool,
) -> None:
    """Raise when a non-identity symmetry copy drifted above ``SYMMETRY_DRIFT_EV``.

    Raises:
        SCGOValidationError: If the drift check fails.
    """
    if (
        not used_symmetry_copy
        or product_energy is None
        or reference_product_energy is None
    ):
        return
    pe = float(product_energy)
    re = float(reference_product_energy)
    if not (math.isfinite(pe) and math.isfinite(re)):
        raise SCGOValidationError(
            "Initial NEB path rejected (symmetry copy): "
            f"non-finite product energy ({pe!r} vs reference {re!r})"
        )
    drift = abs(pe - re)
    if drift > SYMMETRY_DRIFT_EV:
        raise SCGOValidationError(
            "Initial NEB path rejected (symmetry copy): "
            f"aligned product energy drifted by {drift:.3f} eV "
            f"(limit {SYMMETRY_DRIFT_EV:.3f} eV)"
        )


def bond_set(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> frozenset[tuple[int, int]]:
    """Mobile–mobile covalent pairs (MIC), indices at or above ``n_slab``."""
    n_slab_i = max(0, int(n_slab))
    return frozenset(
        _mobile_bond_edge_set(
            atoms, range(n_slab_i, len(atoms)), connectivity_factor, use_mic=True
        )
    )


def _is_unimodal_profile(vals: np.ndarray, start: int, end: int) -> bool:
    """True when ``vals[start..end]`` has no strict interior local minimum."""
    return not any(
        vals[i] < vals[i - 1] and vals[i] < vals[i + 1] for i in range(start + 1, end)
    )


def classify_band(
    images: Sequence[Atoms],
    energies: Sequence[float] | np.ndarray,
    *,
    n_slab: int = 0,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[bool | None, bool | None]:
    """Return ``(fidelity_single_step, fidelity_energy_at_bond_change)``.

    Both are ``None`` when endpoints share the same bond set (no bond change).
    """
    if len(images) < 2:
        return None, None
    e = np.asarray(energies, dtype=float)
    if e.size != len(images) or not np.all(np.isfinite(e)):
        return None, None

    react_bonds = bond_set(
        images[0], n_slab=n_slab, connectivity_factor=connectivity_factor
    )
    prod_bonds = bond_set(
        images[-1], n_slab=n_slab, connectivity_factor=connectivity_factor
    )
    if react_bonds == prod_bonds:
        return None, None

    # Images repeated by identity (e.g. shared endpoints) reuse one bond set.
    bonds_by_id: dict[int, frozenset[tuple[int, int]]] = {
        id(images[0]): react_bonds,
        id(images[-1]): prod_bonds,
    }
    labels: list[str] = []
    for img in images:
        b = bonds_by_id.get(id(img))
        if b is None:
            b = bond_set(img, n_slab=n_slab, connectivity_factor=connectivity_factor)
            bonds_by_id[id(img)] = b
        if b == react_bonds:
            labels.append("reactant")
        elif b == prod_bonds:
            labels.append("product")
        else:
            labels.append("transition")

    transition_idx = [i for i, lab in enumerate(labels) if lab == "transition"]
    max_idx = int(np.argmax(e))
    if not transition_idx:
        if len(react_bonds ^ prod_bonds) != 1:
            return False, False
        switches = [i for i in range(len(labels) - 1) if labels[i] != labels[i + 1]]
        if len(switches) != 1 or labels[0] != "reactant" or labels[-1] != "product":
            return False, False
        k = switches[0]
        energy_at_bond = max_idx in (k, k + 1)
        unimodal = _is_unimodal_profile(e, 0, len(e) - 1)
        return bool(energy_at_bond and unimodal), bool(energy_at_bond)

    start_idx, end_idx = transition_idx[0], transition_idx[-1]
    contiguous = transition_idx == list(range(start_idx, end_idx + 1))
    energy_in_transition = start_idx <= max_idx <= end_idx
    unimodal = _is_unimodal_profile(e, start_idx, end_idx)
    return bool(contiguous and energy_in_transition and unimodal), bool(
        energy_in_transition
    )


def _mobile_hessian_indices(atoms: Atoms, *, n_slab: int = 0) -> list[int]:
    """Unfixed atom indices; falls back to ``>= n_slab`` only when no ``FixAtoms`` is attached."""
    has_fixatoms = any(isinstance(c, FixAtoms) for c in atoms.constraints)
    if has_fixatoms:
        fixed = extract_fixatoms_indices(atoms)
        return [i for i in range(len(atoms)) if i not in fixed]
    n_slab_i = max(0, int(n_slab))
    return list(range(n_slab_i, len(atoms)))


def displaced_mobile_images(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    delta: float = FD_DELTA_A,
) -> list[Atoms]:
    """``6 * n_mobile`` unconstrained copies for central-difference Hessian."""
    mobile = _mobile_hessian_indices(atoms, n_slab=n_slab)
    out: list[Atoms] = []
    pos0 = atoms.get_positions()
    for idx in mobile:
        for c in range(3):
            for sign in (+1.0, -1.0):
                img = atoms.copy()
                img.set_constraint([])
                img.info.pop("scgo_target_point_group", None)
                pos = pos0.copy()
                pos[idx, c] += sign * float(delta)
                img.set_positions(pos, apply_constraint=False)
                out.append(img)
    return out


def _signed_frequencies_cm_from_omega2(omega2: np.ndarray) -> np.ndarray:
    """Convert mass-weighted Hessian eigenvalues ``omega2`` to signed cm^-1 (ASE convention)."""
    energies = _HBAR_TO_ENERGY * np.asarray(omega2, dtype=complex) ** 0.5
    freqs = energies / units.invcm
    return np.asarray(
        np.where(np.abs(freqs.imag) > 1e-8, -np.abs(freqs.imag), freqs.real),
        dtype=float,
    )


def _resolve_imaginary_cutoff_cm(
    cutoff_cm: float | str,
    masses: np.ndarray | Sequence[float] | None,
    *,
    mass_scale: float | None = None,
) -> float:
    """Resolve explicit numeric ``cutoff_cm`` or mass-scaled ``'auto'`` wavenumber cutoff."""
    if is_auto_sentinel(cutoff_cm):
        scale = (
            float(mass_scale)
            if mass_scale is not None
            else mass_frequency_scale(
                np.asarray(masses, dtype=float) if masses is not None else None
            )
        )
        return float(IMAGINARY_CUTOFF_CM) * scale
    return float(cutoff_cm)


def finite_difference_hessian(
    atoms: Atoms,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]],
    *,
    n_slab: int = 0,
    delta: float = FD_DELTA_A,
) -> np.ndarray:
    """Symmetrized Cartesian Hessian on mobile atoms from central differences of forces.

    ``H[:, j] = (F(x - d e_j) - F(x + d e_j)) / (2d)`` so a restoring force
    ``F = -k x`` yields positive curvature.
    """
    n_slab_i = max(0, int(n_slab))
    mobile = _mobile_hessian_indices(atoms, n_slab=n_slab_i)
    if not mobile:
        return np.zeros((0, 0), dtype=float)
    n_dof = 3 * len(mobile)
    displaced = displaced_mobile_images(atoms, n_slab=n_slab_i, delta=delta)
    force_list = force_fn(displaced)
    if len(force_list) != len(displaced):
        raise SCGORuntimeError(
            f"force_fn returned {len(force_list)} force arrays for "
            f"{len(displaced)} displaced images"
        )
    h = np.zeros((n_dof, n_dof), dtype=float)
    # displaced_mobile_images order: atom, component, (+, -).
    pair = 0
    for m_i in range(len(mobile)):
        for c in range(3):
            f_plus = np.asarray(force_list[pair], dtype=float).reshape(-1, 3)
            f_minus = np.asarray(force_list[pair + 1], dtype=float).reshape(-1, 3)
            pair += 2
            col = m_i * 3 + c
            fp = f_plus[mobile].ravel()
            fm = f_minus[mobile].ravel()
            h[:, col] = (fm - fp) / (2.0 * float(delta))
    return 0.5 * (h + h.T)


def _effective_mic_pbc(atoms: Atoms, *, n_slab: int = 0) -> np.ndarray:
    """PBC mask honoring open surface-normal axis when slab or 2D PBC applies."""
    return effective_mic_pbc(atoms, n_slab=n_slab)


def _central_band_tangent(
    band_images: Sequence[Atoms],
    ts_index: int,
    *,
    use_mic: bool,
    n_slab: int = 0,
) -> np.ndarray:
    """Central Cartesian band chord ``(next - curr) + (curr - prev)`` with MIC."""
    k = int(ts_index)
    prev_pos = np.asarray(band_images[k - 1].get_positions(), dtype=float)
    curr_pos = np.asarray(band_images[k].get_positions(), dtype=float)
    next_pos = np.asarray(band_images[k + 1].get_positions(), dtype=float)
    if use_mic and any(bool(x) for x in band_images[k].pbc):
        cell_arr = _cell_array(band_images[k].cell)
        pbc_eff = _effective_mic_pbc(band_images[k], n_slab=n_slab)
        dp_plus, _ = find_mic_fast(next_pos - curr_pos, cell=cell_arr, pbc=pbc_eff)
        dp_minus, _ = find_mic_fast(curr_pos - prev_pos, cell=cell_arr, pbc=pbc_eff)
    else:
        dp_plus = next_pos - curr_pos
        dp_minus = curr_pos - prev_pos
    return np.asarray(dp_plus + dp_minus, dtype=float)


def _apply_holonomic_bond_curvature(
    atoms: Atoms,
    h_mob: np.ndarray,
    pos: np.ndarray,
    mobile: list[int],
    fixed_set: set[int],
    forces: np.ndarray | None,
    cell_arr: np.ndarray | None,
    pbc_eff: np.ndarray | None,
) -> list[np.ndarray]:
    """Return Cartesian ``FixBondLengths`` constraint gradients and apply Riemannian curvature."""
    n_total, n_mob = len(atoms), len(mobile)
    m_map = {atom_idx: loc_i for loc_i, atom_idx in enumerate(mobile)}
    grad_constraints: list[np.ndarray] = []
    bond_geom: list[tuple[int, int, np.ndarray, float]] = []
    for a_g, b_g in extract_fixbondlengths_pairs(atoms):
        if a_g in fixed_set and b_g in fixed_set:
            continue
        r_ab = pos[b_g] - pos[a_g]
        if cell_arr is not None and pbc_eff is not None:
            r_ab = find_mic_fast(r_ab.reshape(1, 3), cell=cell_arr, pbc=pbc_eff)[
                0
            ].reshape(3)
        dist = float(np.linalg.norm(r_ab))
        if dist < 1e-12:
            continue
        u = r_ab / dist
        g = np.zeros((n_mob, 3), dtype=float)
        if a_g in m_map:
            g[m_map[a_g]] = -u
        if b_g in m_map:
            g[m_map[b_g]] = +u
        grad_constraints.append(g.ravel())
        bond_geom.append((a_g, b_g, u, dist))

    if grad_constraints and forces is not None:
        f_raw = np.asarray(forces, dtype=float).reshape(-1, 3)
        if len(f_raw) == n_total:
            f_mob = f_raw[mobile].ravel()
        elif len(f_raw) == n_mob:
            f_mob = f_raw.ravel()
        else:
            raise SCGOValidationError(
                f"forces length ({len(f_raw)}) must match total atoms ({n_total}) or mobile atoms ({n_mob})."
            )
        if np.all(np.isfinite(f_mob)):
            lam, *_ = np.linalg.lstsq(np.vstack(grad_constraints).T, -f_mob, rcond=None)
            for k, (a_g, b_g, u, dist) in enumerate(bond_geom):
                scaled_block = float(lam[k]) * (np.eye(3) - np.outer(u, u)) / dist
                ia, ib = m_map.get(a_g), m_map.get(b_g)
                if ia is not None:
                    sa = slice(3 * ia, 3 * ia + 3)
                    h_mob[sa, sa] -= scaled_block
                if ib is not None:
                    sb = slice(3 * ib, 3 * ib + 3)
                    h_mob[sb, sb] -= scaled_block
                if ia is not None and ib is not None:
                    sa = slice(3 * ia, 3 * ia + 3)
                    sb = slice(3 * ib, 3 * ib + 3)
                    h_mob[sa, sb] += scaled_block
                    h_mob[sb, sa] += scaled_block
    return grad_constraints


def _build_eckart_rigid_basis(
    atoms: Atoms,
    h_mw: np.ndarray,
    pos_mob: np.ndarray,
    masses: np.ndarray,
    n_slab: int,
    m_scale: float,
    cell_arr: np.ndarray | None,
    pbc_eff: np.ndarray | None,
) -> list[np.ndarray]:
    """Build mass-weighted Eckart rigid-body translation/rotation nullspace vectors."""
    n_mob = len(masses)
    max_rigid_omega2 = float(
        (((_ECKART_RIGID_GATE_CM * m_scale) * units.invcm) / _HBAR_TO_ENERGY) ** 2
    )
    compacted_all: np.ndarray | None = None
    if cell_arr is not None and n_slab == 0 and pbc_eff is not None:
        compacted_all = _compact_bonded_positions(
            atoms, pbc=pbc_eff, fail_on_periodic=True
        )
    allow_rot = cell_arr is None or compacted_all is not None
    if allow_rot and compacted_all is not None:
        pos_mob = unwrap_connected_pbc(compacted_all, cell_arr, pbc_eff)
    rel = pos_mob - np.average(pos_mob, axis=0, weights=masses)
    sqrt_m = masses**0.5
    candidates: list[np.ndarray] = []
    for axis in range(3):
        t_vec = np.zeros((n_mob, 3), dtype=float)
        t_vec[:, axis] = sqrt_m
        candidates.append(t_vec.ravel())
    if allow_rot:
        r2 = np.sum(rel * rel, axis=1)
        inertia = (
            float(np.sum(masses * r2)) * np.eye(3, dtype=float)
            - (rel * masses[:, None]).T @ rel
        )
        i_vals, i_vecs = np.linalg.eigh(0.5 * (inertia + inertia.T))
        i_max = float(np.max(i_vals)) if i_vals.size else 0.0
        if i_max > 1e-20:
            for k in range(3):
                if float(i_vals[k]) > _ECKART_INERTIA_REL_TOL * i_max:
                    candidates.append(
                        (np.cross(i_vecs[:, k][None, :], rel) * sqrt_m[:, None]).ravel()
                    )

    basis: list[np.ndarray] = []
    for vec in candidates:
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-10:
            unit_v = vec / nrm
            if abs(float(unit_v @ h_mw @ unit_v)) <= max_rigid_omega2:
                basis.append(unit_v)
    return basis


def constrained_vibrational_spectrum(
    atoms: Atoms,
    hessian: np.ndarray,
    forces: np.ndarray | None = None,
    *,
    n_slab: int = 0,
    band_images: Sequence[Atoms] | None = None,
    ts_index: int | None = None,
    cutoff_cm: float | str = "auto",
) -> dict[str, Any]:
    """Compute vibrational frequencies and reaction-tangent alignment on the active manifold.

    Projects out:

    1. Frozen ``< n_slab`` prefix and ``FixAtoms`` degrees of freedom.
    2. ``FixBondLengths`` holonomic constraints, including the exact Riemannian
       constraint curvature ``-lambda_k * grad^2 g_k`` when ``forces`` are supplied.
    3. Rigid-body Eckart translations and rotations for unpinned gas-phase
       systems (``n_slab == 0``, no ``FixAtoms``, ``>= 2`` mobile atoms,
       including clusters placed in periodic boxes), retaining modes only if an
       external space-fixed potential makes them stiff.
    """
    empty: dict[str, Any] = {
        "freqs_cm": np.zeros(0, dtype=float),
        "n_imaginary_modes": 0,
        "ts_imaginary_freq_cm": None,
        "ts_mode_tangent_overlap": None,
        "lowest_mode_cartesian": None,
    }
    n_total, n_slab_i = len(atoms), max(0, int(n_slab))
    mobile = _mobile_hessian_indices(atoms, n_slab=n_slab_i)
    if not mobile:
        return empty

    n_mob, n_dof = len(mobile), 3 * len(mobile)
    h_arr = np.asarray(hessian, dtype=float)
    if not np.all(np.isfinite(h_arr)):
        raise SCGOValidationError("Hessian contains non-finite values.")
    if h_arr.shape == (3 * n_total, 3 * n_total) and n_mob != n_total:
        dof_idx = [3 * idx + c for idx in mobile for c in range(3)]
        h_mob = h_arr[np.ix_(dof_idx, dof_idx)].copy()
    elif h_arr.shape == (n_dof, n_dof):
        h_mob = h_arr.copy()
    else:
        raise SCGOValidationError(
            f"Hessian shape {h_arr.shape} does not match full {(3 * n_total, 3 * n_total)} or mobile {(n_dof, n_dof)} DOFs."
        )

    masses = np.asarray(atoms.get_masses(), dtype=float)[mobile]
    if masses.size == 0 or not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        raise SCGOValidationError(
            "Atomic masses for Hessian mass-weighting must be finite and positive."
        )

    fixed_set = set(range(n_total)) - set(mobile)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    has_pbc = any(bool(x) for x in atoms.pbc)
    cell_arr = _cell_array(atoms.cell) if has_pbc else None
    pbc_eff = _effective_mic_pbc(atoms, n_slab=n_slab_i) if has_pbc else None

    grad_constraints = _apply_holonomic_bond_curvature(
        atoms, h_mob, pos, mobile, fixed_set, forces, cell_arr, pbc_eff
    )
    im = np.repeat(masses**-0.5, 3)
    h_mw = im[:, None] * h_mob * im[None, :]
    h_mw = 0.5 * (h_mw + h_mw.T)

    m_scale = mass_frequency_scale(masses)
    null_vectors_mw: list[np.ndarray] = [im * g for g in grad_constraints]
    if not fixed_set and n_mob >= 2:
        null_vectors_mw.extend(
            _build_eckart_rigid_basis(
                atoms, h_mw, pos[mobile], masses, n_slab_i, m_scale, cell_arr, pbc_eff
            )
        )

    if null_vectors_mw:
        u_svd, s_svd, _ = np.linalg.svd(
            np.column_stack(null_vectors_mw), full_matrices=True
        )
        rank = int(np.sum(s_svd > 1e-10 * s_svd[0])) if s_svd.size else 0
        q_basis = u_svd[:, rank:]
    else:
        q_basis = np.eye(n_dof, dtype=float)
    if q_basis.shape[1] == 0:
        return empty

    h_sub = q_basis.T @ h_mw @ q_basis
    omega2, vecs_sub = np.linalg.eigh(0.5 * (h_sub + h_sub.T))
    freqs_cm = _signed_frequencies_cm_from_omega2(omega2)
    eff_cutoff_cm = _resolve_imaginary_cutoff_cm(cutoff_cm, masses, mass_scale=m_scale)
    n_imag = int(np.sum(freqs_cm < eff_cutoff_cm))
    imag_freq = (
        float(freqs_cm[0]) if freqs_cm.size and freqs_cm[0] < eff_cutoff_cm else None
    )

    lowest_mode_cartesian: np.ndarray | None = None
    if vecs_sub.shape[1] > 0:
        v_cart_mob = (q_basis @ vecs_sub[:, 0]).reshape(n_mob, 3) / (
            masses[:, None] ** 0.5
        )
        norm_cart = float(np.linalg.norm(v_cart_mob))
        if norm_cart > 1e-15:
            full_cart = np.zeros((n_total, 3), dtype=float)
            full_cart[mobile] = v_cart_mob / norm_cart
            lowest_mode_cartesian = full_cart

    overlap: float | None = None
    if (
        band_images is not None
        and ts_index is not None
        and 0 < int(ts_index) < len(band_images) - 1
        and vecs_sub.shape[1] > 0
    ):
        tau_cart = _central_band_tangent(
            band_images, int(ts_index), use_mic=has_pbc, n_slab=n_slab_i
        )[mobile]
        tau_sub = q_basis.T @ (tau_cart * (masses[:, None] ** 0.5)).ravel()
        norm_tau = float(np.linalg.norm(tau_sub))
        if norm_tau > 1e-12:
            overlap = float(abs(np.dot(vecs_sub[:, 0], tau_sub / norm_tau)))

    return {
        "freqs_cm": freqs_cm,
        "n_imaginary_modes": n_imag,
        "ts_imaginary_freq_cm": imag_freq,
        "ts_mode_tangent_overlap": overlap,
        "lowest_mode_cartesian": lowest_mode_cartesian,
    }
