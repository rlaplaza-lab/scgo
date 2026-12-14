"""Surface-NEB helpers: moiety unwrap, slab symmetries, fidelity.

Gated by surface PBC (slab prefix or exactly two periodic axes). Gas bands are
untouched. Does not change NEB ``status``; fidelity fields are diagnostic only.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from math import sqrt
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms, FixBondLengths
from ase.geometry import find_mic

from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.initialization.geometry_helpers import (
    _bonded_pairs,
    _union_find_components,
)
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.geometry_math import rotation_matrix_axis_angle
from scgo.utils.logging import get_logger

# Symmetry-aligned product single-point may not match the GO minimum.
SYMMETRY_DRIFT_EV: float = 0.1
# Finite-difference / analytical Hessian cutoff for imaginary-mode count.
# Once rigid-body Eckart and constraint nullspaces are projected out, -15 cm^-1
# separates heavy-metal (Pt/Au ~ -28..-47 cm^-1) reaction modes from numerical drift.
HESSIAN_MAX_MOBILE: int = 12
FD_DELTA_A: float = 0.002
IMAGINARY_CUTOFF_CM: float = -15.0
# ASE Vibrations conversion (see ase.vibrations.data / vibrations.py).
_HBAR_TO_ENERGY = units._hbar * units.m / sqrt(units._e * units._amu)

logger = get_logger(__name__)


def _requires_surface_pbc_alignment(reactant: Atoms, *, n_slab: int) -> bool:
    """True when surface MIC / in-plane lattice logic applies."""
    if int(n_slab) > 0:
        return True
    pbc = np.asarray(reactant.pbc, dtype=bool)
    return int(np.count_nonzero(pbc)) == 2


def _cell_array(cell: Any) -> np.ndarray:
    if hasattr(cell, "array"):
        return np.asarray(cell.array, dtype=float)
    return np.asarray(cell, dtype=float)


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


def half_inplane_cell_length(cell: Any, pbc: np.ndarray | list[bool]) -> float:
    """Half the shorter in-plane lattice vector (MIC rewrap threshold)."""
    cell_arr = _cell_array(cell)
    axis_a, axis_b = _inplane_periodic_axes(_pbc_for_mic_alignment(pbc))
    la = float(np.linalg.norm(cell_arr[axis_a]))
    lb = float(np.linalg.norm(cell_arr[axis_b]))
    return 0.5 * min(la, lb)


def unwrap_breaks_mic(
    pre_unwrap: np.ndarray,
    unwrapped: np.ndarray,
    *,
    cell: Any,
    pbc: np.ndarray | list[bool],
) -> bool:
    """True when a moiety unwrap is large enough that ASE ``mic=True`` would undo it.

    Tiny bonded-fragment polishes (≪ half-cell) must keep MIC interpolation:
    disabling MIC for sub-Å unwraps turns surface_cluster IDPP bands into
    multi-tens-of-eV discontinuous paths (Pt5-on-graphite regression).
    """
    delta = np.asarray(unwrapped, dtype=float) - np.asarray(pre_unwrap, dtype=float)
    if delta.size == 0:
        return False
    max_disp = float(np.max(np.linalg.norm(delta, axis=1)))
    if max_disp <= 1e-8:
        return False
    return max_disp > half_inplane_cell_length(cell, pbc) - 1e-6


def _bond_edge_set(
    atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor | None,
    *,
    use_mic: bool,
) -> set[tuple[int, int]]:
    cf: ConnectivityFactorInput | NormalizedConnectivityFactor = (
        CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    )
    i_idx, j_idx = _bonded_pairs(atoms, cf, use_mic=use_mic)
    return {
        (int(i), int(j)) for i, j in zip(i_idx.tolist(), j_idx.tolist(), strict=True)
    }


def _fixed_atom_indices(atoms: Atoms) -> set[int]:
    """Indices frozen by ``FixAtoms`` constraints (empty if none)."""
    out: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            out.update(int(i) for i in constraint.get_indices())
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

    ``None`` when a second path disagrees by more than 0.5 Å. A finite
    molecule closes; a slab layer bonded across the cell does not, and
    unwrapping that layer pulls atoms out of the reactant cell.
    """
    member_set = set(members)
    placed = {root: np.asarray(pos[root], dtype=float).copy()}
    queue: deque[int] = deque([root])
    while queue:
        parent = queue.popleft()
        for nb in adjacency.get(parent, []):
            if nb not in member_set:
                continue
            delta = (pos[nb] - pos[parent]).reshape(1, 3)
            target, _ = find_mic(delta, cell, pbc)
            proposed = placed[parent] + np.asarray(target, dtype=float).reshape(3)
            if nb in placed:
                if float(np.linalg.norm(proposed - placed[nb])) > 0.5:
                    return None
                continue
            placed[nb] = proposed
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

    product = reactant.copy()
    product.set_positions(prod, apply_constraint=False)

    fixed = _fixed_atom_indices(reactant)
    anchor = set(range(n_slab_i)) | fixed
    pin = fixed if fixed else set(range(n_slab_i))
    ref_pos = reactant.get_positions()
    out = prod.copy()
    for idx in pin:
        out[idx] = ref_pos[idx]
    if react_edges is None:
        react_edges = _bond_edge_set(reactant, connectivity_factor, use_mic=True)
    prod_edges = _bond_edge_set(product, connectivity_factor, use_mic=True)
    intact = {
        e
        for e in (react_edges & prod_edges)
        if e[0] not in anchor and e[1] not in anchor
    }
    if not intact:
        return out

    i_list = np.array([e[0] for e in intact], dtype=int)
    j_list = np.array([e[1] for e in intact], dtype=int)
    components = _union_find_components(n_atoms, i_list, j_list)

    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)
    a_vec = cell[axis_a]
    b_vec = cell[axis_b]
    shift_span = max(0, int(max_lattice_shift))
    images = [
        n1 * a_vec + n2 * b_vec
        for n1 in range(-shift_span, shift_span + 1)
        for n2 in range(-shift_span, shift_span + 1)
    ]

    adjacency: dict[int, list[int]] = defaultdict(list)
    for i, j in intact:
        adjacency[i].append(j)
        adjacency[j].append(i)

    for members in components.values():
        mobile_members = [m for m in members if m not in anchor]
        if len(mobile_members) < 2:
            continue
        if _component_is_periodic(ref_pos, mobile_members, adjacency, cell, pbc_mic):
            continue
        # Lowest index may be the wrapped atom; start from the closest image.
        root = mobile_members[0]
        best_d = float("inf")
        for member in mobile_members:
            dist = float(np.linalg.norm(out[member] - ref_pos[member]))
            if dist < best_d - 1e-12 or (abs(dist - best_d) <= 1e-12 and member < root):
                best_d = dist
                root = member
        placed = {root}
        queue: deque[int] = deque([root])
        while queue:
            parent = queue.popleft()
            for nb in adjacency[parent]:
                if nb in anchor or nb in placed:
                    continue
                # Stored reactant vector can be a full cell; use the MIC bond.
                delta = (ref_pos[nb] - ref_pos[parent]).reshape(1, 3)
                target_mic, _ = find_mic(delta, cell, pbc_mic)
                target_vec = np.asarray(target_mic, dtype=float).reshape(3)
                best_pos = out[nb]
                best_err = float("inf")
                for shift in images:
                    cand = prod[nb] + shift
                    err = float(np.linalg.norm((cand - out[parent]) - target_vec))
                    if err < best_err:
                        best_err = err
                        best_pos = cand
                out[nb] = best_pos
                placed.add(nb)
                queue.append(nb)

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
    """Group mobile atoms by covalent bonds present under MIC at both endpoints.

    Multi-atom groups are the moieties that must share one lattice image.
    Every other mobile atom is returned as its own group so the caller can
    minimum-image it independently. Optional edge sets must match the positions.
    """
    mobile_idx = [int(i) for i in np.flatnonzero(np.asarray(mobile_mask, dtype=bool))]
    if not mobile_idx:
        return []
    prod = np.asarray(product_positions, dtype=float)
    mobile_set = set(mobile_idx)
    if react_edges is None:
        react_edges = _bond_edge_set(reactant, connectivity_factor, use_mic=True)
    if prod_edges is None:
        product = reactant.copy()
        product.set_positions(prod, apply_constraint=False)
        prod_edges = _bond_edge_set(product, connectivity_factor, use_mic=True)
    intact = {
        edge
        for edge in (react_edges & prod_edges)
        if edge[0] in mobile_set and edge[1] in mobile_set
    }
    grouped: list[list[int]] = []
    seen: set[int] = set()
    if intact:
        i_list = np.array([edge[0] for edge in intact], dtype=int)
        j_list = np.array([edge[1] for edge in intact], dtype=int)
        components = _union_find_components(len(reactant), i_list, j_list)
        has_pbc = any(bool(x) for x in reactant.pbc)
        adjacency: dict[int, list[int]] = defaultdict(list)
        if has_pbc:
            for u, v in intact:
                adjacency[u].append(v)
                adjacency[v].append(u)
            ref_pos = reactant.get_positions()
            cell = _cell_array(reactant.cell)
            pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
        for members in components.values():
            mob = [m for m in members if m in mobile_set]
            if len(mob) < 2:
                continue
            if has_pbc and _component_is_periodic(
                ref_pos, mob, adjacency, cell, pbc_mic
            ):
                # Percolating 2D slab sheets are not finite moieties sharing one
                # Cartesian translation; let each periodic-sheet atom wrap via MIC.
                continue
            grouped.append(mob)
            seen.update(mob)
    for idx in mobile_idx:
        if idx not in seen:
            grouped.append([idx])
    return grouped


def _bonded_components_and_adjacency(
    probe: Atoms,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Return ``(components, adjacency)`` from MIC covalent edges on ``probe``."""
    edges = _bond_edge_set(probe, connectivity_factor, use_mic=True)
    if not edges:
        return {}, {}
    i_list = np.array([edge[0] for edge in edges], dtype=int)
    j_list = np.array([edge[1] for edge in edges], dtype=int)
    components = _union_find_components(len(probe), i_list, j_list)
    adjacency: dict[int, list[int]] = defaultdict(list)
    for i, j in edges:
        adjacency[i].append(j)
        adjacency[j].append(i)
    return components, adjacency


def _compact_bonded_positions(
    atoms: Atoms,
    *,
    pbc: np.ndarray | list[bool],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> np.ndarray:
    """Return positions with each multi-atom fragment made Cartesian-contiguous.

    The lowest-index atom of a component stays on its stored image. Neighbors
    are placed at ``parent + MIC(stored bond)``, which pulls a fragment split
    across the cell back together without choosing a reactant registry.
    Lone atoms are left where they are stored.
    """
    pbc_arr = np.asarray(pbc, dtype=bool)
    probe = atoms.copy()
    probe.pbc = pbc_arr
    pos = probe.get_positions().copy()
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
            continue
        for idx, xyz in placed.items():
            out[idx] = xyz
    return out


def _has_periodic_bonded_component(
    atoms: Atoms,
    *,
    pbc: np.ndarray | list[bool],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = None,
) -> bool:
    """True when ``atoms`` contains a bonded network that percolates across ``pbc``."""
    pbc_arr = np.asarray(pbc, dtype=bool)
    if len(atoms) < 3 or not bool(np.any(pbc_arr)):
        return False
    probe = atoms.copy()
    probe.pbc = pbc_arr
    components, adjacency = _bonded_components_and_adjacency(probe, connectivity_factor)
    if not components:
        return False
    pos = probe.get_positions()
    cell = _cell_array(probe.cell)
    return any(
        _component_is_periodic(pos, members, adjacency, cell, pbc_arr)
        for members in components.values()
        if len(members) >= 3
    )


def _rotation_about_normal(angle_deg: float, normal_axis: int) -> np.ndarray:
    return rotation_matrix_axis_angle(
        np.eye(3, dtype=float)[normal_axis], float(np.deg2rad(angle_deg))
    )


def _slab_maps_to_itself(
    slab_pos: np.ndarray,
    rot: np.ndarray,
    center: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    slab_numbers: np.ndarray | None = None,
    tol: float = 0.1,
) -> bool:
    """True when rotating slab about ``center`` maps every atom onto a same-species slab atom."""
    if len(slab_pos) == 0:
        return False
    nums = np.asarray(slab_numbers, dtype=int) if slab_numbers is not None else None
    if nums is not None and len(nums) != len(slab_pos):
        raise SCGOValidationError(
            f"slab_numbers length ({len(nums)}) must match slab_pos ({len(slab_pos)})"
        )
    rotated = (slab_pos - center) @ rot.T + center
    if nums is None:
        for atom in rotated:
            disp, _ = find_mic(slab_pos - atom, cell=cell, pbc=pbc)
            if float(np.linalg.norm(disp, axis=1).min()) > tol:
                return False
        return True

    by_species: dict[int, np.ndarray] = {
        int(z): slab_pos[nums == z] for z in np.unique(nums)
    }
    for atom, z in zip(rotated, nums, strict=True):
        same_species = by_species[int(z)]
        disp, _ = find_mic(same_species - atom, cell=cell, pbc=pbc)
        if float(np.linalg.norm(disp, axis=1).min()) > tol:
            return False
    return True


def inplane_symmetry_matrices(
    reactant: Atoms,
    *,
    n_slab: int = 0,
) -> list[np.ndarray]:
    """Discrete proper in-plane rotations validated on this slab.

    Identity is always first. Non-identity ops are kept only when they map every
    slab atom onto another slab atom of the same species under MIC within 0.1 Å.
    Orthogonal cells with unequal edges still propose 180° when the slab maps.
    """
    identity = np.eye(3, dtype=float)
    n_slab_i = max(0, int(n_slab))
    if n_slab_i <= 0 or not _requires_surface_pbc_alignment(reactant, n_slab=n_slab_i):
        return [identity]

    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    axis_a, axis_b = _inplane_periodic_axes(pbc_mic)
    normal_axis = _infer_surface_normal_axis(reactant.pbc)
    a_vec = cell[axis_a]
    b_vec = cell[axis_b]
    la = float(np.linalg.norm(a_vec))
    lb = float(np.linalg.norm(b_vec))
    if la < 1e-12 or lb < 1e-12:
        return [identity]
    cos_ab = float(np.dot(a_vec, b_vec) / (la * lb))
    cos_ab = max(-1.0, min(1.0, cos_ab))
    theta = float(np.rad2deg(np.arccos(cos_ab)))
    equal_len = abs(la - lb) / max(la, lb) < 1e-6
    orthogonal = abs(theta - 90.0) <= 1.0

    candidates: list[np.ndarray] = [identity]
    if equal_len and (abs(theta - 60.0) <= 1.0 or abs(theta - 120.0) <= 1.0):
        for ang in (60.0, 120.0, 180.0, 240.0, 300.0):
            candidates.append(_rotation_about_normal(ang, normal_axis))
    elif equal_len and orthogonal:
        for ang in (90.0, 180.0, 270.0):
            candidates.append(_rotation_about_normal(ang, normal_axis))
    elif orthogonal:
        # ASE fcc111(..., orthogonal=True) and other rectangular cells.
        candidates.append(_rotation_about_normal(180.0, normal_axis))
    else:
        return [identity]

    ref_pos = reactant.get_positions()
    slab_pos = ref_pos[:n_slab_i]
    slab_numbers = np.asarray(reactant.numbers[:n_slab_i], dtype=int)
    center = symmetry_anchor_center(
        reactant, n_slab=n_slab_i, fallback_to_slab_com=True
    )
    if center is None:
        return [identity]

    kept = [identity]
    for rot in candidates[1:]:
        if _slab_maps_to_itself(
            slab_pos,
            rot,
            center,
            cell,
            pbc_mic,
            slab_numbers=slab_numbers,
            tol=0.1,
        ):
            kept.append(rot)
    return kept


def apply_inplane_symmetry(
    positions: np.ndarray,
    rot: np.ndarray,
    *,
    center: np.ndarray,
    mobile_mask: np.ndarray,
    anchor_mask: np.ndarray,
    ref_pos: np.ndarray,
) -> np.ndarray:
    """Rotate mobile atoms about ``center``; reset anchors to ``ref_pos``."""
    out = np.asarray(positions, dtype=float).copy()
    out[mobile_mask] = (positions[mobile_mask] - center) @ rot.T + center
    out[anchor_mask] = ref_pos[anchor_mask]
    return out


def symmetry_anchor_center(
    reactant: Atoms,
    *,
    n_slab: int,
    fallback_to_slab_com: bool = False,
) -> np.ndarray | None:
    """Slab atom nearest (MIC) to the reactant mobile COM, or None."""
    n_slab_i = max(0, int(n_slab))
    if n_slab_i <= 0:
        return None
    ref_pos = reactant.get_positions()
    slab_pos = ref_pos[:n_slab_i]
    if len(slab_pos) == 0:
        return None
    mobile = ref_pos[n_slab_i:]
    if len(mobile) == 0:
        if not fallback_to_slab_com:
            return None
        com = slab_pos.mean(axis=0)
    else:
        com = mobile.mean(axis=0)
    cell = _cell_array(reactant.cell)
    pbc_mic = _pbc_for_mic_alignment(reactant.pbc)
    disp, _ = find_mic(slab_pos - com, cell=cell, pbc=pbc_mic)
    anchor_idx = int(np.argmin(np.linalg.norm(disp, axis=1)))
    return slab_pos[anchor_idx].copy()


def symmetry_product_rejected(
    product_energy: float | None,
    reference_product_energy: float | None,
    *,
    used_symmetry_copy: bool,
) -> bool:
    """True when a non-identity symmetry copy drifted above ``SYMMETRY_DRIFT_EV``."""
    if (
        not used_symmetry_copy
        or product_energy is None
        or reference_product_energy is None
    ):
        return False
    return (
        abs(float(product_energy) - float(reference_product_energy)) > SYMMETRY_DRIFT_EV
    )


def ensure_symmetry_copy_energy(
    product_energy: float | None,
    reference_product_energy: float | None,
    *,
    used_symmetry_copy: bool,
) -> None:
    """Raise when a non-identity symmetry copy is not the stored product minimum.

    Uses the same drift limit as :func:`symmetry_product_rejected`
    (``SYMMETRY_DRIFT_EV``).

    Raises:
        SCGOValidationError: If the drift check fails.
    """
    if not symmetry_product_rejected(
        product_energy,
        reference_product_energy,
        used_symmetry_copy=used_symmetry_copy,
    ):
        return
    assert product_energy is not None and reference_product_energy is not None
    drift = abs(float(product_energy) - float(reference_product_energy))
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
    edges = _bond_edge_set(atoms, connectivity_factor, use_mic=True)
    return frozenset(e for e in edges if e[0] >= n_slab_i and e[1] >= n_slab_i)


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
    if not transition_idx:
        return False, False

    start_idx, end_idx = transition_idx[0], transition_idx[-1]
    contiguous = transition_idx == list(range(start_idx, end_idx + 1))
    max_idx = int(np.argmax(e))
    energy_in_transition = start_idx <= max_idx <= end_idx

    unimodal = True
    if end_idx - start_idx >= 2:
        for i in range(start_idx + 1, end_idx):
            if e[i] < e[i - 1] and e[i] < e[i + 1]:
                unimodal = False
                break

    single_step = bool(contiguous and energy_in_transition and unimodal)
    return single_step, bool(energy_in_transition)


def _mobile_hessian_indices(atoms: Atoms, *, n_slab: int = 0) -> list[int]:
    """Mobile indices at or above ``n_slab`` excluding ``FixAtoms`` constraints."""
    n_slab_i = max(0, int(n_slab))
    fixed = _fixed_atom_indices(atoms)
    return [i for i in range(n_slab_i, len(atoms)) if i not in fixed]


def displaced_mobile_images(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    delta: float = FD_DELTA_A,
) -> list[Atoms]:
    """``6 * n_mobile`` copies for central-difference Hessian (unfixed mobile only)."""
    mobile = _mobile_hessian_indices(atoms, n_slab=n_slab)
    out: list[Atoms] = []
    pos0 = atoms.get_positions()
    for idx in mobile:
        for c in range(3):
            for sign in (+1.0, -1.0):
                img = atoms.copy()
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


def count_imaginary_frequencies(
    omega2: np.ndarray,
    *,
    cutoff_cm: float = IMAGINARY_CUTOFF_CM,
) -> int:
    """Count mass-weighted Hessian eigenvalues below ``cutoff_cm`` (cm^-1)."""
    signed = _signed_frequencies_cm_from_omega2(omega2)
    return int(np.sum(signed < float(cutoff_cm)))


def mass_weighted_hessian_omega2(
    hessian: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    """Return eigenvalues of symmetrized ``M^{-1/2} H M^{-1/2}`` (ASE convention)."""
    masses_arr = np.asarray(masses, dtype=float)
    if (
        masses_arr.size == 0
        or not np.all(np.isfinite(masses_arr))
        or np.any(masses_arr <= 0.0)
    ):
        raise SCGOValidationError(
            "Atomic masses for Hessian mass-weighting must be finite and positive."
        )
    h_arr = np.asarray(hessian, dtype=float)
    if not np.all(np.isfinite(h_arr)):
        raise SCGOValidationError("Hessian contains non-finite values.")
    im = np.repeat(masses_arr**-0.5, 3)
    mw = im[:, None] * h_arr * im
    mw = 0.5 * (mw + mw.T)
    omega2, _ = np.linalg.eigh(mw)
    return omega2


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


def constrained_vibrational_spectrum(
    atoms: Atoms,
    hessian: np.ndarray,
    forces: np.ndarray | None = None,
    *,
    n_slab: int = 0,
    band_images: Sequence[Atoms] | None = None,
    ts_index: int | None = None,
    cutoff_cm: float = IMAGINARY_CUTOFF_CM,
) -> dict[str, Any]:
    """Compute vibrational frequencies and reaction-tangent alignment on the active manifold.

    Projects out:

    1. Frozen ``< n_slab`` prefix and ``FixAtoms`` degrees of freedom.
    2. ``FixBondLengths`` holonomic constraints, including the exact Riemannian
       constraint curvature ``-lambda_k * grad^2 g_k`` when ``forces`` are supplied.
    3. Rigid-body Eckart translations and rotations for free gas-phase systems
       (``n_slab == 0``, no ``FixAtoms``, non-periodic, ``>= 2`` mobile atoms),
       retaining modes only if an external space-fixed potential makes them stiff.
    """
    n_total = len(atoms)
    n_slab_i = max(0, int(n_slab))
    mobile = _mobile_hessian_indices(atoms, n_slab=n_slab_i)
    if not mobile:
        return {
            "freqs_cm": np.zeros(0, dtype=float),
            "n_imaginary_modes": 0,
            "ts_imaginary_freq_cm": None,
            "ts_mode_tangent_overlap": None,
            "lowest_mode_cartesian": None,
        }

    n_mob = len(mobile)
    n_dof = 3 * n_mob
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
            f"Hessian shape {h_arr.shape} does not match full {(3 * n_total, 3 * n_total)} "
            f"or mobile {(n_dof, n_dof)} DOFs."
        )

    masses = np.asarray(atoms.get_masses(), dtype=float)[mobile]
    if masses.size == 0 or not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        raise SCGOValidationError(
            "Atomic masses for Hessian mass-weighting must be finite and positive."
        )

    fixed_set = set(range(n_total)) - set(mobile)
    m_map = {atom_idx: loc_i for loc_i, atom_idx in enumerate(mobile)}
    pos = np.asarray(atoms.get_positions(), dtype=float)
    has_pbc = any(bool(x) for x in atoms.pbc)
    cell_arr = _cell_array(atoms.cell) if has_pbc else None

    bond_pairs: list[tuple[int, int]] = []
    for con in atoms.constraints:
        if isinstance(con, FixBondLengths):
            for pair in con.pairs:
                a_g, b_g = int(pair[0]) % n_total, int(pair[1]) % n_total
                if not (a_g in fixed_set and b_g in fixed_set):
                    bond_pairs.append((a_g, b_g))

    grad_constraints_cart: list[np.ndarray] = []
    bond_geom: list[tuple[int, int, np.ndarray, float]] = []
    for a_g, b_g in bond_pairs:
        r_ab = pos[b_g] - pos[a_g]
        if has_pbc and cell_arr is not None:
            r_ab_mic, _ = find_mic(r_ab.reshape(1, 3), cell=cell_arr, pbc=atoms.pbc)
            r_ab = r_ab_mic.reshape(3)
        dist = float(np.linalg.norm(r_ab))
        if dist < 1e-12:
            continue
        u = r_ab / dist
        g = np.zeros((n_mob, 3), dtype=float)
        if a_g in m_map:
            g[m_map[a_g]] = -u
        if b_g in m_map:
            g[m_map[b_g]] = +u
        grad_constraints_cart.append(g.ravel())
        bond_geom.append((a_g, b_g, u, dist))

    if grad_constraints_cart and forces is not None:
        f_raw = np.asarray(forces, dtype=float).reshape(-1, 3)
        if len(f_raw) == n_total:
            f_mob = f_raw[mobile].ravel()
        elif len(f_raw) == n_mob:
            f_mob = f_raw.ravel()
        else:
            f_mob = None
        if f_mob is not None and np.all(np.isfinite(f_mob)):
            g_mat = np.vstack(grad_constraints_cart)
            lam, *_ = np.linalg.lstsq(g_mat.T, -f_mob, rcond=None)
            for k, (a_g, b_g, u, dist) in enumerate(bond_geom):
                block = (np.eye(3) - np.outer(u, u)) / dist
                hess_g = np.zeros((n_mob, 3, n_mob, 3), dtype=float)
                ia = m_map.get(a_g)
                ib = m_map.get(b_g)
                if ia is not None:
                    hess_g[ia, :, ia, :] += block
                if ib is not None:
                    hess_g[ib, :, ib, :] += block
                if ia is not None and ib is not None:
                    hess_g[ia, :, ib, :] -= block
                    hess_g[ib, :, ia, :] -= block
                h_mob -= float(lam[k]) * hess_g.reshape(n_dof, n_dof)

    im = np.repeat(masses**-0.5, 3)
    h_mw = im[:, None] * h_mob * im[None, :]
    h_mw = 0.5 * (h_mw + h_mw.T)

    null_vectors_mw: list[np.ndarray] = [im * g for g in grad_constraints_cart]
    is_free_gas = (len(fixed_set) == 0) and (not has_pbc) and n_mob >= 2
    if is_free_gas:
        # Threshold corresponding to ~250 cm^-1: genuine interatomic PES rigid modes
        # sit near 0 cm^-1, whereas external space-fixed traps are much stiffer.
        max_rigid_omega2 = float(((250.0 * units.invcm) / _HBAR_TO_ENERGY) ** 2)
        pos_mob = pos[mobile]
        com = np.average(pos_mob, axis=0, weights=masses)
        rel = pos_mob - com
        candidates_mw: list[np.ndarray] = []
        for axis in range(3):
            t_vec = np.zeros((n_mob, 3), dtype=float)
            t_vec[:, axis] = masses**0.5
            candidates_mw.append(t_vec.ravel())
        for axis in range(3):
            e_ax = np.zeros(3, dtype=float)
            e_ax[axis] = 1.0
            rot_cart = np.cross(e_ax[None, :], rel)
            candidates_mw.append((rot_cart * (masses[:, None] ** 0.5)).ravel())
        for vec in candidates_mw:
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-10:
                unit_v = vec / nrm
                if abs(float(unit_v @ h_mw @ unit_v)) <= max_rigid_omega2:
                    null_vectors_mw.append(unit_v)

    if null_vectors_mw:
        m_null = np.column_stack(null_vectors_mw)
        u_svd, s_svd, _ = np.linalg.svd(m_null, full_matrices=True)
        rank = int(np.sum(s_svd > 1e-10 * s_svd[0])) if s_svd.size else 0
        q_basis = u_svd[:, rank:]
    else:
        q_basis = np.eye(n_dof, dtype=float)

    if q_basis.shape[1] == 0:
        return {
            "freqs_cm": np.zeros(0, dtype=float),
            "n_imaginary_modes": 0,
            "ts_imaginary_freq_cm": None,
            "ts_mode_tangent_overlap": None,
            "lowest_mode_cartesian": None,
        }

    h_sub = q_basis.T @ h_mw @ q_basis
    h_sub = 0.5 * (h_sub + h_sub.T)
    omega2, vecs_sub = np.linalg.eigh(h_sub)
    freqs_cm = _signed_frequencies_cm_from_omega2(omega2)
    n_imag = int(np.sum(freqs_cm < float(cutoff_cm)))
    imag_freq = (
        float(freqs_cm[0]) if freqs_cm.size and freqs_cm[0] < float(cutoff_cm) else None
    )

    lowest_mode_cartesian: np.ndarray | None = None
    if vecs_sub.shape[1] > 0:
        v_mw = q_basis @ vecs_sub[:, 0]
        v_cart_mob = v_mw.reshape(n_mob, 3) / (masses[:, None] ** 0.5)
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
        k = int(ts_index)
        prev_pos = np.asarray(band_images[k - 1].get_positions(), dtype=float)
        curr_pos = pos
        next_pos = np.asarray(band_images[k + 1].get_positions(), dtype=float)
        if has_pbc and cell_arr is not None:
            dp_plus, _ = find_mic(next_pos - curr_pos, cell=cell_arr, pbc=atoms.pbc)
            dp_minus, _ = find_mic(curr_pos - prev_pos, cell=cell_arr, pbc=atoms.pbc)
        else:
            dp_plus = next_pos - curr_pos
            dp_minus = curr_pos - prev_pos
        tau_cart = (dp_plus + dp_minus)[mobile]
        tau_mw = (tau_cart * (masses[:, None] ** 0.5)).ravel()
        # Project the finite-step chord onto the internal constrained subspace
        # (removing rigid-body Eckart drift on free gas clusters and secant
        # components along frozen FixBondLengths bonds).
        tau_sub = q_basis.T @ tau_mw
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


def count_imaginary_modes_from_forces(
    atoms: Atoms,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]],
    *,
    n_slab: int = 0,
) -> int:
    """Finite-difference imaginary-mode count for mobile atoms."""
    n_slab_i = max(0, int(n_slab))
    mobile = _mobile_hessian_indices(atoms, n_slab=n_slab_i)
    if not mobile:
        return 0
    hessian = finite_difference_hessian(atoms, force_fn, n_slab=n_slab_i)
    has_fix_bonds = any(isinstance(c, FixBondLengths) for c in atoms.constraints)
    base_forces = force_fn([atoms])[0] if has_fix_bonds else None
    spec = constrained_vibrational_spectrum(
        atoms,
        hessian,
        forces=base_forces,
        n_slab=n_slab_i,
    )
    return int(spec["n_imaginary_modes"])
