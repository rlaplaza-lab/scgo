"""Template structure generators for high-symmetry cluster motifs.

This module provides functions to generate regular polyhedral structures
(icosahedra, decahedra, octahedra) using ASE's cluster module, plus
analytically constructed motifs (tetrahedron, cube, cuboctahedron, truncated
octahedron). These templates are used in the smart initialization mode to
ensure exploration of important high-symmetry basins in the potential energy
surface.

Based on the Doye group's comprehensive study of Morse/LJ clusters:
https://doye.chem.ox.ac.uk/jon/structures/Morse/paper/node5.html

Polyhedra scaling:
------------------
``a`` is twice the covalent radius of the most abundant element. Custom
templates build edges directly from ``a``, and ASE icosahedra, decahedra, and
octahedra are rescaled so nearest neighbors match ``a``. ``validate_cluster``
then applies the connectivity cutoff and the steric floor.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from logging import Logger
from typing import Any, cast

import numpy as np
from ase import Atom, Atoms
from ase.cluster import Decahedron, Icosahedron, Octahedron
from ase.data import atomic_numbers, reference_states
from numpy.random import Generator
from scipy.spatial.distance import cdist

from scgo.constants import DEFAULT_SYMMETRY_TOL, is_auto_sentinel
from scgo.database.cache import get_global_cache
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_matrix,
    bond_thresholds_to_atom,
    connectivity_factor_cache_key,
    effective_clash_factor,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import (
    dense_mst_from_weights,
    random_rotation_matrix,
    random_unit_vector,
    rotate_positions_about_point,
)
from scgo.utils.helpers import get_composition_counts
from scgo.utils.logging import get_logger
from scgo.utils.phase_logging import format_count_of
from scgo.utils.rng_helpers import ensure_rng_or_create

from .atomic_radii import (
    cluster_passes_ga_blmin,
    covalent_radii_array,
    resolve_steric_floor,
)
from .candidate_discovery import _clone_atoms_safely, get_structure_signature
from .geometry_helpers import (
    _assign_exact_composition,
    _check_composition_feasibility,
    _compute_composition_delta,
    _cycle_composition_to_length,
    _generate_batch_positions_on_convex_hull,
    _identify_safe_removal_candidates,
    _set_cubic_cell_and_center,
    _validate_cluster_defaults,
    _verify_exact_composition,
    compute_bond_distance_params,
    get_covalent_radius,
    reorder_cluster_to_composition,
    resolve_cluster_extent,
    try_convex_hull,
    validate_cluster,
)
from .initialization_config import (
    BLMIN_RATIO_DEFAULT,
    BOND_LENGTH_SCALE,
    CONNECTIVITY_FACTOR,
    MAGIC_NUMBER_TOLERANCE,
    MAGIC_NUMBERS,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    POSITION_COMPARISON_TOLERANCE_FACTOR,
    TEMPLATE_NN_COORDINATION_FACTOR,
    TEMPLATE_ROTATION_CANDIDATES,
)
from .random_spherical import grow_from_seed

logger: Logger = get_logger(__name__)

_TEMPLATE_ROTATIONS_CACHE_NS = "template_rotations"
_VALID_TEMPLATE_TYPES_CACHE_NS = "valid_template_types"


def _get_or_create_rotated_variants(
    selected: Atoms,
    cell_side: float,
) -> list[Atoms]:
    """Return deterministic rotation variants for an already cell-set, centered template.

    Caches only the read-only 3x3 SO(3) rotation matrices (never ``Atoms``
    objects) keyed by structure signature, chemical symbols, and cell side, so
    ``Atoms.info`` tags can never leak across isostructural templates.

    Args:
        selected: Template Atoms with its cell set and centered. Fresh clones
            are rotated; the original is not mutated.
        cell_side: Cubic cell side length used as part of the cache key.

    Returns:
        List of rotated ``Atoms`` variants (fresh clones of ``selected``).
    """
    template_signature = get_structure_signature(selected)
    # The signature only encodes sorted interatomic distances, so isostructural
    # clusters of different elements (e.g. Pt3 vs Au3) share it. Include the
    # chemical symbols so distinct compositions get distinct cache entries.
    template_symbols = tuple(selected.get_chemical_symbols())
    rotation_cache_key = (template_signature, template_symbols, cell_side)

    def _compute_rotation_matrices() -> tuple[np.ndarray, ...]:
        digest = hashlib.sha256(repr(template_signature).encode()).digest()
        signature_seed = int.from_bytes(digest[:8], "little") % (2**31)
        rotation_rng = np.random.default_rng(signature_seed)

        matrices: list[np.ndarray] = []
        for _ in range(TEMPLATE_ROTATION_CANDIDATES):
            rot = random_rotation_matrix(rotation_rng)
            rot.setflags(write=False)
            matrices.append(rot)
        return tuple(matrices)

    rotation_matrices: tuple[np.ndarray, ...] = get_global_cache().get_or_compute(
        _TEMPLATE_ROTATIONS_CACHE_NS,
        rotation_cache_key,
        _compute_rotation_matrices,
    )
    center = selected.get_center_of_mass()
    base_positions = selected.get_positions()
    variants: list[Atoms] = []
    for rot in rotation_matrices:
        rotated = _clone_atoms_safely(selected)
        rotated.set_positions(rotate_positions_about_point(base_positions, center, rot))
        variants.append(rotated)
    return variants


ICOSAHEDRON_SHELL_TO_ATOMS: dict[int, int] = {1: 1, 2: 13, 3: 55, 4: 147, 5: 309}

_TEMPLATE_REGISTRY: dict[str, dict[str, Any]] = {}


def _get_base_element(composition: list[str]) -> str:
    """Get the base element from composition.

    Args:
        composition: List of element symbols

    Returns:
        First element symbol

    Raises:
        SCGOValidationError: If composition is empty
    """
    if not composition:
        raise SCGOValidationError("Cannot get base element from empty composition")
    return composition[0]


def _get_typical_bond_length(composition: list[str]) -> float:
    """``2 * r * BOND_LENGTH_SCALE`` for the most abundant element.

    Ties take the larger radius.

    Raises:
        SCGOValidationError: If composition is empty
    """
    if not composition:
        raise SCGOValidationError("Cannot calculate bond length from empty composition")

    counts = Counter(composition)
    majority = max(
        counts,
        key=lambda symbol: (counts[symbol], get_covalent_radius(symbol)),
    )
    return 2.0 * get_covalent_radius(majority) * BOND_LENGTH_SCALE


def _get_ase_lattice_constant(symbol: str) -> float:
    """Lattice constant for ASE cluster builders (rescaled afterward anyway)."""
    z = atomic_numbers.get(symbol)
    if z is None:
        raise SCGOValidationError(f"Unknown element symbol: {symbol!r}")
    ref = reference_states[z] if 0 <= z < len(reference_states) else None
    a_val = ref.get("a") if ref is not None else None
    if isinstance(a_val, int | float):
        return float(a_val)
    return _get_typical_bond_length([symbol]) * np.sqrt(2.0)


def get_nearest_magic_number(n_atoms: int) -> int | None:
    """Find the nearest magic number to the given atom count (ties pick smaller).

    Args:
        n_atoms: Number of atoms in the cluster

    Returns:
        The nearest magic number, or None if no magic numbers are defined
    """
    if not MAGIC_NUMBERS:
        return None

    nearest: int = min(sorted(MAGIC_NUMBERS), key=lambda x: abs(x - n_atoms))
    return nearest


def _get_nearest_magic_numbers(
    n_atoms: int,
    tolerance: int = MAGIC_NUMBER_TOLERANCE,
) -> list[int]:
    """Return all magic numbers at minimal distance ``<= tolerance`` (sorted)."""
    if not MAGIC_NUMBERS:
        return []
    ordered = sorted(MAGIC_NUMBERS)
    min_dist = min(abs(m - n_atoms) for m in ordered)
    if min_dist > tolerance:
        return []
    return [m for m in ordered if abs(m - n_atoms) == min_dist]


def is_near_magic_number(n_atoms: int, tolerance: int = MAGIC_NUMBER_TOLERANCE) -> bool:
    """Check if the atom count is near a magic number.

    Args:
        n_atoms: Number of atoms in the cluster
        tolerance: Maximum difference from magic number to be considered "near"

    Returns:
        True if n_atoms is within tolerance of any magic number
    """
    nearest: int | None = get_nearest_magic_number(n_atoms)
    if nearest is None:
        return False
    return abs(n_atoms - nearest) <= tolerance


def _find_icosahedron_shells(n_atoms: int) -> int | None:
    """Find the noshells parameter for an icosahedron closest to n_atoms.

    Args:
        n_atoms: Target number of atoms

    Returns:
        noshells parameter, or None if no suitable match
    """
    for noshells, count in ICOSAHEDRON_SHELL_TO_ATOMS.items():
        if count == n_atoms:
            return noshells

    closest_shell = None
    min_diff = float("inf")
    for noshells, count in ICOSAHEDRON_SHELL_TO_ATOMS.items():
        diff: int = abs(count - n_atoms)
        if diff < min_diff:
            min_diff = diff
            closest_shell = noshells

    return closest_shell


# Static exact atom-count tables for ASE Decahedron (p=1..5, q=1..5, r=0..1)
# and Octahedron (length=1..7, cutoff=0..(length-1)//2) avoiding ~200 ms cold-start
# ASE cluster construction per process.
_DECAHEDRON_PARAM_TABLE: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (1, (1, 1, 0)),
    (18, (1, 1, 1)),
    (2, (1, 2, 0)),
    (29, (1, 2, 1)),
    (3, (1, 3, 0)),
    (40, (1, 3, 1)),
    (4, (1, 4, 0)),
    (51, (1, 4, 1)),
    (5, (1, 5, 0)),
    (62, (1, 5, 1)),
    (7, (2, 1, 0)),
    (49, (2, 1, 1)),
    (13, (2, 2, 0)),
    (75, (2, 2, 1)),
    (19, (2, 3, 0)),
    (101, (2, 3, 1)),
    (25, (2, 4, 0)),
    (127, (2, 4, 1)),
    (31, (2, 5, 0)),
    (153, (2, 5, 1)),
    (23, (3, 1, 0)),
    (100, (3, 1, 1)),
    (39, (3, 2, 0)),
    (146, (3, 2, 1)),
    (55, (3, 3, 0)),
    (192, (3, 3, 1)),
    (71, (3, 4, 0)),
    (238, (3, 4, 1)),
    (87, (3, 5, 0)),
    (284, (3, 5, 1)),
    (54, (4, 1, 0)),
    (176, (4, 1, 1)),
    (85, (4, 2, 0)),
    (247, (4, 2, 1)),
    (116, (4, 3, 0)),
    (318, (4, 3, 1)),
    (147, (4, 4, 0)),
    (389, (4, 4, 1)),
    (178, (4, 5, 0)),
    (460, (4, 5, 1)),
    (105, (5, 1, 0)),
    (282, (5, 1, 1)),
    (156, (5, 2, 0)),
    (383, (5, 2, 1)),
    (207, (5, 3, 0)),
    (484, (5, 3, 1)),
    (258, (5, 4, 0)),
    (585, (5, 4, 1)),
    (309, (5, 5, 0)),
    (686, (5, 5, 1)),
)

_OCTAHEDRON_PARAM_TABLE: tuple[tuple[int, tuple[int, int]], ...] = (
    (1, (1, 0)),
    (6, (2, 0)),
    (19, (3, 0)),
    (13, (3, 1)),
    (44, (4, 0)),
    (38, (4, 1)),
    (85, (5, 0)),
    (79, (5, 1)),
    (55, (5, 2)),
    (146, (6, 0)),
    (140, (6, 1)),
    (116, (6, 2)),
    (231, (7, 0)),
    (225, (7, 1)),
    (201, (7, 2)),
    (147, (7, 3)),
)


def _decahedron_param_table() -> tuple[tuple[int, tuple[int, int, int]], ...]:
    """Static table of ``(n_atoms, (p, q, r))`` for ASE Decahedron parameters."""
    return _DECAHEDRON_PARAM_TABLE


def _find_decahedron_params(n_atoms: int) -> tuple[int, int, int] | None:
    """Find decahedron parameters (p, q, r) closest to n_atoms.

    Args:
        n_atoms: Target number of atoms

    Returns:
        Tuple of (p, q, r) parameters, or None if no suitable match
    """
    best_params: tuple[int, int, int] | None = None
    min_diff = float("inf")
    for count, params in _decahedron_param_table():
        diff = abs(count - n_atoms)
        if diff < min_diff:
            min_diff = diff
            best_params = params
    return best_params


def _octahedron_param_table() -> tuple[tuple[int, tuple[int, int]], ...]:
    """Static table of ``(n_atoms, (length, cutoff))`` for ASE Octahedron parameters."""
    return _OCTAHEDRON_PARAM_TABLE


def _find_octahedron_params(n_atoms: int) -> tuple[int, int] | None:
    """Find octahedron parameters (length, cutoff) closest to n_atoms.

    Args:
        n_atoms: Target number of atoms

    Returns:
        Tuple of (length, cutoff) parameters, or None if no suitable match
    """
    best_params: tuple[int, int] | None = None
    min_diff = float("inf")
    for count, params in _octahedron_param_table():
        diff = abs(count - n_atoms)
        if diff < min_diff:
            min_diff = diff
            best_params = params
    return best_params


def remove_atoms_from_vertices(
    cluster: Atoms,
    n_remove: int,
    target_composition: list[str] | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    rng: np.random.Generator | None = None,
) -> Atoms | None:
    """Remove atoms from convex-hull vertices in bulk.

    Uses hull.vertices as the only candidate set. Orders vertices by
    coordination number (ascending), then by distance from the center of mass
    (descending), with random tie-breaking. Respects target_composition when
    given (removing one atom per round in that case), and supports multi-round
    removal when n_remove exceeds the number of vertices. Single validation per
    round (no per-atom connectivity loop).

    Args:
        cluster: The cluster to remove atoms from.
        n_remove: Number of atoms to remove.
        target_composition: Optional; preserves exact element counts in result.
        connectivity_factor: Factor for connectivity threshold when validating.
        min_distance_factor: Factor for minimum distance checks when validating.
        rng: Optional RNG.

    Returns:
        New Atoms with atoms removed, or None if removal fails (e.g. <4 atoms,
        cannot satisfy composition from vertices, or validation fails). Returns
        a copy of the input when ``n_remove`` is not positive.

    Raises:
        SCGOValidationError: If ``n_remove`` is not smaller than the cluster
            size, or if the requested composition cannot be preserved.
    """
    rng = ensure_rng_or_create(rng)
    if n_remove <= 0:
        return cluster.copy()
    if n_remove >= len(cluster):
        raise SCGOValidationError(
            f"Cannot remove {n_remove} atoms from cluster with {len(cluster)} atoms"
        )
    if len(cluster) < 4:
        logger.debug(
            "remove_atoms_from_vertices: cluster has %d atoms (<4); skipping removal",
            len(cluster),
        )
        return None

    initial_len: int = len(cluster)
    final_total: int = initial_len - n_remove
    base_composition = cluster.get_chemical_symbols()

    final_counts: Counter[str] | None
    if target_composition is not None:
        final_composition: list[str] = _cycle_composition_to_length(
            target_composition, final_total
        )
        final_counts = get_composition_counts(final_composition)

        # Check composition feasibility before attempting removal
        is_feasible, _ = _check_composition_feasibility(
            base_composition, final_composition, operation="reduce"
        )
        if not is_feasible:
            logger.debug(
                "remove_atoms_from_vertices: composition-preserving removal "
                "infeasible (n_remove=%d, target=%s)",
                n_remove,
                target_composition,
            )
            return None
    else:
        final_counts = None

    current: Atoms = cluster.copy()
    total_removed = 0

    while total_removed < n_remove:
        hull = try_convex_hull(current.get_positions())
        if hull is None or len(hull.vertices) == 0:
            logger.debug(
                "remove_atoms_from_vertices: no 3D convex-hull vertices remaining "
                "(removed %s)",
                format_count_of(total_removed, n_remove),
            )
            return None
        vertices = np.asarray(hull.vertices, dtype=np.intp)

        positions: Any | np.ndarray[tuple[Any, ...], np.dtype[Any]] = (
            current.get_positions()
        )
        symbols = current.get_chemical_symbols()
        center: np.ndarray[tuple[Any, ...], np.dtype[Any]] | Any = (
            current.get_center_of_mass()
        )
        distances = np.linalg.norm(positions - center, axis=1)
        remaining_to_remove: int = n_remove - total_removed

        coordination: np.ndarray = np.zeros(len(current), dtype=np.int_)
        dist_matrix: np.ndarray | None = None
        radii: np.ndarray | None = None
        if len(current) > 1:
            radii = covalent_radii_array(symbols)
            dist_matrix = cdist(positions, positions)
            thresh = bond_threshold_matrix(
                radii, symbols, normalize_connectivity_factor(connectivity_factor)
            )
            # Exclude self-pairs on the diagonal.
            coordination = np.sum(
                (dist_matrix <= thresh) & ~np.eye(len(current), dtype=bool),
                axis=1,
            ).astype(np.int_, copy=False)

        vert_coord: np.ndarray = coordination[vertices]
        vert_dist = distances[vertices]
        # Add random noise for tie-breaking
        noise: np.ndarray[tuple[Any, ...], np.dtype[np.float64]] = rng.random(
            len(vertices)
        )
        order = np.lexsort((noise, -vert_dist, vert_coord))
        sorted_vertices: np.ndarray[tuple[Any, ...], np.dtype[Any]] = vertices[order]

        # Prepare variables for removal logic
        remove_counts: dict[str, int] | None = None
        total_to_remove_this: int

        if target_composition is not None:
            if final_counts is None:
                raise SCGORuntimeError(
                    "final_counts must not be None when target_composition is set"
                )
            current_counts: Counter[str] = get_composition_counts(symbols)
            _, remove_counts = _compute_composition_delta(current_counts, final_counts)
            total_to_remove_this = sum(remove_counts.values())
            if total_to_remove_this != remaining_to_remove:
                raise SCGOValidationError(
                    f"Cannot preserve target composition: need to remove "
                    f"{total_to_remove_this} atoms this round but "
                    f"{remaining_to_remove} remaining. "
                    f"Target: {target_composition}, current: {symbols}"
                )
        else:
            remove_counts = None
            total_to_remove_this = remaining_to_remove

        candidate_indices: list[int]
        to_remove_this: int

        if target_composition is not None:
            if remove_counts is None:
                raise SCGORuntimeError(
                    "remove_counts must not be None when target_composition is set"
                )
            eligible_elements = {el for el, count in remove_counts.items() if count > 0}
            candidate_indices = [
                int(i) for i in sorted_vertices if symbols[int(i)] in eligible_elements
            ]
            if not candidate_indices and total_to_remove_this > 0:
                logger.debug(
                    "remove_atoms_from_vertices: no composition-matching vertices "
                    "for required removals %s",
                    remove_counts,
                )
                return None
            to_remove_this = min(total_to_remove_this, len(candidate_indices), 1)
        else:
            candidate_indices = [int(i) for i in sorted_vertices]
            max_remove_this: int = max(1, len(sorted_vertices) // 2)
            to_remove_this = min(remaining_to_remove, max_remove_this)

        safe_candidates: list[int] = _identify_safe_removal_candidates(
            current,
            candidate_indices,
            connectivity_factor,
            max_to_check=len(candidate_indices),
            dist=dist_matrix,
            radii=radii,
        )

        if not safe_candidates:
            logger.debug(
                "remove_atoms_from_vertices: no safe removal candidates "
                "(would disconnect cluster)"
            )
            return None

        remove_indices = safe_candidates[:to_remove_this]

        def _try_remove(
            indices_to_drop: list[int],
            *,
            cur: Atoms = current,
            syms: list[str] = symbols,
            pos: np.ndarray = positions,
        ) -> tuple[Atoms | None, str]:
            keep = np.setdiff1d(np.arange(len(cur)), indices_to_drop)
            cand_cluster = Atoms(
                symbols=[syms[int(i)] for i in keep],
                positions=pos[keep],
                cell=cur.get_cell(),
                pbc=cur.get_pbc(),
            )
            ok_v, err_v = _validate_cluster_defaults(
                cand_cluster,
                min_distance_factor,
                connectivity_factor,
            )
            return (cand_cluster if ok_v else None), (err_v or "")

        new_cluster, err = _try_remove(remove_indices)
        # Simultaneous removal of multiple individually-safe vertices can form
        # a multi-vertex cut; fall back to removing a single safe vertex.
        if new_cluster is None and len(remove_indices) > 1:
            for single_idx in safe_candidates:
                new_cluster, err = _try_remove([single_idx])
                if new_cluster is not None:
                    remove_indices = [single_idx]
                    break
        if new_cluster is None:
            logger.debug(
                "remove_atoms_from_vertices: validation failed after removal: %s",
                err or "unknown validation error",
            )
            return None

        current = new_cluster
        total_removed += len(remove_indices)

    if target_composition is not None:
        actual: Counter[str] = get_composition_counts(current.get_chemical_symbols())
        if actual != final_counts:
            raise SCGOValidationError(
                f"Vertex removal did not preserve exact composition. "
                f"Expected {final_composition} (counts: {final_counts}), "
                f"got counts {actual}."
            )

    return current


def grow_template_via_facets(
    seed_atoms: Atoms,
    target_composition: list[str],
    placement_radius_scaling: float,
    cell_side: float,
    rng: np.random.Generator,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    template_name: str | None = None,
) -> Atoms | None:
    """Grow a template seed to target composition by placing atoms on all facets.

    One hull per round, one position per facet, single validation per round.
    Falls back to grow_from_seed when seed has <4 atoms (no 3D hull).

    Args:
        seed_atoms: The template seed to grow from.
        target_composition: Target composition as list of element symbols.
        placement_radius_scaling: Scaling for placement shell radius.
        cell_side: Cubic cell side length.
        rng: Random number generator.
        min_distance_factor: Factor for minimum distance checks.
        connectivity_factor: Factor for connectivity threshold.
        template_name: Optional name of template type (e.g., "cuboctahedron").
                       Used to enable smart facet filtering for specific templates.

    Returns:
        Grown Atoms with target composition, or None on failure.

    Raises:
        SCGOValidationError: If growth completed but the composition does not
            match ``target_composition``.
    """
    base: Atoms = seed_atoms.copy()
    base_composition = base.get_chemical_symbols()

    is_feasible, _ = _check_composition_feasibility(
        base_composition, target_composition, operation="grow"
    )
    if not is_feasible:
        return None

    base_counts: Counter[str] = get_composition_counts(base_composition)
    target_counts: Counter[str] = get_composition_counts(target_composition)
    atoms_to_add, _ = _compute_composition_delta(base_counts, target_counts)

    if not atoms_to_add:
        _set_cubic_cell_and_center(base, cell_side)
        return base

    if len(base) < 4:
        return grow_from_seed(
            seed_atoms=base,
            target_composition=target_composition,
            placement_radius_scaling=placement_radius_scaling,
            cell_side=cell_side,
            rng=rng,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
        )

    current: Atoms = base.copy()
    to_add: list[str] = list(atoms_to_add)
    radii_to_add: dict[str, float] = {s: get_covalent_radius(s) for s in set(to_add)}
    cf = normalize_connectivity_factor(connectivity_factor)

    while to_add:
        symbols = current.get_chemical_symbols()
        current_radii = covalent_radii_array(symbols)
        mean_existing_radius: float = (
            float(np.mean(current_radii)) if len(current_radii) > 0 else 0.0
        )
        lead_symbol: str = to_add[0]
        lead_radius: float = radii_to_add[lead_symbol]
        bond_distance, min_dist, max_conn = compute_bond_distance_params(
            mean_existing_radius,
            lead_radius,
            cf,
            min_distance_factor,
            placement_radius_scaling,
        )

        candidates: list[np.ndarray[tuple[Any, ...], np.dtype[Any]]] = (
            _generate_batch_positions_on_convex_hull(
                current,
                n_candidates=0,
                bond_distance=bond_distance,
                rng=rng,
                min_connectivity_dist=min_dist,
                max_connectivity_dist=max_conn,
                use_all_facets=True,
                min_distance_factor=min_distance_factor,
                new_atom_symbol=lead_symbol,
                connectivity_factor=cf,
            )
        )
        if not candidates:
            logger.debug(
                "grow_template_via_facets: no candidates generated for %s, n_atoms=%s, to_add=%s, bond_distance=%.3f, max_conn=%.3f (discovery failure: candidate discarded; not a per-structure fallback)",
                template_name,
                len(current),
                len(to_add),
                bond_distance,
                max_conn,
            )
            return None

        placed_count = 0
        candidate_idx = 0
        n_base = len(current)
        max_add = min(len(to_add), len(candidates))
        pos_buf = np.empty((n_base + max_add, 3), dtype=float)
        pos_buf[:n_base] = current.get_positions()
        rad_buf = np.empty(n_base + max_add, dtype=float)
        rad_buf[:n_base] = current_radii
        placed_symbols = list(symbols)
        n_total = n_base
        clash_scale = effective_clash_factor(min_distance_factor)

        while placed_count < len(to_add) and candidate_idx < len(candidates):
            sym: str = to_add[placed_count]
            pos = candidates[candidate_idx]
            candidate_idx += 1

            r_new: float = radii_to_add[sym]
            active_pos = pos_buf[:n_total]
            active_rad = rad_buf[:n_total]
            dists = np.linalg.norm(active_pos - pos, axis=1)
            if np.any(dists < (active_rad + r_new) * clash_scale):
                continue
            bond_limits = bond_thresholds_to_atom(
                active_rad, placed_symbols, r_new, sym, cf
            )
            if not np.any(dists <= bond_limits):
                continue

            pos_buf[n_total] = pos
            rad_buf[n_total] = r_new
            placed_symbols.append(sym)
            n_total += 1
            placed_count += 1

        if placed_count > 0:
            current.extend(
                Atoms(
                    symbols=placed_symbols[n_base:n_total],
                    positions=pos_buf[n_base:n_total],
                )
            )

        to_add = to_add[placed_count:]

        if placed_count == 0 and to_add:
            logger.debug(
                "grow_template_via_facets: failed to place any atoms on full hull, "
                "candidates=%s, to_add=%s (discovery failure: candidate discarded; "
                "not a per-structure fallback)",
                len(candidates),
                len(to_add),
            )
            return None

        is_valid, err = _validate_cluster_defaults(
            current,
            min_distance_factor,
            connectivity_factor,
        )
        if not is_valid:
            logger.debug(
                "grow_template_via_facets: validation failed after placing %s atoms, n_atoms=%s, error: %s",
                placed_count,
                len(current),
                err,
            )
            return None

    _set_cubic_cell_and_center(current, cell_side)

    if not _verify_exact_composition(current, target_composition):
        expected: Counter[str] = get_composition_counts(target_composition)
        actual: Counter[str] = get_composition_counts(current.get_chemical_symbols())
        raise SCGOValidationError(
            f"grow_template_via_facets produced wrong composition: "
            f"expected {target_composition} (counts {expected}), "
            f"got counts {actual}"
        )

    return current


def _rescale_cluster_to_feasible_window(
    cluster: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    min_distance_factor: float,
    *,
    dist: np.ndarray | None = None,
) -> None:
    """Isotropically rescale ``cluster`` into the ``[s_min, s_max]`` clash/MST window."""
    n = len(cluster)
    if n < 2:
        return
    positions = cluster.get_positions()
    if dist is None:
        dist_mat = cdist(positions, positions)
        np.fill_diagonal(dist_mat, np.inf)
    else:
        dist_mat = dist
    nn_dist = float(np.min(dist_mat))
    if not np.isfinite(nn_dist) or nn_dist <= 1e-12:
        return

    assigned = cluster.get_chemical_symbols()
    radii = covalent_radii_array(assigned)
    clash_scale = effective_clash_factor(min_distance_factor)
    cf_norm = normalize_connectivity_factor(connectivity_factor)
    d_min = (radii[:, None] + radii[None, :]) * clash_scale
    d_bond = bond_threshold_matrix(radii, assigned, cf_norm)
    iu, ju = np.triu_indices(n, k=1)
    s_min = float(np.max(d_min[iu, ju] / np.maximum(dist_mat[iu, ju], 1e-12)))

    # MST over normalized bond ratios determines the connectivity upper bound s_max
    ratio_mat = dist_mat / np.maximum(d_bond, 1e-12)
    np.fill_diagonal(ratio_mat, np.inf)
    max_ratio, _edges = dense_mst_from_weights(ratio_mat)
    s_max = 1.0 / max(max_ratio, 1e-12) if np.isfinite(max_ratio) else s_min
    if s_min <= s_max and np.isfinite(s_min) and np.isfinite(s_max):
        s_star = float(np.clip(1.0, s_min * 1.01, s_max * 0.99))
        if s_min * 1.01 > s_max * 0.99:
            s_star = 0.5 * (s_min + s_max)
        if abs(s_star - 1.0) > 1e-6:
            com = np.mean(positions, axis=0)
            cluster.set_positions(com + (positions - com) * s_star)


def _assign_balanced_composition_if_multi(
    cluster: Atoms,
    composition: list[str],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    *,
    prefer_centered_singleton: bool = False,
    ordering_mode: str = "core_shell",
    rng: np.random.Generator | None = None,
) -> None:
    """Assign multi-element species and rescale to the feasible interval.

    ``ordering_mode`` controls the chemical homotop:
    - ``"core_shell"`` (default): larger covalent-radius species on lower-CN
      (surface) vertices first.
    - ``"inverted"``: smaller-radius species on outer vertices, larger inside.
    - ``"janus"``: spatial half-space segregation along a random unit axis.
    - ``"random"``: uniform random alloy permutation across template sites.
    """
    n = len(cluster)
    if n == 0:
        return
    if len(set(composition)) <= 1:
        _rescale_cluster_to_feasible_window(
            cluster, connectivity_factor, min_distance_factor
        )
        return
    base_symbols: list[str] = _cycle_composition_to_length(composition, n)
    if n < 2:
        cluster.set_chemical_symbols(base_symbols)
        return

    positions = cluster.get_positions()
    dist = cdist(positions, positions)
    np.fill_diagonal(dist, np.inf)
    nn_dist = float(np.min(dist))
    if not np.isfinite(nn_dist) or nn_dist <= 1e-12:
        cluster.set_chemical_symbols(base_symbols)
        return

    adj = dist <= nn_dist * TEMPLATE_NN_COORDINATION_FACTOR
    coord_nums = np.sum(adj, axis=1)
    com = np.mean(positions, axis=0)
    radial_dist = np.linalg.norm(positions - com, axis=1)
    vertex_order = np.lexsort((-radial_dist, coord_nums))
    sorted_syms = sorted(base_symbols, key=lambda s: (-get_covalent_radius(s), s))

    # Optional center-singleton placement: when a centered polyhedron has one
    # unique origin atom and the composition has a single minority species of
    # count 1 (e.g. Au1Pt12), placing that singleton at the center preserves
    # high point-group symmetry (Ih/Oh).
    if prefer_centered_singleton:
        counts = Counter(base_symbols)
        singletons = [el for el, c in counts.items() if c == 1]
        center_candidates = np.flatnonzero(radial_dist < 0.25 * nn_dist)
        if len(singletons) == 1 and len(center_candidates) == 1:
            singleton_el = singletons[0]
            center_idx = int(center_candidates[0])
            assigned = [""] * n
            assigned[center_idx] = singleton_el
            rem_syms = [s for s in sorted_syms if s != singleton_el]
            rem_verts = [int(v) for v in vertex_order if int(v) != center_idx]
            for v_idx, sym in zip(rem_verts, rem_syms, strict=True):
                assigned[v_idx] = sym
            cluster.set_chemical_symbols(assigned)
            _rescale_cluster_to_feasible_window(
                cluster, connectivity_factor, min_distance_factor, dist=dist
            )
            return

    assigned = [""] * n
    if ordering_mode == "inverted":
        for rank_idx, v_idx in enumerate(vertex_order[::-1]):
            assigned[int(v_idx)] = sorted_syms[rank_idx]
    elif ordering_mode == "janus":
        local_rng = ensure_rng_or_create(rng)
        axis_vec = random_unit_vector(local_rng)
        proj_order = np.argsort((positions - com) @ axis_vec)
        for rank_idx, v_idx in enumerate(proj_order):
            assigned[int(v_idx)] = sorted_syms[rank_idx]
    elif ordering_mode == "random":
        local_rng = ensure_rng_or_create(rng)
        perm_order = local_rng.permutation(n)
        for rank_idx, v_idx in enumerate(perm_order):
            assigned[int(v_idx)] = sorted_syms[rank_idx]
    else:
        for rank_idx, v_idx in enumerate(vertex_order):
            assigned[int(v_idx)] = sorted_syms[rank_idx]
    cluster.set_chemical_symbols(assigned)
    _rescale_cluster_to_feasible_window(
        cluster, connectivity_factor, min_distance_factor, dist=dist
    )


def _deduplicate_positions(
    positions: list[np.ndarray] | list[list[float]], bond_length: float
) -> list[np.ndarray]:
    """Remove duplicate positions from a list using bond-length-based tolerance.

    Args:
        positions: List of position arrays or lists
        bond_length: Typical bond length for calculating tolerance

    Returns:
        List of unique positions as numpy arrays
    """
    position_tolerance: float = bond_length * POSITION_COMPARISON_TOLERANCE_FACTOR
    unique_positions: list[np.ndarray] = []
    for pos in positions:
        pos_array: np.ndarray[tuple[Any, ...], np.dtype[Any]] = np.array(pos)
        if not any(
            np.allclose(pos_array, up, atol=position_tolerance)
            for up in unique_positions
        ):
            unique_positions.append(pos_array)
    return unique_positions


def _validate_n_atoms(n_atoms: int, expected: int | None) -> bool:
    """Validate that n_atoms matches expected value for a template.

    Args:
        n_atoms: Number of atoms to validate
        expected: Expected number of atoms (None means no specific requirement)

    Returns:
        True if n_atoms is positive and matches ``expected``, False otherwise
    """
    if n_atoms <= 0:
        return False
    # Silently skip - this is expected during template discovery
    # Debug logging here creates excessive noise
    return expected is None or n_atoms == expected


def _generate_custom_template(
    template_name: str,
    composition: list[str],
    n_atoms: int,
    position_generator: Callable[
        [list[str], int, float], list[np.ndarray] | list[list[float]]
    ],
    rng: np.random.Generator | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    n_atoms_validator: Callable[[int], tuple[bool, str | None]] | None = None,
    post_process: Callable[[Atoms, list[str], int], Atoms] | None = None,
    expected_n_atoms: int | None = None,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    prefer_centered_singleton: bool = False,
) -> Atoms | None:
    """Generate a custom template structure using a position generator function.

    This wrapper handles the common boilerplate for custom template generators:
    validation, RNG setup, error handling, composition assignment, and adjustment.

    Args:
        template_name: Name of template type (e.g., "tetrahedron")
        composition: List of element symbols
        n_atoms: Target number of atoms
        position_generator: Function that takes (composition, n_atoms, bond_length)
            and returns list of positions
        rng: Optional random number generator
        connectivity_factor: Factor for connectivity threshold
        n_atoms_validator: Optional function that takes n_atoms and returns (is_valid, error_msg)
        post_process: Optional function to modify cluster after creation (takes cluster, composition, n_atoms)
        expected_n_atoms: Optional expected atom count for validation (uses _validate_n_atoms)

    Returns:
        Atoms object with template structure, or None if generation fails
    """
    if expected_n_atoms is not None:
        if not _validate_n_atoms(n_atoms, expected_n_atoms):
            return None
    elif n_atoms <= 0:
        return None

    if n_atoms_validator is not None:
        is_valid, _ = n_atoms_validator(n_atoms)
        if not is_valid:
            return None

    rng = ensure_rng_or_create(rng)

    base_element: str = _get_base_element(composition)
    for sym in set(composition):
        get_covalent_radius(sym)
    a: float = _get_typical_bond_length(composition)

    try:
        positions: list[np.ndarray] | list[list[float]] = position_generator(
            composition, n_atoms, a
        )

        cluster = Atoms([base_element] * len(positions), positions=positions)

        if post_process is not None:
            cluster = post_process(cluster, composition, n_atoms)

        assign_comp = composition
        if len(cluster) != n_atoms:
            target_symbols = _cycle_composition_to_length(composition, n_atoms)
            assign_comp = _select_adjustment_base_composition(
                target_symbols, len(cluster)
            )
        _assign_balanced_composition_if_multi(
            cluster,
            assign_comp,
            connectivity_factor,
            min_distance_factor,
            prefer_centered_singleton=prefer_centered_singleton,
        )

        adjusted = _adjust_template_to_target(
            cluster,
            n_atoms,
            composition,
            rng,
            template_name,
            connectivity_factor,
            min_distance_factor,
        )
        if adjusted is None:
            return None
        return adjusted

    except ValueError as e:
        logger.debug(
            "Template builder failed for %s (n_atoms=%s): %s: %s",
            template_name,
            n_atoms,
            type(e).__name__,
            e,
        )
        return None


def _rescale_cluster_to_bond_length(
    atoms: Atoms,
    composition: list[str],
) -> None:
    """Rescale an ASE cluster so nearest neighbors match the covalent diameter.

    Modifies atoms in place and keeps the geometric centroid fixed.
    """
    if len(atoms) < 2:
        return
    a: float = _get_typical_bond_length(composition)
    positions = atoms.get_positions()
    dist_matrix = cdist(positions, positions)
    np.fill_diagonal(dist_matrix, np.inf)
    current_scale = float(np.min(dist_matrix, axis=1).mean())
    if current_scale <= 0:
        return
    target_scale: float = a
    scale: float = target_scale / current_scale
    com = np.mean(positions, axis=0)
    new_positions = com + (positions - com) * scale
    atoms.set_positions(new_positions)


def _register_ase_template(
    template_name: str,
    find_params_func: Callable[[int], Any],
    generate_base_func: Callable[[str, Any], Atoms],
) -> None:
    """Register an ASE-based template generator in the template registry.

    Args:
        template_name: Name of the template type
        find_params_func: Function to find parameters for the template
        generate_base_func: Function to generate base cluster from parameters
    """
    _TEMPLATE_REGISTRY[template_name] = {
        "find_params": find_params_func,
        "generate_base": generate_base_func,
    }


_register_ase_template(
    "icosahedron",
    find_params_func=_find_icosahedron_shells,
    generate_base_func=lambda elem, params: Atoms(
        Icosahedron(
            symbol=elem,
            noshells=params,
            latticeconstant=_get_ase_lattice_constant(elem),
        )
    ),
)

_register_ase_template(
    "decahedron",
    find_params_func=_find_decahedron_params,
    generate_base_func=lambda elem, params: Atoms(
        Decahedron(
            symbol=elem,
            p=params[0],
            q=params[1],
            r=params[2],
            latticeconstant=_get_ase_lattice_constant(elem),
        )
    ),
)

_register_ase_template(
    "octahedron",
    find_params_func=_find_octahedron_params,
    generate_base_func=lambda elem, params: Atoms(
        Octahedron(
            symbol=elem,
            length=params[0],
            cutoff=params[1],
            latticeconstant=_get_ase_lattice_constant(elem),
        )
    ),
)


def _generate_ase_template_with_common_pattern(
    composition: list[str],
    n_atoms: int,
    rng: np.random.Generator | None,
    template_name: str,
    find_params_func: Callable[[int], Any],
    generate_base_func: Callable[[str, Any], Atoms],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    prefer_centered_singleton: bool = False,
) -> Atoms | None:
    """Helper function for ASE-based template generators with common pattern.

    This function handles the common pattern used by icosahedron, decahedron,
    and octahedron generators:
    1. Validate n_atoms
    2. Ensure RNG exists
    3. Find parameters (with early return if None)
    4. Generate base cluster
    5. Assign balanced composition if multi-element
    6. Adjust atom count and composition

    ASE scales by atomic radii. ``_rescale_cluster_to_bond_length`` then sets
    nearest neighbors to the majority-element covalent diameter.

    Args:
        composition: List of element symbols
        n_atoms: Target number of atoms
        rng: Optional random number generator
        template_name: Name of template type (for error messages)
        find_params_func: Function to find parameters for the template (returns params or None)
        generate_base_func: Function to generate base cluster from params (returns Atoms)
        connectivity_factor: Factor for connectivity threshold (based on covalent radii)

    Returns:
        Atoms object with template structure, or None if generation fails
    """
    if n_atoms <= 0:
        return None

    rng = ensure_rng_or_create(rng)

    params = find_params_func(n_atoms)
    if params is None:
        return None

    base_element: str = _get_base_element(composition)
    for sym in set(composition):
        get_covalent_radius(sym)

    try:
        cluster: Atoms = generate_base_func(base_element, params)

        _rescale_cluster_to_bond_length(cluster, composition)
        assign_comp = composition
        if len(cluster) != n_atoms:
            target_symbols = _cycle_composition_to_length(composition, n_atoms)
            assign_comp = _select_adjustment_base_composition(
                target_symbols, len(cluster)
            )
        _assign_balanced_composition_if_multi(
            cluster,
            assign_comp,
            connectivity_factor,
            min_distance_factor,
            prefer_centered_singleton=prefer_centered_singleton,
        )

        adjusted = _adjust_template_to_target(
            cluster,
            n_atoms,
            composition,
            rng,
            template_name,
            connectivity_factor,
            min_distance_factor,
        )
        if adjusted is None:
            return None
        return adjusted

    except ValueError as e:
        logger.debug(
            "Template atom adjustment failed for %s: %s: %s",
            template_name,
            type(e).__name__,
            e,
        )
        return None


def _set_template_info(atoms: Atoms, template_name: str) -> None:
    """Set template type in atoms info for tracking.

    Args:
        atoms: The Atoms object to set info on
        template_name: Name of template type (e.g., "icosahedron")
    """
    atoms.info["template_type"] = template_name


def _drop_linear_template(atoms: Atoms, template_name: str) -> Atoms | None:
    """Discard n≥4 templates that shrank to a 1-D line; keep planar and 3-D."""
    if len(atoms) < 4:
        return atoms
    kind = resolve_cluster_extent(atoms.get_positions()).kind
    if kind != "linear":
        return atoms
    logger.debug(
        "%s shrink produced linear geometry for n=%d; discarding",
        template_name,
        len(atoms),
    )
    return None


def _adjust_template_to_target(
    cluster: Atoms,
    target_n_atoms: int,
    composition: list[str],
    rng: np.random.Generator,
    template_name: str,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    cell_side: float | None = None,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    *,
    allow_shrink_refusal: bool = False,
    max_removal_attempts: int = 1,
) -> Atoms | None:
    """Shared helper to adjust template cluster to target atom count and composition.

    Handles three cases: grow (add atoms), shrink (remove atoms), or exact match.
    This consolidates the common adjustment logic used throughout template generation.

    Args:
        cluster: The base template cluster
        target_n_atoms: Target number of atoms
        composition: Target composition
        rng: Random number generator
        template_name: Name of template type (for error messages)
        connectivity_factor: Factor for connectivity threshold (default: CONNECTIVITY_FACTOR)
        min_distance_factor: Factor for minimum distance checks
            (default: BLMIN_RATIO_DEFAULT)
        cell_side: Cell side length (defaults to cluster cell or VACUUM_DEFAULT * 2)
        placement_radius_scaling: Scaling for placement radius (for growth).
        allow_shrink_refusal: When True, refuse to shrink if it would remove half or
            more of the base atoms.
        max_removal_attempts: Number of times to attempt vertex removal when shrinking;
            successive attempts reseed deterministically.

    Returns:
        Adjusted Atoms object, or None if adjustment fails
    """
    base_count: int = len(cluster)

    if cell_side is None:
        if cluster.cell.any():
            cell_side = float(cluster.cell.lengths()[0])
        else:
            from .initializers import compute_cell_side

            cell_side = float(
                compute_cell_side(
                    _cycle_composition_to_length(composition, target_n_atoms)
                )
            )

    if base_count < target_n_atoms:
        target_composition: list[str] = _cycle_composition_to_length(
            composition, target_n_atoms
        )

        try:
            grown = grow_template_via_facets(
                seed_atoms=cluster,
                target_composition=target_composition,
                placement_radius_scaling=placement_radius_scaling,
                cell_side=cell_side,
                rng=rng,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                template_name=template_name,
            )
            if grown is None:
                logger.debug(
                    "Failed to grow %s template on its facets (discovery failure: candidate discarded; not a per-structure fallback)",
                    template_name,
                )
                return None
            if len(grown) != target_n_atoms:
                logger.debug(
                    "%s template has %s atoms after growth, expected %s",
                    template_name,
                    len(grown),
                    target_n_atoms,
                )
                return None
            _set_template_info(grown, template_name)
            return _drop_linear_template(grown, template_name)
        except (ValueError, SCGOValidationError) as e:
            logger.debug(
                "Failed to grow %s template from %s to %s atoms: %s",
                template_name,
                base_count,
                target_n_atoms,
                e,
            )
            return None
    elif base_count > target_n_atoms:
        n_remove: int = base_count - target_n_atoms
        removal_ratio: float = n_remove / base_count
        if allow_shrink_refusal and removal_ratio >= 0.5:
            logger.debug(
                "Template shrink refused: removing %s (%.0f%% >= 50%%) from %s base",
                format_count_of(n_remove, base_count, after="atoms"),
                100.0 * removal_ratio,
                template_name,
            )
            return None

        if try_convex_hull(cluster.get_positions()) is None:
            logger.debug(
                "Template shrink skipped: %s base is not 3D (n=%d)",
                template_name,
                base_count,
            )
            return None

        attempts: int = max(1, max_removal_attempts)
        for attempt in range(attempts):
            attempt_rng: Generator = (
                rng if attempt == 0 else np.random.default_rng(rng.integers(0, 2**31))
            )
            adjusted = remove_atoms_from_vertices(
                cluster,
                n_remove,
                target_composition=composition,
                connectivity_factor=connectivity_factor,
                min_distance_factor=min_distance_factor,
                rng=attempt_rng,
            )
            if adjusted is None:
                if attempt < attempts - 1:
                    continue
                logger.debug(
                    "Template shrink failed after %d removal attempts (%s)",
                    attempts,
                    template_name,
                )
                return None
            gated = _drop_linear_template(adjusted, template_name)
            if gated is None:
                return None
            _set_template_info(gated, template_name)
            return gated
        return None
    else:
        target_symbols = _cycle_composition_to_length(composition, target_n_atoms)
        if get_composition_counts(
            cluster.get_chemical_symbols()
        ) != get_composition_counts(target_symbols):
            if len(set(target_symbols)) > 1:
                _assign_balanced_composition_if_multi(
                    cluster,
                    target_symbols,
                    connectivity_factor,
                    min_distance_factor,
                )
            else:
                cluster = _assign_exact_composition(
                    cluster, target_symbols, target_n_atoms, rng=rng
                )
        _set_template_info(cluster, template_name)

    return _drop_linear_template(cluster, template_name)


def _generate_ase_template_from_registry(
    template_name: str,
    composition: list[str],
    n_atoms: int,
    rng: np.random.Generator | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    prefer_centered_singleton: bool = False,
) -> Atoms | None:
    """Helper to generate ASE-based template from registry.

    Args:
        template_name: Name of template type (e.g., "icosahedron")
        composition: List of element symbols
        n_atoms: Target number of atoms
        rng: Optional random number generator
        connectivity_factor: Factor for connectivity threshold
        min_distance_factor: Factor for minimum distance checks
        prefer_centered_singleton: When True, place a unique singleton species
            at the center atom of centered polyhedra.

    Returns:
        Atoms object with template structure, or None if generation fails
    """
    config = _TEMPLATE_REGISTRY.get(template_name)
    if config is None:
        logger.warning("%s template not registered", template_name.capitalize())
        return None

    find_params = cast(Callable[[int], Any], config["find_params"])
    generate_base = cast(Callable[[str, Any], Atoms], config["generate_base"])

    return _generate_ase_template_with_common_pattern(
        composition=composition,
        n_atoms=n_atoms,
        rng=rng,
        template_name=template_name,
        find_params_func=find_params,
        generate_base_func=generate_base,
        connectivity_factor=connectivity_factor,
        min_distance_factor=min_distance_factor,
        prefer_centered_singleton=prefer_centered_singleton,
    )


def _generate_tetrahedron_positions(
    comp: list[str], n: int, bond_length: float
) -> list[np.ndarray]:
    _ = (comp, n)
    return [
        np.array([0.0, 0.0, 0.0]),
        np.array([bond_length, 0.0, 0.0]),
        np.array([bond_length / 2, bond_length * np.sqrt(3) / 2, 0.0]),
        np.array(
            [
                bond_length / 2,
                bond_length / (2 * np.sqrt(3)),
                bond_length * np.sqrt(2 / 3),
            ]
        ),
    ]


def _validate_cube(n: int) -> tuple[bool, str | None]:
    cube_root = round(n ** (1 / 3))
    if cube_root**3 == n:
        return True, None
    return False, (
        f"cube template only supports perfect cubes (n³), got {n}. "
        f"Returning None instead of falling back to other template."
    )


def _generate_cube_positions(
    comp: list[str], n: int, bond_length: float
) -> list[np.ndarray]:
    _ = comp
    cube_root = round(n ** (1 / 3))
    return [
        np.array([i * bond_length, j * bond_length, k * bond_length])
        for i in range(cube_root)
        for j in range(cube_root)
        for k in range(cube_root)
    ]


def _generate_cuboctahedron_positions(
    comp: list[str],
    n: int,
    bond_length: float,
) -> list[np.ndarray]:
    _ = (comp, n)
    s: float = float(bond_length / np.sqrt(2.0))
    positions = []
    for sign1 in [-1, 1]:
        for sign2 in [-1, 1]:
            positions.append([sign1 * s, sign2 * s, 0.0])
            positions.append([sign1 * s, 0.0, sign2 * s])
            positions.append([0.0, sign1 * s, sign2 * s])
    return _deduplicate_positions(positions, bond_length)


def _post_process_cuboctahedron(cluster: Atoms, comp: list[str], n: int) -> Atoms:
    if n == 13:
        base_element: str = _get_base_element(comp)
        center_pos = np.array([0.0, 0.0, 0.0])
        cluster.append(Atom(base_element, center_pos))
    return cluster


def _generate_truncated_octahedron_positions(
    comp: list[str],
    n: int,
    bond_length: float,
) -> list[np.ndarray]:
    _ = (comp, n)
    s: float = float(bond_length / np.sqrt(2.0))
    positions: list[list[float]] = []
    for x_sign in [-1, 1]:
        for y_sign in [-1, 1]:
            for z_sign in [-1, 1]:
                minus_count: int = sum([x_sign < 0, y_sign < 0, z_sign < 0])
                if minus_count % 2 == 0:
                    positions.extend(
                        [
                            [2 * s * x_sign, s * y_sign, 0.0],
                            [2 * s * x_sign, 0.0, s * z_sign],
                            [s * x_sign, 2 * s * y_sign, 0.0],
                            [s * x_sign, 0.0, 2 * s * z_sign],
                            [0.0, 2 * s * y_sign, s * z_sign],
                            [0.0, s * y_sign, 2 * s * z_sign],
                        ]
                    )
    unique_positions = _deduplicate_positions(positions, bond_length)
    if len(unique_positions) != 24:
        raise SCGOValidationError(
            f"truncated_octahedron template requires exactly 24 positions, "
            f"got {len(unique_positions)}"
        )
    return unique_positions


@dataclass
class _CustomTemplateSpec:
    """Specification for a custom (position-generator based) template.

    Attributes:
        position_generator: Function producing unscaled positions for the
            template given (composition, n_atoms, bond_length).
        expected_n_atoms: Optional exact atom count the template must produce.
        n_atoms_validator: Optional validator returning (is_valid, error_message).
        post_process: Optional hook run after composition assignment.
    """

    position_generator: Callable[
        [list[str], int, float], list[np.ndarray] | list[list[float]]
    ]
    expected_n_atoms: int | None = None
    n_atoms_validator: Callable[[int], tuple[bool, str | None]] | None = None
    post_process: Callable[[Atoms, list[str], int], Atoms] | None = None


_CUSTOM_TEMPLATE_SPECS: dict[str, _CustomTemplateSpec] = {
    "tetrahedron": _CustomTemplateSpec(
        position_generator=_generate_tetrahedron_positions,
        expected_n_atoms=4,
    ),
    "cube": _CustomTemplateSpec(
        position_generator=_generate_cube_positions,
        n_atoms_validator=_validate_cube,
    ),
    "cuboctahedron": _CustomTemplateSpec(
        position_generator=_generate_cuboctahedron_positions,
        post_process=_post_process_cuboctahedron,
    ),
    "truncated_octahedron": _CustomTemplateSpec(
        position_generator=_generate_truncated_octahedron_positions,
        expected_n_atoms=24,
    ),
}


def _generate_custom_template_by_name(
    template_name: str,
    composition: list[str],
    n_atoms: int,
    rng: np.random.Generator | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    prefer_centered_singleton: bool = False,
) -> Atoms | None:
    """Generate a custom template by consulting the ``_CUSTOM_TEMPLATE_SPECS`` table.

    Args:
        template_name: Key in ``_CUSTOM_TEMPLATE_SPECS``.
        composition: List of element symbols.
        n_atoms: Target number of atoms.
        rng: Optional random number generator.
        connectivity_factor: Factor for connectivity threshold.
        min_distance_factor: Factor for minimum distance checks.
        prefer_centered_singleton: When True, place a unique singleton species
            at the center atom of centered polyhedra.

    Returns:
        Atoms object with template structure, or None if generation fails.
    """
    spec = _CUSTOM_TEMPLATE_SPECS.get(template_name)
    if spec is None:
        logger.warning("%s template not registered", template_name.capitalize())
        return None
    return _generate_custom_template(
        template_name=template_name,
        composition=composition,
        n_atoms=n_atoms,
        position_generator=spec.position_generator,
        rng=rng,
        connectivity_factor=connectivity_factor,
        n_atoms_validator=spec.n_atoms_validator,
        post_process=spec.post_process,
        expected_n_atoms=spec.expected_n_atoms,
        min_distance_factor=min_distance_factor,
        prefer_centered_singleton=prefer_centered_singleton,
    )


_TEMPLATE_GENERATORS: dict[str, Callable[..., Atoms | None]] = {
    "icosahedron": partial(_generate_ase_template_from_registry, "icosahedron"),
    "decahedron": partial(_generate_ase_template_from_registry, "decahedron"),
    "cuboctahedron": partial(_generate_custom_template_by_name, "cuboctahedron"),
    "truncated_octahedron": partial(
        _generate_custom_template_by_name, "truncated_octahedron"
    ),
    "octahedron": partial(_generate_ase_template_from_registry, "octahedron"),
    "cube": partial(_generate_custom_template_by_name, "cube"),
    "tetrahedron": partial(_generate_custom_template_by_name, "tetrahedron"),
}

_DEFAULT_TEMPLATE_GENERATORS: dict[str, Callable[..., Atoms | None]] = dict(
    _TEMPLATE_GENERATORS
)
_EXACT_ONLY_TEMPLATES: frozenset[str] = frozenset(
    {"tetrahedron", "cube", "truncated_octahedron"}
)


def _is_exact_template_size(template_type: str, n_atoms: int) -> bool:
    """True when ``n_atoms`` is an exact non-linear base size of ``template_type``."""
    if n_atoms <= 0:
        return False
    if template_type == "tetrahedron":
        return n_atoms == 4
    if template_type == "cube":
        return round(n_atoms ** (1.0 / 3.0)) ** 3 == n_atoms
    if template_type == "cuboctahedron":
        return n_atoms in (12, 13)
    if template_type == "truncated_octahedron":
        return n_atoms == 24
    if template_type == "icosahedron":
        return n_atoms in ICOSAHEDRON_SHELL_TO_ATOMS.values()
    if template_type == "decahedron":
        return any(
            count == n_atoms and (n_atoms < 4 or params[0] >= 2)
            for count, params in _decahedron_param_table()
        )
    if template_type == "octahedron":
        return any(count == n_atoms for count, _ in _octahedron_param_table())
    return False


def generate_template_structure(
    composition: list[str],
    n_atoms: int,
    template_type: str = "auto",
    rng: np.random.Generator | None = None,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Generate a template structure of the specified type.

    Args:
        composition: List of element symbols
        n_atoms: Target number of atoms
        template_type: Type of template. Can be:
            - "auto": Automatically select best template type
            - "icosahedron": Icosahedral structure
            - "decahedron": Decahedral structure
            - "octahedron": Octahedral structure
            - "tetrahedron": Tetrahedral structure
            - "cube": Cubic structure
            - "cuboctahedron": Cuboctahedral structure
            - "truncated_octahedron": Truncated octahedral structure
            - "symmetry:<PG>": Wyckoff-assembled seed for point group ``PG``
        rng: Optional random number generator
        connectivity_factor: Factor for connectivity threshold
        min_distance_factor: Factor for minimum distance checks

    Returns:
        Atoms object with template structure, or None if generation fails
    """
    if is_auto_sentinel(template_type):
        preferred_order: list[str] = [
            "icosahedron",
            "decahedron",
            "cuboctahedron",
            "truncated_octahedron",
            "octahedron",
            "cube",
            "tetrahedron",
        ]
        for template_name in preferred_order:
            gen_func = _TEMPLATE_GENERATORS.get(template_name)
            if gen_func is not None:
                result: Atoms | None = gen_func(
                    composition,
                    n_atoms,
                    rng,
                    connectivity_factor,
                    min_distance_factor,
                )
                if result is not None:
                    return result
        return None

    if template_type.startswith("symmetry:"):
        if not composition or n_atoms <= 0:
            return None
        # Lazy: symmetry_templates → assembly cycles at package load.
        from .symmetry_templates import (
            generate_symmetry_template_for_group,
            parse_symmetry_template_type,
        )

        symmetry_pg = parse_symmetry_template_type(template_type)
        if symmetry_pg is None:
            logger.warning("Unknown template type: %s", template_type)
            return None
        symbols = (
            list(composition)
            if len(composition) == n_atoms
            else _cycle_composition_to_length(composition, n_atoms)
        )
        return generate_symmetry_template_for_group(
            symbols,
            symmetry_pg,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
        )

    gen_func = _TEMPLATE_GENERATORS.get(template_type)
    if gen_func is None:
        logger.warning("Unknown template type: %s", template_type)
        return None
    return gen_func(composition, n_atoms, rng, connectivity_factor, min_distance_factor)


def _find_valid_template_types(
    n_atoms: int,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    composition: Sequence[str] | None = None,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
) -> list[str]:
    """Find all template types that can successfully generate a structure with n_atoms.

    Validity probing is deterministic and cached in the global cache keyed by
    ``(n_atoms, connectivity_factor)`` (plus composition counts when
    ``connectivity_factor`` is non-global and ``composition`` is supplied, and
    ``min_distance_factor`` when non-default) so cached and concurrent calls
    produce stable results independent of caller RNG state, while still
    honouring the connectivity and clash factors actually used downstream.

    Args:
        n_atoms: Target number of atoms
        connectivity_factor: Factor for connectivity threshold used when probing
            each generator (a stricter factor can make a template type invalid)
        composition: Optional caller composition used when ``connectivity_factor``
            contains per-element or per-pair overrides.
        min_distance_factor: Factor for minimum distance checks.

    Returns:
        List of template type names that can generate this size
    """
    if n_atoms <= 0:
        return []

    cf = normalize_connectivity_factor(connectivity_factor)
    cf_key = connectivity_factor_cache_key(cf)
    mdf = float(min_distance_factor)
    non_default_mdf = abs(mdf - BLMIN_RATIO_DEFAULT) > 1e-9

    if not cf.is_global() and composition:
        comp_list = list(composition)
        test_composition = (
            comp_list
            if len(comp_list) == n_atoms
            else _cycle_composition_to_length(comp_list, n_atoms)
        )
        comp_sig = tuple(sorted(get_composition_counts(test_composition).items()))
        cache_key: tuple[Any, ...] = (n_atoms, cf_key, comp_sig)
    else:
        test_composition = ["Pt"] * n_atoms
        cache_key = (n_atoms, cf_key)

    if non_default_mdf:
        cache_key = (*cache_key, round(mdf, 6))

    def _probe() -> tuple[str, ...]:
        deterministic_rng = np.random.default_rng(n_atoms)
        valid_types: list[str] = []
        for template_type in sorted(_TEMPLATE_GENERATORS.keys()):
            gen_func: Callable[..., Atoms | None] = _TEMPLATE_GENERATORS[template_type]
            if gen_func is _DEFAULT_TEMPLATE_GENERATORS.get(template_type):
                if _is_exact_template_size(template_type, n_atoms):
                    valid_types.append(template_type)
                    continue
                if template_type in _EXACT_ONLY_TEMPLATES:
                    continue
            try:
                if non_default_mdf:
                    result: Atoms | None = gen_func(
                        test_composition,
                        n_atoms,
                        deterministic_rng,
                        connectivity_factor,
                        mdf,
                    )
                else:
                    result = gen_func(
                        test_composition,
                        n_atoms,
                        deterministic_rng,
                        connectivity_factor,
                    )
                if result is not None and len(result) == n_atoms:
                    valid_types.append(template_type)
            except (ValueError, TypeError, SCGOValidationError) as exc:
                logger.debug(
                    "Template type %s probe failed for n_atoms=%s "
                    "(connectivity_factor=%s): %s",
                    template_type,
                    n_atoms,
                    connectivity_factor,
                    exc,
                )
                continue
        return tuple(sorted(valid_types))

    computed: tuple[str, ...] = get_global_cache().get_or_compute(
        _VALID_TEMPLATE_TYPES_CACHE_NS,
        cache_key,
        _probe,
    )
    return list(computed)


def _select_adjustment_base_composition(
    target_symbols: list[str],
    base_n_atoms: int,
) -> list[str]:
    """Build an order-independent, hull-friendly base composition for adjustment.

    - Shrinking (``base_n_atoms > len(target_symbols)``): pad with the
      largest-radius element present (tie-break: highest count, then symbol) so
      ``_assign_balanced_composition_if_multi`` places surplus atoms on outer
      convex-hull vertices where ``remove_atoms_from_vertices`` can peel them.
    - Growing (``base_n_atoms < len(target_symbols)``): allocate counts
      proportionally via largest-remainder, breaking ties toward smaller-radius
      core elements so larger atoms are placed onto outer facets.
    """
    n_target = len(target_symbols)
    if base_n_atoms == n_target:
        return list(target_symbols)

    counts = Counter(target_symbols)
    if len(counts) <= 1:
        return [target_symbols[0]] * base_n_atoms

    if base_n_atoms > n_target:
        pad_el = max(
            counts,
            key=lambda el: (get_covalent_radius(el), counts[el], el),
        )
        return list(target_symbols) + [pad_el] * (base_n_atoms - n_target)

    # base_n_atoms < n_target: proportional Hamilton apportionment
    elements = sorted(counts.keys(), key=lambda el: (get_covalent_radius(el), el))
    raw = {el: (counts[el] * base_n_atoms) / n_target for el in elements}
    alloc = {el: int(raw[el]) for el in elements}
    rem = base_n_atoms - sum(alloc.values())
    order = sorted(
        elements,
        key=lambda el: (-(raw[el] - alloc[el]), get_covalent_radius(el), el),
    )
    for el in order:
        if rem <= 0:
            break
        if alloc[el] < counts[el]:
            alloc[el] += 1
            rem -= 1
    out: list[str] = []
    for el in elements:
        out.extend([el] * alloc[el])
    return out


def _generate_template_with_atom_adjustment(
    base_template_type: str,
    base_n_atoms: int,
    target_n_atoms: int,
    composition: list[str],
    rng: np.random.Generator,
    cell_side: float | None = None,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms | None:
    """Generate a template structure and adjust atom count to match target.

    Uses facet-based growth to add atoms, or convex-hull vertex removal to
    remove them. Shrinking is refused when it would drop half or more of the
    base atoms.

    Args:
        base_template_type: Template type to start from
        base_n_atoms: Number of atoms in the base template
        target_n_atoms: Target number of atoms
        composition: Target composition
        rng: Random number generator
        cell_side: Cell side length (defaults to VACUUM_DEFAULT * 2)
        placement_radius_scaling: Scaling for atom placement
        min_distance_factor: Factor for minimum distance checks
        connectivity_factor: Factor for connectivity threshold

    Returns:
        Atoms object with target composition, or None if generation fails

    Raises:
        SCGOValidationError: If ``composition`` is empty
    """
    if target_n_atoms <= 0:
        return None

    # Generate base template
    if not composition:
        raise SCGOValidationError(
            f"Cannot generate template with empty composition for {target_n_atoms} atoms"
        )
    target_symbols = _cycle_composition_to_length(composition, target_n_atoms)
    if cell_side is None:
        from .initializers import compute_cell_side

        cell_side = float(compute_cell_side(target_symbols))
    base_composition = _select_adjustment_base_composition(target_symbols, base_n_atoms)

    gen_func: Callable[..., Atoms | None] | None = _TEMPLATE_GENERATORS.get(
        base_template_type
    )
    if gen_func is None:
        logger.debug(
            "Template adjustment skipped: unknown base type %s",
            base_template_type,
        )
        return None

    base_cluster: Atoms | None = gen_func(
        base_composition,
        base_n_atoms,
        rng,
        connectivity_factor,
        min_distance_factor,
    )
    if base_cluster is None:
        logger.debug(
            "Template adjustment skipped: base generator returned None (%s, n=%d)",
            base_template_type,
            base_n_atoms,
        )
        return None

    _set_cubic_cell_and_center(base_cluster, cell_side)

    return _adjust_template_to_target(
        cluster=base_cluster,
        target_n_atoms=target_n_atoms,
        composition=target_symbols,
        rng=rng,
        template_name=base_template_type,
        connectivity_factor=connectivity_factor,
        min_distance_factor=min_distance_factor,
        cell_side=cell_side,
        placement_radius_scaling=placement_radius_scaling,
        allow_shrink_refusal=True,
        max_removal_attempts=min(3, base_n_atoms),
    )


def _validate_and_add_template(
    atoms: Atoms,
    results: list[Atoms],
    template_type: str,
    template_description: str,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    logger_instance: Any = None,
    composition: list[str] | None = None,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> bool:
    """Validate a template structure and add it to results if valid.

    This helper consolidates the common validation pattern used in template
    generation functions. It checks clashes, GA ``blmin``, connectivity, and
    optional ``target_point_group`` containment; for valid templates it
    reorders atoms to the target composition, tags the template type (and
    symmetry tags when requested), and appends the structure to ``results``.
    """
    if logger_instance is None:
        logger_instance = logger

    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    validated_atoms, is_valid, error_message = validate_cluster(
        atoms,
        composition=None,
        min_distance_factor=steric_floor,
        connectivity_factor=connectivity_factor,
        check_clashes=True,
        check_connectivity=None,
        sort_atoms=False,
        raise_on_failure=False,
        source="",
    )

    if not is_valid:
        logger_instance.debug(
            "Template validation failed for %s %s: %s",
            template_type,
            template_description,
            error_message or "unknown validation error",
        )
        return False

    if (
        blmin_ratio is not None
        and bool(np.any(validated_atoms.pbc))
        and not cluster_passes_ga_blmin(validated_atoms, blmin_ratio)
    ):
        logger_instance.debug(
            "Template GA blmin validation failed for %s %s (ratio=%s)",
            template_type,
            template_description,
            blmin_ratio,
        )
        return False

    if composition is not None:
        validated_atoms = reorder_cluster_to_composition(validated_atoms, composition)

    if target_point_group is not None:
        from scgo.symmetry.policy import resolve_active_point_group
        from scgo.symmetry.seed_symmetry import filter_template_for_point_group

        pg = resolve_active_point_group(target_point_group)
        if pg is not None:
            filtered = filter_template_for_point_group(
                validated_atoms, pg, tol=symmetry_tol
            )
            if filtered is None:
                logger_instance.debug(
                    "Template %s %s does not satisfy target_point_group=%s; discarding",
                    template_type,
                    template_description,
                    pg,
                )
                return False
            validated_atoms = filtered

    _set_template_info(validated_atoms, template_type)
    validated_atoms.info["scgo_validation_complete"] = True
    results.append(validated_atoms)
    return True


def generate_template_matches(
    composition: list[str],
    n_atoms: int,
    rng: np.random.Generator | None = None,
    cell_side: float | None = None,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    include_exact: bool = True,
    include_near: bool = True,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> list[Atoms]:
    """Generate template structures for the target size.

    Provides polyhedral and symmetry-assembled templates in a single interface.

    - **Polyhedra:** exact matches when ``n_atoms`` is a magic number; near
      matches by adjusting from the nearest magic number(s) only when
      ``n_atoms`` is within
      :data:`~scgo.initialization.initialization_config.MAGIC_NUMBER_TOLERANCE`
      of that magic number (disabled when a non-trivial ``target_point_group``
      is requested).
    - **Symmetry:** when ``include_exact`` is True, one Wyckoff-assembled seed
      per discovery point group (or specifically ``target_point_group`` when
      requested).
    """
    rng = ensure_rng_or_create(rng)
    results: list[Atoms] = []

    if not composition or n_atoms <= 0:
        return results

    target_symbols = (
        list(composition)
        if len(composition) == n_atoms
        else _cycle_composition_to_length(composition, n_atoms)
    )
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    pg: str | None = None
    if target_point_group is not None:
        from scgo.symmetry.policy import resolve_active_point_group

        pg = resolve_active_point_group(target_point_group)
    restrict_pg = pg is not None

    if include_exact:
        from .symmetry_templates import (
            generate_symmetry_template_for_group,
            generate_symmetry_template_matches,
        )

        if restrict_pg and pg is not None:
            sym_tpl = generate_symmetry_template_for_group(
                target_symbols,
                pg,
                cell_side=cell_side,
                min_distance_factor=steric_floor,
                connectivity_factor=connectivity_factor,
                blmin_ratio=blmin_ratio,
                symmetry_tol=symmetry_tol,
            )
            if sym_tpl is not None:
                _validate_and_add_template(
                    atoms=sym_tpl,
                    results=results,
                    template_type=str(
                        sym_tpl.info.get("template_type", f"symmetry:{pg}")
                    ),
                    template_description=f"for {n_atoms} atoms ({pg})",
                    min_distance_factor=steric_floor,
                    connectivity_factor=connectivity_factor,
                    composition=target_symbols,
                    blmin_ratio=blmin_ratio,
                    target_point_group=pg,
                    symmetry_tol=symmetry_tol,
                )
        else:
            results.extend(
                generate_symmetry_template_matches(
                    target_symbols,
                    cell_side=cell_side,
                    min_distance_factor=steric_floor,
                    connectivity_factor=connectivity_factor,
                    blmin_ratio=blmin_ratio,
                    symmetry_tol=symmetry_tol,
                )
            )

    nearest_magic: int | None = get_nearest_magic_number(n_atoms)
    if nearest_magic is None:
        return results

    is_exact_match: bool = nearest_magic == n_atoms
    has_singleton_alloy = len(set(target_symbols)) > 1 and (
        sum(1 for c in Counter(target_symbols).values() if c == 1) == 1
    )

    exact_failures = 0
    near_failures = 0
    _template_errors = (ValueError, SCGOValidationError)
    non_default_steric = abs(steric_floor - BLMIN_RATIO_DEFAULT) > 1e-9

    if include_exact and is_exact_match:
        if non_default_steric:
            valid_types = _find_valid_template_types(
                n_atoms,
                connectivity_factor,
                composition=target_symbols,
                min_distance_factor=steric_floor,
            )
        else:
            valid_types = _find_valid_template_types(
                n_atoms, connectivity_factor, composition=target_symbols
            )
        is_multi_element = len(set(target_symbols)) > 1
        homotop_modes = ("janus", "inverted", "random")
        for t_idx, template_type in enumerate(valid_types):
            try:
                atoms = _TEMPLATE_GENERATORS[template_type](
                    target_symbols,
                    n_atoms,
                    rng,
                    connectivity_factor,
                    steric_floor,
                )
                added = False
                if atoms is not None and len(atoms) == n_atoms:
                    added = _validate_and_add_template(
                        atoms=atoms,
                        results=results,
                        template_type=template_type,
                        template_description=f"for {n_atoms} atoms",
                        min_distance_factor=steric_floor,
                        connectivity_factor=connectivity_factor,
                        composition=target_symbols,
                        blmin_ratio=blmin_ratio,
                        target_point_group=pg if restrict_pg else None,
                        symmetry_tol=symmetry_tol,
                    )
                    # Add one validated alternative alloy homotop (Janus / inverted / random)
                    # alongside the default core-shell template so initial alloy pools span
                    # multiple chemical orderings.
                    if added and is_multi_element and not restrict_pg:
                        alt_mode = homotop_modes[t_idx % len(homotop_modes)]
                        alt_homotop = atoms.copy()
                        _assign_balanced_composition_if_multi(
                            alt_homotop,
                            target_symbols,
                            connectivity_factor,
                            steric_floor,
                            ordering_mode=alt_mode,
                            rng=rng,
                        )
                        _validate_and_add_template(
                            atoms=alt_homotop,
                            results=results,
                            template_type=template_type,
                            template_description=f"for {n_atoms} atoms ({alt_mode})",
                            min_distance_factor=steric_floor,
                            connectivity_factor=connectivity_factor,
                            composition=target_symbols,
                            blmin_ratio=blmin_ratio,
                        )
                # For centered polyhedra with a singleton impurity (e.g. Au1Pt12),
                # retry with center-singleton placement when target_pg rejected the
                # default surface placement.
                if (
                    not added
                    and restrict_pg
                    and has_singleton_alloy
                    and template_type in ("icosahedron", "cuboctahedron", "octahedron")
                ):
                    alt_atoms = _TEMPLATE_GENERATORS[template_type](
                        target_symbols,
                        n_atoms,
                        rng,
                        connectivity_factor,
                        steric_floor,
                        prefer_centered_singleton=True,
                    )
                    if alt_atoms is not None and len(alt_atoms) == n_atoms:
                        _validate_and_add_template(
                            atoms=alt_atoms,
                            results=results,
                            template_type=template_type,
                            template_description=f"for {n_atoms} atoms (centered)",
                            min_distance_factor=steric_floor,
                            connectivity_factor=connectivity_factor,
                            composition=target_symbols,
                            blmin_ratio=blmin_ratio,
                            target_point_group=pg,
                            symmetry_tol=symmetry_tol,
                        )
            except _template_errors as e:
                exact_failures += 1
                logger.debug(
                    "Template generation failed for %s (n_atoms=%s): %s: %s",
                    template_type,
                    n_atoms,
                    type(e).__name__,
                    e,
                )

    if (
        include_near
        and not restrict_pg
        and not is_exact_match
        and is_near_magic_number(n_atoms)
    ):
        for magic_base in _get_nearest_magic_numbers(n_atoms):
            if non_default_steric:
                valid_types = _find_valid_template_types(
                    magic_base,
                    connectivity_factor,
                    composition=target_symbols,
                    min_distance_factor=steric_floor,
                )
            else:
                valid_types = _find_valid_template_types(
                    magic_base, connectivity_factor, composition=target_symbols
                )
            for template_type in valid_types:
                try:
                    adjusted: Atoms | None = _generate_template_with_atom_adjustment(
                        base_template_type=template_type,
                        base_n_atoms=magic_base,
                        target_n_atoms=n_atoms,
                        composition=target_symbols,
                        rng=rng,
                        cell_side=cell_side,
                        placement_radius_scaling=placement_radius_scaling,
                        min_distance_factor=steric_floor,
                        connectivity_factor=connectivity_factor,
                    )
                    if adjusted is not None and len(adjusted) == n_atoms:
                        _validate_and_add_template(
                            atoms=adjusted,
                            results=results,
                            template_type=template_type,
                            template_description=f"({magic_base} -> {n_atoms})",
                            min_distance_factor=steric_floor,
                            connectivity_factor=connectivity_factor,
                            composition=target_symbols,
                            blmin_ratio=blmin_ratio,
                        )
                except _template_errors as e:
                    near_failures += 1
                    logger.debug(
                        "Template adjustment failed for %s (base=%s, target=%s): %s: %s",
                        template_type,
                        magic_base,
                        n_atoms,
                        type(e).__name__,
                        e,
                    )

    if exact_failures or near_failures:
        logger.debug(
            "Template phase failures for n_atoms=%s: exact=%d near=%d (kept %d)",
            n_atoms,
            exact_failures,
            near_failures,
            len(results),
        )

    return results
