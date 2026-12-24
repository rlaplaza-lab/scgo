"""Random spherical cluster generation and growth algorithms.

This module provides functions for generating initial atomic cluster structures
through random placement in spherical volumes and convex-hull-guided growth
strategies that operate on the current cluster geometry.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np
from ase import Atom, Atoms
from ase.data import atomic_masses, atomic_numbers
from scipy.spatial import KDTree

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.exceptions import SCGOValidationError
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_matrix,
    bond_thresholds_to_atom,
    effective_clash_factor,
    format_connectivity_factor,
    max_connectivity_scale,
    min_connectivity_scale,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import random_unit_vector
from scgo.utils.helpers import get_composition_counts
from scgo.utils.logging import get_logger
from scgo.utils.phase_logging import InitDiagnosticsCollector

from .atomic_radii import (
    cluster_passes_ga_blmin,
    covalent_radii_array,
    get_covalent_radius_by_z,
    resolve_steric_floor,
)
from .geometry_helpers import (
    _check_composition_feasibility,
    _clean_seed_atoms,
    _compute_composition_delta,
    _generate_batch_positions_on_convex_hull,
    _set_cubic_cell_and_center,
    _verify_exact_composition,
    compute_bond_distance_params,
    format_composition_counts_short,
    format_placement_error_message,
    get_covalent_radius,
    get_structure_diagnostics,
    is_cluster_connected,
    validate_cluster,
)
from .initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
    GROWTH_ORDER_STRATEGY_COUNT,
    KDTREE_THRESHOLD,
    MASS_FIRST_PLACEMENT_PROB,
    MAX_CONNECTIVITY_RETRIES,
    MAX_PLACEMENT_ATTEMPTS_PER_ATOM,
    MIN_DISTANCE_FACTOR_DEFAULT,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    SURFACE_ANCHOR_COORDINATION_FACTOR,
)

logger = get_logger(__name__)


def _connectivity_kdtree(positions: np.ndarray) -> KDTree | None:
    """Build a KDTree when ``len(positions) >= KDTREE_THRESHOLD``."""
    if len(positions) >= KDTREE_THRESHOLD:
        return KDTree(positions)
    return None


def _record_placement_failure(error_msg: str) -> None:
    """Store placement failure for batch summary (detail emitted at verbosity 2)."""
    compact = error_msg.splitlines()[0]
    InitDiagnosticsCollector.record_placement_failure(compact, error_msg)


# Growth order strategy implementations
def _group_atoms_by_element(atoms_to_add: list[str]) -> dict[str, list[str]]:
    """Group atoms by element symbol.

    Args:
        atoms_to_add: List of element symbols to group

    Returns:
        Dictionary mapping element symbol to list of occurrences
    """
    element_groups: dict[str, list[str]] = {}
    for atom in atoms_to_add:
        if atom not in element_groups:
            element_groups[atom] = []
        element_groups[atom].append(atom)
    return element_groups


def _growth_order_random(
    atoms_to_add: list[str], rng: np.random.Generator
) -> list[str]:
    """Strategy 0: Keep random order (already shuffled).

    Args:
        atoms_to_add: List of element symbols to add
        rng: Random number generator (unused, kept for API consistency)

    Returns:
        List of element symbols in original random order
    """
    return atoms_to_add


def _growth_order_by_element(
    atoms_to_add: list[str], rng: np.random.Generator
) -> list[str]:
    """Strategy 1: Group by element, add all of one element first.

    Args:
        atoms_to_add: List of element symbols to add
        rng: Random number generator for shuffling element order

    Returns:
        List of element symbols grouped by element type
    """
    element_groups = _group_atoms_by_element(atoms_to_add)
    element_order = list(element_groups.keys())
    rng.shuffle(element_order)
    return [atom for element in element_order for atom in element_groups[element]]


def _growth_order_alternating(
    atoms_to_add: list[str], rng: np.random.Generator
) -> list[str]:
    """Strategy 2: Interleave elements to promote mixing.

    Args:
        atoms_to_add: List of element symbols to add
        rng: Random number generator (unused, kept for API consistency)

    Returns:
        List of element symbols with interleaved element types
    """
    element_groups = _group_atoms_by_element(atoms_to_add)
    max_len = max(len(group) for group in element_groups.values())
    return [
        element_groups[element][i]
        for i in range(max_len)
        for element in element_groups
        if i < len(element_groups[element])
    ]


def _atomic_mass(symbol: str) -> float:
    return float(atomic_masses[atomic_numbers[symbol]])


def _growth_order_by_mass(
    atoms_to_add: list[str], rng: np.random.Generator
) -> list[str]:
    """Place heavier element groups first; shuffle within each element group.

    All randomness is drawn from ``rng`` so callers with paired generators
    get identical placement orders for the same seed.
    """
    element_groups = _group_atoms_by_element(atoms_to_add)
    if len(element_groups) <= 1:
        shuffled = list(atoms_to_add)
        rng.shuffle(shuffled)
        return shuffled

    mass_by_element = {element: _atomic_mass(element) for element in element_groups}
    mass_tiers = sorted(set(mass_by_element.values()), reverse=True)

    result: list[str] = []
    for mass in mass_tiers:
        tier_elements = [
            element for element in element_groups if mass_by_element[element] == mass
        ]
        rng.shuffle(tier_elements)
        for element in tier_elements:
            group = list(element_groups[element])
            rng.shuffle(group)
            result.extend(group)
    return result


def _sample_atoms_to_add_order(
    atoms_to_add: list[str],
    rng: np.random.Generator,
    *,
    base_composition: list[str] | None = None,
    target_composition: list[str] | None = None,
) -> list[str]:
    """Sample a placement order: mass-biased by default, exploratory otherwise.

    Consumes randomness only from ``rng``. Each call advances the generator
    state, so paired RNGs with the same seed yield identical orders.
    """
    if rng.random() < MASS_FIRST_PLACEMENT_PROB:
        return _growth_order_by_mass(atoms_to_add, rng)

    strategy = int(rng.integers(0, GROWTH_ORDER_STRATEGY_COUNT))
    return _apply_growth_order_strategy(
        atoms_to_add,
        strategy,
        rng,
        base_composition=base_composition,
        target_composition=target_composition,
    )


def _growth_order_by_size(
    atoms_to_add: list[str], rng: np.random.Generator
) -> list[str]:
    """Strategy 3: Sort by atomic size (covalent radius).

    Args:
        atoms_to_add: List of element symbols to add
        rng: Random number generator for selecting sort direction

    Returns:
        List of element symbols sorted by covalent radius
    """
    size_direction = rng.integers(0, 2)  # 0=larger first, 1=smaller first
    atoms_with_sizes = [(atom, get_covalent_radius(atom)) for atom in atoms_to_add]
    atoms_with_sizes.sort(key=lambda x: x[1], reverse=(size_direction == 0))
    return [atom for atom, _ in atoms_with_sizes]


def _growth_order_element_clustering(
    atoms_to_add: list[str], rng: np.random.Generator
) -> list[str]:
    """Strategy 4: Maximize or minimize element clustering.

    Args:
        atoms_to_add: List of element symbols to add
        rng: Random number generator for selecting clustering preference

    Returns:
        List of element symbols ordered to maximize or minimize clustering
    """
    element_counts = get_composition_counts(atoms_to_add)

    if len(element_counts) <= 1:
        # Single element - keep random order
        return atoms_to_add

    cluster_preference = rng.integers(0, 2)  # 0=maximize clustering, 1=minimize
    element_groups = _group_atoms_by_element(atoms_to_add)

    if cluster_preference == 0:
        # Maximize clustering: add all of one element, then all of next
        element_order = sorted(
            element_groups.keys(),
            key=lambda e: len(element_groups[e]),
            reverse=True,
        )
        return [atom for element in element_order for atom in element_groups[element]]

    # Minimize clustering: maximize interleaving
    max_len = max(len(group) for group in element_groups.values())
    result: list[str] = []
    for i in range(max_len):
        # Shuffle element order each iteration for more dispersion
        element_order = list(element_groups.keys())
        rng.shuffle(element_order)
        result.extend(
            element_groups[element][i]
            for element in element_order
            if i < len(element_groups[element])
        )
    return result


def _growth_order_by_composition_balance(
    atoms_to_add: list[str],
    base_composition: list[str],
    target_composition: list[str],
    rng: np.random.Generator,
) -> list[str]:
    """Strategy 5: Order growth to maintain target composition ratios.

    Calculates composition deficit for each element and prioritizes
    adding atoms that bring composition closer to target ratios.
    This helps maintain balanced composition throughout growth.

    Args:
        atoms_to_add: List of element symbols to add
        base_composition: Current composition of the seed/cluster
        target_composition: Target composition to achieve
        rng: Random number generator

    Returns:
        Reordered list of atoms to add, prioritizing elements with largest deficits
    """
    if not base_composition or not target_composition:
        # Fallback to random if compositions are missing
        return atoms_to_add

    base_counts = get_composition_counts(base_composition)
    target_counts = get_composition_counts(target_composition)

    # Calculate deficit for each element relative to current base composition
    deficits = {
        elem: target_counts.get(elem, 0) - base_counts.get(elem, 0)
        for elem in set(target_composition) | set(atoms_to_add)
    }

    atoms_with_deficit = [(atom, deficits.get(atom, 0)) for atom in atoms_to_add]
    atoms_with_deficit.sort(key=lambda x: x[1], reverse=True)

    # Group atoms by deficit and shuffle within each group for diversity
    deficit_groups = defaultdict(list)
    for atom, deficit in atoms_with_deficit:
        deficit_groups[deficit].append(atom)

    # Sort by deficit (descending) and shuffle within each group
    result = []
    for deficit in sorted(deficit_groups.keys(), reverse=True):
        group = deficit_groups[deficit]
        rng.shuffle(group)
        result.extend(group)

    return result


# Growth order strategy dispatch table
_GROWTH_ORDER_STRATEGIES: dict[int, Callable[..., list[str]]] = {
    0: _growth_order_random,
    1: _growth_order_by_element,
    2: _growth_order_alternating,
    3: _growth_order_by_size,
    4: _growth_order_element_clustering,
    5: _growth_order_by_composition_balance,
}


def _raise_if_connectivity_below_steric_floor(
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    steric_floor: float,
    symbols: list[str] | None = None,
) -> None:
    """Reject parameter combinations that cannot yield a connected, clash-free cluster."""
    cf = normalize_connectivity_factor(connectivity_factor)
    cf_min = min_connectivity_scale(cf, symbols)
    if cf_min + 1e-9 < steric_floor:
        raise SCGOValidationError(
            f"connectivity_factor ({format_connectivity_factor(cf)}) must be >= steric floor "
            f"({steric_floor}) when GA blmin enforcement is active: bonded pairs "
            f"need distance <= connectivity threshold and >= "
            f"steric_floor*(r_i+r_j). Increase connectivity_factor or pass "
            f"blmin_ratio=None to disable the GA steric floor."
        )


def _pack_spherical_soft_spheres(
    ordered_symbols: list[str],
    cell_side: float,
    rng: np.random.Generator,
    *,
    steric_floor: float,
    placement_radius_scaling: float,
    cf: NormalizedConnectivityFactor,
) -> Atoms | None:
    """Constructive spherical packing + vectorized soft-sphere & MST projection."""
    n = len(ordered_symbols)
    zs = [atomic_numbers[s] for s in ordered_symbols]
    radii = np.array([get_covalent_radius_by_z(z) for z in zs], dtype=float)
    clash_scale = effective_clash_factor(steric_floor)

    if n == 1:
        atoms = Atoms(ordered_symbols, positions=[[0.0, 0.0, 0.0]])
        _set_cubic_cell_and_center(atoms, cell_side)
        return atoms

    d_min = (radii[:, None] + radii[None, :]) * clash_scale
    d_bond = bond_threshold_matrix(radii, ordered_symbols, cf)
    np.fill_diagonal(d_min, 0.0)
    np.fill_diagonal(d_bond, np.inf)

    if n == 2:
        if d_min[0, 1] > d_bond[0, 1] + 1e-9:
            return None
        target = float(
            np.clip(
                (radii[0] + radii[1]) * placement_radius_scaling,
                d_min[0, 1],
                d_bond[0, 1],
            )
        )
        pos = np.vstack([np.zeros(3), random_unit_vector(rng) * target])
        atoms = Atoms(ordered_symbols, positions=pos)
        _set_cubic_cell_and_center(atoms, cell_side)
        return atoms

    # For >2 atoms, placement_radius_scaling bounds the target interatomic
    # spacing; if even a 20% slack stays below the steric clash floor, packing
    # cannot satisfy both the requested radius scale and non-clashing bounds.
    max_scale_reach = placement_radius_scaling * (1.0 + min(1.0, clash_scale))
    if max_scale_reach < clash_scale:
        return None

    # If connectivity equals steric floor within <2%, exact tree growth handles 1D chains better.
    if float(np.min(d_bond / np.maximum(d_min, 1e-9))) <= 1.02:
        return None

    r_rms = float(np.sqrt(np.mean(radii * radii)))
    scale_eff = min(
        float(placement_radius_scaling), max_connectivity_scale(cf, ordered_symbols)
    )
    sphere_r = max(
        r_rms * max(scale_eff, clash_scale) * ((n / 0.52) ** (1.0 / 3.0)), r_rms
    )

    dirs = rng.standard_normal((n, 3))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    dirs /= norms
    # Ordered radial shells preserve the caller's chosen element ordering (e.g. heavy core).
    u_rad = np.sort(rng.uniform(0.05, 1.0, size=n)) ** (1.0 / 3.0)
    pos = dirs * (sphere_r * u_rad[:, None])

    d_target = np.clip(
        (radii[:, None] + radii[None, :]) * scale_eff,
        d_min * 1.02,
        d_bond * 0.96,
    )
    from scipy.spatial.distance import pdist as _pdist

    from scgo.utils.geometry_math import dense_mst_from_condensed

    iu, ju = np.triu_indices(n, k=1)
    min_upper = d_min[iu, ju]
    d_bond_upper = d_bond[iu, ju]
    inv_bond_upper = 1.0 / d_bond_upper
    desired_floor = np.maximum(min_upper * 1.18, d_target[iu, ju] * 0.92)
    safe_min_upper = np.maximum(
        min_upper * 1.01,
        np.minimum(desired_floor, np.minimum(d_target[iu, ju], d_bond_upper * 0.94)),
    )

    for step_i in range(28):
        dist_upper = _pdist(pos)

        clash_mask = dist_upper < safe_min_upper
        bottleneck_w, mst_edges_w = dense_mst_from_condensed(
            dist_upper * inv_bond_upper, n
        )

        min_satisfied = (
            not np.any(clash_mask)
            if step_i < 22
            else not np.any(dist_upper < min_upper)
        )
        if min_satisfied and bottleneck_w <= 1.0:
            atoms = Atoms(ordered_symbols, positions=pos)
            _set_cubic_cell_and_center(atoms, cell_side)
            return atoms

        disp = np.zeros_like(pos)
        if np.any(clash_mask):
            ci = iu[clash_mask]
            cj = ju[clash_mask]
            vecs = pos[ci] - pos[cj]
            d_vals = dist_upper[clash_mask]
            u_vecs = np.zeros_like(vecs)
            nz = d_vals > 1e-12
            if np.any(nz):
                u_vecs[nz] = vecs[nz] / d_vals[nz, None]
            for idx_zero in np.flatnonzero(~nz):
                u_vecs[idx_zero] = random_unit_vector(rng)
            pushes = (0.52 * (safe_min_upper[clash_mask] - d_vals))[:, None] * u_vecs
            np.add.at(disp, ci, pushes)
            np.add.at(disp, cj, -pushes)

        for u_i, v_i, ratio_w in mst_edges_w:
            if ratio_w > 0.98:
                vec = pos[v_i] - pos[u_i]
                d_val = float(np.linalg.norm(vec))
                if d_val > 1e-12:
                    pull = 0.48 * (d_val - float(d_target[u_i, v_i])) * (vec / d_val)
                    disp[u_i] += pull
                    disp[v_i] -= pull

        pos += disp
        pos -= np.mean(pos, axis=0)

    return None


def _select_outward_surface_anchor_and_direction(
    current_positions: np.ndarray,
    current_radii: np.ndarray,
    rng: np.random.Generator,
) -> tuple[int, np.ndarray]:
    """Pick an under-coordinated surface atom and an outward-hemisphere unit ray."""
    n_curr = len(current_positions)
    if n_curr <= 1:
        return 0, random_unit_vector(rng)

    diff = current_positions[:, None, :] - current_positions[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    cutoff = (
        current_radii[:, None] + current_radii[None, :]
    ) * SURFACE_ANCHOR_COORDINATION_FACTOR
    adj = (dist <= cutoff) & (dist > 1e-12)
    coord_nums = np.sum(adj, axis=1)

    min_cn = int(np.min(coord_nums))
    surface_pool = np.flatnonzero(coord_nums <= min_cn + 2)
    if surface_pool.size == 0:
        surface_pool = np.arange(n_curr)
    anchor_idx = int(rng.choice(surface_pool))

    nbrs = np.flatnonzero(adj[anchor_idx])
    if nbrs.size == 0:
        com = np.mean(current_positions, axis=0)
        outward = current_positions[anchor_idx] - com
    else:
        nbr_vecs = current_positions[nbrs] - current_positions[anchor_idx]
        nbr_norms = np.maximum(np.linalg.norm(nbr_vecs, axis=1, keepdims=True), 1e-12)
        outward = -np.sum(nbr_vecs / nbr_norms, axis=0)

    out_norm = float(np.linalg.norm(outward))
    ray = random_unit_vector(rng)
    if out_norm > 1e-8:
        out_hat = outward / out_norm
        if float(np.dot(ray, out_hat)) < 0.0:
            ray = ray - 2.0 * float(np.dot(ray, out_hat)) * out_hat
        ray = 0.65 * ray + 0.35 * out_hat
        ray /= max(float(np.linalg.norm(ray)), 1e-12)
    return anchor_idx, ray


def _sample_connectivity_anchored_position(
    anchor_pos: np.ndarray,
    bond_distance: float,
    rng: np.random.Generator,
    direction: np.ndarray | None = None,
) -> np.ndarray:
    """Return a point at ``bond_distance`` from ``anchor_pos`` along ``direction``."""
    ray = random_unit_vector(rng) if direction is None else direction
    return anchor_pos + ray * bond_distance


def _apply_growth_order_strategy(
    atoms_to_add: list[str],
    strategy: int,
    rng: np.random.Generator,
    base_composition: list[str] | None = None,
    target_composition: list[str] | None = None,
) -> list[str]:
    """Apply a growth order strategy to atoms_to_add list.

    Args:
        atoms_to_add: List of element symbols to add
        strategy: Strategy index (0-5)
        rng: Random number generator
        base_composition: Current composition (required for strategy 5)
        target_composition: Target composition (required for strategy 5)

    Returns:
        Reordered list of atoms to add
    """
    strategy_func = _GROWTH_ORDER_STRATEGIES.get(strategy, _growth_order_random)

    # Strategy 5 requires base and target composition
    if strategy == 5:
        if base_composition is None or target_composition is None:
            # Fallback to random if compositions not provided
            return _growth_order_random(atoms_to_add, rng)
        return strategy_func(atoms_to_add, base_composition, target_composition, rng)

    # Other strategies only need atoms_to_add and rng
    return strategy_func(atoms_to_add, rng)


def random_spherical(
    composition: list[str],
    cell_side: float,
    rng: np.random.Generator,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = MIN_DISTANCE_FACTOR_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    max_connectivity_retries: int = MAX_CONNECTIVITY_RETRIES,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    *,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> Atoms:
    """Place atoms randomly within a compact sphere, ensuring minimum distances.

    Atoms are added iteratively (via convex-hull and surface-anchored growth,
    with a soft-sphere packing fallback) under covalent-radii-based clash
    checks and connectivity enforcement. Placement order is sampled on each
    retry attempt (mass-biased by default, exploratory otherwise); see
    :mod:`scgo.initialization.initialization_config`.

    When ``blmin_ratio`` is set (default: ``BLMIN_RATIO_DEFAULT``), placement
    and final validation enforce the same steric floor used by GA operators
    (``ratio_of_covalent_radii`` / ``build_blmin``). Pass ``blmin_ratio=None``
    to disable the GA floor and rely only on ``min_distance_factor``.

    Args:
        composition: List of element symbols for the atoms.
        cell_side: The side length of the cubic cell for the returned Atoms object.
        rng: Numpy ``Generator`` supplying all randomness for this call
            (placement order, coordinates, retries).
        placement_radius_scaling: A scaling factor used to determine the initial
            spherical volume for atom placement. Larger values result in a larger
            initial volume.
        min_distance_factor: Factor to scale the sum of covalent radii for
            minimum allowed distance between atoms. A value of 1.0 means no
            overlap, while < 1.0 allows some overlap.
        connectivity_factor: Factor to multiply sum of covalent radii for
            connectivity threshold.
        max_connectivity_retries: Maximum number of retries if placement or
            connectivity validation fails.
        blmin_ratio: GA-compatible steric floor (covalent-radius scale). ``None``
            disables the extra floor beyond ``min_distance_factor``.

    Returns:
        An :class:`ase.Atoms` instance with the randomly placed cluster. For an
        empty ``composition``, returns an empty ``Atoms`` object.

    Raises:
        SCGOValidationError: If the numeric parameters are invalid, if
            ``connectivity_factor`` is below the active steric floor, or if a
            connected, clash-free cluster could not be built within
            ``max_connectivity_retries`` attempts.

    """
    # Handle empty composition
    if not composition:
        return Atoms()

    if placement_radius_scaling <= 0:
        raise SCGOValidationError(
            f"placement_radius_scaling must be positive, got {placement_radius_scaling}"
        )

    if min_distance_factor < 0:
        raise SCGOValidationError(
            f"min_distance_factor must be non-negative, got {min_distance_factor}"
        )

    if cell_side <= 0:
        raise SCGOValidationError(f"cell_side must be positive, got {cell_side}")

    n_atoms = len(composition)

    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    _raise_if_connectivity_below_steric_floor(
        connectivity_factor, steric_floor, list(composition)
    )

    if target_point_group is not None:
        from scgo.symmetry.policy import resolve_active_point_group

        pg = resolve_active_point_group(target_point_group)
        if pg is not None:
            # Lazy: assembly → analyze imports composition while this package
            # ``__init__`` is still on the stack (surface.config → initialization).
            from scgo.symmetry.assembly import build_symmetric_cluster

            cf_sym = normalize_connectivity_factor(connectivity_factor)

            def _validate_sym(cand: Atoms) -> bool:
                _atoms, ok, _err = validate_cluster(
                    cand,
                    min_distance_factor=steric_floor,
                    connectivity_factor=cf_sym,
                    sort_atoms=False,
                    use_mic=False,
                )
                return bool(ok)

            result = build_symmetric_cluster(
                composition,
                pg,
                rng,
                cell_side=cell_side,
                tol=symmetry_tol,
                validate_fn=_validate_sym,
                clash_factor=steric_floor,
                connectivity_factor=cf_sym,
            )
            result.info["scgo_validation_complete"] = True
            return result

    cf_norm = normalize_connectivity_factor(connectivity_factor)

    for retry_attempt in range(max_connectivity_retries):
        ordered_symbols = _sample_atoms_to_add_order(list(composition), rng)
        final_atoms = _pack_spherical_soft_spheres(
            ordered_symbols,
            cell_side,
            rng,
            steric_floor=steric_floor,
            placement_radius_scaling=placement_radius_scaling,
            cf=cf_norm,
        )
        if final_atoms is None:
            new_atoms = Atoms()
            new_atoms.set_cell([cell_side, cell_side, cell_side])
            final_atoms = _add_atoms_to_cluster_iteratively(
                base_atoms=new_atoms,
                atoms_to_add=ordered_symbols,
                min_distance_factor=steric_floor,
                placement_radius_scaling=placement_radius_scaling,
                rng=rng,
                connectivity_factor=cf_norm,
                steric_floor=steric_floor,
            )

        if final_atoms is None:
            if retry_attempt == max_connectivity_retries - 1:
                error_msg = format_placement_error_message(
                    context=f"place all {n_atoms} atoms after {max_connectivity_retries} attempts",
                    composition=composition,
                    n_atoms=n_atoms,
                    placement_radius_scaling=placement_radius_scaling,
                    min_distance_factor=min_distance_factor,
                    connectivity_factor=connectivity_factor,
                    cell_side=cell_side,
                    additional_info=(
                        f"cell may be too small (cell_side={cell_side:.2f} Å for {n_atoms} atoms); "
                        "placement volume or distance/connectivity constraints may be too strict"
                    ),
                )
                raise SCGOValidationError(error_msg)
            continue  # Try again with different random placement

        final_atoms.set_cell([cell_side, cell_side, cell_side])
        if len(final_atoms) > 0:
            final_atoms.translate(
                np.full(3, 0.5 * float(cell_side), dtype=float)
                - final_atoms.get_center_of_mass()
            )

        validated_atoms, is_valid, _ = validate_cluster(
            final_atoms,
            composition=composition,
            min_distance_factor=steric_floor,
            connectivity_factor=connectivity_factor,
            sort_atoms=True,
            raise_on_failure=(retry_attempt == max_connectivity_retries - 1),
            source="random_spherical",
        )
        if not is_valid:
            continue

        if (
            blmin_ratio is not None
            and bool(np.any(validated_atoms.pbc))
            and not cluster_passes_ga_blmin(validated_atoms, blmin_ratio)
        ):
            if retry_attempt == max_connectivity_retries - 1:
                raise SCGOValidationError(
                    f"[random_spherical] Cluster failed GA blmin validation at "
                    f"ratio={blmin_ratio} after {max_connectivity_retries} attempts."
                )
            continue

        validated_atoms.info["scgo_validation_complete"] = True
        return validated_atoms

    # Should never reach here; raise to indicate placement failure
    raise SCGOValidationError(
        "Failed to place atoms into a connected cluster within allowed attempts"
    )


def grow_from_seed(
    seed_atoms: Atoms,
    target_composition: list[str],
    placement_radius_scaling: float,
    cell_side: float,
    rng: np.random.Generator,
    min_distance_factor: float = MIN_DISTANCE_FACTOR_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    *,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
) -> Atoms | None:
    """Try to grow a smaller candidate :class:`ase.Atoms` to the target composition.

    Growth is performed by repeatedly adding atoms to the existing seed using
    convex-hull-based placement (via ``_add_atoms_to_cluster_iteratively``),
    with covalent-radii-based clash checks and connectivity enforcement. When
    ``target_point_group`` is set (and non-``C1``), switches to symmetry-preserving
    Wyckoff orbit growth / coset replication (discarding incompatible seeds).

    Args:
        seed_atoms: The seed :class:`ase.Atoms` object to grow from.
        target_composition: The target composition as a list of element symbols.
        placement_radius_scaling: A scaling factor to determine the placement shell
            radius.
        cell_side: The side length of the cubic cell for the new :class:`ase.Atoms`
            object.
        rng: Numpy ``Generator`` supplying all randomness for this call.
        min_distance_factor: Factor to scale covalent radii for minimum distance
            checks.
        connectivity_factor: Factor to multiply sum of covalent radii for
            connectivity threshold.
        blmin_ratio: GA-compatible steric floor (covalent-radius scale) enforced
            during placement and on the grown cluster. ``None`` disables it.
        target_point_group: Optional Schönflies target point group.
        symmetry_tol: Point-group tolerance (Å).
        symmetry_rmsd_max: Max RMSD (Å) allowed when snapping slightly broken seeds.

    Returns:
        A new :class:`ase.Atoms` object of the target composition on success,
        or ``None`` on failure (infeasible composition, incompatible symmetry,
        failed placement, or failed clash/connectivity/blmin validation). When
        the seed already matches the target composition, the seed is returned
        re-celled and centered.

    Raises:
        SCGOValidationError: If growth completed but produced a composition
            other than ``target_composition``.

    """
    if target_point_group is not None:
        from scgo.symmetry.policy import resolve_active_point_group

        pg = resolve_active_point_group(target_point_group)
        if pg is not None:
            if not target_composition:
                out_empty = seed_atoms.copy()
                _set_cubic_cell_and_center(out_empty, cell_side)
                return out_empty
            from scgo.symmetry.seed_symmetry import (
                grow_or_combine_seeds_symmetric,
                rescue_exact_seed_for_point_group,
            )

            if get_composition_counts(
                seed_atoms.get_chemical_symbols()
            ) == get_composition_counts(target_composition):
                return rescue_exact_seed_for_point_group(
                    seed_atoms,
                    pg,
                    composition=target_composition,
                    cell_side=cell_side,
                    tol=symmetry_tol,
                    rmsd_max=symmetry_rmsd_max,
                    min_distance_factor=min_distance_factor,
                    connectivity_factor=connectivity_factor,
                    blmin_ratio=blmin_ratio,
                )
            return grow_or_combine_seeds_symmetric(
                [seed_atoms],
                target_composition,
                pg,
                cell_side,
                rng,
                tol=symmetry_tol,
                rmsd_max=symmetry_rmsd_max,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                blmin_ratio=blmin_ratio,
                allow_growth=True,
            )

    base_atoms = _clean_seed_atoms(seed_atoms, preserve_provenance=False)
    base_composition = base_atoms.get_chemical_symbols()

    # Handle empty target composition - return seed with proper cell/centering
    if not target_composition:
        _set_cubic_cell_and_center(base_atoms, cell_side)
        return base_atoms

    # Check composition feasibility before attempting growth
    is_feasible, error_message = _check_composition_feasibility(
        base_composition, target_composition, operation="grow"
    )
    if not is_feasible:
        logger.warning(
            "Composition growth not feasible: %s. Base: %s, Target: %s",
            error_message,
            base_composition,
            target_composition,
        )
        return None

    base_counts = get_composition_counts(base_composition)
    target_counts = get_composition_counts(target_composition)

    atoms_to_add, _ = _compute_composition_delta(base_counts, target_counts)
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)

    if not atoms_to_add:
        final_atoms: Atoms | None = base_atoms
    else:
        atoms_to_add = _sample_atoms_to_add_order(
            atoms_to_add,
            rng,
            base_composition=base_composition,
            target_composition=target_composition,
        )
        final_atoms = _add_atoms_to_cluster_iteratively(
            base_atoms=base_atoms,
            atoms_to_add=atoms_to_add,
            min_distance_factor=steric_floor,
            placement_radius_scaling=placement_radius_scaling,
            rng=rng,
            connectivity_factor=connectivity_factor,
            steric_floor=steric_floor,
        )

    if final_atoms:
        _set_cubic_cell_and_center(final_atoms, cell_side)

        # Verify exact composition match after growth
        if not _verify_exact_composition(final_atoms, target_composition):
            expected_counts = get_composition_counts(target_composition)
            actual_counts = get_composition_counts(final_atoms.get_chemical_symbols())
            raise SCGOValidationError(
                f"Growth operation produced incorrect composition. "
                f"Expected {target_composition} (counts: {expected_counts}), "
                f"got {final_atoms.get_chemical_symbols()} (counts: {actual_counts})"
            )

        validated_atoms, is_valid, _ = validate_cluster(
            final_atoms,
            composition=target_composition,
            min_distance_factor=steric_floor,
            connectivity_factor=connectivity_factor,
            sort_atoms=True,
            raise_on_failure=False,
            source="grow_from_seed",
        )
        if not is_valid:
            return None
        if (
            blmin_ratio is not None
            and bool(np.any(validated_atoms.pbc))
            and not cluster_passes_ga_blmin(validated_atoms, blmin_ratio)
        ):
            return None

        validated_atoms.info["scgo_validation_complete"] = True
        return validated_atoms

    # If growth could not complete above, explicitly signal failure
    return None


def _add_atoms_to_cluster_iteratively(
    base_atoms: Atoms,
    atoms_to_add: list[str],
    min_distance_factor: float,
    placement_radius_scaling: float,
    rng: np.random.Generator,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    *,
    steric_floor: float | None = None,
) -> Atoms | None:
    """Iteratively adds atoms to a base Atoms object within a spherical volume.

    This function places new atoms in batches when the current cluster already
    has >=4 atoms and connectivity is not as tight as the steric floor, using
    convex hull facets to place multiple atoms per hull computation. For
    smaller clusters, tight connectivity, or when batch generation yields no
    candidates, it falls back to single-atom placement. The placement volume
    is dynamically adjusted. Connectivity is checked during growth to ensure
    the cluster remains connected.

    Args:
        base_atoms: The starting Atoms object to add atoms to
        atoms_to_add: List of element symbols to add.
        min_distance_factor: Factor for minimum distance validation.
        placement_radius_scaling: Scaling for placement radius.
        rng: Random number generator.
        connectivity_factor: Factor for connectivity threshold.
        steric_floor: Optional covalent-radius steric floor enforced during
            placement (e.g. the GA ``blmin`` ratio).

    Returns:
        A new Atoms object with all atoms added, or None if addition failed
    """
    if not atoms_to_add:
        return base_atoms.copy()

    atoms_to_add = list(atoms_to_add)
    new_atoms = base_atoms.copy()
    cf = normalize_connectivity_factor(connectivity_factor)
    cf_scale = max_connectivity_scale(cf)
    connectivity_factor = cf  # normalized for validation callers

    radii_to_add = {s: get_covalent_radius(s) for s in set(atoms_to_add)}

    # Determine if we're creating a 2-atom cluster
    total_atoms = len(base_atoms) + len(atoms_to_add)
    is_two_atom_cluster = total_atoms == 2
    steric_reference = steric_floor if steric_floor is not None else min_distance_factor
    if not is_two_atom_cluster and total_atoms > 2:
        clash_ref = effective_clash_factor(steric_reference)
        if placement_radius_scaling * (1.0 + min(1.0, clash_ref)) < clash_ref:
            return None

    # Handle first atom placement (always at origin)
    if not new_atoms:
        first_symbol = atoms_to_add.pop(0)
        new_atoms.append(Atom(first_symbol, np.array([0.0, 0.0, 0.0])))

    # Use batch placement for clusters with ≥4 atoms unless connectivity is as
    # tight as the steric floor (bond length fixed at blmin); then anchor-based
    # single-atom growth is more reliable than convex-hull batch placement.
    max_attempts_per_atom = MAX_PLACEMENT_ATTEMPTS_PER_ATOM
    steric_reference = steric_floor if steric_floor is not None else min_distance_factor
    tight_connectivity = cf_scale <= steric_reference * (1.0 + 1e-6)

    if len(new_atoms) < 4 or tight_connectivity:
        return _add_atoms_single_mode(
            new_atoms,
            atoms_to_add,
            radii_to_add,
            min_distance_factor,
            placement_radius_scaling,
            rng,
            connectivity_factor,
            is_two_atom_cluster,
            max_attempts_per_atom,
            base_atoms,
            steric_floor=steric_floor,
        )

    # Batch placement mode for clusters with ≥4 atoms
    return _add_atoms_batch_mode(
        new_atoms,
        atoms_to_add,
        radii_to_add,
        min_distance_factor,
        placement_radius_scaling,
        rng,
        connectivity_factor,
        max_attempts_per_atom,
        base_atoms,
        steric_floor=steric_floor,
    )


def _passes_existing_distance_gates(
    candidate_pos: np.ndarray,
    current_positions: np.ndarray,
    min_allowed_dists: np.ndarray,
    max_connectivity_dists: np.ndarray,
    max_conn_r: float,
    tree: KDTree | None,
) -> bool:
    """Return True when ``candidate_pos`` avoids clashes and bonds to existing atoms."""
    if tree is not None:
        query_r = max(float(np.max(min_allowed_dists)), max_conn_r)
        neighbor_idx = np.asarray(
            tree.query_ball_point(candidate_pos, query_r), dtype=int
        )
        if neighbor_idx.size == 0:
            return False
        dists = np.linalg.norm(current_positions[neighbor_idx] - candidate_pos, axis=1)
        if np.any(dists < min_allowed_dists[neighbor_idx]):
            return False
        return bool(np.any(dists <= max_connectivity_dists[neighbor_idx]))

    dists = np.linalg.norm(current_positions - candidate_pos, axis=1)
    if np.any(dists < min_allowed_dists):
        return False
    return bool(np.any(dists <= max_connectivity_dists))


def _add_atoms_single_mode(
    new_atoms: Atoms,
    atoms_to_add: list[str],
    radii_to_add: dict[str, float],
    min_distance_factor: float,
    placement_radius_scaling: float,
    rng: np.random.Generator,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    is_two_atom_cluster: bool,
    max_attempts_per_atom: int,
    base_atoms: Atoms,
    *,
    steric_floor: float | None = None,
) -> Atoms | None:
    """Single-atom placement mode.

    Used for clusters with <4 atoms, when connectivity is as tight as the
    steric floor, and as the fallback when batch placement finds no candidates.
    """
    cf = normalize_connectivity_factor(connectivity_factor)
    connectivity_factor = cf
    for atom_idx, atom_symbol in enumerate(atoms_to_add):
        atom_radius = radii_to_add[atom_symbol]
        new_pos = None

        # Cache geometry across failed attempts; rebuild only after a successful append.
        n_current = len(new_atoms)
        current_positions = new_atoms.get_positions()
        current_symbols = new_atoms.get_chemical_symbols()
        current_radii = (
            covalent_radii_array(current_symbols)
            if n_current > 0
            else np.empty(0, dtype=float)
        )
        mean_existing_radius = (
            float(np.mean(current_radii)) if n_current > 0 else atom_radius
        )
        if n_current > 0:
            max_connectivity_dists = bond_thresholds_to_atom(
                current_radii,
                current_symbols,
                atom_radius,
                atom_symbol,
                cf,
            )
            max_conn_r = float(np.max(max_connectivity_dists))
        else:
            max_connectivity_dists = np.empty(0, dtype=float)
            max_conn_r = 0.0

        tree = _connectivity_kdtree(current_positions)

        effective_min_distance = (
            steric_floor if steric_floor is not None else min_distance_factor
        )
        clash_scale = effective_clash_factor(effective_min_distance)

        for _ in range(max_attempts_per_atom):
            if n_current > 0:
                if is_two_atom_cluster and n_current == 1:
                    existing_radius = float(current_radii[0])
                    bond_distance, _, _ = compute_bond_distance_params(
                        existing_radius,
                        atom_radius,
                        connectivity_factor,
                        min_distance_factor,
                        placement_radius_scaling,
                        effective_min_distance=effective_min_distance,
                        existing_symbol=current_symbols[0],
                        new_symbol=atom_symbol,
                    )
                    anchor_pos = current_positions[0]
                    candidate_pos = _sample_connectivity_anchored_position(
                        anchor_pos, bond_distance, rng
                    )
                else:
                    bond_distance, min_dist, max_connectivity_dist = (
                        compute_bond_distance_params(
                            mean_existing_radius,
                            atom_radius,
                            connectivity_factor,
                            min_distance_factor,
                            placement_radius_scaling,
                            effective_min_distance=effective_min_distance,
                        )
                    )

                    if n_current >= 4:
                        candidates = _generate_batch_positions_on_convex_hull(
                            new_atoms,
                            n_candidates=1,
                            bond_distance=bond_distance,
                            rng=rng,
                            min_connectivity_dist=min_dist,
                            max_connectivity_dist=max_connectivity_dist,
                            use_all_facets=False,
                            min_distance_factor=effective_min_distance,
                            new_atom_symbol=atom_symbol,
                            connectivity_factor=connectivity_factor,
                        )
                    else:
                        candidates = []
                    if not candidates:
                        anchor_idx, out_ray = (
                            _select_outward_surface_anchor_and_direction(
                                current_positions, current_radii, rng
                            )
                        )
                        anchor_pos = current_positions[anchor_idx]
                        anchor_radius = float(current_radii[anchor_idx])
                        anchor_bond_distance, _, _ = compute_bond_distance_params(
                            anchor_radius,
                            atom_radius,
                            connectivity_factor,
                            min_distance_factor,
                            placement_radius_scaling,
                            effective_min_distance=effective_min_distance,
                            existing_symbol=current_symbols[anchor_idx],
                            new_symbol=atom_symbol,
                        )
                        candidate_pos = _sample_connectivity_anchored_position(
                            anchor_pos, anchor_bond_distance, rng, direction=out_ray
                        )
                    else:
                        candidate_pos = candidates[0]

                min_allowed_dists = (current_radii + atom_radius) * clash_scale
                if not _passes_existing_distance_gates(
                    candidate_pos,
                    current_positions,
                    min_allowed_dists,
                    max_connectivity_dists,
                    max_conn_r,
                    tree,
                ):
                    continue
            else:
                candidate_pos = np.array([0.0, 0.0, 0.0])

            new_pos = candidate_pos
            break

        if new_pos is None:
            current_count = len(new_atoms)
            total_target = len(base_atoms) + len(atoms_to_add)
            reason = f"{max_attempts_per_atom} attempts"

            # Get current composition state
            remaining_atoms = atoms_to_add[atom_idx:]
            remaining_counts = get_composition_counts(remaining_atoms)

            diagnostics = get_structure_diagnostics(
                new_atoms, min_distance_factor, connectivity_factor, use_mic=False
            )

            additional_info = (
                f"atom: {atom_symbol} ({current_count + 1}/{total_target}); "
                f"remaining: {format_composition_counts_short(remaining_counts)}; "
                f"after {reason}"
            )

            error_msg = format_placement_error_message(
                context=f"place atom {atom_symbol} ({current_count}/{total_target} placed)",
                composition=None,
                n_atoms=None,
                placement_radius_scaling=placement_radius_scaling,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                diagnostics=diagnostics,
                additional_info=additional_info,
            )
            _record_placement_failure(error_msg)
            return None

        new_atoms.append(Atom(atom_symbol, new_pos))

        # Double-check whole-cluster connectivity for non-global specs (e.g., if
        # the seed itself was not previously checked under pair overrides).
        if (
            len(new_atoms) >= 2
            and not cf.is_global()
            and not is_cluster_connected(new_atoms, connectivity_factor, use_mic=False)
        ):
            diagnostics = get_structure_diagnostics(
                new_atoms, min_distance_factor, connectivity_factor, use_mic=False
            )
            remaining_atoms = atoms_to_add[atom_idx + 1 :]
            remaining_counts = (
                get_composition_counts(remaining_atoms)
                if remaining_atoms
                else Counter()
            )

            additional_info = (
                f"disconnected after placing {atom_symbol} "
                f"({len(new_atoms)}/{len(base_atoms) + len(atoms_to_add)} placed); "
                f"remaining: {format_composition_counts_short(remaining_counts)}; "
                f"{diagnostics.disconnection_message}; "
                f"suggested connectivity_factor→{diagnostics.suggested_connectivity_factor:.2f}"
            )

            error_msg = format_placement_error_message(
                context=(
                    f"maintain connectivity after placing {atom_symbol} "
                    f"({len(new_atoms)}/{len(base_atoms) + len(atoms_to_add)} placed)"
                ),
                composition=None,
                n_atoms=None,
                placement_radius_scaling=placement_radius_scaling,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                diagnostics=diagnostics,
                additional_info=additional_info,
            )
            _record_placement_failure(error_msg)
            return None

    return new_atoms


def _add_atoms_batch_mode(
    new_atoms: Atoms,
    atoms_to_add: list[str],
    radii_to_add: dict[str, float],
    min_distance_factor: float,
    placement_radius_scaling: float,
    rng: np.random.Generator,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    max_attempts_per_atom: int,
    base_atoms: Atoms,
    *,
    steric_floor: float | None = None,
) -> Atoms | None:
    """Batch placement mode for clusters with ≥4 atoms."""
    cf = normalize_connectivity_factor(connectivity_factor)
    connectivity_factor = cf
    total_target = len(base_atoms) + len(atoms_to_add)
    batch_attempt = 0
    consecutive_empty_batches = 0
    max_batch_attempts = max_attempts_per_atom  # Limit total batch attempts

    while atoms_to_add:
        batch_attempt += 1
        if batch_attempt > max_batch_attempts:
            current_count = len(new_atoms)
            remaining_counts = get_composition_counts(atoms_to_add)

            diagnostics = get_structure_diagnostics(
                new_atoms, min_distance_factor, connectivity_factor, use_mic=False
            )

            additional_info = (
                f"remaining: {format_composition_counts_short(remaining_counts)}"
            )

            error_msg = format_placement_error_message(
                context=(
                    f"complete batch placement "
                    f"({current_count}/{total_target} placed, "
                    f"{len(atoms_to_add)} remaining, {max_batch_attempts} attempts)"
                ),
                composition=None,
                n_atoms=None,
                placement_radius_scaling=placement_radius_scaling,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                diagnostics=diagnostics,
                additional_info=additional_info,
            )
            _record_placement_failure(error_msg)
            return None

        effective_min_distance = (
            steric_floor if steric_floor is not None else min_distance_factor
        )
        effective_scaling = max(placement_radius_scaling, effective_min_distance)

        current_positions = new_atoms.get_positions()
        current_symbols = new_atoms.get_chemical_symbols()

        # Calculate placement parameters using the actual next atom species so
        # multi-element seeds with radius disparity (e.g. Pt-H, Pt-O) trilaterate
        # facets at species-appropriate bond lengths instead of max_existing_radius.
        current_radii = covalent_radii_array(current_symbols)
        mean_existing_radius = float(
            np.mean(current_radii) if len(current_radii) > 0 else 0.0
        )
        lead_symbol = atoms_to_add[0]
        lead_radius = radii_to_add[lead_symbol]

        bond_distance, min_dist, max_connectivity_dist = compute_bond_distance_params(
            mean_existing_radius,
            lead_radius,
            connectivity_factor,
            min_distance_factor,
            placement_radius_scaling,
            effective_min_distance=effective_min_distance,
            effective_scaling=effective_scaling,
        )

        # Generate batch of candidate positions with per-vertex species radii
        batch_size = min(len(atoms_to_add), 100)  # Limit batch size for efficiency
        candidates = _generate_batch_positions_on_convex_hull(
            new_atoms,
            batch_size,
            bond_distance,
            rng,
            min_connectivity_dist=min_dist,
            max_connectivity_dist=max_connectivity_dist,
            min_distance_factor=effective_min_distance,
            new_atom_symbol=lead_symbol,
            connectivity_factor=connectivity_factor,
        )

        if not candidates:
            # Fall back to single-atom mode if batch generation fails
            return _add_atoms_single_mode(
                new_atoms,
                atoms_to_add,
                radii_to_add,
                min_distance_factor,
                placement_radius_scaling,
                rng,
                connectivity_factor,
                False,
                max_attempts_per_atom,
                base_atoms,
                steric_floor=steric_floor,
            )

        # Validate and greedily place candidates
        atoms_to_place = atoms_to_add[: len(candidates)]
        valid_placements: list[tuple[str, np.ndarray]] = []
        clash_scale = effective_clash_factor(effective_min_distance)

        conn_by_symbol: dict[str, tuple[np.ndarray, float]] = {}
        if len(current_positions) > 0:
            for sym in set(atoms_to_place):
                r_sym = radii_to_add[sym]
                thresholds = bond_thresholds_to_atom(
                    current_radii, current_symbols, r_sym, sym, cf
                )
                conn_by_symbol[sym] = (thresholds, float(np.max(thresholds)))

        tree = _connectivity_kdtree(current_positions)

        accepted_positions = np.empty((len(atoms_to_place), 3), dtype=float)
        accepted_radii = np.empty(len(atoms_to_place), dtype=float)
        n_accepted = 0

        for atom_symbol, candidate_pos in zip(atoms_to_place, candidates, strict=True):
            atom_radius = radii_to_add[atom_symbol]

            # Check distance to existing atoms
            if len(current_positions) > 0:
                min_allowed_dists = (current_radii + atom_radius) * clash_scale
                max_connectivity_dists, max_conn_r = conn_by_symbol[atom_symbol]
                if not _passes_existing_distance_gates(
                    candidate_pos,
                    current_positions,
                    min_allowed_dists,
                    max_connectivity_dists,
                    max_conn_r,
                    tree,
                ):
                    continue

            # Greedily check clashes against already-accepted candidates in this batch
            if n_accepted > 0:
                dists_to_accepted = np.linalg.norm(
                    accepted_positions[:n_accepted] - candidate_pos, axis=1
                )
                min_accepted = (accepted_radii[:n_accepted] + atom_radius) * clash_scale
                if np.any(dists_to_accepted < min_accepted):
                    continue

            accepted_positions[n_accepted] = candidate_pos
            accepted_radii[n_accepted] = atom_radius
            n_accepted += 1
            valid_placements.append((atom_symbol, candidate_pos))

        # Place all valid candidates
        if not valid_placements:
            consecutive_empty_batches += 1
            if consecutive_empty_batches >= 3:
                return _add_atoms_single_mode(
                    new_atoms,
                    atoms_to_add,
                    radii_to_add,
                    min_distance_factor,
                    placement_radius_scaling,
                    rng,
                    connectivity_factor,
                    False,
                    max_attempts_per_atom,
                    base_atoms,
                    steric_floor=steric_floor,
                )
            continue
        consecutive_empty_batches = 0

        # Remove placed atoms from atoms_to_add (one per placement, not all of each symbol)
        placed_counts = get_composition_counts([sym for sym, _ in valid_placements])
        remaining = []
        for atom in atoms_to_add:
            if placed_counts.get(atom, 0) > 0:
                placed_counts[atom] -= 1
            else:
                remaining.append(atom)
        atoms_to_add = remaining

        for atom_symbol, pos in valid_placements:
            new_atoms.append(Atom(atom_symbol, pos))

        if (
            len(new_atoms) >= 2
            and not cf.is_global()
            and not is_cluster_connected(new_atoms, connectivity_factor, use_mic=False)
        ):
            diagnostics = get_structure_diagnostics(
                new_atoms, min_distance_factor, connectivity_factor, use_mic=False
            )
            remaining_counts = get_composition_counts(atoms_to_add)

            additional_info = (
                f"remaining: {format_composition_counts_short(remaining_counts)}; "
                f"{diagnostics.disconnection_message}; "
                f"suggested connectivity_factor→{diagnostics.suggested_connectivity_factor:.2f}"
            )

            error_msg = format_placement_error_message(
                context=(
                    f"maintain connectivity after batch placement "
                    f"({len(new_atoms)}/{total_target} placed)"
                ),
                composition=None,
                n_atoms=None,
                placement_radius_scaling=placement_radius_scaling,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                diagnostics=diagnostics,
                additional_info=additional_info,
            )
            _record_placement_failure(error_msg)
            return None

        # Reset batch attempt counter on successful placement
        batch_attempt = 0

    return new_atoms
