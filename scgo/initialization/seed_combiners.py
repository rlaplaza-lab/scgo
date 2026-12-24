"""Seed combination and growth strategies for cluster generation."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from scipy.spatial.distance import cdist

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    effective_clash_factor,
    format_connectivity_factor,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import (
    random_rotation_matrix,
    random_unit_vector,
    rotate_positions_about_point,
)
from scgo.utils.logging import get_logger

from .atomic_radii import (
    cluster_passes_ga_blmin,
    covalent_radii_array,
    resolve_steric_floor,
)
from .geometry_helpers import (
    _check_composition_feasibility,
    _clean_seed_atoms,
    _set_cubic_cell_and_center,
    get_largest_facets,
    is_cluster_connected,
    validate_cluster,
)
from .initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    SEED_CLASH_FACTOR,
)
from .random_spherical import grow_from_seed

logger = get_logger(__name__)


def _apply_random_rotation(atoms: Atoms, rng: np.random.Generator) -> Atoms:
    """Apply a random rotation to atoms around their center of mass.

    Args:
        atoms: The Atoms object to rotate
        rng: Random number generator for reproducible randomness

    Returns:
        New Atoms object with rotated positions
    """
    rotated_atoms = atoms.copy()
    rotated_atoms.center()
    center = rotated_atoms.get_center_of_mass()
    R = random_rotation_matrix(rng)
    rotated_atoms.set_positions(
        rotate_positions_about_point(rotated_atoms.get_positions(), center, R)
    )
    return rotated_atoms


def _is_valid_placement(
    seed_to_add: Atoms,
    combined_atoms: Atoms,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    min_distance_factor: float = SEED_CLASH_FACTOR,
) -> bool:
    """Check if a seed placement is valid (no clashes and maintains connectivity)."""
    seed_positions = seed_to_add.get_positions()
    existing_positions = combined_atoms.get_positions()
    existing_symbols = combined_atoms.get_chemical_symbols()
    seed_symbols = seed_to_add.get_chemical_symbols()

    if len(seed_positions) and len(existing_positions):
        distances = cdist(seed_positions, existing_positions)
        r_seed = covalent_radii_array(seed_symbols)
        r_exist = covalent_radii_array(existing_symbols)
        clash_factor = effective_clash_factor(min_distance_factor)
        min_allowed = (r_seed[:, None] + r_exist[None, :]) * clash_factor
        if np.any(distances < min_allowed):
            return False

    temp_combined = combined_atoms.copy()
    temp_combined.extend(seed_to_add)
    return is_cluster_connected(temp_combined, connectivity_factor, use_mic=False)


def _ray_cast_dock_seed(
    seed_to_add: Atoms,
    combined_atoms: Atoms,
    anchor_point: np.ndarray,
    direction: np.ndarray,
    *,
    separation_scaling: float,
    cf: NormalizedConnectivityFactor,
    min_distance_factor: float,
) -> Atoms | None:
    """Solve closed-form rigid-body ray-cast contact translation along ``direction``."""
    norm_d = float(np.linalg.norm(direction))
    if norm_d <= 1e-12:
        return None
    n_hat = np.asarray(direction, dtype=float) / norm_d

    pos_a = np.asarray(combined_atoms.get_positions(), dtype=float)
    syms_a = combined_atoms.get_chemical_symbols()
    radii_a = covalent_radii_array(syms_a)

    cand = seed_to_add.copy()
    seed_com = cand.get_center_of_mass()
    # Center seed laterally on anchor_point before solving axial shift t along n_hat.
    cand.translate(anchor_point - seed_com)
    pos_b0 = np.asarray(cand.get_positions(), dtype=float)
    syms_b = cand.get_chemical_symbols()
    radii_b = covalent_radii_array(syms_b)

    clash_factor = effective_clash_factor(min_distance_factor)
    d_min = (radii_a[:, None] + radii_b[None, :]) * clash_factor
    d_bond = bond_threshold_cross_matrix(radii_a, syms_a, radii_b, syms_b, cf)
    d_target = np.clip(
        (radii_a[:, None] + radii_b[None, :]) * float(separation_scaling),
        d_min,
        d_bond,
    )

    # delta[i, j] = a_i - b_{0, j}; distance^2(t) = ||delta - t n_hat||^2 = perp^2 + (u - t)^2
    delta = pos_a[:, None, :] - pos_b0[None, :, :]
    u = np.einsum("ijk,k->ij", delta, n_hat)
    perp_sq = np.maximum(0.0, np.sum(delta * delta, axis=2) - u * u)

    bond_mask = perp_sq <= d_bond * d_bond
    if not np.any(bond_mask):
        return None

    t_ceil = float(
        np.max(
            u[bond_mask]
            + np.sqrt(np.maximum(0.0, d_bond[bond_mask] ** 2 - perp_sq[bond_mask]))
        )
    )
    clash_mask = perp_sq < d_min * d_min
    if np.any(clash_mask):
        t_floor = float(
            np.max(
                u[clash_mask]
                + np.sqrt(np.maximum(0.0, d_min[clash_mask] ** 2 - perp_sq[clash_mask]))
            )
        )
    else:
        t_floor = -float("inf")

    if t_floor > t_ceil + 1e-9:
        return None

    target_mask = perp_sq <= d_target * d_target
    if np.any(target_mask):
        t_eq = float(
            np.max(
                u[target_mask]
                + np.sqrt(
                    np.maximum(0.0, d_target[target_mask] ** 2 - perp_sq[target_mask])
                )
            )
        )
    else:
        t_eq = 0.5 * (max(t_floor, t_ceil - 0.25) + t_ceil)

    if np.isfinite(t_floor):
        margin = min(1e-4, 0.25 * max(0.0, t_ceil - t_floor))
        t_star = float(np.clip(t_eq, t_floor + margin, t_ceil - margin))
    else:
        t_star = min(t_eq, t_ceil - 1e-4)

    cand.translate(t_star * n_hat)
    if _is_valid_placement(cand, combined_atoms, cf, min_distance_factor):
        return cand
    return None


def combine_seeds(
    seeds: list[Atoms],
    cell_side: float,
    rng: np.random.Generator,
    separation_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    min_distance_factor: float = SEED_CLASH_FACTOR,
    *,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Combine seed clusters using ray-cast contact docking or symmetric assembly."""
    non_empty_seeds = [
        _clean_seed_atoms(seed, preserve_provenance=False)
        for seed in seeds
        if len(seed) > 0
    ]
    if not non_empty_seeds:
        return Atoms(cell=[cell_side, cell_side, cell_side])

    if target_point_group is not None:
        from scgo.symmetry.policy import resolve_active_point_group

        pg = resolve_active_point_group(target_point_group)
        if pg is not None:
            from scgo.symmetry.seed_symmetry import combine_seeds_symmetric

            return combine_seeds_symmetric(
                non_empty_seeds,
                pg,
                cell_side,
                rng,
                tol=symmetry_tol,
                rmsd_max=symmetry_rmsd_max,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                blmin_ratio=blmin_ratio,
            )

    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    cf = normalize_connectivity_factor(connectivity_factor)
    combined_atoms = _apply_random_rotation(non_empty_seeds[0], rng)

    for i in range(1, len(non_empty_seeds)):
        base_seed_to_add = _apply_random_rotation(non_empty_seeds[i], rng)
        com = combined_atoms.get_center_of_mass()

        rays: list[tuple[np.ndarray, np.ndarray]] = []
        for facet_centroid, facet_normal, _ in get_largest_facets(
            combined_atoms, n_facets=3
        ):
            rays.append((facet_centroid, facet_normal))
        rays.append((com, random_unit_vector(rng)))

        seed_to_add: Atoms | None = None
        for anchor_pt, ray_dir in rays:
            seed_to_add = _ray_cast_dock_seed(
                base_seed_to_add,
                combined_atoms,
                anchor_pt,
                ray_dir,
                separation_scaling=separation_scaling,
                cf=cf,
                min_distance_factor=steric_floor,
            )
            if seed_to_add is not None:
                break

        if seed_to_add is None:
            cf_txt = format_connectivity_factor(cf)
            logger.warning(
                "Failed to dock seed %d via ray-cast contact; discarding this seed "
                "combination (connectivity_factor=%s, separation_scaling=%.3f, "
                "min_distance_factor=%.3f).",
                i + 1,
                cf_txt,
                separation_scaling,
                steric_floor,
            )
            return None

        combined_atoms.extend(seed_to_add)
        combined_atoms.center()

    _set_cubic_cell_and_center(combined_atoms, cell_side)

    validated_atoms, is_valid, _ = validate_cluster(
        combined_atoms,
        composition=None,
        min_distance_factor=steric_floor,
        connectivity_factor=connectivity_factor,
        sort_atoms=False,
        raise_on_failure=False,
        source="combine_seeds",
    )
    if not is_valid:
        logger.debug("combine_seeds output failed cluster validation; discarding")
        return None

    if (
        blmin_ratio is not None
        and bool(np.any(validated_atoms.pbc))
        and not cluster_passes_ga_blmin(validated_atoms, blmin_ratio)
    ):
        logger.debug(
            "combine_seeds output failed GA blmin validation (ratio=%s); discarding",
            blmin_ratio,
        )
        return None

    return validated_atoms


def combine_and_grow(
    seeds: list[Atoms],
    target_composition: list[str],
    cell_side: float,
    rng: np.random.Generator,
    vdw_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = SEED_CLASH_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    *,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Combine seeds and grow the result to the target composition.

    Args:
        seeds: Seed clusters to combine.
        target_composition: Target composition as a list of element symbols.
        cell_side: Cubic cell side length.
        rng: Random number generator.
        vdw_scaling: Placement radius scaling for combination and growth.
        min_distance_factor: Factor for minimum-distance (clash) checks.
        connectivity_factor: Factor for the connectivity threshold.
        target_point_group: Optional Schönflies target point group. When set
            (and non-``C1``), uses symmetry-preserving aligned combination,
            coset replication, and Wyckoff orbit completion instead of
            unconstrained random docking/growth.
        symmetry_tol: Point-group tolerance (Å).
        symmetry_rmsd_max: Max RMSD (Å) allowed when snapping slightly broken seeds.
        blmin_ratio: GA steric floor enforced on symmetric outputs.

    Returns:
        Grown :class:`ase.Atoms` with the target composition, or ``None`` if
        the seed combination, the feasibility check, or the growth step failed.
    """
    if target_point_group is not None:
        from scgo.symmetry.policy import resolve_active_point_group

        pg = resolve_active_point_group(target_point_group)
        if pg is not None:
            from scgo.symmetry.seed_symmetry import grow_or_combine_seeds_symmetric

            return grow_or_combine_seeds_symmetric(
                seeds,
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
    base_composition = [sym for seed in seeds for sym in seed.get_chemical_symbols()]
    is_feasible, error_message = _check_composition_feasibility(
        base_composition, target_composition, operation="grow"
    )
    if not is_feasible:
        logger.warning(
            "Composition growth not feasible for seeds: %s. "
            "Combined seeds: %s, Target: %s",
            error_message,
            base_composition,
            target_composition,
        )
        return None

    combined_seed = combine_seeds(
        seeds=seeds,
        cell_side=cell_side,
        rng=rng,
        separation_scaling=vdw_scaling,
        connectivity_factor=connectivity_factor,
        min_distance_factor=min_distance_factor,
        blmin_ratio=blmin_ratio,
    )

    if combined_seed is None:
        logger.warning(
            "Initial seed combination failed "
            "(connectivity_factor=%s, vdw_scaling=%.3f, min_distance_factor=%.3f)",
            format_connectivity_factor(
                normalize_connectivity_factor(connectivity_factor)
            ),
            vdw_scaling,
            min_distance_factor,
        )
        return None

    return grow_from_seed(
        seed_atoms=combined_seed,
        target_composition=target_composition,
        placement_radius_scaling=vdw_scaling,
        cell_side=cell_side,
        rng=rng,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        blmin_ratio=blmin_ratio,
    )
