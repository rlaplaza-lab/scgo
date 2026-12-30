"""Initial cluster structure generation with seed-based growth strategies.

This module provides functions for creating initial cluster structures for global
optimization, including intelligent seed selection from previous runs and adaptive
growth strategies based on available candidates.
"""

from __future__ import annotations

import contextvars
import itertools
import math
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase import Atoms

from scgo.constants import DEFAULT_SYMMETRY_RMSD_MAX, DEFAULT_SYMMETRY_TOL
from scgo.database.constants import DEFAULT_DB_GLOB
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.symmetry.policy import resolve_active_point_group
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.helpers import (
    get_cluster_formula,
    get_composition_counts,
)
from scgo.utils.logging import TRACE, get_logger, log_info_v
from scgo.utils.phase_logging import (
    _ACTIVE_INIT_DIAGNOSTICS,
    InitDiagnosticsCollector,
    format_count_summary,
)
from scgo.utils.validation import validate_composition

from ._batch_runner import run_indexed_tasks
from .atomic_radii import (
    get_vdw_radius,
    resolve_steric_floor,
)
from .candidate_discovery import (
    _discover_all_candidates,
    get_structure_signature,
    is_composition_subset,
)
from .geometry_helpers import (
    _classify_seed_geometry,
    _clean_seed_atoms,
    _get_positions_hash,
    _set_cubic_cell_and_center,
    _validate_cluster_defaults,
    is_validation_complete_for,
    mark_validation_complete,
    reorder_cluster_to_composition,
    rotate_atoms_randomly,
    validate_cluster,
)
from .initialization_config import (
    _MAX_VALID_SEED_COMBINATIONS,
    BLMIN_RATIO_DEFAULT,
    BOLTZMANN_TEMPERATURE_MAX,
    BOLTZMANN_TEMPERATURE_MIN,
    CONNECTIVITY_FACTOR,
    ENERGY_SPREAD_DIVISOR,
    ENERGY_SPREAD_TOLERANCE,
    MAX_REASONABLE_CELL_SIDE,
    MULTI_ELEMENT_TEMPLATE_PENALTY,
    PACKING_EFFICIENCY_FCC_HCP,
    PLACEMENT_RADIUS_SCALING_DEFAULT,
    SEED_COMBINATION_STRATEGY_COUNT,
    SYMMETRY_TEMPLATE_BASE_WEIGHT,
    TEMPLATE_BASE_WEIGHTS,
    TEMPLATE_DIVERSITY_BOOST_FACTOR,
    VACUUM_DEFAULT,
)
from .random_spherical import random_spherical
from .seed_combiners import combine_and_grow
from .strategy_allocation import _allocate_initialization_strategies
from .templates import generate_template_matches

logger = get_logger(__name__)

__all__ = [
    "BatchInitPlan",
    "compute_cell_side",
    "create_initial_cluster",
    "create_initial_cluster_batch",
    "emit_init_diagnostics",
    "plan_batch_initialization",
]

_VALID_MODES: frozenset[str] = frozenset(
    {"smart", "template", "seed+growth", "random_spherical"}
)
_VALID_STRATEGIES: frozenset[str] = frozenset(
    {"template", "seed+growth", "exact", "random_spherical"}
)


class _SeedSamplingLogCollector:
    """Thread-safe accumulator for seed-sampling failures, scoped per batch."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[tuple[str, str]] = []

    def clear_instance(self) -> None:
        with self._lock:
            self._records.clear()

    def record_instance(self, formula: str, reason: str) -> None:
        with self._lock:
            self._records.append((formula, reason))

    def emit_instance(self, *, verbosity: int = 1) -> None:
        with self._lock:
            if not self._records:
                return
            records = list(self._records)
            self._records.clear()

        formula_reasons: dict[str, Counter[str]] = defaultdict(Counter)
        for formula, reason in records:
            formula_reasons[formula][reason] += 1

        parts: list[str] = []
        for formula in sorted(
            formula_reasons,
            key=lambda f: (-sum(formula_reasons[f].values()), f),
        ):
            counter = formula_reasons[formula]
            total = sum(counter.values())
            if len(counter) == 1:
                (reason,) = counter
                parts.append(f"{formula}: {total} ({reason})")
            else:
                parts.append(f"{formula}: {total} ({format_count_summary(counter)})")

        log_info_v(
            logger,
            "Seed+growth: no suitable seed (%d failures): %s",
            len(records),
            ", ".join(parts),
            verbosity=verbosity,
        )

    @classmethod
    def _current(cls) -> _SeedSamplingLogCollector:
        active = _ACTIVE_SEED_COLLECTOR.get()
        return active if active is not None else _DEFAULT_SEED_COLLECTOR

    @classmethod
    def reset(cls) -> None:
        cls._current().clear_instance()

    @classmethod
    def record(cls, formula: str, reason: str) -> None:
        cls._current().record_instance(formula, reason)

    @classmethod
    def emit_summary_if_any(cls, *, verbosity: int = 1) -> None:
        cls._current().emit_instance(verbosity=verbosity)


_DEFAULT_SEED_COLLECTOR = _SeedSamplingLogCollector()
_ACTIVE_SEED_COLLECTOR: contextvars.ContextVar[_SeedSamplingLogCollector | None] = (
    contextvars.ContextVar("_active_seed_collector", default=None)
)
_BATCH_DIAGNOSTICS_OPEN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_batch_diagnostics_open", default=False
)


def compute_cell_side(composition: list[str], vacuum: float = VACUUM_DEFAULT) -> float:
    """Estimate a cubic cell side from atomic van-der-Waals volumes.

    The estimate computes atomic volumes using van-der-Waals radii from
    :func:`get_vdw_radius` (Alvarez ``vdw_alvarez`` table, then ASE
    ``vdw_radii``, with a ``1.3 * r_cov`` fallback when neither is tabulated),
    converts that to an effective spherical radius, and returns a cubic side
    that contains the cluster plus the requested ``vacuum`` padding.

    Args:
        composition: Sequence of element symbols (e.g. ["Pt", "Pt"])
        vacuum: Extra padding (Å) to add to the estimated diameter.

    Returns:
        Cubic cell side length in Å. Returns 0.0 for an empty composition.

    """
    if not composition:
        return 0.0

    vdw_radii_list = [get_vdw_radius(s) for s in composition]
    total_atomic_volume = sum(4.0 / 3.0 * np.pi * r**3 for r in vdw_radii_list)
    # Apply packing efficiency factor (~0.74 for FCC/HCP)
    packed_volume = total_atomic_volume / PACKING_EFFICIENCY_FCC_HCP
    effective_cluster_radius = (3.0 * packed_volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    cell_side = 2 * effective_cluster_radius + vacuum

    # Warn if computed cell side is unreasonably large
    if cell_side > MAX_REASONABLE_CELL_SIDE:
        logger.warning(
            "Computed cell_side (%.1f Å) exceeds reasonable threshold "
            "(%s Å) for %d atoms; this may indicate a very large composition or vacuum value",
            cell_side,
            MAX_REASONABLE_CELL_SIDE,
            len(composition),
        )

    return cell_side


def _boltzmann_sample_index(
    candidates: list[tuple[float, Atoms]],
    rng: np.random.Generator,
    temperature: float | None = None,
    *,
    verify_composition: bool = True,
) -> int | None:
    """Return the index of a Boltzmann-sampled candidate, or ``None`` if none usable."""
    if not candidates:
        return None

    if temperature is not None and (not np.isfinite(temperature) or temperature <= 0):
        raise SCGOValidationError(
            f"Temperature must be finite and positive, got {temperature}"
        )

    # Verify all candidates share the same composition (counts, not atom order)
    if verify_composition and len(candidates) > 1:
        first_counts = get_composition_counts(candidates[0][1].get_chemical_symbols())
        for _energy, atoms in candidates[1:]:
            if get_composition_counts(atoms.get_chemical_symbols()) != first_counts:
                raise SCGOValidationError(
                    "All candidates must have the same composition for Boltzmann sampling. "
                    f"Found {first_counts} vs "
                    f"{get_composition_counts(atoms.get_chemical_symbols())}"
                )

    finite_indices = [i for i, (e, _) in enumerate(candidates) if np.isfinite(e)]
    if not finite_indices:
        return None
    if len(finite_indices) == 1:
        return finite_indices[0]

    energies = np.array([candidates[i][0] for i in finite_indices], dtype=float)
    min_energy = float(np.min(energies))
    max_energy = float(np.max(energies))

    if temperature is None:
        energy_spread = max_energy - min_energy
        if energy_spread < ENERGY_SPREAD_TOLERANCE:
            return finite_indices[int(rng.integers(0, len(finite_indices)))]

        q75 = float(np.percentile(energies, 75.0))
        robust_spread = q75 - min_energy
        eff_spread = (
            robust_spread if robust_spread >= ENERGY_SPREAD_TOLERANCE else energy_spread
        )
        temperature = float(
            np.clip(
                eff_spread / max(2.0, 0.5 * ENERGY_SPREAD_DIVISOR),
                BOLTZMANN_TEMPERATURE_MIN,
                BOLTZMANN_TEMPERATURE_MAX,
            )
        )

    # Compute Boltzmann weights: exp(-(E - E_min) / kT)
    shifted_energies = energies - min_energy
    weights = np.exp(-shifted_energies / temperature)
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        return finite_indices[int(np.argmin(energies))]

    probabilities = weights / weight_sum
    selected_pos = int(rng.choice(len(finite_indices), p=probabilities))
    return finite_indices[selected_pos]


def _calculate_template_weight(
    template_type: str,
    n_unique_elements: int,
    template_type_counts: dict[str, int],
    total_candidates: int,
) -> float:
    """Calculate weight for a template type based on quality and diversity.

    Weights favor:
    - High-quality template types (from TEMPLATE_BASE_WEIGHTS)
    - Less common template types (diversity boost)
    - Templates suitable for the composition (multiplicative penalty for multi-element)

    Args:
        template_type: Type of template (e.g., "icosahedron")
        n_unique_elements: Number of unique elements in composition
        template_type_counts: Dictionary counting occurrences of each template type
        total_candidates: Total number of template candidates

    Returns:
        Weight for this template type; always non-negative so the weights can be
        normalized into a probability vector for ``rng.choice``.
    """
    if template_type.startswith("symmetry:"):
        base_weight = SYMMETRY_TEMPLATE_BASE_WEIGHT
    else:
        base_weight = TEMPLATE_BASE_WEIGHTS.get(template_type, 1.0)

    # Boost less common template types for diversity
    type_count = template_type_counts.get(template_type, 0)
    diversity_boost = (
        TEMPLATE_DIVERSITY_BOOST_FACTOR * (1.0 - type_count / total_candidates)
        if total_candidates > 0
        else 0.0
    )

    weight = base_weight + diversity_boost
    if n_unique_elements > 1:
        # Multiplicative penalty keeps low-base templates (cube/tetrahedron/symmetry:*)
        # strictly positive while discounting high-symmetry motifs for alloys.
        weight *= MULTI_ELEMENT_TEMPLATE_PENALTY

    return max(0.0, weight)


def _get_template_type(atoms: Atoms) -> str:
    """Extract template type from atoms info, defaulting to "unknown" if not present.

    Args:
        atoms: The Atoms object to extract template type from

    Returns:
        Template type string, or "unknown" if not available
    """
    return atoms.info.get("template_type", "unknown")


def _template_type_priority(template_type: str) -> tuple[int, float, str]:
    """Order classic polyhedra (by higher base weight) ahead of ``symmetry:*``."""
    is_sym = 1 if template_type.startswith("symmetry:") else 0
    base_weight = (
        SYMMETRY_TEMPLATE_BASE_WEIGHT
        if is_sym
        else TEMPLATE_BASE_WEIGHTS.get(template_type, 1.0)
    )
    return (is_sym, -float(base_weight), template_type)


def _prepare_template_candidates(
    composition: list[str],
    n_atoms: int,
    rng: np.random.Generator,
    cell_side: float,
    placement_radius_scaling: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> list[Atoms]:
    """Build the deduplicated, deterministically sorted template candidate list.

    Generates exact and near-match template candidates via
    :func:`generate_template_matches`, sorts deterministically (preferring
    classic polyhedra over ``symmetry:*``), and removes duplicate structures.
    """
    pg = resolve_active_point_group(target_point_group)
    restrict_pg = pg is not None
    template_candidates = generate_template_matches(
        composition=composition,
        n_atoms=n_atoms,
        rng=rng,
        cell_side=cell_side,
        placement_radius_scaling=placement_radius_scaling,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        include_exact=True,
        include_near=not restrict_pg,
        blmin_ratio=blmin_ratio,
        target_point_group=pg,
        symmetry_tol=symmetry_tol,
    )
    if not template_candidates:
        return []

    original_count = len(template_candidates)
    template_candidates = _deduplicate_template_structures(template_candidates)
    if len(template_candidates) < original_count:
        logger.debug(
            "Deduplicated templates: %d -> %d unique structures "
            "(duplicates between exact and near matches removed)",
            original_count,
            len(template_candidates),
        )

    return template_candidates


def _deduplicate_template_structures(
    template_candidates: list[Atoms],
) -> list[Atoms]:
    """Remove templates that produce identical structures.

    Templates with the same structure signature (sorted interatomic distances)
    are considered duplicates. Input is sorted deterministically first so
    higher-weight classic polyhedra are preferred over ``symmetry:*`` motifs.
    """
    if len(template_candidates) <= 1:
        return template_candidates

    # Compute each template's signature and sort key once (avoiding 4x pdist).
    keyed = [
        (
            _template_type_priority(ttype := _get_template_type(atoms)),
            len(atoms),
            get_structure_signature(atoms),
            ttype,
            atoms,
        )
        for atoms in template_candidates
    ]
    keyed.sort(key=lambda item: (item[0], item[1], item[2]))

    # Group templates by structure signature while preserving deterministic priority order.
    signature_groups: dict[tuple, list[tuple[str, Atoms]]] = {}
    for _prio, _n, signature, template_type, atoms in keyed:
        signature_groups.setdefault(signature, []).append((template_type, atoms))

    deduplicated: list[Atoms] = []
    seen_types: set[str] = set()
    for group in signature_groups.values():
        preferred = None
        for template_type, atoms in group:
            if template_type not in seen_types:
                preferred = atoms
                seen_types.add(template_type)
                break
        if preferred is None:
            preferred = group[0][1]
            seen_types.add(group[0][0])
        deduplicated.append(preferred)

    return deduplicated


def _apply_template_rotation_and_validate(
    selected: Atoms,
    cell_side: float,
    rng: np.random.Generator,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    composition: list[str] | None = None,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> Atoms | None:
    """Apply rotation diversity, set cell, center, and validate a template structure.

    Rigid SO(3) rotation preserves interatomic distances and point-group
    symmetry; when ``selected`` is already flagged ``scgo_validation_complete``
    (and its PG tags already match active ``target_point_group`` without
    reordering), skips redundant distance, GA ``blmin``, and ``molsymm.analyze``
    re-runs.
    """
    pg = resolve_active_point_group(target_point_group)
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    already_validated = is_validation_complete_for(
        selected,
        steric_floor=steric_floor,
        connectivity_factor=connectivity_factor,
    )
    selected = rotate_atoms_randomly(selected, rng)
    _set_cubic_cell_and_center(selected, cell_side)

    if not already_validated:
        is_valid, error_message = _validate_cluster_defaults(
            selected, steric_floor, connectivity_factor
        )
        if not is_valid:
            logger.warning(
                "Template structure validation failed: %s; discarding this template candidate",
                error_message,
            )
            return None

    reordered = False
    if composition is not None:
        before_syms = selected.get_chemical_symbols()
        selected = reorder_cluster_to_composition(selected, composition)
        reordered = before_syms != list(composition)

    if pg is not None:
        raw_pg_tag = get_tag(selected, "point_group", None)
        raw_tgt_tag = get_tag(selected, "target_point_group", None)
        has_matching_pg_tags = (
            already_validated
            and not reordered
            and isinstance(raw_pg_tag, str)
            and raw_pg_tag.strip().lower() not in ("", "empty")
            and not bool(get_tag(selected, "point_group_broken", False))
            and isinstance(raw_tgt_tag, str)
            and resolve_active_point_group(raw_tgt_tag) == pg
        )
        if not has_matching_pg_tags:
            from scgo.symmetry.seed_symmetry import filter_template_for_point_group

            filtered = filter_template_for_point_group(selected, pg, tol=symmetry_tol)
            if filtered is None:
                logger.debug(
                    "Rotated template failed target_point_group=%s check; discarding",
                    pg,
                )
                return None
            selected = filtered
    mark_validation_complete(
        selected,
        steric_floor=steric_floor,
        connectivity_factor=connectivity_factor,
        composition=composition,
    )
    return selected


def _try_template_generation(
    composition: list[str],
    n_atoms: int,
    cell_side: float,
    rng: np.random.Generator,
    placement_radius_scaling: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    template_index: int | None = None,
    discovery_templates: list[Atoms] | None = None,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> Atoms | None:
    """Try to generate a cluster using template structures."""
    # If discovery_templates is provided and template_index is valid, use it directly
    # to maintain index alignment in batch generation.
    failed_template_index: int | None = None
    if (
        discovery_templates is not None
        and template_index is not None
        and 0 <= template_index < len(discovery_templates)
    ):
        result = _apply_template_rotation_and_validate(
            discovery_templates[template_index],
            cell_side,
            rng,
            min_distance_factor,
            connectivity_factor,
            composition=list(composition),
            blmin_ratio=blmin_ratio,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
        )
        if result is not None:
            return result
        # Validation failed; exclude this index from the weighted fallback draw.
        failed_template_index = template_index
        template_index = None

    if discovery_templates is not None:
        template_candidates = (
            [
                c
                for idx, c in enumerate(discovery_templates)
                if idx != failed_template_index
            ]
            if failed_template_index is not None
            else discovery_templates
        )
    else:
        template_candidates = _prepare_template_candidates(
            composition=composition,
            n_atoms=n_atoms,
            rng=rng,
            cell_side=cell_side,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=blmin_ratio,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
        )

    if not template_candidates:
        logger.debug(
            "Template: no usable templates for %d atoms (composition=%s)",
            n_atoms,
            composition,
        )
        return None

    # Enhanced diversity: create weighted pool of ALL candidates across all types
    n_unique_elements = len(set(composition))
    template_types = [_get_template_type(c) for c in template_candidates]
    template_type_counts = Counter(template_types)
    template_type_weights = {
        t: _calculate_template_weight(
            t, n_unique_elements, template_type_counts, len(template_candidates)
        )
        for t in template_type_counts
    }
    weighted_candidates = [
        (template_type_weights[t], c, t)
        for c, t in zip(template_candidates, template_types, strict=True)
    ]

    # Select from weighted pool
    if template_index is not None:
        # Use specific template index if provided
        if template_index < 0 or template_index >= len(weighted_candidates):
            logger.warning(
                "Invalid template_index %d, must be in range [0, %d); using random selection",
                template_index,
                len(weighted_candidates),
            )
            selected_idx = int(rng.integers(0, len(weighted_candidates)))
        else:
            selected_idx = template_index
    else:
        # Use weighted random selection
        weights = [w for w, _, _ in weighted_candidates]
        total_weight = sum(weights)
        if total_weight > 0:
            probabilities = [w / total_weight for w in weights]
            selected_idx = int(rng.choice(len(weighted_candidates), p=probabilities))
        else:
            selected_idx = int(rng.integers(0, len(weighted_candidates)))

    selected = weighted_candidates[selected_idx][1]
    selected_type = weighted_candidates[selected_idx][2]
    n_unique_template_types = len({t for _, _, t in weighted_candidates})

    result = _apply_template_rotation_and_validate(
        selected,
        cell_side,
        rng,
        min_distance_factor,
        connectivity_factor,
        composition=list(composition),
        blmin_ratio=blmin_ratio,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
    )
    if result is None:
        return None
    logger.debug(
        "Smart mode: using template %s (%d unique type(s) available, %d total candidates)",
        selected_type,
        n_unique_template_types,
        len(template_candidates),
    )
    return result


def _filter_candidates_by_geometry(
    candidates_by_formula: dict[str, list[tuple[float, Atoms]]],
) -> dict[str, list[tuple[float, Atoms]]]:
    """Filter seed candidates to only include those with suitable geometries.

    Removes linear and 1D candidates, keeping only planar and 3D structures.
    This ensures seeds have reasonable geometry for combination and growth.

    Args:
        candidates_by_formula: Dictionary mapping formulas to candidate lists

    Returns:
        Filtered dictionary with only suitable geometries
    """
    filtered = {}
    for formula, candidates in candidates_by_formula.items():
        suitable = []
        for energy, atoms in candidates:
            geometry = _classify_seed_geometry(atoms)
            if geometry in ("planar", "3d"):
                suitable.append((energy, atoms))
        if suitable:
            filtered[formula] = suitable
    return filtered


def _sample_seed_index_with_strategy(
    candidates: list[tuple[float, Atoms]],
    strategy: int,
    rng: np.random.Generator,
    *,
    verify_composition: bool = True,
) -> int | None:
    """Return the selected candidate index for sampling ``strategy`` (0-4)."""
    if not candidates:
        return None

    if strategy == 0:
        return _boltzmann_sample_index(
            candidates, rng, verify_composition=verify_composition
        )
    if strategy == 1:
        return 0
    if strategy == 2:
        return len(candidates) - 1
    if strategy == 3:
        return len(candidates) // 2
    if strategy == 4:
        return int(rng.integers(0, len(candidates)))

    raise SCGOValidationError(
        f"Invalid seed sampling strategy: {strategy!r} (expected 0-4)"
    )


def _find_valid_seed_combinations(
    candidates_by_formula: dict[str, list[tuple[float, Atoms]]],
    target_counts: dict[str, int],
    max_combinations: int = _MAX_VALID_SEED_COMBINATIONS,
) -> list[tuple[str, ...]]:
    """Find valid seed formula combinations (including homodimers) fitting ``target_counts``."""
    seed_compositions = {
        formula: get_composition_counts(candidates[0][1].get_chemical_symbols())
        for formula, candidates in candidates_by_formula.items()
        if candidates
    }
    eligible_formulas = [
        formula
        for formula in sorted(seed_compositions)
        if is_composition_subset(seed_compositions[formula], target_counts)
    ]
    if max_combinations <= 0 or not eligible_formulas:
        return []

    valid_combinations: list[tuple[str, ...]] = [
        (f,) for f in eligible_formulas[:max_combinations]
    ]
    target_total = sum(target_counts.values())
    formula_sizes = {f: sum(seed_compositions[f].values()) for f in eligible_formulas}

    for n_seeds in (2, 3):
        if len(valid_combinations) >= max_combinations:
            break
        for combo in itertools.combinations_with_replacement(
            eligible_formulas, n_seeds
        ):
            if sum(formula_sizes[f] for f in combo) > target_total:
                continue
            combo_counts: Counter[str] = Counter()
            for formula in combo:
                combo_counts.update(seed_compositions[formula])

            if is_composition_subset(combo_counts, target_counts):
                valid_combinations.append(combo)
                if len(valid_combinations) >= max_combinations:
                    break

    return valid_combinations


def _positions_hash_lookup(atoms_obj: Atoms, cache: dict[int, str]) -> str:
    aid = id(atoms_obj)
    cached = cache.get(aid)
    if cached is None:
        cached = _get_positions_hash(atoms_obj.get_positions())
        cache[aid] = cached
    return cached


def _sample_suitable_seed(
    candidates: list[tuple[float, Atoms]],
    strategy: int,
    tried_positions: set[str],
    existing_geometries: list[str],
    rng: np.random.Generator,
    *,
    pos_hashes: dict[int, str] | None = None,
) -> tuple[Atoms | None, str | None]:
    """Sample a suitable seed from candidates with geometry diversity preference.

    Geometry diversity is treated as a preference rather than a hard rejection:
    the primary candidate selected by ``strategy`` is tried first and any
    remaining untried candidates are visited once in ``rng.permutation`` order
    without replacement. The first valid same-geometry candidate is saved as a
    fallback (without marking it tried) and returned if no different-geometry
    candidate exists.

    Args:
        candidates: List of (energy, atoms) tuples
        strategy: Sampling strategy index
        tried_positions: Set of position hashes already tried
        existing_geometries: List of geometries of already-selected seeds
        rng: Random number generator
        pos_hashes: Optional ``id(atoms) -> sha256`` cache shared across retries

    Returns:
        Tuple of (suitable seed Atoms object or None, failure reason if None)
    """
    if not candidates:
        return None, "all candidates already tried"

    hash_cache = pos_hashes if pos_hashes is not None else {}

    if tried_positions:
        available_indices = [
            idx
            for idx in range(len(candidates))
            if _positions_hash_lookup(candidates[idx][1], hash_cache)
            not in tried_positions
        ]
    else:
        available_indices = list(range(len(candidates)))

    if not available_indices:
        return None, "all candidates already tried"

    pool = [candidates[idx] for idx in available_indices]
    first_local = _sample_seed_index_with_strategy(
        pool,
        strategy=strategy % SEED_COMBINATION_STRATEGY_COUNT,
        rng=rng,
        verify_composition=False,
    )
    if first_local is None:
        return None, "candidates exhausted after sampling"

    perm = rng.permutation(len(available_indices))
    visit_order = [available_indices[first_local]] + [
        available_indices[int(k)] for k in perm if int(k) != first_local
    ]

    rejection_counts: Counter[str] = Counter()
    same_geometry_fallback: tuple[Atoms, str] | None = None
    prefer_different = bool(existing_geometries) and all(
        g == existing_geometries[0] for g in existing_geometries
    )

    for cand_idx in visit_order:
        sampled_seed = candidates[cand_idx][1]
        pos_hash = _positions_hash_lookup(sampled_seed, hash_cache)
        geometry = _classify_seed_geometry(sampled_seed)

        if geometry not in ("planar", "3d"):
            tried_positions.add(pos_hash)
            rejection_counts[f"unsuitable {geometry} geometry"] += 1
            continue

        # Prefer geometry diversity, but retain the first valid same-geometry
        # candidate as a fallback without marking it tried yet.
        if prefer_different and geometry == existing_geometries[0]:
            if same_geometry_fallback is None:
                same_geometry_fallback = (sampled_seed, pos_hash)
            continue

        tried_positions.add(pos_hash)
        return sampled_seed, None

    if same_geometry_fallback is not None:
        fallback_seed, fallback_hash = same_geometry_fallback
        tried_positions.add(fallback_hash)
        return fallback_seed, None

    if rejection_counts:
        reason, _ = rejection_counts.most_common(1)[0]
        return None, reason
    return None, "candidates exhausted after sampling"


def _try_seed_growth(
    composition: list[str],
    cell_side: float,
    rng: np.random.Generator,
    placement_radius_scaling: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    candidates_by_formula: dict[str, list[tuple[float, Atoms]]],
    valid_combinations: list[tuple[str, ...]],
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Try to generate a cluster using seed+growth strategy.

    Combines seeds found in previous runs and grows them to the target
    composition. Returns ``None`` when no database seeds or valid combinations
    are available, or when all combination strategies fail, allowing the caller
    (:func:`_try_strategies_in_order`) to fall back to ``random_spherical`` once
    and record the fallback cleanly.

    Args:
        composition: Target composition list
        cell_side: Cell side length
        rng: Random number generator
        placement_radius_scaling: Scaling for placement radius
        min_distance_factor: Factor for minimum distance checks
        connectivity_factor: Factor for connectivity threshold
        candidates_by_formula: Precomputed seed candidates by formula
        valid_combinations: Precomputed valid seed formula combinations

    Returns:
        Atoms object if successful, None otherwise (including compositions
        with two atoms or fewer, which are left to other strategies)
    """
    if len(composition) <= 2 or not candidates_by_formula or not valid_combinations:
        return None

    tried_positions: set[str] = set()
    pos_hashes: dict[int, str] = {}

    # Try multiple strategies
    for strategy_idx in range(SEED_COMBINATION_STRATEGY_COUNT):
        combo = valid_combinations[rng.integers(0, len(valid_combinations))]
        seeds_to_combine: list[Atoms] = []
        existing_geometries: list[str] = []

        # Sample seeds for each formula in the combination.
        # Allow reusing a seed when a homodimer/homotrimer combo repeats a
        # formula with fewer unique DB candidates than its multiplicity.
        for formula in combo:
            candidates = candidates_by_formula[formula]
            seed, failure_reason = _sample_suitable_seed(
                candidates,
                strategy_idx,
                tried_positions,
                existing_geometries,
                rng,
                pos_hashes=pos_hashes,
            )
            if (
                seed is None
                and candidates
                and failure_reason == "all candidates already tried"
            ):
                seed, failure_reason = _sample_suitable_seed(
                    candidates,
                    strategy_idx,
                    set(),
                    existing_geometries,
                    rng,
                    pos_hashes=pos_hashes,
                )

            if seed is None:
                reason = failure_reason or "unknown"
                _SeedSamplingLogCollector.record(formula, reason)
                logger.log(
                    TRACE,
                    "Seed+growth: no suitable seed for %s (%s)",
                    formula,
                    reason,
                )
                seeds_to_combine = []
                break

            seeds_to_combine.append(_clean_seed_atoms(seed, preserve_provenance=False))
            existing_geometries.append(_classify_seed_geometry(seed))

        # Require a complete combo; do not grow from a partial seed set.
        if len(seeds_to_combine) != len(combo):
            continue

        out = combine_and_grow(
            seeds=seeds_to_combine,
            target_composition=composition,
            cell_side=cell_side,
            rng=rng,
            vdw_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=blmin_ratio,
        )

        if out is not None:
            return out

    logger.debug(
        "Seed+growth: all %d combination strategies failed; returning None",
        SEED_COMBINATION_STRATEGY_COUNT,
    )
    return None


def _try_symmetric_seed_growth(
    composition: list[str],
    cell_side: float,
    rng: np.random.Generator,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    symmetric_seed_buckets: dict[tuple[str, Any], list[Any]],
    symmetric_seed_plans: list[tuple[tuple[str, Any], ...]],
    target_point_group: str,
    symmetry_tol: float,
    symmetry_rmsd_max: float,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
) -> Atoms | None:
    """Assemble a symmetric cluster from screened sub-composition seeds."""
    if len(composition) <= 2 or not symmetric_seed_buckets or not symmetric_seed_plans:
        return None

    from scgo.symmetry.seed_symmetry import (
        _cotton_group_data,
        assemble_symmetric_seeds,
    )

    is_centrosymmetric = _cotton_group_data(target_point_group).has_inversion
    tried_positions: set[str] = set()
    pos_hashes: dict[int, str] = {}

    for strategy_idx in range(SEED_COMBINATION_STRATEGY_COUNT):
        plan_combo = symmetric_seed_plans[
            int(rng.integers(0, len(symmetric_seed_plans)))
        ]
        seed_specs: list[tuple[Atoms, Any]] = []
        chosen_in_combo: set[str] = set()

        for bucket_key in plan_combo:
            cands = symmetric_seed_buckets.get(bucket_key)
            if not cands:
                seed_specs = []
                break
            is_centered = bucket_key[1].kind == "centered"
            available = [
                c
                for c in cands
                if (h := _positions_hash_lookup(c.atoms, pos_hashes))
                not in tried_positions
                and (not is_centered or h not in chosen_in_combo)
            ]
            if not available:
                non_dup = [
                    c
                    for c in cands
                    if _positions_hash_lookup(c.atoms, pos_hashes)
                    not in chosen_in_combo
                ]
                if non_dup:
                    available = non_dup
                elif is_centered and is_centrosymmetric:
                    seed_specs = []
                    break
                else:
                    available = cands
            pairs = [(c.energy, c.atoms) for c in available]
            sel_idx = _sample_seed_index_with_strategy(
                pairs,
                strategy=strategy_idx % SEED_COMBINATION_STRATEGY_COUNT,
                rng=rng,
                verify_composition=False,
            )
            if sel_idx is None:
                seed_specs = []
                break
            chosen = available[sel_idx]
            chosen_hash = _positions_hash_lookup(chosen.atoms, pos_hashes)
            tried_positions.add(chosen_hash)
            if is_centered:
                chosen_in_combo.add(chosen_hash)
            seed_specs.append((chosen.atoms, chosen.role))

        if len(seed_specs) != len(plan_combo):
            continue

        out = assemble_symmetric_seeds(
            seed_specs,
            composition,
            target_point_group,
            rng,
            cell_side=cell_side,
            tol=symmetry_tol,
            rmsd_max=symmetry_rmsd_max,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=blmin_ratio,
            max_trials=3,
        )
        if out is not None:
            return out

    logger.debug(
        "Symmetric seed+growth: all %d strategies failed for %s; returning None",
        SEED_COMBINATION_STRATEGY_COUNT,
        target_point_group,
    )
    return None


def _discover_available_strategies(
    composition: list[str],
    n_atoms: int,
    cell_side: float,
    rng: np.random.Generator,
    placement_radius_scaling: float,
    min_distance_factor: float,
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    candidates_by_formula: dict[str, list[tuple[float, Atoms]]],
    valid_combinations: list[tuple[str, ...]],
    n_exact: int = 0,
    *,
    n_seed_formulas_override: int | None = None,
    n_seed_combinations_override: int | None = None,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> dict[str, Any]:
    """Discover available templates and seeds for Metropolis allocation."""
    # Discover templates using unified function
    templates = _prepare_template_candidates(
        composition=composition,
        n_atoms=n_atoms,
        rng=rng,
        cell_side=cell_side,
        placement_radius_scaling=placement_radius_scaling,
        min_distance_factor=min_distance_factor,
        connectivity_factor=connectivity_factor,
        blmin_ratio=blmin_ratio,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
    )

    # Discover seeds
    n_seed_formulas = (
        n_seed_formulas_override
        if n_seed_formulas_override is not None
        else len(candidates_by_formula)
    )
    n_seed_combinations = (
        n_seed_combinations_override
        if n_seed_combinations_override is not None
        else len(valid_combinations)
    )

    # Note: Discovery info logging moved to _allocate_initialization_strategies
    # to avoid duplicate messages when create_initial_cluster is called
    # before batch generation (e.g., for creating a template structure)

    return {
        "templates": templates,
        "n_templates": len(templates),
        "n_seed_formulas": n_seed_formulas,
        "n_seed_combinations": n_seed_combinations,
        "n_exact": n_exact,
    }


def _try_strategies_in_order(
    strategies: list[tuple[str, Callable[..., Atoms | None]]],
    composition: list[str],
    connectivity_factor: ConnectivityFactorInput | NormalizedConnectivityFactor,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    return_strategy: bool = False,
) -> Atoms | tuple[Atoms, str, str | None]:
    """Try initialization strategies in order until one succeeds.

    This provides a clean way to implement fallback chains. The last strategy
    in the list is considered the "final fallback" and its exceptions are
    propagated rather than caught, ensuring errors are not silently swallowed.

    Args:
        strategies: List of (name, function) tuples. Functions should accept
                   no arguments and return Atoms | None. The last strategy
                   should be a guaranteed fallback (e.g., random_spherical).
        composition: Target composition (for validation)
        connectivity_factor: Factor for connectivity threshold (for validation)
        min_distance_factor: Factor for minimum distance checks (for validation)
        return_strategy: When True, also return the strategy that produced the
            result and the primary strategy it fell back from (``None`` when
            the primary strategy succeeded).

    Returns:
        Atoms object if successful. When ``return_strategy=True``, returns
        a tuple of (Atoms, used_strategy, fallback_from).

    Raises:
        SCGOValidationError: If ``strategies`` is empty, or propagated from the
            final fallback strategy or its validation.
        SCGORuntimeError: If every strategy returned None.
        ValueError: Propagated from the final fallback strategy.
        RuntimeError: Propagated from the final fallback strategy.
    """
    if not strategies:
        raise SCGOValidationError("No strategies provided to _try_strategies_in_order")

    primary_strategy = strategies[0][0]
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)

    for idx, (strategy_name, strategy_func) in enumerate(strategies):
        is_last_strategy = idx == len(strategies) - 1

        try:
            result = strategy_func()
            if result is not None:
                if is_validation_complete_for(
                    result,
                    steric_floor=steric_floor,
                    connectivity_factor=connectivity_factor,
                    composition=composition,
                ):
                    validated_atoms = result
                else:
                    validated_atoms, _, _ = validate_cluster(
                        result,
                        composition=composition,
                        min_distance_factor=steric_floor,
                        connectivity_factor=connectivity_factor,
                        sort_atoms=True,
                        raise_on_failure=True,
                        source=strategy_name,
                    )
                if return_strategy:
                    fallback_from = (
                        primary_strategy if strategy_name != primary_strategy else None
                    )
                    return validated_atoms, strategy_name, fallback_from
                return validated_atoms
            if not is_last_strategy:
                next_strategy = strategies[idx + 1][0]
                logger.debug(
                    "%s strategy returned None, falling back to %s",
                    strategy_name,
                    next_strategy,
                )
        except (ValueError, SCGOValidationError) as e:
            if is_last_strategy:
                raise
            next_strategy = strategies[idx + 1][0]
            logger.debug(
                "%s strategy failed (%s): %s; falling back to %s",
                strategy_name,
                type(e).__name__,
                e,
                next_strategy,
            )
            continue

    strategy_names = [name for name, _ in strategies]
    logger.warning(
        "All initialization strategies returned None: composition=%s, "
        "n_atoms=%s, strategies=%s",
        composition,
        len(composition),
        strategy_names,
    )
    raise SCGORuntimeError(
        f"All initialization strategies returned None: composition={composition}, "
        f"n_atoms={len(composition)}, strategies={strategy_names}"
    )


def create_initial_cluster(
    composition: list[str],
    rng: np.random.Generator,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    vacuum: float = VACUUM_DEFAULT,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    mode: str = "smart",
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    plan: BatchInitPlan | None = None,
    allocation: tuple[str, int | None] | None = None,
    emit_diagnostics: bool = True,
    reuse_exact_matches: bool = True,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
) -> Atoms:
    """Create an initial cluster using several strategies.

    This function provides the single entry point for building starting
    structures for global optimization. It is implemented as a wrapper around
    :func:`create_initial_cluster_batch` with ``n_structures=1`` to ensure
    consistent behavior. For "smart" mode, uses probabilistic strategy selection
    for single calls (deterministic allocation for batch calls).

    Independent of the creation mode, successful returns obey the same basic
    invariants:

    - no hard clashes according to ``min_distance_factor`` and covalent radii
    - the cluster is connected under ``connectivity_factor``
    - positions are reproducible for a given ``rng`` seed

    Args:
        composition: target list of element symbols.
        rng: numpy ``Generator`` providing all randomness for this call.
        placement_radius_scaling: scale factor for radii in random placement.
        min_distance_factor: scale factor for covalent-radii minimum distance
            (clash) checks.
        vacuum: extra padding for the generated simulation cell.
        previous_search_glob: glob pattern to find database files.
        mode: Initialization strategy: ``smart`` (default adaptive mix of
            templates, seed+growth, exact reuse, and random_spherical),
            ``seed+growth``, ``random_spherical``, or ``template``.
        connectivity_factor: Factor to multiply sum of covalent radii for
            connectivity threshold. Defaults to ``CONNECTIVITY_FACTOR`` (1.2).
        plan: A pre-computed :class:`BatchInitPlan` (discovery + allocation).
            When provided, this call reuses the already-resolved templates,
            seeds, and strategy allocation instead of re-running discovery. Use
            :func:`plan_batch_initialization` to build one plan per batch so
            discovery and allocation run a single time per batch.
        allocation: Override the ``(strategy, template_index)`` allocation for
            this single structure. Only meaningful together with ``plan``;
            without it the plan's first allocation is used.
        emit_diagnostics: When ``False``, suppress the per-call diagnostic
            summary logging (the batch owner emits the aggregate summary).
        verbosity: Verbosity for initialization diagnostic summaries (0-3).

    Returns:
        An :class:`ase.Atoms` instance with the initial cluster. When
        ``composition`` is empty, returns an empty ``Atoms`` object.

    Raises:
        SCGOValidationError: If ``composition`` is ``None``, is not a
            list/tuple of element symbols, if numeric parameters are invalid,
            if ``mode`` is unsupported, or if a valid cluster satisfying the
            distance/connectivity constraints cannot be constructed.
        SCGORuntimeError: If every initialization strategy returned ``None``.

    """
    results = create_initial_cluster_batch(
        composition=composition,
        n_structures=1,
        rng=rng,
        placement_radius_scaling=placement_radius_scaling,
        min_distance_factor=min_distance_factor,
        vacuum=vacuum,
        previous_search_glob=previous_search_glob,
        mode=mode,
        connectivity_factor=connectivity_factor,
        n_jobs=1,  # Single structure, no parallelization needed
        blmin_ratio=blmin_ratio,
        plan=plan,
        allocation=allocation,
        emit_diagnostics=emit_diagnostics,
        reuse_exact_matches=reuse_exact_matches,
        verbosity=verbosity,
        target_point_group=target_point_group,
        symmetry_tol=symmetry_tol,
        symmetry_rmsd_max=symmetry_rmsd_max,
    )
    return results[0]


def _try_exact_match(
    composition: list[str],
    exact_candidates: dict[str, list[tuple[float, Atoms]]],
    rng: np.random.Generator,
    *,
    cell_side: float,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
) -> Atoms | None:
    """Reuse a previous exact-composition minimum as a clean initial seed.

    When ``target_point_group`` is set (and non-``C1``), keeps supergroup/exact
    matches as-is, rescues slightly broken candidates within
    ``symmetry_rmsd_max``, and discards genuinely wrong-symmetry candidates.
    """
    if not composition or len(composition) <= 2:
        return None
    formula = get_cluster_formula(composition)
    candidates = exact_candidates.get(formula)
    if not candidates:
        return None

    pg = resolve_active_point_group(target_point_group)
    restrict_pg = pg is not None

    # Diverse selection across calls: try up to 8 permuted candidates so a single
    # invalid or incompatible entry does not immediately fall back to random.
    order = (
        rng.permutation(len(candidates))[:8] if len(candidates) > 1 else np.array([0])
    )
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    for idx in order:
        _energy, raw_atoms = candidates[int(idx)]
        if restrict_pg and pg is not None:
            raw_tgt_tag = get_tag(raw_atoms, "target_point_group")
            if (
                is_validation_complete_for(
                    raw_atoms,
                    steric_floor=steric_floor,
                    connectivity_factor=connectivity_factor,
                    composition=composition,
                )
                and isinstance(raw_tgt_tag, str)
                and resolve_active_point_group(raw_tgt_tag) == pg
                and list(raw_atoms.get_chemical_symbols()) == list(composition)
            ):
                cloned = copy_atoms(raw_atoms)
                if not np.allclose(
                    cloned.cell.lengths(), [cell_side, cell_side, cell_side]
                ):
                    _set_cubic_cell_and_center(cloned, cell_side)
                return cloned
            from scgo.symmetry.seed_symmetry import rescue_exact_seed_for_point_group

            rescued = rescue_exact_seed_for_point_group(
                raw_atoms,
                pg,
                composition=composition,
                cell_side=cell_side,
                tol=symmetry_tol,
                rmsd_max=symmetry_rmsd_max,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                blmin_ratio=blmin_ratio,
            )
            if rescued is not None:
                return rescued
            continue

        clean_atoms = _clean_seed_atoms(raw_atoms, preserve_provenance=True)
        _set_cubic_cell_and_center(clean_atoms, cell_side)
        set_tags(clean_atoms, scgo_reused_from_previous_search=True)

        validated_atoms, is_valid, _ = validate_cluster(
            clean_atoms,
            composition=composition,
            min_distance_factor=steric_floor,
            connectivity_factor=connectivity_factor,
            sort_atoms=True,
            raise_on_failure=False,
            source="exact",
        )
        if is_valid:
            mark_validation_complete(
                validated_atoms,
                steric_floor=steric_floor,
                connectivity_factor=connectivity_factor,
                composition=composition,
            )
            return validated_atoms
        logger.debug(
            "Exact-match reuse candidate for %s failed validation; skipping",
            formula,
        )
    return None


def _generate_single_structure_internal(
    composition: list[str],
    strategy: str,
    structure_rng: np.random.Generator,
    vacuum: float = VACUUM_DEFAULT,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    template_index: int | None = None,
    plan: BatchInitPlan | None = None,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    precomputed_candidates_by_formula: dict[str, list[tuple[float, Atoms]]]
    | None = None,
    valid_seed_combinations: list[tuple[str, ...]] | None = None,
) -> tuple[Atoms, str, str | None]:
    """Internal helper to generate a single structure using a specific strategy."""
    cell_side = (
        plan.cell_side
        if plan is not None and plan.cell_side is not None
        else compute_cell_side(composition, vacuum=vacuum)
    )
    n_atoms = len(composition)
    pg = resolve_active_point_group(target_point_group)
    restrict_pg = pg is not None
    discovery_templates = plan.discovery_templates if plan is not None else None
    candidates_by_formula = (
        precomputed_candidates_by_formula
        if precomputed_candidates_by_formula is not None
        else (plan.precomputed_candidates_by_formula if plan is not None else {})
    )
    seed_combinations = (
        valid_seed_combinations
        if valid_seed_combinations is not None
        else (plan.valid_seed_combinations if plan is not None else [])
    )
    exact_candidates = plan.exact_candidates if plan is not None else {}
    symmetric_seed_buckets = plan.symmetric_seed_buckets if plan is not None else {}
    symmetric_seed_plans = plan.symmetric_seed_plans if plan is not None else []

    def _run_template_strategy() -> Atoms | None:
        if n_atoms <= 2:
            return None
        return _try_template_generation(
            composition=composition,
            n_atoms=n_atoms,
            cell_side=cell_side,
            rng=structure_rng,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            template_index=template_index,
            discovery_templates=discovery_templates,
            blmin_ratio=blmin_ratio,
            target_point_group=pg if restrict_pg else None,
            symmetry_tol=symmetry_tol,
        )

    def _run_seed_growth_strategy() -> Atoms | None:
        if n_atoms <= 2:
            return None
        if restrict_pg and pg is not None:
            return _try_symmetric_seed_growth(
                composition=composition,
                cell_side=cell_side,
                rng=structure_rng,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                symmetric_seed_buckets=symmetric_seed_buckets,
                symmetric_seed_plans=symmetric_seed_plans,
                target_point_group=pg,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                blmin_ratio=blmin_ratio,
            )
        return _try_seed_growth(
            composition=composition,
            cell_side=cell_side,
            rng=structure_rng,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            candidates_by_formula=candidates_by_formula,
            valid_combinations=seed_combinations,
            blmin_ratio=blmin_ratio,
        )

    def _run_exact_strategy() -> Atoms | None:
        if n_atoms <= 2:
            return None
        return _try_exact_match(
            composition=composition,
            exact_candidates=exact_candidates,
            rng=structure_rng,
            cell_side=cell_side,
            min_distance_factor=min_distance_factor,
            blmin_ratio=blmin_ratio,
            connectivity_factor=connectivity_factor,
            target_point_group=pg if restrict_pg else None,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
        )

    def _run_random_spherical_strategy() -> Atoms:
        return random_spherical(
            composition=composition,
            cell_side=cell_side,
            rng=structure_rng,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            blmin_ratio=blmin_ratio,
            connectivity_factor=connectivity_factor,
            target_point_group=pg if restrict_pg else None,
            symmetry_tol=symmetry_tol,
        )

    strategies: dict[str, Callable[[], Atoms | None]] = {
        "template": _run_template_strategy,
        "seed+growth": _run_seed_growth_strategy,
        "exact": _run_exact_strategy,
        "random_spherical": _run_random_spherical_strategy,
    }
    if strategy not in strategies:
        raise SCGOValidationError(
            f'Unsupported strategy: "{strategy}" '
            f"(expected one of {sorted(_VALID_STRATEGIES)})"
        )

    if strategy == "random_spherical":
        atoms = _run_random_spherical_strategy()
        return atoms, "random_spherical", None

    sequence = [strategy, "random_spherical"]
    strategy_functions = [(name, strategies[name]) for name in sequence]

    out = _try_strategies_in_order(
        strategies=strategy_functions,
        composition=composition,
        connectivity_factor=connectivity_factor,
        min_distance_factor=min_distance_factor,
        blmin_ratio=blmin_ratio,
        return_strategy=True,
    )
    if not isinstance(out, tuple):
        raise SCGORuntimeError(
            f"Expected (Atoms, strategy) tuple from _try_strategies_in_order, got {type(out).__name__}"
        )
    return out


def emit_init_diagnostics(
    n_structures: int,
    *,
    verbosity: int = 1,
    extra: str = "",
) -> None:
    """Emit and clear the aggregated initialization summaries for the active context."""
    try:
        _SeedSamplingLogCollector.emit_summary_if_any(verbosity=verbosity)
        InitDiagnosticsCollector.emit_summary(
            logger,
            verbosity=verbosity,
            n_structures=n_structures,
            extra=extra,
        )
    finally:
        # Clear any remaining state in the active collectors without clobbering
        # ContextVars to None (which would break enclosing batch_init_diagnostics_scope
        # tokens and route subsequent logs to module-level singletons).
        active_seed = _ACTIVE_SEED_COLLECTOR.get()
        if active_seed is not None:
            active_seed.clear_instance()
        active_diag = _ACTIVE_INIT_DIAGNOSTICS.get()
        if active_diag is not None:
            active_diag.clear_instance()


def _validate_blmin_ratio(
    blmin_ratio: float | None,
    min_distance_factor: float,
    *,
    warn: bool = True,
) -> None:
    """Validate optional ``blmin_ratio`` and warn when it clamps ``min_distance_factor``."""
    if blmin_ratio is None:
        return
    if not math.isfinite(blmin_ratio) or blmin_ratio < 0:
        raise SCGOValidationError(
            f"blmin_ratio must be a finite non-negative float or None, got {blmin_ratio}"
        )
    if warn and min_distance_factor < blmin_ratio:
        logger.warning(
            "min_distance_factor=%.3f is below blmin_ratio=%.3f; enforcing steric "
            "floor %.3f (pass blmin_ratio=None to allow denser seeds).",
            min_distance_factor,
            blmin_ratio,
            blmin_ratio,
        )


@contextmanager
def batch_init_diagnostics_scope() -> Iterator[None]:
    """Bind fresh per-batch init diagnostic collectors and always restore ContextVars on exit."""
    open_tok = _BATCH_DIAGNOSTICS_OPEN.set(True)
    seed_tok = _ACTIVE_SEED_COLLECTOR.set(_SeedSamplingLogCollector())
    diag_tok = _ACTIVE_INIT_DIAGNOSTICS.set(InitDiagnosticsCollector())
    try:
        yield
    finally:
        _ACTIVE_INIT_DIAGNOSTICS.reset(diag_tok)
        _ACTIVE_SEED_COLLECTOR.reset(seed_tok)
        _BATCH_DIAGNOSTICS_OPEN.reset(open_tok)


@dataclass
class BatchInitPlan:
    """Resolved, reusable outcome of discovery + strategy allocation for a batch.

    Computing this is the expensive (and noisy) part of initialization: it scans
    previous-search databases and decides how many structures use templates,
    seed+growth, and random placement. It is produced exactly once per batch and
    then reused across every structure, so discovery and allocation run a single
    time instead of once per generated candidate.
    """

    allocations: list[tuple[str, int | None]]
    discovery_templates: list[Atoms] | None
    precomputed_candidates_by_formula: dict[str, list[tuple[float, Atoms]]]
    valid_seed_combinations: list[tuple[str, ...]]
    exact_candidates: dict[str, list[tuple[float, Atoms]]] = field(default_factory=dict)
    symmetric_seed_buckets: dict[tuple[str, Any], list[Any]] = field(
        default_factory=dict
    )
    symmetric_seed_plans: list[tuple[tuple[str, Any], ...]] = field(
        default_factory=list
    )
    cell_side: float | None = None

    def allocation_for(self, index: int) -> tuple[str, int | None]:
        """Return the ``(strategy, template_index)`` allocation for ``index``.

        Indices cycle through the plan, so single-structure calls and retries
        that reuse a batch plan keep sampling the planned strategy mix instead
        of always repeating the first allocation.
        """
        if not self.allocations:
            raise SCGOValidationError(
                "BatchInitPlan has no allocations; cannot resolve strategy."
            )
        return self.allocations[index % len(self.allocations)]


def plan_batch_initialization(
    composition: list[str],
    n_structures: int,
    rng: np.random.Generator,
    *,
    vacuum: float = VACUUM_DEFAULT,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    mode: str = "smart",
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    reuse_exact_matches: bool = True,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
    verbosity: int = 1,
) -> BatchInitPlan:
    """Run discovery + strategy allocation once for a whole batch.

    Returns a :class:`BatchInitPlan` that downstream batched generators reuse,
    so the (noisy, DB-scanning) discovery step and the strategy allocation
    happen a single time per batch rather than once per generated structure.

    The discovery/allocation INFO logs ("Candidate discovery:", "Initialization
    for N-atom clusters:", "Strategy allocation (...)") are emitted exactly once
    here, when the plan is built.

    Raises:
        SCGOValidationError: If ``n_structures`` is below 1, if ``composition``
            is invalid, or if ``mode`` is not one of ``smart``, ``template``,
            ``seed+growth``, or ``random_spherical``.
    """
    if n_structures < 1:
        raise SCGOValidationError(f"n_structures must be >= 1, got {n_structures}")
    validate_composition(composition, allow_empty=True, allow_tuple=True)
    if mode not in _VALID_MODES:
        raise SCGOValidationError(f'Unsupported mode: "{mode}"')
    _validate_blmin_ratio(blmin_ratio, min_distance_factor, warn=True)

    pg = resolve_active_point_group(target_point_group)
    restrict_pg = pg is not None

    cell_side = compute_cell_side(composition, vacuum=vacuum)
    n_atoms = len(composition)
    if n_atoms <= 2:
        return BatchInitPlan(
            allocations=[("random_spherical", None)] * n_structures,
            discovery_templates=None,
            precomputed_candidates_by_formula={},
            valid_seed_combinations=[],
            cell_side=cell_side,
        )

    precomputed_candidates_by_formula: dict[str, list[tuple[float, Atoms]]] = {}
    valid_seed_combinations: list[tuple[str, ...]] = []
    exact_candidates: dict[str, list[tuple[float, Atoms]]] = {}
    symmetric_seed_buckets: dict[tuple[str, Any], list[Any]] = {}
    symmetric_seed_plans: list[tuple[tuple[str, Any], ...]] = []

    if mode in ("smart", "seed+growth"):
        sub, exact_candidates = _discover_all_candidates(
            composition,
            previous_search_glob,
            verbosity=verbosity,
            include_exact=(mode == "smart" and reuse_exact_matches),
        )

        if restrict_pg and pg is not None:
            from scgo.symmetry.seed_symmetry import (
                screen_exact_candidates_for_point_group,
                screen_sub_candidates_for_point_group,
            )

            exact_candidates = screen_exact_candidates_for_point_group(
                exact_candidates,
                list(composition),
                pg,
                cell_side=cell_side,
                tol=symmetry_tol,
                rmsd_max=symmetry_rmsd_max,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                blmin_ratio=blmin_ratio,
            )
            # Keep len >= 2 (including relaxed dimers) eligible for coset replication.
            symmetric_seed_buckets, symmetric_seed_plans = (
                screen_sub_candidates_for_point_group(
                    sub,
                    list(composition),
                    pg,
                    tol=symmetry_tol,
                    rmsd_max=symmetry_rmsd_max,
                    min_distance_factor=min_distance_factor,
                    connectivity_factor=connectivity_factor,
                    blmin_ratio=blmin_ratio,
                )
            )
        else:
            precomputed_candidates_by_formula = _filter_candidates_by_geometry(sub)
            if precomputed_candidates_by_formula:
                target_counts = get_composition_counts(composition)
                valid_seed_combinations = _find_valid_seed_combinations(
                    precomputed_candidates_by_formula, target_counts
                )
            exact_candidates = _filter_candidates_by_geometry(exact_candidates)

    discovery_templates: list[Atoms] | None = None
    n_exact = sum(len(cands) for cands in exact_candidates.values())
    if mode == "smart":
        n_seed_formulas_ovr = (
            len({formula for formula, _role in symmetric_seed_buckets})
            if restrict_pg
            else None
        )
        n_seed_combos_ovr = len(symmetric_seed_plans) if restrict_pg else None
        discovery = _discover_available_strategies(
            composition=composition,
            n_atoms=n_atoms,
            cell_side=cell_side,
            rng=rng,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            candidates_by_formula=precomputed_candidates_by_formula,
            valid_combinations=valid_seed_combinations,
            n_exact=n_exact,
            n_seed_formulas_override=n_seed_formulas_ovr,
            n_seed_combinations_override=n_seed_combos_ovr,
            blmin_ratio=blmin_ratio,
            target_point_group=pg if restrict_pg else None,
            symmetry_tol=symmetry_tol,
        )
        allocations = _allocate_initialization_strategies(
            n_structures=n_structures,
            templates=discovery["templates"],
            n_seed_formulas=discovery["n_seed_formulas"],
            n_seed_combinations=discovery["n_seed_combinations"],
            rng=rng,
            n_atoms=n_atoms,
            n_exact=n_exact,
            verbosity=verbosity,
        )
        discovery_templates = discovery["templates"]
    elif mode == "template":
        discovery_templates = _prepare_template_candidates(
            composition=composition,
            n_atoms=n_atoms,
            rng=rng,
            cell_side=cell_side,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=blmin_ratio,
            target_point_group=pg if restrict_pg else None,
            symmetry_tol=symmetry_tol,
        )
        allocations = [("template", None)] * n_structures
    else:
        allocations = [(mode, None)] * n_structures

    return BatchInitPlan(
        allocations=allocations,
        discovery_templates=discovery_templates,
        precomputed_candidates_by_formula=precomputed_candidates_by_formula,
        valid_seed_combinations=valid_seed_combinations,
        exact_candidates=exact_candidates,
        symmetric_seed_buckets=symmetric_seed_buckets,
        symmetric_seed_plans=symmetric_seed_plans,
        cell_side=cell_side,
    )


def create_initial_cluster_batch(
    composition: list[str],
    n_structures: int,
    rng: np.random.Generator,
    placement_radius_scaling: float = PLACEMENT_RADIUS_SCALING_DEFAULT,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    vacuum: float = VACUUM_DEFAULT,
    previous_search_glob: str = DEFAULT_DB_GLOB,
    mode: str = "smart",
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    n_jobs: int | None = None,
    *,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    plan: BatchInitPlan | None = None,
    allocation: tuple[str, int | None] | None = None,
    emit_diagnostics: bool = True,
    reuse_exact_matches: bool = True,
    verbosity: int = 1,
    target_point_group: str | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    symmetry_rmsd_max: float = DEFAULT_SYMMETRY_RMSD_MAX,
) -> list[Atoms]:
    """Create multiple initial clusters with deterministic per-structure RNG.

    For ``smart`` mode, allocates slots across templates, seed+growth, exact
    reuse, and ``random_spherical``. Each structure receives an independent
    seed drawn from child streams created via ``rng.spawn(n_structures)``, so
    batch results are reproducible and identical for ``n_jobs=1`` vs parallel
    workers when the parent ``rng`` state matches.

    Validated structures are reordered to match ``composition`` for GA pairing.

    Discovery (previous-search DB scan) and strategy allocation run exactly once
    for the batch. Pass a :class:`BatchInitPlan` produced by
    :func:`plan_batch_initialization` via ``plan=`` to reuse an already-resolved
    plan (the recommended path for all batched initialization, so discovery and
    allocation happen a single time per batch rather than once per structure).

    Args:
        n_jobs: Parallelism for structure generation; ``None`` uses the
            project default (``DEFAULT_N_JOBS`` from
            :mod:`scgo.utils.parallel_workers`, single worker; opt in with -1/-2
            for parallelism).
        plan: Pre-computed :class:`BatchInitPlan`; when given, discovery and
            allocation are NOT re-run and their INFO logs are emitted only when
            the plan itself is built.
        allocation: Override the ``(strategy, template_index)`` allocation for
            every structure in this call. Only meaningful together with ``plan``
            (used to steer a single retry without rebuilding the plan).
        emit_diagnostics: When ``False``, suppress the per-batch diagnostic
            summary (the batch owner emits the aggregate summary instead).
        verbosity: Verbosity for initialization diagnostic summaries (0-3).

    Returns:
        List of ``n_structures`` :class:`ase.Atoms` objects. When
        ``composition`` is empty, the list contains empty ``Atoms`` objects.

    Raises:
        SCGOValidationError: If ``n_structures`` is below 1, if ``composition``
            is invalid, if numeric parameters are invalid, or if ``mode`` is
            not one of ``smart``, ``template``, ``seed+growth``, or
            ``random_spherical``.
    """
    if n_structures < 1:
        raise SCGOValidationError(f"n_structures must be >= 1, got {n_structures}")

    if mode not in _VALID_MODES:
        raise SCGOValidationError(f'Unsupported mode: "{mode}"')

    validate_composition(composition, allow_empty=True, allow_tuple=True)

    if not composition:
        return [Atoms() for _ in range(n_structures)]

    if placement_radius_scaling <= 0:
        raise SCGOValidationError(
            f"placement_radius_scaling must be positive, got {placement_radius_scaling}"
        )

    if min_distance_factor < 0:
        raise SCGOValidationError(
            f"min_distance_factor must be non-negative, got {min_distance_factor}"
        )

    _validate_blmin_ratio(blmin_ratio, min_distance_factor, warn=(plan is not None))

    if vacuum < 0:
        raise SCGOValidationError(f"vacuum must be non-negative, got {vacuum}")

    if allocation is not None:
        if not isinstance(allocation, tuple) or len(allocation) != 2:
            raise SCGOValidationError(
                f"allocation must be a (strategy, template_index) 2-tuple, got {allocation!r}"
            )
        alloc_strat, alloc_idx = allocation
        if alloc_strat not in _VALID_STRATEGIES:
            raise SCGOValidationError(
                f'Unsupported strategy in allocation: "{alloc_strat}" '
                f"(expected one of {sorted(_VALID_STRATEGIES)})"
            )
        if alloc_idx is not None:
            from scgo.utils.validation import validate_int_bounds

            validate_int_bounds("allocation template_index", alloc_idx, min_val=0)
            if alloc_strat != "template":
                raise SCGOValidationError(
                    f"allocation template_index is only valid for strategy='template', "
                    f"got ({alloc_strat!r}, {alloc_idx!r})"
                )

    if plan is None:
        plan = plan_batch_initialization(
            composition,
            n_structures,
            rng,
            vacuum=vacuum,
            previous_search_glob=previous_search_glob,
            mode=mode,
            placement_radius_scaling=placement_radius_scaling,
            min_distance_factor=min_distance_factor,
            blmin_ratio=blmin_ratio,
            connectivity_factor=connectivity_factor,
            reuse_exact_matches=reuse_exact_matches,
            target_point_group=target_point_group,
            symmetry_tol=symmetry_tol,
            symmetry_rmsd_max=symmetry_rmsd_max,
            verbosity=verbosity,
        )

    if allocation is not None:
        alloc_strat, alloc_idx = allocation
        n_templates = (
            0 if plan.discovery_templates is None else len(plan.discovery_templates)
        )
        if (
            alloc_strat == "template"
            and alloc_idx is not None
            and int(alloc_idx) >= n_templates
        ):
            raise SCGOValidationError(
                f"allocation template_index={int(alloc_idx)} out of range for "
                f"{n_templates} available template(s)"
            )
        allocations = [
            (alloc_strat, None if alloc_idx is None else int(alloc_idx))
        ] * n_structures
    else:
        allocations = [plan.allocation_for(i) for i in range(n_structures)]

    spawned = rng.spawn(n_structures)
    structure_assignments = [
        (i, strategy, template_index, child_rng)
        for i, ((strategy, template_index), child_rng) in enumerate(
            zip(allocations, spawned, strict=True)
        )
    ]

    # Isolate per-batch collectors in ContextVars via batch_init_diagnostics_scope
    # so concurrent/standalone runs never cross-contaminate global state;
    # run_indexed_tasks copies the active context into every worker thread.
    with ExitStack() as stack:
        if emit_diagnostics:
            stack.enter_context(batch_init_diagnostics_scope())
            seed_collector = _SeedSamplingLogCollector._current()
            diag_collector = InitDiagnosticsCollector._current()
        else:
            diag_collector = InitDiagnosticsCollector._current()
            if _BATCH_DIAGNOSTICS_OPEN.get():
                seed_collector = _SeedSamplingLogCollector._current()
            else:
                seed_collector = _SeedSamplingLogCollector()
                seed_tok = _ACTIVE_SEED_COLLECTOR.set(seed_collector)
                stack.callback(_ACTIVE_SEED_COLLECTOR.reset, seed_tok)

        def _worker_wrapper(
            _slot: int, assignment: tuple[int, str, int | None, np.random.Generator]
        ) -> tuple[int, Atoms, str, str | None]:
            idx, strategy, template_index, structure_rng = assignment
            atoms, used_strategy, fallback_from = _generate_single_structure_internal(
                composition=composition,
                strategy=strategy,
                structure_rng=structure_rng,
                vacuum=vacuum,
                placement_radius_scaling=placement_radius_scaling,
                min_distance_factor=min_distance_factor,
                connectivity_factor=connectivity_factor,
                template_index=template_index,
                plan=plan,
                target_point_group=target_point_group,
                symmetry_tol=symmetry_tol,
                symmetry_rmsd_max=symmetry_rmsd_max,
                blmin_ratio=blmin_ratio,
            )
            return idx, atoms, used_strategy, fallback_from

        items = run_indexed_tasks(
            structure_assignments,
            _worker_wrapper,
            n_jobs=n_jobs,
            thread_name_prefix="scgo_init",
            wrap_unexpected=False,
        )

        results: list[Atoms] = []
        for _idx, atoms, used_strat, fallback in items:
            results.append(atoms)
            if fallback is not None:
                diag_collector.record_fallback_instance(used_strat, fallback)

        if emit_diagnostics:
            seed_collector.emit_instance(verbosity=verbosity)

            if n_structures > 1:
                diag_collector.emit_instance(
                    logger,
                    verbosity=verbosity,
                    n_structures=n_structures,
                )
            else:
                diag_collector.clear_instance()

        return results
