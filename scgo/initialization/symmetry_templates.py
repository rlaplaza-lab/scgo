"""Wyckoff-assembled templates for composition-compatible point groups.

Discovery builds one deterministic seed per filtered finite group (order and
size caps in ``_discovery_groups``). Explicit ``symmetry:<PG>`` still accepts
any finite group molsymm can plan. Used alongside magic-number polyhedra in
:func:`~scgo.initialization.templates.generate_template_matches`.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from logging import Logger
from math import ceil

import numpy as np
from ase import Atoms

from scgo.database.cache import get_global_cache
from scgo.initialization.geometry_helpers import (
    reorder_cluster_to_composition,
    validate_cluster,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
    VACUUM_DEFAULT,
)
from scgo.symmetry.assembly import build_wyckoff_cluster
from scgo.symmetry.policy import (
    _group_order_hint,
    iter_finite_point_groups,
    normalize_point_group,
    require_point_group_label,
)
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    connectivity_factor_cache_key,
    normalize_connectivity_factor,
)
from scgo.utils.logging import get_logger

__all__ = [
    "generate_symmetry_template_for_group",
    "generate_symmetry_template_matches",
    "parse_symmetry_template_type",
    "symmetry_template_type",
]

logger: Logger = get_logger(__name__)

_CACHE_NS = "symmetry_templates"
_TYPE_PREFIX = "symmetry:"
_MAX_ATTEMPTS = 8
_PLAN_BUDGET = 8
_MAX_DISCOVERY_ASYMMETRIC_UNIT = 12


def symmetry_template_type(point_group: str) -> str:
    """Return the ``template_type`` string for a symmetry-assembled seed."""
    return f"{_TYPE_PREFIX}{require_point_group_label(point_group)}"


def parse_symmetry_template_type(template_type: str) -> str | None:
    """Return the point-group label if ``template_type`` is ``symmetry:<PG>``."""
    if not template_type.startswith(_TYPE_PREFIX):
        return None
    return normalize_point_group(template_type[len(_TYPE_PREFIX) :])


def _stable_rng_seed(point_group: str, composition: list[str]) -> int:
    digest = hashlib.sha256(f"{point_group}|{','.join(composition)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def _group_stoichiometry_feasible(
    point_group: str,
    counts: Counter[str],
    n_atoms: int,
) -> bool:
    """Fast group-theoretic feasibility screen before enumerating Wyckoff plans."""
    if n_atoms <= 1:
        return False
    # Heteronuclear singletons can only sit on the origin (at most 1) or along
    # a polar symmetry axis / mirror plane (Cn, Cnv, Cs).
    n_singletons = sum(1 for c in counts.values() if c == 1)
    if n_singletons > 1 and not (
        point_group == "Cs"
        or (
            point_group.startswith("C")
            and point_group != "Ci"
            and not point_group.endswith("h")
        )
    ):
        return False
    # Pure tetrahedral/octahedral/icosahedral groups allow at most 1 origin atom;
    # every other Wyckoff orbit has multiplicity >= 4 (Td/T), 6 (Oh/O), or 12 (Ih/I).
    min_non_origin_mult = {
        "T": 4,
        "Td": 4,
        "Th": 6,
        "O": 6,
        "Oh": 6,
        "I": 12,
        "Ih": 12,
    }.get(point_group, 1)
    if min_non_origin_mult > 1:
        small_species = [c for c in counts.values() if c < min_non_origin_mult]
        if len(small_species) > 1 or (small_species and small_species[0] != 1):
            return False
    return True


def _principal_axis_order(point_group: str) -> int:
    """Return principal axial rotation order ``n`` for ``C_n/D_n/S_n`` families, or 0 for polyhedral."""
    digits = "".join(ch for ch in point_group if ch.isdigit())
    return int(digits) if digits else 0


def _discovery_groups(composition: Sequence[str] | int) -> tuple[str, ...]:
    """Filter discovery groups by 3D crystallographic/polyhedral axes (n <= 6), AU bound, and stoichiometry."""
    if isinstance(composition, int):
        n_atoms = composition
        counts: Counter[str] | None = None
    else:
        comp_list = list(composition)
        n_atoms = len(comp_list)
        counts = Counter(comp_list)
    if n_atoms <= 1:
        return ()

    max_au = (
        _MAX_DISCOVERY_ASYMMETRIC_UNIT if (counts is None or len(counts) <= 1) else 4
    )
    catalog = iter_finite_point_groups()
    out: list[str] = []
    for pg in catalog:
        order = _group_order_hint(pg)
        if order is None or order < 2:
            continue
        # Auto-discovery restricts axial families to <= 6-fold (explicit symmetry:<PG> still allows any n).
        if _principal_axis_order(pg) > 6:
            continue
        if ceil(n_atoms / order) > max_au:
            continue
        if counts is not None and not _group_stoichiometry_feasible(
            pg, counts, n_atoms
        ):
            continue
        out.append(pg)
    return tuple(out)


def generate_symmetry_template_for_group(
    composition: list[str],
    point_group: str,
    *,
    cell_side: float | None = None,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
) -> Atoms | None:
    """Build one validated Wyckoff template for ``point_group``, or ``None``.

    Geometry is deterministic for ``(composition, point_group)``: the RNG is
    seeded from a stable digest, not the caller's generator. Validation
    outcomes are cached per clash and connectivity factors.
    """
    if not composition:
        return None

    pg = require_point_group_label(point_group)
    if pg == "C1":
        return None

    side = float(VACUUM_DEFAULT * 2 if cell_side is None else cell_side)
    clash_scale = float(min_distance_factor)
    key = (
        tuple(composition),
        pg,
        connectivity_factor_cache_key(
            normalize_connectivity_factor(connectivity_factor)
        ),
        side,
        clash_scale,
    )

    def _validate_candidate(candidate: Atoms) -> bool:
        _, is_valid, error_message = validate_cluster(
            candidate,
            composition=None,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            check_clashes=True,
            check_connectivity=None,
            sort_atoms=False,
            raise_on_failure=False,
            source="",
        )
        if not is_valid:
            logger.debug(
                "Symmetry template validation failed for %s (n=%d): %s",
                pg,
                len(composition),
                error_message or "unknown validation error",
            )
        return is_valid

    def _compute() -> Atoms | None:
        atoms = build_wyckoff_cluster(
            composition,
            pg,
            np.random.default_rng(_stable_rng_seed(pg, composition)),
            cell_side=side,
            max_attempts=_MAX_ATTEMPTS,
            validate_fn=_validate_candidate,
            plan_budget_cap=_PLAN_BUDGET,
            apply_tags=False,
            enable_pack_search=len(set(composition)) > 1,
            clash_factor=clash_scale,
            connectivity_factor=connectivity_factor,
        )
        if atoms is None or len(atoms) != len(composition):
            return None
        validated = reorder_cluster_to_composition(atoms, composition)
        validated.info["template_type"] = symmetry_template_type(pg)
        validated.info["scgo_validation_complete"] = True
        return validated

    cached: Atoms | None = get_global_cache().get_or_compute(_CACHE_NS, key, _compute)
    return None if cached is None else cached.copy()


def generate_symmetry_template_matches(
    composition: list[str],
    *,
    cell_side: float | None = None,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    point_groups: tuple[str, ...] | None = None,
) -> list[Atoms]:
    """One Wyckoff template per discovery group (or ``point_groups`` if given)."""
    if not composition:
        return []

    groups = (
        point_groups if point_groups is not None else _discovery_groups(composition)
    )
    results: list[Atoms] = []
    for pg in groups:
        atoms = generate_symmetry_template_for_group(
            composition,
            pg,
            cell_side=cell_side,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
        )
        if atoms is not None:
            results.append(atoms)
    return results
