"""Wyckoff-assembled templates for composition-compatible point groups.

Discovery builds one deterministic seed per filtered finite group (order and
size caps in ``_discovery_groups``). Explicit ``symmetry:<PG>`` still accepts
any finite group molsymm can plan. Used alongside magic-number polyhedra in
:func:`~scgo.initialization.templates.generate_template_matches`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from logging import Logger
from math import ceil

import numpy as np
from ase import Atoms

from scgo.constants import DEFAULT_SYMMETRY_TOL
from scgo.initialization.atomic_radii import (
    resolve_steric_floor,
    symbols_to_atomic_numbers,
)
from scgo.initialization.geometry_helpers import (
    mark_validation_complete,
    reorder_cluster_to_composition,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.assembly import (
    build_wyckoff_cluster,
    has_enumerable_wyckoff_plans,
)
from scgo.symmetry.policy import (
    _is_valid_schoenflies_label,
    _parse_axial_group,
    cached_wyckoff_positions,
    group_order_hint,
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
from scgo.utils.cache import get_global_cache
from scgo.utils.combine_atoms import copy_atoms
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
_MAX_DISCOVERY_AU_ALLOY = 4
_PACK_DISCOVERY_MAX_ATOMS = 60
_SEED_RETRY_OFFSETS = (0, 1)


def symmetry_template_type(point_group: str) -> str:
    """Return the ``template_type`` string for a symmetry-assembled seed."""
    return f"{_TYPE_PREFIX}{require_point_group_label(point_group)}"


def parse_symmetry_template_type(template_type: str) -> str | None:
    """Return the point-group label if ``template_type`` is ``symmetry:<PG>``."""
    if not template_type.startswith(_TYPE_PREFIX):
        return None
    pg = normalize_point_group(template_type[len(_TYPE_PREFIX) :])
    if pg is None or not _is_valid_schoenflies_label(pg):
        return None
    return pg


def _stable_rng_seed(point_group: str, composition: Sequence[str]) -> int:
    canonical = sorted(composition)
    digest = hashlib.sha256(f"{point_group}|{','.join(canonical)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def _discovery_groups(composition: Sequence[str] | int) -> tuple[str, ...]:
    """Filter discovery groups by 3D crystallographic/polyhedral axes (n <= 6), AU bound, and stoichiometry."""
    if isinstance(composition, int):
        n_atoms = composition
        zs: list[int] | None = None
        n_species = 1
    else:
        comp_list = list(composition)
        n_atoms = len(comp_list)
        zs = symbols_to_atomic_numbers(comp_list) if n_atoms > 1 else None
        n_species = len(set(comp_list))
    if n_atoms <= 1:
        return ()

    max_au = (
        _MAX_DISCOVERY_ASYMMETRIC_UNIT if n_species <= 1 else _MAX_DISCOVERY_AU_ALLOY
    )
    out: list[str] = []
    for pg in iter_finite_point_groups():
        order = group_order_hint(pg)
        if order is None or order < 2:
            continue
        # Auto-discovery restricts axial families to <= 6-fold (explicit symmetry:<PG> still allows any n).
        parsed = _parse_axial_group(pg)
        if parsed is not None and parsed[1] > 6:
            continue
        if ceil(n_atoms / order) > max_au:
            continue
        if zs is not None and not has_enumerable_wyckoff_plans(
            cached_wyckoff_positions(pg), zs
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
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    enable_pack_search: bool = True,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
    retry_on_miss: bool = True,
) -> Atoms | None:
    """Build one validated Wyckoff template for ``point_group``, or ``None``.

    Geometry is deterministic and order-independent for ``(sorted(composition),
    point_group)``: the RNG and cache key use canonical sorted symbols, and
    cached outputs are reordered to the caller's ``composition``. Retrying a
    second seed on feasible misses is enabled only when ``retry_on_miss=True``
    (explicit single-group requests) for clusters up to 60 atoms.
    """
    if not composition:
        return None

    pg = require_point_group_label(point_group)
    if pg == "C1":
        return None

    if cell_side is None:
        from scgo.initialization.initializers import compute_cell_side

        side = float(compute_cell_side(composition))
    else:
        side = float(cell_side)
    steric_floor = resolve_steric_floor(min_distance_factor, blmin_ratio)
    clash_scale = float(steric_floor)
    use_pack = bool(enable_pack_search)
    tol_val = float(symmetry_tol)
    canonical_comp = tuple(sorted(composition))
    use_retry = bool(retry_on_miss and len(canonical_comp) <= _PACK_DISCOVERY_MAX_ATOMS)
    key = (
        canonical_comp,
        pg,
        connectivity_factor_cache_key(
            normalize_connectivity_factor(connectivity_factor)
        ),
        round(side, 6),
        round(clash_scale, 6),
        use_pack,
        round(tol_val, 8),
    )

    def _try_offsets(offsets: Sequence[int]) -> Atoms | None:
        canonical_list = list(canonical_comp)
        if pg == "Kh":
            plan_ok = len(canonical_list) == 1
        elif pg in ("Cinfv", "Dinfh"):
            plan_ok = len(canonical_list) >= 2
        else:
            try:
                plan_ok = has_enumerable_wyckoff_plans(
                    cached_wyckoff_positions(pg),
                    symbols_to_atomic_numbers(canonical_list),
                )
            except (RuntimeError, TypeError, ValueError):
                plan_ok = False
        if not plan_ok:
            return None
        base_seed = _stable_rng_seed(pg, canonical_list)
        atoms: Atoms | None = None
        for offset in offsets:
            # _finalize_symmetric_atoms already enforces clash_scale >= blmin_ratio
            # on pbc=False clusters, so no redundant GA blmin callback is needed.
            atoms = build_wyckoff_cluster(
                canonical_list,
                pg,
                np.random.default_rng(base_seed + offset),
                cell_side=side,
                tol=tol_val,
                max_attempts=_MAX_ATTEMPTS,
                validate_fn=None,
                plan_budget_cap=_PLAN_BUDGET,
                apply_tags=True,
                enable_pack_search=use_pack,
                clash_factor=clash_scale,
                connectivity_factor=connectivity_factor,
            )
            if atoms is not None and len(atoms) == len(canonical_list):
                break
        if atoms is None or len(atoms) != len(canonical_list):
            logger.debug(
                "Symmetry template search found no valid geometry for %s (n=%d) "
                "across %d deterministic seed(s) despite feasible Wyckoff plans",
                pg,
                len(canonical_list),
                len(offsets),
            )
            return None
        validated = reorder_cluster_to_composition(atoms, canonical_list)
        validated.info["template_type"] = symmetry_template_type(pg)
        mark_validation_complete(
            validated,
            steric_floor=clash_scale,
            connectivity_factor=connectivity_factor,
            composition=canonical_list,
        )
        return validated

    cache = get_global_cache()
    cached_entry: tuple[Atoms | None, bool] = cache.get_or_compute(
        _CACHE_NS,
        key,
        lambda: (_try_offsets(_SEED_RETRY_OFFSETS if use_retry else (0,)), use_retry),
    )
    cached, tried_retry = cached_entry
    if cached is None and use_retry and not tried_retry:
        cached = _try_offsets(_SEED_RETRY_OFFSETS[1:])
        cache.set(_CACHE_NS, key, (cached, True))
    if cached is None:
        return None
    return reorder_cluster_to_composition(copy_atoms(cached), composition)


def generate_symmetry_template_matches(
    composition: list[str],
    *,
    cell_side: float | None = None,
    min_distance_factor: float = BLMIN_RATIO_DEFAULT,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    blmin_ratio: float | None = BLMIN_RATIO_DEFAULT,
    point_groups: tuple[str, ...] | None = None,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> list[Atoms]:
    """One Wyckoff template per discovery group (or ``point_groups`` if given)."""
    if not composition:
        return []

    groups = (
        point_groups if point_groups is not None else _discovery_groups(composition)
    )
    use_pack = point_groups is not None or len(composition) <= _PACK_DISCOVERY_MAX_ATOMS
    retry_on_miss = point_groups is not None and len(point_groups) == 1
    results: list[Atoms] = []
    for pg in groups:
        atoms = generate_symmetry_template_for_group(
            composition,
            pg,
            cell_side=cell_side,
            min_distance_factor=min_distance_factor,
            connectivity_factor=connectivity_factor,
            blmin_ratio=blmin_ratio,
            enable_pack_search=use_pack,
            symmetry_tol=symmetry_tol,
            retry_on_miss=retry_on_miss,
        )
        if atoms is not None:
            results.append(atoms)
    return results
