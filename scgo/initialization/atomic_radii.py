"""Atomic radii with Alvarez/ASE lookup and per-element caching.

Van-der-Waals radii resolve first from ``ase.data.vdw_alvarez`` (complete
experimental coverage across main-group, transition-metal, and lanthanide
elements up to Z=103), then ``ase.data.vdw_radii``, falling back to
``covalent_radii * 1.3`` only for unmeasured radioactive/superheavy elements.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from ase.data import (
    atomic_numbers,
    chemical_symbols,
    covalent_radii,
    vdw_alvarez,
    vdw_radii,
)

from scgo.constants import (
    DEFAULT_REFERENCE_BOND_DIAMETER_A,
    DEFAULT_VDW_STACKING_SCALE,
)
from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    SURFACE_LAYER_THICKNESS_SCALE,
)
from scgo.utils.cache import BoundedLRUCache

# NOTE: Keep stdlib logging here to avoid early package-import cycles during
# scgo bootstrap (initialization imports can execute before scgo.utils is ready).
logger = logging.getLogger(__name__)

VDW_COVALENT_FALLBACK_SCALE = 1.3

_STERIC_BLMIN_CACHE_MAX = 64
_STERIC_BLMIN_CACHE: BoundedLRUCache[
    tuple[tuple[int, int, float], ...],
    tuple[dict[int, int], dict[int, int], np.ndarray],
] = BoundedLRUCache(_STERIC_BLMIN_CACHE_MAX)

_patched_log_lock = threading.Lock()
_patched_log_keys: set[tuple[str, str]] = set()


def _is_valid_radius(value: float) -> bool:
    return bool(np.isfinite(value) and value > 0)


def _log_patch_once(kind: str, symbol: str, message: str) -> None:
    key = (kind, symbol)
    with _patched_log_lock:
        if key in _patched_log_keys:
            return
        _patched_log_keys.add(key)
    logger.info(message)


def _resolve_ase_radius(
    symbol: str,
    *,
    kind: str,
    radii_tables: Sequence[np.ndarray],
    fallback: Callable[[], float] | None = None,
) -> float:
    try:
        z = atomic_numbers[symbol]
    except KeyError as exc:
        raise SCGOValidationError(
            f"Unknown element symbol: {symbol}. Could not find {kind} radius."
        ) from exc

    for table in radii_tables:
        if 0 <= z < len(table):
            raw = float(table[z])
            if _is_valid_radius(raw):
                return raw

    if fallback is not None:
        fallback_value = float(fallback())
        if _is_valid_radius(fallback_value):
            _log_patch_once(
                kind,
                symbol,
                f"{kind.capitalize()} radius for {symbol} is missing/NaN in ASE; "
                f"using fallback value {fallback_value:.3f} Å",
            )
            return fallback_value

    raise SCGOValidationError(
        f"Could not resolve {kind} radius for {symbol}: ASE value is invalid "
        "and fallback failed."
    )


@lru_cache(maxsize=256)
def get_covalent_radius(symbol: str) -> float:
    """Return the covalent radius for ``symbol`` in Angstroms."""
    return _resolve_ase_radius(symbol, kind="covalent", radii_tables=(covalent_radii,))


@lru_cache(maxsize=256)
def get_vdw_radius(symbol: str) -> float:
    """Return the van-der-Waals radius for ``symbol`` in Angstroms.

    Resolves first from ``ase.data.vdw_alvarez.vdw_radii`` (complete across
    transition metals and lanthanides), then ``ase.data.vdw_radii``, falling
    back to ``covalent_radius * 1.3`` for unmeasured radioactive/superheavy Z.
    """
    return _resolve_ase_radius(
        symbol,
        kind="vdw",
        radii_tables=(vdw_alvarez.vdw_radii, vdw_radii),
        fallback=lambda: get_covalent_radius(symbol) * VDW_COVALENT_FALLBACK_SCALE,
    )


def clear_steric_blmin_cache() -> None:
    """Drop cached dense blmin tables used by steric deficit scoring."""
    _STERIC_BLMIN_CACHE.clear()


def clear_atomic_radii_cache() -> None:
    """Clear cached radii, dense blmin tables, and one-shot patch logs."""
    get_covalent_radius.cache_clear()
    get_covalent_radius_by_z.cache_clear()
    get_vdw_radius.cache_clear()
    _STERIC_BLMIN_CACHE.clear()
    with _patched_log_lock:
        _patched_log_keys.clear()


@lru_cache(maxsize=256)
def get_covalent_radius_by_z(z: int) -> float:
    """Return the covalent radius for atomic number ``z`` in Angstroms."""
    z_int = int(z)
    if not (1 <= z_int < len(chemical_symbols)):
        raise SCGOValidationError(
            f"Invalid atomic number: {z}. Expected 1 <= z < {len(chemical_symbols)}."
        )
    return get_covalent_radius(chemical_symbols[z_int])


def build_blmin_from_zs(
    zs: Iterable[int],
    ratio: float = BLMIN_RATIO_DEFAULT,
) -> dict[tuple[int, int], float]:
    """Build an ASE-compatible blmin table using scgo gap-filled covalent radii."""
    unique = sorted({int(z) for z in zs})
    out: dict[tuple[int, int], float] = {}
    for i, zi in enumerate(unique):
        ri = get_covalent_radius_by_z(zi)
        for zj in unique[i:]:
            rj = get_covalent_radius_by_z(zj)
            dist = (ri + rj) * ratio
            out[(zi, zj)] = dist
            if zi != zj:
                out[(zj, zi)] = dist
    return out


def symbols_to_atomic_numbers(symbols: Iterable[str]) -> list[int]:
    """Convert element symbols to atomic numbers, raising on unknown symbols."""
    zs: list[int] = []
    for s in symbols:
        sym = str(s)
        z = atomic_numbers.get(sym)
        if z is None:
            raise SCGOValidationError(f"Unknown element symbol: {sym!r}")
        zs.append(int(z))
    return zs


def _get_blmin_distance(
    blmin: Mapping[tuple[int, int], float], atomic_number_a: int, atomic_number_b: int
) -> float:
    """Minimum allowed distance for an element pair from an ASE-style blmin table."""
    key = (int(atomic_number_a), int(atomic_number_b))
    if key in blmin:
        return float(blmin[key])
    return float(blmin[(int(atomic_number_b), int(atomic_number_a))])


def _blmin_lookup(
    unique_a: tuple[int, ...],
    unique_b: tuple[int, ...],
    blmin: Mapping[tuple[int, int], float],
    *,
    symmetric: bool,
) -> tuple[dict[int, int], dict[int, int], np.ndarray]:
    """Return ``(row_map, col_map, dense_table)`` cached by immutable pair thresholds.

    Strict policy: raises ``KeyError`` if any requested ``(Z_a, Z_b)`` pair is
    absent from ``blmin`` (unlike ``geometric_prefilter._blmin_threshold_matrix``,
    which encodes absent pairs as ``0.0`` to skip unconstrained prefilter pairs).
    """
    n_a = len(unique_a)
    n_b = len(unique_b)
    if symmetric:
        cache_key = tuple(
            (
                unique_a[i],
                unique_a[j],
                _get_blmin_distance(blmin, unique_a[i], unique_a[j]),
            )
            for i in range(n_a)
            for j in range(i, n_a)
        )
    else:
        cache_key = tuple(
            (zi, zj, _get_blmin_distance(blmin, zi, zj))
            for zi in unique_a
            for zj in unique_b
        )

    cached = _STERIC_BLMIN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    row_map = {z: i for i, z in enumerate(unique_a)}
    if symmetric:
        col_map = row_map
        table = np.empty((n_a, n_a), dtype=float)
        pos = 0
        for i in range(n_a):
            for j in range(i, n_a):
                dist = cache_key[pos][2]
                table[i, j] = dist
                table[j, i] = dist
                pos += 1
    else:
        col_map = {z: j for j, z in enumerate(unique_b)}
        table = np.empty((n_a, n_b), dtype=float)
        pos = 0
        for i in range(n_a):
            for j in range(n_b):
                table[i, j] = cache_key[pos][2]
                pos += 1

    table.setflags(write=False)
    entry = (row_map, col_map, table)
    return _STERIC_BLMIN_CACHE.put(cache_key, entry)


def blmin_matrix(
    atomic_numbers: Any,
    blmin: Mapping[tuple[int, int], float],
    other: Any = None,
) -> np.ndarray:
    """Dense ``(n_a × n_b)`` blmin threshold matrix for element-number arrays.

    ``atomic_numbers`` gives the row elements; ``other`` (defaults to the same
    array) gives the column elements. Each entry is the minimum allowed distance
    between that element pair from ``blmin``. The matrix is symmetric when
    ``other`` is ``None``.
    """
    a = np.asarray(atomic_numbers, dtype=int)
    b = a if other is None else np.asarray(other, dtype=int)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.size, b.size), dtype=float)

    unique_a = tuple(sorted({int(z) for z in a}))
    if other is None:
        row_map, _, table = _blmin_lookup(unique_a, unique_a, blmin, symmetric=True)
        row_index = np.fromiter((row_map[int(z)] for z in a), dtype=int, count=a.size)
        return table[row_index[:, None], row_index[None, :]]

    unique_b = tuple(sorted({int(z) for z in b}))
    row_map, col_map, table = _blmin_lookup(unique_a, unique_b, blmin, symmetric=False)
    row_index = np.fromiter((row_map[int(z)] for z in a), dtype=int, count=a.size)
    col_index = np.fromiter((col_map[int(z)] for z in b), dtype=int, count=b.size)
    return table[row_index[:, None], col_index[None, :]]


def covalent_radii_array(symbols: Sequence[str]) -> np.ndarray:
    """Covalent radii (Å) for every symbol, in the same order."""
    return np.array([get_covalent_radius(s) for s in symbols], dtype=float)


def resolve_steric_floor(
    min_distance_factor: float,
    blmin_ratio: float | None,
) -> float:
    """Return the steric scale used for a placement clash check.

    The requested scale is ``min_distance_factor``, or the larger of that and
    ``blmin_ratio`` when a ratio is set. The result is then raised to the
    hard cap.
    """
    # Importing ``scgo.system_types`` loads validation, which loads geometry
    # helpers, which load this module. Keep the helper import local.
    from scgo.system_types.connectivity_factor import effective_clash_factor

    if blmin_ratio is None:
        requested = min_distance_factor
    else:
        requested = max(min_distance_factor, blmin_ratio)
    return effective_clash_factor(requested)


def covalent_surface_layer_thickness(symbols: Iterable[str]) -> float:
    """One covalent diameter of the largest species in ``symbols``."""
    unique = {str(symbol) for symbol in symbols}
    if not unique:
        return 0.0
    return SURFACE_LAYER_THICKNESS_SCALE * max(get_covalent_radius(s) for s in unique)


def mean_covalent_bond_length(symbols: Iterable[str]) -> float:
    """Mean covalent bond diameter ``2 * mean(r_cov)`` (Å) across ``symbols``."""
    syms = [str(s) for s in symbols]
    if not syms:
        return DEFAULT_REFERENCE_BOND_DIAMETER_A
    return float(2.0 * np.mean([get_covalent_radius(s) for s in syms]))


def mean_covalent_bond_length_from_zs(zs: Iterable[int]) -> float:
    """Mean covalent bond diameter ``2 * mean(r_cov)`` (Å) across atomic numbers."""
    z_list = [int(z) for z in zs]
    if not z_list:
        return DEFAULT_REFERENCE_BOND_DIAMETER_A
    return float(2.0 * np.mean([get_covalent_radius_by_z(z) for z in z_list]))


def pair_vdw_threshold(
    sym_a: str, sym_b: str, scale: float = DEFAULT_VDW_STACKING_SCALE
) -> float:
    """Alvarez van-der-Waals contact cutoff ``scale * (r_vdW(a) + r_vdW(b))`` (Å)."""
    return (get_vdw_radius(str(sym_a)) + get_vdw_radius(str(sym_b))) * float(scale)
