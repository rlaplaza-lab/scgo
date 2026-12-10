"""Atomic radii with ASE gap-filling, interpolation, and per-element caching.

ASE's ``vdw_radii`` table has NaN for many transition metals and lanthanides,
and ends at Z=103 (Lr). Missing values inside the valid Z range are resolved
once per element via linear interpolation along atomic number, with a
scaled-covalent fallback for VdW values outside the valid range (e.g., actinides
above U and superheavy elements Rf–Og). Resolved values are cached so production
runs do not repeat work or log noise.

Important: interpolation is **VdW-only**. ASE's ``covalent_radii`` table has no
gaps (every element is present), so there is nothing to interpolate there; the
``covalent_radii * 1.3`` fallback only applies to VdW lookups. The VdW values
feed two qualitative geometry estimates only: :func:`compute_cell_side` padding
and :func:`estimate_fragment_footprint_radius`. They are NOT used for
quantitative (bonding / clash) purposes — for that use
``ase.data.vdw_alvarez`` or the gap-filled covalent radii.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols, covalent_radii, vdw_radii

from scgo.exceptions import (
    SCGOValidationError,
)
from scgo.initialization.initialization_config import SURFACE_LAYER_THICKNESS_SCALE

# NOTE: Keep stdlib logging here to avoid early package-import cycles during
# scgo bootstrap (initialization imports can execute before scgo.utils is ready).
logger = logging.getLogger(__name__)

VDW_COVALENT_FALLBACK_SCALE = 1.3

_patched_log_lock = threading.Lock()
_patched_log_keys: set[tuple[str, str]] = set()


def _is_valid_radius(value: float) -> bool:
    return bool(np.isfinite(value) and value > 0)


def _interpolate_radius_at_z(z: int, radii: np.ndarray) -> float | None:
    """Linearly interpolate a radius at atomic number ``z`` between valid neighbors.

    Scans left and right for the nearest elements with finite positive radii.
    Returns ``None`` if ``z`` lies outside ``[min_valid_z, max_valid_z]`` so
    callers fall back safely instead of extrapolating into invalid values.
    """
    n = len(radii)
    if z <= 0 or z >= n:
        return None

    left: tuple[int, float] | None = None
    for zz in range(z - 1, 0, -1):
        if _is_valid_radius(float(radii[zz])):
            left = (zz, float(radii[zz]))
            break

    right: tuple[int, float] | None = None
    for zz in range(z + 1, n):
        if _is_valid_radius(float(radii[zz])):
            right = (zz, float(radii[zz]))
            break

    if left is not None and right is not None:
        left_z, left_val = left
        right_z, right_val = right
        weight = (z - left_z) / (right_z - left_z)
        return left_val + weight * (right_val - left_val)

    return None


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
    radii_table: np.ndarray,
    fallback: Callable[[], float] | None = None,
) -> float:
    try:
        z = atomic_numbers[symbol]
    except KeyError as exc:
        raise SCGOValidationError(
            f"Unknown element symbol: {symbol}. Could not find {kind} radius."
        ) from exc

    if 0 <= z < len(radii_table):
        raw = float(radii_table[z])
        if _is_valid_radius(raw):
            return raw

    patched = _interpolate_radius_at_z(z, radii_table)
    if patched is not None and _is_valid_radius(patched):
        _log_patch_once(
            kind,
            symbol,
            f"{kind.capitalize()} radius for {symbol} is missing/NaN in ASE; "
            f"using interpolated value {patched:.3f} Å",
        )
        return patched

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
        "and interpolation/fallback failed."
    )


@lru_cache(maxsize=256)
def get_covalent_radius(symbol: str) -> float:
    """Return the covalent radius for ``symbol`` in Angstroms."""
    return _resolve_ase_radius(symbol, kind="covalent", radii_table=covalent_radii)


@lru_cache(maxsize=256)
def get_vdw_radius(symbol: str) -> float:
    """Return the van-der-Waals radius for ``symbol`` in Angstroms.

    Used only for qualitative geometry padding (cell side / fragment footprint),
    never for quantitative bonding or clash gating. Missing/NaN values inside
    ASE's valid Z range are filled by linear interpolation along atomic number,
    falling back to ``covalent_radius * 1.3``.
    """
    return _resolve_ase_radius(
        symbol,
        kind="vdw",
        radii_table=vdw_radii,
        fallback=lambda: get_covalent_radius(symbol) * VDW_COVALENT_FALLBACK_SCALE,
    )


def clear_atomic_radii_cache() -> None:
    """Clear cached radii and one-shot patch logs (mainly for tests)."""
    get_covalent_radius.cache_clear()
    get_covalent_radius_by_z.cache_clear()
    get_vdw_radius.cache_clear()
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
    ratio: float = 0.7,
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


def build_blmin(
    symbols: Iterable[str], ratio: float = 0.7
) -> dict[tuple[int, int], float]:
    """Build an ASE-compatible blmin table for the given element symbols."""
    zs: list[int] = []
    for s in symbols:
        sym = str(s)
        try:
            z = atomic_numbers[sym]
        except KeyError as exc:
            raise SCGOValidationError(
                f"Unknown element symbol: {sym}. Could not build blmin table."
            ) from exc
        zs.append(z)
    return build_blmin_from_zs(zs, ratio)


def covalent_radii_array(symbols: Sequence[str]) -> np.ndarray:
    """Covalent radii (Å) for every symbol, in the same order."""
    return np.array([get_covalent_radius(s) for s in symbols], dtype=float)


def cluster_passes_ga_blmin(
    atoms: Atoms,
    blmin_ratio: float,
) -> bool:
    """Return True if ``atoms`` satisfies ASE GA steric checks at ``blmin_ratio``."""
    from ase_ga.utilities import atoms_too_close

    blmin = build_blmin_from_zs(atoms.get_atomic_numbers(), ratio=blmin_ratio)
    return not atoms_too_close(atoms, blmin, use_tags=False)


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
