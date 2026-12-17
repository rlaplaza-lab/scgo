"""Shared Atoms combine / surface-geometry helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from ase import Atoms

from scgo.initialization.atomic_radii import covalent_surface_layer_thickness
from scgo.utils.geometry_math import random_rotation_matrix

__all__ = [
    "concatenate_inherit_cell_pbc",
    "random_rotation_matrix",
    "slab_surface_extreme",
    "top_layer_indices",
]


def concatenate_inherit_cell_pbc(base: Atoms, mobile: Atoms) -> Atoms:
    """Concatenate ``base`` then ``mobile``; inherit cell and PBC from ``base``."""
    out = base.copy()
    if len(mobile) == 0:
        return out
    out.extend(mobile)
    out.set_cell(base.get_cell())
    out.set_pbc(base.get_pbc())
    return out


def slab_surface_extreme(
    positions_or_atoms: Atoms | np.ndarray,
    axis: int,
    *,
    upper: bool = True,
) -> float:
    """Return max (or min) Cartesian coordinate along ``axis``."""
    if isinstance(positions_or_atoms, Atoms):
        pos = positions_or_atoms.get_positions()
    else:
        pos = np.asarray(positions_or_atoms)
    if len(pos) == 0:
        return 0.0
    return float(np.max(pos[:, axis]) if upper else np.min(pos[:, axis]))


def top_layer_indices(
    positions: Atoms | np.ndarray,
    axis: int,
    *,
    thickness: float | None = None,
    symbols: Iterable[str] | None = None,
) -> list[int]:
    """Indices of atoms within ``thickness`` Å of the upper surface extreme.

    When ``thickness`` is omitted, derives one covalent diameter of the largest
    species from ``positions`` (if an ``Atoms``) or ``symbols``.
    """
    if isinstance(positions, Atoms):
        pos = np.asarray(positions.get_positions(), dtype=float)
        eff_symbols: Iterable[str] | None = (
            symbols if symbols is not None else positions.get_chemical_symbols()
        )
    else:
        pos = np.asarray(positions, dtype=float)
        eff_symbols = symbols
    if len(pos) == 0:
        return []
    resolved_thickness = (
        covalent_surface_layer_thickness(eff_symbols)
        if thickness is None and eff_symbols is not None
        else (0.0 if thickness is None else float(thickness))
    )
    if not np.isfinite(resolved_thickness) or resolved_thickness < 0.0:
        return []
    coords = pos[:, axis]
    if not np.all(np.isfinite(coords)):
        return []
    cutoff = float(np.max(coords)) - resolved_thickness
    return np.flatnonzero(coords >= cutoff).tolist()
