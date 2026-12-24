"""Shared Atoms combine / surface-geometry helpers."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy

import numpy as np
from ase import Atoms

from scgo.initialization.atomic_radii import covalent_surface_layer_thickness
from scgo.utils.geometry_math import random_rotation_matrix

__all__ = [
    "concatenate_inherit_cell_pbc",
    "copy_atoms",
    "detach_atoms_info",
    "random_rotation_matrix",
    "slab_surface_extreme",
    "top_layer_indices",
]


_STALE_CONCAT_KVP_KEYS: frozenset[str] = frozenset(
    {
        "raw_score",
        "potential_energy",
        "final_id",
        "relaxed",
        "final_unique_minimum",
        "final_rank",
        "final_written",
        "systems_row_id",
        "fitness",
        "fitness_strategy",
        "final_fmax",
        "relax_converged",
        "relaxation_steps",
    }
)


def detach_atoms_info(atoms: Atoms) -> Atoms:
    """Detach ``info`` and nested ``key_value_pairs``/``data`` dicts in place."""
    atoms.info = dict(atoms.info)
    kvp = atoms.info.get("key_value_pairs")
    if isinstance(kvp, dict):
        atoms.info["key_value_pairs"] = dict(kvp)
    data = atoms.info.get("data")
    if isinstance(data, dict):
        atoms.info["data"] = deepcopy(data)
    return atoms


def copy_atoms(atoms: Atoms) -> Atoms:
    """Copy ``Atoms`` with nested ``info['key_value_pairs']`` and ``info['data']`` detached."""
    return detach_atoms_info(atoms.copy())


def concatenate_inherit_cell_pbc(base: Atoms, mobile: Atoms) -> Atoms:
    """Concatenate ``base`` then ``mobile``; inherit cell and PBC from ``base``."""
    out = copy_atoms(base)
    out.info.pop("fitness", None)
    out.info.pop("fitness_strategy", None)
    kvp = out.info.get("key_value_pairs")
    if isinstance(kvp, dict):
        for key in _STALE_CONCAT_KVP_KEYS:
            kvp.pop(key, None)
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
