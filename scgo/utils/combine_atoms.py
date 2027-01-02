"""Shared Atoms combine / surface-geometry helpers."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from ase import Atoms

__all__ = [
    "STALE_DB_KVP_KEYS",
    "STALE_FINAL_KVP_KEYS",
    "concatenate_inherit_cell_pbc",
    "copy_atoms",
    "detach_atoms_info",
    "expand_cubic_cell_to_fit",
    "slab_surface_extreme",
]

STALE_FINAL_KVP_KEYS: tuple[str, ...] = (
    "final_unique_minimum",
    "final_rank",
    "final_written",
)

_STALE_CONCAT_KVP_KEYS: frozenset[str] = frozenset(
    {
        *STALE_FINAL_KVP_KEYS,
        "raw_score",
        "potential_energy",
        "final_id",
        "relaxed",
        "systems_row_id",
        "fitness",
        "fitness_strategy",
        "final_fmax",
        "relax_converged",
        "relaxation_steps",
    }
)

STALE_DB_KVP_KEYS: frozenset[str] = _STALE_CONCAT_KVP_KEYS | frozenset(
    {
        "queued",
        "gaid",
        "origin",
        "generation",
        "ga_eligible",
        "ga_ineligible_reason",
        "non_finite_energy",
        "mutation_operator",
        "extinct",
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
    return out


def expand_cubic_cell_to_fit(atoms: Atoms, margin: float) -> None:
    """Set a cubic cell and center so all atoms lie inside with ``margin`` per-side clearance.

    Mutates ``atoms`` in place. For ``pbc=False`` isolated clusters.
    """
    pos = atoms.get_positions()
    if len(pos) == 0:
        return
    span = float(np.max(pos.max(axis=0) - pos.min(axis=0)))
    side = span + 2.0 * margin
    atoms.set_cell([side, side, side])
    atoms.center()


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
