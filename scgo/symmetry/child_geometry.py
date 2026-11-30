"""Geometry gates for exact-gas crossover and mutation children."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from scgo.initialization.atomic_radii import build_blmin_from_zs
from scgo.initialization.initialization_config import (
    BLMIN_RATIO_DEFAULT,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.analyze import _atomic_numbers_from_atoms, resolve_core_bounds
from scgo.symmetry.assembly import _positions_look_connected
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group
from scgo.utils.geometric_prefilter import fails_fast_geometric_prefilter


def child_geometry_ok(atoms: Atoms, *, start: int, end: int) -> bool:
    """True when the core slice has no hard clash and is covalently connected."""
    core = atoms[start:end]
    if len(core) < 2:
        return True
    zs = _atomic_numbers_from_atoms(core)
    blmin = build_blmin_from_zs(zs, ratio=BLMIN_RATIO_DEFAULT)
    if fails_fast_geometric_prefilter(core, blmin, n_slab=0):
        return False
    return _positions_look_connected(
        zs, core.get_positions(), factor=CONNECTIVITY_FACTOR
    )


def exact_operator_child_ok(operator: Any, atoms: Atoms) -> bool:
    """Geometry gate for exact-gas operators; otherwise always true."""
    system_type = getattr(operator, "symmetry_system_type", None)
    target = normalize_point_group(getattr(operator, "target_point_group", None))
    if system_type is None or target is None or not enforce_exact_symmetry(system_type):
        return True
    start, end = resolve_core_bounds(
        atoms,
        n_slab=int(getattr(operator, "symmetry_n_slab", 0)),
        n_core=getattr(operator, "symmetry_n_core", None),
        adsorbate_definition=getattr(operator, "symmetry_adsorbate_definition", None),
    )
    return child_geometry_ok(atoms, start=start, end=end)
