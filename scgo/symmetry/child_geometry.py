"""Geometry gates for exact-gas crossover and mutation children."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from scipy.spatial.distance import pdist

from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.geometry_helpers import union_find_components
from scgo.initialization.initialization_config import (
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.policy import enforce_exact_symmetry, resolve_active_point_group
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_thresholds_for_pairs,
    effective_clash_factor,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import triu_indices_cached


def _is_graph_connected(n: int, edge_i: np.ndarray, edge_j: np.ndarray) -> bool:
    """True if ``n`` nodes form a single connected component under the given edges."""
    if n <= 1:
        return True
    if len(edge_i) < n - 1:
        return False
    return len(union_find_components(n, edge_i, edge_j)) <= 1


def positions_geometry_ok(
    pos: np.ndarray,
    zs: list[int] | np.ndarray,
    symbols: list[str],
    *,
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = CONNECTIVITY_FACTOR,
) -> bool:
    """True when ``pos`` has no hard clash and is covalently connected."""
    n = len(pos)
    if n < 2:
        return True
    arr = np.asarray(pos, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return False
    radii = np.asarray([get_covalent_radius_by_z(int(z)) for z in zs], dtype=np.float64)
    iu, ju = triu_indices_cached(n)
    dists = pdist(arr)
    r_sum = radii[iu] + radii[ju]
    clash_scale = effective_clash_factor(float(clash_factor))
    if bool(np.any(dists < r_sum * clash_scale)):
        return False
    cf = CONNECTIVITY_FACTOR if connectivity_factor is None else connectivity_factor
    cf_norm = normalize_connectivity_factor(cf)
    bond_limits = bond_thresholds_for_pairs(radii, symbols, iu, ju, cf_norm)
    bonded = dists <= bond_limits
    return _is_graph_connected(n, iu[bonded], ju[bonded])


def child_geometry_ok(
    atoms: Atoms,
    *,
    start: int,
    end: int,
    clash_factor: float = CLASH_HARD_CAP_FACTOR,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None = CONNECTIVITY_FACTOR,
) -> bool:
    """True when the core slice has no hard clash and is covalently connected."""
    n = end - start
    if n < 2:
        return True
    from scgo.symmetry.analyze import _atomic_numbers_from_atoms

    core = atoms[start:end]
    return positions_geometry_ok(
        core.get_positions(),
        _atomic_numbers_from_atoms(core),
        core.get_chemical_symbols(),
        clash_factor=clash_factor,
        connectivity_factor=connectivity_factor,
    )


def exact_operator_child_ok(operator: object, atoms: Atoms) -> bool:
    """Geometry gate for exact-gas operators; otherwise always true."""
    system_type = getattr(operator, "symmetry_system_type", None)
    target = resolve_active_point_group(getattr(operator, "target_point_group", None))
    if system_type is None or target is None or not enforce_exact_symmetry(system_type):
        return True
    from scgo.symmetry.analyze import resolve_core_bounds

    start, end = resolve_core_bounds(
        atoms,
        n_slab=int(getattr(operator, "symmetry_n_slab", 0)),
        n_core=getattr(operator, "symmetry_n_core", None),
        adsorbate_definition=getattr(operator, "symmetry_adsorbate_definition", None),
    )
    cf = getattr(operator, "connectivity_factor", CONNECTIVITY_FACTOR)
    if cf is None:
        cf = CONNECTIVITY_FACTOR
    return child_geometry_ok(
        atoms,
        start=start,
        end=end,
        clash_factor=CLASH_HARD_CAP_FACTOR,
        connectivity_factor=cf,
    )
