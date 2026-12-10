"""Geometry gates for exact-gas crossover and mutation children."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from scipy.spatial.distance import pdist

from scgo.initialization.atomic_radii import get_covalent_radius_by_z
from scgo.initialization.initialization_config import (
    CLASH_HARD_CAP_FACTOR,
    CONNECTIVITY_FACTOR,
)
from scgo.symmetry.analyze import _atomic_numbers_from_atoms, resolve_core_bounds
from scgo.symmetry.policy import enforce_exact_symmetry, normalize_point_group


def _is_graph_connected(n: int, edge_i: np.ndarray, edge_j: np.ndarray) -> bool:
    """True if ``n`` nodes form a single connected component under the given edges."""
    if n <= 1:
        return True
    if len(edge_i) < n - 1:
        return False
    parent = list(range(n))
    components = n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i_raw, j_raw in zip(edge_i.tolist(), edge_j.tolist(), strict=True):
        ri = find(i_raw)
        rj = find(j_raw)
        if ri != rj:
            parent[rj] = ri
            components -= 1
            if components == 1:
                return True
    return components == 1


def child_geometry_ok(atoms: Atoms, *, start: int, end: int) -> bool:
    """True when the core slice has no hard clash and is covalently connected."""
    n = end - start
    if n < 2:
        return True
    core = atoms[start:end]
    zs = _atomic_numbers_from_atoms(core)
    pos = np.asarray(core.get_positions(), dtype=np.float64)
    if not np.all(np.isfinite(pos)):
        return False
    radii = np.asarray([get_covalent_radius_by_z(z) for z in zs], dtype=np.float64)
    iu, ju = np.triu_indices(n, k=1)
    dists = pdist(pos)
    r_sum = radii[iu] + radii[ju]
    if bool(np.any(dists < r_sum * CLASH_HARD_CAP_FACTOR)):
        return False
    bonded = dists <= r_sum * CONNECTIVITY_FACTOR
    return _is_graph_connected(n, iu[bonded], ju[bonded])


def exact_operator_child_ok(operator: object, atoms: Atoms) -> bool:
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
