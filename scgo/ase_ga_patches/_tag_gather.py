"""MIC-unwrap same-tag atom groups without running constraint projectors."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

from scgo.system_types import SystemType, slab_is_search_target

__all__ = [
    "gather_atoms_by_tag",
    "periodic_sheet_tag_to_skip",
    "unwrap_mobile_cluster_pbc",
]


def periodic_sheet_tag_to_skip(system_type: SystemType) -> int | None:
    """Return the tag that must not be MIC-gathered, or ``None``.

    Tag 0 in the GA ``n_top`` slice is a periodic sheet only when the slab
    itself is the search target. For ``surface_cluster`` the same tag is the
    finite nanoparticle core and *must* be gathered so fragments unwrap.
    """
    return 0 if slab_is_search_target(system_type) else None


def unwrap_mobile_cluster_pbc(
    atoms: Atoms, *, min_fractional_span: float = 0.0
) -> None:
    """MIC-unwrap a finite mobile cluster across PBC without splitting moieties."""
    n = len(atoms)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    if n <= 1 or not bool(np.any(pbc)):
        return
    if min_fractional_span > 0.0:
        scaled = atoms.get_scaled_positions(wrap=False)
        pbc_axes = [k for k in range(3) if pbc[k]]
        if not any(
            float(np.ptp(scaled[:, k])) >= float(min_fractional_span) for k in pbc_axes
        ):
            return
    pos = atoms.get_positions()
    tags = np.asarray(atoms.get_tags())
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()

    units: list[np.ndarray] = []
    seen_multi_tags: set[int] = set()
    for idx in range(n):
        tag = int(tags[idx])
        if tag != 0:
            if tag in seen_multi_tags:
                continue
            group = np.flatnonzero(tags == tag)
            if len(group) > 1:
                seen_multi_tags.add(tag)
                units.append(group)
                continue
        units.append(np.array([idx], dtype=int))

    if len(units) <= 1:
        return

    visited = [0]
    unvisited = list(range(1, len(units)))
    changed = False
    while unvisited:
        visited_atoms = np.concatenate([units[u] for u in visited])
        unvisited_atoms = np.concatenate([units[v] for v in unvisited])
        raw_deltas = pos[unvisited_atoms][None, :, :] - pos[visited_atoms][:, None, :]
        mic_flat, dist_flat = find_mic(raw_deltas.reshape(-1, 3), cell, pbc)
        best_flat = int(np.argmin(dist_flat))
        i_vis, j_unvis = np.unravel_index(
            best_flat, (len(visited_atoms), len(unvisited_atoms))
        )
        target_atom = int(unvisited_atoms[int(j_unvis)])
        raw_vec = raw_deltas[int(i_vis), int(j_unvis)]
        mic_vec = np.asarray(mic_flat[best_flat], dtype=float)
        shift = mic_vec - raw_vec

        chosen_pos = next(
            k for k, u_idx in enumerate(unvisited) if target_atom in units[u_idx]
        )
        chosen_unit = unvisited.pop(chosen_pos)
        if float(np.linalg.norm(shift)) > 1e-8:
            pos[units[chosen_unit]] += shift
            changed = True
        visited.append(chosen_unit)

    if changed:
        atoms.set_positions(pos, apply_constraint=False)


def gather_atoms_by_tag(atoms: Atoms, *, skip_tag: int | None = None) -> None:
    """Translate same-tag atoms onto the minimum-image convention.

    This is a kinematic unwrap, not a constraint projection: positions are
    written with ``apply_constraint=False``. ASE ``FixBondLengths`` SHAKE is a
    local-relax projector and must not rewrite operator-built coordinates.

    ``skip_tag`` leaves that tag group in place so a periodic lattice is not
    folded onto one image. Pass :func:`periodic_sheet_tag_to_skip` from GA
    operators.
    """
    tags = np.asarray(atoms.get_tags())
    pos = atoms.get_positions()
    for tag in np.unique(tags):
        if skip_tag is not None and int(tag) == int(skip_tag):
            continue
        indices = np.flatnonzero(tags == tag)
        if len(indices) <= 1:
            continue
        vectors = atoms.get_distances(
            int(indices[0]), indices[1:], mic=True, vector=True
        )
        pos[indices[1:]] = pos[indices[0]] + vectors
    atoms.set_positions(pos, apply_constraint=False)
