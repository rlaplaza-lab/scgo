"""MIC-unwrap same-tag atom groups without running constraint projectors."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from scgo.system_types import SystemType, slab_is_search_target
from scgo.utils.geometry_math import find_mic_fast, unwrap_connected_pbc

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


def unwrap_mobile_cluster_pbc(atoms: Atoms) -> None:
    """MIC-unwrap a finite mobile cluster across PBC without splitting moieties."""
    n = len(atoms)
    pbc = atoms.get_pbc()
    if n <= 1 or not bool(np.any(pbc)):
        return
    pos = atoms.get_positions()
    tags = np.asarray(atoms.get_tags())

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

    unwrapped = unwrap_connected_pbc(
        pos,
        atoms.get_cell(),
        pbc,
        units=None if len(units) == n else units,
    )
    if not np.allclose(unwrapped, pos, rtol=0.0, atol=1e-8):
        atoms.set_positions(unwrapped, apply_constraint=False)


def gather_atoms_by_tag(atoms: Atoms, *, skip_tag: int | None = None) -> None:
    """Translate same-tag atoms onto the minimum-image convention.

    This is a kinematic unwrap, not a constraint projection: positions are
    written with ``apply_constraint=False``. ASE ``FixBondLengths`` SHAKE is a
    local-relax projector and must not rewrite operator-built coordinates.

    ``skip_tag`` leaves that tag group in place so a periodic lattice is not
    folded onto one image. Pass :func:`periodic_sheet_tag_to_skip` from GA
    operators.
    """
    pbc = atoms.get_pbc()
    if not bool(np.any(pbc)):
        return
    tags = np.asarray(atoms.get_tags())
    pos = atoms.get_positions()
    cell = atoms.get_cell()
    changed = False
    for tag in np.unique(tags):
        if skip_tag is not None and int(tag) == int(skip_tag):
            continue
        indices = np.flatnonzero(tags == tag)
        if len(indices) <= 1:
            continue
        raw = pos[indices[1:]] - pos[indices[0]]
        vectors, _ = find_mic_fast(raw, cell, pbc)
        new_pos = pos[indices[0]] + vectors
        if not np.allclose(new_pos, pos[indices[1:]], rtol=0.0, atol=1e-12):
            pos[indices[1:]] = new_pos
            changed = True
    if changed:
        atoms.set_positions(pos, apply_constraint=False)
