"""Rigid-body restoration for adsorbate fragments with frozen internal geometry."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms

from scgo.cluster_adsorbate.constraints import (
    attach_adsorbate_internal_geometry_constraints,
)
from scgo.cluster_adsorbate.helpers import parse_positive_fragment_lengths
from scgo.exceptions import SCGOValidationError
from scgo.system_types import (
    AdsorbateDefinition,
    AdsorbateFragmentInput,
    resolve_adsorbate_fragments,
)
from scgo.utils.geometry_math import kabsch_rotation, mic_displacement


def _kabsch_place_template(template: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Place ``template`` onto ``target`` preserving target centroid and orientation."""
    if len(template) != len(target):
        raise SCGOValidationError("template and target must have the same length")
    if len(template) == 1:
        return target.copy()

    template_centered = template - template.mean(axis=0)
    target_com = target.mean(axis=0)
    rotation = kabsch_rotation(target - target_com, template_centered)
    return (template_centered @ rotation.T) + target_com


def restore_rigid_adsorbate_fragments(
    atoms: Atoms,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition,
    fragment_templates: Sequence[Atoms],
) -> None:
    """Reset adsorbate internal coordinates to templates in-place.

    Each fragment keeps its current center and best-fit rigid orientation.
    """
    n_slab_int = int(n_slab)
    if n_slab_int < 0:
        raise SCGOValidationError(f"n_slab must be non-negative, got {n_slab_int}")
    core_symbols = adsorbate_definition.core_symbols
    lengths = parse_positive_fragment_lengths(
        adsorbate_definition.adsorbate_fragment_lengths
    )
    if len(lengths) != len(fragment_templates):
        raise SCGOValidationError(
            "fragment_templates length "
            f"({len(fragment_templates)}) does not match "
            f"adsorbate_fragment_lengths ({lengths})"
        )

    ads_start = n_slab_int + len(core_symbols)
    expected_atoms = ads_start + sum(lengths)
    if expected_atoms != len(atoms):
        raise SCGOValidationError(
            f"Expected {expected_atoms} atoms "
            f"(n_slab={n_slab_int}, n_core={len(core_symbols)}, fragments={lengths}), "
            f"got {len(atoms)}"
        )

    positions = atoms.get_positions()
    use_pbc = bool(np.any(atoms.pbc))
    offset = 0
    for frag_len, template in zip(lengths, fragment_templates, strict=True):
        start = ads_start + offset
        end = start + frag_len
        template_pos = np.asarray(template.get_positions(), dtype=float)
        current = np.asarray(positions[start:end], dtype=float)
        if use_pbc and len(current) > 1:
            unwrapped = current.copy()
            origin = current[0]
            for k in range(1, len(current)):
                unwrapped[k] = origin + mic_displacement(
                    origin, current[k], atoms.cell, atoms.pbc
                )
            current = unwrapped
        positions[start:end] = _kabsch_place_template(template_pos, current)
        offset += frag_len
    atoms.set_positions(positions, apply_constraint=False)


def enforce_frozen_adsorbate_geometry(
    atoms: Atoms,
    *,
    n_slab: int,
    adsorbate_definition: AdsorbateDefinition | None,
    fragment_templates: AdsorbateFragmentInput | None,
    reattach_constraints: bool = False,
) -> None:
    """Snap adsorbate fragments back to templates and optionally reattach constraints."""
    if adsorbate_definition is None or fragment_templates is None:
        return

    fragments = resolve_adsorbate_fragments(
        fragment_templates,
        adsorbate_definition,
        context="enforce_frozen_adsorbate_geometry",
    )
    restore_rigid_adsorbate_fragments(
        atoms,
        n_slab=n_slab,
        adsorbate_definition=adsorbate_definition,
        fragment_templates=fragments,
    )
    if reattach_constraints:
        attach_adsorbate_internal_geometry_constraints(
            atoms,
            n_slab=n_slab,
            adsorbate_definition=adsorbate_definition,
        )
