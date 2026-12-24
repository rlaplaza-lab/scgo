"""Small shared helpers for cluster+adsorbate code (no system_types imports)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError

if TYPE_CHECKING:
    from scgo.system_types import AdsorbateDefinition


def resolve_fragment_anchor_and_bond_axis(
    adsorbate_definition: AdsorbateDefinition,
) -> tuple[int, tuple[int, int] | None]:
    """Return fragment anchor index and optional bond-axis pair from adsorbate metadata.

    An omitted axis stays ``None`` here. Placement then infers one when the
    anchor has a single bonded neighbor.
    """
    anchor = adsorbate_definition.fragment_anchor_index
    anchor = int(anchor) if anchor is not None else 0
    bond_axis = adsorbate_definition.fragment_bond_axis
    resolved_axis: tuple[int, int] | None = (
        (int(bond_axis[0]), int(bond_axis[1])) if bond_axis is not None else None
    )
    return anchor, resolved_axis


def resolve_fragment_local_anchor_and_bond_axis(
    fragment: Atoms,
    anchor: int,
    bond_axis: tuple[int, int] | list[int] | None,
) -> tuple[int, tuple[int, int] | None]:
    """Resolve ``anchor`` and ``bond_axis`` for ``fragment`` in heterogeneous fragment lists.

    Rejects empty fragments, negative/boolean anchor indices, and structurally
    invalid bond-axis specs (wrong length, non-integer/boolean, negative, or
    equal indices). Only falls back (``eff_anchor = 0`` / ``eff_bond_axis = None``)
    when valid non-negative indices exceed ``len(fragment)`` for a genuinely
    shorter fragment.
    """
    n_frag = len(fragment)
    if n_frag == 0:
        raise SCGOValidationError("fragment must contain at least one atom")
    if isinstance(anchor, bool) or not isinstance(anchor, (int, np.integer)):
        raise SCGOValidationError(
            f"anchor must be a non-negative integer, got {anchor!r}"
        )
    anchor_int = int(anchor)
    if anchor_int < 0:
        raise SCGOValidationError(f"anchor must be non-negative, got {anchor_int}")
    eff_anchor = anchor_int if anchor_int < n_frag else 0

    eff_bond_axis: tuple[int, int] | None = None
    if bond_axis is not None:
        if (
            isinstance(bond_axis, (str, bytes))
            or not isinstance(bond_axis, Sequence)
            or len(bond_axis) != 2
            or any(
                isinstance(x, bool) or not isinstance(x, (int, np.integer))
                for x in bond_axis
            )
        ):
            raise SCGOValidationError(
                f"bond_axis must be a pair of distinct non-negative integers, got {bond_axis!r}"
            )
        ia, ja = int(bond_axis[0]), int(bond_axis[1])
        if ia < 0 or ja < 0 or ia == ja:
            raise SCGOValidationError(
                f"bond_axis must be a pair of distinct non-negative integers, got {bond_axis!r}"
            )
        if n_frag >= 2 and ia < n_frag and ja < n_frag:
            eff_bond_axis = (ia, ja)
    return eff_anchor, eff_bond_axis


def parse_positive_fragment_lengths(raw: object) -> list[int]:
    """Return positive fragment lengths from an adsorbate_definition field.

    Raises:
        SCGOValidationError: If *raw* is not a non-string sequence or contains
            any non-integer, boolean, or non-positive entry, or is empty.
    """
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise SCGOValidationError(
            "adsorbate_fragment_lengths must be a sequence of positive ints, "
            f"got {type(raw).__name__}"
        )
    lengths: list[int] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise SCGOValidationError(
                f"adsorbate_fragment_lengths[{idx}] must be a positive int, "
                f"got {type(item).__name__}"
            )
        val = int(item)
        if val <= 0:
            raise SCGOValidationError(
                f"adsorbate_fragment_lengths[{idx}] must be > 0, got {val}"
            )
        lengths.append(val)
    if not lengths:
        raise SCGOValidationError(
            "adsorbate_fragment_lengths must contain positive integers"
        )
    return lengths
