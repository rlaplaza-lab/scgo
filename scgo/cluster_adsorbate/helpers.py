"""Small shared helpers for cluster+adsorbate code (no system_types imports)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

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
