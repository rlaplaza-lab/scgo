"""Small shared helpers for cluster+adsorbate code (no system_types imports)."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeGuard

import numpy as np
from ase import Atoms

from scgo.exceptions import SCGOValidationError

if TYPE_CHECKING:
    from scgo.system_types import AdsorbateDefinition


def is_int_not_bool(value: object) -> TypeGuard[numbers.Integral]:
    """Return True for Python/NumPy integers while excluding booleans."""
    return isinstance(value, numbers.Integral) and not isinstance(
        value, (bool, np.bool_)
    )


def validate_anchor_index(
    anchor: object,
    *,
    label: str = "anchor",
) -> int:
    """Validate a non-negative integer fragment anchor index."""
    if not is_int_not_bool(anchor):
        raise SCGOValidationError(f"{label} must be a non-negative int, got {anchor!r}")
    anchor_int = int(anchor)
    if anchor_int < 0:
        raise SCGOValidationError(f"{label} must be non-negative, got {anchor_int!r}")
    return anchor_int


def validate_bond_axis(
    bond_axis: object,
    *,
    label: str = "bond_axis",
) -> tuple[int, int]:
    """Validate a 2-tuple/list of distinct non-negative integer atom indices."""
    if (
        isinstance(bond_axis, (str, bytes))
        or not isinstance(bond_axis, Sequence)
        or len(bond_axis) != 2
        or not all(is_int_not_bool(x) for x in bond_axis)
    ):
        raise SCGOValidationError(
            f"{label} must be a list or tuple of two distinct non-negative int "
            f"indices, got {bond_axis!r}"
        )
    ia, ja = int(bond_axis[0]), int(bond_axis[1])
    if ia < 0 or ja < 0:
        raise SCGOValidationError(
            f"{label} indices must be non-negative, got {bond_axis!r}"
        )
    if ia == ja:
        raise SCGOValidationError(
            f"{label} must specify two distinct indices, got {bond_axis!r}"
        )
    return ia, ja


def resolve_fragment_anchor_and_bond_axis(
    adsorbate_definition: AdsorbateDefinition,
) -> tuple[int, tuple[int, int] | None]:
    """Return fragment anchor index and optional bond-axis pair from adsorbate metadata.

    An omitted axis stays ``None`` here. Placement then infers one when the
    anchor has a single bonded neighbor.
    """
    anchor = adsorbate_definition.fragment_anchor_index
    anchor_int = int(anchor) if anchor is not None else 0
    bond_axis = adsorbate_definition.fragment_bond_axis
    resolved_axis: tuple[int, int] | None = (
        (int(bond_axis[0]), int(bond_axis[1])) if bond_axis is not None else None
    )
    return anchor_int, resolved_axis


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
    anchor_int = validate_anchor_index(anchor, label="anchor")
    eff_anchor = anchor_int if anchor_int < n_frag else 0

    eff_bond_axis: tuple[int, int] | None = None
    if bond_axis is not None:
        ia, ja = validate_bond_axis(bond_axis, label="bond_axis")
        if n_frag >= 2 and ia < n_frag and ja < n_frag:
            eff_bond_axis = (ia, ja)
    return eff_anchor, eff_bond_axis


def parse_positive_fragment_lengths(
    raw: object,
    *,
    label: str = "adsorbate_fragment_lengths",
    allow_empty: bool = False,
    strict_types: bool = True,
) -> list[int]:
    """Return positive fragment lengths from an adsorbate_definition field.

    Raises:
        SCGOValidationError: If *raw* is not a non-string sequence or contains
            any non-integer, boolean, or non-positive entry, or is empty (when
            ``allow_empty`` is False).
    """
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise SCGOValidationError(
            f"{label} must be a sequence of positive ints, got {type(raw).__name__}"
        )
    lengths: list[int] = []
    for idx, item in enumerate(raw):
        if not is_int_not_bool(item):
            if not strict_types:
                continue
            raise SCGOValidationError(
                f"{label}[{idx}] must be a positive int, got {type(item).__name__}"
            )
        val = int(item)
        if val <= 0:
            raise SCGOValidationError(
                f"{label}[{idx}] must be > 0 (positive), got {val}"
            )
        lengths.append(val)
    if not lengths and not allow_empty:
        raise SCGOValidationError(f"{label} must contain positive integers")
    return lengths
