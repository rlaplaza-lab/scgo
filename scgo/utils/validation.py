"""Shared validation utilities for SCGO algorithms.

This module provides common validation functions to reduce code duplication
across different optimization algorithm implementations.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.data import atomic_numbers

from scgo.exceptions import (
    SCGOValidationError,
)


def validation_context_prefix(context: str | None) -> str:
    """Return ``"{context}: "`` when context is set, else ``""``."""
    return f"{context}: " if context else ""


def validate_atoms(atoms: Atoms) -> None:
    """Validate that atoms is a valid ASE Atoms object.

    Args:
        atoms: Object to validate.

    Raises:
        SCGOValidationError: If atoms is not an Atoms instance.
    """
    if not isinstance(atoms, Atoms):
        raise SCGOValidationError("Input 'atoms' must be an ASE Atoms object.")


def validate_calculator_attached(
    atoms: Atoms,
    algorithm_name: str,
) -> Calculator:
    """Validate that atoms has a calculator attached.

    Args:
        atoms: Atoms object to check.
        algorithm_name: Name of algorithm for error message (e.g., "basin hopping",
            "genetic algorithm").

    Returns:
        The calculator instance.

    Raises:
        SCGOValidationError: If calculator is not attached.
    """
    calculator = atoms.calc
    if calculator is None:
        raise SCGOValidationError(
            f"The input 'atoms' object for {algorithm_name} must have a calculator attached.",
        )
    return calculator


def validate_positive(name: str, value: float, strict: bool = False) -> None:
    """Validate that a numeric value is positive.

    Args:
        name: Name of parameter for error message.
        value: Value to validate.
        strict: If True, value must be > 0. If False, value must be >= 0.

    Raises:
        SCGOValidationError: If value is not a finite real number or is not
            positive (or negative when ``strict`` is False).
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise SCGOValidationError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    if not isinstance(value, int) and not math.isfinite(float(value)):
        raise SCGOValidationError(f"{name} must be finite, got {value}")
    if strict and not (value > 0):
        raise SCGOValidationError(f"{name} must be positive, got {value}")
    if not strict and not (value >= 0):
        raise SCGOValidationError(f"{name} must be non-negative, got {value}")


def normalize_atom_index(index: int, n_atoms: int, *, context: str = "Atom") -> int:
    """Resolve an atom index in ``[-n_atoms, n_atoms)`` to ``[0, n_atoms)``.

    Out-of-range indices raise :class:`~scgo.exceptions.SCGOValidationError`
    instead of silently wrapping via modulo.
    """
    idx = as_int_like(f"{context} index", index)
    if idx < 0:
        idx += n_atoms
    if idx < 0 or idx >= n_atoms:
        raise SCGOValidationError(
            f"{context} index {index} out of range for structure with {n_atoms} atoms"
        )
    return idx


def extract_fixatoms_indices(atoms: Atoms) -> set[int]:
    """Return normalized ``0 <= idx < len(atoms)`` indices frozen by ``FixAtoms``."""
    n = len(atoms)
    if n == 0:
        return set()
    out: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, ASEFixAtoms):
            for raw_idx in constraint.get_indices():
                out.add(normalize_atom_index(int(raw_idx), n, context="FixAtoms"))
    return out


def validate_in_range(
    name: str,
    value: float,
    min_val: float,
    max_val: float,
) -> None:
    """Validate that a value is within a specified range.

    Args:
        name: Name of parameter for error message.
        value: Value to validate.
        min_val: Minimum allowed value (inclusive).
        max_val: Maximum allowed value (inclusive).

    Raises:
        SCGOValidationError: If value is outside the range.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise SCGOValidationError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    if not (min_val <= value <= max_val):
        raise SCGOValidationError(
            f"{name} must be between {min_val} and {max_val}, got {value}",
        )


def validate_integer(name: str, value: Any, strict: bool = True) -> None:
    """Validate that a value is an integer.

    Args:
        name: Name of parameter for error message.
        value: Value to validate.
        strict: If True, must be an integral type (non-bool). If False, allows
            finite int-like floats (e.g., 5.0).

    Raises:
        SCGOValidationError: If value is not an integer.
    """
    if strict:
        try:
            validate_int_bounds(name, value)
        except SCGOValidationError as exc:
            raise SCGOValidationError(
                f"Input '{name}' must be an integer, got {type(value).__name__}"
            ) from exc
        return
    if isinstance(value, (bool, np.bool_)):
        raise SCGOValidationError(
            f"Input '{name}' must be an integer, got {type(value).__name__}"
        )
    if isinstance(value, numbers.Integral):
        return
    if not (
        isinstance(value, numbers.Real)
        and math.isfinite(float(value))
        and float(value).is_integer()
    ):
        raise SCGOValidationError(
            f"Input '{name}' must be an integer, got {type(value).__name__}"
        )


def validate_int_bounds(
    name: str,
    value: Any,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """Validate that ``value`` is a non-bool integer within optional bounds."""
    if min_val == 0 and max_val is None:
        desc = "a non-negative integer"
    elif min_val == 1 and max_val is None:
        desc = "a positive integer"
    else:
        desc = "an integer"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise SCGOValidationError(f"{name} must be {desc}, got {value!r}")
    out = int(value)
    if min_val is not None and out < min_val:
        if min_val in (0, 1) and max_val is None:
            raise SCGOValidationError(f"{name} must be {desc}, got {value!r}")
        raise SCGOValidationError(f"{name} must be >= {min_val}, got {value!r}")
    if max_val is not None and out > max_val:
        raise SCGOValidationError(f"{name} must be <= {max_val}, got {value!r}")
    return out


def validate_surface_normal_axis(axis: int) -> int:
    """Require ``surface_normal_axis`` to be an integer 0, 1, or 2."""
    try:
        return validate_int_bounds("surface_normal_axis", axis, min_val=0, max_val=2)
    except SCGOValidationError as exc:
        raise SCGOValidationError(
            f"surface_normal_axis must be an integer 0, 1, or 2, got {axis!r}"
        ) from exc


def as_int_like(label: str, value: Any) -> int:
    """Coerce ``value`` to ``int`` or raise :class:`SCGOValidationError`."""
    if isinstance(value, (bool, np.bool_)):
        raise SCGOValidationError(f"{label} must be int-like, got {value!r}")
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        as_float = float(value)
        if not math.isfinite(as_float) or not as_float.is_integer():
            raise SCGOValidationError(f"{label} must be int-like, got {value!r}")
        return int(as_float)
    try:
        return int(value)
    except (TypeError, ValueError) as e:
        raise SCGOValidationError(f"{label} must be int-like, got {value!r}") from e


def validate_in_choices(
    name: str,
    value: Any,
    choices: list[str] | tuple[str, ...],
) -> None:
    """Validate that a value is one of the allowed choices.

    Args:
        name: Name of parameter for error message.
        value: Value to validate.
        choices: List or tuple of allowed string values.

    Raises:
        SCGOValidationError: If value is not in choices.
    """
    if value not in choices:
        choices_str = ", ".join(f"'{c}'" for c in choices)
        raise SCGOValidationError(
            f"{name} must be one of {choices_str}, got '{value}'",
        )


def validate_element_symbol(symbol: Any, *, label: str = "composition") -> str:
    """Validate that ``symbol`` is a real chemical element symbol (Z > 0)."""
    if not isinstance(symbol, str):
        raise SCGOValidationError(f"{label} must contain only string element symbols")
    if not symbol.strip():
        raise SCGOValidationError(
            f"{label} must not contain empty or whitespace-only symbols"
        )
    if "/" in symbol or "\\" in symbol or ".." in symbol or "\x00" in symbol:
        raise SCGOValidationError(f"{label} contains unsafe symbol {symbol!r}")
    if atomic_numbers.get(symbol, 0) <= 0:
        raise SCGOValidationError(f"{label} contains unknown element {symbol!r}")
    return symbol


def validate_composition(
    composition: Any,
    allow_empty: bool = False,
    allow_tuple: bool = False,
) -> None:
    """Validate that composition is a valid list/tuple of atomic symbols.

    Args:
        composition: Composition to validate.
        allow_empty: If True, empty composition is valid. If False, raises
            SCGOValidationError.
        allow_tuple: If True, accepts both list and tuple. If False, only
            accepts list.

    Raises:
        SCGOValidationError: If composition is None, is not a list/tuple, is
            empty (when allow_empty=False), or contains non-string elements.
    """
    if composition is None:
        raise SCGOValidationError("composition cannot be None")

    valid_types = (list, tuple) if allow_tuple else (list,)
    if not isinstance(composition, valid_types):
        type_names = "list or tuple" if allow_tuple else "list"
        raise SCGOValidationError(
            f"composition must be a {type_names} of atomic symbols, got {type(composition).__name__}",
        )

    if not allow_empty and not composition:
        raise SCGOValidationError(
            "Composition cannot be empty. "
            "Provide a list of atomic symbols, e.g., ['Pt', 'Pt', 'Pt'] for Pt₃.",
        )

    for symbol in composition:
        validate_element_symbol(symbol, label="composition")


def validate_safe_path_segment(value: Any, label: str) -> str:
    """Require ``value`` to be a non-empty single path basename without traversal or separators."""
    if not isinstance(value, str):
        raise SCGOValidationError(
            f"Invalid {label}: must be a string, got {type(value).__name__}"
        )
    if (
        not value
        or not value.strip()
        or value.strip() in (".", "..")
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise SCGOValidationError(
            f"Invalid {label}: must be a safe single basename, got {value!r}"
        )
    return value
