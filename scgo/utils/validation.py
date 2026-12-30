"""Shared validation utilities for SCGO algorithms.

This module provides common validation functions to reduce code duplication
across different optimization algorithm implementations.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths
from ase.data import atomic_numbers

from scgo.exceptions import (
    SCGOValidationError,
)


def validation_context_prefix(context: str | None) -> str:
    """Return ``"{context}: "`` when context is set, else ``""``."""
    return f"{context}: " if context else ""


def validate_atoms(atoms: Atoms) -> None:
    """Validate that ``atoms`` is an ASE ``Atoms`` instance."""
    if not isinstance(atoms, Atoms):
        raise SCGOValidationError("Input 'atoms' must be an ASE Atoms object.")


def validate_calculator_attached(
    atoms: Atoms,
    algorithm_name: str,
) -> Calculator:
    """Return ``atoms.calc`` or raise if no calculator is attached."""
    calculator = atoms.calc
    if calculator is None:
        raise SCGOValidationError(
            f"The input 'atoms' object for {algorithm_name} must have a calculator attached.",
        )
    return calculator


def _require_real(name: str, value: Any) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise SCGOValidationError(
            f"{name} must be a real number, got {type(value).__name__}"
        )


def validate_positive(name: str, value: float, strict: bool = False) -> None:
    """Validate that ``value`` is a finite real number (> 0 if ``strict``, else >= 0)."""
    _require_real(name, value)
    if not isinstance(value, int):
        try:
            is_fin = math.isfinite(float(value))
        except (OverflowError, ValueError) as exc:
            raise SCGOValidationError(f"{name} must be finite, got {value}") from exc
        if not is_fin:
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


def extract_fixbondlengths_pairs(
    atoms: Atoms, *, dedupe: bool = True
) -> list[tuple[int, int]]:
    """Return validated ``(i, j)`` atom pairs constrained by ``FixBondLengths``."""
    n = len(atoms)
    if n == 0:
        return []
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, ASEFixBondLengths):
            raw_pairs = getattr(constraint, "pairs", None)
            if raw_pairs is None:
                continue
            for pair in raw_pairs:
                if (
                    isinstance(pair, (str, bytes))
                    or isinstance(pair, np.ndarray)
                    and pair.ndim != 1
                ):
                    raise SCGOValidationError(
                        f"FixBondLengths pair must be a 1D pair of indices, got {pair!r}"
                    )
                try:
                    pair_len = len(pair)
                except TypeError as exc:
                    raise SCGOValidationError(
                        f"FixBondLengths pair must have length 2, got {pair!r}"
                    ) from exc
                if pair_len != 2:
                    raise SCGOValidationError(
                        f"FixBondLengths pair must have length 2, got {pair!r}"
                    )
                a = normalize_atom_index(pair[0], n, context="FixBondLengths")
                b = normalize_atom_index(pair[1], n, context="FixBondLengths")
                if a == b:
                    raise SCGOValidationError(
                        f"FixBondLengths self-bond ({a}, {b}) is invalid"
                    )
                canon = (a, b) if a < b else (b, a)
                if dedupe:
                    if canon in seen:
                        continue
                    seen.add(canon)
                pairs.append(canon)
    return pairs


def format_symbols_preview(symbols: Sequence[str], *, limit: int = 12) -> str:
    """Format a compact preview of element symbols truncated to ``limit`` entries."""
    head = list(symbols[:limit])
    return f"{head}{'...' if len(symbols) > limit else ''}"


def validate_in_range(
    name: str,
    value: float,
    min_val: float,
    max_val: float,
) -> None:
    """Validate that ``value`` is a real number in ``[min_val, max_val]``."""
    _require_real(name, value)
    if not (min_val <= value <= max_val):
        raise SCGOValidationError(
            f"{name} must be between {min_val} and {max_val}, got {value}",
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
    if isinstance(value, numbers.Rational):
        if value.denominator != 1:
            raise SCGOValidationError(f"{label} must be int-like, got {value!r}")
        return int(value.numerator)
    if isinstance(value, numbers.Real):
        try:
            as_float = float(value)
        except (OverflowError, ValueError) as exc:
            raise SCGOValidationError(
                f"{label} must be int-like, got {value!r}"
            ) from exc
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
    """Validate that ``value`` is one of ``choices``."""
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
    """Validate that ``composition`` is a list (or tuple if allowed) of valid element symbols."""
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


_WINDOWS_RESERVED_BASENAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_FORBIDDEN_PATH_CHARS: frozenset[str] = frozenset('<>:"|')
_GLOB_PATH_CHARS: frozenset[str] = frozenset("*?[]")


def validate_safe_path_segment(
    value: Any,
    label: str,
    *,
    disallow_double_dot: bool = False,
    disallow_glob_chars: bool = False,
) -> str:
    """Require ``value`` to be a non-empty single path basename without traversal or separators."""
    if not isinstance(value, str):
        raise SCGOValidationError(
            f"Invalid {label}: must be a string, got {type(value).__name__}"
        )
    stripped = value.strip()
    stem_upper = value.split(".", 1)[0].upper()
    if (
        not stripped
        or stripped != value
        or stripped in {".", ".."}
        or value.startswith("-")
        or value.endswith(".")
        or (disallow_double_dot and ".." in value)
        or "/" in value
        or "\\" in value
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or any(ch in _FORBIDDEN_PATH_CHARS for ch in value)
        or (disallow_glob_chars and any(ch in _GLOB_PATH_CHARS for ch in value))
        or stem_upper in _WINDOWS_RESERVED_BASENAMES
    ):
        raise SCGOValidationError(
            f"Invalid {label}: must be a safe single basename, got {value!r}"
        )
    return value
