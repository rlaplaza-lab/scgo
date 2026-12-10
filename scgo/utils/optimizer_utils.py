"""Optimizer utilities for ASE optimizer class resolution.

This module provides utility functions for converting optimizer string names
to their corresponding ASE optimizer classes, eliminating duplicate code.
"""

from __future__ import annotations

from ase.optimize import BFGS, FIRE, LBFGS

from scgo.exceptions import (
    SCGOValidationError,
)

OPTIMIZERS = {
    "FIRE": FIRE,
    "BFGS": BFGS,
    "LBFGS": LBFGS,
}


def get_optimizer_class(optimizer_name: str) -> type:
    """Convert optimizer string name to ASE optimizer class.

    Args:
        optimizer_name: String name of the optimizer ("FIRE", "BFGS", "LBFGS").
            Case-insensitive.

    Returns:
        The corresponding ASE optimizer class.

    Raises:
        SCGOValidationError: If optimizer_name is None or not supported.
    """
    if optimizer_name is None:
        raise SCGOValidationError("optimizer_name cannot be None")
    if not isinstance(optimizer_name, str):
        raise SCGOValidationError(
            f"optimizer_name must be a string, got {type(optimizer_name).__name__}"
        )

    # Map optimizer names to classes
    optimizer_upper = optimizer_name.strip().upper()
    if optimizer_upper not in OPTIMIZERS:
        supported = ", ".join(OPTIMIZERS.keys())
        raise SCGOValidationError(
            f"Unknown optimizer '{optimizer_name}'. Supported optimizers: {supported}",
        )

    return OPTIMIZERS[optimizer_upper]
