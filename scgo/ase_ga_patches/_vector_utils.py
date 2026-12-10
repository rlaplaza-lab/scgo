"""Vector utilities for ASE GA mutation operators (vendored helpers)."""

from __future__ import annotations

import numpy as np

from scgo.utils.geometry_math import random_unit_vector as random_unit_vector


def append_unique_unit_vector(candidates, vector, tol=0.995):
    unit = np.array(vector, dtype=float, copy=True)
    norm = np.linalg.norm(unit)
    if norm <= 1e-12:
        return
    unit /= norm
    for existing in candidates:
        if float(np.dot(unit, existing)) > tol:
            return
    candidates.append(unit)
