"""Shared Hessian, finite-difference force, and vibrational frequency helpers."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from typing import Any

import ase.units as units
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms

from scgo.cluster_adsorbate.constraints import extract_fixatoms_indices
from scgo.constants import DEFAULT_FD_HESSIAN_DELTA_A
from scgo.exceptions import SCGORuntimeError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

_IMAG_CM_TOL = 1e-8


def hessian_eigval_to_ev() -> float:
    """Conversion factor from ``sqrt(eV / (Å^2 * amu))`` Hessian eigenvalues to eV."""
    return float(units._hbar * 1e10 / math.sqrt(units._e * units._amu))


_HBAR_TO_ENERGY: float = hessian_eigval_to_ev()


def try_analytical_hessian(
    atoms: Atoms,
    provider: Any,
    *,
    warning_label: str = "Analytical Hessian",
) -> np.ndarray | None:
    """Return a ``(3N, 3N)`` analytical Hessian from ``provider.get_hessian``, or None."""
    get_hessian_fn = getattr(provider, "get_hessian", None)
    if not callable(get_hessian_fn):
        return None
    with contextlib.suppress(AttributeError, NotImplementedError, TypeError):
        raw_h = get_hessian_fn(atoms)
        if raw_h is None:
            return None
        n_total = len(atoms)
        h_arr = np.asarray(raw_h, dtype=np.float64)
        if h_arr.size != (3 * n_total) ** 2:
            return None
        if not np.all(np.isfinite(h_arr)):
            logger.warning(
                "%s contains non-finite entries; falling back to finite differences.",
                warning_label,
            )
            return None
        return h_arr.reshape(3 * n_total, 3 * n_total)
    return None


def eval_raw_fd_forces(
    calculator: Calculator, displaced: list[Atoms]
) -> list[np.ndarray]:
    """Evaluate unconstrained forces on displaced FD images in memory."""
    out_f: list[np.ndarray] = []
    for disp_img in displaced:
        prev_calc = disp_img.calc
        try:
            disp_img.calc = calculator
            out_f.append(
                np.asarray(disp_img.get_forces(apply_constraint=False), dtype=float)
            )
        finally:
            disp_img.calc = prev_calc
    return out_f


def mobile_hessian_indices(atoms: Atoms, *, n_slab: int = 0) -> list[int]:
    """Unfixed atom indices; falls back to ``>= n_slab`` only when no ``FixAtoms`` is attached."""
    if any(isinstance(c, FixAtoms) for c in atoms.constraints):
        fixed = extract_fixatoms_indices(atoms)
        return [i for i in range(len(atoms)) if i not in fixed]
    return list(range(max(0, int(n_slab)), len(atoms)))


def displaced_mobile_images(
    atoms: Atoms,
    *,
    n_slab: int = 0,
    delta: float = DEFAULT_FD_HESSIAN_DELTA_A,
) -> list[Atoms]:
    """``6 * n_mobile`` unconstrained copies for central-difference Hessian."""
    mobile = mobile_hessian_indices(atoms, n_slab=n_slab)
    out: list[Atoms] = []
    pos0 = atoms.get_positions()
    for idx in mobile:
        for c in range(3):
            for sign in (+1.0, -1.0):
                img = atoms.copy()
                img.set_constraint([])
                img.info.pop("scgo_target_point_group", None)
                pos = pos0.copy()
                pos[idx, c] += sign * float(delta)
                img.set_positions(pos, apply_constraint=False)
                out.append(img)
    return out


def finite_difference_hessian(
    atoms: Atoms,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]],
    *,
    n_slab: int = 0,
    delta: float = DEFAULT_FD_HESSIAN_DELTA_A,
) -> np.ndarray:
    """Symmetrized Cartesian Hessian on mobile atoms from central differences of forces."""
    n_slab_i = max(0, int(n_slab))
    mobile = mobile_hessian_indices(atoms, n_slab=n_slab_i)
    if not mobile:
        return np.zeros((0, 0), dtype=float)
    n_dof = 3 * len(mobile)
    displaced = displaced_mobile_images(atoms, n_slab=n_slab_i, delta=delta)
    force_list = force_fn(displaced)
    if len(force_list) != len(displaced):
        raise SCGORuntimeError(
            f"force_fn returned {len(force_list)} force arrays for "
            f"{len(displaced)} displaced images"
        )
    h = np.zeros((n_dof, n_dof), dtype=float)
    pair = 0
    for m_i in range(len(mobile)):
        for c in range(3):
            f_plus = np.asarray(force_list[pair], dtype=float).reshape(-1, 3)
            f_minus = np.asarray(force_list[pair + 1], dtype=float).reshape(-1, 3)
            pair += 2
            h[:, m_i * 3 + c] = (f_minus[mobile].ravel() - f_plus[mobile].ravel()) / (
                2.0 * float(delta)
            )
    return 0.5 * (h + h.T)


def signed_frequencies_cm_from_omega2(omega2: np.ndarray) -> np.ndarray:
    """Convert mass-weighted Hessian eigenvalues ``omega2`` to signed cm^-1 (ASE convention)."""
    freqs = (_HBAR_TO_ENERGY * np.asarray(omega2, dtype=complex) ** 0.5) / units.invcm
    return np.asarray(
        np.where(np.abs(freqs.imag) > _IMAG_CM_TOL, -np.abs(freqs.imag), freqs.real),
        dtype=float,
    )


def frequencies_from_mobile_hessian(
    atoms_check: Atoms,
    h_sub: np.ndarray,
    vib_indices: list[int],
) -> np.ndarray | None:
    """Convert a ``(3M, 3M)`` mobile Cartesian Hessian into complex cm-1 frequencies."""
    h_sym = 0.5 * (h_sub + h_sub.T)
    if not np.all(np.isfinite(h_sym)):
        return None
    masses = np.asarray(atoms_check.get_masses(), dtype=np.float64)[vib_indices]
    if np.any(masses <= 0.0):
        return None
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    eigvals = np.linalg.eigvalsh(h_sym * np.outer(inv_sqrt_m, inv_sqrt_m))
    factor_cm1 = _HBAR_TO_ENERGY / units.invcm
    freqs = np.empty(len(eigvals), dtype=np.complex128)
    pos_mask = eigvals >= 0.0
    freqs[pos_mask] = np.sqrt(eigvals[pos_mask]) * factor_cm1
    freqs[~pos_mask] = 1j * np.sqrt(-eigvals[~pos_mask]) * factor_cm1
    return freqs
