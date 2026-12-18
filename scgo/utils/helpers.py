"""Core helper utilities for SCGO."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms as ASEFixAtoms
from ase.constraints import FixBondLengths as ASEFixBondLengths
from ase.geometry import wrap_positions
from ase.optimize.optimize import Optimizer
from ase.vibrations import Vibrations

from scgo.constants import (
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_IMAG_FREQ_THRESHOLD,
    MIN_ATOMIC_DISTANCE_WARNING,
    PENALTY_ENERGY,
    SURFACE_GA_MIN_LOCAL_RELAX_STEPS,
    is_auto_sentinel,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.initialization.atomic_radii import covalent_radii_array
from scgo.metadata.atoms import (
    get_tag,
    get_tags,
    set_tags,
)
from scgo.utils.comparators import (
    ComparatorBlocks,
    PureInteratomicDistanceComparator,
    resolve_pair_cor_max,
)
from scgo.utils.composition import get_composition_counts
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.geometry_math import pairwise_distances
from scgo.utils.logging import get_logger
from scgo.utils.validation import validate_safe_path_segment

logger = get_logger(__name__)


def finite_float_or_none(value: Any) -> float | None:
    """Return ``float(value)`` when finite, else ``None`` (RFC 8259 JSON-safe)."""
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _extract_fixatoms_indices(atoms: Atoms) -> set[int]:
    """Return normalized ``0 <= idx < len(atoms)`` indices frozen by ``FixAtoms``."""
    n = len(atoms)
    if n == 0:
        return set()
    out: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, ASEFixAtoms):
            out.update(int(i) % n for i in constraint.get_indices())
    return out


def _assign_penalty_energy(atoms: Atoms) -> float:
    """Assign penalty energy to atoms object when relaxation fails.

    Args:
        atoms: The ASE Atoms object to assign penalty energy to.

    Returns:
        The penalty energy value (PENALTY_ENERGY).
    """
    set_tags(
        atoms,
        potential_energy=PENALTY_ENERGY,
        raw_score=-PENALTY_ENERGY,
    )
    zero_forces = np.zeros((len(atoms), 3), dtype=np.float64)
    atoms.calc = SinglePointCalculator(atoms, energy=PENALTY_ENERGY, forces=zero_forces)
    return PENALTY_ENERGY


def adsorbate_primary_cell_shift(
    atoms: Atoms,
    *,
    n_slab: int,
) -> np.ndarray:
    """Cartesian shift that moves the mobile-region COM into the primary cell on PBC axes."""
    shift = np.zeros(3, dtype=float)
    n = len(atoms)
    if not np.any(atoms.pbc) or n_slab < 0 or n_slab >= n:
        return shift
    pos = atoms.get_positions()
    masses = atoms.get_masses()
    mobile_masses = masses[n_slab:]
    weights = mobile_masses if np.any(mobile_masses > 0) else None
    com = np.average(pos[n_slab:], axis=0, weights=weights)
    com_s = atoms.cell.scaled_positions(com.reshape(1, 3))[0]
    for i in range(3):
        if bool(atoms.pbc[i]):
            shift += float(np.floor(com_s[i])) * np.asarray(atoms.cell[i], dtype=float)
    return shift


def apply_primary_cell_shift(
    atoms: Atoms,
    shift: np.ndarray,
    *,
    n_slab: int | None = None,
) -> None:
    """Apply a uniform Cartesian lattice shift and wrap periodic axes (in-place).

    When ``n_slab`` is provided, only slab atoms ``[:n_slab]`` are wrapped so
    mobile adsorbates/clusters straddling a cell boundary remain intact while
    their center of mass stays in the primary cell.
    """
    if np.any(shift != 0):
        atoms.positions = atoms.get_positions() - shift
    if not np.any(atoms.get_pbc()):
        return
    if n_slab is None:
        atoms.wrap()
    elif 0 < n_slab <= len(atoms):
        atoms.positions[:n_slab] = wrap_positions(
            atoms.positions[:n_slab], atoms.cell, pbc=atoms.pbc
        )


def canonicalize_storage_frame(
    atoms: Atoms,
    *,
    center: bool = True,
    pbc_aware: bool = False,
    n_slab: int = 0,
) -> None:
    """Normalize Cartesian frame before persistence (translation / wrap only, in-place).

    Default (gas or non-slab): wrap periodic axes, then move the center of mass to
    the geometric center of the simulation cell.

    Slab + adsorbate (``pbc_aware=True`` and ``n_slab > 0``): shift all atoms by
    integer lattice translations so the mobile-region (indices ``n_slab:``)
    center of mass sits in the primary cell on periodic axes, then wrap the slab
    atoms so adsorbates straddling cell boundaries stay intact. When
    ``n_slab == 0``, falls back to the gas-like path (wrap + optional centering).
    """
    if pbc_aware and n_slab > 0:
        n = len(atoms)
        if n_slab < n:
            apply_primary_cell_shift(
                atoms,
                adsorbate_primary_cell_shift(atoms, n_slab=n_slab),
                n_slab=n_slab,
            )
        return

    # Wrap periodic axes if needed
    if np.any(atoms.get_pbc()):
        atoms.wrap()

    if not center:
        return

    cell_center = 0.5 * (
        np.asarray(atoms.cell[0], dtype=float)
        + np.asarray(atoms.cell[1], dtype=float)
        + np.asarray(atoms.cell[2], dtype=float)
    )
    com = atoms.get_center_of_mass()
    atoms.positions = atoms.get_positions() + (cell_center - com)


def canonicalize_relaxed_for_storage(
    atoms: Atoms,
    *,
    surface_mode: bool = False,
    n_slab: int = 0,
    preserve_frame: bool = False,
) -> None:
    """Normalize relaxed structures immediately before GA database persistence.

    Gas clusters use ``atoms.center()`` so the cluster bounding box sits at the
    cell midpoint, matching :func:`perform_local_relaxation`. Slab+adsorbate
    systems use :func:`canonicalize_storage_frame` with ``pbc_aware=True`` to
    place the mobile region in the primary cell without recentering the slab.
    """
    if preserve_frame:
        return
    if surface_mode and n_slab > 0:
        canonicalize_storage_frame(atoms, pbc_aware=True, center=False, n_slab=n_slab)
        return
    if np.any(atoms.get_pbc()):
        atoms.wrap()
    atoms.center()


def perform_local_relaxation(
    atoms: Atoms,
    calculator: Calculator,
    optimizer: type[Optimizer],
    fmax: float,
    steps: int,
    logfile: str | None = None,
    trajectory: str | None = None,
    *,
    center_after_relax: bool = True,
    surface_mode: bool = False,
    n_slab: int = 0,
    preserve_frame: bool = False,
) -> float:
    """Performs a local structure relaxation on an ASE Atoms object.

    Args:
        atoms: The ASE Atoms object to be relaxed.
        calculator: The ASE calculator for energy and force evaluations.
        optimizer: The ASE optimizer class (e.g., `FIRE`, `LBFGS`).
        fmax: The maximum force convergence criterion (in eV/Å).
        steps: The maximum number of optimization steps to perform.
        logfile: Optional path to a file for logging optimizer output.
        trajectory: Optional path to a file for saving the optimization trajectory.
        center_after_relax: If True (default), call
            :func:`.canonicalize_relaxed_for_storage` after relaxation (gas frame).
            Use False with ``surface_mode=True`` for slab+adsorbate systems.
        surface_mode: When True and ``center_after_relax`` is False, apply the
            slab-aware storage canonicalize (no bare PBC wrap / COM recenter).
        n_slab: Slab atom count for surface-mode canonicalize.

    Returns:
        The potential energy of the relaxed structure. Returns penalty energy if relaxation fails.
    """
    atoms.calc = calculator
    dyn: Optimizer | None = (
        optimizer(atoms, trajectory=trajectory, logfile=logfile)
        if int(steps) > 0
        else None
    )

    try:
        positions = atoms.get_positions()
        if len(positions) > 1 and int(steps) > 0:
            use_mic = bool(np.any(atoms.get_pbc()))
            dist_mat = pairwise_distances(
                positions,
                cell=atoms.get_cell(),
                pbc=atoms.get_pbc(),
                use_mic=use_mic,
            )
            radii = covalent_radii_array(atoms.get_chemical_symbols())
            pair_cov_half = 0.5 * (radii[:, None] + radii[None, :])
            thresholds = np.minimum(MIN_ATOMIC_DISTANCE_WARNING, pair_cov_half)
            i_idx, j_idx = np.triu_indices(len(positions), k=1)
            pair_dists = dist_mat[i_idx, j_idx]
            too_close = pair_dists < thresholds[i_idx, j_idx]
            if bool(np.any(too_close)):
                min_distance = float(np.min(pair_dists[too_close]))
                logger.warning(
                    "Atoms dangerously close (min distance: %.3f Å)", min_distance
                )
                logger.warning(
                    "This may cause numerical issues with some calculators (especially EMT)"
                )
        if dyn is not None:
            dyn.run(fmax=fmax, steps=steps)
        energy = atoms.get_potential_energy()
        forces = ensure_float64_forces(atoms)
        if center_after_relax and not preserve_frame:
            canonicalize_relaxed_for_storage(atoms)
        elif surface_mode:
            canonicalize_relaxed_for_storage(
                atoms,
                surface_mode=True,
                n_slab=n_slab,
                preserve_frame=preserve_frame,
            )
        elif not preserve_frame and np.any(atoms.get_pbc()):
            atoms.wrap()

        set_tags(atoms, potential_energy=energy, raw_score=-energy)

        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)

        return energy
    except KeyboardInterrupt:
        raise
    except (RuntimeError, ValueError, FloatingPointError) as e:
        if is_cuda_oom_error(e):
            release_gpu_memory(logger=logger)
            raise
        logger.warning("Local relaxation failed: %s", e)
        logger.warning("Assigning large penalty energy to this structure")
        return _assign_penalty_energy(atoms)
    finally:
        if dyn is not None and hasattr(dyn, "close"):
            with contextlib.suppress(OSError, RuntimeError):
                dyn.close()


def ensure_float64_forces(atoms: Atoms) -> np.ndarray:
    """Ensure forces in atoms object are float64 for database compatibility.

    Args:
        atoms: ASE Atoms object, modified in-place.

    Returns:
        The float64 forces array.
    """
    forces: np.ndarray | None = None
    if atoms.calc is not None:
        with contextlib.suppress(RuntimeError):
            forces = atoms.get_forces()

    if forces is None:
        if "forces" in atoms.arrays:
            forces = atoms.arrays["forces"]  # type: ignore[assignment]
        else:
            raise SCGORuntimeError(
                "Atoms object has no calculator and no forces in arrays."
            )

    forces_f64: np.ndarray[tuple[Any, ...], np.dtype[np.float64]] = np.asarray(
        forces, dtype=np.float64
    )
    atoms.arrays["forces"] = forces_f64

    if (
        atoms.calc is not None
        and hasattr(atoms.calc, "results")
        and "forces" in atoms.calc.results
    ):
        atoms.calc.results["forces"] = forces_f64

    return forces_f64


def copy_atoms(atoms: Atoms) -> Atoms:
    """Copy ``Atoms`` with nested ``info`` dicts isolated from the source.

    ASE's ``Atoms.copy()`` shallow-copies ``info``, so nested ``key_value_pairs``
    remain shared. TorchSim single-points then write ``raw_score`` into those
    shared dicts and corrupt minima used by later NEB pairs. Always use this
    helper when an Atoms object may receive calculator tag writes.
    """
    out = atoms.copy()
    out.info = dict(out.info)
    tags = out.info.get("key_value_pairs")
    if isinstance(tags, dict):
        out.info["key_value_pairs"] = dict(tags)
    return out


@contextlib.contextmanager
def calculator_detached(atoms: Atoms):
    """Temporarily clear ``atoms.calc`` (e.g. for pickle-safe DB setup)."""
    calc = atoms.calc
    atoms.calc = None
    try:
        yield atoms
    finally:
        atoms.calc = calc


def _normalize_nested_numpy_scalars(value: object) -> object:
    """Recursively convert ``np.generic`` scalars inside dicts/lists to Python primitives.

    Nested ``np.ndarray`` values (such as ASE ``adsorbate_info`` matrices) are
    intentionally left untouched so ``_extxyz_info_value_serializable`` rejects
    them rather than emitting unhashable-info warnings in ASE ``extxyz``.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _normalize_nested_numpy_scalars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_nested_numpy_scalars(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_normalize_nested_numpy_scalars(v) for v in value)
    return value


def _extxyz_info_value_serializable(value: object) -> bool:
    """True if ASE ``extxyz`` can JSON-encode ``value`` (after ndarray/scalar->Python)."""
    candidate: object = value
    if isinstance(candidate, (np.ndarray, np.generic)):
        candidate = candidate.tolist()
    try:
        json.dumps(candidate)
    except TypeError:
        return False
    return True


def prepare_atoms_for_xyz_export(atoms: Atoms) -> Atoms:
    """Return a copy safe for ASE extended-XYZ write.

    ASE ``extxyz`` builds ``move_mask`` from ``constraints``; if the first
    entry is not ``FixAtoms`` / ``FixCartesian`` (e.g. adsorbate
    ``FixBondLengths``), it assigns the constraint list and crashes on
    ``.dtype``. Constraints are not encoded in XYZ anyway — SCGO persists
    them via ``fix_*_json`` — so this copy clears them, detaches the
    calculator, and drops the ASE ``tags`` array.

    Also drops ``atoms.info`` entries ASE cannot serialize (notably surface
    builder ``adsorbate_info`` with ndarray site metadata), which otherwise
    emit ``Skipping unhashable information`` warnings on write.
    """
    out = atoms.copy()
    out.calc = None
    if "tags" in out.arrays:
        del out.arrays["tags"]
    out.set_constraint([])
    if isinstance(out.info.get("key_value_pairs"), dict):
        # Decode ``"j:..."`` SQLite scalar strings into native JSON objects so
        # ASE ``extxyz`` never writes nested ``\"`` escapes that fail ``ase.io.read``.
        out.info["key_value_pairs"] = get_tags(out)
    for key, value in list(out.info.items()):
        normalized_val = (
            _normalize_nested_numpy_scalars(value)
            if isinstance(value, (dict, list, tuple))
            else value
        )
        if not _extxyz_info_value_serializable(normalized_val):
            del out.info[key]
        elif normalized_val is not value:
            out.info[key] = normalized_val
    return out


def extract_energy_from_atoms(atoms: Atoms) -> float | None:
    """Extract energy from atoms object, handling various formats.

    Attempts to extract energy from atoms object in order of preference:
    1. structure tag ``raw_score`` (ASE GA database format, returns -raw_score)
    2. get_potential_energy() method (if calculator is attached)

    Args:
        atoms: The Atoms object to extract energy from.

    Returns:
        Energy value in eV, or None if energy cannot be extracted.
    """
    raw = get_tag(atoms, "raw_score")
    if raw is not None:
        return -float(raw)

    # Fallback to calculator energy
    try:
        return atoms.get_potential_energy()
    except (RuntimeError, AttributeError):
        logger.debug(
            "Could not extract energy from atoms",
            exc_info=True,
        )
        return None


def validate_pair_id(pair_id: str) -> tuple[int, int]:
    r"""Validate canonical pair identifier 'i_j' and return (i, j).

    Raises:
        SCGOValidationError: If `pair_id` is not a string matching "^[0-9]+_[0-9]+$".
    """
    if not isinstance(pair_id, str):
        raise SCGOValidationError(f"Invalid pair_id type: {pair_id!r}")
    if not re.fullmatch(r"[0-9]+_[0-9]+", pair_id):
        raise SCGOValidationError(
            f"Invalid pair_id format: {pair_id!r} (expected 'i_j')"
        )
    i_str, j_str = pair_id.split("_")
    return int(i_str), int(j_str)


def extract_minima_from_database(
    candidates: list[Atoms],
) -> list[tuple[float, Atoms]]:
    """Extract energy and atoms from database candidates.

    Args:
        candidates: List of candidate objects from ASE database (each candidate
            is an Atoms object with info['key_value_pairs']['raw_score']).

    Returns:
        A list of (energy, Atoms) tuples sorted by energy (lowest first).
        Returns an empty list if no valid candidates are found.
    """
    if not candidates:
        return []

    all_minima = []
    for row in candidates:
        energy: float | None = extract_energy_from_atoms(row)
        if energy is not None:
            all_minima.append((energy, row))
    return sorted(all_minima, key=lambda x: x[0])


def get_cluster_formula(composition: list[str]) -> str:
    """Generate a chemical formula string from a list of atomic symbols.

    Args:
        composition: A list of atomic symbols, e.g., ["Au", "Pt", "Au"].

    Returns:
        A string representing the chemical formula, sorted alphabetically
        by element, e.g., 'Au2Pt'.
    """
    counts: Counter[str] = get_composition_counts(composition)
    return "".join(
        f"{elem}{count if count > 1 else ''}" for elem, count in sorted(counts.items())
    )


def get_ordered_formula(symbols: list[str]) -> str:
    """Generate a formula string preserving first-seen element order.

    Unlike :func:`get_cluster_formula`, this does not sort alphabetically, so
    ``["O", "H"]`` yields ``OH`` rather than ``HO``.
    """
    counts: dict[str, int] = {}
    order: list[str] = []
    for symbol in symbols:
        key = str(symbol)
        if key not in counts:
            order.append(key)
            counts[key] = 0
        counts[key] += 1
    return "".join(
        f"{elem}{counts[elem] if counts[elem] > 1 else ''}" for elem in order
    )


def get_system_path_key(
    composition: list[str],
    *,
    adsorbate_definition: Any = None,
    surface_name: str | None = None,
) -> str:
    """Build an underscore-separated path key for campaign / formula directories.

    Parts (when present): nanoparticle formula, each adsorbate fragment formula
    (order-preserving), then surface name. Examples:
    ``Pt5``, ``Pt5_OH_OH``, ``Pt5_OH_OH_graphite``, ``Pt5_slab``.

    Chemical composition matching still uses :func:`.get_cluster_formula`.
    ``adsorbate_definition`` may be a plain dict or an
    :class:`~scgo.system_types.AdsorbateDefinition`.
    """
    # Deferred: ``system_types`` loads while ``utils.__init__`` is still importing
    # this module (via geometry_helpers → database → utils), so a top-level
    # import of ``as_adsorbate_definition`` would see a partial ``system_types``.
    from scgo.system_types import as_adsorbate_definition

    parts: list[str] = []
    ads_def = as_adsorbate_definition(adsorbate_definition)
    if ads_def is not None:
        core = list(ads_def.core_symbols)
        ads = list(ads_def.adsorbate_symbols)
        if core:
            parts.append(get_cluster_formula(core))
        lengths = list(ads_def.adsorbate_fragment_lengths)
        if ads:
            if lengths:
                if sum(lengths) != len(ads):
                    raise SCGOValidationError(
                        "adsorbate_fragment_lengths must sum to "
                        f"len(adsorbate_symbols) ({len(ads)}), got {lengths}."
                    )
                offset = 0
                for length in lengths:
                    frag = ads[offset : offset + length]
                    if frag:
                        parts.append(get_ordered_formula(frag))
                    offset += length
            else:
                parts.append(get_ordered_formula(ads))
        elif not core:
            formula = get_cluster_formula([str(s) for s in composition])
            if formula:
                parts.append(formula)
    else:
        formula = get_cluster_formula([str(s) for s in composition])
        if formula:
            parts.append(formula)

    if surface_name is not None:
        name = str(surface_name).strip()
        if name:
            validate_safe_path_segment(name, "surface_name")
            if ".." in name:
                raise SCGOValidationError(
                    f"Invalid surface_name {surface_name!r}: must not contain '..'."
                )
            parts.append(name)
    return "_".join(parts)


def mass_frequency_scale(
    masses: np.ndarray | list[float] | tuple[float, ...] | None,
    *,
    ref_amu: float = 20.0,
) -> float:
    """Harmonic frequency scaling factor ``min(1.0, sqrt(ref_amu / mu_eff))``.

    Anchored at ``ref_amu=20.0`` amu so light organic/adsorbate elements
    (C, H, O, N, S) keep unit scale ``1.0``, while heavy transition metals
    (e.g. Pt at ~195 amu -> ~0.32x) tighten flat wavenumber thresholds in
    proportion to ``1 / sqrt(mass)``.
    """
    if masses is None:
        return 1.0
    arr = np.asarray(masses, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 1e-6)]
    if arr.size == 0:
        return 1.0
    # Harmonic mean mass captures the active reduced mass when both light and heavy
    # atoms move; for homonuclear heavy clusters (e.g. pure Pt) it equals m_Pt.
    eff_mass = float(len(arr) / np.sum(1.0 / arr))
    return float(min(1.0, np.sqrt(float(ref_amu) / max(eff_mass, 1e-6))))


def resolve_imag_freq_threshold(
    imag_freq_threshold: float | str | None,
    *,
    masses: np.ndarray | list[float] | None = None,
    atoms: Atoms | None = None,
    vib_indices: list[int] | None = None,
    base_cm1: float = DEFAULT_IMAG_FREQ_THRESHOLD,
) -> float:
    """Resolve explicit numeric ``imag_freq_threshold`` or mass-scaled ``'auto'``."""
    if not is_auto_sentinel(imag_freq_threshold, include_none=True):
        if isinstance(imag_freq_threshold, bool):
            raise SCGOValidationError(
                "imag_freq_threshold must be a non-negative float or 'auto', got bool."
            )
        try:
            val = float(imag_freq_threshold)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise SCGOValidationError(
                "imag_freq_threshold must be a non-negative float or 'auto', "
                f"got {imag_freq_threshold!r}."
            ) from exc
        if not math.isfinite(val) or val < 0.0:
            raise SCGOValidationError(
                "imag_freq_threshold must be a finite non-negative float or 'auto', "
                f"got {imag_freq_threshold!r}."
            )
        return val
    eff_masses = masses
    if eff_masses is None and atoms is not None and len(atoms) > 0:
        all_m = atoms.get_masses()
        eff_masses = all_m[vib_indices] if vib_indices else all_m
    return float(base_cm1) * mass_frequency_scale(eff_masses)


def resolve_energy_tolerance(
    energy_tolerance: float | str | None,
    *,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    n_mobile: int = 1,
) -> float:
    """Resolve explicit numeric ``energy_tolerance`` or second-order ``(fmax, N_mobile)``-coupled ``'auto'``."""
    if not is_auto_sentinel(energy_tolerance, include_none=True):
        if isinstance(energy_tolerance, bool):
            raise SCGOValidationError(
                "energy_tolerance must be a positive float or 'auto', got bool."
            )
        try:
            val = float(energy_tolerance)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise SCGOValidationError(
                "energy_tolerance must be a positive float or 'auto', "
                f"got {energy_tolerance!r}."
            ) from exc
        if not math.isfinite(val) or val <= 0.0:
            raise SCGOValidationError(
                "energy_tolerance must be a finite positive float or 'auto', "
                f"got {energy_tolerance!r}."
            )
        return val
    n_eff = max(1, int(n_mobile))
    f_eff = max(1e-4, float(fmax))
    # Near a stationary point, residual energy scales quadratically with force
    # residual: Delta E ~ 0.5 * ||F||^2 / k_eff ~ O(N_mobile * fmax^2).
    return float(min(0.12, max(0.015, 0.012 + 0.40 * float(n_eff) * (f_eff * f_eff))))


def _frequencies_from_analytical_hessian(
    atoms_check: Atoms,
    calculator: Calculator,
    vib_indices: list[int],
) -> np.ndarray | None:
    """Compute mobile-subspace frequencies (cm-1, complex ASE convention) via ``calculator.get_hessian``."""
    get_hessian_fn = getattr(calculator, "get_hessian", None)
    if not callable(get_hessian_fn):
        return None
    try:
        raw_h = get_hessian_fn(atoms_check)
    except (
        AttributeError,
        NotImplementedError,
        TypeError,
        SCGOConfigurationError,
    ):
        return None
    if raw_h is None:
        return None
    n_total = len(atoms_check)
    h_arr = np.asarray(raw_h, dtype=np.float64)
    if h_arr.size != (3 * n_total) ** 2:
        return None
    h_2d = h_arr.reshape(3 * n_total, 3 * n_total)
    dof_idx = np.array(
        [3 * int(a) + k for a in vib_indices for k in range(3)], dtype=int
    )
    h_sub = h_2d[np.ix_(dof_idx, dof_idx)]
    h_sub = 0.5 * (h_sub + h_sub.T)
    masses = np.asarray(atoms_check.get_masses(), dtype=np.float64)[vib_indices]
    if np.any(masses <= 0.0):
        return None
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    dyn_mat = h_sub * np.outer(inv_sqrt_m, inv_sqrt_m)
    eigvals = np.linalg.eigvalsh(dyn_mat)
    import ase.units as units

    s_ev = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    factor_cm1 = s_ev / units.invcm
    freqs = np.empty(len(eigvals), dtype=np.complex128)
    pos_mask = eigvals >= 0.0
    freqs[pos_mask] = np.sqrt(eigvals[pos_mask]) * factor_cm1
    freqs[~pos_mask] = 1j * np.sqrt(-eigvals[~pos_mask]) * factor_cm1
    return freqs


def is_true_minimum(
    atoms: Atoms,
    calculator: Calculator,
    fmax_threshold: float = DEFAULT_FMAX_THRESHOLD,
    check_hessian: bool = True,
    imag_freq_threshold: float | str = "auto",
) -> bool:
    """Return True if ``atoms`` is a local minimum (force + optional Hessian check).

    The Hessian check is a Γ-point (single-supercell) analysis of the mobile
    subspace, which is the correct minimum-verification criterion for the
    supercell objective SCGO optimizes — it is **not** a phonon dispersion
    calculation and must not be read as one. A constrained structure (ASE
    ``FixAtoms``) therefore yields a *constrained* Hessian: only the free
    degrees of freedom are displaced, and the resulting immobile-block zero modes
    are the expected translational/rotational modes of the frozen block, not
    spurious saddle points.

    ASE ≥ 3.22 ``Vibrations`` derives its displaced-atom indices from internal
    ``FixAtoms`` constraints automatically, but the index derivation differs
    across versions and is not always reliable. To be version-independent we
    compute the vibration indices explicitly from ``atoms``' ``FixAtoms``
    constraints and pass them as ``Vibrations(atoms_check, indices=..., ...)``.

    ``imag_freq_threshold="auto"`` scales the 50 cm-1 finite-difference noise
    tolerance by ``1 / sqrt(mu_eff)`` for heavy species; callers may pass an
    explicit numeric threshold in cm-1.

    Args:
        atoms: Candidate structure (its ``FixAtoms`` constraints are honored).
        calculator: ASE calculator providing forces (and displaced forces).
        fmax_threshold: Maximum per-atom force magnitude (eV/Å) to accept.
        check_hessian: When False, only the force check runs.
        imag_freq_threshold: Imaginary-frequency magnitude (cm-1) above which a
            mode counts as a saddle-point signature.

    Returns:
        True when the structure passes the force check (and, if requested, the
        constrained-Hessian check).
    """
    if len(atoms) == 0:
        logger.debug("Check failed: Empty Atoms object cannot be a true minimum")
        return False

    atoms_check: Atoms = atoms.copy()
    atoms_check.calc = calculator

    forces = np.asarray(atoms_check.get_forces(), dtype=float)
    if forces.size == 0:
        logger.debug("Check failed: Empty forces array")
        return False
    max_force = float(np.sqrt((forces**2).sum(axis=1).max()))

    if not np.isfinite(max_force) or max_force > fmax_threshold:
        logger.debug(
            "Check failed: Max force (%.4f eV/Å) is non-finite or > threshold (%.4f eV/Å)",
            max_force,
            fmax_threshold,
        )
        return False

    if not check_hessian:
        logger.debug(
            "Check passed: Max force is below threshold (Hessian check skipped)"
        )
        return True

    logger.debug("Max force is OK. Performing vibrational analysis to check Hessian")

    # Derive vibration indices explicitly from any FixAtoms constraints on the
    # input so the Hessian is the constrained Hessian of the mobile subspace,
    # independent of ASE Vibrations' internal constraint handling (which changed
    # across 3.22 → 3.28). All atoms free -> full range; all atoms fixed ->
    # nothing to displace, skip the analysis.
    fixed_indices = _extract_fixatoms_indices(atoms)
    if fixed_indices:
        vib_indices = [i for i in range(len(atoms)) if i not in fixed_indices]
    else:
        vib_indices = list(range(len(atoms)))

    if len(vib_indices) == 0:
        logger.debug(
            "All atoms are fixed by constraints; skipping Hessian check "
            "(structure accepted as a constrained minimum on the force check)"
        )
        return True

    if (
        any(atoms.get_pbc())
        and not fixed_indices
        and logger.isEnabledFor(logging.WARNING)
    ):
        n_image_modes = 3 * len(atoms)
        logger.warning(
            "Hessian check on a periodic structure with no fixed atoms: SCGO "
            "evaluates the Γ-point supercell Hessian (%d modes). This is the "
            "correct minimum criterion for the supercell objective but is "
            "O(N) expensive; consider attaching FixAtoms for a cheaper "
            "constrained-Hessian check on slabs.",
            n_image_modes,
        )

    resolved_imag_threshold = resolve_imag_freq_threshold(
        imag_freq_threshold,
        atoms=atoms_check,
        vib_indices=vib_indices,
    )

    has_fix_bonds = any(
        isinstance(con, ASEFixBondLengths) for con in atoms_check.constraints
    )
    if has_fix_bonds:
        from scgo.ts_search.neb_surface import (
            constrained_vibrational_spectrum,
            finite_difference_hessian,
        )

        try:
            raw_forces = np.asarray(
                atoms_check.get_forces(apply_constraint=False), dtype=float
            )
            hess_for_spec: np.ndarray | None = None
            get_hessian_fn = getattr(calculator, "get_hessian", None)
            if callable(get_hessian_fn):
                with contextlib.suppress(
                    AttributeError,
                    NotImplementedError,
                    TypeError,
                    SCGOConfigurationError,
                ):
                    raw_h = get_hessian_fn(atoms_check)
                    if raw_h is not None:
                        h_arr = np.asarray(raw_h, dtype=np.float64)
                        n_total = len(atoms_check)
                        if h_arr.size == (3 * n_total) ** 2:
                            hess_for_spec = h_arr.reshape(3 * n_total, 3 * n_total)
            if hess_for_spec is None:

                def _eval_raw_fd_forces(displaced: list[Atoms]) -> list[np.ndarray]:
                    out_f: list[np.ndarray] = []
                    for disp_img in displaced:
                        disp_img.calc = calculator
                        out_f.append(
                            np.asarray(
                                disp_img.get_forces(apply_constraint=False),
                                dtype=float,
                            )
                        )
                    return out_f

                hess_for_spec = finite_difference_hessian(
                    atoms_check, _eval_raw_fd_forces, n_slab=0
                )
            spec = constrained_vibrational_spectrum(
                atoms_check,
                hess_for_spec,
                forces=raw_forces,
                n_slab=0,
                cutoff_cm=-float(resolved_imag_threshold),
            )
        except (RuntimeError, OSError, ValueError, SCGOValidationError) as e:
            logger.warning("Constrained vibrational analysis failed with error: %s", e)
            return False

        signed_freqs = np.asarray(spec["freqs_cm"], dtype=float)
        if not np.all(np.isfinite(signed_freqs)):
            logger.debug("Check failed: Non-finite vibrational frequencies detected")
            return False
        if int(spec["n_imaginary_modes"]) > 0:
            bad = signed_freqs[signed_freqs < -float(resolved_imag_threshold)]
            logger.debug(
                "Check failed: Found %s constrained imaginary frequencies beyond %.1f cm-1: %s",
                int(spec["n_imaginary_modes"]),
                resolved_imag_threshold,
                np.round(bad, 2),
            )
            return False
        return True

    analytical_freqs: np.ndarray | None = None
    try:
        analytical_freqs = _frequencies_from_analytical_hessian(
            atoms_check, calculator, vib_indices
        )
    except (RuntimeError, OSError, ValueError) as e:
        logger.warning("Analytical Hessian evaluation failed with error: %s", e)
        return False

    if analytical_freqs is not None:
        frequencies = np.atleast_1d(analytical_freqs)
    else:
        # Fallback to ASE finite-difference Vibrations when analytical get_hessian is unavailable.
        vib_dir = tempfile.mkdtemp(prefix="scgo_vib_")
        vib_name = os.path.join(vib_dir, f"vib_check_{os.getpid()}_{uuid4().hex[:8]}")
        vib: Vibrations | None = None
        try:
            vib = Vibrations(atoms_check, indices=vib_indices, name=vib_name)
            vib.run()
            frequencies = np.atleast_1d(np.asarray(vib.get_frequencies()))
        except (RuntimeError, OSError, ValueError) as e:
            logger.warning("Vibrational analysis failed with error: %s", e)
            return False
        finally:
            if vib is not None:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    vib.clean()
            shutil.rmtree(vib_dir, ignore_errors=True)

    if not np.all(np.isfinite(frequencies)):
        logger.debug("Check failed: Non-finite vibrational frequencies detected")
        return False

    imag_parts = np.abs(np.imag(frequencies))
    real_parts = np.real(frequencies)
    problematic_mask = (imag_parts > resolved_imag_threshold) | (
        real_parts < -resolved_imag_threshold
    )
    imag_count = int(np.sum(problematic_mask))
    if imag_count > 0:
        problematic_freqs = frequencies[problematic_mask]
        logger.debug(
            "Check failed: Found %s imaginary frequencies beyond %.1f cm-1: %s",
            imag_count,
            resolved_imag_threshold,
            np.round(problematic_freqs, 2),
        )
        logger.debug("Structure is likely a saddle point")
        return False

    total_imag_count = int(np.sum((imag_parts > 0.0) | (real_parts < 0.0)))
    # Moments of inertia (and the 5/6 expected zero-mode count) only make sense
    # for an isolated, unconstrained, non-periodic structure. For slab/periodic
    # systems or constrained structures the free-block zero modes are a fixed
    # (and geometry-dependent) set, so we log the count as 0 and do not assert
    # on a fixed-mode expectation.
    is_constrained = bool(fixed_indices)
    is_periodic = bool(np.any(atoms.get_pbc()))
    if is_constrained or is_periodic:
        expected_zero_modes = 0
        moi = None
        is_linear = False
    else:
        moi = atoms_check.get_moments_of_inertia(vectors=False)
        is_linear = bool(any(np.isclose(moi, 0, atol=1e-5)))
        expected_zero_modes = 5 if is_linear else 6

    logger.debug(
        "Check passed: 0 imaginary frequencies more negative than %.1f cm-1",
        resolved_imag_threshold,
    )
    logger.debug(
        "Total of %s imaginary/zero frequencies found (within threshold); "
        "expected %s translational/rotational zero modes "
        "(constrained=%s, periodic=%s, linear=%s)",
        total_imag_count,
        expected_zero_modes,
        is_constrained,
        is_periodic,
        is_linear,
    )
    logger.debug("Structure is confirmed as a true local minimum")
    return True


def _check_duplicate_in_energy_bins(
    atoms: Atoms,
    energy: float,
    bins_to_check: set[int],
    energy_bins: dict[int, list[tuple[float, Atoms]]],
    comparer: Any,
    energy_tolerance: float,
) -> bool:
    """Check if atoms structure is a duplicate in the specified energy bins.

    Args:
        atoms: Structure to check for duplicates.
        energy: Energy of the structure.
        bins_to_check: Set of bin indices to check (typically current bin ± 1).
        energy_bins: Dictionary mapping bin indices to lists of (energy, Atoms) tuples.
        comparer: Structure comparator object.
        energy_tolerance: Maximum energy difference for potential duplicates.

    Returns:
        True if a duplicate is found, False otherwise.
    """
    for check_bin in bins_to_check:
        if check_bin not in energy_bins:
            continue

        for unique_energy, unique_atoms_object in energy_bins[check_bin]:
            if len(atoms) != len(unique_atoms_object):
                continue

            energy_diff: float = abs(energy - unique_energy)
            if energy_diff > energy_tolerance:
                continue

            if comparer.looks_like(atoms, unique_atoms_object):
                return True

    return False


def energy_bin_index(
    energy: float,
    bin_width: float,
    *,
    round_nearest: bool = False,
) -> int:
    """Map *energy* to a bin index (truncate, or round when ``round_nearest``)."""
    if bin_width <= 0:
        return 0
    if round_nearest:
        return round(energy / bin_width)
    return int(energy / bin_width)


def _create_energy_bins(
    energy_tolerance: float, first_minimum: tuple[float, Atoms]
) -> tuple[Callable[[float], int], dict[int, list[tuple[float, Atoms]]]]:
    """Set up energy binning for duplicate detection."""
    bin_width: float = energy_tolerance * 1.5

    def get_bin_index(energy: float) -> int:
        return energy_bin_index(energy, bin_width)

    energy_bins: dict[int, list[tuple[float, Atoms]]] = {}
    first_energy, first_atoms = first_minimum
    first_bin: int = get_bin_index(first_energy)
    energy_bins[first_bin] = [(first_energy, first_atoms)]

    return get_bin_index, energy_bins


def _find_unique_minima_with_binning(
    sorted_minima: list[tuple[float, Atoms]],
    comparer: Any,
    energy_tolerance: float,
    get_bin_index: Callable[[float], int],
    energy_bins: dict[int, list[tuple[float, Atoms]]],
) -> list[tuple[float, Atoms]]:
    """Find unique minima using energy binning optimization.

    Args:
        sorted_minima: List of (energy, Atoms) tuples sorted by energy
            (lowest first).
        comparer: Structure comparator object.
        energy_tolerance: Maximum energy difference for potential duplicates.
        get_bin_index: Function to get bin index for an energy value.
        energy_bins: Dictionary mapping bin indices to lists of (energy, Atoms) tuples.

    Returns:
        List of unique (energy, Atoms) tuples, preserving the input ``sorted_minima``
        energy order (energy-ascending by construction, since minima are appended in
        the order they appear in the already energy-sorted input).
    """
    unique_minima = []
    first_energy, first_atoms = sorted_minima[0]
    unique_minima.append((first_energy, first_atoms))

    for energy, atoms in sorted_minima[1:]:
        bin_idx: int = get_bin_index(energy)
        # Check same bin and adjacent bins to catch structures near bin boundaries
        bins_to_check: set[int] = {bin_idx - 1, bin_idx, bin_idx + 1}

        if not _check_duplicate_in_energy_bins(
            atoms, energy, bins_to_check, energy_bins, comparer, energy_tolerance
        ):
            unique_minima.append((energy, atoms))
            if bin_idx not in energy_bins:
                energy_bins[bin_idx] = []
            energy_bins[bin_idx].append((energy, atoms))

    return unique_minima


def filter_unique_minima(
    minima_list: list[tuple[float, Atoms]],
    energy_tolerance: float | str = "auto",
    *,
    n_top: int | None = None,
    mic: bool = False,
    comparator_tol: float = DEFAULT_COMPARATOR_TOL,
    comparator_pair_cor_max: float | str | None = "auto",
    supported_deposit: bool = False,
    blocks: ComparatorBlocks | None = None,
    component_weights: dict[str, float] | None = None,
    cross_weight: float = DEFAULT_CROSS_WEIGHT,
    comparer: Any | None = None,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
) -> list[tuple[float, Atoms]]:
    """Return unique (energy, Atoms) pairs sorted by energy (lowest first).

    Pass *comparer* to reuse a prebuilt comparator; otherwise *n_top* is
    required to construct one. Structures missing ``raw_score`` are tagged
    in-place with ``raw_score=-energy``.
    """
    if not minima_list:
        return []

    valid_minima: list[tuple[float, Atoms]] = [
        (energy, atoms) for energy, atoms in minima_list if np.isfinite(energy)
    ]

    if not valid_minima:
        return []

    if comparer is None:
        if n_top is None:
            raise TypeError("n_top is required when comparer is not provided")
        sample_atoms = valid_minima[0][1]
        tail_syms = sample_atoms.get_chemical_symbols()[
            max(0, len(sample_atoms) - int(n_top)) :
        ]
        resolved_pair_cor = resolve_pair_cor_max(
            comparator_pair_cor_max,
            symbols=tail_syms,
            supported_deposit=supported_deposit,
        )
        comparer = PureInteratomicDistanceComparator(
            n_top=n_top,
            tol=comparator_tol,
            pair_cor_max=resolved_pair_cor,
            mic=mic,
            blocks=blocks,
            component_weights=component_weights,
            cross_weight=cross_weight,
        )

    sample_atoms0 = valid_minima[0][1]
    eff_n_mob = int(n_top) if n_top is not None else len(sample_atoms0)
    resolved_energy_tol = resolve_energy_tolerance(
        energy_tolerance,
        fmax=fmax,
        n_mobile=eff_n_mob,
    )

    sorted_minima: list[tuple[float, Atoms]] = sorted(
        valid_minima,
        key=lambda item: item[0],
    )

    # Set up energy binning
    get_bin_index, energy_bins = _create_energy_bins(
        resolved_energy_tol, sorted_minima[0]
    )

    # Find unique minima using binning optimization
    unique_minima: list[tuple[float, Atoms]] = _find_unique_minima_with_binning(
        sorted_minima, comparer, resolved_energy_tol, get_bin_index, energy_bins
    )

    for energy, atoms in unique_minima:
        if get_tag(atoms, "raw_score") is None:
            set_tags(atoms, raw_score=-float(energy))

    return unique_minima


# Atom-count floor M. GA and BH budgets in scgo.utils.search_budget use this
# log-scaled floor directly.
#   M = clip(floor(offset + slope * ln(1 + N)), minimum, maximum)
POPULATION_OFFSET = 3
POPULATION_SLOPE = 35.0
POPULATION_MIN = 3
POPULATION_MAX = 1000


def _scale_by_atom_count(
    n_atoms: int,
    *,
    base: int = POPULATION_OFFSET,
    scaling: float = POPULATION_SLOPE,
    min_val: int = POPULATION_MIN,
    max_val: int = POPULATION_MAX,
) -> int:
    """Scale a budget with ``log(1 + n_atoms)``."""
    count = max(int(n_atoms), 1)
    scaled = base + scaling * np.log1p(count)
    return int(np.clip(scaled, min_val, max_val))


def _auto_scale_parameter(
    composition: list[str],
    *,
    base: int = POPULATION_OFFSET,
    scaling: float = POPULATION_SLOPE,
    min_val: int = POPULATION_MIN,
    max_val: int = POPULATION_MAX,
) -> int:
    """Common scaling logic for auto parameters.

    Scales parameter value with cluster size using log1p.

    Args:
        composition: Cluster definition.
        base: Offset applied before scaling.
        scaling: Multiplier applied to log1p(n_atoms).
        min_val: Lower bound after scaling.
        max_val: Upper bound after scaling.

    Returns:
        Scaled integer parameter value.
    """
    return _scale_by_atom_count(
        len(composition),
        base=base,
        scaling=scaling,
        min_val=min_val,
        max_val=max_val,
    )


def auto_niter(
    composition: list[str],
    *,
    base: int = POPULATION_OFFSET,
    scaling: float = POPULATION_SLOPE,
    min_niter: int = POPULATION_MIN,
    max_niter: int = POPULATION_MAX,
) -> int:
    """Atom-count floor from ``len(composition)``.

    GA generations and basin-hopping hops come from
    :mod:`scgo.utils.search_budget`, which uses this atom-count floor. Local
    relaxation and NEB steps use their own helpers on this length.
    """
    return _auto_scale_parameter(
        composition, base=base, scaling=scaling, min_val=min_niter, max_val=max_niter
    )


def auto_population_size(
    composition: list[str],
    *,
    base: int = POPULATION_OFFSET,
    scaling: float = POPULATION_SLOPE,
    min_population: int = POPULATION_MIN,
    max_population: int = POPULATION_MAX,
) -> int:
    """Population size from the number of atoms.

    Automatic GA runs use :func:`scgo.utils.search_budget.ga_auto_budget`.
    That population is at least this count. Extra search slots widen it.
    """
    return _auto_scale_parameter(
        composition,
        base=base,
        scaling=scaling,
        min_val=min_population,
        max_val=max_population,
    )


def auto_niter_local_relaxation(
    composition: list[str],
    *,
    base: int = 50,
    scaling: float = 50.0,
    min_steps: int = 50,
    max_steps: int = 2000,
    system_type: str | None = None,
    fmax: float = DEFAULT_FMAX_THRESHOLD,
    adsorbate_definition: Any | None = None,
) -> int:
    """DOF- and force-tolerance-scaled local relaxation step budget."""
    n_mob = max(1, len(composition))
    uses_surf = False
    if system_type is not None:
        from scgo.system_types import SystemType, get_system_policy

        try:
            uses_surf = get_system_policy(cast(SystemType, system_type)).uses_surface
        except SCGOValidationError:
            uses_surf = False
    n_frags = 0
    n_ads_atoms = 0
    if adsorbate_definition is not None:
        frag_lens = getattr(adsorbate_definition, "effective_fragment_lengths", ())
        n_frags = len(frag_lens)
        n_ads_atoms = len(getattr(adsorbate_definition, "adsorbate_symbols", ()))
    soft_dof = (
        6.0 * float(n_frags)
        + 1.5 * float(n_ads_atoms)
        + (3.5 * float(n_mob) if uses_surf else 0.0)
    )
    f_eff = max(1e-4, float(fmax))
    tol_factor = 1.0 + 0.35 * max(0.0, float(np.log(DEFAULT_FMAX_THRESHOLD / f_eff)))
    base_raw = float(base) + float(scaling) * float(np.log1p(n_mob))
    extra_dof_steps = (
        18.0 * float(np.sqrt(max(0.0, soft_dof))) * (3.5 if uses_surf else 1.8)
        if soft_dof > 0.0
        else 0.0
    )
    raw = (base_raw + extra_dof_steps) * tol_factor
    if uses_surf:
        raw = max(raw, float(SURFACE_GA_MIN_LOCAL_RELAX_STEPS) * tol_factor)
    return int(np.clip(int(np.floor(raw)), min_steps, max_steps))


def auto_niter_ts(
    composition: list[str],
    *,
    base: int = 50,
    scaling: float = 180.0,
    min_steps: int = 150,
    max_steps: int = 5000,
) -> int:
    """Heuristic NEB/TS relaxation steps scaled by cluster size.

    Increased defaults to provide a larger automatic iteration budget for NEB/TS
    optimizations (e.g. Pt6 → ≈400 steps). The function preserves the
    log1p-scaling shape used by other auto helpers but raises the multiplier
    and minimum so `neb_steps='auto'` is more conservative for difficult NEBs.
    """
    return _auto_scale_parameter(
        composition,
        base=base,
        scaling=scaling,
        min_val=min_steps,
        max_val=max_steps,
    )


def _copy_override_value(value: Any) -> Any:
    """Recursively copy mutable Python containers while preserving arbitrary objects."""
    if isinstance(value, dict):
        return {k: _copy_override_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_override_value(v) for v in value]
    if isinstance(value, set):
        return {_copy_override_value(v) for v in value}
    if type(value) is tuple:
        return tuple(_copy_override_value(v) for v in value)
    return value


def deep_merge_dicts(
    base: dict[str, Any],
    override: Mapping[str, Any],
    *,
    copy_base: bool = True,
) -> dict[str, Any]:
    """Deep merge override dict into base dict.

    Recursively merges nested dictionaries, allowing override values
    to override base values while preserving unmodified base structure.
    Mutable container values (``dict``, ``list``, ``set``) from ``override``
    are copied so later mutations of the merged result never mutate ``override``.

    Args:
        base: Base dictionary (from get_default_params).
        override: Override dictionary (user-provided minimal params).
        copy_base: If True (default), deep-copy ``base`` before merging so the
            caller receives an independent dict. Pass False when ``base`` is
            already a fresh copy (e.g. from :func:`~scgo.param_presets.get_default_params`).

    Returns:
        Merged dictionary with override values taking precedence.
    """
    if not override:
        return deepcopy(base) if copy_base else base

    merged: dict[str, Any] = deepcopy(base) if copy_base else base

    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge_dicts(merged[key], value, copy_base=False)
        else:
            merged[key] = _copy_override_value(value)

    return merged


def ensure_directory_exists(path: str | Path) -> None:
    """Ensure a directory exists, creating it if necessary."""
    os.makedirs(path, exist_ok=True)
