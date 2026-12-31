"""Core helper utilities for SCGO."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixBondLengths as ASEFixBondLengths
from ase.geometry import wrap_positions
from ase.optimize.optimize import Optimizer

from scgo.constants import (
    AUTO_ENERGY_TOL_BASE_EV,
    AUTO_ENERGY_TOL_FMAX_COEFF,
    AUTO_ENERGY_TOL_MAX_EV,
    AUTO_ENERGY_TOL_MIN_EV,
    DEFAULT_COMPARATOR_TOL,
    DEFAULT_CROSS_WEIGHT,
    DEFAULT_FD_HESSIAN_DELTA_A,
    DEFAULT_FMAX_THRESHOLD,
    DEFAULT_FREQ_REF_MASS_AMU,
    DEFAULT_IMAG_FREQ_THRESHOLD,
    MIN_ATOMIC_DISTANCE_WARNING,
    MIN_FMAX_FLOOR_EV_A,
    PENALTY_ENERGY,
    get_composition_counts,
    is_auto_sentinel,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import (
    get_tag,
    get_tags,
    pop_tags,
    set_tags,
)
from scgo.utils.comparators import (
    ComparatorBlocks,
    UniquenessSettings,
    _resolve_fingerprint_window,
    create_geometry_comparator,
)
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.logging import get_logger
from scgo.utils.validation import (
    extract_fixatoms_indices,
    validate_positive,
    validate_safe_path_segment,
)

logger = get_logger(__name__)

_MIN_MASS_AMU: float = 1e-6


def finite_float_or_none(value: Any) -> float | None:
    """Return ``float(value)`` when finite, else ``None`` (RFC 8259 JSON-safe)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def mark_non_finite_energy_tags(
    atoms: Atoms,
    *,
    extra_tags: dict[str, Any] | None = None,
) -> None:
    """Clear stale finite energy/force tags, detach calculator, and mark ``non_finite_energy=True``."""
    pop_tags(atoms, "potential_energy", "raw_score", "final_fmax")
    atoms.arrays.pop("forces", None)
    atoms.calc = None
    tags: dict[str, Any] = dict(extra_tags) if extra_tags else {}
    tags["non_finite_energy"] = True
    set_tags(atoms, **tags)


def _assign_penalty_energy(atoms: Atoms) -> float:
    """Tag ``atoms`` with ``PENALTY_ENERGY`` and attach a zero-force SinglePointCalculator."""
    set_tags(
        atoms,
        potential_energy=PENALTY_ENERGY,
        raw_score=-PENALTY_ENERGY,
        relax_converged=False,
        ga_eligible=False,
        penalty_energy=True,
    )
    zero_forces = np.zeros((len(atoms), 3), dtype=np.float64)
    atoms.calc = SinglePointCalculator(atoms, energy=PENALTY_ENERGY, forces=zero_forces)
    return PENALTY_ENERGY


def _effective_pbc_and_safe_cell(
    atoms: Atoms,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(effective_pbc_mask, safe_cell)`` with degenerate non-PBC rows zeroed."""
    from scgo.utils.geometry_math import ZERO_VECTOR_TOL, effective_pbc_mask

    raw_cell = np.asarray(atoms.cell.array, dtype=float)
    eff_pbc = effective_pbc_mask(raw_cell, atoms.pbc)
    safe_cell = raw_cell.copy()
    for i in range(3):
        if not bool(eff_pbc[i]) and np.linalg.norm(safe_cell[i]) <= ZERO_VECTOR_TOL:
            safe_cell[i] = 0.0
    return eff_pbc, safe_cell


def adsorbate_primary_cell_shift(
    atoms: Atoms,
    *,
    n_slab: int,
) -> np.ndarray:
    """Cartesian shift that moves the mobile-region COM into the primary cell on PBC axes."""
    shift = np.zeros(3, dtype=float)
    n = len(atoms)
    eff_pbc, safe_cell = _effective_pbc_and_safe_cell(atoms)
    if not np.any(eff_pbc) or n_slab < 0 or n_slab >= n:
        return shift
    pos = atoms.get_positions()
    masses = atoms.get_masses()
    mobile_masses = masses[n_slab:]
    weights = mobile_masses if np.any(mobile_masses > 0) else None
    com = np.average(pos[n_slab:], axis=0, weights=weights)
    from ase.cell import Cell

    com_s = Cell(safe_cell).scaled_positions(com.reshape(1, 3))[0]
    for i in range(3):
        if bool(eff_pbc[i]):
            shift += float(np.floor(com_s[i])) * safe_cell[i]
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
    eff_pbc, safe_cell = _effective_pbc_and_safe_cell(atoms)
    if not np.any(eff_pbc):
        return
    if n_slab is None:
        atoms.positions = wrap_positions(atoms.positions, safe_cell, pbc=eff_pbc)
    elif 0 < n_slab <= len(atoms):
        atoms.positions[:n_slab] = wrap_positions(
            atoms.positions[:n_slab], safe_cell, pbc=eff_pbc
        )


def canonicalize_storage_frame(
    atoms: Atoms,
    *,
    center: bool = True,
    pbc_aware: bool = False,
    n_slab: int = 0,
    center_mode: str = "com",
) -> None:
    """Normalize Cartesian frame before persistence (translation / wrap only, in-place).

    Default (gas or non-slab): wrap periodic axes, then center by ``center_mode``
    (``"com"`` moves center of mass to cell midpoint; ``"bbox"`` uses
    ``atoms.center()``).

    Slab + adsorbate (``pbc_aware=True`` and ``n_slab > 0``): shift all atoms by
    integer lattice translations so the mobile-region (indices ``n_slab:``)
    center of mass sits in the primary cell on periodic axes, then wrap the slab
    atoms so adsorbates straddling cell boundaries stay intact.
    """
    if len(atoms) == 0:
        return
    if pbc_aware and 0 < n_slab <= len(atoms):
        shift = (
            adsorbate_primary_cell_shift(atoms, n_slab=n_slab)
            if n_slab < len(atoms)
            else np.zeros(3, dtype=float)
        )
        apply_primary_cell_shift(atoms, shift, n_slab=n_slab)
        return

    eff_pbc, safe_cell = _effective_pbc_and_safe_cell(atoms)
    if np.any(eff_pbc):
        atoms.positions = wrap_positions(atoms.positions, safe_cell, pbc=eff_pbc)

    if not center:
        return

    if center_mode == "bbox":
        atoms.center()
        return

    cell_center = 0.5 * (
        np.asarray(atoms.cell[0], dtype=float)
        + np.asarray(atoms.cell[1], dtype=float)
        + np.asarray(atoms.cell[2], dtype=float)
    )
    atoms.positions = atoms.get_positions() + (cell_center - atoms.get_center_of_mass())


def canonicalize_relaxed_for_storage(
    atoms: Atoms,
    *,
    surface_mode: bool = False,
    n_slab: int = 0,
    preserve_frame: bool = False,
) -> None:
    """Normalize relaxed structures immediately before GA database persistence."""
    if preserve_frame:
        return
    canonicalize_storage_frame(
        atoms,
        center=not surface_mode,
        pbc_aware=surface_mode,
        n_slab=n_slab if surface_mode else 0,
        center_mode="bbox",
    )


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
    assign_penalty_on_non_finite: bool = True,
) -> float:
    """Perform local relaxation on ``atoms`` and return its energy (or penalty on failure)."""
    atoms.calc = calculator
    dyn: Optimizer | None = (
        optimizer(atoms, trajectory=trajectory, logfile=logfile)
        if int(steps) > 0
        else None
    )

    try:
        if len(atoms) > 1 and int(steps) > 0:
            from scgo.utils.geometric_prefilter import min_close_contact_distance

            cc_n_slab = int(n_slab) if surface_mode else 0
            if cc_n_slab > 0 and atoms.constraints:
                # For slab-as-search-target types (mobile top slab layers), check
                # close contacts among all mobile atoms rather than skipping [:n_slab].
                fixed_idx = extract_fixatoms_indices(atoms)
                if fixed_idx and len(fixed_idx) < cc_n_slab:
                    n_prefix = 0
                    while n_prefix < cc_n_slab and n_prefix in fixed_idx:
                        n_prefix += 1
                    if len(fixed_idx) == n_prefix:
                        cc_n_slab = n_prefix
            min_bad = min_close_contact_distance(
                atoms,
                n_slab=cc_n_slab,
                max_warning_dist=MIN_ATOMIC_DISTANCE_WARNING,
            )
            if min_bad is not None:
                logger.warning(
                    "Atoms dangerously close (min distance: %.3f Å)", min_bad
                )
                logger.warning(
                    "This may cause numerical issues with some calculators (especially EMT)"
                )
        converged: bool | None = None
        nsteps = 0
        if dyn is not None:
            converged = bool(dyn.run(fmax=fmax, steps=steps))
            nsteps = int(getattr(dyn, "nsteps", 0))
        energy = float(atoms.get_potential_energy())
        if not math.isfinite(energy):
            if assign_penalty_on_non_finite:
                logger.warning(
                    "Local relaxation produced non-finite energy (%r); assigning penalty energy.",
                    energy,
                )
                return _assign_penalty_energy(atoms)
            extra_tags: dict[str, Any] = {"relaxation_steps": nsteps}
            if converged is not None:
                extra_tags["relax_converged"] = False
            mark_non_finite_energy_tags(atoms, extra_tags=extra_tags)
            return energy
        forces = ensure_float64_forces(atoms)
        raw_forces = forces
        if atoms.constraints and atoms.calc is not None:
            raw_cached = getattr(atoms.calc, "results", {}).get("forces")
            if raw_cached is not None:
                raw_forces = np.asarray(raw_cached, dtype=np.float64)
        final_fmax = (
            float(np.linalg.norm(forces, axis=1).max()) if len(forces) > 0 else 0.0
        )
        if center_after_relax and not surface_mode and not preserve_frame:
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

        tag_kwargs: dict[str, Any] = {
            "potential_energy": energy,
            "raw_score": -energy,
            "relaxation_steps": nsteps,
        }
        if math.isfinite(final_fmax):
            tag_kwargs["final_fmax"] = final_fmax
        if converged is not None:
            tag_kwargs["relax_converged"] = converged
        set_tags(atoms, **tag_kwargs)

        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=raw_forces)

        return energy
    except (KeyboardInterrupt, SCGORuntimeError):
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
    """Ensure ``atoms`` forces are float64 (in-place) for database compatibility.

    Returns constrained forces as float64 and stores them in ``atoms.arrays['forces']``.
    Never overwrites ``atoms.calc.results['forces']`` with constraint-zeroed values:
    any cached raw calculator forces are only cast to float64 in place.
    """
    forces: np.ndarray | None = None
    if atoms.calc is not None:
        try:
            forces = atoms.get_forces()
        except PropertyNotImplementedError:
            forces = None
        except RuntimeError as exc:
            if is_cuda_oom_error(exc):
                raise
            raise SCGORuntimeError(f"Failed to evaluate forces: {exc}") from exc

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
        raw_res = atoms.calc.results["forces"]
        atoms.calc.results["forces"] = (
            forces_f64
            if not atoms.constraints
            else np.asarray(raw_res, dtype=np.float64)
        )

    return forces_f64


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


def prepare_atoms_for_xyz_export(atoms: Atoms, *, copy: bool = True) -> Atoms:
    """Return a copy (or mutate in place when ``copy=False``) safe for ASE extended-XYZ write.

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
    out = atoms.copy() if copy else atoms
    out.calc = None
    if "tags" in out.arrays:
        del out.arrays["tags"]
    out.set_constraint([])
    if isinstance(out.info.get("key_value_pairs"), dict):
        # Decode ``"j:..."`` SQLite scalar strings into native JSON objects so
        # ASE ``extxyz`` never writes nested ``\"`` escapes that fail ``ase.io.read``,
        # and strip DB-internal provenance tags so re-imported XYZs never carry stale
        # final-minimum / row-id flags.
        exported_kvp = dict(get_tags(out))
        for stale_key in (
            "final_unique_minimum",
            "final_rank",
            "final_written",
            "systems_row_id",
        ):
            exported_kvp.pop(stale_key, None)
        out.info["key_value_pairs"] = exported_kvp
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
    """Extract energy in eV from ``raw_score`` tag or calculator, else ``None``."""
    raw = get_tag(atoms, "raw_score")
    if raw is not None:
        return -float(raw)

    # Fallback to calculator energy
    try:
        return atoms.get_potential_energy()
    except SCGORuntimeError:
        raise
    except (RuntimeError, AttributeError) as exc:
        if is_cuda_oom_error(exc):
            raise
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
    """Extract ``(energy, Atoms)`` tuples from DB candidates sorted ascending by energy."""
    if not candidates:
        return []

    all_minima = []
    for row in candidates:
        energy: float | None = extract_energy_from_atoms(row)
        if energy is not None and math.isfinite(energy):
            all_minima.append((energy, row))
    return sorted(all_minima, key=lambda x: x[0])


def get_cluster_formula(composition: list[str]) -> str:
    """Return alphabetical chemical formula for ``composition`` (e.g. ``'Au2Pt'``)."""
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
    """
    # Deferred: ``system_types`` loads while ``utils.__init__`` is still importing
    # this module (via geometry_helpers → database → utils).
    from scgo.system_types import AdsorbateDefinition

    parts: list[str] = []
    ads_def: AdsorbateDefinition | None = None
    if adsorbate_definition is not None:
        if not isinstance(adsorbate_definition, AdsorbateDefinition):
            raise SCGOValidationError(
                "adsorbate_definition must be an AdsorbateDefinition or None, "
                f"got {type(adsorbate_definition).__name__}."
            )
        ads_def = adsorbate_definition
    if ads_def is not None:
        core = list(ads_def.core_symbols)
        ads = list(ads_def.adsorbate_symbols)
        if core:
            parts.append(get_cluster_formula(core))
        lengths = ads_def.effective_fragment_lengths
        if ads:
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
            parts.append(name)
    return "_".join(parts)


def mass_frequency_scale(
    masses: np.ndarray | list[float] | tuple[float, ...] | None,
    *,
    ref_amu: float = DEFAULT_FREQ_REF_MASS_AMU,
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
    arr = arr[np.isfinite(arr) & (arr > _MIN_MASS_AMU)]
    if arr.size == 0:
        return 1.0
    # Harmonic mean mass captures the active reduced mass when both light and heavy
    # atoms move; for homonuclear heavy clusters (e.g. pure Pt) it equals m_Pt.
    eff_mass = float(len(arr) / np.sum(1.0 / arr))
    return float(min(1.0, np.sqrt(float(ref_amu) / max(eff_mass, _MIN_MASS_AMU))))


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
        validate_positive("imag_freq_threshold", imag_freq_threshold, strict=False)  # type: ignore[arg-type]
        return float(imag_freq_threshold)  # type: ignore[arg-type]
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
        validate_positive("energy_tolerance", energy_tolerance, strict=False)  # type: ignore[arg-type]
        return float(energy_tolerance)  # type: ignore[arg-type]
    n_eff = max(1, int(n_mobile))
    f_eff = max(MIN_FMAX_FLOOR_EV_A, float(fmax))
    # Near a stationary point, residual energy scales quadratically with force
    # residual: Delta E ~ 0.5 * ||F||^2 / k_eff ~ O(N_mobile * fmax^2).
    return float(
        min(
            AUTO_ENERGY_TOL_MAX_EV,
            max(
                AUTO_ENERGY_TOL_MIN_EV,
                AUTO_ENERGY_TOL_BASE_EV
                + AUTO_ENERGY_TOL_FMAX_COEFF * float(n_eff) * (f_eff * f_eff),
            ),
        )
    )


def _try_analytical_hessian(
    atoms_check: Atoms,
    calculator: Calculator,
) -> np.ndarray | None:
    """Return a ``(3N, 3N)`` analytical Hessian from ``calculator.get_hessian``, or None."""
    get_hessian_fn = getattr(calculator, "get_hessian", None)
    if not callable(get_hessian_fn):
        return None
    with contextlib.suppress(
        AttributeError,
        NotImplementedError,
        TypeError,
    ):
        raw_h = get_hessian_fn(atoms_check)
        if raw_h is None:
            return None
        n_total = len(atoms_check)
        h_arr = np.asarray(raw_h, dtype=np.float64)
        if h_arr.size == (3 * n_total) ** 2:
            if not np.all(np.isfinite(h_arr)):
                logger.warning(
                    "Analytical Hessian contains non-finite entries; falling back to finite differences."
                )
                return None
            return h_arr.reshape(3 * n_total, 3 * n_total)
    return None


@contextlib.contextmanager
def temporary_relaxer_preserve_frame(
    relaxer: Any, value: bool = True
) -> Iterator[None]:
    """Temporarily set ``relaxer.preserve_frame`` if the relaxer exposes that attribute."""
    had_preserve = hasattr(relaxer, "preserve_frame")
    old_preserve = getattr(relaxer, "preserve_frame", None)
    if had_preserve:
        relaxer.preserve_frame = value
    try:
        yield
    finally:
        if had_preserve:
            relaxer.preserve_frame = old_preserve


def hessian_eigval_to_ev() -> float:
    """Conversion factor from ``sqrt(eV / (Å^2 * amu))`` Hessian eigenvalues to eV."""
    import ase.units as units

    return float(units._hbar * 1e10 / math.sqrt(units._e * units._amu))


def _frequencies_from_mobile_hessian(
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
    dyn_mat = h_sym * np.outer(inv_sqrt_m, inv_sqrt_m)
    eigvals = np.linalg.eigvalsh(dyn_mat)
    import ase.units as units

    factor_cm1 = hessian_eigval_to_ev() / units.invcm
    freqs = np.empty(len(eigvals), dtype=np.complex128)
    pos_mask = eigvals >= 0.0
    freqs[pos_mask] = np.sqrt(eigvals[pos_mask]) * factor_cm1
    freqs[~pos_mask] = 1j * np.sqrt(-eigvals[~pos_mask]) * factor_cm1
    return freqs


def _frequencies_from_analytical_hessian(
    atoms_check: Atoms,
    calculator: Calculator,
    vib_indices: list[int],
) -> np.ndarray | None:
    """Compute mobile-subspace frequencies (cm-1, complex ASE convention) via ``calculator.get_hessian``."""
    h_2d = _try_analytical_hessian(atoms_check, calculator)
    if h_2d is None:
        return None
    dof_idx = np.array(
        [3 * int(a) + k for a in vib_indices for k in range(3)], dtype=int
    )
    return _frequencies_from_mobile_hessian(
        atoms_check, h_2d[np.ix_(dof_idx, dof_idx)], vib_indices
    )


def _eval_raw_fd_forces(
    calculator: Calculator, displaced: list[Atoms]
) -> list[np.ndarray]:
    """Evaluate unconstrained forces on displaced FD images in memory."""
    out_f: list[np.ndarray] = []
    for disp_img in displaced:
        disp_img.calc = calculator
        out_f.append(
            np.asarray(disp_img.get_forces(apply_constraint=False), dtype=float)
        )
    return out_f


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

    We compute the vibration indices explicitly from ``atoms``' ``FixAtoms``
    constraints and evaluate the mobile-subspace Hessian in memory (analytical
    ``calculator.get_hessian`` when available, otherwise central finite
    differences with ``DEFAULT_FD_HESSIAN_DELTA_A``).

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

    # Derive vibration indices explicitly from any FixAtoms constraints so the
    # Hessian covers only the mobile subspace. All atoms free -> full range;
    # all atoms fixed -> nothing to displace, skip the analysis.
    fixed_indices = extract_fixatoms_indices(atoms)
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

    def _run_hessian_guard[T](
        step_label: str,
        fn: Callable[[], T],
        *,
        catch_validation: bool = False,
    ) -> tuple[bool, T | None]:
        caught: tuple[type[BaseException], ...] = (
            (RuntimeError, OSError, ValueError, SCGOValidationError)
            if catch_validation
            else (RuntimeError, OSError, ValueError)
        )
        try:
            return True, fn()
        except (SCGORuntimeError, SCGOConfigurationError):
            raise
        except caught as e:
            if is_cuda_oom_error(e):
                release_gpu_memory(logger=logger)
                raise
            logger.warning("%s failed with error: %s", step_label, e)
            return False, None

    has_fix_bonds = any(
        isinstance(con, ASEFixBondLengths) for con in atoms_check.constraints
    )
    if has_fix_bonds:
        from scgo.ts_search.neb_surface import (
            constrained_vibrational_spectrum,
            finite_difference_hessian,
        )

        def _compute_constrained_spec() -> dict[str, Any]:
            raw_forces = np.asarray(
                atoms_check.get_forces(apply_constraint=False), dtype=float
            )
            hess_for_spec = _try_analytical_hessian(atoms_check, calculator)
            if hess_for_spec is None:
                hess_for_spec = finite_difference_hessian(
                    atoms_check,
                    lambda displaced: _eval_raw_fd_forces(calculator, displaced),
                    n_slab=0,
                    delta=DEFAULT_FD_HESSIAN_DELTA_A,
                )
            return constrained_vibrational_spectrum(
                atoms_check,
                hess_for_spec,
                forces=raw_forces,
                n_slab=0,
                cutoff_cm=-float(resolved_imag_threshold),
            )

        ok, spec = _run_hessian_guard(
            "Constrained vibrational analysis",
            _compute_constrained_spec,
            catch_validation=True,
        )
        if not ok or spec is None:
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

    ok, analytical_freqs = _run_hessian_guard(
        "Analytical Hessian evaluation",
        lambda: _frequencies_from_analytical_hessian(
            atoms_check, calculator, vib_indices
        ),
    )
    if not ok:
        return False

    if analytical_freqs is not None:
        frequencies = np.atleast_1d(analytical_freqs)
    else:
        # In-memory central finite-difference Hessian (same 0.002 Å delta as
        # constrained/TS checks, avoiding temporary Vibrations JSON files).
        from scgo.ts_search.neb_surface import finite_difference_hessian

        def _run_fd_hessian() -> np.ndarray | None:
            h_sub = finite_difference_hessian(
                atoms_check,
                lambda displaced: _eval_raw_fd_forces(calculator, displaced),
                n_slab=0,
                delta=DEFAULT_FD_HESSIAN_DELTA_A,
            )
            return _frequencies_from_mobile_hessian(atoms_check, h_sub, vib_indices)

        ok, fd_freqs = _run_hessian_guard("Vibrational analysis", _run_fd_hessian)
        if not ok or fd_freqs is None:
            return False
        frequencies = np.atleast_1d(fd_freqs)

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

    if logger.isEnabledFor(logging.DEBUG):
        total_imag_count = int(np.sum((imag_parts > 0.0) | (real_parts < 0.0)))
        is_constrained = bool(fixed_indices)
        is_periodic = bool(np.any(atoms.get_pbc()))
        if is_constrained or is_periodic:
            expected_zero_modes = 0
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


def energy_bin_index(energy: float, bin_width: float) -> int:
    """Map *energy* to a floor bin index."""
    if bin_width <= 0:
        return 0
    return math.floor(energy / bin_width)


def _find_unique_minima_sorted(
    sorted_minima: list[tuple[float, Atoms]],
    comparer: Any,
    energy_tolerance: float,
) -> list[tuple[float, Atoms]]:
    """Deduplicate energy-sorted ``(energy, Atoms)`` via exact backward window scan."""
    unique_minima: list[tuple[float, Atoms]] = [sorted_minima[0]]
    for energy, atoms in sorted_minima[1:]:
        n_atoms = len(atoms)
        is_dup = False
        for unique_energy, unique_atoms in reversed(unique_minima):
            if energy - unique_energy > energy_tolerance:
                break
            if n_atoms == len(unique_atoms) and comparer.looks_like(
                atoms, unique_atoms
            ):
                is_dup = True
                break
        if not is_dup:
            unique_minima.append((energy, atoms))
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

    if comparer is None and n_top is None and blocks is None:
        raise SCGOValidationError(
            "n_top or blocks is required when comparer is not provided"
        )

    sample_atoms = valid_minima[0][1]
    all_syms = sample_atoms.get_chemical_symbols()
    if comparer is None:
        if blocks is not None:
            tail_syms = [
                all_syms[idx]
                for b in blocks.blocks
                if float((component_weights or {}).get(b.role, 1.0)) > 0.0
                for idx in b.indices
                if 0 <= idx < len(all_syms)
            ]
        else:
            win_start, win_stop = _resolve_fingerprint_window(
                len(sample_atoms), n_top=n_top
            )
            tail_syms = all_syms[win_start:win_stop]
        settings = UniquenessSettings(
            comparator_tol=comparator_tol,
            comparator_pair_cor_max=comparator_pair_cor_max,
            component_weights=component_weights,
            cross_weight=cross_weight,
        )
        comparer = create_geometry_comparator(
            n_top=n_top,
            mic=mic,
            settings=settings,
            blocks=blocks,
            symbols=tail_syms,
            supported_deposit=supported_deposit,
        )

    active_fn = getattr(comparer, "active_atom_count", None)
    if callable(active_fn):
        eff_n_mob = max(1, int(active_fn(len(sample_atoms))))
    elif n_top is not None:
        win_start, win_stop = _resolve_fingerprint_window(
            len(sample_atoms), n_top=n_top
        )
        eff_n_mob = max(1, win_stop - win_start)
    else:
        eff_n_mob = max(1, len(sample_atoms))

    cmp_energy_tol = getattr(comparer, "energy_tolerance", None)
    struct_cmp = getattr(comparer, "structure_comparator", None)
    cmp_tol_float: float | None = (
        float(cmp_energy_tol)
        if (
            not isinstance(cmp_energy_tol, bool)
            and isinstance(cmp_energy_tol, (int, float))
            and math.isfinite(float(cmp_energy_tol))
            and float(cmp_energy_tol) >= 0.0
        )
        else None
    )
    if (
        is_auto_sentinel(energy_tolerance, include_none=True)
        and cmp_tol_float is not None
    ):
        resolved_energy_tol = cmp_tol_float
    else:
        resolved_energy_tol = resolve_energy_tolerance(
            energy_tolerance,
            fmax=fmax,
            n_mobile=eff_n_mob,
        )
        if struct_cmp is not None and cmp_tol_float is not None:
            resolved_energy_tol = min(resolved_energy_tol, cmp_tol_float)
    bin_comparer = struct_cmp if struct_cmp is not None else comparer

    sorted_minima = sorted(valid_minima, key=lambda item: item[0])
    unique_minima = _find_unique_minima_sorted(
        sorted_minima, bin_comparer, resolved_energy_tol
    )

    for energy, atoms in unique_minima:
        if get_tag(atoms, "raw_score") is None:
            set_tags(atoms, raw_score=-float(energy))

    return unique_minima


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
    """Recursively merge ``override`` into ``base``, copying mutable container overrides."""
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
